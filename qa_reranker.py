"""Rank the normalized buyer price candidates of the five-fold QA ensemble."""
from collections import defaultdict, Counter
import json
from pathlib import Path
import re

from catboost import CatBoostClassifier
import numpy as np

from dialogues import candidates as regex_candidates
from train_qa import VERTICALS, context_for, prepare

QA_BUDGET = 10
CAP = 12
PENALTY = 2.0
MISSING_MARGIN = -30.0
CUES = tuple(re.compile(pattern, re.I) for pattern in (
    r'возьм|забер|куплю|готов|предлож|соглас',
    r'максимум|бюджет|не больше|не более|потолок',
    r'торг|уступ|скид',
    r'достав|пересыл',
    r'обмен|доплат',
    r'залог|комисси|предоплат',
    r'кв\.?\s*м|в месяц|в час|за штуку',
    r'стоим|цена|за сколько|сколько стоит',
))
SURFACE_WORDS = re.compile(r'[а-яёa-z]', re.I)
NUMERAL = re.compile(r'\d', re.UNICODE)
NUMBER_BEFORE = re.compile(r'\d[., ]$')
NUMBER_AFTER = re.compile(r'^(?:[.,]\d| \d{3}(?!\d))')
SCALE_AFTER = re.compile(
    r'^\s*(?:[кk]|тыс(?:яч(?:а|и|у|ей)?)?|т\.?\s*р|тр|млн|миллион(?:а|ов)?|лям(?:а|ов)?)(?![а-яёa-z])',
    re.I,
)
CURRENCY_AFTER = re.compile(r'^\s*(?:[₽$€]|(?:руб(?:л(?:ей|я|ь))?|р)(?![а-яёa-z]))', re.I)
CURRENCY_BEFORE = re.compile(r'[₽$€]\s*$')
QUALIFIER = re.compile(r'^\s*(?:за|до|от|максимум|примерно|около)\s+', re.I)
BOUNDARY_FEATURES = (
    'digit_before', 'digit_after', 'letter_before', 'letter_after',
    'number_continues_before', 'number_continues_after', 'scale_after', 'currency_after',
    'currency_before', 'leading_qualifier', 'trailing_punctuation',
    'extension_after', 'shortening_after', 'extension_before', 'shortening_before',
)


def read_scores(run, split, windows, limit):
    with np.load(run / f'{split}_logits.npz') as data:
        if (
            data['margins'].shape != (len(windows), 2, limit)
            or not np.array_equal(data['rows'], [w.row for w in windows])
            or not np.array_equal(data['lengths'], [len(w.ids) for w in windows])
        ):
            raise ValueError(f'Saved logits are misaligned: {run.name}/{split}')
        return data['margins'].astype(np.float32)


def qa_proposals(windows, mean_logits, context):
    """The per-window top K suffices for the top K unique dialogue strings."""
    scores = {}
    locations = defaultdict(set)
    for window, logits in zip(windows, mean_logits, strict=True):
        length = len(window.ids)
        positions = np.arange(length)[:, None] + np.arange(CAP)
        ends = np.minimum(positions, length - 1)
        message = np.asarray(window.messages)
        buyer = np.asarray(window.buyer)
        valid = (positions < length) & buyer[:, None] & (message[:, None] == message[ends])
        a, b = np.nonzero(valid)
        if not len(a):
            continue
        end_tokens = ends[a, b]
        score = logits[0, a] + logits[1, end_tokens]
        best = set()
        for ix in np.argsort(-score, kind='stable'):
            first, last = a[ix], end_tokens[ix]
            left, right = window.offsets[first][0], window.offsets[last][1]
            text = context[left:right]
            locations[text].add((int(message[first]), left, right))
            if text not in best:
                best.add(text)
                scores[text] = max(scores.get(text, -np.inf), float(score[ix]))
            if len(best) >= QA_BUDGET:
                break
    ordered = sorted(scores, key=lambda text: -scores[text])[:QA_BUDGET]
    return {text: (scores[text], locations[text]) for text in ordered}


def project(locations, windows, logits):
    """Score character spans with each member's logits at overlapping token boundaries."""
    positions = []
    for j, (messages, starts, ends) in enumerate(windows):
        for turn, a, b in locations:
            same = (messages == turn) & (starts < ends)
            left = np.flatnonzero(same & (starts <= a) & (ends > a))
            right = np.flatnonzero(same & (starts < b) & (ends >= b))
            pairs = [(int(i), int(k)) for i in left for k in right if i <= k and k - i < CAP]
            exact = [(i, k) for i, k in pairs if starts[i] == a and ends[k] == b]
            positions.extend((j, i, k, bool(exact), turn, a, b) for i, k in (exact or pairs))
    if not positions:
        missing = np.full(logits.shape[0], MISSING_MARGIN, dtype=np.float32)
        turn, a, b = min(locations)
        return missing, missing, missing, np.zeros(logits.shape[0]), [(turn, a, b)] * logits.shape[0]

    windows_i, first, last, exact, turn, a, b = np.asarray(positions, dtype=np.int64).T
    start_scores = logits[:, windows_i, 0, first]
    end_scores = logits[:, windows_i, 1, last]
    joint = start_scores + end_scores - PENALTY * (1 - exact)
    best = joint.argmax(axis=1)
    member = np.arange(logits.shape[0])
    representatives = [(turn[i], a[i], b[i]) for i in best]
    return (
        start_scores[member, best], end_scores[member, best], joint[member, best],
        exact[best], representatives,
    )


def surface(text):
    return [
        len(text), len(NUMERAL.findall(text)), int(bool(SURFACE_WORDS.search(text))),
        int(any(char.isspace() for char in text)), int(',' in text), int('.' in text),
        int(any(char in text for char in '₽$€')),
    ]


def boundary_index(candidate_locations):
    starts, ends = defaultdict(list), defaultdict(list)
    for locations in candidate_locations:
        for turn, a, b in locations:
            starts[turn, a].append(b)
            ends[turn, b].append(a)
    return (
        {key: (min(points), max(points)) for key, points in starts.items()},
        {key: (min(points), max(points)) for key, points in ends.items()},
    )


def span_boundary_features(context, turns, index, location):
    turn, a, b = location
    left, right, _ = turns[turn]
    before = context[max(left, a - 12):a]
    after = context[b:min(right, b + 24)]
    last = before[-1:]
    first = after[:1]
    min_end, max_end = index[0][turn, a]
    min_start, max_start = index[1][turn, b]
    text = context[a:b]
    return [
        last.isdigit(), first.isdigit(), last.isalpha(), first.isalpha(),
        bool(NUMBER_BEFORE.search(before)), bool(NUMBER_AFTER.match(after)),
        bool(SCALE_AFTER.match(after)), bool(CURRENCY_AFTER.match(after)),
        bool(CURRENCY_BEFORE.search(before)), bool(QUALIFIER.match(text)),
        text.rstrip().endswith(('.', ',', '?', '!', ';', ':')),
        max_end - b, b - min_end, a - min_start, max_start - a,
    ]


def group_data(row, context, windows, logits, amount_builder=None, span_boundaries=False):
    messages = json.loads(row['payload'])
    _, turns, _ = context_for(row)
    qa = qa_proposals(windows, logits.mean(axis=0), context)
    rx = defaultdict(set)
    for span in regex_candidates(messages):
        offset = turns[span.i][0]
        rx[span.text].add((span.i, span.a + offset, span.b + offset))
    texts = list(dict.fromkeys([*qa, *rx]))
    candidate_locations = [(qa[text][1] if text in qa else set()) | rx.get(text, set()) for text in texts]
    boundary_refs = boundary_index(candidate_locations) if span_boundaries else None
    positions = []
    for w in windows:
        starts, ends = np.asarray(w.offsets, dtype=np.int32).T
        positions.append((np.asarray(w.messages), starts, ends))

    fixed = [VERTICALS.index(row['vertical']), len(turns), sum(buyer for _, _, buyer in turns), len(texts)]
    n_models = logits.shape[0]
    features = [[] for _ in range(n_models)]
    boundary_rows = [[[0] * len(BOUNDARY_FEATURES)] for _ in range(n_models)] if span_boundaries else None
    all_margins = np.zeros((n_models, len(texts)), dtype=np.float32)
    for i, (text, locations) in enumerate(zip(texts, candidate_locations, strict=True)):
        start, end, margin, exact, representative = project(locations, positions, logits)
        all_margins[:, i] = margin
        attrs = [float(text in qa), float(text in rx), len(locations), *surface(text)]
        for model, (turn, a, b) in enumerate(representative):
            left, right, _ = turns[turn]
            local = context[max(left, a - 55):min(right, b + 35)]
            cues = [float(bool(pattern.search(local))) for pattern in CUES]
            features[model].append([
                0, *fixed, *attrs, int(exact[model]), turn / max(len(turns) - 1, 1),
                (a - left) / max(right - left, 1),
                *cues, start[model], end[model], margin[model],
            ])
            if boundary_rows is not None:
                boundary_rows[model].append(span_boundary_features(context, turns, boundary_refs, (turn, a, b)))

    extra = 10 + 3 + len(CUES)
    for model, values in enumerate(features):
        scores = all_margins[model]
        if len(scores):
            order = np.argsort(-scores, kind='stable')
            ranks = np.empty_like(order)
            ranks[order] = np.arange(len(order))
            best = float(scores[order[0]])
            gap = float(best - scores[order[1]]) if len(order) > 1 else best - MISSING_MARGIN
        else:
            ranks, best, gap = (), MISSING_MARGIN, 0.0
        for feat, rank, margin in zip(values, ranks, scores, strict=True):
            feat.extend([int(rank), best - margin, best, gap])
        values.insert(0, [1, *fixed, *([0] * extra), 0, 0, 0, -1, 0, best, gap])

    best_qa = next(iter(qa.items()), None)
    if best_qa:
        best_qa = (best_qa[0], best_qa[1][0])
    if texts:
        pooled = all_margins.mean(axis=0)
        best_hybrid = int(pooled.argmax())
        hybrid = (texts[best_hybrid], float(pooled[best_hybrid]))
    else:
        hybrid = None
    matrix = np.asarray(features, dtype=np.float32)
    if amount_builder is not None:
        numeric, none = amount_builder(texts)
        amounts = np.asarray([none, *numeric], dtype=np.float32)
        matrix = np.concatenate((matrix, np.broadcast_to(amounts, (n_models, *amounts.shape))), axis=-1)
    if boundary_rows is not None:
        matrix = np.concatenate((matrix, np.asarray(boundary_rows, dtype=np.float32)), axis=-1)
    return ['NONE', *texts], matrix, best_qa, hybrid, qa


def prepare_candidates(rows, run_dirs, tokenizer, args, split):
    amount_builder = None
    if getattr(args, 'normalized_amount', False):
        from price_amount import amount_features
        amount_builder = amount_features
    windows, contexts, _ = prepare(rows, tokenizer, args)
    logits = np.stack([read_scores(run, split, windows, args.length) for run in run_dirs])
    boundaries = np.searchsorted([w.row for w in windows], np.arange(len(rows) + 1))
    buffers = [[] for _ in run_dirs]
    all_texts, qa_top, hybrid_top = [], [], []
    coverage = defaultdict(Counter)
    for i, row in enumerate(rows):
        begin, end = boundaries[i:i + 2]
        texts, vectors, qa, hybrid, qa_candidates = group_data(
            row, contexts[i], windows[begin:end], logits[:, begin:end], amount_builder,
            getattr(args, 'span_boundaries', False),
        )
        for buffer, matrix in zip(buffers, vectors, strict=True):
            buffer.append(matrix)
        all_texts.append(texts)
        qa_top.append(qa)
        hybrid_top.append(hybrid)
        if row.get('target', 'NONE') != 'NONE':
            for key in ('all', row['vertical']):
                count = coverage[key]
                count['positive'] += 1
                count['qa_top10'] += row['target'] in qa_candidates
                count['hybrid_pool'] += row['target'] in texts
    print(f'{split} from {len(run_dirs)} model(s): {len(rows)} dialogs, {sum(map(len, all_texts))} candidates including NONE', flush=True)
    return (
        np.stack([np.concatenate(buffer) for buffer in buffers]),
        all_texts, {'qa': qa_top, 'hybrid_qa': hybrid_top}, coverage,
    )


def rerank(model, features, all_texts):
    flat = features.reshape(-1, features.shape[-1])
    if isinstance(model, CatBoostClassifier):
        prediction = model.predict(flat, prediction_type='RawFormulaVal')
    else:
        prediction = model.predict(flat)
    raw = prediction.reshape(features.shape[:2]).mean(axis=0)
    top = []
    offset = 0
    for texts in all_texts:
        end = offset + len(texts)
        if len(texts) > 1:
            scores = raw[offset + 1:end] - raw[offset]
            winner = int(scores.argmax())
            top.append((texts[winner + 1], float(scores[winner])))
        else:
            top.append(None)
        offset = end
    return top


def error_counts(rows, predictions):
    result = {v: Counter() for v in VERTICALS}
    for row, guess in zip(rows, predictions, strict=True):
        gold = row['target']
        if guess != gold:
            key = 'false_price' if gold == 'NONE' else 'missed' if guess == 'NONE' else 'wrong_span'
            result[row['vertical']][key] += 1
    return result


def oof_candidates(rows, assignment, run_dirs, tokenizer, args):
    pool = rows['fit'] + rows['oof']
    held = [i for fold in assignment.values() for i in fold['oof']]
    if len(pool) != len(held) or sorted(held) != list(range(len(pool))):
        raise ValueError('OOF assignment should cover each fit dialogue exactly once')
    full, labels, group_sizes, oof_coverage = [], [], [], []
    for i, run in enumerate(run_dirs, 1):
        split_rows = [pool[j] for j in assignment[str(i)]['oof']]
        features, texts, _, coverage = prepare_candidates(split_rows, [run], tokenizer, args, 'oof')
        full.append(features[0])
        group_sizes.extend(map(len, texts))
        labels.extend(
            int(text == row['target'])
            for row, candidates in zip(split_rows, texts, strict=True) for text in candidates
        )
        oof_coverage.append(coverage)
    return np.concatenate(full), np.asarray(labels), np.asarray(group_sizes), oof_coverage
