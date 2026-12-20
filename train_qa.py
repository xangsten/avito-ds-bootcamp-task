"""One RuRoBERTa extractive QA fold with explicit token windows and exact F1."""
import argparse
from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import dataclass
import io
import json
import math
import os
from pathlib import Path
import random
import time
import traceback
import zipfile

import numpy as np
from safetensors.torch import save_file
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, get_linear_schedule_with_warmup

QUESTION = 'Какую максимальную цену покупатель предложил или считает приемлемой?'
VERTICALS = ('Goods', 'Transport', 'Realty', 'Services')
DECODERS = ('same_message', 'buyer')
SEED = 42


@dataclass
class Window:
    row: int
    ids: list
    offsets: list
    messages: list
    buyer: list
    gold: list


def read_input(path):
    with zipfile.ZipFile(path) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        data = {}
        for split, expected in manifest['partitions'].items():
            with archive.open(f'{split}.csv') as stream:
                rows = list(csv.DictReader(io.TextIOWrapper(stream, encoding='utf-8', newline='')))
            if len(rows) != expected:
                raise ValueError(f'Unexpected length for {split}: {len(rows)} != {expected}')
            data[split] = rows
    return data, manifest


def context_for(row):
    position = 0
    parts, turns, gold = [], [], set()
    target = row.get('target', 'NONE')
    for message in json.loads(row['payload']):
        buyer = not message['side']
        prefix = 'Покупатель: ' if buyer else 'Продавец: '
        text = message['text']
        start = position + len(prefix)
        turns.append((start, start + len(text), buyer))
        if buyer and target != 'NONE':
            offset = text.find(target)
            while offset >= 0:
                gold.add((start + offset, start + offset + len(target)))
                offset = text.find(target, offset + 1)
        part = f'{prefix}{text}\n'
        parts.append(part)
        position += len(part)
    return ''.join(parts), turns, gold


def token_windows(encoding, turns, gold, row, limit, stride):
    context_tokens = [i for i, sequence in enumerate(encoding.sequence_ids) if sequence == 1]
    if not context_tokens:
        return [Window(row, encoding.ids, [(0, 0)] * len(encoding.ids),
                       [-1] * len(encoding.ids), [False] * len(encoding.ids), [])]
    first, after = context_tokens[0], context_tokens[-1] + 1
    if after - first != len(context_tokens):
        raise ValueError('Expected contiguous context tokens')
    capacity = limit - first - (len(encoding.ids) - after)
    if capacity <= stride:
        raise ValueError('Overlap must be smaller than context capacity')
    offsets = encoding.offsets
    starts = [start for start, _, _ in turns]
    messages, buyer = {}, {}
    gold_starts, gold_ends = {}, {}
    starts_needed = {a for a, _ in gold}
    ends_needed = {b for _, b in gold}
    for i in context_tokens:
        a, b = offsets[i]
        turn = bisect_right(starts, a) - 1
        if not (turn >= 0 and a < b <= turns[turn][1]):
            continue
        messages[i] = turn
        buyer[i] = turns[turn][2]
        if buyer[i] and a in starts_needed:
            gold_starts.setdefault(a, []).append(i)
        if buyer[i] and b in ends_needed:
            gold_ends.setdefault(b, []).append(i)

    gold_tokens = {
        (i, j) for a, b in gold
        for i in gold_starts.get(a, []) for j in gold_ends.get(b, [])
        if i <= j and messages[i] == messages[j]
    }
    windows = []
    left = first
    while True:
        right = min(left + capacity, after)
        indices = [*range(first), *range(left, right), *range(after, len(encoding.ids))]
        windows.append(Window(
            row,
            [encoding.ids[i] for i in indices],
            [offsets[i] if i in messages else (0, 0) for i in indices],
            [messages.get(i, -1) for i in indices],
            [buyer.get(i, False) for i in indices],
            sorted((a - left + first, b - left + first) for a, b in gold_tokens if left <= a <= b < right),
        ))
        if right == after:
            return windows
        left = right - stride


def prepare(rows, tokenizer, args, training=False):
    windows, contexts = [], []
    skipped = 0
    for offset in range(0, len(rows), 128):
        chunk = rows[offset:offset + 128]
        samples = [context_for(row) for row in chunk]
        text = [context for context, _, _ in samples]
        contexts.extend(text)
        batch = tokenizer(
            [QUESTION] * len(chunk), text,
            truncation=False, return_offsets_mapping=True, verbose=False,
        )
        for j, (row, (_, turns, gold)) in enumerate(zip(chunk, samples, strict=True)):
            group = token_windows(batch.encodings[j], turns, gold, offset + j, args.length, args.overlap)
            if training and row['target'] != 'NONE' and not any(w.gold for w in group):
                skipped += 1
                continue
            windows.extend(group)
    return windows, contexts, skipped


def collate(windows, pad_id, targets):
    length = max(math.ceil(len(w.ids) / 8) * 8 for w in windows)
    ids = torch.full((len(windows), length), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    valid = torch.zeros_like(ids, dtype=torch.bool)
    if targets:
        alternatives = max(1, max(len(w.gold) for w in windows))
        starts = torch.zeros((len(windows), alternatives), dtype=torch.long)
        ends = starts.clone()
        labelled = torch.zeros_like(starts, dtype=torch.bool)
    for i, w in enumerate(windows):
        width = len(w.ids)
        ids[i, :width] = torch.as_tensor(w.ids)
        mask[i, :width] = 1
        valid[i, :width] = torch.as_tensor([m >= 0 for m in w.messages])
        valid[i, 0] = True
        if targets:
            for j, (a, b) in enumerate(w.gold or [(0, 0)]):
                starts[i, j], ends[i, j], labelled[i, j] = a, b, True
    if targets:
        return ids, mask, valid, starts, ends, labelled
    return ids, mask, windows


def qa_loss(logits, valid, starts, ends, labelled):
    start = logits.start_logits.float().masked_fill(~valid, -1e9).log_softmax(-1)
    end = logits.end_logits.float().masked_fill(~valid, -1e9).log_softmax(-1)
    joint = start.gather(1, starts) + end.gather(1, ends)
    return -joint.masked_fill(~labelled, -1e9).logsumexp(-1).mean()


def build_batches(windows, size):
    rng = random.Random(SEED)
    indices = list(range(len(windows)))
    rng.shuffle(indices)
    batches = []
    for i in range(0, len(indices), 128):
        group = sorted(indices[i:i + 128], key=lambda j: len(windows[j].ids))
        batches.extend(group[j:j + size] for j in range(0, len(group), size))
    rng.shuffle(batches)
    return batches


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(path)


def checkpoint(model, output, step):
    path = output / 'latest.safetensors'
    temp = output / 'latest.safetensors.tmp'
    save_file({name: weight.detach().cpu() for name, weight in model.state_dict().items()}, temp)
    temp.replace(path)
    write_json(output / 'checkpoint.json', {'optimizer_step': step, 'kind': 'weights_only'})


def train(model, windows, tokenizer, args, output):
    batches = build_batches(windows, args.microbatch)
    loader = DataLoader(
        windows, batch_sampler=batches,
        collate_fn=lambda batch: collate(batch, tokenizer.pad_token_id, targets=True),
    )
    updates = math.ceil(len(batches) / args.accumulation)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, foreach=False)
    schedule = get_linear_schedule_with_warmup(optimizer, max(1, updates // 20), updates)
    scaler = torch.amp.GradScaler('cuda', init_scale=1024)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    begun = time.monotonic()
    seen = 0
    loss_total = torch.zeros((), device='cuda')
    done = 0
    skipped_updates = 0
    for batch_idx, batch in enumerate(loader, 1):
        ids, mask, valid, starts, ends, labelled = [tensor.to('cuda') for tensor in batch]
        group_start = (batch_idx - 1) // args.accumulation * args.accumulation
        group_batches = min(args.accumulation, len(batches) - group_start)
        with torch.autocast('cuda', dtype=torch.float16):
            logits = model(input_ids=ids, attention_mask=mask)
            loss = qa_loss(logits, valid, starts, ends, labelled)
        scaler.scale(loss / group_batches).backward()
        loss_total += loss.detach()
        seen += len(ids)
        if batch_idx % args.accumulation and batch_idx != len(batches):
            continue
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        previous_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        if scaler.get_scale() >= previous_scale:
            schedule.step()
        else:
            skipped_updates += 1
            print(f'AMP skipped update, gradient norm: {float(grad_norm)}', flush=True)
        done += 1
        elapsed = time.monotonic() - begun
        if done == 1 or done % 10 == 0:
            progress = {
                'stage': 'training', 'optimizer_step': done - skipped_updates,
                'attempted_steps': done, 'skipped_updates': skipped_updates, 'total_steps': updates,
                'windows_seen': seen, 'windows_total': len(windows),
                'windows_per_second': round(seen / max(elapsed, 1), 2),
                'mean_loss': round(float(loss_total) / batch_idx, 5),
                'peak_gpu_gib': round(torch.cuda.max_memory_allocated() / 2**30, 2),
            }
            write_json(output / 'status.json', progress)
            print(progress, flush=True)
        if done % args.checkpoint_every == 0:
            checkpoint(model, output, done - skipped_updates)
        if elapsed >= args.train_minutes * 60 or (args.max_steps and done >= args.max_steps):
            break
    return {
        'step': done - skipped_updates, 'planned_steps': updates,
        'skipped_updates': skipped_updates, 'windows_seen': seen,
        'windows': len(windows), 'complete_epoch': seen == len(windows),
        'seconds': round(time.monotonic() - begun, 1),
    }


def decode(margins, window, text, cap, predictions):
    length = len(window.ids)
    places = np.arange(length)[:, None] + np.arange(cap)[None, :]
    valid_end = places < length
    ends = np.minimum(places, length - 1)
    messages = np.asarray(window.messages)
    same = valid_end & (messages[:, None] >= 0) & (messages[:, None] == messages[ends])
    raw = margins[0, :length, None] + margins[1, ends]
    for decoder in DECODERS:
        keep = same
        if decoder == 'buyer':
            keep = same & np.asarray(window.buyer)[:, None]
        if not keep.any():
            continue
        scores = np.where(keep, raw, -np.inf)
        a, b = np.unravel_index(scores.argmax(), scores.shape)
        score = float(scores[a, b])
        current = predictions[decoder][window.row]
        if current is None or score > current[1]:
            left, right = window.offsets[a][0], window.offsets[ends[a, b]][1]
            predictions[decoder][window.row] = (text[left:right], score)


@torch.inference_mode()
def infer(model, rows, tokenizer, args, output, split):
    windows, contexts, _ = prepare(rows, tokenizer, args)
    loader = DataLoader(
        windows, batch_size=args.eval_batch, shuffle=False,
        collate_fn=lambda group: collate(group, tokenizer.pad_token_id, targets=False),
    )
    proposals = {decoder: [None] * len(rows) for decoder in DECODERS}
    scores = np.zeros((len(windows), 2, args.length), dtype=np.float16)
    window_rows = np.asarray([w.row for w in windows], dtype=np.int32)
    lengths = np.asarray([len(w.ids) for w in windows], dtype=np.int16)
    index = 0
    device = next(model.parameters()).device
    for ids, mask, batch in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            result = model(input_ids=ids.to(device), attention_mask=mask.to(device))
        logits = torch.stack((result.start_logits.float(), result.end_logits.float()), dim=1)
        logits = (logits - logits[:, :, :1]).cpu().numpy()
        for w, margins in zip(batch, logits, strict=True):
            scores[index, :, :len(w.ids)] = margins[:, :len(w.ids)]
            decode(margins, w, contexts[w.row], args.answer_tokens, proposals)
            index += 1
    np.savez_compressed(output / f'{split}_logits.npz', margins=scores, rows=window_rows, lengths=lengths)
    print(f'Evaluated {split}: {len(rows)} dialogues, {len(windows)} windows', flush=True)
    return proposals


def pick_threshold(rows, predictions):
    totals = Counter(row['vertical'] for row in rows if row['target'] != 'NONE')
    guesses, matches = Counter(), Counter()
    events = sorted((
        (proposal[1], row['vertical'], proposal[0] == row['target'])
        for row, proposal in zip(rows, predictions, strict=True) if proposal
    ), reverse=True)
    best = (-1, 0.0)
    for i, (score, group, hit) in enumerate(events):
        guesses[group] += 1
        matches[group] += hit
        if i + 1 < len(events) and events[i + 1][0] == score:
            continue
        f1 = sum(2 * matches[v] / max(1, guesses[v] + totals[v]) for v in VERTICALS) / len(VERTICALS)
        if f1 > best[0]:
            best = (f1, score)
    return best[1]


def exact_f1(rows, predictions, threshold):
    stats = {v: Counter() for v in VERTICALS}
    for row, proposal in zip(rows, predictions, strict=True):
        counts = stats[row['vertical']]
        gold = row['target']
        guess = proposal[0] if proposal and proposal[1] >= threshold else 'NONE'
        counts['T'] += gold != 'NONE'
        counts['P'] += guess != 'NONE'
        counts['C'] += guess == gold and gold != 'NONE'
    for counts in stats.values():
        counts['f1'] = 2 * counts['C'] / max(1, counts['T'] + counts['P'])
    return {'macro_f1': sum(c['f1'] for c in stats.values()) / len(stats), 'verticals': stats}


def run(args, output):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required for this run')
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    write_json(output / 'status.json', {'stage': 'loading'})
    rows, manifest = read_input(args.input)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    windows, _, skipped = prepare(rows['fit'], tokenizer, args, training=True)
    if not windows:
        raise ValueError('Empty training split')
    print(manifest, flush=True)
    print(f'{torch.cuda.get_device_name(0)}: {len(windows)} training windows, {skipped} positives without span labels', flush=True)
    model = AutoModelForQuestionAnswering.from_pretrained(args.model).to('cuda')
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    write_json(output / 'config.json', {**vars(args), 'input': str(args.input), 'out': str(args.out),
                                        'manifest': manifest, 'skipped_unaligned': skipped})
    training = train(model, windows, tokenizer, args, output)
    if not args.smoke:
        model.save_pretrained(output / 'model')
        tokenizer.save_pretrained(output / 'model')
    model.eval()
    write_json(output / 'status.json', {'stage': 'evaluating', 'training': training})
    calibration = infer(model, rows['cal'], tokenizer, args, output, 'cal')
    validation = infer(model, rows['val'], tokenizer, args, output, 'val')
    held = infer(model, rows['oof'], tokenizer, args, output, 'oof') if 'oof' in rows else None
    metrics = {}
    for decoder in DECODERS:
        threshold = pick_threshold(rows['cal'], calibration[decoder])
        metrics[decoder] = {
            'threshold': threshold,
            'val': exact_f1(rows['val'], validation[decoder], threshold),
        }
        if held is not None:
            metrics[decoder]['oof'] = exact_f1(rows['oof'], held[decoder], threshold)
    write_json(output / 'metrics.json', {'training': training, 'decoders': metrics})
    write_json(output / 'status.json', {'stage': 'complete', 'training': training})
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', default='ai-forever/ruRoberta-large')
    parser.add_argument('--length', type=int, default=384)
    parser.add_argument('--overlap', type=int, default=96)
    parser.add_argument('--answer-tokens', type=int, default=12)
    parser.add_argument('--microbatch', type=int, default=4)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--eval-batch', type=int, default=8)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--train-minutes', type=float, default=40)
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument('--checkpoint-every', type=int, default=250)
    parser.add_argument('--gradient-checkpointing', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Exercise the run without saving model weights')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    try:
        run(args, args.out)
    except Exception as error:
        write_json(args.out / 'status.json', {'stage': 'failed', 'error': type(error).__name__})
        traceback.print_exc()
        raise SystemExit(1)


if __name__ == '__main__':
    main()
