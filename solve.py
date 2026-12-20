"""Train the Avito price extractor or generate the Stepik answer.csv."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from catboost import CatBoostClassifier
from huggingface_hub import snapshot_download
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

from qa_reranker import oof_candidates, prepare_candidates, rerank
from submission import read_test, select_prices, write_answer
from train_qa import SEED, VERTICALS, exact_f1, infer, pick_threshold, read_input, write_json


BASE_MODEL = 'ai-forever/ruRoberta-large'
BASE_REVISION = '5192d06'
ROOT = Path(__file__).resolve().parent
QA_ARGS = argparse.Namespace(length=384, overlap=96, answer_tokens=12, eval_batch=16, normalized_amount=True)


def command(script, *args):
    subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], check=True)


def fold_paths(root):
    return [root / f'fold{i}' for i in range(1, 6)]


def fit(args):
    if args.reuse_folds is None and not torch.cuda.is_available():
        raise RuntimeError('A CUDA GPU is required to fine-tune RuRoBERTa')
    inputs = args.work_dir / 'inputs'
    plan = inputs / 'folds.json'
    fold1 = inputs / 'fold1.zip'
    command('prepare_fold.py', '--data', args.data, '--fold', 1, '--out', fold1, '--plan-out', plan)
    folds = fold_paths(args.reuse_folds or args.work_dir / 'folds')
    if args.reuse_folds is None:
        pretrained = args.qa_model or snapshot_download(
            BASE_MODEL, revision=BASE_REVISION,
            allow_patterns=['config.json', 'vocab.json', 'merges.txt', 'pytorch_model.bin'],
        )
        for i, folder in enumerate(folds, 1):
            source = inputs / f'fold{i}.zip'
            if i != 1:
                command('prepare_fold.py', '--data', args.data, '--fold', i, '--out', source)
            print(f'Training fold {i}/5', flush=True)
            command('train_qa.py', '--input', source, '--out', folder, '--model', pretrained,
                    '--microbatch', 8, '--accumulation', 2, '--eval-batch', 16)

    rows, _ = read_input(fold1)
    assignments = json.loads(plan.read_text(encoding='utf-8'))['folds']
    tokenizer = AutoTokenizer.from_pretrained(folds[0] / 'model', local_files_only=True, use_fast=True)
    features, labels, sizes, _ = oof_candidates(rows, assignments, folds, tokenizer, QA_ARGS)
    model = CatBoostClassifier(
        loss_function='Logloss', iterations=350, depth=5, learning_rate=0.07,
        random_seed=SEED, thread_count=4, allow_writing_files=False, verbose=100,
    )
    model.fit(features, labels)

    scores = {}
    cover = {}
    for split in ('cal', 'val'):
        matrix, texts, _, cover[split] = prepare_candidates(rows[split], folds, tokenizer, QA_ARGS, split)
        scores[split] = rerank(model, matrix, texts)
    threshold = pick_threshold(rows['cal'], scores['cal'])
    stats = {}
    for split in ('cal', 'val'):
        prices = select_prices(scores[split], threshold)
        scored = [(price, 0.0) if price != 'NONE' else None for price in prices]
        stats[split] = exact_f1(rows[split], scored, 0.0)
    output = args.work_dir / 'reranker'
    output.mkdir(parents=True, exist_ok=True)
    model.save_model(str(output / 'catboost.cbm'))
    write_json(output / 'policy.json', {
        'variants': {'global': {'thresholds': dict.fromkeys(VERTICALS, threshold), **stats}},
        'oof_dialogues': len(sizes), 'candidate_rows': len(labels), 'coverage': cover,
    })
    print(f'Validation macro-F1: {stats["val"]["macro_f1"]:.6f}', flush=True)


def predict(args):
    rows = read_test(args.test)
    weights = fold_paths(args.folds or args.work_dir / 'folds')
    logits = fold_paths(args.logits_dir or args.work_dir / 'test-logits')
    tokenizer = AutoTokenizer.from_pretrained(weights[0] / 'model', local_files_only=True, use_fast=True)
    if args.logits_dir is None:
        device = torch.device(args.device)
        if device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Use --device cpu or existing logits via --logits-dir.')
        for folder, target in zip(weights, logits, strict=True):
            target.mkdir(parents=True, exist_ok=True)
            qa = AutoModelForQuestionAnswering.from_pretrained(folder / 'model', local_files_only=True).to(device)
            infer(qa.eval(), rows, tokenizer, QA_ARGS, target, 'test')
            del qa
    model = CatBoostClassifier()
    reranker = args.reranker or args.work_dir / 'reranker'
    model.load_model(str(reranker / 'catboost.cbm'))
    policy = json.loads((reranker / 'policy.json').read_text(encoding='utf-8'))
    thresholds = policy['variants']['global']['thresholds']
    if len(set(thresholds.values())) != 1:
        raise ValueError('Expected one shared NONE threshold')
    features, texts, _, _ = prepare_candidates(rows, logits, tokenizer, QA_ARGS, 'test')
    prices = select_prices(rerank(model, features, texts), thresholds[VERTICALS[0]])
    write_answer(args.output, rows, prices)
    print(f'Validated {len(rows)} rows in {args.output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    training = commands.add_parser('fit')
    training.add_argument('--data', type=Path, required=True)
    training.add_argument('--work-dir', type=Path, required=True)
    training.add_argument('--qa-model', type=Path, help='Local original RuRoBERTa-large checkpoint')
    training.add_argument('--reuse-folds', type=Path, help='Existing fold1…fold5 QA runs for these same inputs')
    prediction = commands.add_parser('predict')
    prediction.add_argument('--test', type=Path, required=True)
    prediction.add_argument('--work-dir', type=Path, required=True)
    prediction.add_argument('--output', type=Path, default=Path('answer.csv'))
    prediction.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    prediction.add_argument('--folds', type=Path, help='Existing fold1…fold5 QA checkpoints')
    prediction.add_argument('--reranker', type=Path, help='Existing CatBoost and policy directory')
    prediction.add_argument('--logits-dir', type=Path, help='Cached fold1…fold5 test logits for the same CSV and row order')
    args = parser.parse_args()
    (fit if args.command == 'fit' else predict)(args)


if __name__ == '__main__':
    main()
