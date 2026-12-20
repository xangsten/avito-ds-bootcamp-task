"""Build the private Kaggle input for one fold. The archive contains raw chats."""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

from sklearn.model_selection import StratifiedKFold, train_test_split

from dialogues import clean_train, load

SEED = 42


def split_indices(train):
    strata = [f"{row['vertical']}/{row['target'] != 'NONE'}" for row in train]
    pool, calibration = train_test_split(
        list(range(len(train))), test_size=0.12, stratify=strata, random_state=SEED,
    )
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [
        ([pool[i] for i in fit], [pool[i] for i in held])
        for fit, held in splitter.split(pool, [strata[i] for i in pool])
    ]
    return folds, calibration


def continuation_plan(folds):
    # Entries index the rows already in the first fold's private fit + oof CSVs.
    first_fit, first_oof = folds[0]
    position = {row: i for i, row in enumerate(first_fit + first_oof)}
    return {
        'seed': SEED,
        'row_count': len(position),
        'folds': {
            str(i): {'fit': [position[j] for j in fit], 'oof': [position[j] for j in oof]}
            for i, (fit, oof) in enumerate(folds, 1)
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=Path('data'))
    parser.add_argument('--fold', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--plan-out', type=Path)
    args = parser.parse_args()
    if args.out is None and args.plan_out is None:
        parser.error('specify --out, --plan-out, or both')
    rows = load(args.data)
    train, removed = clean_train(rows['train'], rows['val'] + rows['test'])
    folds, calibration = split_indices(train)
    if args.plan_out is not None:
        args.plan_out.parent.mkdir(parents=True, exist_ok=True)
        args.plan_out.write_text(json.dumps(continuation_plan(folds), separators=(',', ':')), encoding='utf-8')
    if args.out is None:
        return
    fit, held = folds[args.fold - 1]
    partitions = {
        'fit': [train[i] for i in fit],
        'oof': [train[i] for i in held],
        'cal': [train[i] for i in calibration],
        'val': rows['val'],
    }
    manifest = {
        'seed': SEED, 'fold': args.fold, 'excluded_train': removed,
        'partitions': {name: len(split) for name, split in partitions.items()},
    }
    fields = ['chat_id', 'vertical', 'payload', 'target']
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.out, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for name, split in partitions.items():
            output = io.StringIO(newline='')
            writer = csv.DictWriter(output, fieldnames=fields, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(split)
            archive.writestr(f'{name}.csv', output.getvalue().encode('utf-8'))
        archive.writestr('manifest.json', json.dumps(manifest))
    print(manifest)


if __name__ == '__main__':
    main()
