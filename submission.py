"""Finalize exact buyer substrings and validate the Stepik CSV."""
from collections import Counter
import csv
import json
from pathlib import Path
import tempfile

FIELDS = ('chat_id', 'target_price')


def select_prices(proposals, threshold):
    values = []
    for proposal in proposals:
        if proposal is None or proposal[1] < threshold:
            values.append('NONE')
            continue
        price = proposal[0].strip().rstrip('?').rstrip()
        values.append(price or 'NONE')
    return values


def validate_answer(path, rows, prices):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream, strict=True)
        if tuple(next(reader)) != FIELDS:
            raise ValueError(f'Unexpected CSV header in {path.name}')
        actual = list(reader)
    expected = [[row['chat_id'], price] for row, price in zip(rows, prices, strict=True)]
    if actual != expected:
        raise ValueError(f'CSV readback mismatch for {path.name}')
    for row, price in zip(rows, prices, strict=True):
        if not price or price != price.strip():
            raise ValueError('Empty or padded price in answer')
        if price != 'NONE' and not any(
            not message['side'] and price in message['text'] for message in json.loads(row['payload'])
        ):
            raise ValueError('Predicted price is absent from the source buyer messages')


def write_answer(path, rows, prices):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode='w', encoding='utf-8', newline='', dir=path.parent, delete=False,
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows((row['chat_id'], price) for row, price in zip(rows, prices, strict=True))
        temporary = Path(stream.name)
    try:
        validate_answer(temporary, rows, prices)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def summarize(rows, prices):
    positives = Counter(row['vertical'] for row, price in zip(rows, prices, strict=True) if price != 'NONE')
    return {'predicted_prices': sum(positives.values()), 'by_vertical': positives}


def read_test(path):
    with path.open(encoding='utf-8', newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'chat_id', 'vertical', 'payload'}.issubset(reader.fieldnames or ()):
            raise ValueError('Missing test dialog columns')
        rows = list(reader)
    identifiers = [row['chat_id'] for row in rows]
    if not identifiers or not all(identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError('Test chat IDs must be nonempty and unique')
    return rows
