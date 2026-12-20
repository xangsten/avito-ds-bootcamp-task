"""Normalize candidate amounts for ranking while preserving the original span."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
import math
import re
import unicodedata

from number_parser import parse_number
from price_parser import Price
from words2numsrus import NumberExtractor

RUB, USD, EUR = 1, 2, 3
CURRENCY = {
    RUB: r'₽|руб(?:л(?:ь|я|ей|ям|ями|ях))?\.?|р\.?',
    USD: r'\$|usd|долл?\.?|доллар(?:а|ов)?|бакс(?:а|ов)?',
    EUR: r'€|eur|евро',
}
SYMBOLS = {'₽': RUB, '$': USD, '€': EUR}
CURRENCY_TAIL = [
    (code, re.compile(rf'(?:{pattern})$')) for code, pattern in CURRENCY.items()
]

SCALE_TEXT = {
    10**9: r'млрд\.?|миллиард(?:а|ов)?',
    10**6: r'млн\.?|мил\.?|миллион(?:а|ов)?|мильон(?:а|ов)?|лям(?:а|ов)?|лимон(?:а|ов)?',
    10**3: r'тысяч(?:а|и|у|ей|е)?|тыщ(?:а|и|у)?|тыс\.?|т\.?\s*р\.?|т\.?|[кk]',
    100: r'сотен|сотнь|сотни',
}
SCALE_TAIL = [
    (scale, re.compile(rf'(?<![а-яёa-z])(?:{pattern})$')) for scale, pattern in SCALE_TEXT.items()
]
SCALE_MARKERS = re.compile(
    r'(?<![а-яёa-z])(?:' + '|'.join(SCALE_TEXT.values()) + r')(?![а-яёa-z])'
)
DIGITS = re.compile(r'[0-9]+(?:[ ,.][0-9]+)*')
SPACED_DIGITS = re.compile(r'[0-9]{1,3}(?: [0-9]{3})+(?:[.,][0-9]+)?')
AMBIGUOUS_SEPARATOR = re.compile(r'[1-9][0-9]{0,2}([.,])[0-9]{3}')
WORDS = re.compile(r'[а-яё]+(?:[ -][а-яё]+)*')
MILLION_TAIL = re.compile(r'(?<![а-яёa-z])(?:млн\.?|миллион(?:а|ов)?|лям(?:а|ов)?)\s+(.+)$')
HALF = {'полтысячи': 500, 'полтыщи': 500, 'полмиллиона': 500000, 'полляма': 500000}
SLANG = {
    'полтинник': (50, 50000), 'сотка': (100, 100000), 'сотку': (100, 100000),
    'пятерка': (5, 5000), 'пятерку': (5, 5000),
}
AMOUNT_FEATURES = (
    'log_amount', 'log_alternative', 'currency', 'source', 'explicit_scale', 'ambiguous',
    'comparable_distinct_amounts', 'larger_comparable_amounts', 'log_distance_from_max',
    'equal_comparable_candidates', 'parsed_candidates', 'has_amount',
)


@dataclass(frozen=True)
class Amount:
    value: Decimal | None = None
    alternate: Decimal | None = None
    currency: int = 0
    source: int = 0
    explicit_scale: bool = False


@lru_cache(maxsize=1)
def word_extractor():
    return NumberExtractor()


def split_currency(text):
    prefix = SYMBOLS.get(text[:1], 0)
    if prefix:
        text = text[1:].lstrip()
    suffixes = [(match.start(), code) for code, pattern in CURRENCY_TAIL if (match := pattern.search(text))]
    if suffixes:
        start, currency = min(suffixes)
        return text[:start].rstrip(), currency if prefix in (0, currency) else -1
    return text, prefix


def take_scale(text):
    for scale, pattern in SCALE_TAIL:
        match = pattern.search(text)
        if match:
            return text[:match.start()].rstrip(), scale
    return text, 1


def numeric_value(text, scale=1):
    if not DIGITS.fullmatch(text) or (' ' in text and not SPACED_DIGITS.fullmatch(text)):
        return None, None
    if match := AMBIGUOUS_SEPARATOR.fullmatch(text):
        separator = match[1]
        other = ',' if separator == '.' else '.'
        decimal_value = Price.fromstring(text, decimal_separator=separator).amount * scale
        grouped_value = Price.fromstring(text, decimal_separator=other).amount * scale
        return (grouped_value, decimal_value) if scale == 1 else (decimal_value, grouped_value)
    value = Price.fromstring(text).amount
    return (value * scale if value is not None else None), None


def word_value(text):
    if text in {'полтора', 'полторы'}:
        return Decimal('1.5')
    if text in {'пара', 'пару'}:
        return Decimal(2)
    if not WORDS.fullmatch(text):
        return None
    half = text.endswith(' с половиной')
    value = parse_number(text.removesuffix(' с половиной'), language='ru')
    return Decimal(value) + (Decimal('0.5') if half else 0) if value is not None else None


def contextual_alternative(text, value):
    """Keep both readings of million-plus-small-tail shorthand."""
    match = MILLION_TAIL.search(text)
    if match is None or value is None:
        return None
    tail = value % 10**6
    if 0 < tail < 1000 and not SCALE_MARKERS.search(match[1]):
        return value - tail + tail * 1000
    return None


@lru_cache(maxsize=65536)
def normalize_amount(raw):
    text = ' '.join(unicodedata.normalize('NFKC', raw).casefold().replace('ё', 'е').split())
    text, currency = split_currency(text.rstrip('.?!,;:'))
    if currency < 0:
        return Amount()
    if text in HALF:
        return Amount(Decimal(HALF[text]), currency=currency, source=2, explicit_scale=True)
    if text in SLANG:
        primary, alternate = SLANG[text]
        return Amount(Decimal(primary), Decimal(alternate), currency, 2)

    body, scale = take_scale(text)
    if not body and text in {'тысяча', 'тыща', 'миллион', 'мильон', 'лям', 'миллиард'}:
        return Amount(Decimal(scale), currency=currency, source=2, explicit_scale=True)
    value, alternate = numeric_value(body, scale)
    if value is not None:
        return Amount(value, alternate, currency, 1, scale != 1)

    value = word_value(text)
    if value is not None:
        return Amount(value, contextual_alternative(text, value), currency, 2, bool(SCALE_MARKERS.search(text)))
    if scale != 1 and not SCALE_MARKERS.search(body) and (value := word_value(body)) is not None:
        return Amount(value * scale, currency=currency, source=2, explicit_scale=True)

    # The grouped extractor understands mixed amounts, but can split decimal digits.
    if SCALE_MARKERS.search(text) and not re.search(r'[0-9][.,][0-9]', text):
        converted = word_extractor().replace_groups(text)
        value, alternate = numeric_value(converted)
        if value is not None:
            ambiguous = contextual_alternative(text, value)
            return Amount(value, alternate if ambiguous is None else ambiguous, currency, 3, True)
    return Amount(currency=currency)


def amount_features(texts):
    values = [normalize_amount(text) for text in texts]
    comparable = defaultdict(Counter)
    for amount in values:
        if amount.value is not None and amount.alternate is None:
            comparable[amount.currency or RUB][amount.value] += 1
    count = sum(amount.value is not None for amount in values)
    features = []
    for amount in values:
        trusted = amount.value is not None and amount.alternate is None
        peers = comparable[amount.currency or RUB] if trusted else {}
        log_value = math.log1p(amount.value) if amount.value is not None else math.nan
        alt = math.log1p(amount.alternate) if amount.alternate is not None else math.nan
        features.append([
            log_value, alt, amount.currency, amount.source, int(amount.explicit_scale),
            int(amount.alternate is not None), len(peers),
            sum(value > amount.value for value in peers),
            math.log1p(max(peers)) - log_value if peers else math.nan,
            peers.get(amount.value, 0), count, int(amount.value is not None),
        ])
    none = [math.nan, math.nan, 0, 0, 0, 0, 0, 0, math.nan, 0, count, 0]
    return features, none
