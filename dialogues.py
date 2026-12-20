"""Read and deduplicate raw data, and propose buyer-side price substrings."""
import collections
import csv
import json
import re
from dataclasses import dataclass

# Deliberately permissive; candidate boundaries are evaluated, not assumed gold.
SEP = r'[ \u00a0\u202f]'
NUM = rf'\d+(?:(?:[.,]\d+)|(?:{SEP}+\d{{3}}(?!\d)))*'
SUFFIX = r'(?:тысяч(?:а|и|у|ей)?|тыщ(?:а|и|у)?|тыс\.?|млрд\.?|миллион(?:а|ов)?|млн\.?|мил\.?|лям(?:а|ов)?|руб(?:лей|ля|ль)?\.?|р\.?|т\.?[ \u00a0]*р\.?|т\.?|[кk]|₽|\$|€|доллар(?:а|ов)?|евро|бакс(?:а|ов)?)'
NUM_RE = re.compile(r'(?<!\d)'+NUM)
SUFFIX_RE = re.compile(r'(?i)'+SEP+r'*'+SUFFIX+r'(?![а-яёa-z])')
PLACEHOLDER = re.compile(r'<[^<>\n]+>')
WORD_RE = re.compile(r'[а-яё]+', re.I)
WORD_NUMBER = re.compile(r'(?i)(?:нол[ьья]|нул[ья]|один|одна|одну|дв[ае]|три|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|тр[её]хсот|двухсот|полтора|полторы|пол|пару|сотк[ауи]|десятк[ауи]|полтинник|пят[её]рк[ауи]|единичк[ауи]|двестиписят|миллион|милион|мильон|лям|лямон|лимон|тыс|тыщ[ауи]|тысяч[ауи]?|полмиллиона|цены|млн|руб(?:лей|ля|ль)?|доллар(?:а|ов)?|т|чик)(?:а|ов)?')
@dataclass(frozen=True)
class Candidate:
    i:int
    a:int
    b:int
    text:str
    greedy:bool

def candidates(messages, buyer_only=True, words=True, expanded=True):
    out=[]
    for i,m in enumerate(messages):
        if buyer_only and m['side']: continue
        s=m['text']; hidden=[(x.start(),x.end()) for x in PLACEHOLDER.finditer(s)]
        def add(a,b,greedy=False):
            if a<b and not any(a<y and b>x for x,y in hidden):
                out.append(Candidate(i,a,b,s[a:b],greedy))
        for x in NUM_RE.finditer(s):
            a,b=x.span(); ends=[b]; stop=b
            for _ in range(2):
                suf=SUFFIX_RE.match(s, stop)
                if not suf:break
                stop=suf.end(); ends.append(stop)
                if s[stop-1]=='.':ends.append(stop-1)
            start=a
            if a and s[a-1] in '₽$€':start=a-1
            add(start,stop,True)
            if expanded:
                for e in ends:
                    add(a,e); add(start,e)
                # Grouped numbers may actually be distinct numbers; offer components.
                for part in re.finditer(r'\d+',s[a:b]):
                    if part.start() or part.end()!=b-a:
                        add(a+part.start(),a+part.end())
        if words:
            ws=list(WORD_RE.finditer(s))
            for j,x in enumerate(ws):
                if not WORD_NUMBER.fullmatch(x.group()):continue
                for k in range(j,min(j+6,len(ws))):
                    z=ws[k]
                    if not WORD_NUMBER.fullmatch(z.group()):break
                    if k>j and not re.fullmatch(SEP+'+',s[ws[k-1].end():z.start()]):break
                    add(x.start(),z.end())
    # Preserve the greedy bit for identical spans.
    return list({(c.i,c.a,c.b):c for c in sorted(out,key=lambda c:c.greedy)}.values())


def load(d):
    rows={}
    for name in ('train','val','test'):
        with (d/(name+'.csv')).open(encoding='utf-8',newline='') as f: rows[name]=list(csv.DictReader(f))
        for r in rows[name]:r['messages']=json.loads(r['payload'])
    return rows


def payload_key(row):
    """Order and speaker are significant. Casing and whitespace affect exact labels."""
    return tuple(
        (message['side'], ' '.join(message['text'].casefold().split()))
        for message in row['messages']
    )


def clean_train(train, evaluation):
    """Group transitively by chat ID and normalized payload before pruning duplicates."""
    parent = list(range(len(train)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen = {}
    evaluation_ids = {row['chat_id'] for row in evaluation}
    evaluation_payloads = {payload_key(row) for row in evaluation}
    keys = [payload_key(row) for row in train]
    for index, (row, key) in enumerate(zip(train, keys, strict=True)):
        for signature in (row['chat_id'], key):
            previous = seen.setdefault(signature, index)
            parent[root(index)] = root(previous)

    groups = collections.defaultdict(list)
    for index in range(len(train)):
        groups[root(index)].append(index)

    clean = []
    removed = collections.Counter()
    for group in groups.values():
        if any(train[i]['chat_id'] in evaluation_ids or keys[i] in evaluation_payloads for i in group):
            removed['evaluation_overlap'] += len(group)
        elif len({(train[i]['vertical'], train[i]['target']) for i in group}) > 1:
            removed['conflicting_group'] += len(group)
        else:
            # Prefer a row which still contains its raw gold after equivalent normalization.
            best = max(
                group,
                key=lambda i: sum(
                    train[i]['target'] in m['text'] and not m['side']
                    for m in train[i]['messages']
                ),
            )
            clean.append(train[best])
            removed['redundant_group_members'] += len(group) - 1
    return clean, removed
