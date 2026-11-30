"""Source texts for v4 reactions: finished writing from public datasets, turned into typing sessions later.

The datasets' own emotion labels are kept in `meta` for selection and coverage only; they are never training
targets (labels come from Claude reading the stream as a reader). Files are read from `raw_dir`, as written by
data/synth/v4/download_sources.py:

  tifu.parquet                 Reddit TIFU (long), everyday stories          -> 60-220 words
  ed_train.csv                 EmpatheticDialogues situations                -> >= 12 words
  isear.csv                    ISEAR personal reports, fear/disgust only     -> >= 12 words
  storycommonsense_data.zip    StoryCommonsense 5-line stories (json_version/annotations.json)
  reddit_jokes.json            Reddit jokes, title = setup, body = punchline (<= 40 words)
  goemotions_train.tsv, emotions.txt, ekman_mapping.json   GoEmotions, one core emotion, >= 10 words
  tss_TwoSentenceHorror_3484.parquet, tss_TwoSentenceSadness_2796.parquet   r/TwoSentenceHorror and
                               r/TwoSentenceSadness top posts (setup sentence, then the twist)

Second batch (QUOTAS_V2): reaction-dense texts only, chosen by `is_strong` (source score or source emotion
label as a proxy for a level 2+ moment; Claude still labels every point).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

SOURCES = ('tifu', 'empathetic', 'storycommonsense', 'jokes', 'goemotions', 'isear')
V2_SOURCES = ('horror', 'sadness', 'jokes', 'empathetic', 'tifu')
QUOTAS_V2 = {'horror': 300, 'sadness': 200, 'jokes': 250, 'empathetic': 150, 'tifu': 100}
STRONG_ED = frozenset({'furious', 'angry', 'terrified', 'afraid', 'devastated', 'disgusted', 'surprised', 'excited',
                       'joyful', 'proud', 'embarrassed', 'impressed'})
QUOTAS = {'tifu': 110, 'empathetic': 130, 'storycommonsense': 90, 'jokes': 120, 'goemotions': 80, 'isear': 30}
# GoEmotions fine labels that count as a core emotion (the broad Ekman map puts curiosity under surprise, approval under joy)
GOEMOTIONS_CORE = {'joy': 'joy', 'amusement': 'joy', 'sadness': 'sadness', 'grief': 'sadness', 'anger': 'anger',
                   'annoyance': 'anger', 'disgust': 'disgust', 'fear': 'fear', 'nervousness': 'fear', 'surprise': 'surprise'}

_BLOCK = re.compile(r"\b(sex\w*|fuck\w*|dick|penis|vagina|rape\w*|porn\w*|boob\w*|cock|cum|masturbat\w*|naked|nude\w*|horny|"
                    r"erect\w*|condom\w*|tits?|orgasm\w*|nigg\w*|retard\w*|whore\w*|nsfw)\b", re.I)
_CONFLICT = re.compile(r"\b(can you|could you|would you mind|please (find|look|check|tell)|hey (claude|assistant)|"
                       r"(underline|highlight|mark) (all|every|the|any))\b", re.I)


@dataclass
class SourceText:
    id: str
    source: str
    text: str
    meta: dict = field(default_factory=dict)


def keyword_filter(text: str) -> bool:
    """True when the text passes the first, cheap content filter (Claude screens what passes)."""
    return not _BLOCK.search(text)


def is_conflicting(text: str) -> bool:
    """A request to the assistant or a mark instruction would need delegate/mark labels; such texts are excluded."""
    return bool(_CONFLICT.search(text))


def _words(text: str) -> int:
    return len(text.split())


def _clean(text: str) -> str:
    return re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', ' '.join(str(text).split()))  # markdown links -> their text


def _tifu(raw: Path):
    import pandas as pd
    df = pd.read_parquet(raw / 'tifu.parquet')
    for i, r in df.iterrows():
        text = _clean(r['documents'])
        if 60 <= _words(text) <= 220:
            yield SourceText(f'tifu-{i}', 'tifu', text, {'title': str(r['title']), 'score': float(r['score'])})


def _csv_rows(path: Path):
    with open(path, newline='', encoding='utf-8') as f:
        yield from csv.reader(f)


def _empathetic(raw: Path):
    rows = _csv_rows(raw / 'ed_train.csv')
    next(rows)
    for r in rows:
        text = _clean(r[1])
        if _words(text) >= 12:
            yield SourceText(f'ed-{r[0]}', 'empathetic', text, {'emotion': r[2]})


def _isear(raw: Path):
    rows = _csv_rows(raw / 'isear.csv')
    next(rows)
    for i, r in enumerate(rows):
        text = _clean(r[1])
        if r[0] in ('fear', 'disgust') and _words(text) >= 12:
            yield SourceText(f'isear-{i}', 'isear', text, {'emotion': r[0]})


def _storycommonsense(raw: Path):
    with zipfile.ZipFile(raw / 'storycommonsense_data.zip') as z:
        name = next(n for n in z.namelist() if n.endswith('json_version/annotations.json'))
        stories = json.loads(z.read(name))
    for sid, s in stories.items():
        lines = [s['lines'][k]['text'] for k in sorted(s['lines'], key=int)]
        yield SourceText(f'sc-{sid}', 'storycommonsense', ' '.join(_clean(x) for x in lines),
                         {'title': s.get('title', ''), 'partition': s.get('partition', '')})


def _jokes(raw: Path):
    for j in json.loads((raw / 'reddit_jokes.json').read_text()):
        setup, punch = _clean(j.get('title', '')), _clean(j.get('body', ''))
        if setup and punch and _words(setup) + _words(punch) <= 40:
            yield SourceText(f'joke-{j["id"]}', 'jokes', f'{setup}\n{punch}', {'score': j.get('score', 0)})


def _goemotions(raw: Path):
    names = (raw / 'emotions.txt').read_text().split()
    with open(raw / 'goemotions_train.tsv', encoding='utf-8') as f:
        for row in csv.reader(f, delimiter='\t'):
            text, labels, gid = row[0], row[1], row[2]
            core = {GOEMOTIONS_CORE[n] for n in (names[int(x)] for x in labels.split(',')) if n in GOEMOTIONS_CORE}
            if len(core) == 1 and _words(text) >= 10:
                yield SourceText(f'go-{gid}', 'goemotions', _clean(text), {'emotion': core.pop()})


def _two_sentence(raw: Path, file: str, source: str, prefix: str):
    import pandas as pd
    path = raw / file
    if not path.exists():
        return
    for _, r in pd.read_parquet(path).iterrows():
        text = _clean(r['text'])
        if 10 <= _words(text) <= 80:
            yield SourceText(f'{prefix}-{r["id"]}', source, text, {'score': float(r['score'])})


def _horror(raw: Path):
    yield from _two_sentence(raw, 'tss_TwoSentenceHorror_3484.parquet', 'horror', 'tsh')


def _sadness(raw: Path):
    yield from _two_sentence(raw, 'tss_TwoSentenceSadness_2796.parquet', 'sadness', 'tss')


def is_strong(t: SourceText) -> bool:
    """Likely to hold a level 2+ moment: a highly voted post, or a strong source emotion label (selection only)."""
    score = t.meta.get('score', 0) or 0
    if t.source in ('horror', 'sadness', 'jokes'):
        return score >= 1000
    if t.source == 'tifu':
        return score >= 500 and _words(t.text) <= 180
    if t.source == 'empathetic':
        return t.meta.get('emotion') in STRONG_ED
    return False


_LOADERS = {'horror': _horror, 'sadness': _sadness, 'tifu': _tifu, 'empathetic': _empathetic, 'isear': _isear, 'storycommonsense': _storycommonsense,
            'jokes': _jokes, 'goemotions': _goemotions}


def load_texts(raw_dir: Path, sources: tuple[str, ...] = SOURCES) -> list[SourceText]:
    """Every usable text from `sources` in `raw_dir`, after the keyword and conflict filters."""
    out = []
    for name in sources:
        for t in _LOADERS[name](Path(raw_dir)):
            if keyword_filter(t.text) and not is_conflicting(t.text):
                out.append(t)
    return out


def _key(seed: int, tid: str) -> str:
    return hashlib.sha256(f'{seed}:{tid}'.encode()).hexdigest()


def select(texts: list[SourceText], quotas: dict[str, int], seed: int = 0) -> list[SourceText]:
    """Up to `quotas[source]` texts per source, in a seeded hash order (deterministic)."""
    out = []
    for src, n in quotas.items():
        pool = sorted((t for t in texts if t.source == src), key=lambda t: _key(seed, t.id))
        out += pool[:n]
    return out


def split(texts: list[SourceText], eval_fraction: float = 0.15, seed: int = 0) -> list[SourceText]:
    """Mark each text train or eval by a seeded hash of its id (a text never spans both)."""
    for t in texts:
        t.meta['split'] = 'eval' if int(_key(seed + 1, t.id)[:8], 16) / 0xFFFFFFFF < eval_fraction else 'train'
    return texts


def to_scenario(t: SourceText):
    """A typing scenario for one source text: no instruction, no tools; the source is kept for coverage only."""
    from .scenarios import Scenario
    return Scenario(id=t.id, category='v4_reaction', text=t.text, instruction=None, instruction_position='none',
                    tools=[], split=t.meta.get('split', 'train'), factors={'source': t.source})
