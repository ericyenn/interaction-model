"""raw/ -> scenarios_v3.jsonl: third, reaction-dense top-up (jokes, TwoSentenceHorror, strong EmpatheticDialogues),
never reusing a text from scenarios.jsonl or scenarios_v2.jsonl. Batch 2 lost ~40-70% of jokes and horror posts to
the content screen (identity humor, sexual jokes, suicide, child harm, abuse), so these sources get a stricter
keyword pre-filter here; Claude still screens and labels every point (free).

  cd backend && uv run python ../data/synth/v4/make_candidates_v3.py
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.sources import is_strong, load_texts, select, split, to_scenario  # noqa: E402

QUOTAS_V3 = {'jokes': 300, 'horror': 250, 'empathetic': 250}
IDENTITY = (r"black|white|mexican\w*|jew\w*|muslim\w*|islam\w*|christian\w*|jesus|god|priest|church|catholic\w*|"
            r"buddh\w*|hindu\w*|gay|lesbian\w*|trans\w*|asian\w*|chinese|japanese|indian\w*|irish|polish|french|"
            r"african\w*|arab\w*|terroris\w*|redneck\w*|ghetto|women|woman|wife|wives|girlfriend|feminis\w*|"
            r"blonde\w*|hooker\w*|stripper\w*|prostitut\w*|midget\w*|blind|deaf|retard\w*|autis\w*|hitler|nazi\w*|"
            r"holocaust|9/11|isis|trump|clinton|obama|bernie|politic\w*")
SEXUAL = r"anal|bj|blow ?job|oral|sperm|semen|virgin\w*|bra|breast\w*|pussy|balls|viagra|stds?|aids|lube|69|bang\w*|thong\w*"
HARM = (r"suicid\w*|kill (my|him|her)self|hang(ed|ing)? (my|him|her)self|noose|self.harm|overdos\w*|molest\w*|rap(e|ed|ist)|"
        r"abus\w*|pedo\w*|incest|baby|babies|newborn|infant|toddler|child\w*|daughter\w*|son|kids?|miscarri\w*|"
        r"abort\w*|torture\w*|slit|chainsaw|cannibal\w*|corpse\w*|dismember\w*")
STRICT = {'jokes': re.compile(rf"\b({IDENTITY}|{SEXUAL}|{HARM})\b", re.I),
          'horror': re.compile(rf"\b({HARM}|{SEXUAL}|{IDENTITY})\b", re.I)}

V4 = Path(__file__).resolve().parent
used = {json.loads(l)['id'] for f in ('scenarios.jsonl', 'scenarios_v2.jsonl')
        for l in (V4 / f).read_text().splitlines() if l.strip()}
texts = [t for t in load_texts(V4 / 'raw', tuple(QUOTAS_V3)) if is_strong(t) and t.id not in used
         and not (t.source in STRICT and STRICT[t.source].search(t.text))]
print('strong, unused, pre-filtered:', dict(Counter(t.source for t in texts)))
picked = split(select(texts, QUOTAS_V3, seed=3), eval_fraction=0.15, seed=3)
rows = [json.dumps({'id': s.id, 'category': s.category, 'text': s.text, 'instruction': None,
                    'instruction_position': 'none', 'tools': [], 'noise': {}, 'split': s.split, 'factors': s.factors},
                   ensure_ascii=False) for s in map(to_scenario, picked)]
(V4 / 'scenarios_v3.jsonl').write_text('\n'.join(rows) + '\n')
print('scenarios_v3:', dict(Counter(t.source for t in picked)), '| eval:', sum(t.meta['split'] == 'eval' for t in picked))
