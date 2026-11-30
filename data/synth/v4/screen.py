"""Claude content screen for v4 source texts (free; Claude labelers, few shards).

  cd backend && uv run python ../data/synth/v4/screen.py export     # candidates.jsonl -> screen/shard_NN.jsonl
  (labelers write screen/shard_NN.verdicts.jsonl: one {"id", "keep": true|false, "reason"} per row, same order)
  cd backend && uv run python ../data/synth/v4/screen.py import     # -> scenarios.jsonl (quotas applied to kept texts)

Drop: sexual content, slurs or hateful jokes, gore or cruelty for shock, texts that are not readable prose.
Keep: heavy but sincere topics (death, illness, fear, breakups) -- they teach gentle, well-timed reactions.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.synth.scenarios import scenario_to_json  # noqa: E402
from app.synth.sources import QUOTAS, SourceText, select, to_scenario  # noqa: E402

V4 = Path(__file__).resolve().parent
SCREENED = ('tifu', 'jokes', 'goemotions')  # Reddit-sourced; the crowdsourced/survey sources are kept as collected
RULES = __doc__.split('Drop:', 1)[1]


def read_candidates(path: Path) -> list[SourceText]:
    return [SourceText(**json.loads(l)) for l in path.read_text().splitlines() if l.strip()]


def export_shards(cands: list[SourceText], out_dir: Path, shard_size: int = 120) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(0, len(cands), shard_size):
        p = out_dir / f'shard_{i // shard_size:02d}.jsonl'
        p.write_text(''.join(json.dumps({'id': t.id, 'text': t.text}) + '\n' for t in cands[i:i + shard_size]))
        paths.append(p)
    (out_dir / 'rules.md').write_text('Screen each text. Drop:' + RULES)
    return paths


def import_verdicts(cands: list[SourceText], verdicts_path: Path) -> list[SourceText]:
    """The candidates whose verdict is keep, in candidate order; an unknown or missing id is an error."""
    v = {}
    for line in Path(verdicts_path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            v[row['id']] = bool(row['keep'])
    ids = {t.id for t in cands}
    unknown = set(v) - ids
    if unknown:
        raise ValueError(f'unknown ids in verdicts: {sorted(unknown)[:3]}')
    missing = ids - set(v)
    if missing:
        raise ValueError(f'{len(missing)} candidates have no verdict, e.g. {sorted(missing)[:3]}')
    return [t for t in cands if v[t.id]]


def main(argv: list[str]) -> int:
    cands = read_candidates(V4 / 'candidates.jsonl')
    if argv[:1] == ['export']:
        print(len(export_shards([t for t in cands if t.source in SCREENED], V4 / 'screen')), 'shards')
        return 0
    if argv[:1] == ['import']:
        merged = V4 / 'screen' / 'verdicts.jsonl'
        auto = ''.join(json.dumps({'id': t.id, 'keep': True, 'reason': 'not screened'}) + '\n'
                       for t in cands if t.source not in SCREENED)
        merged.write_text(''.join(p.read_text() for p in sorted((V4 / 'screen').glob('shard_*.verdicts.jsonl'))) + auto)
        kept = select(import_verdicts(cands, merged), QUOTAS, seed=0)
        (V4 / 'scenarios.jsonl').write_text(''.join(scenario_to_json(to_scenario(t)) + '\n' for t in kept))
        print('kept per source:', dict(Counter(t.source for t in kept)), '| eval:', sum(t.meta['split'] == 'eval' for t in kept))
        return 0
    print(__doc__)
    return 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
