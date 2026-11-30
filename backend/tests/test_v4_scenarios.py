"""Content screen and scenarios for v4 reactions (plan 2026-11-26 Task 5)."""
import importlib.util
import json
from pathlib import Path

import pytest

from app.synth.scenarios import validate_scenario
from app.synth.sources import SourceText, to_scenario

SCREEN = Path(__file__).resolve().parents[2] / 'data' / 'synth' / 'v4' / 'screen.py'


def screen_module():
    spec = importlib.util.spec_from_file_location('screen_under_test', SCREEN)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def test_to_scenario():
    t = SourceText('tifu-1', 'tifu', 'i found my puppy chewing a packet.', {'split': 'eval', 'emotion': 'fear'})
    s = to_scenario(t)
    assert (s.id, s.category, s.text, s.instruction, s.tools, s.split) == ('tifu-1', 'v4_reaction', t.text, None, [], 'eval')
    assert s.factors == {'source': 'tifu'} and validate_scenario(s) == []


def test_screen_export_and_import(tmp_path):
    m = screen_module()
    cands = [SourceText(f't{i}', 'tifu', f'text {i}', {'split': 'train'}) for i in range(5)]
    shards = m.export_shards(cands, tmp_path, shard_size=2)
    assert len(shards) == 3 and json.loads(shards[0].read_text().splitlines()[0]) == {'id': 't0', 'text': 'text 0'}
    (tmp_path / 'verdicts.jsonl').write_text('\n'.join(json.dumps({'id': f't{i}', 'keep': i != 2, 'reason': ''}) for i in range(5)))
    kept = m.import_verdicts(cands, tmp_path / 'verdicts.jsonl')
    assert [t.id for t in kept] == ['t0', 't1', 't3', 't4']


def test_screen_import_rejects_unknown_ids(tmp_path):
    m = screen_module()
    cands = [SourceText('t0', 'tifu', 'x', {})]
    (tmp_path / 'v.jsonl').write_text(json.dumps({'id': 'nope', 'keep': True, 'reason': ''}))
    with pytest.raises(ValueError, match='unknown'):
        m.import_verdicts(cands, tmp_path / 'v.jsonl')
