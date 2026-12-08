"""On-policy rollouts (plan 2026-12-02): the model acts in the simulator; every point asked, batched."""
import asyncio
import json
import math

from app.contracts import ACTIONS
from app.synth.dpo import rollout


class FakeModel:
    """Reacts with fear to 'brakes failed', otherwise idle; counts how many predictions run at once."""
    def __init__(self):
        self.live = self.peak = 0
        self.prompt_version = 'v4'

    async def prepare(self):
        pass

    def prefix(self, stream_text):
        return [stream_text]

    async def score_names(self, prefix):
        self.live += 1
        self.peak = max(self.peak, self.live)
        await asyncio.sleep(0)
        self.live -= 1
        cur = prefix[0].split('<current_text>')[-1]
        win = 'backchannel' if 'brakes failed' in cur and '"backchannel"' not in prefix[0] else 'idle'
        return [math.log(.9) if a == win else math.log(.02) for a in ACTIONS]

    async def complete(self, prefix, name):
        return '{"action": "backchannel", "emotion": "fear", "level": 3, "text": "oh no!!"}'


def scenarios(tmp_path, n=6):
    rows = [{'id': f'r{i}', 'category': 'dpo', 'text': f'we were driving home number {i}, and then the brakes failed and we slid.',
             'instruction': None, 'instruction_position': 'none', 'tools': [], 'split': 'train'} for i in range(n)]
    p = tmp_path / 's.jsonl'
    p.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    return p


def test_rollout_asks_every_point_batched_and_records_the_models_actions(tmp_path, monkeypatch):
    import app.synth.build as build
    monkeypatch.setattr(build, 'real_stream_counter', lambda: None)
    model = FakeModel()
    out = tmp_path / 'out'
    assert rollout.main(['--scenarios', str(scenarios(tmp_path)), '--out', str(out), '--concurrency', '4'], transport=model) == 0
    points = [json.loads(l) for l in (out / 'points.jsonl').read_text().splitlines()]
    log = [json.loads(l) for l in (out / 'rollout_log.jsonl').read_text().splitlines()]
    assert len(points) == len(log) and len(points) > 6 * 5  # every point of every session was asked
    reacted = [p for p in points if p['action']['action'] == 'backchannel']
    assert len(reacted) == 6 and all('brakes failed' in p['stream_text'] for p in reacted)
    assert 1 < model.peak <= 4  # sessions are predicted together, capped by --concurrency
    by_key = {x['key']: x for x in log}
    assert all(rollout.stream_key(p['stream_text']) in by_key for p in points)
    assert by_key[rollout.stream_key(reacted[0]['stream_text'])]['probs']['backchannel'] > .8


def test_an_unexecutable_action_is_logged_and_continues_as_idle(tmp_path, monkeypatch):
    import app.synth.build as build
    monkeypatch.setattr(build, 'real_stream_counter', lambda: None)

    class Speaks(FakeModel):
        async def score_names(self, prefix):
            return [math.log(.9) if a == 'respond' else math.log(.02) for a in ACTIONS]

        async def complete(self, prefix, name):
            return '{"action": "respond", "source": "lookup_0", "text": "hi"}'  # no lookup exists
    out = tmp_path / 'out'
    rollout.main(['--scenarios', str(scenarios(tmp_path, 1)), '--out', str(out)], transport=Speaks())
    log = [json.loads(l) for l in (out / 'rollout_log.jsonl').read_text().splitlines()]
    points = [json.loads(l) for l in (out / 'points.jsonl').read_text().splitlines()]
    assert all(not x['executed'] and x['raw']['action'] == 'respond' for x in log)
    assert all(p['action'] == {'action': 'idle'} for p in points)


def test_a_failed_request_stops_the_run_and_resume_finishes_it(tmp_path, monkeypatch):
    import app.synth.build as build
    import pytest
    monkeypatch.setattr(build, 'real_stream_counter', lambda: None)

    class Breaks(FakeModel):
        calls = 0

        async def score_names(self, prefix):
            Breaks.calls += 1
            if Breaks.calls == 8:
                raise ValueError('Prior request has uncertain billing; restart only after checking the provider session')
            return await super().score_names(prefix)
    out = tmp_path / 'out'
    sc = scenarios(tmp_path, 2)
    with pytest.raises(SystemExit, match='RESUME=1'):
        rollout.main(['--scenarios', str(sc), '--out', str(out)], transport=Breaks())
    log = [json.loads(l) for l in (out / 'rollout_log.jsonl').read_text().splitlines()]
    assert all(x['raw'] is not None for x in log)  # the failed round was not recorded
    assert rollout.main(['--scenarios', str(sc), '--out', str(out), '--resume'], transport=FakeModel()) == 0
    log = [json.loads(l) for l in (out / 'rollout_log.jsonl').read_text().splitlines()]
    points = [json.loads(l) for l in (out / 'points.jsonl').read_text().splitlines()]
    assert len(points) == len(log) and all(x['raw'] is not None for x in log)
