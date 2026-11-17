from app.model_schema import PREDICT_MARKER
from app.synth.evalmatch import match_rows

IDLE = {'action': 'idle'}


def mark(*spans):
    return {'action': 'mark', 'kind': 'filler', 'spans': list(spans), 'style': 'highlight'}


def row(pid, text, gold, moment='just_typed', prior=''):
    stream = (f'<stream_event index=0 t+0ms source=user state=active revised=false>\n{text}\n</stream_event>\n'
              f'{prior}<current_text>\n{text}\n</current_text>\n{PREDICT_MARKER}')
    sid = pid.split(':')[0]
    return {'point_id': pid, 'session_id': sid, 'stream_text': stream, 'gold': gold, 'condition': {'moment': moment}}


def test_rows_match_by_session_and_text_although_indices_shifted():
    old = [row('s:0', 'so um ok', mark('um')), row('s:1', 'so um ok uh', IDLE),
           row('s:2', 'so um ok uh', IDLE, 'after_pause'), row('s:3', 'gone text', IDLE), row('t:0', 'other', IDLE)]
    new = [row('s:0', 'so um ok', {'spans': ['um'], 'style': 'highlight', 'kind': 'filler', 'action': 'mark'}),
           row('s:1', 'so um ok', IDLE, 'followup', prior='<assistant_action after=0>{}</assistant_action>\n'),
           row('s:2', 'so  um ok\nuh', mark('uh')),  # same text after whitespace normalisation; the gold changed
           row('s:3', 'so um ok uh', IDLE, 'after_pause'),
           row('t:0', 'other', IDLE), row('u:0', 'brand new', IDLE)]
    res = match_rows(old, new)
    pairs = lambda k: [(p['old']['point_id'], p['new']['point_id']) for p in res[k]]  # noqa: E731
    assert pairs('same') == [('s:0', 's:0'), ('s:2', 's:3'), ('t:0', 't:0')]
    assert pairs('changed') == [('s:1', 's:2')]
    assert [r['point_id'] for r in res['new']] == ['s:1', 'u:0']
    assert [r['point_id'] for r in res['missing']] == ['s:3']
