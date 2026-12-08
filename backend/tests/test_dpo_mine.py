"""Rule-mined DPO pairs (round 2)."""
from app.synth.dpo.mine import mine, mine_point, parse_point, parts_of
from app.synth.dpo.rollout import stream_key

RESULT = 'Fender introduced the Stratocaster in 1954.'
IDLE = {'action': 'idle'}


def ev(i, text, state='active'):
    return f'<stream_event index={i} t+0ms source=user state={state} revised=false>\n{text}\n</stream_event>\n'


def tool(i, lid='lookup_0', text=RESULT):
    return f'<stream_event index={i} t+0ms source=tool state=active revised=false tool_id={lid} status=ready>\n{text}\n</stream_event>\n'


def act(after, a):
    import json
    return f'<assistant_action after={after}>{json.dumps(a)}</assistant_action>\n'


def stream(body, current):
    return body + f'<current_text>\n{current}\n</current_text>\n<PREDICT_THIS_ACTION>'


SC = {'id': 's', 'text': 'When was the Stratocaster released? Need it for the placard. Sunburst goes front.',
      'tools': [{'result_text': RESULT}], 'factors': {'group': 'lookup', 'fate': 'stands', 'quality': 'answers'}}
DELEG = act(0, {'action': 'delegate', 'task': 'find when the Stratocaster was released', 'id': 'lookup_0'})


def test_parse_point_tracks_results_and_text_since():
    s = stream(ev(0, 'When was it?') + DELEG + tool(1) + ev(2, 'Need it,'), 'When was it? Need it,')
    p = parse_point(s)
    assert p.results['lookup_0'][1] == RESULT and p.typed_after['lookup_0'] == 'Need it,'
    assert not p.closed


def test_speak_on_topic_after_a_comma_but_not_mid_clause():
    parts = parts_of(SC, {})
    mid = stream(ev(0, 'When was the Stratocaster released?') + DELEG + tool(1) + ev(2, 'Need it'), 'x' * 40)
    assert mine_point(mid, IDLE, True, parts, {}) is None
    s = stream(ev(0, 'When was the Stratocaster released?') + DELEG + tool(1) + ev(2, 'Need it for the placard.'), 'x' * 60)
    counts = {}
    chosen, rule = mine_point(s, IDLE, True, parts, counts)
    assert rule == 'speak_on_topic' and chosen['source'] == 'lookup_0'
    mine_point(s, IDLE, True, parts, counts)
    assert mine_point(s, IDLE, True, parts, counts) is None  # at most SPEAK_POINTS per lookup


def test_speak_already_done_is_not_a_pair_and_withdrawn_parts_are_left_alone():
    s = stream(ev(0, 'q?') + DELEG + tool(1) + ev(2, 'Need it.'), 'x' * 50)
    assert mine_point(s, {'action': 'respond', 'source': 'lookup_0', 'text': 'It was 1954.'}, True, parts_of(SC, {}), {}) is None
    moved = {**SC, 'factors': {**SC['factors'], 'fate': 'moved_on'}}
    assert mine_point(s, IDLE, True, parts_of(moved, {}), {}) is None


def test_skip_once_the_user_is_into_the_next_part():
    a = {'id': 'a', 'text': 'When was the Stratocaster released?', 'tools': [{'result_text': RESULT}],
         'factors': {'fate': 'stands', 'quality': 'answers'}}
    b = {'id': 'b', 'text': 'Grocery list: eggs, milk, spinach and bread for the week.', 'tools': [], 'factors': {}}
    sc = {'id': 'j', 'text': a['text'] + ' ' + b['text'], 'tools': a['tools'], 'factors': {'group': 'long', 'from': ['a', 'b']}}
    parts = parts_of(sc, {'a': a, 'b': b})
    assert parts[1].start == len(a['text']) + 1
    cur = a['text'] + ' Grocery list: eggs, milk,'
    s = stream(ev(0, a['text']) + DELEG + tool(1) + ev(2, 'Grocery list: eggs, milk,'), cur)
    counts = {}
    chosen, rule = mine_point(s, IDLE, True, parts, counts)
    assert rule == 'skip_moved' and chosen['action'] == 'skip'
    assert mine_point(s, IDLE, True, parts, counts) is None  # once per lookup while the model idles
    chosen, rule = mine_point(s, {'action': 'respond', 'source': 'lookup_0', 'text': '1954'}, True, parts, counts)
    assert rule == 'skip_moved'  # but every stale speak is a pair


def test_not_executable_sadness_wait_joke_early_unparseable():
    parts = parts_of(SC, {})
    pending = stream(ev(0, 'When was it?') + DELEG + ev(1, 'Need it.'), 'When was it? Need it.')
    bad = {'action': 'respond', 'source': 'lookup_0', 'text': '1954'}
    assert mine_point(pending, bad, False, parts, {}) == ({'action': 'idle'}, 'not_executable')
    react = {'id': 'r', 'text': 'My dog passed away last month and I miss him.', 'tools': [], 'factors': {'group': 'react'}}
    sad = {'action': 'backchannel', 'emotion': 'sadness', 'level': 3, 'text': "oh, I'm so sorry"}
    s = stream(ev(0, 'My dog passed away last month and'), 'My dog passed away last month and')
    assert mine_point(s, sad, True, parts_of(react, {}), {}) == ({'action': 'idle'}, 'sadness_wait')
    s_end = stream(ev(0, 'My dog passed away last month.'), 'My dog passed away last month.')
    assert mine_point(s_end, sad, True, parts_of(react, {}), {}) is None
    joke = {'id': 'k', 'text': 'Why did the scarecrow win? Because he was outstanding in his field.', 'tools': [],
            'factors': {'group': 'joke'}}
    joy = {'action': 'backchannel', 'emotion': 'joy', 'level': 2, 'text': 'ha'}
    s = stream(ev(0, 'Why did the scarecrow win?'), 'Why did the scarecrow win?')
    assert mine_point(s, joy, True, parts_of(joke, {}), {}) == ({'action': 'idle'}, 'joke_early')
    full = joke['text']
    assert mine_point(stream(ev(0, full), full), joy, True, parts_of(joke, {}), {}) is None
    assert mine_point(s, None, False, parts_of(joke, {}), {}) is None


def test_mine_runs_over_points_with_the_log():
    s = stream(ev(0, 'q?') + DELEG + tool(1) + ev(2, 'Need it.'), 'x' * 50)
    pts = [{'session_id': 's', 'index': 3, 'stream_text': s}]
    log = {stream_key(s): {'raw': IDLE, 'executed': True}}
    out = mine(pts, log, {'s': SC}, {}, stream_key)
    assert [(c['key'], c['rule']) for c in out] == [('s|3', 'speak_on_topic')]
