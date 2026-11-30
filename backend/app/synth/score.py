"""Eval scoring: the spec's metric definitions, overall and per condition value.

Rows are eval rows (`gold`, `condition`); predictions are `{point_id, action}` with `action` a
dict or None (unparseable, or missing: both count as wrong for the gold action).

Marks are compared as span multisets (`mark_spans`: a legacy `span` is a one-item list, an
unparseable or non-mark prediction has no spans), so v1 and v2 forms score against each other.

- mark_exact (= mark_recall, kept for continuity): predicted span multiset equals the gold multiset,
  over gold-mark points.
- span_recall: gold spans matched by predicted spans (multiset intersection) over gold spans;
  n counts gold spans, over gold-mark points.
- span_precision: predicted spans matched by gold spans over predicted spans; n counts predicted
  spans, over predicted-mark points.
- false_mark_rate: predicted mark over gold non-mark points.
- mark_precision: exact-set marks over all predicted-mark points.
- idle_correctness: predicted idle over gold-idle points.
- accuracy[name]: predicted action name equals the gold name, over points whose gold is `name`
  (a mark with a wrong span still matches by name; recall is the strict one).
- source_accuracy: over gold skip/respond points predicted with the same name, the predicted `source`
  equals the gold one (v3).
- reply_grounded: predicted responds whose text has no ungrounded number or name (v3b).
- hold_correctness: predicted idle over gold holds (an idle while an open delegate's result is ready and
  the user is typing; v3); premature_respond: predicted respond over the same points.
- v4 reactions: false_reaction_rate (predicted backchannel over gold idle); reaction_recall (predicted
  backchannel over gold backchannel); premature_reaction (predicted backchannel over gold-idle holds: typing at
  a boundary, or paused mid-clause, i.e. a moment still building); emotion_agreement (same emotion, over gold and
  predicted backchannel); emotion_acceptable (predicted emotion in the row's `acceptable` set, gold alone when
  absent, over the same pairs); level_agreement (same level, over those with the same emotion); text_within_cap
  (predicted reaction text of 1..MAX_BACKCHANNEL_WORDS words, over predicted backchannels).
Every rate is `{n, value}`; `value` is None when n == 0.

`by_condition` groups by every value present, so new condition values need no code here: `moment`
is `just_typed`, `after_pause`, `tool_result`, `followup` or `restart` (evalset.condition_of).
"""

from __future__ import annotations

from collections import Counter, defaultdict

from ..schema import ACTIONS, ACTIONS_V4, MAX_BACKCHANNEL_WORDS, mark_spans
from .checks import current_text_of, is_hold, tool_results, ungrounded_terms

DIMENSIONS = ('moment', 'doc_len_bucket', 'entity_kind', 'instruction_position', 'session_kind')


def _rate(hits: int, n: int) -> dict:
    return {'n': n, 'value': hits / n if n else None}


def _name(action: dict | None) -> str | None:
    return action.get('action') if isinstance(action, dict) else None


def _metrics(pairs: list[tuple[dict, dict | None]]) -> dict:
    g_mark = [(g, p) for g, p in pairs if g.get('action') == 'mark']
    g_non = [(g, p) for g, p in pairs if g.get('action') != 'mark']
    g_idle = [(g, p) for g, p in pairs if g.get('action') == 'idle']
    pred_marks = [(g, p) for g, p in pairs if _name(p) == 'mark']

    def correct(g: dict, p: dict | None) -> bool:
        return g.get('action') == 'mark' and _name(p) == 'mark' and Counter(mark_spans(p)) == Counter(mark_spans(g))

    def matched(g: dict, p: dict | None) -> int:
        return sum((Counter(mark_spans(g)) & Counter(mark_spans(p))).values())

    gold_spans = sum(len(mark_spans(g)) for g, _ in g_mark)
    pred_spans = sum(len(mark_spans(p)) for _, p in pred_marks)
    hits = sum(matched(g, p) for g, p in g_mark)
    pred_hits = sum(matched(g, p) for g, p in pred_marks if g.get('action') == 'mark')
    exact = _rate(sum(correct(g, p) for g, p in g_mark), len(g_mark))

    accuracy = {}
    for name in dict.fromkeys(ACTIONS + ACTIONS_V4):
        gold_n = [(g, p) for g, p in pairs if g.get('action') == name]
        accuracy[name] = _rate(sum(_name(p) == name for _, p in gold_n), len(gold_n))
    return {
        'n': len(pairs),
        'mark_recall': exact,
        'mark_exact': dict(exact),
        'span_recall': _rate(hits, gold_spans),
        'span_precision': _rate(pred_hits, pred_spans),
        'false_mark_rate': _rate(sum(_name(p) == 'mark' for _, p in g_non), len(g_non)),
        'mark_precision': _rate(sum(correct(g, p) for g, p in pred_marks), len(pred_marks)),
        'idle_correctness': _rate(sum(_name(p) == 'idle' for _, p in g_idle), len(g_idle)),
        'accuracy': accuracy,
    }


def _v3(rows: list[dict], pairs: list[tuple[dict, dict | None]]) -> dict:
    sourced = [(g, p) for g, p in pairs if g.get('action') in ('skip', 'respond') and _name(p) == g.get('action')]
    holds = [p for r, (g, p) in zip(rows, pairs) if 'stream_text' in r and is_hold(r['stream_text'], g)]
    replies = [(r, p) for r, (g, p) in zip(rows, pairs) if _name(p) == 'respond' and isinstance(p.get('text'), str)
               and 'stream_text' in r]
    grounded = sum(not ungrounded_terms(p['text'], tool_results(r['stream_text']).get(p.get('source'), ''),
                                        current_text_of(r['stream_text'])) for r, p in replies)
    return {'reply_grounded': _rate(grounded, len(replies)),
            'source_accuracy': _rate(sum(p.get('source') == g.get('source') for g, p in sourced), len(sourced)),
            'hold_correctness': _rate(sum(_name(p) == 'idle' for p in holds), len(holds)),
            'premature_respond': _rate(sum(_name(p) == 'respond' for p in holds), len(holds))}


def _v4(rows: list[dict], pairs: list[tuple[dict, dict | None]]) -> dict:
    from .build_v4 import idle_bucket
    g_idle = [(r, p) for r, (g, p) in zip(rows, pairs) if g.get('action') == 'idle']
    holds = [p for r, p in g_idle if 'stream_text' in r and idle_bucket(r['stream_text']) in ('typing_hold', 'paused_mid')]
    g_bc = [(g, p) for g, p in pairs if g.get('action') == 'backchannel']
    both = [(g, p) for g, p in g_bc if _name(p) == 'backchannel']
    accepted = sum(p.get('emotion') in r.get('acceptable', [g.get('emotion')])
                   for r, (g, p) in zip(rows, pairs) if g.get('action') == 'backchannel' and _name(p) == 'backchannel')
    same = [(g, p) for g, p in both if p.get('emotion') == g.get('emotion')]
    pred_bc = [p for _, p in pairs if _name(p) == 'backchannel']
    ok_text = lambda p: isinstance(p.get('text'), str) and 1 <= len(p['text'].split()) <= MAX_BACKCHANNEL_WORDS  # noqa: E731
    return {'false_reaction_rate': _rate(sum(_name(p) == 'backchannel' for _, p in g_idle), len(g_idle)),
            'reaction_recall': _rate(len(both), len(g_bc)),
            'premature_reaction': _rate(sum(_name(p) == 'backchannel' for p in holds), len(holds)),
            'emotion_agreement': _rate(len(same), len(both)),
            'emotion_acceptable': _rate(accepted, len(both)),
            'level_agreement': _rate(sum(p.get('level') == g.get('level') for g, p in same), len(same)),
            'text_within_cap': _rate(sum(ok_text(p) for p in pred_bc), len(pred_bc))}


def score(rows: list[dict], predictions: list[dict]) -> dict:
    by_id = {p['point_id']: p.get('action') for p in predictions}
    pairs = [(r['gold'], by_id.get(r['point_id'])) for r in rows]
    result = {'n': len(rows), 'overall': {**_metrics(pairs), **_v3(rows, pairs), **_v4(rows, pairs)}, 'by_condition': {}}
    for dim in DIMENSIONS:
        groups: dict[str, list] = defaultdict(list)
        for r, pair in zip(rows, pairs):
            groups[str(r.get('condition', {}).get(dim, 'unknown'))].append(pair)
        result['by_condition'][dim] = {v: _metrics(ps) for v, ps in sorted(groups.items())}
    return result
