"""Maps a parsed trained-model action onto the editor's Action contract.

The model names text by quoting it (`span`); the editor needs UTF-16 offsets.
Anything that cannot be mapped exactly raises ValueError, so the decision is
shown as failed instead of guessed.
"""
from typing import Any

from pydantic import ValidationError

from .contracts import Action, utf16_len
from .schema import MAX_SPANS, is_landing_place, mark_spans


def _mark_actions(parsed: dict[str, Any], text: str, marks: list[dict],
                  keep_marked: bool = False) -> tuple[list[Action], list[str]]:
    """One Action per span (`spans`, or the legacy `span`), each on the next unmarked occurrence.

    Occurrences taken by earlier entries of the same decision count as taken, so a string
    listed twice needs two unmarked occurrences. Spans that cannot be placed are dropped with
    a reason; raises ValueError when the mark is malformed or no span can be placed.

    With `keep_marked`, an entry with no free occurrence that lands exactly on an existing mark
    (same range, not claimed by an earlier entry) is returned as an Action at that range instead of
    dropped: the model re-marked a span that is already marked (after a restart the stream no longer
    shows it). The controller records it without an effect.
    """
    raw = parsed.get('spans', parsed.get('span'))
    if isinstance(raw, list) and len(raw) > MAX_SPANS:
        raise ValueError(f'Mark lists more than {MAX_SPANS} spans')
    spans = mark_spans(parsed)
    if not spans:
        raise ValueError('Mark span must be nonempty text')
    category = parsed['kind']
    if not isinstance(category, str) or not category:
        raise ValueError('Mark kind must be nonempty text')
    taken = [(m['start'], m['end']) for m in marks if isinstance(m.get('start'), int) and isinstance(m.get('end'), int)]
    existing, claimed = set(taken), set()
    actions: list[Action] = []
    dropped: list[str] = []
    for span in spans:
        found, exact = False, None
        i = text.find(span)
        while i != -1:
            if not is_landing_place(text, i, i + len(span)):
                i = text.find(span, i + 1)
                continue
            found = True
            start = utf16_len(text[:i])
            end = start + utf16_len(span)
            if not any(start < e and s < end for s, e in taken):  # overlap counts as taken
                taken.append((start, end))
                actions.append(Action(kind='mark', start=start, end=end, quote=span, category=category))
                break
            if exact is None and (start, end) in existing and (start, end) not in claimed:
                exact = (start, end)
            i = text.find(span, i + 1)
        else:
            if keep_marked and exact is not None:
                claimed.add(exact)
                actions.append(Action(kind='mark', start=exact[0], end=exact[1], quote=span, category=category))
                continue
            # The stream joins chunks with single spaces, so a span crossing a newline or
            # a double space in the editor text lands here too.
            dropped.append('Mark span is already marked' if found else 'Mark span does not occur in the text')
    if not actions:
        raise ValueError(dropped[0])
    return actions, dropped


def _delegate(parsed: dict[str, Any]) -> Action:
    args = parsed['args']
    query = args.get('query') if isinstance(args, dict) else None
    if not isinstance(query, str):
        raise ValueError('Delegate needs a text args.query')
    return Action(kind='delegate', query=query)


def relocate_mark(text: str, quote: str, near: int, marks: list[dict], suppressions: list[dict]) -> tuple[int, int]:
    """UTF-16 (start, end) of `quote` in `text`, nearest to `near`, skipping occurrences
    already marked (or pending) and undo-suppressed ones.

    Used when a mark was decided on an older revision. Raises ValueError when the
    word is gone or every occurrence is already taken.
    """
    if not quote:
        raise ValueError('Marked word is no longer in the text')
    taken = {(m.get('start'), m.get('end')) for m in marks}
    found, candidates = False, []
    i = text.find(quote)
    while i != -1:
        if not is_landing_place(text, i, i + len(quote)):
            i = text.find(quote, i + 1)
            continue
        found = True
        start = utf16_len(text[:i])
        end = start + utf16_len(quote)
        suppressed = any(x['start'] == start and x['quote'].strip() == quote.strip() for x in suppressions)
        if (start, end) not in taken and not suppressed:
            candidates.append((abs(start - near), start, end))
        i = text.find(quote, i + 1)
    if not found:
        raise ValueError('Marked word is no longer in the text')
    if not candidates:
        raise ValueError('Every occurrence of the marked word is already marked or undone')
    _, start, end = min(candidates)
    return start, end


def lookup_alias(tools: list[dict], tool_id: str) -> str:
    """The training-style id (`lookup_<i>`) the model sees for a tool: its index in the
    session's append-only tool list. An id not in the list is returned unchanged."""
    index = next((i for i, t in enumerate(tools) if t.get('id') == tool_id), None)
    return tool_id if index is None else f'lookup_{index}'


def resolve_lookup(tools: list[dict], ref: Any) -> dict | None:
    """The tool a model reference names: a raw tool id, else a `lookup_<i>` alias."""
    tool = next((t for t in tools if t.get('id') == ref), None)
    if tool is None and isinstance(ref, str) and ref.startswith('lookup_') and ref[7:].isdigit():
        index = int(ref[7:])
        tool = tools[index] if index < len(tools) else None
    return tool


def _integrate(parsed: dict[str, Any], tools: list[dict]) -> Action:
    tool = resolve_lookup(tools, parsed['source'])
    if tool is None:
        raise ValueError('Integrate names an unknown tool')
    lookup_id = tool['id']
    if not tool.get('sources'):
        raise ValueError('Integrate names a tool with no sources')
    return Action(kind='integrate', destination='card', lookup_id=lookup_id,
                  source_id=tool['sources'][0]['id'], text=parsed['text'])


def _skip(parsed: dict[str, Any], tools: list[dict]) -> Action:
    tool = next((t for t in reversed(tools) if t.get('state') in ('pending', 'ready')), None)
    if tool is None:
        raise ValueError('No pending or ready tool to skip')
    return Action(kind='skip', lookup_id=tool['id'], reason=str(parsed['reason']))


def to_action(parsed: dict[str, Any], text: str, marks: list[dict], tools: list[dict]) -> Action:
    """`parsed` comes from model_schema.parse_action; `tools` are Tool dumps, oldest first."""
    try:
        return _to_action(parsed, text, marks, tools)
    except ValidationError:
        # Pydantic messages echo the model's output; keep the reason short and key-free.
        raise ValueError('Model action does not fit the action contract') from None


def _v3_action(parsed: dict[str, Any], tools: list[dict]) -> Action:
    """v3 delegate (`task`), skip and respond (each names its delegate by `source`)."""
    kind = parsed['action']
    if kind == 'delegate':
        task = parsed.get('task')
        if not isinstance(task, str) or not task.strip():
            raise ValueError('Delegate needs a text task')
        return Action(kind='delegate', query=task)
    tool = resolve_lookup(tools, parsed.get('source'))
    if tool is None:
        raise ValueError('Action names an unknown lookup')
    if kind == 'skip':
        return Action(kind='skip', lookup_id=tool['id'], reason=str(parsed['reason']))
    return Action(kind='respond', lookup_id=tool['id'], text=str(parsed['text']))


def _backchannel(parsed: dict[str, Any]) -> Action:
    return Action(kind='backchannel', emotion=parsed['emotion'], level=parsed['level'], text=parsed['text'])


def to_actions(parsed: dict[str, Any], text: str, marks: list[dict], tools: list[dict],
               version: str = 'v2') -> tuple[list[Action], list[str]]:
    """The Actions of a parsed model action and the reasons for dropped mark spans.

    A mark gives one Action per placeable span, in order, including spans that are already marked
    at exactly that range (`_mark_actions` with `keep_marked`); other actions give exactly one.
    """
    try:
        if parsed.get('action') == 'mark':
            return _mark_actions(parsed, text, marks, keep_marked=True)
        if version == 'v4' and parsed.get('action') == 'backchannel':
            return [_backchannel(parsed)], []
        if version in ('v3', 'v4'):
            if parsed.get('action') in ('delegate', 'skip', 'respond'):
                return [_v3_action(parsed, tools)], []
            return [_to_action(parsed, text, marks, tools)], []
        return [_to_action(parsed, text, marks, tools)], []
    except ValidationError:
        raise ValueError('Model action does not fit the action contract') from None


def _to_action(parsed: dict[str, Any], text: str, marks: list[dict], tools: list[dict]) -> Action:
    kind = parsed['action']
    if kind == 'idle':
        return Action(kind='idle')
    if kind == 'mark':
        return _mark_actions(parsed, text, marks)[0][0]
    if kind == 'delegate':
        return _delegate(parsed)
    if kind == 'integrate':
        return _integrate(parsed, tools)
    if kind == 'skip':
        return _skip(parsed, tools)
    if kind == 'respond':
        return Action(kind='respond', text=parsed['text'])
    raise ValueError('Unknown action')
