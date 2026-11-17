"""Deterministic examples, never presented as live model behavior.

The page has one text box, so the fixture infers the instruction from the text:
the first line that starts with "underline/mark/flag/highlight" (optionally after
"please"), names "filler" or "animal", and is not inside quotation marks. The
instruction line itself is never marked. Scores are illustrative (provenance
'fixture'); fixture mode never calls the network.
"""
import asyncio
import math
import re
from .contracts import Action, Decision, utf16_len
from .tinker_policy import normalize_scores

FILLERS = r'\b(?:basically|actually|literally|um|uh|you know|sort of|kind of)\b'
ANIMALS = r'\b(?:quokka|kestrel|wombat|cat|dog|otter|fox|rabbit|tiger)\b'
INSTRUCTION = re.compile(r'^(?:please\s+)?(?:underline|mark|flag|highlight)\b', re.I)
QUOTES = '"“”'


def find_instruction(text):
    """(category, start, end) of the instruction line in `text`, or None."""
    offset = 0
    inside = False  # an odd number of quotation marks precedes this line
    for line in text.split('\n'):
        stripped = line.strip()
        lowered = stripped.lower()
        if not inside and INSTRUCTION.match(stripped):
            category = 'filler' if 'filler' in lowered else 'animal' if 'animal' in lowered else None
            if category:
                return category, offset, offset + len(line)
        inside ^= sum(line.count(q) for q in QUOTES) % 2 == 1
        offset += len(line) + 1
    return None


class FixturePolicy:
    async def decide(self,s):
        await asyncio.sleep(.08)
        action=Action(kind='idle')
        instruction=find_instruction(s.text)
        if instruction:
            category,line_start,line_end=instruction
            pattern=FILLERS if category=='filler' else ANIMALS
            for m in re.finditer(pattern,s.text,re.I):
                if line_start<=m.start()<line_end:
                    continue
                start,end=utf16_len(s.text[:m.start()]),utf16_len(s.text[:m.end()])
                if any(x.start==start and x.quote.startswith(m.group()) for x in s.undo_suppressions):
                    continue
                if any(x.get('start')==start and x.get('end')==end and x.get('quote')==m.group() for x in s.marks):
                    continue
                action=Action(kind='mark',start=start,end=end,quote=m.group(),category=category)
                break
        if action.kind=='idle':
            ready=next((t for t in s.tools if t.state=='ready'),None)
            if ready:
                if '1969' in s.text or ready.context_text and ready.context_text not in s.text:
                    action=Action(kind='skip',lookup_id=ready.id,reason='The writer supplied the answer or moved on')
                elif ready.sources:
                    source=ready.sources[0]
                    action=Action(kind='integrate',destination='card',lookup_id=ready.id,source_id=source.id,text=source.excerpt)
            elif re.search(r"(?:can't remember|cannot remember|blanking|not sure)",s.text,re.I) and not s.tools:
                action=Action(kind='delegate',query='What year did Apollo 11 land on the Moon?')
        values=[math.log(.8 if name==action.kind else .03) for name in ('idle','mark','delegate','integrate','skip','respond')]
        return Decision(snapshot=s.model_copy(deep=True),scores=normalize_scores(values,'fixture'),selected_action=action.kind,action=action,provenance='fixture',latency_ms=80)
