"""Wire contracts; editor offsets are UTF-16 code units, not Python indices."""
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field, model_validator, field_validator

ACTIONS = ('idle', 'mark', 'delegate', 'skip', 'respond', 'backchannel')  # the names the trained model is scored on (v4)
# integrate stays a valid kind only for the fixture demo and recorded sessions; it is no longer scored
ActionName = Literal['idle', 'mark', 'delegate', 'integrate', 'skip', 'respond', 'backchannel']
EMOTIONS = ('joy', 'sadness', 'anger', 'disgust', 'fear', 'surprise')


def uid() -> str:
    return uuid4().hex


def utf16_len(text: str) -> int:
    return len(text.encode('utf-16-le')) // 2


def validate_span(text: str, start: int, end: int, quote: str) -> bool:
    try:
        raw = text.encode('utf-16-le')
        return 0 <= start < end <= len(raw) // 2 and raw[start * 2:end * 2].decode('utf-16-le') == quote
    except (UnicodeError, ValueError):
        return False


class Model(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    schema_version: Literal[1] = 1


class Source(Model):
    id: str
    title: str
    url: str
    excerpt: str = Field(max_length=1000)

    @field_validator('url')
    @classmethod
    def http_source(cls, value):
        from urllib.parse import urlparse
        if urlparse(value).scheme not in ('http', 'https'):
            raise ValueError('Sources must be HTTP(S) links')
        return value


class Tool(Model):
    id: str = Field(default_factory=uid)
    query: str
    state: Literal['pending', 'ready', 'failed', 'skipped', 'surfaced'] = 'pending'
    sources: list[Source] = Field(default_factory=list, max_length=5)
    reason: str = ''
    provenance: Literal['fixture', 'brave', 'model'] = 'fixture'
    answer: str = Field(default='', max_length=1000)  # v3: the answer agent's one-sentence result
    context_revision: int = 0
    context_prompt_version: int = 0
    context_text: str = ''


class Suppression(Model):
    start: int
    end: int
    quote: str
    prompt_version: int


class Snapshot(Model):
    session_id: str = ''
    event_id: int = 0
    revision: int = Field(default=0, ge=0)
    prompt_version: int = Field(default=0, ge=0)
    generation: int = 0
    text: str = ''
    # prompt, prompt_version and answered_prompt_version are inert since the one-box
    # page; kept so recorded sessions and app.datagen still validate.
    prompt: str = Field(default='', max_length=2000)
    typing: bool = False
    mode: Literal['live', 'paused'] = 'paused'
    tools: list[Tool] = Field(default_factory=list)
    marks: list[dict] = Field(default_factory=list)
    undo_suppressions: list[Suppression] = Field(default_factory=list)
    answered_prompt_version: int | None = None

    @model_validator(mode='after')
    def check_text(self):
        if utf16_len(self.text) > 8000:
            raise ValueError('Document limit is 8,000 UTF-16 units')
        return self


class Action(Model):
    kind: ActionName
    destination: Literal['document', 'card'] | None = None
    start: int | None = Field(default=None, ge=0)
    end: int | None = Field(default=None, ge=0)
    quote: str = ''
    category: str = ''
    replacement: str = ''
    query: str = Field(default='', max_length=600)
    lookup_id: str = ''
    source_id: str = ''
    text: str = Field(default='', max_length=2000)
    reason: str = ''
    emotion: str = ''
    level: int | None = None

    @model_validator(mode='after')
    def check_action(self):
        if self.kind == 'mark' or (self.kind == 'integrate' and self.destination == 'document'):
            if self.start is None or self.end is None or self.end <= self.start or not self.quote:
                raise ValueError('A text action needs an exact nonempty range and quote')
        if self.kind == 'integrate' and self.destination is None:
            raise ValueError('Integration needs an explicit destination')
        if self.kind == 'delegate' and (not self.query.strip() or len(self.query.split()) > 75):
            raise ValueError('Lookup requires a bounded query')
        if self.kind == 'respond' and not self.text.strip():
            raise ValueError('Response must contain text')
        if self.kind == 'backchannel' and (self.emotion not in EMOTIONS or self.level not in (2, 3) or not self.text.strip()):
            raise ValueError('A reaction needs an emotion, a level of 2 or 3 and text')
        if self.kind in ('skip', 'integrate') and (self.kind == 'skip' or self.destination == 'card') and not self.lookup_id:
            raise ValueError('Tool action requires lookup_id')
        return self


class Scores(Model):
    logprobs: dict[str, float]
    probabilities: dict[str, float]
    outside_mass: float
    provenance: Literal['fixture', 'tinker']


class Decision(Model):
    id: str = Field(default_factory=uid)
    snapshot: Snapshot
    scores: Scores | None = None
    selected_action: ActionName | None = None
    action: Action | None = None
    actions: list[Action] = Field(default_factory=list)  # a mark decision's spans, one Action each; action is the first
    outcome: str = 'pending'
    reason: str = ''
    latency_ms: float = 0
    provenance: Literal['fixture', 'tinker'] = 'fixture'
    stream_text: str = ''  # the exact stream the trained policy was given; '' when no model call was made


class Effect(Model):
    id: str = Field(default_factory=uid)
    decision_id: str
    revision: int
    prompt_version: int
    generation: int
    action: Action
    manual: bool = False


class EffectAck(Model):
    applied: bool
    resulting_revision: int
    reason: str = ''


class InputEvent(Model):
    text: str
    revision: int = Field(ge=0)
    # Legacy prompt-bar fields: accepted from older pages, ignored by the controller.
    prompt: str = Field(default='', max_length=2000)
    prompt_version: int = Field(default=0, ge=0)
    typing: bool = False
    undo_suppressions: list[Suppression] = Field(default_factory=list)

    @model_validator(mode='after')
    def bounded(self):
        Snapshot(text=self.text)
        return self


class Card(Model):
    id: str
    text: str = Field(max_length=2000)
    source: Source | None = None
    query: str = ''  # v3 reply: the lookup task it answers
    kind: str = ''  # 'reply' or 'backchannel' (v4: one utterance type, so a single live voice is a UI change later)
    emotion: str = ''
    level: int | None = None
    group: str = ''  # cards said together (a speak plus the other waiting answers) share a group


class SessionRecord(Model):
    id: str
    source: Literal['fixture', 'tinker']
    snapshot: Snapshot
    decisions: list[Decision] = Field(default_factory=list, max_length=10000)
    effects: list[Effect] = Field(default_factory=list)
    cards: list[Card] = Field(default_factory=list)
    status: str = ''
    busy: bool = False
    last_event: int = 0
    stream: dict = Field(default_factory=dict)  # StreamBuilder.to_json()
    pending_marks: dict = Field(default_factory=dict)  # mark decisions whose effects await the editor


class RecordedEvent(Model):
    id: int = Field(ge=0)
    kind: str
    payload: dict
    created_at: str = ''
