import pytest
from pydantic import ValidationError
from app.contracts import Action, Snapshot, validate_span


def test_unknown_action_and_invalid_range_are_rejected():
    with pytest.raises(ValidationError):
        Action(kind='shell', query='anything')
    with pytest.raises(ValidationError):
        Action(kind='mark', start=5, end=2, quote='um')


def test_emoji_boundaries_and_exact_occurrence():
    text = '😀 um and um'
    assert validate_span(text, 3, 5, 'um')
    assert validate_span(text, 10, 12, 'um')
    assert not validate_span(text, 1, 3, 'um')
    assert not validate_span(text, 3, 5, 'uh')


def test_oversized_document_is_rejected():
    with pytest.raises(ValidationError):
        Snapshot(text='😀' * 4001)
