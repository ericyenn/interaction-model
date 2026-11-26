"""The teacher rules are the v3 rules; the retired v2 rules survive only as their hash."""

from app.schema import system_prompt
from app.synth.batch_labeler import write_rules
from app.synth.labeler import TEACHER_RULES, TEACHER_RULES_HASH, V2_RULES_HASH


def test_v3_rules_cover_spec():
    r = TEACHER_RULES
    for phrase in ('Hold', 'another person', 'quoted question', 'rhetorical question', 'self-directed factual question',
                   'contradicts', 'skip > respond > delegate > mark', '"source": "lookup_0"', 'Tiebreak'):
        assert phrase in r, phrase
    assert 'integrate' not in r
    assert 'already answered or withdrawn in the text where it first appears' in r
    assert '- Questions:' not in r


def test_marking_section_kept():
    assert 'lists EVERY currently visible unmarked target' in TEACHER_RULES
    assert 'um, umm, uh, uhh, er, erm, ah, hmm, hmmm, mm, "you know", "I mean"' in TEACHER_RULES


def test_hashes():
    assert V2_RULES_HASH == '781fc8021419a06c'
    assert TEACHER_RULES_HASH != V2_RULES_HASH


def test_rules_file_uses_v3_prompt(tmp_path):
    write_rules(tmp_path / 'rules.md')
    assert (tmp_path / 'rules.md').read_text() == system_prompt('v3') + '\n' + TEACHER_RULES
