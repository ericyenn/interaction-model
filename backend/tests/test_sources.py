"""Source texts for v4 reactions (plan 2026-11-26 Task 4). Tiny on-disk fixtures, no network."""
import csv
import json
import zipfile

import pandas as pd
import pytest

from app.synth import sources as S


@pytest.fixture
def raw(tmp_path):
    long = ' '.join(['word'] * 80)
    pd.DataFrame({'documents': [f'i found my puppy chewing a packet. {long}', 'too short'], 'title': ['puppy', 'x'],
                  'tldr': ['', ''], 'score': [900.0, 900.0], 'ups': [1.0, 1.0], 'num_comments': [1.0, 1.0],
                  'upvote_ratio': [1.0, 1.0]}).to_parquet(tmp_path / 'tifu.parquet')
    with open(tmp_path / 'ed_train.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['', 'situation', 'emotion'])
        w.writerow([0, 'My grandfather passed away and I found out weeks after the funeral had already happened.', 'devastated'])
        w.writerow([1, 'Short one.', 'sad'])
    with open(tmp_path / 'isear.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['emotion', 'content', 'x'])
        w.writerow(['fear', 'A drunkard barged into the room where my friend and I were hiding from him late at night.', ''])
        w.writerow(['joy', 'I passed the exam and everyone at home was proud of me for weeks.', ''])
    story = {'s1': {'partition': 'train', 'title': 'Goats', 'lines': {str(i): {'text': f'Line {i} of the story.', 'characters': {}} for i in range(1, 6)}}}
    with zipfile.ZipFile(tmp_path / 'storycommonsense_data.zip', 'w') as z:
        z.writestr('json_version/annotations.json', json.dumps(story))
    (tmp_path / 'reddit_jokes.json').write_text(json.dumps([
        {'id': 'j1', 'title': 'Why are the Irish so rich?', 'body': 'Their capital is always Dublin.', 'score': 5000},
        {'id': 'j2', 'title': 'Long joke', 'body': ' '.join(['x'] * 80), 'score': 5000}]))
    (tmp_path / 'emotions.txt').write_text('anger\ndisgust\njoy\nneutral\ncuriosity\n')
    (tmp_path / 'ekman_mapping.json').write_text(json.dumps({'anger': ['anger'], 'disgust': ['disgust'], 'joy': ['joy'], 'surprise': ['curiosity']}))
    with open(tmp_path / 'goemotions_train.tsv', 'w') as f:
        f.write('This referee is honestly the worst I have ever seen in my whole life\t0\tg1\n')
        f.write('I wonder what time the shop opens on a sunday morning around here\t4\tg2\n')
    return tmp_path


def test_each_loader_shape(raw):
    texts = S.load_texts(raw)
    by = {}
    for t in texts:
        by.setdefault(t.source, []).append(t)
        assert t.id and t.text.strip()
    assert set(by) == {'tifu', 'empathetic', 'isear', 'storycommonsense', 'jokes', 'goemotions'}
    assert len(by['tifu']) == 1 and len(by['empathetic']) == 1 and len(by['jokes']) == 1
    assert by['jokes'][0].text == 'Why are the Irish so rich?\nTheir capital is always Dublin.'
    assert [t.meta['emotion'] for t in by['isear']] == ['fear']  # ISEAR: fear and disgust only
    assert by['storycommonsense'][0].text.count('Line') == 5
    assert [t.meta['emotion'] for t in by['goemotions']] == ['anger']  # curiosity is not mapped to surprise


def test_conflicting_texts_excluded():
    assert S.is_conflicting('ok so can you find the date of the moon landing for me')
    assert S.is_conflicting('Underline all the filler words. so basically I went home')
    assert S.is_conflicting('hey claude what is the capital of peru')
    assert not S.is_conflicting('Why did the storm trooper buy an iphone? he could not find the droid.')


def test_keyword_filter():
    assert not S.keyword_filter('this has porn in it')
    assert S.keyword_filter('my dog ate the cake')


def test_quotas_and_deterministic_selection(raw):
    texts = S.load_texts(raw) * 1
    a = S.select(texts, {'tifu': 1, 'jokes': 1}, seed=3)
    b = S.select(texts, {'tifu': 1, 'jokes': 1}, seed=3)
    assert [t.id for t in a] == [t.id for t in b] and sorted(t.source for t in a) == ['jokes', 'tifu']


def test_split_by_text_id():
    texts = [S.SourceText(id=f't{i}', source='tifu', text='x', meta={}) for i in range(100)]
    s = S.split(texts, eval_fraction=0.15, seed=0)
    ev = [t for t in s if t.meta['split'] == 'eval']
    assert 5 <= len(ev) <= 25 and S.split(texts, 0.15, 0)[7].meta['split'] == s[7].meta['split']


def _tss(path, texts_scores):
    pd.DataFrame({'text': [t for t, _ in texts_scores], 'score': [s for _, s in texts_scores],
                  'id': [f'i{n}' for n in range(len(texts_scores))]}).to_parquet(path)


def test_two_sentence_loaders(tmp_path):
    _tss(tmp_path / 'tss_TwoSentenceHorror_3484.parquet',
         [('I heard my mom call me from the kitchen. Then she whispered from the closet: I heard it too.', 4000)])
    _tss(tmp_path / 'tss_TwoSentenceSadness_2796.parquet',
         [('I set the table for two again tonight. It has been five years since the funeral.', 1200)])
    got = {t.source: t for t in S.load_texts(tmp_path, sources=('horror', 'sadness'))}
    assert got['horror'].id == 'tsh-i0' and got['horror'].meta['score'] == 4000
    assert got['sadness'].text.startswith('I set the table')


def test_strong_filter(raw):
    texts = S.load_texts(raw)
    strong = {t.id for t in texts if S.is_strong(t)}
    assert 'joke-j1' in strong  # score 5000
    assert 'ed-0' in strong  # devastated
    assert 'tifu-0' in strong  # score 900, 95 words
    weak_ed = S.SourceText('ed-9', 'empathetic', 'I felt fine about the plan we made for the weekend trip.', {'emotion': 'content'})
    assert not S.is_strong(weak_ed)
    assert not S.is_strong(S.SourceText('joke-x', 'jokes', 'a\nb', {'score': 40}))
    assert not S.is_strong(S.SourceText('tsh-x', 'horror', 'a. b.', {'score': 200}))
    assert set(S.QUOTAS_V2) == {'horror', 'sadness', 'jokes', 'empathetic', 'tifu'}
