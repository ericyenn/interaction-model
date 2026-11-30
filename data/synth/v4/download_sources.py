"""Download the v4 reaction source datasets into data/synth/v4/raw/ (free; needs huggingface.co, *.hf.co, GitHub).

  cd backend && uv run --with huggingface_hub --with pandas --with pyarrow python ../data/synth/v4/download_sources.py

File names match backend/app/synth/sources.py. Research use only: the Reddit jokes dataset asks for no commercial use.
"""
import shutil
import sys
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download

RAW = Path(__file__).resolve().parent / 'raw'
HF = [  # (repo, file in repo, revision, local name)
    ('ctr4si/reddit_tifu', 'long/train/0000.parquet', 'refs/convert/parquet', 'tifu.parquet'),
    ('bdotloh/empathetic-dialogues-contexts', 'train.csv', None, 'ed_train.csv'),
    ('gsri-18/ISEAR-dataset-complete', 'ISEAR_dataset_complete.csv', None, 'isear.csv'),
]
GH = 'https://raw.githubusercontent.com/'
URLS = [
    (GH + 'uwnlp/storycommonsense/master/data/storycommonsense_data.zip', 'storycommonsense_data.zip'),
    (GH + 'taivop/joke-dataset/master/reddit_jokes.json', 'reddit_jokes.json'),
    (GH + 'google-research/google-research/master/goemotions/data/train.tsv', 'goemotions_train.tsv'),
    (GH + 'google-research/google-research/master/goemotions/data/emotions.txt', 'emotions.txt'),
    (GH + 'google-research/google-research/master/goemotions/data/ekman_mapping.json', 'ekman_mapping.json'),
]


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    for repo, f, rev, name in HF:
        if not (RAW / name).exists():
            shutil.copy(hf_hub_download(repo, f, repo_type='dataset', revision=rev), RAW / name)
        print('ok', name, (RAW / name).stat().st_size)
    for url, name in URLS:
        if not (RAW / name).exists():
            with urllib.request.urlopen(url, timeout=120) as r, open(RAW / name, 'wb') as out:
                shutil.copyfileobj(r, out)
        print('ok', name, (RAW / name).stat().st_size)
    return 0


if __name__ == '__main__':
    sys.exit(main())
