"""Real-tokenizer length check for the v4.1 SFT files (free, offline; needs the Qwen tokenizer in the HF cache).

  cd backend && uv run python ../data/synth/v4/check_lengths_v41.py

Renders each interaction row's prompt exactly as the app does (v4 system prompt + stream, through the assistant
prefill) and counts tokens with the training renderer. Prints the largest prompts and every row over the app's
3,000-token prompt cap (rows the live app would never send). Exit code 1 if any row is over.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'backend'))
from app.trained_policy import PROMPT_TOKEN_CAP, PromptTooLong, get_renderer, prompt_tokens  # noqa: E402

renderer = get_renderer('Qwen/Qwen3.6-35B-A3B')
over, sizes = [], []
for name in ('sft_v41_train.jsonl', 'sft_v41_eval.jsonl'):
    for line in (ROOT / 'data' / 'synth' / name).read_text().splitlines():
        r = json.loads(line)
        if r['kind'] == 'general':
            continue
        stream = r['messages'][1]['content']
        try:
            n = len(prompt_tokens(renderer, stream, version='v4'))
        except PromptTooLong as exc:
            n = exc.tokens
            over.append((name, r['id'], n))
        sizes.append(n)
sizes.sort()
print(f'{len(sizes)} prompts; median {sizes[len(sizes) // 2]}, max {sizes[-1]} tokens (cap {PROMPT_TOKEN_CAP})')
for name, rid, n in over:
    print(f'OVER CAP  {name}  {rid}  {n} tokens')
print('OK: every prompt fits' if not over else f'{len(over)} prompts over the cap')
(Path(__file__).resolve().parent / 'over_cap_v4.json').write_text(json.dumps({'ids': sorted({rid for _, rid, _ in over})}, indent=1))
sys.exit(1 if over else 0)
