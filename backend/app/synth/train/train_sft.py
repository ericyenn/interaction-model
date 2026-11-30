"""LoRA SFT on Tinker, adapted from the friend's recipe (ericyenn-sft/train_sft.py) as our own copy.

Differences from the original: no import of his `tinker_utils` (it reads his `.env` and exits), a cost
estimate printed first, spend caps checked against `data/synth/spend.json` before any Tinker call, and a
`run.json` record plus a ledger entry after the run. Importing this module needs neither tinker nor
network; both are imported inside `run_training` only.

Continuing from the v1 weights (finding, by reading only; nothing was tried): the friend's README
publishes `tinker://<run>/sampler_weights/final`, which any key can SAMPLE from (billed to the caller).
Continuing training needs a training-state path (`create_training_client_from_state*` takes a
`tinker://<run>/weights/<name>` checkpoint) and those belong to his account; the README does not say
they are shared. A sampler checkpoint carries no optimizer state and is not accepted as a training
state. So v2 is a fresh run from the base model, as the spec's default says.

v3 can continue from our own `sft_2000` training state: `--init_from tinker://<run>/weights/final` loads those
weights with a fresh optimizer (`create_training_client_from_state`). A run's own log-dir checkpoint still
resumes first. Running this is a paid operation: ask the user before starting it.

Cost: Tinker prices are in `spend.TINKER_PRICES`. The estimate counts tokens with the same renderer as
training (`app.trained_policy.get_renderer`), loaded from the local Hugging Face cache only (offline);
if the tokenizer is not cached it fails with a clear error and never falls back silently. The
`--chars-per-token-estimate` flag opts into a chars/4 count labelled `approximate: True`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

from ..spend import TINKER_PRICES, NeedsApproval, OverCap, SpendLedger

ROOT = Path(__file__).resolve().parents[4]
LEDGER_PATH = ROOT / 'data/synth/spend.json'
RUNS_DIR = ROOT / 'data/synth/runs'
TINKER_CAP_USD = float('inf')  # no total budget (user, 2026-11-29); spend is still recorded in spend.json
STEP_LIMIT_USD = 12.0
PROMPT_VERSION = 'v3'  # build_sft writes v3 prompts only (the live app cannot serve v3 yet)
TOKEN_COUNTER_OVERRIDE = None  # tests only: a token_counter(messages) -> int used by main()


class TokenizerUnavailable(Exception):
    pass


class DataHygiene(Exception):
    pass


class Progress:
    """Filled in by run_training so a crash can still be costed pro rata."""

    def __init__(self) -> None:
        self.steps_done = 0
        self.total_steps = 0


ALLOWED_TRAIN_KINDS = {'interaction', 'general'}


def validate_train(train_path, eval_path) -> None:
    """Keep eval data and real traces out of the paid run: kinds, session_kind, and id overlap with eval."""
    rows = load(train_path)
    for r in rows:
        rid = r.get('id')
        if r.get('kind') not in ALLOWED_TRAIN_KINDS:
            raise DataHygiene(f"train row {rid!r}: kind {r.get('kind')!r} is not one of "
                              f'{sorted(ALLOWED_TRAIN_KINDS)} (is --train pointing at the right file?)')
        if r.get('session_kind') == 'real':
            raise DataHygiene(f'train row {rid!r}: session_kind is real; real traces are eval only')
    if not Path(eval_path).exists():
        raise DataHygiene(f'eval file {eval_path} not found; cannot check train/eval overlap')
    shared = {r.get('id') for r in rows} & {r.get('id') for r in load(eval_path)}
    if shared:
        raise DataHygiene(f'train and eval share ids, first: {sorted(map(str, shared))[0]!r} '
                          'overlap (train/eval leak)')


def load(path) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def expand_turns(examples: list[dict]) -> list[dict]:
    """One example per assistant reply, each ending at that reply (same as the friend's script)."""
    out = []
    for ex in examples:
        msgs = ex['messages']
        for i, m in enumerate(msgs):
            if m['role'] == 'assistant':
                out.append({**ex, 'messages': msgs[: i + 1]})
    return out


# --- cost estimate -------------------------------------------------------------------------------

def _load_renderer(model: str):
    """The training renderer, tokenizer from the local cache only."""
    from ...trained_policy import get_renderer
    saved = {k: os.environ.get(k) for k in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE')}
    os.environ['HF_HUB_OFFLINE'] = os.environ['TRANSFORMERS_OFFLINE'] = '1'
    try:
        return get_renderer(model)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def default_token_counter(model: str):
    try:
        renderer = _load_renderer(model)
    except Exception as exc:
        raise TokenizerUnavailable(
            f'cannot load the tokenizer for {model} without network ({type(exc).__name__}); download it once '
            'with network access, or pass --chars-per-token-estimate for an approximate chars/4 count'
        ) from exc
    from tinker_cookbook.renderers import TrainOnWhat

    def count(messages) -> int:
        model_input, _ = renderer.build_supervised_example(messages, train_on_what=TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        return model_input.length
    return count


def chars_counter(messages) -> int:
    return math.ceil(sum(len(m['content']) for m in messages) / 4)


def estimate_run(train_jsonl: Path, epochs: int, model: str, token_counter=None, approximate: bool = False) -> dict:
    if model not in TINKER_PRICES:
        raise ValueError(f'unknown model {model!r}; priced models: {sorted(TINKER_PRICES)}')
    examples = expand_turns(load(train_jsonl))
    if approximate:
        token_counter = chars_counter
    elif token_counter is None:
        token_counter = default_token_counter(model)
    tokens = sum(token_counter(ex['messages']) for ex in examples)
    usd = tokens * epochs * TINKER_PRICES[model]['train'] / 1e6
    return {'examples': len(examples), 'tokens': tokens, 'usd': usd, 'approximate': approximate}


# --- training (tinker imported lazily) -------------------------------------------------------------

def to_datums(examples, renderer, max_length):
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum
    return [conversation_to_datum(ex['messages'], renderer, max_length, TrainOnWhat.LAST_ASSISTANT_MESSAGE)
            for ex in examples]


def check_init_from(path: str) -> str | None:
    """Why `path` cannot initialise training, or None. Only a `tinker://.../weights/<name>` training state can;
    a sampler checkpoint carries no training state."""
    if not path.startswith('tinker://'):
        return f'--init_from must be a tinker:// path, got {path!r}'
    if '/sampler_weights/' in path:
        return '--init_from needs a training-state path (.../weights/<name>), not a sampler_weights path'
    if '/weights/' not in path:
        return '--init_from needs a training-state path of the form tinker://<run>/weights/<name>'
    return None


def make_client(service, args, resume) -> tuple[object, int]:
    """(training client, first step): the run's own checkpoint resumes first; else `--init_from` loads a
    training state with a fresh optimizer; else a fresh LoRA on the base model."""
    if resume and resume.batch:
        print(f'resuming from step {resume.batch}')
        return service.create_training_client_from_state_with_optimizer(resume.state_path).result(), resume.batch
    init = getattr(args, 'init_from', None)
    if init:
        print('initialising from the given training state (fresh optimizer)')
        return service.create_training_client_from_state(init).result(), 0
    return service.create_lora_training_client(base_model=args.model, rank=args.rank).result(), 0


def run_training(args, progress: 'Progress | None' = None) -> dict:
    """The friend's training loop. Returns {'sampler_path', 'state_path'} of the final checkpoint."""
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')  # the key stays in the environment; nothing here prints it
    import tinker
    from tinker_cookbook import checkpoint_utils
    from tinker_cookbook.supervised.common import compute_mean_nll

    from ...trained_policy import get_renderer

    log_dir = Path(args.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / 'config.json').write_text(json.dumps(vars(args), indent=2))
    progress = progress if progress is not None else Progress()

    renderer = get_renderer(args.model)
    train = expand_turns(load(args.train))
    eval_datums = to_datums(load(args.eval), renderer, args.max_length)
    n_batches = len(train) // args.batch_size  # drop last partial batch
    total_steps = n_batches * args.epochs
    print(f'{len(train)} train examples, {n_batches} batches/epoch, {total_steps} steps total')

    service = tinker.ServiceClient(api_key=os.environ['TINKER_API_KEY'])
    client, start_step = make_client(service, args, checkpoint_utils.get_last_checkpoint(str(log_dir)))

    progress.total_steps = total_steps
    with (log_dir / 'metrics.jsonl').open('a') as metrics_f:
        step = _train_loop(args, client, renderer, train, eval_datums, n_batches, total_steps, start_step,
                           metrics_f, progress, tinker, checkpoint_utils, compute_mean_nll, log_dir)

    paths = checkpoint_utils.save_checkpoint(
        training_client=client, name='final', log_path=str(log_dir),
        kind='both', loop_state={'batch': step, 'final': True}, ttl_seconds=None)
    print('saved:', paths)
    return {'sampler_path': paths['sampler_path'], 'state_path': paths['state_path']}


def _train_loop(args, client, renderer, train, eval_datums, n_batches, total_steps, start_step, metrics_f,
                progress, tinker, checkpoint_utils, compute_mean_nll, log_dir) -> int:
    rng = random.Random(args.seed)
    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(train)
        for b in range(n_batches):
            if step < start_step:
                step += 1
                continue
            if args.save_every and step > start_step and step % args.save_every == 0:
                checkpoint_utils.save_checkpoint(
                    training_client=client, name=f'step{step:05d}', log_path=str(log_dir),
                    kind='state', loop_state={'batch': step}, ttl_seconds=7 * 24 * 3600)
            t0 = time.time()
            batch = to_datums(train[b * args.batch_size:(b + 1) * args.batch_size], renderer, args.max_length)
            lr = args.lr * (1 - step / total_steps)  # linear decay
            fb = client.forward_backward(batch, loss_fn='cross_entropy')
            opt = client.optim_step(tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))
            fb_res = fb.result()
            opt.result()
            nll = compute_mean_nll([x['logprobs'] for x in fb_res.loss_fn_outputs],
                                   [d.loss_fn_inputs['weights'] for d in batch])
            m = {'step': step, 'epoch': epoch, 'lr': lr, 'train_nll': nll, 'sec': round(time.time() - t0, 1)}
            print(m, flush=True)
            metrics_f.write(json.dumps(m) + '\n')
            metrics_f.flush()
            step += 1
            progress.steps_done = step - start_step
        if eval_datums and step > start_step:
            out = client.forward(eval_datums, loss_fn='cross_entropy').result()
            ev = {'step': step, 'epoch': epoch, 'eval_nll': compute_mean_nll(
                [x['logprobs'] for x in out.loss_fn_outputs], [d.loss_fn_inputs['weights'] for d in eval_datums])}
            print(ev, flush=True)
            metrics_f.write(json.dumps(ev) + '\n')
        metrics_f.flush()
    return step


# --- CLI -------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', default='data/synth/sft_train.jsonl')
    ap.add_argument('--eval', default='data/synth/sft_eval.jsonl')
    ap.add_argument('--model', default='Qwen/Qwen3.6-35B-A3B')
    ap.add_argument('--log_path', default='data/synth/runs/sft')
    ap.add_argument('--rank', type=int, default=32)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--max_length', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save_every', type=int, default=40, help='mid-run checkpoint every N steps (0 = off)')
    ap.add_argument('--estimate-only', action='store_true', help='print the estimate and exit')
    ap.add_argument('--approved', action='store_true', help="the user's go-ahead for a run over $12")
    ap.add_argument('--chars-per-token-estimate', action='store_true', help='approximate chars/4 token count')
    ap.add_argument('--init_from', help='tinker://<run>/weights/<name>: start from this training state (fresh optimizer)')
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.init_from and (problem := check_init_from(args.init_from)):
        print(f'error: {problem}', file=sys.stderr)
        return 7
    if args.model not in TINKER_PRICES:
        print(f'error: unknown model {args.model!r}; priced models: {sorted(TINKER_PRICES)}', file=sys.stderr)
        return 6
    try:
        validate_train(args.train, args.eval)
    except DataHygiene as exc:
        print(f'error: data hygiene: {exc}', file=sys.stderr)
        return 5
    try:
        est = estimate_run(Path(args.train), args.epochs, args.model, token_counter=TOKEN_COUNTER_OVERRIDE,
                           approximate=args.chars_per_token_estimate)
    except TokenizerUnavailable as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 4
    ledger = SpendLedger(LEDGER_PATH, TINKER_CAP_USD, STEP_LIMIT_USD)
    spent = ledger.spent_with_prefix('tinker:')
    print(f"estimate: examples {est['examples']}, tokens {est['tokens']:,}, USD {est['usd']:.2f}, "
          f"approximate: {est['approximate']}; Tinker spent so far ${spent:.2f} of ${TINKER_CAP_USD:.2f}")
    if args.estimate_only:
        return 0
    if spent + est['usd'] > TINKER_CAP_USD:
        print(f"refusing: estimate ${est['usd']:.2f} plus Tinker spent ${spent:.2f} exceeds the "
              f'${TINKER_CAP_USD:.2f} cap', file=sys.stderr)
        return 2
    if est['usd'] > STEP_LIMIT_USD and not args.approved:
        print(f"refusing: estimate ${est['usd']:.2f} is over ${STEP_LIMIT_USD:.2f}; get the user's go-ahead "
              'and rerun with --approved', file=sys.stderr)
        return 3
    name = Path(args.log_path).name
    progress = Progress()
    try:
        result = run_training(args, progress)
    except BaseException:
        if progress.steps_done > 0 and progress.total_steps > 0:
            usd = est['usd'] * progress.steps_done / progress.total_steps
            if not _record(ledger, f'tinker:{name}:partial', usd, args.model):
                print('the run crashed; the ledger entry above must be added by hand', file=sys.stderr)
        raise
    ok = _record(ledger, f'tinker:{name}', est['usd'], args.model)
    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / 'run.json').write_text(json.dumps({
        'name': name, 'config': vars(args), 'estimate': est, 'prompt_version': PROMPT_VERSION,
        'sampler_path': result['sampler_path'], 'state_path': result.get('state_path'),
        'finished': time.time()}, indent=2))
    print(f"done: sampler path {result['sampler_path']}; recorded {run_dir / 'run.json'}")
    return 0 if ok else 1


def _record(ledger, label: str, usd: float, model: str) -> bool:
    try:
        ledger.record_usd(label, usd, model=model)
        return True
    except Exception as exc:
        print(f'ERROR: ledger write failed ({type(exc).__name__}); add by hand to the spend ledger: '
              f'label={label} USD={usd:.4f}', file=sys.stderr)
        return False


if __name__ == '__main__':
    sys.exit(main())
