"""DPO with an NLL anchor on the chosen action (plan 2026-12-02), on Tinker. PAID: needs the user's go-ahead.

Each step's loss = mean DPO loss over the batch's pairs + alpha x mean per-token NLL of every chosen action
(pairs and anchor rows). The anchor keeps the right action's own probability up while DPO widens the gap
(likelihood displacement is most likely for near-identical pairs, as ours are). Anchor rows (no rejected side)
are moments the model already gets right; they contribute only the NLL term.

Reference log-probs come from the starting checkpoint's sampler (`--ref_sampler`), so a resumed run keeps the
same reference. Logged per step: dpo_loss, accuracy, margin, chosen_logprob (watch it: it should not fall),
chosen_nll. Held-out pairs are scored before training and after each epoch.

Pairs file rows (dpo/build_pairs.py): {"id", "prompt": [system, user messages], "chosen": "<json action>",
"rejected": "<json action>" | null}.

  cd backend && uv run python -m app.synth.train.train_dpo --train ../data/synth/dpo/dpo_train.jsonl \\
      --eval ../data/synth/dpo/dpo_eval.jsonl --log_path ../data/synth/runs/dpo_v1 \\
      --init_from tinker://.../weights/final --ref_sampler tinker://.../sampler_weights/final --approved
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
LEDGER_PATH = ROOT / 'data/synth/spend.json'
RUNS_DIR = ROOT / 'data/synth/runs'


def dpo_nll_loss(chosen_lp, rejected_lp, chosen_ref, rejected_ref, chosen_tok_lp, beta: float, alpha: float):
    """(loss, metrics). `*_lp`/`*_ref`: per-pair summed log-probs (0-dim tensors); `chosen_tok_lp`: per chosen
    row (pairs first, then anchors) the target-token log-probs of its action."""
    import torch
    import torch.nn.functional as F
    metrics: dict[str, float] = {'pairs': float(len(chosen_lp))}
    loss = torch.zeros(())
    if chosen_lp:
        cr = torch.stack([a - b for a, b in zip(chosen_lp, chosen_ref)])
        rr = torch.stack([a - b for a, b in zip(rejected_lp, rejected_ref)])
        dpo = -F.logsigmoid(beta * (cr - rr))
        loss = loss + dpo.mean()
        metrics.update(dpo_loss=dpo.mean().item(), accuracy=(cr > rr).float().mean().item(),
                       margin=(beta * (cr - rr)).mean().item(),
                       chosen_logprob=torch.stack(list(chosen_lp)).mean().item(),
                       rejected_logprob=torch.stack(list(rejected_lp)).mean().item())
    if chosen_tok_lp:
        nll = torch.stack([-x.float().mean() for x in chosen_tok_lp]).mean()
        loss = loss + alpha * nll
        metrics['chosen_nll'] = nll.item()
    metrics['loss'] = loss.item()
    return loss, metrics


def split_pairs(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    return [r for r in rows if r.get('rejected')], [r for r in rows if not r.get('rejected')]


def load(path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


# --- Tinker (imported lazily) ----------------------------------------------------------------------

def to_datum(prompt: list[dict], action: str, renderer, max_length: int):
    from tinker_cookbook.renderers import TrainOnWhat
    from tinker_cookbook.supervised.data import conversation_to_datum
    return conversation_to_datum(prompt + [{'role': 'assistant', 'content': action}], renderer, max_length,
                                 TrainOnWhat.LAST_ASSISTANT_MESSAGE)


def batch_data(rows, renderer, max_length):
    """Datums in loss order: (chosen, rejected) per pair, then each anchor's chosen."""
    pairs, anchors = split_pairs(rows)
    data = []
    for r in pairs:
        data += [to_datum(r['prompt'], r['chosen'], renderer, max_length),
                 to_datum(r['prompt'], r['rejected'], renderer, max_length)]
    data += [to_datum(r['prompt'], r['chosen'], renderer, max_length) for r in anchors]
    return data, len(pairs)


def _full_seq(d):
    toks = d.loss_fn_inputs['target_tokens'].data
    return d.model_input.append_int(int(toks[-1])) if toks else d.model_input


def ref_logprobs(ref_client, data, n_pairs):
    """Summed reference log-probs over each pair datum's action tokens."""
    import torch

    async def all_():
        return await asyncio.gather(*[ref_client.compute_logprobs(_full_seq(d)).coroutine()
                                      for d in data[:2 * n_pairs]])
    out = []
    for d, lps in zip(data, asyncio.run(all_())):
        seq = torch.tensor([0.0 if x is None else x for x in lps[1:]])
        w = torch.tensor(d.loss_fn_inputs['weights'].data, dtype=torch.float32)
        out.append(torch.dot(seq.float(), w))
    return out


def make_loss_fn(data, n_pairs, refs, beta, alpha):
    import torch

    def fn(_data, logprobs_list):
        sums, toks = [], []
        for d, lp in zip(data, logprobs_list):
            w = torch.tensor(d.loss_fn_inputs['weights'].data, dtype=torch.float32)
            sums.append(torch.dot(lp.float(), w))
            toks.append(lp[w > 0])
        chosen_idx = [2 * i for i in range(n_pairs)] + list(range(2 * n_pairs, len(data)))
        return dpo_nll_loss([sums[2 * i] for i in range(n_pairs)], [sums[2 * i + 1] for i in range(n_pairs)],
                            [refs[2 * i] for i in range(n_pairs)], [refs[2 * i + 1] for i in range(n_pairs)],
                            [toks[i] for i in chosen_idx], beta, alpha)
    return fn


def evaluate(client, ref_client, rows, renderer, args) -> dict:
    """Held-out pairs: preference accuracy, margin and chosen log-prob under the current weights (no update)."""
    import torch
    pairs, _ = split_pairs(rows)
    if not pairs:
        return {}
    data, n = batch_data(pairs, renderer, args.max_length)
    refs = ref_logprobs(ref_client, data, n)
    out = client.forward(data, loss_fn='cross_entropy').result()
    sums = []
    for d, o in zip(data, out.loss_fn_outputs):
        w = torch.tensor(d.loss_fn_inputs['weights'].data, dtype=torch.float32)
        sums.append(torch.dot(torch.tensor(o['logprobs'].data).float(), w))
    _, m = dpo_nll_loss([sums[2 * i] for i in range(n)], [sums[2 * i + 1] for i in range(n)],
                        [refs[2 * i] for i in range(n)], [refs[2 * i + 1] for i in range(n)], [], args.beta, 0.0)
    return {f'eval_{k}': v for k, v in m.items() if k != 'loss'}


def run(args) -> dict:
    from dotenv import load_dotenv
    load_dotenv(ROOT / '.env')
    import tinker
    from tinker_cookbook import checkpoint_utils

    from ...trained_policy import get_renderer
    log_dir = Path(args.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / 'config.json').write_text(json.dumps(vars(args), indent=2))
    renderer = get_renderer(args.model)
    train, held = load(args.train), (load(args.eval) if args.eval else [])
    n_batches = len(train) // args.batch_size
    total = n_batches * args.epochs
    print(f'{len(train)} rows ({len(split_pairs(train)[0])} pairs), {n_batches} batches/epoch, {total} steps', flush=True)
    service = tinker.ServiceClient(api_key=os.environ['TINKER_API_KEY'])
    resume = checkpoint_utils.get_last_checkpoint(str(log_dir))
    if resume and resume.batch:
        client, start = service.create_training_client_from_state_with_optimizer(resume.state_path).result(), resume.batch
        print(f'resuming from step {start}')
    else:
        client, start = service.create_training_client_from_state(args.init_from).result(), 0
    ref = service.create_sampling_client(model_path=args.ref_sampler, base_model=args.model).result()
    rng = random.Random(args.seed)
    step = 0
    with (log_dir / 'metrics.jsonl').open('a') as f:
        if start == 0 and held:
            m = {'step': 0, **evaluate(client, ref, held, renderer, args)}
            print(m, flush=True)
            f.write(json.dumps(m) + '\n')
        for epoch in range(args.epochs):
            rng.shuffle(train)
            for b in range(n_batches):
                if step < start:
                    step += 1
                    continue
                if args.save_every and step > start and step % args.save_every == 0:
                    checkpoint_utils.save_checkpoint(training_client=client, name=f'step{step:05d}', log_path=str(log_dir),
                                                     kind='state', loop_state={'batch': step}, ttl_seconds=7 * 24 * 3600)
                t0 = time.time()
                data, n = batch_data(train[b * args.batch_size:(b + 1) * args.batch_size], renderer, args.max_length)
                refs = ref_logprobs(ref, data, n)
                lr = args.lr * (1 - step / total)
                res = client.forward_backward_custom(data, make_loss_fn(data, n, refs, args.beta, args.alpha)).result()
                client.optim_step(tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8)).result()
                m = {'step': step, 'epoch': epoch, 'lr': lr, **res.metrics, 'sec': round(time.time() - t0, 1)}
                print(m, flush=True)
                f.write(json.dumps(m) + '\n')
                f.flush()
                step += 1
            if held:
                m = {'step': step, 'epoch': epoch, **evaluate(client, ref, held, renderer, args)}
                print(m, flush=True)
                f.write(json.dumps(m) + '\n')
                f.flush()
    paths = checkpoint_utils.save_checkpoint(training_client=client, name='final', log_path=str(log_dir), kind='both',
                                             loop_state={'batch': step, 'final': True}, ttl_seconds=None)
    print('saved:', paths, flush=True)
    return {'sampler_path': paths['sampler_path'], 'state_path': paths['state_path']}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', required=True)
    ap.add_argument('--eval')
    ap.add_argument('--log_path', required=True)
    ap.add_argument('--init_from', required=True, help='tinker://<run>/weights/<name> of the starting model')
    ap.add_argument('--ref_sampler', required=True, help='tinker://<run>/sampler_weights/<name> of the same model')
    ap.add_argument('--model', default='Qwen/Qwen3.6-35B-A3B')
    ap.add_argument('--beta', type=float, default=0.1)
    ap.add_argument('--alpha', type=float, default=0.2, help='weight of the NLL anchor on the chosen action')
    ap.add_argument('--lr', type=float, default=1e-5)
    ap.add_argument('--epochs', type=int, default=1)
    ap.add_argument('--batch_size', type=int, default=32, help='rows (pairs or anchors) per step')
    ap.add_argument('--max_length', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--save_every', type=int, default=20)
    ap.add_argument('--approved', action='store_true', help="the user's go-ahead for this paid run")
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if '/weights/' not in args.init_from or '/sampler_weights/' not in args.ref_sampler:
        print('error: --init_from needs .../weights/<name> and --ref_sampler .../sampler_weights/<name>', file=sys.stderr)
        return 2
    if not args.approved:
        print("refusing: DPO training is paid; get the user's go-ahead and rerun with --approved", file=sys.stderr)
        return 3
    result = run(args)
    name = Path(args.log_path).name
    (RUNS_DIR / name).mkdir(parents=True, exist_ok=True)
    (RUNS_DIR / name / 'run.json').write_text(json.dumps({'name': name, 'config': vars(args), 'prompt_version': 'v4',
                                                          **result, 'finished': time.time()}, indent=2))
    print(f"done: sampler path {result['sampler_path']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
