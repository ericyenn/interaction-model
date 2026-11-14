"""LoRA SFT on Tinker. Loss is only on assistant tokens (the action JSON / general replies).

Usage (tiny run):
    python train_sft.py --log_path runs/sft

The post doesn't give hyperparameters; these defaults are sane for this ~2.5k-example run.
Prints per-step train NLL and per-epoch held-out NLL, and saves a final sampler checkpoint
whose path eval_sft.py picks up from <log_path>/checkpoints.jsonl.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import tinker
from tinker_cookbook import checkpoint_utils
from tinker_cookbook.renderers import TrainOnWhat
from tinker_cookbook.supervised.common import compute_mean_nll
from tinker_cookbook.supervised.data import conversation_to_datum

from tinker_utils import get_renderer


def load(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path)]


def expand_turns(examples: list[dict]) -> list[dict]:
    """Split multi-turn chats into one example per assistant reply.

    Qwen3.5/3.6 renderers format earlier assistant turns differently from generation time
    (no sequence-extension property), so each reply is trained as the LAST message of its
    own prefix, matching exactly what the model sees when generating it.
    """
    out = []
    for ex in examples:
        msgs = ex["messages"]
        for i, m in enumerate(msgs):
            if m["role"] == "assistant":
                out.append({**ex, "messages": msgs[: i + 1]})
    return out


def to_datums(examples: list[dict], renderer, max_length: int) -> list[tinker.Datum]:
    return [
        conversation_to_datum(ex["messages"], renderer, max_length, TrainOnWhat.LAST_ASSISTANT_MESSAGE)
        for ex in examples
    ]


def eval_nll(client: tinker.TrainingClient, datums: list[tinker.Datum]) -> float:
    """Held-out NLL via a forward pass (no gradients)."""
    out = client.forward(datums, loss_fn="cross_entropy").result()
    logprobs = [x["logprobs"] for x in out.loss_fn_outputs]
    return compute_mean_nll(logprobs, [d.loss_fn_inputs["weights"] for d in datums])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/sft_train.jsonl")
    ap.add_argument("--eval", default="data/sft_eval.jsonl")
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B")
    ap.add_argument("--log_path", default="runs/sft")
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_length", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save_every", type=int, default=40, help="mid-run checkpoint every N steps (0 = off)")
    args = ap.parse_args()

    log_dir = Path(args.log_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    metrics_f = (log_dir / "metrics.jsonl").open("a")

    renderer = get_renderer(args.model)
    train = expand_turns(load(args.train))
    eval_datums = to_datums(load(args.eval), renderer, args.max_length)

    n_batches = len(train) // args.batch_size  # drop last partial batch
    total_steps = n_batches * args.epochs
    print(f"{len(train)} train examples, {n_batches} batches/epoch, {total_steps} steps total")

    service = tinker.ServiceClient()
    # Resume from the last mid-run checkpoint in log_path, if any (re-run the same command).
    resume = checkpoint_utils.get_last_checkpoint(str(log_dir))
    if resume and resume.batch:
        client = service.create_training_client_from_state_with_optimizer(resume.state_path).result()
        start_step = resume.batch
        print(f"resuming from step {start_step} ({resume.state_path})")
    else:
        client = service.create_lora_training_client(base_model=args.model, rank=args.rank).result()
        start_step = 0

    rng = random.Random(args.seed)  # same seed -> same shuffles, so resumed runs see the same batches
    step = 0
    for epoch in range(args.epochs):
        rng.shuffle(train)
        for b in range(n_batches):
            if step < start_step:
                step += 1
                continue
            if args.save_every and step > start_step and step % args.save_every == 0:
                checkpoint_utils.save_checkpoint(
                    training_client=client, name=f"step{step:05d}", log_path=str(log_dir),
                    kind="state", loop_state={"batch": step}, ttl_seconds=7 * 24 * 3600,
                )
            t0 = time.time()
            batch = to_datums(train[b * args.batch_size : (b + 1) * args.batch_size], renderer, args.max_length)
            lr = args.lr * (1 - step / total_steps)  # linear decay
            fb = client.forward_backward(batch, loss_fn="cross_entropy")
            opt = client.optim_step(tinker.AdamParams(learning_rate=lr, beta1=0.9, beta2=0.95, eps=1e-8))
            fb_res = fb.result()
            opt.result()
            nll = compute_mean_nll(
                [x["logprobs"] for x in fb_res.loss_fn_outputs], [d.loss_fn_inputs["weights"] for d in batch]
            )
            m = {"step": step, "epoch": epoch, "lr": lr, "train_nll": nll, "sec": round(time.time() - t0, 1)}
            print(m, flush=True)
            metrics_f.write(json.dumps(m) + "\n")
            metrics_f.flush()
            step += 1

        if eval_datums and step > start_step:
            ev = {"step": step, "epoch": epoch, "eval_nll": eval_nll(client, eval_datums)}
            print(ev, flush=True)
            metrics_f.write(json.dumps(ev) + "\n")
        metrics_f.flush()

    paths = checkpoint_utils.save_checkpoint(
        training_client=client, name="final", log_path=str(log_dir),
        kind="both", loop_state={"batch": step, "final": True}, ttl_seconds=None,
    )
    print("saved:", paths)
    print(f"next: python eval_sft.py --log_path {log_dir}")
    print(f"download the LoRA adapter: tinker checkpoint download {paths['state_path']} --output ./weights")


if __name__ == "__main__":
    main()
