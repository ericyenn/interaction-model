"""Serve the merged sft_v3b interaction model on Modal with SGLang.

Adapted from tinker_cookbook.inference.modal.serve (tinker-cookbook 0.6.x), self-contained so it does not
depend on the cookbook's module layout. It reads the model that the cookbook's `prepare` step wrote to the
same `tinker-artifacts` Volume. Differences from the cookbook: A100-80GB x2 (tp=2), us-east routing,
5-minute scale-down, a 4,096-token context. Runbook: serving/README.md.

    modal deploy serving/modal_serve.py          # persistent URL
    FINETUNE=other-name modal deploy serving/modal_serve.py
"""
from __future__ import annotations

import os
import subprocess
import time

import modal

MINUTES = 60
FINETUNE = os.environ.get('FINETUNE', 'sft-v3b')
MODEL = os.environ.get('MODEL', 'Qwen/Qwen3.6-35B-A3B')
GPU, TP = 'A100-80GB:2', 2
PORT = 30000
ROUTING_REGION = 'us-east'  # close to Ithaca
SCALEDOWN_S = 5 * MINUTES
CONTEXT_LENGTH = 4096  # app prompts are capped at 3,000 tokens, completions at 320

ARTIFACTS_VOLUME, ARTIFACTS_PATH = 'tinker-artifacts', '/artifacts'  # where the cookbook's prepare writes
HF_CACHE_PATH = '/cache/huggingface'
SGLANG_TAG = 'lmsysorg/sglang:latest'  # the cookbook's pinned nightly (nightly-dev-cu13-20260629-b9b86065) was purged from Docker Hub

artifacts = modal.Volume.from_name(ARTIFACTS_VOLUME, create_if_missing=True)
hf_cache = modal.Volume.from_name('huggingface-cache', create_if_missing=True)
image = (modal.Image.from_registry(SGLANG_TAG).entrypoint([])
         .env({'HF_HUB_CACHE': HF_CACHE_PATH, 'HF_XET_HIGH_PERFORMANCE': '1', 'FINETUNE': FINETUNE, 'MODEL': MODEL}))
hf_secret = modal.Secret.from_dict({'HF_TOKEN': os.environ.get('HF_TOKEN', '')})
app = modal.App('interaction-model-serve')

with image.imports():
    import requests


def launch_argv() -> tuple[str, ...]:
    return ('python', '-m', 'sglang.launch_server', '--model-path', f'{ARTIFACTS_PATH}/{FINETUNE}',
            '--served-model-name', FINETUNE, '--host', '0.0.0.0', '--port', str(PORT), '--tp', str(TP),
            '--context-length', str(CONTEXT_LENGTH), '--trust-remote-code')


def _healthy() -> bool:
    try:
        requests.get(f'http://127.0.0.1:{PORT}/health').raise_for_status()
        return True
    except (requests.ConnectionError, requests.HTTPError):
        return False


def wait_until_ready(proc: subprocess.Popen, timeout: int = 20 * MINUTES) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if (rc := proc.poll()) is not None:
            raise subprocess.CalledProcessError(rc, proc.args)
        if _healthy():
            return
        time.sleep(5)
    raise TimeoutError(f'SGLang server not ready within {timeout}s')


def warmup(rounds: int = 3) -> None:
    for _ in range(rounds):
        requests.post(f'http://127.0.0.1:{PORT}/generate', timeout=60,
                      json={'text': 'Hello', 'sampling_params': {'max_new_tokens': 8}}).raise_for_status()


@app.server(image=image, gpu=GPU, volumes={ARTIFACTS_PATH: artifacts, HF_CACHE_PATH: hf_cache},
            secrets=[hf_secret], port=PORT, target_concurrency=10, scaledown_window=SCALEDOWN_S,
            startup_timeout=20 * MINUTES, exit_grace_period=15, routing_region=ROUTING_REGION,
            unauthenticated=False)  # Modal proxy auth: the app sends Modal-Key / Modal-Secret
class Server:
    @modal.enter()
    def start(self) -> None:
        self.proc = subprocess.Popen(launch_argv(), env=os.environ.copy())
        wait_until_ready(self.proc)
        warmup()

    @modal.exit()
    def stop(self) -> None:
        self.proc.terminate()
