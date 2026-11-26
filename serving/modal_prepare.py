"""Merge a Tinker LoRA checkpoint into its base model on Modal, writing the result to the `tinker-artifacts`
Volume that serving/modal_serve.py reads. Same steps as tinker_cookbook.inference.modal.prepare (download, then
build_hf_model), but only `modal` is needed locally. Runs detached (it takes 20-40 min):

    modal run --detach serving/modal_prepare.py
    TINKER_PATH=tinker://.../weights/<name> NAME=<name> modal run --detach serving/modal_prepare.py

TINKER_API_KEY (and HF_TOKEN if the base model is gated) are read from the local environment at launch.
"""
import os

import modal

MINUTES = 60
TINKER_PATH = os.environ.get('TINKER_PATH', 'tinker://8d039cc0-20ff-5790-b65a-f102804fb350:train:0/weights/final')
NAME = os.environ.get('NAME', 'sft-v3b')
BASE_MODEL = os.environ.get('MODEL', 'Qwen/Qwen3.6-35B-A3B')
ARTIFACTS_PATH, HF_CACHE_PATH = '/artifacts', '/cache/huggingface'

artifacts = modal.Volume.from_name('tinker-artifacts', create_if_missing=True)
hf_cache = modal.Volume.from_name('huggingface-cache', create_if_missing=True)
image = (modal.Image.debian_slim(python_version='3.12')
         .pip_install('tinker-cookbook[modal]', 'huggingface_hub[hf_transfer]')
         .env({'HF_HUB_ENABLE_HF_TRANSFER': '1', 'HF_HUB_CACHE': HF_CACHE_PATH}))
secret = modal.Secret.from_dict({'TINKER_API_KEY': os.environ.get('TINKER_API_KEY', ''),
                                 'HF_TOKEN': os.environ.get('HF_TOKEN', '')})
app = modal.App('interaction-model-prepare')


@app.function(image=image, volumes={ARTIFACTS_PATH: artifacts, HF_CACHE_PATH: hf_cache}, secrets=[secret],
              gpu='H100', cpu=8.0, memory=65536, timeout=90 * MINUTES)
def prepare(tinker_path: str, base_model: str, name: str) -> str:
    from tinker_cookbook import weights
    out = f'{ARTIFACTS_PATH}/{name}'
    print(f'[prepare] downloading {tinker_path}', flush=True)
    downloaded = weights.download(tinker_path=tinker_path, output_dir='/tmp/checkpoint')
    print(f'[prepare] merging into {base_model}', flush=True)
    weights.build_hf_model(base_model=base_model, adapter_path=downloaded, output_path=out)
    artifacts.commit()
    print(f'[prepare] merged model ready at {out}', flush=True)
    return out


@app.local_entrypoint()
def main() -> None:
    if not os.environ.get('TINKER_API_KEY'):
        raise SystemExit('TINKER_API_KEY is not set in this shell')
    call = prepare.spawn(TINKER_PATH, BASE_MODEL, NAME)  # independent of this client: survives it exiting
    print(f'[prepare] spawned {call.object_id}; follow with: modal app logs <app id>', flush=True)
