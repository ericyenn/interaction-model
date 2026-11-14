"""Small helpers around Tinker sampling shared by label.py and eval_sft.py."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load TINKER_API_KEY from the project's .env (every Tinker script imports this module).
load_dotenv(Path(__file__).parent / ".env")
if not os.environ.get("TINKER_API_KEY"):
    raise SystemExit("TINKER_API_KEY is not set. Put it in .env as TINKER_API_KEY=... ")

import tinker  # noqa: E402
from tinker_cookbook import model_info, renderers
from tinker_cookbook.tokenizer_utils import get_tokenizer

from schema import build_messages, parse_action


def get_renderer(model_name: str) -> renderers.Renderer:
    """Recommended chat format for the model, preferring a no-thinking variant (actions are short JSON)."""
    names = model_info.get_recommended_renderer_names(model_name)
    name = next((n for n in names if n.endswith("disable_thinking")), names[0])
    return renderers.get_renderer(name, get_tokenizer(model_name))


def sample_actions(
    sampling_client: tinker.SamplingClient,
    renderer: renderers.Renderer,
    prompts: list[str],
    system: str,
    max_tokens: int = 256,
    temperature: float = 0.0,
    concurrency: int = 64,
) -> list[tuple[str, dict | None]]:
    """Greedy-sample one action per prompt. Returns (raw_text, parsed_action_or_None)."""
    params = tinker.SamplingParams(
        max_tokens=max_tokens, temperature=temperature, stop=renderer.get_stop_sequences()
    )
    results: list[tuple[str, dict | None]] = []
    for start in range(0, len(prompts), concurrency):
        futures = [
            sampling_client.sample(
                prompt=renderer.build_generation_prompt(build_messages(p, system)),
                num_samples=1,
                sampling_params=params,
            )
            for p in prompts[start : start + concurrency]
        ]
        for fut in futures:
            tokens = fut.result().sequences[0].tokens
            msg, _ = renderer.parse_response(tokens)
            raw = renderers.get_text_content(msg)
            results.append((raw, parse_action(raw)))
        print(f"  sampled {len(results)}/{len(prompts)}")
    return results
