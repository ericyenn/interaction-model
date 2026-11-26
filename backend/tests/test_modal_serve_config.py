"""serving/modal_serve.py settings (plan 2026-11-25-modal-serving Task 1); `modal` is stubbed."""
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

SERVE = Path(__file__).resolve().parents[2] / 'serving' / 'modal_serve.py'


def load(monkeypatch):
    monkeypatch.setitem(sys.modules, 'modal', MagicMock())
    monkeypatch.delenv('FINETUNE', raising=False)
    monkeypatch.delenv('MODEL', raising=False)
    spec = importlib.util.spec_from_file_location('modal_serve_under_test', SERVE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_defaults(monkeypatch):
    m = load(monkeypatch)
    assert (m.FINETUNE, m.MODEL, m.GPU, m.TP) == ('sft-v3b', 'Qwen/Qwen3.6-35B-A3B', 'A100-80GB:2', 2)
    assert m.ROUTING_REGION == 'us-east' and m.SCALEDOWN_S == 5 * 60


def test_launch_argv(monkeypatch):
    argv = list(load(monkeypatch).launch_argv())
    assert argv[argv.index('--model-path') + 1] == '/artifacts/sft-v3b'
    assert argv[argv.index('--served-model-name') + 1] == 'sft-v3b'
    assert argv[argv.index('--tp') + 1] == '2' and argv[argv.index('--context-length') + 1] == '4096'


def test_same_volume_as_the_cookbook_prepare(monkeypatch):
    m = load(monkeypatch)
    assert (m.ARTIFACTS_VOLUME, m.ARTIFACTS_PATH) == ('tinker-artifacts', '/artifacts')
