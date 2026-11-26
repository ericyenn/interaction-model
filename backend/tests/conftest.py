import json
from pathlib import Path

import pytest

from app import contract

RECORDED_TRACE = Path(__file__).parent / 'fixtures' / 'synth' / 'trace_small.json'


@pytest.fixture(scope='session')
def trace_small(tmp_path_factory):
    """trace_small.json re-stamped with the current contract, so the recorded trace stays valid."""
    data = json.loads(RECORDED_TRACE.read_text())
    data['contract_version'] = contract.CONTRACT_VERSION
    data['fingerprint'] = contract.contract_fingerprint()
    out = tmp_path_factory.mktemp('trace') / 'trace_small.json'
    out.write_text(json.dumps(data))
    return out


@pytest.fixture(autouse=True)
def _synth_traces_not_from_the_repo_data(monkeypatch, tmp_path_factory):
    """`build.generate` calibrates typing from data/synth/traces; tests must not depend on that untracked data."""
    from app.synth import build
    monkeypatch.setattr(build, 'TRACE_DIR', tmp_path_factory.getbasetemp() / 'no-traces')


@pytest.fixture(autouse=True)
def _spend_ledgers_not_in_the_repo(monkeypatch, tmp_path):
    """run_eval and eval_sft record estimated Tinker spend in data/synth/spend.json; tests write a tmp ledger."""
    from app.synth import run_eval
    from app.synth.train import eval_sft
    for module in (run_eval, eval_sft):
        monkeypatch.setattr(module, 'LEDGER_PATH', tmp_path / 'spend.json', raising=False)


@pytest.fixture(autouse=True)
def _app_prompt_version_not_from_dotenv(monkeypatch):
    """main.py loads the repo's .env at import; app tests must not depend on the version set there
    (tests that need one set it themselves)."""
    monkeypatch.delenv('TINKER_PROMPT_VERSION', raising=False)
    monkeypatch.delenv('INFERENCE_BACKEND', raising=False)
