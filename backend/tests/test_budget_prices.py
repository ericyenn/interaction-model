from decimal import Decimal
import asyncio
import httpx
import pytest
from app import budget

ROWS = [
    {'tinker_id': 'Qwen/Qwen3.5-4B', 'prefill': '$0.33', 'sample': '$1.005'},
    {'tinker_id': 'Qwen/Qwen3.6-35B-A3B', 'prefill': '$0.45', 'sample': '$1.80'},
]


def mock_pricing(monkeypatch, rows):
    native = httpx.AsyncClient

    def response(request):
        return httpx.Response(200, json=rows)

    def async_client(**kwargs):
        return native(**kwargs, transport=httpx.MockTransport(response))

    monkeypatch.setattr(httpx, 'AsyncClient', async_client)


def test_prices_found_for_trained_base_model(monkeypatch):
    mock_pricing(monkeypatch, ROWS)
    assert budget.TRAINED_BASE_MODEL == 'Qwen/Qwen3.6-35B-A3B'
    prices = asyncio.run(budget.load_prices(budget.TRAINED_BASE_MODEL))
    assert prices == (Decimal('0.45'), Decimal('1.80'))


def test_unlisted_model_fails_closed(monkeypatch):
    mock_pricing(monkeypatch, ROWS)
    with pytest.raises(ValueError):
        asyncio.run(budget.load_prices('Qwen/Not-Listed'))


def test_nonpositive_price_fails_closed(monkeypatch):
    mock_pricing(monkeypatch, [{'tinker_id': budget.TRAINED_BASE_MODEL, 'prefill': '$0', 'sample': '$1.80'}])
    with pytest.raises(ValueError):
        asyncio.run(budget.load_prices(budget.TRAINED_BASE_MODEL))


def test_default_model_unchanged(monkeypatch):
    mock_pricing(monkeypatch, ROWS)
    assert asyncio.run(budget.load_prices()) == (Decimal('0.33'), Decimal('1.005'))
