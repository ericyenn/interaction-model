from decimal import Decimal
import httpx

MODEL = 'Qwen/Qwen3.5-4B'
TRAINED_BASE_MODEL = 'Qwen/Qwen3.6-35B-A3B'
PRICING_URL = 'https://tinker-docs.thinkingmachines.ai/tinker/models.json'


async def load_prices(model: str = MODEL):
    async with httpx.AsyncClient(timeout=15) as client:
        response = await client.get(PRICING_URL)
        response.raise_for_status()
        rows = response.json()
    row = next((r for r in rows if r.get('tinker_id') == model), None)
    if row is None:
        raise ValueError('Configured Tinker model is not listed in pricing')
    prices = [Decimal(row[key].lstrip('$')) for key in ('prefill','sample')]
    if any(not p.is_finite() or p <= 0 for p in prices):
        raise ValueError('Invalid pricing data')
    return tuple(prices)


def bound_cost(input_count, output_count, prices):
    return (Decimal(input_count)*prices[0] + Decimal(output_count)*prices[1])/Decimal(1_000_000)
