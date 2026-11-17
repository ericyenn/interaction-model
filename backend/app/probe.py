"""Opt-in capability probe. Run only after configuring local credentials."""
import argparse
import asyncio
import os
from decimal import Decimal
from .contracts import Snapshot
from .main import ROOT
from .store import Store
from .tinker_policy import TinkerPolicy, TinkerTransport


async def run(max_usd):
    limit=Decimal(max_usd)
    if not limit.is_finite() or limit<=0 or limit>Decimal('.05'):
        raise SystemExit('Probe sublimit must be positive and at most $0.05')
    store=Store(os.getenv('INTERACTION_DB',str(ROOT/'data/playground.sqlite')))
    policy=TinkerPolicy(TinkerTransport(store,max_usd=limit))
    decision=await policy.decide(Snapshot(text='This is basically an example.',prompt='Underline filler words',prompt_version=1))
    print(f'Outcome: {decision.outcome}; selected action: {decision.selected_action or "unavailable"}')
    print(f'Targeted scores: {"available" if decision.scores else "unavailable"}')
    print(f'Valid action: {"yes" if decision.action else "no"}')
    print(f'Committed upper-bound spend: ${store.usage()["committed_usd"]:.6f}')
    if not decision.action:
        print(decision.reason)
        raise SystemExit(1)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-usd',default='0.05')
    asyncio.run(run(parser.parse_args().max_usd))
