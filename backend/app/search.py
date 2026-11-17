import asyncio
import html
import os
import re
from decimal import Decimal, InvalidOperation
from urllib.parse import urlparse
import httpx
from .contracts import Source, Tool, uid


class SearchAdapter:
    def __init__(self,store,source='fixture',client=None):
        self.store,self.source,self.client=store,source,client

    async def search(self,tool: Tool):
        if self.source=='fixture':
            await asyncio.sleep(.3)
            return tool.model_copy(update=dict(state='ready',provenance='fixture',sources=[Source(id='apollo-example',title='Apollo 11 · example evidence',url='https://www.nasa.gov/mission/apollo-11/',excerpt='Apollo 11 landed on the Moon on July 20, 1969.')]))
        key=os.getenv('BRAVE_SEARCH_API_KEY')
        try:
            cost=Decimal(os.getenv('SEARCH_COST_USD_PER_REQUEST',''))
            if not key or not cost.is_finite() or cost<=0:
                raise ValueError()
        except (ValueError,InvalidOperation):
            return tool.model_copy(update=dict(state='failed',provenance='brave',reason='Configure BRAVE_SEARCH_API_KEY and SEARCH_COST_USD_PER_REQUEST locally'))
        request_id=uid()
        self.store.reserve(request_id,cost)
        try:
            if self.client:
                response=await self.client.get('https://api.search.brave.com/res/v1/web/search',params={'q':tool.query,'count':5},headers={'X-Subscription-Token':key})
            else:
                async with httpx.AsyncClient(timeout=15) as client:
                    response=await client.get('https://api.search.brave.com/res/v1/web/search',params={'q':tool.query,'count':5},headers={'X-Subscription-Token':key})
            response.raise_for_status()
            self.store.settle(request_id,cost)
            sources=[]
            seen=set()
            for row in response.json().get('web',{}).get('results',[]):
                url=row.get('url','')
                if urlparse(url).scheme not in ('http','https') or url in seen:
                    continue
                excerpt=html.unescape(re.sub('<[^>]+>','',row.get('description','')))[:1000]
                if not excerpt:
                    continue
                seen.add(url)
                sources.append(Source(id=uid(),title=str(row.get('title','Source'))[:300],url=url,excerpt=excerpt))
                if len(sources)==5:
                    break
            return tool.model_copy(update=dict(state='ready' if sources else 'failed',sources=sources,provenance='brave',reason='' if sources else 'Search returned no usable evidence'))
        except Exception as exc:
            return tool.model_copy(update=dict(state='failed',provenance='brave',reason=f'{type(exc).__name__}: lookup failed; not retried'))
