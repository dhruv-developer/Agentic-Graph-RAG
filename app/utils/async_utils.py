import asyncio

async def run_parallel(*coros):
    return await asyncio.gather(*coros)
