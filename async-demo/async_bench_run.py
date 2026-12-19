import asyncio, time, httpx

async def hit(c, path): 

    r = await c.get(path)
    return r.status_code

async def run(path, n):

    async with httpx.AsyncClient(base_url="http://127.0.0.1:8777", timeout=120,
                                 limits=httpx.Limits(max_connections=200)) as c:

        t = time.time()
        
        codes = await asyncio.gather(*[hit(c, path) for _ in range(n)])
        print(f"{path:18} {n:3d} concurrent requests -> {time.time()-t:5.1f} s   (all 200: {set(codes)=={200}})")

async def main():
    await run("/async_await", 100)
    await run("/def_sync", 100)
    await run("/async_syncnode", 100)
    await run("/async_blocking", 20)

asyncio.run(main())
