from __future__ import annotations

import asyncio
from weakref import WeakKeyDictionary

# 每个 StreamWriter 对应一把独立的写入锁，防止响应与推送并发 write/drain 互相踩踏
_WRITER_LOCKS: WeakKeyDictionary[asyncio.StreamWriter, asyncio.Lock] = WeakKeyDictionary()


# 获取指定 StreamWriter 对应的串行写入锁
def get_writer_lock(writer: asyncio.StreamWriter) -> asyncio.Lock:
    lock = _WRITER_LOCKS.get(writer)
    if lock is None:
        lock = asyncio.Lock()
        _WRITER_LOCKS[writer] = lock
    return lock


# 在单连接写锁保护下发送一帧 NDJSON 数据并刷新写缓冲区
async def write_frame(writer: asyncio.StreamWriter, payload: bytes) -> None:
    async with get_writer_lock(writer):
        writer.write(payload)
        await writer.drain()
