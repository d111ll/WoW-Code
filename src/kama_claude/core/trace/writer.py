from __future__ import annotations

import asyncio
import logging
from pathlib import Path

from kama_claude.core.trace.record import TraceRecord

logger = logging.getLogger(__name__)

_DEFAULT_QUEUE_MAXSIZE = 4096
_DEFAULT_MAX_BYTES = 50 * 1024 * 1024  # 50 MB 自动轮转
_DEFAULT_BACKUP_COUNT = 3


class TraceWriter:
    # 初始化 TraceWriter；支持有界队列防 OOM 与按文件大小自动轮转
    def __init__(
        self,
        path: Path,
        *,
        queue_maxsize: int = _DEFAULT_QUEUE_MAXSIZE,
        max_bytes: int = _DEFAULT_MAX_BYTES,
        backup_count: int = _DEFAULT_BACKUP_COUNT,
    ) -> None:
        self._path = path
        self._queue: asyncio.Queue[TraceRecord] = asyncio.Queue(maxsize=queue_maxsize)
        self._max_bytes = max_bytes
        self._backup_count = backup_count
        self._dropped = 0
        self._task: asyncio.Task[None] | None = None

    # 创建目录、启动后台 drain task
    async def start(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._task = asyncio.create_task(self._drain())

    # 等待队列清空后取消 drain task
    async def stop(self) -> None:
        await self._queue.join()
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    # 非阻塞地将 record 放入有界写入队列；队列满时丢弃并记录计数防止内存膨胀
    def emit(self, record: TraceRecord) -> None:
        try:
            self._queue.put_nowait(record)
        except asyncio.QueueFull:
            self._dropped += 1
            if self._dropped == 1 or self._dropped % 100 == 0:
                logger.warning("TraceWriter queue full; dropped %d record(s)", self._dropped)

    # 按 backup_count 轮转历史 trace 文件（path -> path.1 -> ... -> path.N）
    def _rotate_files(self) -> None:
        if self._backup_count <= 0:
            if self._path.exists():
                self._path.unlink()
            return
        for idx in range(self._backup_count, 0, -1):
            src = self._path if idx == 1 else self._path.with_name(f"{self._path.name}.{idx - 1}")
            dst = self._path.with_name(f"{self._path.name}.{idx}")
            if src.exists():
                src.replace(dst)

    # 持续从队列读取 record 并以 UTF-8 追加写入文件，超限时触发轮转
    async def _drain(self) -> None:
        f = open(self._path, "a", encoding="utf-8")
        try:
            while True:
                record = await self._queue.get()
                try:
                    line = record.model_dump_json() + "\n"
                    f.write(line)
                    f.flush()
                    if self._max_bytes > 0 and f.tell() >= self._max_bytes:
                        f.close()
                        try:
                            self._rotate_files()
                        except OSError as exc:
                            logger.warning("TraceWriter rotation skipped due to OS error: %s", exc)
                        f = open(self._path, "a", encoding="utf-8")
                finally:
                    self._queue.task_done()
        finally:
            if not f.closed:
                f.close()
