from __future__ import annotations

import asyncio
import math
from collections.abc import Awaitable, Callable
from typing import Literal

from kama_claude.core.context import ExecutionContext


# 管理后台 subagent 任务的生命周期：注册、查询、事件等待、批量取消
class BackgroundTaskRegistry:
    # 初始化后台任务与取消清理回调字典
    def __init__(self) -> None:
        self._tasks: dict[str, tuple[asyncio.Task[None], ExecutionContext]] = {}
        self._cancel_cleanups: dict[str, Callable[[], Awaitable[None]]] = {}

    # 注册一个后台任务及其执行上下文（可选注册早取消兜底清理回调）
    def register(
        self,
        run_id: str,
        task: asyncio.Task[None],
        context: ExecutionContext,
        *,
        on_cancel_cleanup: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self._tasks[run_id] = (task, context)
        if on_cancel_cleanup is not None:
            self._cancel_cleanups[run_id] = on_cancel_cleanup

    # 查询后台任务及其上下文；不存在时返回 None
    def get(self, run_id: str) -> tuple[asyncio.Task[None], ExecutionContext] | None:
        return self._tasks.get(run_id)

    # 返回所有已注册的 (task, context) 对，用于 daemon 退出时批量清理
    def all(self) -> list[tuple[asyncio.Task[None], ExecutionContext]]:
        return list(self._tasks.values())

    # 事件驱动等待指定后台任务完成（支持 all/any 模式与超时，超时不取消仍在运行的子任务）
    async def wait(
        self,
        run_ids: list[str],
        *,
        mode: Literal["all", "any"] = "all",
        timeout_s: float = 120.0,
    ) -> tuple[list[str], list[str], list[str]]:
        if isinstance(timeout_s, bool) or not math.isfinite(timeout_s):
            raise ValueError("timeout_s must be a finite number")
        effective_timeout = max(0.0, float(timeout_s))

        unique_ids = list(dict.fromkeys(run_ids))
        unknown: list[str] = []
        known_pairs: list[tuple[str, asyncio.Task[None]]] = []
        for rid in unique_ids:
            entry = self._tasks.get(rid)
            if entry is None:
                unknown.append(rid)
            else:
                known_pairs.append((rid, entry[0]))

        if not known_pairs:
            return [], [], unknown

        already_done = [rid for rid, task in known_pairs if task.done()]
        if mode == "any" and already_done:
            pending = [rid for rid, task in known_pairs if not task.done()]
            return already_done, pending, unknown

        pending_tasks = [task for _, task in known_pairs if not task.done()]
        if pending_tasks:
            return_when = (
                asyncio.FIRST_COMPLETED if mode == "any" else asyncio.ALL_COMPLETED
            )
            await asyncio.wait(
                pending_tasks, timeout=effective_timeout, return_when=return_when
            )

        done_ids = [rid for rid, task in known_pairs if task.done()]
        pending_ids = [rid for rid, task in known_pairs if not task.done()]
        return done_ids, pending_ids, unknown

    # 取消所有仍在运行的后台 subagent 任务并等待其退出，必要时触发早取消兜底事件发布
    async def cancel_all(self) -> int:
        pending_items = [
            (rid, task) for rid, (task, _) in self._tasks.items() if not task.done()
        ]
        for _, task in pending_items:
            task.cancel()
        if pending_items:
            await asyncio.gather(*(t for _, t in pending_items), return_exceptions=True)
        for rid, _ in pending_items:
            cleanup = self._cancel_cleanups.get(rid)
            if cleanup is not None:
                await cleanup()
        return len(pending_items)
