from __future__ import annotations

import logging
from pathlib import Path
from typing import IO

from pydantic import BaseModel

from kama_claude.core.events.bus import EventBus

logger = logging.getLogger(__name__)


class EventWriter:
    # 初始化事件写入器；指定 run_id 时仅写入该 run 及直接子 agent 生命周期事件
    def __init__(self, path: Path, *, run_id: str | None = None) -> None:
        self._path = path
        self._run_id = run_id
        self._file: IO[str] | None = None
        self._buses: list[EventBus] = []

    # 打开事件文件（追加模式），供 async with 使用
    async def __aenter__(self) -> EventWriter:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = open(self._path, "a", encoding="utf-8")
        return self

    # 退订所有已绑定的 EventBus 并关闭事件文件，杜绝常驻总线订阅者泄漏
    async def __aexit__(self, *args: object) -> None:
        for bus in self._buses:
            bus.unsubscribe(self.handle)
        self._buses.clear()
        if self._file is not None:
            self._file.close()
            self._file = None

    # 判断事件是否属于当前 writer 关注的 run_id（兼容子 agent 的 parent_run_id）
    def _matches_run(self, event: BaseModel) -> bool:
        if self._run_id is None:
            return True
        if getattr(event, "run_id", None) == self._run_id:
            return True
        return getattr(event, "parent_run_id", None) == self._run_id

    # 将匹配事件序列化为 JSON 行并写入文件，写入失败时记录日志但不抛出异常
    async def handle(self, event: BaseModel) -> None:
        if self._file is None or not self._matches_run(event):
            return
        try:
            self._file.write(event.model_dump_json() + "\n")
            self._file.flush()
        except (OSError, ValueError) as e:
            logger.error("EventWriter: failed to write event: %s", e)

    # 将 handle 注册为 bus 的订阅者，并记录总线引用以便退出时自动退订
    def subscribe(self, bus: EventBus) -> None:
        bus.subscribe(self.handle)
        if bus not in self._buses:
            self._buses.append(bus)
