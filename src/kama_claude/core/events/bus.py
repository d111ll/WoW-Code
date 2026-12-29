from __future__ import annotations

from collections.abc import Awaitable, Callable

from pydantic import BaseModel

type EventHandler = Callable[[BaseModel], Awaitable[None]]


class EventBus:
    # 初始化事件总线订阅者列表
    def __init__(self) -> None:
        self._subscribers: list[EventHandler] = []

    # 注册一个事件处理函数（同一 handler 重复注册时不重复添加）
    def subscribe(self, handler: EventHandler) -> None:
        if handler not in self._subscribers:
            self._subscribers.append(handler)

    # 取消注册指定事件处理函数，按值相等匹配以兼容绑定方法，不存在时静默忽略
    def unsubscribe(self, handler: EventHandler) -> None:
        self._subscribers = [h for h in self._subscribers if h != handler]

    # 按注册顺序依次调用所有订阅者（遍历快照，允许回调内安全退订）
    async def publish(self, event: BaseModel) -> None:
        for handler in list(self._subscribers):
            await handler(event)
