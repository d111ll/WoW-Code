from __future__ import annotations

from pydantic import BaseModel

from kama_claude.core.events.bus import EventBus


class _FakeEvent(BaseModel):
    value: str


# 功能：验证 publish 后订阅者能收到事件对象
# 设计：用内联 handler 收集事件引用，断言 is 而非 ==，排除序列化中间步骤的干扰
async def test_publish_reaches_subscriber() -> None:
    bus = EventBus()
    received: list[BaseModel] = []

    async def handler(event: BaseModel) -> None:
        received.append(event)

    bus.subscribe(handler)
    event = _FakeEvent(value="hello")
    await bus.publish(event)
    assert received == [event]


# 功能：验证多个订阅者都能独立收到同一事件
# 设计：两个独立计数器分别累加，避免共享状态掩盖某一订阅者未被调用的情况
async def test_multiple_subscribers_all_receive() -> None:
    bus = EventBus()
    counts = [0, 0]

    async def h1(e: BaseModel) -> None:
        counts[0] += 1

    async def h2(e: BaseModel) -> None:
        counts[1] += 1

    bus.subscribe(h1)
    bus.subscribe(h2)
    await bus.publish(_FakeEvent(value="x"))
    assert counts == [1, 1]


# 功能：验证多个订阅者按注册顺序被依次调用
# 设计：用追加整数到列表来记录调用次序，因为 bus 的顺序语义是 AgentLoop 事件序列正确性的前提
async def test_subscribers_called_in_order() -> None:
    bus = EventBus()
    order: list[int] = []

    async def h1(e: BaseModel) -> None:
        order.append(1)

    async def h2(e: BaseModel) -> None:
        order.append(2)

    bus.subscribe(h1)
    bus.subscribe(h2)
    await bus.publish(_FakeEvent(value="x"))
    assert order == [1, 2]


# 功能：验证无订阅者时 publish 不抛异常（空 bus 边界条件）
# 设计：只调用 publish，不断言返回值，以"不引发异常"作为唯一判据
async def test_no_subscribers_publish_is_noop() -> None:
    bus = EventBus()
    await bus.publish(_FakeEvent(value="x"))  # should not raise


# 功能：验证 unsubscribe 后不再接收事件，且重复 unsubscribe 不报错
# 设计：先订阅发一次事件，退订后再发一次事件并重复退订，断言计数停在 1 且不抛异常
async def test_unsubscribe_stops_delivery_and_is_idempotent() -> None:
    bus = EventBus()
    received: list[BaseModel] = []

    # 收集收到的事件
    async def handler(event: BaseModel) -> None:
        received.append(event)

    bus.subscribe(handler)
    await bus.publish(_FakeEvent(value="first"))
    bus.unsubscribe(handler)
    bus.unsubscribe(handler)
    await bus.publish(_FakeEvent(value="second"))

    assert len(received) == 1
    assert received[0] == _FakeEvent(value="first")


# 功能：验证订阅者在回调中退订自身不会跳过后续其他订阅者
# 设计：h1 在回调内执行 bus.unsubscribe(h1)，断言 h2 仍在同一轮 publish 中被正常调用
async def test_unsubscribe_inside_handler_does_not_skip_siblings() -> None:
    bus = EventBus()
    called: list[str] = []

    # 首次触发即退订自身
    async def h1(event: BaseModel) -> None:
        called.append("h1")
        bus.unsubscribe(h1)

    # 验证兄弟订阅者不被跳过
    async def h2(event: BaseModel) -> None:
        called.append("h2")

    bus.subscribe(h1)
    bus.subscribe(h2)
    await bus.publish(_FakeEvent(value="x"))
    await bus.publish(_FakeEvent(value="y"))

    assert called == ["h1", "h2", "h2"]


# 功能：验证绑定方法（bound method）可以通过重新获取的属性引用正确退订
# 设计：每次访问 obj.on_event 会生成新包装对象，断言退订后不再触发，防回归 is not 缺陷
async def test_unsubscribe_bound_method_removes_subscriber() -> None:
    class _Listener:
        # 初始化接收计数
        def __init__(self) -> None:
            self.count = 0

        # 事件回调，累加计数
        async def on_event(self, event: BaseModel) -> None:
            self.count += 1

    bus = EventBus()
    listener = _Listener()
    bus.subscribe(listener.on_event)
    await bus.publish(_FakeEvent(value="1"))
    bus.unsubscribe(listener.on_event)
    await bus.publish(_FakeEvent(value="2"))
    assert listener.count == 1
    assert bus._subscribers == []
