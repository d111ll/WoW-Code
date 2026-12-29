from __future__ import annotations

import asyncio
import socket

from kama_claude.core.transport.socket_server import SocketServer


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# 功能：验证客户端断开后 SocketServer 调用 broadcaster.unsubscribe(writer) 清理订阅
# 设计：用内联 MockBroadcaster 捕获 unsubscribe 调用并设置 asyncio.Event，避免 sleep 轮询；
#       等待 Event 而非断言调用次数，确保时序正确性而不依赖竞态假设
async def test_broadcaster_unsubscribe_called_on_disconnect() -> None:
    unsubscribed = asyncio.Event()

    class MockBroadcaster:
        def unsubscribe(self, writer: object) -> None:
            unsubscribed.set()

    port = _free_port()
    server = SocketServer("127.0.0.1", port, broadcaster=MockBroadcaster())  # type: ignore[arg-type]
    await server.start()

    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.close()
        await writer.wait_closed()

        await asyncio.wait_for(unsubscribed.wait(), timeout=2.0)
    finally:
        await server.stop()


# 功能：验证不传入 broadcaster 时 SocketServer 仍可正常启动和停止（backward-compatible 默认值）
# 设计：直接实例化 SocketServer(host, port)（无 broadcaster），start/stop 不抛异常即为通过；
#       回归测试确保新参数的默认值 None 不破坏现有调用方
async def test_no_broadcaster_server_starts_and_stops() -> None:
    port = _free_port()
    server = SocketServer("127.0.0.1", port)
    await server.start()
    await server.stop()


# 功能：验证客户端断开时 SocketServer 触发 on_disconnect 回调并可联动取消挂起权限审批
# 设计：接入真实 PermissionManager 与 CoreApp._on_client_disconnect 语义，验证客户端断开后挂起审批立即被拒绝而非等 60s 超时
async def test_on_disconnect_cancels_pending_session_permissions() -> None:
    from kama_claude.core.app import CoreApp
    from kama_claude.core.permissions.manager import PermissionManager

    app = CoreApp()
    mgr = PermissionManager(timeout_s=30.0)
    app._permission_manager = mgr

    disconnected = asyncio.Event()

    # 记录断连回调并触发 CoreApp 断连清理逻辑
    def _on_disc(writer: asyncio.StreamWriter) -> None:
        app._on_client_disconnect(writer)
        disconnected.set()

    port = _free_port()
    server = SocketServer("127.0.0.1", port, on_disconnect=_on_disc)

    # 注册一个绑定当前连接到 sess-disc 的测试命令
    async def _bind_handler(params: dict[str, object]) -> dict[str, object]:
        app._bind_writer_session("sess-disc")
        return {"ok": True}

    server.register("test.bind", _bind_handler)
    await server.start()

    try:
        reader, writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b'{"jsonrpc":"2.0","id":"1","method":"test.bind","params":{}}\n')
        await writer.drain()
        await asyncio.wait_for(reader.readline(), timeout=2.0)

        # 收集事件占位回调
        async def _emit(event: dict[str, object]) -> None:
            pass

        wait_task = asyncio.create_task(
            mgr.check_and_wait("tu-1", "bash", {"command": "echo hi"}, "sess-disc", _emit)
        )
        await asyncio.sleep(0.05)

        writer.close()
        await writer.wait_closed()
        await asyncio.wait_for(disconnected.wait(), timeout=2.0)

        allowed, decision = await asyncio.wait_for(wait_task, timeout=2.0)
        assert allowed is False
        assert decision == "deny_once"
    finally:
        await server.stop()
