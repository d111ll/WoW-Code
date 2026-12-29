from __future__ import annotations

import asyncio
import io
import json
import socket
import threading
from collections.abc import Awaitable, Callable
from typing import Any

import pytest

from kama_claude.cli.commands.acp import _OVERSIZED_LINE, _start_bounded_stdin_reader
from kama_claude.core.acp import (
    ACP_PROTOCOL_VERSION,
    AcpBridge,
    classify_tool_kind,
    extract_acp_prompt_text,
    map_acp_permission_outcome,
    translate_history_to_acp_updates,
    translate_kama_event_to_acp,
)
from kama_claude.core.acp.protocol import (
    ERR_INTERNAL,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_PARSE,
    ERR_SESSION_BUSY,
)
from kama_claude.core.bus.commands import (
    EventSubscribeCommand,
    EventSubscribeResult,
    SessionCreateCommand,
    SessionCreateResult,
)
from kama_claude.core.transport.ipc_broadcaster import IpcEventBroadcaster
from kama_claude.core.transport.socket_client import IpcError, SocketClient
from kama_claude.core.transport.socket_server import SocketServer, get_connection_writer


# 内存模拟守护进程客户端，支持精确驱动并发事件推送、权限阻塞与取消交互
class _FakeDaemon:
    # 初始化假守护进程状态与自定义命令处理器钩子
    def __init__(self) -> None:
        self._handlers: list[Callable[[dict[str, Any]], Awaitable[None]]] = []
        self.commands: list[tuple[str, dict[str, Any]]] = []
        self._sid_seq = 0
        self.on_send_message: Callable[[str, str], Awaitable[dict[str, Any]]] | None = None
        self.history: dict[str, list[dict[str, Any]]] = {}
        self.permission_decisions: list[tuple[str, str]] = []
        self.cancelled_sessions: list[str] = []

    # 注册事件回调
    def on_event(self, handler: Callable[[dict[str, Any]], Awaitable[None]]) -> None:
        self._handlers.append(handler)

    # 主动向桥接器推送一条守护进程事件
    async def emit(self, event: dict[str, Any]) -> None:
        for h in list(self._handlers):
            await h(event)

    # 处理来自 AcpBridge 的 JSON-RPC 命令
    async def send_command(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.commands.append((method, dict(params)))
        if method == "event.subscribe":
            return {"subscription_id": "sub-1", "replayed_count": 0}
        if method == "session.create":
            self._sid_seq += 1
            return {"session_id": f"sess-{self._sid_seq}", "status": "active"}
        if method == "session.resume":
            return {
                "session_id": params["session_id"],
                "status": "active",
                "title": "resumed",
                "message_count": len(self.history.get(params["session_id"], [])),
            }
        if method == "session.get_history":
            return {"messages": self.history.get(params["session_id"], [])}
        if method == "session.send_message":
            if self.on_send_message is not None:
                return await self.on_send_message(params["session_id"], params["content"])
            return {"run_id": "run-default"}
        if method == "permission.respond":
            self.permission_decisions.append((params["tool_use_id"], params["decision"]))
            return {"ok": True}
        if method == "run.cancel":
            self.cancelled_sessions.append(str(params.get("session_id", "")))
            return {"cancelled": True, "run_id": "run-1"}
        if method == "session.close":
            return {"status": "closed"}
        return {}


# 功能：验证 ACP 协议纯转换函数（工具分类、富文本/资源提取、权限 fail-closed 映射与事件/历史翻译）
# 设计：覆盖全部主要内容块类型、未知/取消审批回退 deny_once，以及 Anthropic 历史块到 ACP sessionUpdate 的精确映射
def test_acp_protocol_helpers_and_fail_closed_permissions() -> None:
    assert classify_tool_kind("read_file") == "read"
    assert classify_tool_kind("edit_file") == "edit"
    assert classify_tool_kind("grep_search") == "search"
    assert classify_tool_kind("bash") == "execute"
    assert classify_tool_kind("custom__tool") == "other"

    text = extract_acp_prompt_text(
        [
            {"type": "text", "text": "Fix bug"},
            {
                "type": "resource",
                "resource": {"uri": "file:///a.py", "text": "x = 1"},
            },
            {"type": "resource_link", "name": "Spec", "uri": "https://spec"},
        ]
    )
    assert "Fix bug" in text
    assert "[resource: file:///a.py]\nx = 1" in text
    assert "[resource_link: Spec (https://spec)]" in text
    assert extract_acp_prompt_text("plain") == "plain"
    with pytest.raises(ValueError):
        extract_acp_prompt_text(123)

    # 权限决策映射：仅白名单决策放行，非字典 outcome 含 optionId 绝不可穿透，cancelled/未知值一律 fail-closed
    assert map_acp_permission_outcome({"outcome": {"outcome": "selected", "optionId": "allow_once"}}) == "allow_once"
    assert map_acp_permission_outcome({"outcome": {"outcome": "selected", "optionId": "always_allow"}}) == "always_allow"
    assert map_acp_permission_outcome({"outcome": {"outcome": "cancelled"}}) == "deny_once"
    assert map_acp_permission_outcome({"outcome": "cancelled", "optionId": "allow_once"}) == "deny_once"
    assert map_acp_permission_outcome({"outcome": None, "optionId": "allow_once"}) == "deny_once"
    assert map_acp_permission_outcome({"optionId": "allow_once"}) == "allow_once"
    assert map_acp_permission_outcome({"outcome": {"outcome": "selected", "optionId": "sudo_all"}}) == "deny_once"
    assert map_acp_permission_outcome("bad") == "deny_once"

    # 事件翻译与历史翻译
    u_tok = translate_kama_event_to_acp({"type": "llm.token", "token": "hello"})
    assert u_tok is not None and u_tok["sessionUpdate"] == "agent_message_chunk"
    assert translate_kama_event_to_acp({"type": "llm.token", "token": ""}) is None
    u_fail = translate_kama_event_to_acp(
        {"type": "tool.call_failed", "tool_use_id": "t1", "error_class": "timeout", "error_message": "boom"}
    )
    assert u_fail is not None and u_fail["status"] == "failed"

    hist_updates = translate_history_to_acp_updates(
        [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hmm"},
                    {"type": "tool_use", "id": "u1", "name": "read_file", "input": {"path": "a.py"}},
                    {"type": "text", "text": "reading"},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "u1", "content": "err", "is_error": True}
                ],
            },
        ]
    )
    assert [u["sessionUpdate"] for u in hist_updates] == [
        "user_message_chunk",
        "agent_thought_chunk",
        "tool_call",
        "agent_message_chunk",
        "tool_call_update",
    ]
    assert hist_updates[-1]["status"] == "failed"


# 功能：验证 ACP 完整生命周期（initialize → session/new → session/prompt 流式更新 → 双向权限审批不死锁 → session/close）
# 设计：在 session.send_message 执行期间由假守护进程推送 token/tool/permission.requested，编辑器并发回复权限决策并校验无死锁完成
@pytest.mark.asyncio
async def test_acp_full_lifecycle_and_bidirectional_permission_without_deadlock() -> None:
    daemon = _FakeDaemon()
    sent: list[dict[str, Any]] = []
    perm_seen = asyncio.Event()
    perm_responded = asyncio.Event()

    # 收集桥接器输出的 JSON-RPC 行并通知权限请求到达
    async def _capture(line: str) -> None:
        msg = json.loads(line)
        sent.append(msg)
        if msg.get("method") == "session/request_permission":
            perm_seen.set()

    bridge = AcpBridge(daemon, _capture)
    await bridge.start()

    # 模拟真实守护进程：发送消息 → 触发流式 token + 工具 + 权限挂起 → 收到决策后结束
    async def _sim_send(sid: str, content: str) -> dict[str, Any]:
        await daemon.emit(
            {"type": "session.message_received", "session_id": sid, "content": content}
        )
        await daemon.emit({"type": "run.started", "run_id": "run-42", "goal": content})
        await daemon.emit({"type": "llm.token", "run_id": "run-42", "token": "Thinking... "})
        await daemon.emit(
            {
                "type": "tool.call_started",
                "run_id": "run-42",
                "tool_use_id": "tu-1",
                "tool_name": "edit_file",
                "params": {"path": "a.py"},
            }
        )
        await daemon.emit(
            {
                "type": "permission.requested",
                "run_id": "run-42",
                "session_id": sid,
                "tool_use_id": "tu-1",
                "tool_name": "edit_file",
                "params": {"path": "a.py"},
                "param_preview": "path='a.py'",
            }
        )
        await asyncio.wait_for(perm_responded.wait(), timeout=2.0)
        await daemon.emit(
            {
                "type": "tool.call_finished",
                "run_id": "run-42",
                "tool_use_id": "tu-1",
                "tool_name": "edit_file",
                "elapsed_ms": 12,
                "output": "edited a.py",
            }
        )
        await daemon.emit(
            {"type": "run.finished", "run_id": "run-42", "status": "success", "steps": 2}
        )
        return {"run_id": "run-42"}

    daemon.on_send_message = _sim_send

    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})
    )
    assert sent[-1]["result"]["protocolVersion"] == ACP_PROTOCOL_VERSION
    assert sent[-1]["result"]["agentCapabilities"]["loadSession"] is True

    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "/repo/demo"}})
    )
    sid = sent[-1]["result"]["sessionId"]
    assert sid == "sess-1"

    # 发起 session/prompt（异步后台执行，不会阻塞后续 stdin 权限回复）
    await bridge.handle_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "edit a.py"}]},
            }
        )
    )

    await asyncio.wait_for(perm_seen.wait(), timeout=2.0)
    perm_req = next(m for m in sent if m.get("method") == "session/request_permission")
    assert perm_req["params"]["toolCall"]["toolCallId"] == "tu-1"

    # 编辑器通过 stdin 回复允许决策
    await bridge.handle_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": perm_req["id"],
                "result": {"outcome": {"outcome": "selected", "optionId": "allow_once"}},
            }
        )
    )
    # 等待桥接把决策转发给守护进程后唤醒模拟 run
    for _ in range(50):
        if daemon.permission_decisions:
            perm_responded.set()
            break
        await asyncio.sleep(0.01)
    assert daemon.permission_decisions == [("tu-1", "allow_once")]

    # 等待 prompt 响应返回 stopReason=end_turn
    for _ in range(50):
        if any(m.get("id") == 3 for m in sent):
            break
        await asyncio.sleep(0.01)
    prompt_resp = next(m for m in sent if m.get("id") == 3)
    assert prompt_resp["result"]["stopReason"] == "end_turn"

    updates = [m["params"]["update"]["sessionUpdate"] for m in sent if m.get("method") == "session/update"]
    assert "agent_message_chunk" in updates
    assert "tool_call" in updates
    assert "tool_call_update" in updates

    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "session/close", "params": {"sessionId": sid}})
    )
    assert any(m.get("id") == 4 and "result" in m for m in sent)
    await bridge.close()


# 功能：验证 session/cancel 在 prompt 与权限审批挂起期间能立即解除权限审批（fail-closed）并返回 stopReason="cancelled"
# 设计：挂起 session.send_message 与 permission.requested，发送 session/cancel 通知后验证权限自动 deny_once 且 prompt 返回 cancelled
@pytest.mark.asyncio
async def test_acp_session_cancel_unblocks_permission_and_returns_cancelled() -> None:
    daemon = _FakeDaemon()
    sent: list[dict[str, Any]] = []
    perm_seen = asyncio.Event()
    release_run = asyncio.Event()

    # 收集桥接输出并标记权限卡片已发出
    async def _capture(line: str) -> None:
        msg = json.loads(line)
        sent.append(msg)
        if msg.get("method") == "session/request_permission":
            perm_seen.set()

    bridge = AcpBridge(daemon, _capture)
    await bridge.start()

    # 模拟长时间挂起并在收到取消后退出的 run
    async def _sim_send(sid: str, content: str) -> dict[str, Any]:
        await daemon.emit(
            {
                "type": "permission.requested",
                "run_id": "run-c",
                "session_id": sid,
                "tool_use_id": "tu-c",
                "tool_name": "bash",
                "params": {"command": "rm -rf build"},
                "param_preview": "command='rm -rf build'",
            }
        )
        await release_run.wait()
        await daemon.emit(
            {
                "type": "run.finished",
                "run_id": "run-c",
                "status": "failed",
                "reason": "cancelled",
                "steps": 1,
            }
        )
        return {"run_id": "run-c"}

    daemon.on_send_message = _sim_send
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": 1}}))
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {}}))
    sid = sent[-1]["result"]["sessionId"]

    await bridge.handle_line(
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "session/prompt",
                "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "clean"}]},
            }
        )
    )
    await asyncio.wait_for(perm_seen.wait(), timeout=2.0)

    # 发送 ACP session/cancel 通知（无 id）
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}})
    )
    assert sid in daemon.cancelled_sessions
    for _ in range(50):
        if daemon.permission_decisions:
            break
        await asyncio.sleep(0.01)
    assert daemon.permission_decisions == [("tu-c", "deny_once")]

    release_run.set()
    for _ in range(50):
        if any(m.get("id") == 2 for m in sent):
            break
        await asyncio.sleep(0.01)
    resp = next(m for m in sent if m.get("id") == 2)
    assert resp["result"]["stopReason"] == "cancelled"
    await bridge.close()


# 功能：验证并发多会话事件路由零串台、子代理事件按 parent_run_id 归属到父会话，以及 session/load 历史回放与协议错误码
# 设计：并发启动 s1/s2 两个会话（s1 派生子代理）校验输出精确隔离；验证 session/load 回放及全部 JSON-RPC 错误码（Parse/Invalid/MethodNotFound/Params/Busy）
@pytest.mark.asyncio
async def test_acp_multi_session_subagent_routing_load_and_error_codes() -> None:
    daemon = _FakeDaemon()
    daemon.history["sess-old"] = [
        {"role": "user", "content": "old q"},
        {"role": "assistant", "content": [{"type": "text", "text": "old a"}]},
    ]
    sent: list[dict[str, Any]] = []
    hold = asyncio.Event()

    # 收集全部输出消息
    async def _capture(line: str) -> None:
        sent.append(json.loads(line))

    bridge = AcpBridge(daemon, _capture)
    await bridge.start()

    # 未 initialize 直接发 session/new 必须返回 ERR_INVALID_REQUEST
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 9, "method": "session/new", "params": {}}))
    assert sent[-1]["error"]["code"] == ERR_INVALID_REQUEST
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}))

    # 测试 session/load 历史恢复回放
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "session/load", "params": {"sessionId": "sess-old"}})
    )
    load_updates = [m["params"] for m in sent if m.get("method") == "session/update"]
    assert len(load_updates) == 2
    assert load_updates[0]["sessionId"] == "sess-old"
    assert load_updates[0]["update"]["sessionUpdate"] == "user_message_chunk"
    assert load_updates[1]["update"]["sessionUpdate"] == "agent_message_chunk"

    # 创建两个并发会话 s1 与 s2
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 11, "method": "session/new", "params": {}}))
    s1 = sent[-1]["result"]["sessionId"]
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 12, "method": "session/new", "params": {}}))
    s2 = sent[-1]["result"]["sessionId"]

    # 模拟双会话并发执行且 s1 派生子代理
    async def _concurrent_send(sid: str, content: str) -> dict[str, Any]:
        rid = f"run-{sid}"
        await daemon.emit(
            {"type": "session.message_received", "session_id": sid, "content": content}
        )
        await daemon.emit({"type": "run.started", "run_id": rid, "goal": content})
        await daemon.emit({"type": "llm.token", "run_id": rid, "token": f"tok-{sid}"})
        if sid == s1:
            await daemon.emit(
                {
                    "type": "subagent.started",
                    "run_id": "sub-child-1",
                    "parent_run_id": rid,
                    "description": "scan repo",
                }
            )
            await daemon.emit({"type": "llm.token", "run_id": "sub-child-1", "token": "sub-tok"})
        await hold.wait()
        await daemon.emit({"type": "run.finished", "run_id": rid, "status": "success", "steps": 1})
        return {"run_id": rid}

    daemon.on_send_message = _concurrent_send

    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 21, "method": "session/prompt", "params": {"sessionId": s1, "prompt": [{"type": "text", "text": "goal-1"}]}})
    )
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 22, "method": "session/prompt", "params": {"sessionId": s2, "prompt": [{"type": "text", "text": "goal-2"}]}})
    )
    # 同一会话并发第二个 prompt 必须返回 ERR_SESSION_BUSY
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 23, "method": "session/prompt", "params": {"sessionId": s1, "prompt": [{"type": "text", "text": "dup"}]}})
    )
    busy_err = next(m for m in sent if m.get("id") == 23)
    assert busy_err["error"]["code"] == ERR_SESSION_BUSY

    await asyncio.sleep(0.05)
    hold.set()
    for _ in range(50):
        if any(m.get("id") == 21 for m in sent) and any(m.get("id") == 22 for m in sent):
            break
        await asyncio.sleep(0.01)

    s1_texts = [
        m["params"]["update"]["content"]["text"]
        for m in sent
        if m.get("method") == "session/update"
        and m["params"]["sessionId"] == s1
        and "content" in m["params"]["update"]
    ]
    s2_texts = [
        m["params"]["update"]["content"]["text"]
        for m in sent
        if m.get("method") == "session/update"
        and m["params"]["sessionId"] == s2
        and "content" in m["params"]["update"]
    ]
    assert f"tok-{s1}" in s1_texts and "sub-tok" in s1_texts
    assert f"tok-{s2}" not in s1_texts
    assert f"tok-{s2}" in s2_texts and "sub-tok" not in s2_texts

    # 各类协议错误码覆盖
    await bridge.handle_line("{bad json")
    assert sent[-1]["error"]["code"] == ERR_PARSE
    await bridge.handle_line("123")
    assert sent[-1]["error"]["code"] == ERR_INVALID_REQUEST
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": True, "method": "initialize"}))
    assert sent[-1]["error"]["code"] == ERR_INVALID_REQUEST
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 30, "method": "unknown/op"}))
    assert sent[-1]["error"]["code"] == ERR_METHOD_NOT_FOUND
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 31, "method": "session/prompt", "params": [1, 2]}))
    assert sent[-1]["error"]["code"] == ERR_INVALID_PARAMS
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 32, "method": "session/prompt", "params": {"sessionId": "ghost", "prompt": [{"type": "text", "text": "x"}]}}))
    assert sent[-1]["error"]["code"] == ERR_INVALID_PARAMS
    await bridge.close()


# 功能：验证 AcpBridge 经真实 TCP SocketClient ↔ SocketServer 链路完成握手、事件订阅与 session/new 往返
# 设计：在本地随机空闲端口启动真实 SocketServer，接入真实 SocketClient + AcpBridge 验证无 mock 网络全链路互通
@pytest.mark.asyncio
async def test_acp_bridge_over_real_tcp_socket_server() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    broadcaster = IpcEventBroadcaster()
    server = SocketServer("127.0.0.1", port, broadcaster)

    # 处理真实 TCP event.subscribe 请求
    async def _sub(params: dict[str, Any]) -> EventSubscribeResult:
        cmd = EventSubscribeCommand.model_validate(params)
        sub_id = broadcaster.subscribe(get_connection_writer(), cmd.topics, cmd.scope)
        return EventSubscribeResult(subscription_id=sub_id)

    # 处理真实 TCP session.create 请求
    async def _create(params: dict[str, Any]) -> SessionCreateResult:
        SessionCreateCommand.model_validate(params)
        return SessionCreateResult(session_id="tcp-sess-1", status="active")

    server.register("event.subscribe", _sub)
    server.register("session.create", _create)
    await server.start()

    client = SocketClient("127.0.0.1", port)
    await client.connect()
    ev_task = asyncio.create_task(client.run_event_loop())
    out_lines: list[dict[str, Any]] = []

    # 收集经真实 TCP 往返后的 ACP 输出帧
    async def _sink(line: str) -> None:
        out_lines.append(json.loads(line))

    bridge = AcpBridge(client, _sink)
    try:
        await bridge.start()
        await bridge.handle_line(
            json.dumps({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": 1}})
        )
        await bridge.handle_line(
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session/new", "params": {"cwd": "."}})
        )
        assert out_lines[-1]["result"]["sessionId"] == "tcp-sess-1"
        # 验证 SocketClient 并发多次 send_command 经写锁序列化全部安全返回且 _pending 无残留
        concurrent = await asyncio.gather(
            client.send_command("session.create", {"mode": "chat", "title": "a"}),
            client.send_command("session.create", {"mode": "chat", "title": "b"}),
            client.send_command("session.create", {"mode": "chat", "title": "c"}),
        )
        assert len(concurrent) == 3
        assert client._pending == {}
    finally:
        await bridge.close()
        await client.close()
        ev_task.cancel()
        await asyncio.gather(ev_task, return_exceptions=True)
        await server.stop()


# 功能：验证并发相同 prompt 与 /skill 经显式 run_id/session_id 实现 O(1) 零串台路由，且外部客户端事件零串台、零 _run_finish_info 泄漏
# 设计：s1/s2 并发发送相同 "hello" 并故意逆序发射 run.started，同时注入 50 条外部 TUI 事件，验证零串台且内部缓存仅含托管会话
@pytest.mark.asyncio
async def test_acp_identical_prompt_skill_and_foreign_client_isolation() -> None:
    daemon = _FakeDaemon()
    sent: list[dict[str, Any]] = []
    hold = asyncio.Event()

    # 收集桥接器输出的全部 JSON-RPC 消息
    async def _capture(line: str) -> None:
        sent.append(json.loads(line))

    bridge = AcpBridge(daemon, _capture)
    await bridge.start()
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {}}))
    s1 = sent[-1]["result"]["sessionId"]
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 3, "method": "session/new", "params": {}}))
    s2 = sent[-1]["result"]["sessionId"]

    # 模拟 s1/s2 并发发送相同文本但各自携带真实 session_id + run_id，且 s1 的 goal 被 /skill 展开
    async def _sim(sid: str, content: str) -> dict[str, Any]:
        rid = f"run-for-{sid}"
        await daemon.emit(
            {"type": "session.message_received", "session_id": sid, "content": content, "run_id": rid}
        )
        if sid == s1:
            await asyncio.sleep(0.02)  # 故意让 s2 的 run.started 先到达
        expanded_goal = "# Expanded Skill Prompt\n..." if sid == s1 else content
        await daemon.emit(
            {"type": "run.started", "run_id": rid, "session_id": sid, "goal": expanded_goal}
        )
        await daemon.emit({"type": "llm.token", "run_id": rid, "token": f"SECRET_{sid}"})
        await hold.wait()
        await daemon.emit({"type": "run.finished", "run_id": rid, "status": "success", "steps": 1})
        return {"run_id": rid}

    daemon.on_send_message = _sim
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "session/prompt", "params": {"sessionId": s1, "prompt": [{"type": "text", "text": "hello"}]}})
    )
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 11, "method": "session/prompt", "params": {"sessionId": s2, "prompt": [{"type": "text", "text": "hello"}]}})
    )
    await asyncio.sleep(0.05)

    # 注入外部 TUI 客户端事件（不应串台进 ACP，也不应写入 _run_finish_info）
    for i in range(50):
        await daemon.emit({"type": "run.started", "run_id": f"tui-{i}", "session_id": "tui-sess", "goal": "tui"})
        await daemon.emit({"type": "llm.token", "run_id": f"tui-{i}", "token": "TUI_LEAK"})
        await daemon.emit({"type": "run.finished", "run_id": f"tui-{i}", "status": "success", "steps": 1})
    assert not any(k.startswith("tui-") for k in bridge._run_finish_info)

    hold.set()
    for _ in range(50):
        if any(m.get("id") == 10 for m in sent) and any(m.get("id") == 11 for m in sent):
            break
        await asyncio.sleep(0.01)

    s1_toks = [
        m["params"]["update"]["content"]["text"]
        for m in sent
        if m.get("method") == "session/update" and m["params"]["sessionId"] == s1
    ]
    s2_toks = [
        m["params"]["update"]["content"]["text"]
        for m in sent
        if m.get("method") == "session/update" and m["params"]["sessionId"] == s2
    ]
    assert s1_toks == [f"SECRET_{s1}"]
    assert s2_toks == [f"SECRET_{s2}"]
    assert "TUI_LEAK" not in str(sent)
    await bridge.close()


# 功能：验证越权 cancel/close 拦截、失败 run 返回 JSON-RPC 错误、畸形无 method/result 帧报错、控制字符 cwd 拦截与限长 stdin 读取
# 设计：逐项覆盖外部 sessionId 拒绝、session.close 透传 IpcError 码、failed(llm_error) 返回 ERR_INTERNAL、无 method/result 帧返回 ERR_INVALID_REQUEST 与 _start_bounded_stdin_reader 超限哨兵
@pytest.mark.asyncio
async def test_acp_security_guards_failed_run_error_and_bounded_stdin_reader() -> None:
    daemon = _FakeDaemon()
    sent: list[dict[str, Any]] = []

    # 收集桥接输出消息
    async def _capture(line: str) -> None:
        sent.append(json.loads(line))

    with pytest.raises(ValueError):
        AcpBridge(daemon, _capture, permission_timeout_s=float("nan"))
    with pytest.raises(ValueError):
        AcpBridge(daemon, _capture, permission_timeout_s=True)  # type: ignore[arg-type]

    bridge = AcpBridge(daemon, _capture)
    await bridge.start()
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}))

    # 畸形无 method 且无 result/error 的帧必须立即返回 ERR_INVALID_REQUEST，而非静默吞掉
    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 99}))
    assert sent[-1]["id"] == 99 and sent[-1]["error"]["code"] == ERR_INVALID_REQUEST

    # cwd 含换行/NUL 必须被拒
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": "/repo/bad\r\n\x00"}})
    )
    assert sent[-1]["error"]["code"] == ERR_INVALID_PARAMS

    # 外部 sessionId 不得通过 session/cancel 或 session/close 越权操作
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "session/cancel", "params": {"sessionId": "foreign-tui"}})
    )
    assert sent[-1]["error"]["code"] == ERR_INVALID_PARAMS
    assert "foreign-tui" not in daemon.cancelled_sessions
    assert "foreign-tui" not in bridge._cancelled_sessions

    await bridge.handle_line(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "session/new", "params": {}}))
    sid = sent[-1]["result"]["sessionId"]

    # run.finished(status="failed", reason="llm_error") 不得伪装成 stopReason="end_turn"
    async def _fail_send(s: str, c: str) -> dict[str, Any]:
        await daemon.emit({"type": "run.started", "run_id": "run-fail", "session_id": s, "goal": c})
        await daemon.emit(
            {"type": "run.finished", "run_id": "run-fail", "status": "failed", "reason": "llm_error", "steps": 1}
        )
        return {"run_id": "run-fail"}

    daemon.on_send_message = _fail_send
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 5, "method": "session/prompt", "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "go"}]}})
    )
    for _ in range(50):
        if any(m.get("id") == 5 for m in sent):
            break
        await asyncio.sleep(0.01)
    fail_resp = next(m for m in sent if m.get("id") == 5)
    assert "error" in fail_resp and fail_resp["error"]["code"] == ERR_INTERNAL
    assert "llm_error" in fail_resp["error"]["message"]

    # session.close 抛 IpcError 时透传原始错误码；重复关闭被本地拦截
    orig_send = daemon.send_command

    # 模拟关闭会话返回 IpcError(-32012)
    async def _busy_close(method: str, params: dict[str, Any]) -> dict[str, Any]:
        if method == "session.close":
            raise IpcError(ERR_SESSION_BUSY, "session busy")
        return await orig_send(method, params)

    daemon.send_command = _busy_close  # type: ignore[method-assign]
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 6, "method": "session/close", "params": {"sessionId": sid}})
    )
    assert sent[-1]["error"]["code"] == ERR_SESSION_BUSY
    daemon.send_command = orig_send  # type: ignore[method-assign]
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 7, "method": "session/close", "params": {"sessionId": sid}})
    )
    assert "result" in sent[-1]
    await bridge.handle_line(
        json.dumps({"jsonrpc": "2.0", "id": 8, "method": "session/close", "params": {"sessionId": sid}})
    )
    assert sent[-1]["error"]["code"] == ERR_INVALID_PARAMS
    await bridge.close()

    # 测试限长 stdin 守护线程：超长行触发 _OVERSIZED_LINE 哨兵并继续正常读取后续短行
    raw_stream = io.BytesIO(b"x" * 120 + b"\n" + b'{"ok":true}\n')
    loop = asyncio.get_running_loop()
    q: asyncio.Queue[str | object | None] = asyncio.Queue()
    sem = threading.Semaphore(16)
    t = _start_bounded_stdin_reader(raw_stream, loop, q, sem, max_bytes=32)
    assert t.daemon is True
    first = await asyncio.wait_for(q.get(), timeout=2.0)
    sem.release()
    second = await asyncio.wait_for(q.get(), timeout=2.0)
    sem.release()
    eof = await asyncio.wait_for(q.get(), timeout=2.0)
    assert first is _OVERSIZED_LINE
    assert second == '{"ok":true}\n'
    assert eof is None
