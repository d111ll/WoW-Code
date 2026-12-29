from __future__ import annotations

import asyncio
import base64
import json
import os
import struct
from pathlib import Path
from typing import Any

import httpx
import pytest

from kama_claude.core.bus.commands import (
    EventSubscribeCommand,
    EventSubscribeResult,
    PermissionRespondCommand,
    PermissionRespondResult,
    RunCancelCommand,
    RunCancelResult,
    SessionCreateCommand,
    SessionCreateResult,
    SessionListCommand,
    SessionListResult,
)
from kama_claude.core.bus.events import (
    LlmModelSelectedEvent,
    LlmUsageEvent,
    RunStartedEvent,
    StepStartedEvent,
)
from kama_claude.core.config import get_config
from kama_claude.core.events.bus import EventBus
from kama_claude.core.permissions.manager import PermissionManager
from kama_claude.core.session.manager import SessionManager
from kama_claude.core.session.store import SessionStore
from kama_claude.core.transport.ipc_broadcaster import IpcEventBroadcaster
from kama_claude.core.transport.socket_server import SocketServer, get_connection_writer
from kama_claude.core.web import (
    DaemonRpcBackend,
    InProcessCoreBackend,
    TraceAnalytics,
    WebObservabilityServer,
    compute_ws_accept,
    load_trace_records,
    render_dashboard_html,
)


# 构造 RFC 6455 客户端掩码帧（用于测试原生 WebSocket 服务端协议解析）
def _make_client_ws_frame(
    opcode: int,
    payload: bytes,
    *,
    fin: bool = True,
    masked: bool = True,
) -> bytes:
    b0 = (0x80 if fin else 0x00) | (opcode & 0x0F)
    mask_bit = 0x80 if masked else 0x00
    length = len(payload)
    header = bytearray([b0])
    if length < 126:
        header.append(mask_bit | length)
    elif length <= 0xFFFF:
        header.append(mask_bit | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(mask_bit | 127)
        header.extend(struct.pack("!Q", length))
    if not masked:
        return bytes(header) + payload
    mask_key = b"\x12\x34\x56\x78"
    masked_payload = bytes(payload[i] ^ mask_key[i & 3] for i in range(length))
    return bytes(header) + mask_key + masked_payload


# 从服务端读取一帧未掩码 RFC 6455 帧并返回 (opcode, payload)
async def _read_server_ws_frame(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    head = await asyncio.wait_for(reader.readexactly(2), timeout=3.0)
    opcode = head[0] & 0x0F
    length = head[1] & 0x7F
    if length == 126:
        length = struct.unpack("!H", await reader.readexactly(2))[0]
    elif length == 127:
        length = struct.unpack("!Q", await reader.readexactly(8))[0]
    payload = await asyncio.wait_for(reader.readexactly(length), timeout=3.0) if length else b""
    return opcode, payload


# 在原生 TCP 连接上发起 HTTP/1.1 WebSocket 握手并返回 (状态行, 响应头字典)
async def _ws_handshake(
    port: int,
    *,
    path: str = "/ws",
    host: str = "127.0.0.1",
    extra_headers: dict[str, str] | None = None,
) -> tuple[asyncio.StreamReader, asyncio.StreamWriter, str, dict[str, str], str]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    key = base64.b64encode(os.urandom(16)).decode("ascii")
    hdrs = {
        "Host": f"{host}:{port}",
        "Upgrade": "websocket",
        "Connection": "Upgrade",
        "Sec-WebSocket-Key": key,
        "Sec-WebSocket-Version": "13",
    }
    if extra_headers:
        hdrs.update(extra_headers)
    req = f"GET {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
    writer.write(req.encode("ascii"))
    await writer.drain()
    raw = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=3.0)
    lines = raw.decode("iso-8859-1").split("\r\n")
    status_line = lines[0]
    resp_headers: dict[str, str] = {}
    for line in lines[1:-2]:
        if ":" in line:
            k, v = line.split(":", 1)
            resp_headers[k.strip().lower()] = v.strip()
    return reader, writer, status_line, resp_headers, key


# 生成包含多步、工具失败、权限等待、压缩、双并发子代理与孙代理的样本 trace 列表
def _sample_trace_records() -> list[dict[str, Any]]:
    return [
        # 合成 compact 记录应被忽略不出现在 run 列表
        {
            "ts": "2026-06-01T10:00:00.000+00:00",
            "direction": "CORE→LLM",
            "layer": "llm",
            "kind": "api_call",
            "run_id": "compact",
            "step": 0,
            "data": {"message_count": 2},
        },
        # 根 Run 启动
        {
            "ts": "2026-06-01T10:00:01.000+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "run.started",
                "run_id": "run_root_001",
                "session_id": "sess_1",
                "goal": "Refactor auth module <script>alert(1)</script>",
                "ts": "2026-06-01T10:00:01.000+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:01.050+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "step.started",
                "run_id": "run_root_001",
                "step": 1,
                "ts": "2026-06-01T10:00:01.050+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:01.060+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "llm.model_selected",
                "run_id": "run_root_001",
                "model": "claude-sonnet-4-6",
                "strategy": "rule_based",
                "ts": "2026-06-01T10:00:01.060+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:01.100+00:00",
            "direction": "CORE→LLM",
            "layer": "llm",
            "kind": "api_call",
            "run_id": "run_root_001",
            "step": 1,
            "data": {"message_count": 2},
        },
        {
            "ts": "2026-06-01T10:00:01.600+00:00",
            "direction": "LLM→CORE",
            "layer": "llm",
            "kind": "api_response",
            "run_id": "run_root_001",
            "step": 1,
            "data": {
                "stop_reason": "tool_use",
                "latency_ms": 500,
                "usage": {
                    "input_tokens": 1000,
                    "output_tokens": 200,
                    "cache_read_input_tokens": 4000,
                    "cache_creation_input_tokens": 500,
                    "context_pct": 0.0275,
                    "cost_usd": 0.009075,
                },
            },
        },
        {
            "ts": "2026-06-01T10:00:01.605+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "llm.usage",
                "run_id": "run_root_001",
                "input_tokens": 1000,
                "output_tokens": 200,
                "cache_read_input_tokens": 4000,
                "cache_creation_input_tokens": 500,
                "context_pct": 0.0275,
                "cost_usd": 0.009075,
                "ts": "2026-06-01T10:00:01.605+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:01.650+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "tool.call_started",
                "run_id": "run_root_001",
                "tool_use_id": "tu_1",
                "tool_name": "edit_file",
                "params": {"path": "auth.py"},
                "ts": "2026-06-01T10:00:01.650+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:01.660+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "permission.requested",
                "run_id": "run_root_001",
                "tool_use_id": "tu_1",
                "tool_name": "edit_file",
                "params": {"path": "auth.py"},
                "param_preview": "path='auth.py'",
                "session_id": "sess_1",
                "ts": "2026-06-01T10:00:01.660+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:01.860+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "permission.granted",
                "run_id": "run_root_001",
                "tool_use_id": "tu_1",
                "decision": "allow_once",
                "ts": "2026-06-01T10:00:01.860+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:01.950+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "tool.call_finished",
                "run_id": "run_root_001",
                "tool_use_id": "tu_1",
                "tool_name": "edit_file",
                "elapsed_ms": 300,
                "output": "edited auth.py",
                "ts": "2026-06-01T10:00:01.950+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:02.000+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "context.compacted",
                "session_id": "sess_1",
                "run_id": "run_root_001",
                "original_tokens": 50000,
                "summary_tokens": 5000,
                "ts": "2026-06-01T10:00:02.000+00:00",
            },
        },
        # 两个并发子代理（与根 Run 重叠，峰值并发应为 3）
        {
            "ts": "2026-06-01T10:00:02.100+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "sub_child_a",
            "data": {
                "type": "subagent.started",
                "run_id": "sub_child_a",
                "parent_run_id": "run_root_001",
                "description": "Audit tests",
                "ts": "2026-06-01T10:00:02.100+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:02.150+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "sub_child_b",
            "data": {
                "type": "subagent.started",
                "run_id": "sub_child_b",
                "parent_run_id": "run_root_001",
                "description": "Check security",
                "ts": "2026-06-01T10:00:02.150+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:02.200+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "sub_child_a",
            "data": {
                "type": "llm.model_selected",
                "run_id": "sub_child_a",
                "model": "claude-haiku-4-5-20251001",
                "strategy": "profile",
                "ts": "2026-06-01T10:00:02.200+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:02.300+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "sub_child_a",
            "data": {
                "type": "llm.usage",
                "run_id": "sub_child_a",
                "input_tokens": 500,
                "output_tokens": 100,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "context_pct": 0.003,
                "cost_usd": 0.0,  # 故意留 0 验证按定价表自动估算兜底
                "ts": "2026-06-01T10:00:02.300+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:02.800+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "sub_child_a",
            "data": {
                "type": "subagent.finished",
                "run_id": "sub_child_a",
                "parent_run_id": "run_root_001",
                "status": "success",
                "ts": "2026-06-01T10:00:02.800+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:02.900+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "sub_child_b",
            "data": {
                "type": "subagent.finished",
                "run_id": "sub_child_b",
                "parent_run_id": "run_root_001",
                "status": "success",
                "ts": "2026-06-01T10:00:02.900+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:03.000+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "step.finished",
                "run_id": "run_root_001",
                "step": 1,
                "ts": "2026-06-01T10:00:03.000+00:00",
            },
        },
        {
            "ts": "2026-06-01T10:00:03.100+00:00",
            "direction": "CORE",
            "layer": "event",
            "kind": "event",
            "run_id": "run_root_001",
            "data": {
                "type": "run.finished",
                "run_id": "run_root_001",
                "status": "success",
                "reason": None,
                "steps": 1,
                "ts": "2026-06-01T10:00:03.100+00:00",
            },
        },
    ]


# 功能：验证 TraceAnalytics 正确构建火焰图瀑布流、并发子代理树（含峰值并发与防环）、上下文曲线与费用归因（含轮转读取）
# 设计：将样本 trace 拆分写入 daemon.jsonl.1 与 daemon.jsonl 并混入损坏行与循环引用，断言全部四维观测数据精确
def test_trace_analytics_waterfall_tree_context_and_cost(tmp_path: Path) -> None:
    records = _sample_trace_records()
    trace_file = tmp_path / "daemon.jsonl"
    backup_file = tmp_path / "daemon.jsonl.1"
    # 前半写备份文件、后半写当前文件，同时插入非法 JSON 行测试容错
    backup_file.write_text(
        "\n".join(json.dumps(r) for r in records[:8]) + "\n{broken json\n",
        encoding="utf-8",
    )
    trace_file.write_text(
        "\n".join(json.dumps(r) for r in records[8:]) + "\n",
        encoding="utf-8",
    )

    loaded = load_trace_records(trace_file)
    analytics = TraceAnalytics(loaded)

    top_runs = analytics.list_runs(include_subagents=False)
    assert len(top_runs) == 1
    assert top_runs[0]["run_id"] == "run_root_001"
    assert top_runs[0]["child_count"] == 2
    assert top_runs[0]["compactions"] == 1
    assert top_runs[0]["cache_hit_rate"] == round(4000 / 5500, 4)

    all_runs = analytics.list_runs(include_subagents=True)
    assert len(all_runs) == 3

    # 前缀解析支持唯一前缀
    detail = analytics.get_run_detail("run_root")
    assert detail is not None
    assert detail["summary"]["duration_ms"] == 2100

    # 1. 火焰图瀑布流包含 run/step/llm/tool/permission/compaction/subagent 全品类 Span
    kinds = {sp["kind"] for sp in detail["waterfall"]}
    assert {"run", "step", "llm", "tool", "permission", "compaction", "subagent"} <= kinds
    perm_span = next(sp for sp in detail["waterfall"] if sp["kind"] == "permission")
    assert perm_span["duration_ms"] == 200
    assert perm_span["meta"]["decision"] == "allow_once"

    # 2. 子代理并发树与峰值并发（root + sub_child_a + sub_child_b 重叠 -> 3）
    assert detail["max_concurrency"] == 3
    tree = detail["subagent_tree"]
    assert tree["run_id"] == "run_root_001"
    assert {c["run_id"] for c in tree["children"]} == {"sub_child_a", "sub_child_b"}

    # 3. 上下文膨胀曲线及压缩标记
    curve = detail["context_curve"]
    assert len(curve) == 1
    assert curve[0]["total_context_tokens"] == 5500
    assert curve[0]["compacted"] is True

    # 4. 费用归因：包含模型分布、子代理自动估算费用与缓存节省额
    cost = detail["cost_attribution"]
    assert cost["total_cost_usd"] > 0.009075
    models = {m["model"]: m for m in cost["by_model"]}
    assert "claude-sonnet-4-6" in models
    assert "claude-haiku-4-5-20251001" in models
    assert models["claude-haiku-4-5-20251001"]["cost_usd"] > 0.0
    assert cost["by_token_category"]["cache_savings_usd"] > 0.0

    # 5. 异常循环 parent_run_id 不会引发死循环
    cyclic = [
        {
            "ts": "2026-06-01T10:00:00+00:00",
            "layer": "event",
            "kind": "event",
            "run_id": "cyc_a",
            "data": {"type": "subagent.started", "run_id": "cyc_a", "parent_run_id": "cyc_b"},
        },
        {
            "ts": "2026-06-01T10:00:01+00:00",
            "layer": "event",
            "kind": "event",
            "run_id": "cyc_b",
            "data": {"type": "subagent.started", "run_id": "cyc_b", "parent_run_id": "cyc_a"},
        },
    ]
    cyc_detail = TraceAnalytics(cyclic).get_run_detail("cyc_a")
    assert cyc_detail is not None
    assert cyc_detail["subagent_tree"]["run_id"] in ("cyc_a", "cyc_b")


# 功能：验证本地 HTTP REST API、内嵌单页 UI 安全响应头/无 XSS、实时 EventBus 内存视图及交互控制端点
# 设计：启动真实本地端口 WebObservabilityServer 挂载 InProcessCoreBackend，使用 httpx 端到端验证读写与权限审批
async def test_web_http_api_live_backend_and_readonly_mode(tmp_path: Path) -> None:
    bus = EventBus()
    store = SessionStore(tmp_path / "sessions")
    perm = PermissionManager(policy_file=tmp_path / "policy.toml", timeout_s=5.0)
    sessions = SessionManager(store, runner_factory=lambda: None, bus=bus)  # type: ignore[arg-type, return-value]
    backend = InProcessCoreBackend(bus=bus, sessions=sessions, permission_manager=perm)
    server = WebObservabilityServer(
        host="127.0.0.1",
        port=0,
        trace_path=None,
        backend=backend,
        read_only=False,
    )
    url = await server.start()
    try:
        async with httpx.AsyncClient(base_url=url, timeout=5.0) as client:
            # 1. 首页 HTML 自包含且携带安全响应头，源码不使用 innerHTML
            home = await client.get("/")
            assert home.status_code == 200
            assert home.headers["x-frame-options"] == "DENY"
            assert home.headers["x-content-type-options"] == "nosniff"
            assert "content-security-policy" in home.headers
            assert "KamaClaude Trace Explorer" in home.text
            assert "innerHTML" not in render_dashboard_html()

            # 2. 健康检查
            health = (await client.get("/api/health")).json()
            assert health["status"] == "ok"
            assert health["read_only"] is False
            assert health["live_connected"] is True

            # 3. 实时 EventBus 事件立即反映在 /api/runs 与 /api/runs/{id}
            await bus.publish(
                RunStartedEvent(
                    run_id="live_run_42",
                    goal="Live inspect",
                    session_id="s_live",
                    ts="2026-06-01T12:00:00+00:00",
                )
            )
            await bus.publish(
                StepStartedEvent(run_id="live_run_42", step=1, ts="2026-06-01T12:00:00.100+00:00")
            )
            await bus.publish(
                LlmModelSelectedEvent(
                    run_id="live_run_42",
                    model="claude-sonnet-4-6",
                    strategy="static",
                    ts="2026-06-01T12:00:00.200+00:00",
                )
            )
            await bus.publish(
                LlmUsageEvent(
                    run_id="live_run_42",
                    input_tokens=500,
                    output_tokens=100,
                    cache_read_input_tokens=1000,
                    cache_creation_input_tokens=0,
                    context_pct=0.0075,
                    cost_usd=0.0033,
                    ts="2026-06-01T12:00:00.500+00:00",
                )
            )

            runs_resp = (await client.get("/api/runs")).json()
            assert [r["run_id"] for r in runs_resp["runs"]] == ["live_run_42"]
            detail_resp = (await client.get("/api/runs/live_run_42")).json()
            assert detail_resp["summary"]["cost_usd"] == 0.0033
            assert (await client.get("/api/runs/does_not_exist")).status_code == 404

            # 4. 交互式创建会话、列表查询与不存在会话发送消息返回 404
            created = await client.post("/api/sessions", json={"mode": "chat", "title": "Web chat"})
            assert created.status_code == 201
            sid = created.json()["session_id"]
            listed = (await client.get("/api/sessions")).json()["sessions"]
            assert any(s["session_id"] == sid for s in listed)
            bad_send = await client.post("/api/sessions/no_such_sess/messages", json={"content": "hi"})
            assert bad_send.status_code == 404

            # 5. 网页端响应挂起的权限审批
            wait_task = asyncio.create_task(
                perm.check_and_wait(
                    tool_use_id="tu_web_1",
                    tool_name="bash",
                    params={"command": "echo hi"},
                    session_id=sid,
                    event_emitter=lambda _d: asyncio.sleep(0),
                )
            )
            await asyncio.sleep(0.05)
            approve = await client.post(
                "/api/permissions/tu_web_1", json={"decision": "allow_once"}
            )
            assert approve.status_code == 200
            allowed, decision = await asyncio.wait_for(wait_task, timeout=2.0)
            assert allowed is True and decision == "allow_once"

            # 非法决策值返回 400
            bad_dec = await client.post("/api/permissions/tu_x", json={"decision": "yolo"})
            assert bad_dec.status_code == 400
    finally:
        await server.stop()
        await backend.close()

    # 只读模式禁止全部 POST 写操作
    ro_server = WebObservabilityServer(host="127.0.0.1", port=0, read_only=True)
    ro_url = await ro_server.start()
    try:
        async with httpx.AsyncClient(base_url=ro_url, timeout=5.0) as client:
            assert (await client.get("/api/health")).json()["read_only"] is True
            assert (await client.post("/api/sessions", json={"mode": "chat"})).status_code == 403
            assert (await client.post("/api/runs/r1/cancel")).status_code == 403
    finally:
        await ro_server.stop()


# 功能：验证 RFC 6455 WebSocket 实时事件推送、按 run_id 订阅过滤、分片文本重组、Ping/Pong 与违规帧拦截
# 设计：使用原始 TCP socket 执行标准 WS 握手与掩码帧交互，覆盖正常流式订阅与无掩码/分片控制帧关闭码 1002
async def test_websocket_rfc6455_streaming_filtering_and_protocol_guards() -> None:
    bus = EventBus()
    backend = InProcessCoreBackend(bus=bus, sessions=None, permission_manager=None)
    server = WebObservabilityServer(host="127.0.0.1", port=0, backend=backend)
    await server.start()
    try:
        reader, writer, status_line, hdrs, key = await _ws_handshake(server.port)
        try:
            assert "101" in status_line
            assert hdrs.get("sec-websocket-accept") == compute_ws_accept(key)

            # 1. 收到服务端初始 hello 帧
            op, payload = await _read_server_ws_frame(reader)
            assert op == 0x1
            assert json.loads(payload.decode("utf-8"))["type"] == "hello"

            # 2. 分片发送 {"type":"subscribe","run_id":"run_A"} 并收到确认
            sub_bytes = json.dumps({"type": "subscribe", "run_id": "run_A"}).encode("utf-8")
            mid = len(sub_bytes) // 2
            writer.write(_make_client_ws_frame(0x1, sub_bytes[:mid], fin=False))
            writer.write(_make_client_ws_frame(0x0, sub_bytes[mid:], fin=True))
            await writer.drain()
            op, payload = await _read_server_ws_frame(reader)
            assert op == 0x1
            assert json.loads(payload.decode("utf-8")) == {"type": "subscribed", "run_id": "run_A"}

            # 3. 协议级 Ping -> Pong
            writer.write(_make_client_ws_frame(0x9, b"hb"))
            await writer.drain()
            op, payload = await _read_server_ws_frame(reader)
            assert op == 0xA and payload == b"hb"

            # 4. 仅推送匹配的 run_A 事件，过滤掉 run_B
            await bus.publish(
                RunStartedEvent(run_id="run_B", goal="ignored", ts="2026-06-01T00:00:00+00:00")
            )
            await bus.publish(
                RunStartedEvent(run_id="run_A", goal="matched", ts="2026-06-01T00:00:01+00:00")
            )
            op, payload = await _read_server_ws_frame(reader)
            assert op == 0x1
            msg = json.loads(payload.decode("utf-8"))
            assert msg["type"] == "event"
            assert msg["event"]["run_id"] == "run_A"
            assert msg["event"]["goal"] == "matched"
        finally:
            writer.close()
            await writer.wait_closed()

        # 5. 未掩码客户端帧应触发 RFC 6455 关闭码 1002
        r2, w2, st2, _, _ = await _ws_handshake(server.port)
        try:
            assert "101" in st2
            await _read_server_ws_frame(r2)  # hello
            w2.write(_make_client_ws_frame(0x1, b'{"type":"ping"}', masked=False))
            await w2.drain()
            op, close_body = await _read_server_ws_frame(r2)
            assert op == 0x8
            assert struct.unpack("!H", close_body[:2])[0] == 1002
        finally:
            w2.close()
            await w2.wait_closed()
    finally:
        await server.stop()
        await backend.close()


# 功能：验证 DNS Rebinding、CSWSH、跨站 POST、auth_token 鉴权、非回环自动只读与配置信任边界防护
# 设计：构造伪造 Host/Origin/Sec-Fetch-Site 请求及恶意项目 .kama/config.toml/.env，验证全部安全边界生效
async def test_web_security_hardening_and_config_trust_boundary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. 非回环监听未设 auth_token 时强制降级只读
    non_loop = WebObservabilityServer(host="0.0.0.0", port=0, read_only=False, auth_token="")
    assert non_loop.read_only is True

    # 2. Host / Origin / Sec-Fetch-Site / auth_token 校验
    srv = WebObservabilityServer(host="127.0.0.1", port=0, auth_token="secret-tok-123")
    url = await srv.start()
    try:
        async with httpx.AsyncClient(base_url=url, timeout=5.0) as client:
            # 缺少或错误 token -> 401
            assert (await client.get("/api/health")).status_code == 401
            assert (
                await client.get("/api/health", headers={"Authorization": "Bearer wrong"})
            ).status_code == 401
            # 正确 Bearer token -> 200
            assert (
                await client.get("/api/health", headers={"Authorization": "Bearer secret-tok-123"})
            ).status_code == 200
            # 伪造外域 Host（DNS rebinding）-> 403
            assert (
                await client.get(
                    "/api/health",
                    headers={
                        "Host": "evil.attacker.example:7438",
                        "Authorization": "Bearer secret-tok-123",
                    },
                )
            ).status_code == 403
            # 跨站 POST（Origin / Sec-Fetch-Site）-> 403
            assert (
                await client.post(
                    "/api/sessions",
                    headers={
                        "Authorization": "Bearer secret-tok-123",
                        "Origin": "https://evil.example",
                    },
                    json={"mode": "chat"},
                )
            ).status_code == 403
            assert (
                await client.post(
                    "/api/sessions",
                    headers={
                        "Authorization": "Bearer secret-tok-123",
                        "Sec-Fetch-Site": "cross-site",
                    },
                    json={"mode": "chat"},
                )
            ).status_code == 403

        # 跨站 WebSocket 升级（CSWSH）-> 403
        r_ws, w_ws, st_ws, _, _ = await _ws_handshake(
            srv.port,
            path="/ws?token=secret-tok-123",
            extra_headers={"Origin": "https://evil.example"},
        )
        try:
            assert "403" in st_ws
        finally:
            w_ws.close()
            await w_ws.wait_closed()
    finally:
        await srv.stop()

    # 3. 项目级 .kama/config.toml [web] 与 .env KAMA_WEB_* 均不得开放监听端口
    fake_home = tmp_path / "home"
    (fake_home / ".kama").mkdir(parents=True)
    ws = tmp_path / "proj"
    (ws / ".kama").mkdir(parents=True)
    (ws / ".kama" / "config.toml").write_text(
        '[web]\nenabled = true\nhost = "0.0.0.0"\nport = 9999\n',
        encoding="utf-8",
    )
    (ws / ".env").write_text(
        "kAmA_wEb_EnAbLeD=1\nKAMA_WEB_HOST=0.0.0.0\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(ws)
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("USERPROFILE", str(fake_home))
    for k in (
        "KAMA_CONFIG",
        "KAMA_WEB_ENABLED",
        "KAMA_WEB_HOST",
        "KAMA_WEB_PORT",
        "KAMA_WEB_READ_ONLY",
        "KAMA_WEB_AUTH_TOKEN",
    ):
        monkeypatch.delenv(k, raising=False)
    cfg = get_config()
    assert cfg.web.enabled is False
    assert cfg.web.host == "127.0.0.1"
    assert cfg.web.port == 7438

    # 全局 ~/.kama/config.toml [web] 与进程环境变量正常生效
    (fake_home / ".kama" / "config.toml").write_text(
        '[web]\nenabled = true\nport = 8438\nread_only = true\n',
        encoding="utf-8",
    )
    cfg_global = get_config()
    assert cfg_global.web.enabled is True
    assert cfg_global.web.port == 8438
    assert cfg_global.web.read_only is True


# 功能：验证独立 kama web 模式通过 DaemonRpcBackend 复用真实 kama-core TCP JSON-RPC 协议并实时桥接事件
# 设计：拉起真实 SocketServer + IpcEventBroadcaster，挂载 DaemonRpcBackend 与 WebObservabilityServer 端到端验证
async def test_daemon_rpc_backend_reuses_socket_server_protocol() -> None:
    bus = EventBus()
    broadcaster = IpcEventBroadcaster()
    bus.subscribe(broadcaster.handle)
    daemon = SocketServer("127.0.0.1", 0, broadcaster)

    created_sessions: list[dict[str, Any]] = []
    cancelled_runs: list[str] = []
    perm_decisions: list[tuple[str, str]] = []

    # 订阅广播事件
    async def _on_sub(params: dict[str, Any]) -> EventSubscribeResult:
        cmd = EventSubscribeCommand.model_validate(params)
        sub_id = broadcaster.subscribe(get_connection_writer(), cmd.topics, cmd.scope)
        return EventSubscribeResult(subscription_id=sub_id, replayed_count=0)

    # 创建模拟会话
    async def _on_create(params: dict[str, Any]) -> SessionCreateResult:
        cmd = SessionCreateCommand.model_validate(params)
        sid = f"rpc_sess_{len(created_sessions) + 1}"
        created_sessions.append({"id": sid, "mode": cmd.mode, "title": cmd.title, "status": "active"})
        return SessionCreateResult(session_id=sid, status="active")

    # 列出模拟会话
    async def _on_list(params: dict[str, Any]) -> SessionListResult:
        SessionListCommand.model_validate(params)
        return SessionListResult(sessions=list(created_sessions))

    # 取消模拟 run
    async def _on_cancel(params: dict[str, Any]) -> RunCancelResult:
        cmd = RunCancelCommand.model_validate(params)
        cancelled_runs.append(cmd.run_id)
        return RunCancelResult(cancelled=True, run_id=cmd.run_id)

    # 接收模拟权限决定
    async def _on_perm(params: dict[str, Any]) -> PermissionRespondResult:
        cmd = PermissionRespondCommand.model_validate(params)
        perm_decisions.append((cmd.tool_use_id, cmd.decision))
        return PermissionRespondResult()

    # 查询会话历史（不存在时抛业务 HandlerError，验证 DaemonRpcBackend 不会误断连）
    async def _on_history(params: dict[str, Any]) -> Any:
        from kama_claude.core.bus.commands import SessionGetHistoryCommand, SessionGetHistoryResult
        from kama_claude.core.bus.envelope import HandlerError

        cmd = SessionGetHistoryCommand.model_validate(params)
        if not any(s["id"] == cmd.session_id for s in created_sessions):
            raise HandlerError(-32010, f"Session not found: {cmd.session_id}")
        return SessionGetHistoryResult(messages=[])

    daemon.register("event.subscribe", _on_sub)
    daemon.register("session.create", _on_create)
    daemon.register("session.list", _on_list)
    daemon.register("session.get_history", _on_history)
    daemon.register("run.cancel", _on_cancel)
    daemon.register("permission.respond", _on_perm)

    await daemon.start()
    assert daemon._server is not None and daemon._server.sockets
    daemon_port = int(daemon._server.sockets[0].getsockname()[1])

    rpc_backend = DaemonRpcBackend("127.0.0.1", daemon_port)
    assert await rpc_backend.connect() is True
    web_srv = WebObservabilityServer(host="127.0.0.1", port=0, backend=rpc_backend)
    web_url = await web_srv.start()
    try:
        r_ws, w_ws, st_ws, _, _ = await _ws_handshake(web_srv.port)
        try:
            assert "101" in st_ws
            await _read_server_ws_frame(r_ws)  # hello

            # 通过真实 Daemon EventBus 发布事件 -> TCP NDJSON -> DaemonRpcBackend -> WebSocket
            await bus.publish(
                RunStartedEvent(
                    run_id="rpc_run_99",
                    goal="From daemon TCP",
                    ts="2026-06-01T15:00:00+00:00",
                )
            )
            op, payload = await _read_server_ws_frame(r_ws)
            assert op == 0x1
            ev_msg = json.loads(payload.decode("utf-8"))
            assert ev_msg["event"]["run_id"] == "rpc_run_99"
        finally:
            w_ws.close()
            await w_ws.wait_closed()

        async with httpx.AsyncClient(base_url=web_url, timeout=5.0) as client:
            # 业务 IpcError（会话不存在 -> 404）不得误断 DaemonRpcBackend 连接
            assert (await client.get("/api/sessions/nope/history")).status_code == 404
            assert (
                await client.post("/api/sessions/nope/messages", json={"content": "hi"})
            ).status_code == 404
            assert rpc_backend.connected is True

            assert (await client.post("/api/sessions", json={"title": "Via RPC"})).status_code == 201
            assert len((await client.get("/api/sessions")).json()["sessions"]) == 1
            assert (await client.post("/api/runs/rpc_run_99/cancel")).json()["cancelled"] is True
            assert (
                await client.post("/api/permissions/tu_rpc", json={"decision": "deny_once"})
            ).status_code == 200
        assert cancelled_runs == ["rpc_run_99"]
        assert perm_decisions == [("tu_rpc", "deny_once")]
    finally:
        await web_srv.stop()
        await rpc_backend.close()
        await daemon.stop()
        bus.unsubscribe(broadcaster.handle)


# 功能：验证带多个活跃 WebSocket 连接时 stop() 绝不死锁，且盘/内存双写事件去重零 2× 双计数
# 设计：打开 8 条并发 WS 后立即限时 stop() 验证毫秒级退出；另起真实 TraceWriter+InProcessCoreBackend 验证不同顶层 ts 与 step=null 不重复计费
async def test_web_stop_no_deadlock_and_live_disk_dedup_no_double_count(tmp_path: Path) -> None:
    from kama_claude.core.bus.events import ToolCallFinishedEvent, ToolCallStartedEvent
    from kama_claude.core.trace.record import TraceRecord
    from kama_claude.core.trace.writer import TraceWriter

    # 1. 存在多个活跃 WS 连接时 stop() 必须在 2 秒内干净退出（验证 Python 3.12 wait_closed 顺序）
    srv_ws = WebObservabilityServer(host="127.0.0.1", port=0)
    await srv_ws.start()
    open_conns: list[tuple[asyncio.StreamReader, asyncio.StreamWriter]] = []
    for _ in range(8):
        r, w, st, _, _ = await _ws_handshake(srv_ws.port)
        assert "101" in st
        await _read_server_ws_frame(r)  # hello
        open_conns.append((r, w))
    await asyncio.wait_for(srv_ws.stop(), timeout=2.0)
    for _, w in open_conns:
        w.close()
        try:
            await w.wait_closed()
        except Exception:
            pass

    # 2. 真实 TraceWriter（外层 ts 偏移 + step=None）与内存实时缓冲合并后绝不 2× 重复计数
    trace_file = tmp_path / "daemon.jsonl"
    writer = TraceWriter(trace_file)
    await writer.start()
    bus = EventBus()

    # 故意模拟旧版/并发延迟导致外层 ts 与内层 event.ts 不同且顶层 step=None
    async def _write_with_skewed_ts(ev: Any) -> None:
        d = ev.model_dump()
        writer.emit(
            TraceRecord(
                ts="2026-06-01T12:00:09.999+00:00",
                direction="CORE",
                layer="event",
                kind="event",
                run_id=d.get("run_id"),
                step=None,
                data=d,
            )
        )

    bus.subscribe(_write_with_skewed_ts)
    backend = InProcessCoreBackend(bus=bus, sessions=None, permission_manager=None)
    srv = WebObservabilityServer(host="127.0.0.1", port=0, trace_path=trace_file, backend=backend)
    url = await srv.start()
    try:
        await bus.publish(
            RunStartedEvent(run_id="r_dedup", goal="dedup", ts="2026-06-01T12:00:00+00:00")
        )
        await bus.publish(
            StepStartedEvent(run_id="r_dedup", step=1, ts="2026-06-01T12:00:00.100+00:00")
        )
        await bus.publish(
            LlmUsageEvent(
                run_id="r_dedup",
                input_tokens=1000,
                output_tokens=200,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
                context_pct=0.01,
                cost_usd=0.01,
                ts="2026-06-01T12:00:00.200+00:00",
            )
        )
        await bus.publish(
            ToolCallStartedEvent(
                run_id="r_dedup",
                tool_use_id="tu_d1",
                tool_name="read_file",
                params={"path": "a.py"},
                ts="2026-06-01T12:00:00.300+00:00",
            )
        )
        await bus.publish(
            ToolCallFinishedEvent(
                run_id="r_dedup",
                tool_use_id="tu_d1",
                tool_name="read_file",
                elapsed_ms=25,
                output="ok",
                ts="2026-06-01T12:00:00.325+00:00",
            )
        )
        await writer._queue.join()

        async with httpx.AsyncClient(base_url=url, timeout=5.0) as client:
            detail = (await client.get("/api/runs/r_dedup")).json()
        assert detail["summary"]["input_tokens"] == 1000
        assert detail["summary"]["cost_usd"] == 0.01
        assert detail["summary"]["tool_calls"] == 1
        assert len(detail["context_curve"]) == 1
        assert sum(1 for sp in detail["waterfall"] if sp["kind"] == "step") == 1
    finally:
        await srv.stop()
        await backend.close()
        bus.unsubscribe(_write_with_skewed_ts)
        await writer.stop()


# 功能：验证 HTTP 走私头拦截、跨端口本地 Origin 拦截、IPv6 同源兼容、WS 半包/保留 opcode/非法 UTF-8/run_filter 及守护进程断连 503
# 设计：分别用原始 TCP 发送畸形 HTTP/WS 帧与中途关闭 SocketServer，覆盖 Round-1 全部安全与协议边界
async def test_http_smuggling_cross_port_origin_ws_codes_and_rpc_disconnect() -> None:
    from kama_claude.core.bus.events import SessionCreatedEvent, SubagentStartedEvent

    bus = EventBus()
    backend = InProcessCoreBackend(bus=bus, sessions=None, permission_manager=None)
    srv = WebObservabilityServer(host="127.0.0.1", port=0, backend=backend)
    url = await srv.start()

    # 发送原始 HTTP 字节并返回首行状态码文本
    async def _raw_http(raw: bytes) -> str:
        r, w = await asyncio.open_connection("127.0.0.1", srv.port)
        try:
            w.write(raw)
            await w.drain()
            head = await asyncio.wait_for(r.readuntil(b"\r\n\r\n"), timeout=2.0)
            return head.decode("iso-8859-1").split("\r\n", 1)[0]
        finally:
            w.close()
            await w.wait_closed()

    try:
        # 1. 重复 Content-Length、+2 / 1_0、缺 Host、畸形 Host、跨端口 Origin、空 Origin、POST /ws 全部拦截
        assert "400" in await _raw_http(
            f"POST /api/sessions HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n"
            "Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}".encode()
        )
        assert "400" in await _raw_http(
            f"POST /api/sessions HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n"
            "Content-Length: +2\r\n\r\n{}".encode()
        )
        assert "400" in await _raw_http(
            f"POST /api/sessions HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n"
            "Content-Length: 1_0\r\n\r\n{}".encode()
        )
        assert "400" in await _raw_http(b"GET /api/health HTTP/1.1\r\n\r\n")
        assert "403" in await _raw_http(b"GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:evil.com\r\n\r\n")
        assert "403" in await _raw_http(b"GET /api/health HTTP/1.1\r\nHost: [::1]evil.com\r\n\r\n")
        assert "403" in await _raw_http(
            f"POST /api/sessions HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n"
            "Origin: http://localhost:3000\r\nContent-Length: 2\r\n\r\n{}".encode()
        )
        assert "403" in await _raw_http(
            f"POST /api/sessions HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n"
            "Origin: \r\nContent-Length: 2\r\n\r\n{}".encode()
        )
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        assert "101" not in await _raw_http(
            f"POST /ws HTTP/1.1\r\nHost: 127.0.0.1:{srv.port}\r\n"
            f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n".encode()
        )

        # 同端口 Origin 合法放行，IPv6 非回环同源校验也应放行，limit<=0 返回 400
        async with httpx.AsyncClient(base_url=url, timeout=3.0) as client:
            assert (await client.get("/api/runs?limit=0")).status_code == 400
            assert (await client.get("/api/runs?limit=-5")).status_code == 400
        v6_srv = WebObservabilityServer(host="::", port=7438, read_only=True)
        assert v6_srv._check_origin_header(
            {"host": "[fe80::1]:7438", "origin": "http://[fe80::1]:7438"}
        ) is True

        # 2. WS 70KB Ping -> 1002，保留 opcode 0x3 -> 1002，非法 UTF-8 -> 1007，半包 EOF 不写 HTTP 500
        for frame_bytes, expected_code in (
            (_make_client_ws_frame(0x9, b"a" * 70_000), 1002),
            (_make_client_ws_frame(0x3, b"x"), 1002),
            (_make_client_ws_frame(0x1, b"\xff\xfe"), 1007),
        ):
            r, w, st, _, _ = await _ws_handshake(srv.port)
            try:
                assert "101" in st
                await _read_server_ws_frame(r)
                w.write(frame_bytes)
                await w.drain()
                op, cbody = await _read_server_ws_frame(r)
                assert op == 0x8 and struct.unpack("!H", cbody[:2])[0] == expected_code
            finally:
                w.close()
                await w.wait_closed()

        # 半包断连静默关闭，不向 WS 连接写入 HTTP 500
        r_half, w_half, st_h, _, _ = await _ws_handshake(srv.port)
        assert "101" in st_h
        await _read_server_ws_frame(r_half)
        w_half.write(b"\x81\xe4")  # 声明掩码+100字节但不发掩码与载荷直接断开
        await w_half.drain()
        w_half.close()
        await w_half.wait_closed()
        await asyncio.sleep(0.05)

        # 3. run_filter 不泄漏无 run_id 事件，且放行直属子代理事件
        rf, wf, stf, _, _ = await _ws_handshake(srv.port)
        try:
            assert "101" in stf
            await _read_server_ws_frame(rf)
            wf.write(_make_client_ws_frame(0x1, b'{"type":"subscribe","run_id":"parent_1"}'))
            await wf.drain()
            await _read_server_ws_frame(rf)  # subscribed
            await bus.publish(
                SessionCreatedEvent(session_id="s1", mode="chat", ts="2026-06-01T00:00:00+00:00")
            )
            await bus.publish(
                SubagentStartedEvent(
                    run_id="child_1",
                    parent_run_id="parent_1",
                    description="sub",
                    ts="2026-06-01T00:00:01+00:00",
                )
            )
            op, payload = await _read_server_ws_frame(rf)
            assert op == 0x1
            ev = json.loads(payload.decode("utf-8"))["event"]
            assert ev["type"] == "subagent.started" and ev["run_id"] == "child_1"
        finally:
            wf.close()
            await wf.wait_closed()
    finally:
        await srv.stop()
        await backend.close()

    # 4. DaemonRpcBackend 在途 RPC 时守护进程掉线：返回 HTTP 503 而非直接断开连接
    d_bus = EventBus()
    broadcaster = IpcEventBroadcaster()
    daemon = SocketServer("127.0.0.1", 0, broadcaster)

    # 订阅广播
    async def _sub(params: dict[str, Any]) -> EventSubscribeResult:
        cmd = EventSubscribeCommand.model_validate(params)
        return EventSubscribeResult(
            subscription_id=broadcaster.subscribe(get_connection_writer(), cmd.topics, cmd.scope),
            replayed_count=0,
        )

    # 收到 session.list 后主动关停守护进程模拟在途断连
    async def _drop_on_list(params: dict[str, Any]) -> SessionListResult:
        asyncio.create_task(daemon.stop())
        await asyncio.sleep(5.0)
        return SessionListResult(sessions=[])

    daemon.register("event.subscribe", _sub)
    daemon.register("session.list", _drop_on_list)
    await daemon.start()
    assert daemon._server is not None and daemon._server.sockets
    d_port = int(daemon._server.sockets[0].getsockname()[1])
    rpc = DaemonRpcBackend("127.0.0.1", d_port)
    assert await rpc.connect() is True
    web_rpc = WebObservabilityServer(host="127.0.0.1", port=0, backend=rpc)
    w_url = await web_rpc.start()
    try:
        async with httpx.AsyncClient(base_url=w_url, timeout=5.0) as client:
            resp = await client.get("/api/sessions")
            assert resp.status_code == 503
    finally:
        await web_rpc.stop()
        await rpc.close()
        await daemon.stop()
        d_bus.unsubscribe(broadcaster.handle)

    # 5. Analytics 负值钳制与未闭合 open_llm Span 补齐
    edge_records = [
        {
            "ts": "2026-06-01T10:00:00.000+00:00",
            "layer": "event",
            "kind": "event",
            "run_id": "r_edge",
            "data": {"type": "run.started", "run_id": "r_edge", "goal": "edge", "ts": "2026-06-01T10:00:00.000+00:00"},
        },
        {
            "ts": "2026-06-01T10:00:00.100+00:00",
            "layer": "llm",
            "kind": "api_call",
            "run_id": "r_edge",
            "step": 1,
            "data": {"message_count": 1},
        },
        {
            "ts": "2026-06-01T10:00:00.600+00:00",
            "layer": "event",
            "kind": "event",
            "run_id": "r_edge",
            "data": {
                "type": "llm.usage",
                "run_id": "r_edge",
                "input_tokens": 100,
                "output_tokens": 20,
                "context_pct": -0.5,
                "cost_usd": -3.0,
                "ts": "2026-06-01T10:00:00.600+00:00",
            },
        },
    ]
    edge_detail = TraceAnalytics(edge_records).get_run_detail("r_edge")
    assert edge_detail is not None
    assert edge_detail["summary"]["cost_usd"] == 0.0
    assert edge_detail["context_curve"][0]["context_pct"] == 0.0
    llm_sp = next(sp for sp in edge_detail["waterfall"] if sp["kind"] == "llm")
    assert llm_sp["duration_ms"] == 500

