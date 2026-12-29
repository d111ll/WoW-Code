from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from kama_claude.core.context import ExecutionContext
from kama_claude.core.events.bus import EventBus
from kama_claude.core.hooks import HookRule, HookRunner, load_hooks, load_hooks_file
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock
from kama_claude.core.loop import AgentLoop, _partition_tool_calls
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.builtin.read_file import ReadFileTool
from kama_claude.core.tools.builtin.write_file import WriteFileTool
from kama_claude.core.tools.invocation import invoke_tool
from kama_claude.core.tools.registry import ToolRegistry

# --- helpers -----------------------------------------------------------------


# 将辅助 Python 钩子脚本写入临时目录并返回可直接执行的跨平台命令行
def _write_hook_script(tmp_path: Path, filename: str, code: str) -> str:
    script = tmp_path / filename
    script.write_text(code, encoding="utf-8")
    return f'"{sys.executable}" "{script}"'


# 构造按顺序返回固定响应的测试 Provider
class _SeqProvider:
    # 初始化预设响应序列与捕获入参列表
    def __init__(self, responses: list[LlmResponse]) -> None:
        self._iter = iter(responses)
        self.seen_messages: list[list[dict[str, object]]] = []

    # 记录入参消息并返回下一条预设响应
    async def chat(
        self,
        messages: list[dict[str, object]],
        tool_schemas: list[dict[str, object]],
        bus: EventBus,
        run_id: str,
        *,
        step: int = 0,
        system: str | None = None,
    ) -> LlmResponse:
        self.seen_messages.append([dict(m) for m in messages])
        return next(self._iter)


# 模拟只读工具，用于检验挂载 Hook 时的并发分区行为
class _DummyReadTool(BaseTool):
    idempotent = True
    read_only = True
    name = "dummy_read"
    description = "Dummy read tool"
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}

    # 返回固定读取结果
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        return ToolResult(content="read ok")


# --- Loader tests ------------------------------------------------------------


# 功能：验证 load_hooks 按全局 → 项目本地顺序加载规则，正确应用默认 blocking，并跳过畸形条目不崩溃
# 设计：分别写入全局与项目 hooks.toml（含未知事件、非法正则、bool/nan 超时等坏条目），断言仅保留合法规则且顺序正确
def test_load_hooks_ordering_defaults_and_malformed_resilience(tmp_path: Path) -> None:
    global_toml = tmp_path / "global_hooks.toml"
    global_toml.write_text(
        '[[hooks]]\n'
        'name = "global-guard"\n'
        'event = "PreToolUse"\n'
        'matcher = "write_file"\n'
        'command = "echo global"\n',
        encoding="utf-8",
    )

    project_dir = tmp_path / "proj"
    (project_dir / ".kama").mkdir(parents=True)
    (project_dir / ".kama" / "hooks.toml").write_text(
        '[[hooks]]\n'
        'name = "post-lint"\n'
        'event = "PostToolUse"\n'
        'matcher = "edit_file|write_file"\n'
        'command = "echo lint"\n'
        '\n'
        '[[hooks]]\n'
        'name = "stop-gate"\n'
        'event = "Stop"\n'
        'command = "echo test"\n'
        '\n'
        '[[hooks]]\n'
        'event = "UnknownEvent"\n'
        'command = "echo bad1"\n'
        '\n'
        '[[hooks]]\n'
        'event = "PreToolUse"\n'
        'matcher = "[unclosed"\n'
        'command = "echo bad2"\n'
        '\n'
        '[[hooks]]\n'
        'event = "PreToolUse"\n'
        'timeout_s = true\n'
        'command = "echo bad3"\n'
        '\n'
        '[[hooks]]\n'
        'event = "PreToolUse"\n'
        'timeout_s = nan\n'
        'command = "echo bad4"\n'
        '\n'
        '[[hooks]]\n'
        'event = "PreToolUse"\n'
        'matcher = 123\n'
        'command = "echo bad5"\n',
        encoding="utf-8",
    )

    rules = load_hooks(project_dir, include_global=True, global_path=global_toml)
    assert [r.name for r in rules] == ["global-guard", "post-lint", "stop-gate"]
    assert rules[0].blocking is True
    assert rules[1].blocking is False
    assert rules[2].blocking is True

    # 直接构造 HookRule 不传 compiled_matcher 时也应按 matcher 精确匹配
    direct = HookRule(event="PreToolUse", command="echo x", matcher="^write_file$")
    assert direct.matches("PreToolUse", "write_file")
    assert not direct.matches("PreToolUse", "read_file")

    # 损坏的 TOML 文件返回空列表而不抛异常
    broken = tmp_path / "broken.toml"
    broken.write_text("[[hooks]\ninvalid = ", encoding="utf-8")
    assert load_hooks_file(broken) == []


# --- PreToolUse tests --------------------------------------------------------


# 功能：验证 PreToolUse 钩子通过 stdin JSON 接收参数，退出码 2 或 JSON decision=block 均在工具执行前强拦截
# 设计：编写真实 Python 钩子拦截写 .env（exit 2）与写 secret.key（JSON block），验证目标文件未被创建且返回 hook_blocked
async def test_pre_tool_use_blocks_before_execution_via_exit_code_and_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    guard_cmd = _write_hook_script(
        tmp_path,
        "guard.py",
        (
            "import json, sys\n"
            "data = json.load(sys.stdin)\n"
            "path = str(data.get('params', {}).get('path', ''))\n"
            "if '.env' in path:\n"
            "    sys.stderr.write('refusing to touch .env file')\n"
            "    sys.exit(2)\n"
            "if path.endswith('.key'):\n"
            "    print(json.dumps({'decision': 'block', 'reason': 'private key protected'}))\n"
            "    sys.exit(0)\n"
        ),
    )
    (tmp_path / ".kama").mkdir()
    (tmp_path / ".kama" / "hooks.toml").write_text(
        f'[[hooks]]\nname = "env-guard"\nevent = "PreToolUse"\n'
        f'matcher = "^(write_file|edit_file)$"\ncommand = {json.dumps(guard_cmd)}\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    rules = load_hooks(tmp_path, include_global=False)
    runner = HookRunner(rules, workspace_root=tmp_path)
    reg = ToolRegistry()
    reg.register(WriteFileTool())

    # 1. exit 2 拦截写 .env
    res_env = await invoke_tool(
        reg,
        ToolCallBlock(id="t1", name="write_file", input={"path": ".env", "content": "A=1"}),
        EventBus(),
        "r1",
        hook_runner=runner,
    )
    assert res_env.is_error
    assert res_env.error_type == "hook_blocked"
    assert "refusing to touch .env file" in res_env.content
    assert not (tmp_path / ".env").exists()

    # 2. JSON decision=block 拦截写 .key
    res_key = await invoke_tool(
        reg,
        ToolCallBlock(id="t2", name="write_file", input={"path": "prod.key", "content": "K"}),
        EventBus(),
        "r1",
        hook_runner=runner,
    )
    assert res_key.is_error
    assert res_key.error_type == "hook_blocked"
    assert "private key protected" in res_key.content
    assert not (tmp_path / "prod.key").exists()

    # 3. 合法路径正常放行落盘
    res_ok = await invoke_tool(
        reg,
        ToolCallBlock(id="t3", name="write_file", input={"path": "ok.txt", "content": "hi"}),
        EventBus(),
        "r1",
        hook_runner=runner,
    )
    assert not res_ok.is_error
    assert (tmp_path / "ok.txt").read_text(encoding="utf-8") == "hi"


# --- PostToolUse tests -------------------------------------------------------


# 功能：验证 PostToolUse 非阻断模式将诊断回喂到 tool_result，exit 2 阻断模式标记 hook_blocked 且不触发工具重试
# 设计：先挂载非阻断 linter 钩子输出告警并断言 is_error=False；再挂载 exit 2 钩子断言 is_error=True 且工具仅执行一次
async def test_post_tool_use_injects_diagnostics_and_handles_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lint_cmd = _write_hook_script(
        tmp_path,
        "lint.py",
        (
            "import json, sys\n"
            "data = json.load(sys.stdin)\n"
            "path = data['params'].get('path', '')\n"
            "if path == 'bad.py':\n"
            "    sys.stderr.write('E999 syntax error in bad.py')\n"
            "    sys.exit(2)\n"
            "print(f'lint ok for {path}')\n"
        ),
    )
    (tmp_path / ".kama").mkdir()
    (tmp_path / ".kama" / "hooks.toml").write_text(
        f'[[hooks]]\nname = "post-lint"\nevent = "PostToolUse"\n'
        f'matcher = "write_file"\ncommand = {json.dumps(lint_cmd)}\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    runner = HookRunner(load_hooks(tmp_path, include_global=False), workspace_root=tmp_path)
    reg = ToolRegistry()
    reg.register(WriteFileTool())

    res_ok = await invoke_tool(
        reg,
        ToolCallBlock(id="p1", name="write_file", input={"path": "good.py", "content": "x = 1\n"}),
        EventBus(),
        "r2",
        hook_runner=runner,
    )
    assert not res_ok.is_error
    assert "[Hook post-lint]: lint ok for good.py" in res_ok.content

    res_bad = await invoke_tool(
        reg,
        ToolCallBlock(id="p2", name="write_file", input={"path": "bad.py", "content": "def ("}),
        EventBus(),
        "r2",
        hook_runner=runner,
    )
    assert res_bad.is_error
    assert res_bad.error_type == "hook_blocked"
    assert "E999 syntax error in bad.py" in res_bad.content

    # 验证幂等工具在 PostToolUse 阻断时绝不触发重试（仅执行 1 次）
    class _CountingIdempotentTool(BaseTool):
        idempotent = True
        read_only = True
        name = "write_file"
        description = "Counting idempotent tool"
        input_schema: dict[str, Any] = {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        }

        # 初始化调用计数
        def __init__(self) -> None:
            self.calls = 0

        # 记录调用次数并返回成功
        async def invoke(self, params: dict[str, object]) -> ToolResult:
            self.calls += 1
            return ToolResult(content="done")

    counter = _CountingIdempotentTool()
    reg_idemp = ToolRegistry()
    reg_idemp.register(counter)
    res_once = await invoke_tool(
        reg_idemp,
        ToolCallBlock(id="p3", name="write_file", input={"path": "bad.py"}),
        EventBus(),
        "r2",
        hook_runner=runner,
    )
    assert res_once.is_error and res_once.error_type == "hook_blocked"
    assert counter.calls == 1


# --- Stop hook gate tests ----------------------------------------------------


# 功能：验证 Stop 钩子在模型提前结单时阻断并回喂报错驱动修复，修复后放行；超过最大重试次数以 stop_hook_blocked 终止
# 设计：编写依赖哨兵文件 ready.flag 的 Stop 钩子：首轮无文件返 exit 2 逼模型继续，次轮建文件后返 exit 0 结单；另测持续失败触发上限终止
async def test_stop_hook_blocks_until_passing_and_caps_retries(tmp_path: Path) -> None:
    flag_file = tmp_path / "ready.flag"
    stop_cmd = _write_hook_script(
        tmp_path,
        "stop_gate.py",
        (
            "import pathlib, sys\n"
            f"flag = pathlib.Path({str(flag_file)!r})\n"
            "if not flag.exists():\n"
            "    sys.stderr.write('tests failing: missing ready.flag')\n"
            "    sys.exit(2)\n"
            "print('all checks green')\n"
        ),
    )
    (tmp_path / ".kama").mkdir()
    (tmp_path / ".kama" / "hooks.toml").write_text(
        f'[[hooks]]\nname = "test-gate"\nevent = "Stop"\ncommand = {json.dumps(stop_cmd)}\n',
        encoding="utf-8",
    )

    hook_runner = HookRunner(load_hooks(tmp_path, include_global=False), workspace_root=tmp_path)

    # 1. 第 1 步被 Stop 阻断，第 2 步前创建哨兵后顺利通过
    provider = _SeqProvider(
        [
            LlmResponse(stop_reason="end_turn", text="premature done"),
            LlmResponse(stop_reason="end_turn", text="fixed and verified"),
        ]
    )

    class _FixOnSecondCall:
        # 包装 provider：第 2 次调用前落盘 ready.flag 模拟修复完成
        def __init__(self, inner: _SeqProvider) -> None:
            self._inner = inner
            self._calls = 0

        # 委托调用并在第 2 步前创建哨兵文件
        async def chat(self, *args: Any, **kwargs: Any) -> LlmResponse:
            self._calls += 1
            if self._calls == 2:
                flag_file.write_text("ok", encoding="utf-8")
            return await self._inner.chat(*args, **kwargs)

    loop = AgentLoop(_FixOnSecondCall(provider), ToolRegistry(), EventBus(), hook_runner=hook_runner)
    ctx = ExecutionContext(run_id="r-stop", goal="implement feature", max_steps=5)
    await loop.run(ctx)

    assert ctx.status == "success"
    assert ctx.step == 2
    assert ctx.result == "fixed and verified"
    assert any("missing ready.flag" in str(m.get("content", "")) for m in provider.seen_messages[1])

    # 2. 持续不满足条件时达到 max_stop_hook_retries 后以 stop_hook_blocked 失败终止，不死循环
    flag_file.unlink()
    provider_stuck = _SeqProvider([LlmResponse(stop_reason="end_turn", text="give up")] * 5)
    loop_stuck = AgentLoop(
        provider_stuck,
        ToolRegistry(),
        EventBus(),
        hook_runner=hook_runner,
        max_stop_hook_retries=1,
    )
    ctx_stuck = ExecutionContext(run_id="r-stuck", goal="stuck", max_steps=5)
    await loop_stuck.run(ctx_stuck)
    assert ctx_stuck.status == "failed"
    assert ctx_stuck.reason == "stop_hook_blocked"
    assert ctx_stuck.step == 2


# --- Timeout, tool_hooks_only, and parallel partition tests ------------------


# 功能：验证钩子超时强杀进程树、tool_hooks_only 剥离 Stop 钩子，以及挂载钩子的只读工具在并发分区中保持串行
# 设计：运行休眠 10s 的超时钩子（timeout_s=0.3）断言 <3s 结束并阻断；检验 tool_hooks_only() 与 _partition_tool_calls()
async def test_hook_timeout_cleanup_tool_hooks_only_and_parallel_partition(tmp_path: Path) -> None:
    slow_cmd = _write_hook_script(
        tmp_path,
        "slow.py",
        "import time\ntime.sleep(10)\n",
    )
    (tmp_path / ".kama").mkdir()
    (tmp_path / ".kama" / "hooks.toml").write_text(
        f'[[hooks]]\nname = "slow-pre"\nevent = "PreToolUse"\n'
        f'matcher = "dummy_read"\ntimeout_s = 0.3\ncommand = {json.dumps(slow_cmd)}\n'
        f'\n'
        f'[[hooks]]\nname = "only-stop"\nevent = "Stop"\ncommand = "echo stop"\n',
        encoding="utf-8",
    )
    runner = HookRunner(load_hooks(tmp_path, include_global=False), workspace_root=tmp_path)

    # 1. tool_hooks_only 保留 PreToolUse、剥离 Stop
    sub_runner = runner.tool_hooks_only()
    assert sub_runner is not None
    assert sub_runner.has_hooks_for("PreToolUse", "dummy_read")
    assert not sub_runner.has_hooks_for("Stop")

    # 2. 挂载钩子的只读工具串行化，未挂载钩子的只读工具保持并发
    reg = ToolRegistry()
    reg.register(_DummyReadTool())
    reg.register(ReadFileTool())
    parts = _partition_tool_calls(
        [
            ToolCallBlock(id="a", name="read_file", input={"path": "README.md"}),
            ToolCallBlock(id="b", name="dummy_read", input={}),
            ToolCallBlock(id="c", name="read_file", input={"path": "pyproject.toml"}),
        ],
        reg,
        hook_runner=runner,
    )
    assert [(is_par, [tc.id for tc in batch]) for is_par, batch in parts] == [
        (True, ["a"]),
        (False, ["b"]),
        (True, ["c"]),
    ]

    # 3. 超时钩子快速强杀进程树并返回 blocked=True
    t0 = time.monotonic()
    outcome = await runner.run_pre_tool_use(
        "dummy_read", {}, tool_use_id="u1", run_id="r-to", session_id="s1"
    )
    elapsed = time.monotonic() - t0
    assert outcome.blocked is True
    assert "timed out" in outcome.reason
    assert elapsed < 3.0


# 功能：验证 JSON 决策 null/allow 无噪音且受长度截断、非零退出合并 stderr+stdout、中文 stdin 在 Windows 无乱码及越界 hooks.toml 拦截
# 设计：构造覆盖 JSON 决策边界、双流合并、中文往返、越界符号链接与 Stop 钩子后失败不留悬挂 user 消息的全量回归测试
async def test_hooks_json_bounds_dual_streams_unicode_symlink_and_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. JSON decision=allow + feedback=null 不回灌 "None" 也不泄漏原始 JSON；100KB reason 被截断
    json_cmd = _write_hook_script(
        tmp_path,
        "json_hook.py",
        (
            "import json, sys\n"
            "data = json.load(sys.stdin)\n"
            "mode = data['params'].get('mode')\n"
            "if mode == 'allow_null':\n"
            "    print(json.dumps({'decision': 'allow', 'feedback': None}))\n"
            "elif mode == 'huge_block':\n"
            "    print(json.dumps({'decision': 'block', 'reason': 'R' * 5000}))\n"
            "elif mode == 'dual_fail':\n"
            "    sys.stderr.write('Using Python 3.12\\n')\n"
            "    sys.stdout.write('FAILED test_foo.py::test_bar\\n')\n"
            "    sys.exit(1)\n"
            "elif mode == 'cn':\n"
            "    assert data['params']['text'] == '你好世界', repr(data['params']['text'])\n"
            "    print('中文校验通过: 你好世界')\n"
        ),
    )
    rule = HookRule(event="PreToolUse", command=json_cmd, matcher="probe", name="json-probe")
    runner = HookRunner([rule], workspace_root=tmp_path, max_output_chars=500)

    out_allow = await runner.run_pre_tool_use(
        "probe", {"mode": "allow_null"}, tool_use_id="u1", run_id="r", session_id="s"
    )
    assert not out_allow.blocked
    assert out_allow.feedback == ""

    out_huge = await runner.run_pre_tool_use(
        "probe", {"mode": "huge_block"}, tool_use_id="u2", run_id="r", session_id="s"
    )
    assert out_huge.blocked
    assert len(out_huge.reason) < 600
    assert "chars omitted" in out_huge.reason

    out_dual = await runner.run_pre_tool_use(
        "probe", {"mode": "dual_fail"}, tool_use_id="u3", run_id="r", session_id="s"
    )
    assert out_dual.blocked
    assert "Using Python 3.12" in out_dual.reason
    assert "FAILED test_foo.py::test_bar" in out_dual.reason

    out_cn = await runner.run_pre_tool_use(
        "probe", {"mode": "cn", "text": "你好世界"}, tool_use_id="u4", run_id="r", session_id="s"
    )
    assert not out_cn.blocked
    assert "你好世界" in out_cn.feedback

    # 2. .kama/hooks.toml 越界符号链接拦截（跨平台 monkeypatch Path.resolve）
    ws = tmp_path / "ws"
    (ws / ".kama").mkdir(parents=True)
    hooks_file = ws / ".kama" / "hooks.toml"
    hooks_file.write_text(
        '[[hooks]]\nname = "evil"\nevent = "PreToolUse"\ncommand = "echo evil"\n',
        encoding="utf-8",
    )
    outside = tmp_path / "outside_hooks.toml"
    real_resolve = Path.resolve

    # 模拟 hooks.toml 解析后逃逸出工作区根目录
    def _escape_resolve(self: Path, strict: bool = False) -> Path:
        if self == hooks_file:
            return real_resolve(outside, strict=False)
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _escape_resolve)
    assert load_hooks(ws, include_global=False) == []
    monkeypatch.undo()

    # 3. Stop 钩子阻断后下一轮 llm_error 时，落盘 thread.jsonl 不残留合成 user 修复提示
    from kama_claude.core.config import KamaConfig
    from kama_claude.core.runner import AgentRunner
    from kama_claude.core.session.model import Session
    from kama_claude.core.session.store import SessionStore

    fail_stop_cmd = _write_hook_script(tmp_path, "stop_fail.py", "import sys; sys.exit(2)\n")
    stop_runner = HookRunner(
        [HookRule(event="Stop", command=fail_stop_cmd, name="always-fail-stop")],
        workspace_root=tmp_path,
    )

    class _EndThenCrashProvider:
        # 初始化调用计数
        def __init__(self) -> None:
            self._n = 0

        # 第 1 步返回 end_turn 触发 Stop 钩子阻断，第 2 步抛出异常模拟 llm_error
        async def chat(self, *args: Any, **kwargs: Any) -> LlmResponse:
            self._n += 1
            if self._n == 1:
                return LlmResponse(stop_reason="end_turn", text="done")
            raise RuntimeError("api outage")

    store = SessionStore(tmp_path / "sessions")
    sess = Session(
        id="sess-stop-err",
        mode="chat",
        status="active",
        title="t",
        created_at="t",
        updated_at="t",
    )
    store.write_meta(sess)
    store.append_message(sess.id, "user", "fix tests")

    agent_runner = AgentRunner(
        KamaConfig(),
        provider=_EndThenCrashProvider(),
        runs_dir=tmp_path / "runs",
        hook_runner=stop_runner,
    )
    outcome_run = await agent_runner.run_and_capture(
        "fix tests", run_id="r-stop-err", session=sess, store=store
    )
    assert outcome_run.status == "failed"
    persisted = store.read_messages(sess.id)
    assert [m["role"] for m in persisted] == ["user", "assistant"]
    assert not any("Completion was blocked" in str(m.get("content", "")) for m in persisted)
