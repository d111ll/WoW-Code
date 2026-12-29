from __future__ import annotations

import copy
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from kama_claude.core.compact.budget import mask_old_observations
from kama_claude.core.config import KamaConfig, get_config
from kama_claude.core.context import ExecutionContext
from kama_claude.core.events.bus import EventBus
from kama_claude.core.llm.provider import AnthropicProvider, _apply_sliding_cache_control
from kama_claude.core.llm.types import LlmResponse, ToolCallBlock, UsageStats
from kama_claude.core.loop import AgentLoop
from kama_claude.core.permissions.policy import PermissionDecision, evaluate
from kama_claude.core.runner import AgentRunner
from kama_claude.core.skills.loader import SkillLoader
from kama_claude.core.tools.base import BaseTool, ToolResult
from kama_claude.core.tools.builtin.load_skill import LoadSkillTool
from kama_claude.core.tools.registry import ToolRegistry

# --- helpers -----------------------------------------------------------------


# 构造带有单条 tool_result 的 user 消息
def _tool_result_msg(tool_use_id: str, text: str, *, is_error: bool = False) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "tool_result",
        "tool_use_id": tool_use_id,
        "content": text,
    }
    if is_error:
        block["is_error"] = True
    return {"role": "user", "content": [block]}


# 统计消息列表中挂载的 cache_control 断点总数
def _count_cache_breakpoints(messages: list[dict[str, object]]) -> int:
    count = 0
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and "cache_control" in block:
                    count += 1
    return count


# 返回超长输出的测试工具，供 AgentLoop 批处理 Observation Masking 测试使用
class _VerboseTool(BaseTool):
    idempotent = True
    read_only = True
    name = "verbose_tool"
    description = "Returns large output for testing observation masking."
    input_schema: dict[str, Any] = {
        "type": "object",
        "properties": {"tag": {"type": "string"}},
        "required": ["tag"],
    }

    # 返回带标签的 2000 字符测试输出
    async def invoke(self, params: dict[str, object]) -> ToolResult:
        tag = str(params.get("tag", "x"))
        return ToolResult(content=f"{tag}:" + ("A" * 2000))


# --- Layer 1: Sliding Prompt Caching tests -----------------------------------


# 功能：验证 _apply_sliding_cache_control 仅为最近至多 2 条非空 user 消息打 cache_control，且不修改原消息、清理过期断点
# 设计：构造 5 条交替消息（含过期断点、空文本 user 消息与 assistant thinking 块），验证断点位置、总数 <= 2 及原列表零变更
def test_sliding_cache_control_places_at_most_two_breakpoints_without_mutation() -> None:
    original: list[dict[str, object]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "old", "cache_control": {"type": "ephemeral"}},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hmm", "signature": "s"},
                {"type": "text", "text": "ok", "cache_control": {"type": "ephemeral"}},
            ],
        },
        _tool_result_msg("tu-1", "output 1"),
        {"role": "assistant", "content": [{"type": "text", "text": "next"}]},
        {"role": "user", "content": "follow up"},
        {"role": "assistant", "content": [{"type": "text", "text": "empty next"}]},
        {"role": "user", "content": "   "},
    ]
    snapshot = copy.deepcopy(original)

    tagged = _apply_sliding_cache_control(original, max_breakpoints=2)

    # 原消息列表不可被原地污染
    assert original == snapshot
    # 过期断点全部被清理，总消息断点数恰好为 2（索引 2 与索引 4，跳过空白索引 6）
    assert _count_cache_breakpoints(tagged) == 2
    assert "cache_control" not in tagged[0]["content"][0]  # type: ignore[index,operator]
    assert "cache_control" not in tagged[1]["content"][1]  # type: ignore[index,operator]
    assert tagged[2]["content"][0]["cache_control"] == {"type": "ephemeral"}  # type: ignore[index]
    assert tagged[4]["content"] == [
        {"type": "text", "text": "follow up", "cache_control": {"type": "ephemeral"}}
    ]
    assert tagged[6]["content"] == "   "

    # max_breakpoints=0 也应剥离全部过期断点；text=None 畸形块不得挂载 cache_control
    stripped = _apply_sliding_cache_control(original, max_breakpoints=0)
    assert _count_cache_breakpoints(stripped) == 0
    malformed: list[dict[str, object]] = [
        {"role": "user", "content": [{"type": "text", "text": None}]}
    ]
    assert _count_cache_breakpoints(_apply_sliding_cache_control(malformed, max_breakpoints=2)) == 0


# 功能：验证 AnthropicProvider.chat 发送的整请求 cache_control 断点总数（system + tools + messages）绝不超过 Anthropic 4 个上限
# 设计：拦截 AsyncAnthropic.messages.stream 传入 kwargs，验证 system(1) + tools(1) + messages(2) == 4
async def test_anthropic_provider_total_cache_breakpoints_capped_at_four() -> None:
    captured_kwargs: dict[str, Any] = {}

    class _FakeStream:
        # 进入异步上下文
        async def __aenter__(self) -> _FakeStream:
            return self

        # 退出异步上下文
        async def __aexit__(self, *args: object) -> None:
            return None

        # 返回空流
        @property
        def text_stream(self) -> Any:
            # 产出空文本流
            async def _gen() -> Any:
                if False:
                    yield ""

            return _gen()

        # 返回带基础 usage 的响应
        async def get_final_message(self) -> MagicMock:
            msg = MagicMock()
            msg.stop_reason = "end_turn"
            msg.content = []
            msg.usage = MagicMock(
                input_tokens=10,
                output_tokens=5,
                cache_read_input_tokens=0,
                cache_creation_input_tokens=0,
            )
            return msg

    # 捕获 stream 调用参数
    def _stream(**kwargs: Any) -> _FakeStream:
        captured_kwargs.update(kwargs)
        return _FakeStream()

    client = MagicMock()
    client.messages.stream.side_effect = _stream
    provider = AnthropicProvider("claude-sonnet-4-6", client=client)

    msgs: list[dict[str, object]] = [
        {"role": "user", "content": "turn 1"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "turn 2"},
        {"role": "assistant", "content": "a2"},
        {"role": "user", "content": "turn 3"},
    ]
    tools: list[dict[str, object]] = [
        {"name": "read_file", "description": "r", "input_schema": {"type": "object"}}
    ]
    await provider.chat(msgs, tools, EventBus(), "r-cache", system="   ")

    sys_bp = sum(1 for b in captured_kwargs["system"] if "cache_control" in b)
    tool_bp = sum(1 for t in captured_kwargs["tools"] if "cache_control" in t)
    msg_bp = _count_cache_breakpoints(captured_kwargs["messages"])
    assert captured_kwargs["system"][0]["text"].strip() != ""
    assert sys_bp == 1
    assert tool_bp == 1
    assert msg_bp == 2
    assert sys_bp + tool_bp + msg_bp <= 4


# --- Layer 2: Observation Masking tests --------------------------------------


# 功能：验证 mask_old_observations 遮蔽较早超长 tool_result、保留最近 N 轮完整输出并安全落盘原文（含恶意 tool_use_id 消毒）
# 设计：构造 4 轮工具消息（含路径穿越 tool_use_id），keep_recent_turns=2；断言前 2 轮被遮蔽落盘在 artifacts 内、后 2 轮与短输出保持原样、原消息未变更
def test_mask_old_observations_offloads_safely_and_keeps_recent(tmp_path: Path) -> None:
    artifacts_dir = tmp_path / "artifacts"
    messages: list[dict[str, Any]] = [
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "call 1"},
        _tool_result_msg("../../evil/id", "L1:" + "x" * 2000, is_error=True),
        {"role": "assistant", "content": "call 2"},
        _tool_result_msg("tu-short", "tiny output"),
        {"role": "assistant", "content": "call 3"},
        _tool_result_msg("tu-3", "L3:" + "y" * 2000),
        {"role": "assistant", "content": "call 4"},
        _tool_result_msg("tu-4", "L4:" + "z" * 2000),
    ]
    snapshot = copy.deepcopy(messages)

    masked = mask_old_observations(
        messages,
        keep_recent_turns=2,
        mask_threshold=500,
        preview_chars=80,
        artifacts_dir=artifacts_dir,
    )

    # 原列表零修改
    assert messages == snapshot
    # 第 1 轮（索引 2）被遮蔽、保留 is_error 且原文安全落盘于 artifacts_dir 内
    b1 = masked[2]["content"][0]
    assert b1["is_error"] is True
    assert "[Observation masked: 2003 chars;" in b1["content"]
    assert "Preview:\nL1:" in b1["content"]
    saved_files = list(artifacts_dir.glob("*.txt"))
    assert len(saved_files) == 1
    assert saved_files[0].resolve().is_relative_to(artifacts_dir.resolve())
    assert saved_files[0].read_text(encoding="utf-8") == "L1:" + "x" * 2000
    # 第 2 轮短输出不遮蔽；最近 2 轮（索引 6、8）保持完整原文
    assert masked[4]["content"][0]["content"] == "tiny output"
    assert masked[6]["content"][0]["content"] == "L3:" + "y" * 2000
    assert masked[8]["content"][0]["content"] == "L4:" + "z" * 2000

    # 孤立 UTF-16 代理字符与不可写 artifacts_dir 均安全处理不崩溃且不残留 .tmp
    surrogate_msgs: list[dict[str, Any]] = [
        {"role": "user", "content": "goal"},
        {"role": "assistant", "content": "c1"},
        _tool_result_msg("tu-surr", "bad\ud800" + "x" * 1000),
        {"role": "assistant", "content": "c2"},
        _tool_result_msg("tu-keep", "recent"),
    ]
    masked_surr = mask_old_observations(
        surrogate_msgs, keep_recent_turns=1, mask_threshold=200, artifacts_dir=artifacts_dir
    )
    assert "[Observation masked:" in masked_surr[2]["content"][0]["content"]
    assert list(artifacts_dir.glob("*.tmp")) == []

    blocked_dir = tmp_path / "not_a_dir"
    blocked_dir.write_text("file blocking mkdir", encoding="utf-8")
    degraded = mask_old_observations(
        surrogate_msgs, keep_recent_turns=1, mask_threshold=200, artifacts_dir=blocked_dir
    )
    assert "[Observation masked:" in degraded[2]["content"][0]["content"]
    assert "saved to" not in degraded[2]["content"][0]["content"]


# 功能：验证 AgentLoop 运行期按批次推进 Observation Masking（缓存稳定），同时保持 context.messages 无损
# 设计：运行 5 步工具调用（keep_recent=2, batch=2, threshold=500），捕获每步传给 LLM 的消息，断言前 3 步不遮蔽、第 5 步一次性遮蔽前 2 轮并落盘、context.messages 仍完整
async def test_agent_loop_batched_observation_masking_preserves_context(tmp_path: Path) -> None:
    captured_steps: list[list[dict[str, object]]] = []

    class _FiveStepProvider:
        # 初始化步数计数
        def __init__(self) -> None:
            self._n = 0

        # 前 4 步调用 verbose_tool，第 5 步结束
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
            captured_steps.append(copy.deepcopy(messages))
            self._n += 1
            if self._n <= 4:
                return LlmResponse(
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallBlock(
                            id=f"tu-{self._n}",
                            name="verbose_tool",
                            input={"tag": f"step{self._n}"},
                        )
                    ],
                    usage=UsageStats(100, 20, context_pct=0.05),
                )
            return LlmResponse(
                stop_reason="end_turn",
                text="all done",
                usage=UsageStats(100, 20, context_pct=0.05),
            )

    registry = ToolRegistry()
    registry.register(_VerboseTool())
    artifacts_dir = tmp_path / "artifacts"
    loop = AgentLoop(
        _FiveStepProvider(),
        registry,
        EventBus(),
        mask_keep_recent=2,
        mask_threshold=500,
        artifacts_dir=artifacts_dir,
        mask_batch_size=2,
    )
    ctx = ExecutionContext(run_id="r-mask", goal="run steps", max_steps=10)
    await loop.run(ctx)

    assert ctx.status == "success"
    # 第 4 步（仅有 1 个超出 keep_recent 的旧观察 < batch_size=2）暂不遮蔽以保持缓存前缀稳定
    step4_tr1 = captured_steps[3][2]["content"][0]["content"]  # type: ignore[index]
    assert "[Observation masked:" not in str(step4_tr1)
    # 第 5 步（累计 2 个旧观察 >= batch_size=2）一次性批量遮蔽 step1 和 step2
    step5_tr1 = captured_steps[4][2]["content"][0]["content"]  # type: ignore[index]
    step5_tr2 = captured_steps[4][4]["content"][0]["content"]  # type: ignore[index]
    step5_tr3 = captured_steps[4][6]["content"][0]["content"]  # type: ignore[index]
    assert "[Observation masked:" in str(step5_tr1)
    assert "[Observation masked:" in str(step5_tr2)
    assert "[Observation masked:" not in str(step5_tr3)
    assert len(list(artifacts_dir.glob("*.txt"))) == 2
    # context.messages 原文保持完整无损
    assert ctx.messages[2]["content"][0]["content"] == "step1:" + ("A" * 2000)


# --- Layer 3: Skills Progressive Disclosure tests ----------------------------


# 功能：验证 LoadSkillTool 能安全按需加载并渲染 $ARGUMENTS，拦截路径穿越名，且默认权限策略为 ALLOW
# 设计：测试内建 review 技能渲染、路径穿越校验、未知技能返回 not_found 及 ExecutionContext 注入 Available Skills 索引
async def test_load_skill_tool_and_progressive_disclosure_index(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool = LoadSkillTool(SkillLoader())
    assert evaluate("load_skill", {"name": "review"}) == PermissionDecision.ALLOW

    ok = await tool.invoke({"name": "review", "arguments": "src/app.py"})
    assert not ok.is_error
    assert "# Skill: review" in ok.content
    assert "src/app.py" in ok.content

    traversal = await tool.invoke({"name": "../secret"})
    assert traversal.is_error
    assert traversal.error_type == "validation_error"

    missing = await tool.invoke({"name": "nonexistent_skill_xyz"})
    assert missing.is_error
    assert missing.error_type == "not_found"
    assert "review" in missing.content

    # 验证 ExecutionContext 仅在未设置 system_prompt_override 时注入 Available Skills 轻量索引
    ctx = ExecutionContext(
        run_id="r-sk",
        goal="help",
        max_steps=3,
        available_skills=[("review", "Review code changes")],
    )
    sys_prompt = ctx.system_prompt("base")
    assert "## Available Skills" in sys_prompt
    assert "`review`: Review code changes" in sys_prompt
    assert "load_skill" in sys_prompt

    ctx_override = ExecutionContext(
        run_id="r-sk2",
        goal="help",
        max_steps=3,
        system_prompt_override="explicit skill body",
        available_skills=[("review", "Review code changes")],
    )
    assert "## Available Skills" not in ctx_override.system_prompt("base")

    # 验证 AgentRunner 自动注册 load_skill 并向 system prompt 注入技能索引
    captured_system: list[str] = []
    captured_tools: list[str] = []

    class _InspectProvider:
        # 捕获 system prompt 与注册工具名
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
            captured_system.append(system or "")
            captured_tools.extend(str(t.get("name", "")) for t in tool_schemas)
            return LlmResponse(stop_reason="end_turn", text="done")

    monkeypatch.chdir(tmp_path)
    runner = AgentRunner(KamaConfig(), provider=_InspectProvider(), runs_dir=tmp_path / "runs")
    await runner.run("hello")
    assert "load_skill" in captured_tools
    assert "## Available Skills" in captured_system[0]


# 功能：验证 [compaction] 新增 mask_keep_recent / mask_threshold 的 TOML 与环境变量解析及非法值校验
# 设计：写入合法 TOML 并用环境变量覆盖，再验证负数 mask_keep_recent 与 0 mask_threshold 触发 SystemExit
def test_compaction_mask_config_toml_and_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    toml_path = tmp_path / "kama.toml"
    toml_path.write_text(
        "[compaction]\nmask_keep_recent = 4\nmask_threshold = 2000\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KAMA_CONFIG", str(toml_path))
    monkeypatch.delenv("KAMA_COMPACT_MASK_KEEP_RECENT", raising=False)
    monkeypatch.delenv("KAMA_COMPACT_MASK_THRESHOLD", raising=False)

    cfg = get_config()
    assert cfg.compaction.mask_keep_recent == 4
    assert cfg.compaction.mask_threshold == 2000

    monkeypatch.setenv("KAMA_COMPACT_MASK_KEEP_RECENT", "0")
    monkeypatch.setenv("KAMA_COMPACT_MASK_THRESHOLD", "900")
    cfg2 = get_config()
    assert cfg2.compaction.mask_keep_recent == 0
    assert cfg2.compaction.mask_threshold == 900

    monkeypatch.setenv("KAMA_COMPACT_MASK_KEEP_RECENT", "-1")
    with pytest.raises(SystemExit):
        get_config()

    monkeypatch.setenv("KAMA_COMPACT_MASK_KEEP_RECENT", "2")
    monkeypatch.setenv("KAMA_COMPACT_MASK_THRESHOLD", "0")
    with pytest.raises(SystemExit):
        get_config()


# 功能：验证 SkillLoader 拦截符号链接逃逸，并确保项目本地 frontmatter name 覆盖与别名在 resolve/list_all_skills/load_skill 中完全一致
# 设计：分别测试 monkeypatch 模拟目录外符号链接拦截、跨文件名 frontmatter name: review 覆盖内建 review、以及 tool_whitelist 排除 load_skill 时不注入技能索引
async def test_skill_loader_symlink_guard_frontmatter_override_and_whitelist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    skills_dir = tmp_path / ".kama" / "skills"
    skills_dir.mkdir(parents=True)
    # 1. 本地不同文件名但 frontmatter name: review 覆盖内建 review
    (skills_dir / "my_custom_review.md").write_text(
        "---\nname: review\ndescription: Project-local review override\n---\n"
        "Local custom review for $ARGUMENTS\n",
        encoding="utf-8",
    )
    # 2. 本地别名技能
    (skills_dir / "custom_file.md").write_text(
        "---\nname: alias-skill\ndescription: Alias test\n---\nAlias body $ARGUMENTS\n",
        encoding="utf-8",
    )
    # 3. 模拟目录外符号链接文件（通过 monkeypatch Path.resolve 跨平台验证无需管理员权限）
    escaped_file = skills_dir / "evil_link.md"
    escaped_file.write_text("---\nname: evil\n---\nTOP_SECRET\n", encoding="utf-8")
    outside_target = tmp_path.parent / "outside_secret.md"
    real_resolve = Path.resolve

    # 将 evil_link.md 的 resolve 重定向到技能目录外部以模拟越界符号链接
    def _fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "evil_link.md":
            return real_resolve(outside_target, strict=False)
        return real_resolve(self, strict=strict)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "resolve", _fake_resolve)

    loader = SkillLoader()
    # 越界符号链接不可出现在索引中，且 resolve 与 load_skill 均拒绝读取
    listed_names = [s.name for s in loader.list_all_skills()]
    assert "evil" not in listed_names
    assert loader.resolve("evil") is None
    assert loader.resolve("evil_link") is None

    # frontmatter name: review 本地覆盖内建在三处入口完全一致
    resolved_review = loader.resolve("review")
    assert resolved_review is not None
    assert resolved_review.description == "Project-local review override"
    tool = LoadSkillTool(loader)
    res_review = await tool.invoke({"name": "review", "arguments": "a.py"})
    assert not res_review.is_error
    assert "Local custom review for a.py" in res_review.content

    # alias-skill 在 resolve 与 load_skill 均可命中
    assert loader.resolve("alias-skill") is not None
    res_alias = await tool.invoke({"name": "alias-skill", "arguments": "arg1"})
    assert not res_alias.is_error
    assert "Alias body arg1" in res_alias.content

    # tool_whitelist 不含 load_skill 时，AgentRunner 不应注入 Available Skills 引导
    captured_sys: list[str] = []

    class _CapProvider:
        # 记录系统提示词并返回结束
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
            captured_sys.append(system or "")
            return LlmResponse(stop_reason="end_turn", text="ok")

    runner = AgentRunner(KamaConfig(), provider=_CapProvider(), runs_dir=tmp_path / "runs")
    await runner.run_and_capture("read only", tool_whitelist=["read_file"])
    assert "## Available Skills" not in captured_sys[0]


# 功能：验证 AgentLoop 触发自动压缩后重置 masked_upto_idx，不会错误遮蔽压缩后的新 tool_result
# 设计：先跑满批处理触发旧观察遮蔽，再在下一步触发自动压缩，随后紧跟一次新工具调用，断言压缩后新结果未被残留游标误遮蔽
async def test_agent_loop_resets_mask_cursor_after_auto_compaction(tmp_path: Path) -> None:
    from kama_claude.core.compact.compactor import Compactor

    seen_after_compact: list[list[dict[str, object]]] = []
    compacted_once = False

    class _CompactThenToolProvider:
        # 初始化调用计数
        def __init__(self) -> None:
            self._step = 0

        # 依次执行 3 次大输出工具（触发遮蔽与自动压缩），压缩后再执行 1 次工具并检查下一轮消息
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
            nonlocal compacted_once
            if run_id == "compact":
                compacted_once = True
                return LlmResponse(
                    stop_reason="end_turn",
                    text="## 1. Original Goal\nSummary",
                    usage=UsageStats(50, 20, context_pct=0.01),
                )
            self._step += 1
            if compacted_once:
                seen_after_compact.append(copy.deepcopy(messages))
            if self._step <= 2:
                return LlmResponse(
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallBlock(
                            id=f"pre-{self._step}",
                            name="verbose_tool",
                            input={"tag": f"pre{self._step}"},
                        )
                    ],
                    usage=UsageStats(100, 20, context_pct=0.10),
                )
            if self._step == 3:
                # 第 3 步触发自动压缩（context_pct=0.90）
                return LlmResponse(
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallBlock(id="pre-3", name="verbose_tool", input={"tag": "pre3"})
                    ],
                    usage=UsageStats(180_000, 20, context_pct=0.90),
                )
            if self._step == 4:
                return LlmResponse(
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallBlock(id="post-1", name="verbose_tool", input={"tag": "post1"})
                    ],
                    usage=UsageStats(200, 20, context_pct=0.05),
                )
            return LlmResponse(stop_reason="end_turn", text="done")

    bus = EventBus()
    reg = ToolRegistry()
    reg.register(_VerboseTool())
    compactor = Compactor(bus, tmp_path / "sess", "sess-1")
    loop = AgentLoop(
        _CompactThenToolProvider(),
        reg,
        bus,
        compactor=compactor,
        compact_threshold=0.80,
        mask_keep_recent=1,
        mask_threshold=500,
        mask_batch_size=1,
    )
    ctx = ExecutionContext(run_id="r-cm", goal="work", max_steps=10)
    await loop.run(ctx)

    assert ctx.status == "success"
    assert compacted_once is True
    # 压缩后的第 2 次 LLM 调用应能看到完整的 post1 工具输出（未被残留游标误遮蔽）
    assert len(seen_after_compact) >= 2
    post_tr = seen_after_compact[1][-1]["content"][0]["content"]  # type: ignore[index]
    assert str(post_tr).startswith("post1:")
    assert "[Observation masked:" not in str(post_tr)
