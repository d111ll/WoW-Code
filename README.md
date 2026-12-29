# WoW-Code

高可观测、可回放、可控成本、跨模型的本地 Coding Agent Harness。

`wow-core` 作为常驻守护进程统一托管 Agent Loop、权限规则、会话持久化、多模型路由、MCP 生态、LSP 代码智能与全链路 Trace；`wow-tui`（Textual TUI）、`wow`（CLI）、`wow acp`（Zed / JetBrains / Neovim 原生 IDE 接入）与 `wow web`（本地 Web Trace Explorer）共享同一套 JSON-RPC 2.0 NDJSON 协议。

## 核心架构

```text
wow-core (persistent daemon, 127.0.0.1:7437)
  ├── AgentLoop + Three-Layer Context Engineering (Prompt Cache / Observation Masking / Compaction)
  ├── Multi-Provider LLM Router (Anthropic / OpenAI-Compatible / DeepSeek / Qwen / Gemini / Ollama)
  ├── Fine-Grained Permission Rules + Deterministic Lifecycle Hooks + Checkpoints & /rewind
  ├── Parallel Read-Only Tools + Subagents (planner / executor / reviewer + wait_agents)
  ├── MCP Client (stdio / Streamable HTTP / Tool Search / Resources & Prompts)
  ├── LSP 3.17 Client + AST/Multi-Language Repo Map + Auto Post-Edit Diagnostics
  └── 5-Layer TraceWriter + Replay/Eval Harness + Embedded HTTP/WebSocket Trace Explorer
         ↑ JSON-RPC 2.0 NDJSON
  wow-tui (主终端前端)  |  wow (CLI)  |  wow acp (IDE ACP 桥接)  |  wow web (Web 控制台)
```

## 核心特性

- **Coding 工具与代码智能**：增量精确编辑 `edit_file`（支持改动后自动 LSP/AST 诊断回传）、带行号分段 `read_file`、原生 `grep_search` / `glob_files`、`go_to_definition` / `find_references` / `get_diagnostics` / Aider 风格 `repo_map`。
- **三层上下文工程**：滑动 Prompt Caching 断点 + 运行中无损 Observation Masking 微压缩 + Skills 渐进式披露（`load_skill`）与 MCP 按需检索（`mcp_search_tools`）+ 六段式自动/手动压缩。
- **可控安全与一键回滚**：统一工作区路径边界与符号链接防逃逸、结构化 `policy.toml` 细粒度权限规则（含 shell 子命令拆解）、确定性 `.wow/hooks.toml` 生命周期钩子，以及文件+对话级 Checkpoint 与 `/rewind`。
- **多模型与成本控制**：内置 Anthropic 与 OpenAI 兼容 Provider，支持 `static` / `rule_based` / `cost_budget` 路由与实时费用预算控制。
- **多端协议与可观测评测闭环**：
  - `wow replay` / `wow eval`：基于全链路 `daemon.jsonl` Trace 的零 API 成本确定性回放与 24 题离线基准对比；
  - `wow acp`：原生 Agent Client Protocol 适配层，即插即用接入 Zed / JetBrains / Neovim；
  - `wow web`（或 `WOW_WEB_ENABLED=1 wow-core`）：零外部依赖 HTTP/WebSocket 本地 Trace Explorer，提供 Waterfall 火焰图、Subagent 并发树、上下文膨胀曲线与多维费用归因。

## 环境要求

| 依赖 | 版本 |
| :--- | :--- |
| 操作系统 | Windows / macOS / Linux |
| Python | 3.12.x（可由 `uv` 自动管理） |
| [uv](https://docs.astral.sh/uv/) | ≥ 0.4 |

## 快速开始

```bash
git clone https://github.com/d111ll/WoW-Code.git && cd WoW-Code
uv sync
cp .env.example .env          # 填入 ANTHROPIC_API_KEY 或 OpenAI 兼容模型配置

# 启动常驻守护进程
uv run wow-core               # 可加 WOW_WEB_ENABLED=1 同时开启内嵌 Web 控制台

# 启动 TUI 交互前端（新终端）
uv run wow-tui

# 常用 CLI 命令
uv run wow ping               # 检查守护进程连通性
uv run wow web                # 启动本地 Web Trace Explorer (默认 http://127.0.0.1:7438)
uv run wow acp                # 启动 ACP stdio 桥接供 IDE 接入
uv run wow eval --compare     # 运行 24 题离线基准并输出 A/B 对比报告
uv run wow replay <run_id>    # 基于历史 Trace 确定性回放指定 Run
```

## 开发与测试

```bash
uv run python -m ruff check src tests scripts
uv run python -m mypy src
uv run python scripts/gen_protocol_doc.py --check
uv run python -m pytest tests/unit -v
uv run python -m pytest tests/integration -v
```

## 文档

- **[CLAUDE.md](./CLAUDE.md)** — 架构约束、开发命令与代码规范
- **[WIRE_PROTOCOL.md](./WIRE_PROTOCOL.md)** — 由 Pydantic 模型自动生成的 IPC 协议文档
- **[RUNBOOK.md](./RUNBOOK.md)** — 配置项说明、运维与故障排查
