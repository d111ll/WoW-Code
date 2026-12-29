from __future__ import annotations

import argparse
import sys

from kama_claude.cli.commands.acp import cmd_acp
from kama_claude.cli.commands.chat import cmd_chat
from kama_claude.cli.commands.core import cmd_core_start, cmd_core_status, cmd_core_stop
from kama_claude.cli.commands.eval_cmd import cmd_eval, cmd_replay
from kama_claude.cli.commands.ping import cmd_ping
from kama_claude.cli.commands.run import cmd_run
from kama_claude.cli.commands.trace import cmd_trace
from kama_claude.cli.commands.version import cmd_version
from kama_claude.cli.commands.web import cmd_web
from kama_claude.core.config import get_config
from kama_claude.core.logging_setup import setup_logging


# CLI 主入口：解析命令行参数并分发到对应子命令
def main() -> None:
    parser = argparse.ArgumentParser(prog="kama", description="KamaClaude CLI")
    parser.add_argument("--version", action="store_true", help="Print version and exit")
    subparsers = parser.add_subparsers(dest="command")

    subparsers.add_parser("ping", help="Ping the core daemon")
    subparsers.add_parser("chat", help="Start a multi-turn chat session")

    run_parser = subparsers.add_parser("run", help="Run an agent task")
    run_parser.add_argument("--goal", required=True, help="Goal for the agent to accomplish")

    core_parser = subparsers.add_parser("core", help="Manage the core daemon")
    core_sub = core_parser.add_subparsers(dest="core_command")
    core_sub.add_parser("start", help="Start the daemon in the background")
    core_sub.add_parser("stop", help="Stop the running daemon")
    core_sub.add_parser("status", help="Show daemon status")

    trace_parser = subparsers.add_parser("trace", help="View system trace log")
    trace_parser.add_argument("run_id", nargs="?", default=None, help="Filter by run ID")
    trace_parser.add_argument("--layer", choices=["ipc", "event", "llm"], help="Filter by layer")
    trace_parser.add_argument("--direction", help="Filter by direction (e.g. CORE→LLM)")
    trace_parser.add_argument("--raw", action="store_true", help="Output raw NDJSON")
    trace_parser.add_argument("--follow", "-f", action="store_true", help="Follow new records")

    replay_parser = subparsers.add_parser(
        "replay", help="Deterministically replay a recorded run from daemon trace"
    )
    replay_parser.add_argument("run_id", nargs="?", default=None, help="Run ID or prefix")
    replay_parser.add_argument("--trace-file", default=None, help="Custom trace JSONL path")
    replay_parser.add_argument(
        "--strict", action="store_true", help="Fail if replayed steps/tools diverge from trace"
    )
    replay_parser.add_argument(
        "--mask-keep-recent", type=int, default=None, help="Override Observation Masking turns"
    )
    replay_parser.add_argument(
        "--mask-threshold", type=int, default=None, help="Override Observation Masking threshold"
    )
    replay_parser.add_argument("--json", action="store_true", dest="json_output", help="JSON out")

    eval_parser = subparsers.add_parser(
        "eval", help="Run built-in repository benchmark suite and A/B evaluation"
    )
    eval_parser.add_argument(
        "--mode", choices=["offline", "live"], default="offline", help="Execution mode"
    )
    eval_parser.add_argument(
        "--category",
        choices=["bugfix", "feature", "refactor", "multi_file"],
        default=None,
        help="Filter benchmark tasks by category",
    )
    eval_parser.add_argument("--limit", type=int, default=None, help="Max tasks to execute")
    eval_parser.add_argument(
        "--compare", action="store_true", help="Compare baseline vs Observation Masking variants"
    )
    eval_parser.add_argument("--output", default=None, help="Write report to file path")
    eval_parser.add_argument("--json", action="store_true", dest="json_output", help="JSON out")

    subparsers.add_parser(
        "acp", help="Run Agent Client Protocol (ACP) stdio bridge for IDEs (Zed/JetBrains/Neovim)"
    )

    web_parser = subparsers.add_parser(
        "web", help="Start local Web Trace Explorer & observability console"
    )
    web_parser.add_argument("--host", default=None, help="Bind host (default 127.0.0.1)")
    web_parser.add_argument("--port", type=int, default=None, help="Bind port (default 7438)")
    web_parser.add_argument("--trace-file", default=None, help="Custom trace JSONL path")
    web_parser.add_argument(
        "--read-only", action="store_true", help="Disable interactive prompt/cancel/approval APIs"
    )
    web_parser.add_argument(
        "--no-daemon", action="store_true", help="Run offline from trace file without daemon RPC"
    )

    args = parser.parse_args()

    if args.version:
        cmd_version()
        return

    config = get_config()
    setup_logging(config)

    if args.command == "ping":
        cmd_ping(config)
    elif args.command == "chat":
        cmd_chat(config)
    elif args.command == "run":
        cmd_run(args.goal, config)
    elif args.command == "core":
        if args.core_command == "start":
            cmd_core_start(config)
        elif args.core_command == "stop":
            cmd_core_stop(config)
        elif args.core_command == "status":
            cmd_core_status(config)
        else:
            core_parser.print_help()
            sys.exit(1)
    elif args.command == "trace":
        cmd_trace(
            args.run_id,
            config,
            layer=args.layer,
            direction=args.direction,
            raw=args.raw,
            follow=args.follow,
        )
    elif args.command == "replay":
        cmd_replay(
            args.run_id,
            config,
            trace_file=args.trace_file,
            strict=args.strict,
            mask_keep_recent=args.mask_keep_recent,
            mask_threshold=args.mask_threshold,
            json_output=args.json_output,
        )
    elif args.command == "eval":
        cmd_eval(
            config,
            mode=args.mode,
            category=args.category,
            limit=args.limit,
            compare=args.compare,
            output=args.output,
            json_output=args.json_output,
        )
    elif args.command == "acp":
        cmd_acp(config)
    elif args.command == "web":
        cmd_web(
            config,
            host=args.host,
            port=args.port,
            trace_file=args.trace_file,
            read_only=args.read_only,
            no_daemon=args.no_daemon,
        )
    else:
        parser.print_help()
        sys.exit(1)
