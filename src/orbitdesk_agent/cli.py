"""Command-line interface.

    python -m orbitdesk_agent ask "Can a Viewer create an API credential?"
    python -m orbitdesk_agent samples --save
    python -m orbitdesk_agent models
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Any

def _silence_langgraph_notice() -> None:
    """Hide LangGraph's pending-deprecation notice about a default it plans to
    change. Nothing here relies on that default, and the notice is otherwise the
    first thing printed on every run.

    The import order matters: `langchain_core` re-registers its own warning
    filters when it loads, which overrides anything set earlier. So it has to be
    imported *first*, and the filter registered after it.

    This lives in the CLI, not the library — suppressing warnings on someone
    else's behalf is an application decision.
    """
    try:
        import langchain_core._api.deprecation  # noqa: F401
    except ImportError:  # pragma: no cover - langgraph always ships it
        return
    warnings.filterwarnings("ignore", category=PendingDeprecationWarning)


_silence_langgraph_notice()

from .config import OUTPUT_DIR, SAMPLE_QUESTIONS_PATH
from .render import render


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s  %(name)-20s  %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stderr,
    )


def _build_agent(args: argparse.Namespace):
    from .graph import SupportAgent

    if args.stub:
        from .runtime import StubRuntime

        return SupportAgent(runtime=StubRuntime(scripted_response='{"answer": "stub", "sources": []}'))

    if args.offline:
        # Proves the "runs with network disabled" requirement without unplugging
        # anything: the hub client will refuse to make a request at all.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

    t0 = time.perf_counter()
    agent = SupportAgent(fast=args.fast, device=args.device)
    print(
        f"Agent ready in {(time.perf_counter() - t0):.1f}s on device "
        f"'{agent.runtime.describe()['device']}'",
        file=sys.stderr,
    )
    return agent


def _emit(result: dict[str, Any], args: argparse.Namespace) -> None:
    if args.json:
        print(json.dumps(result["response"], indent=2))
    elif args.full_json:
        print(json.dumps(result, indent=2, default=str))
    else:
        print(render(result, color=sys.stdout.isatty()))
        print("Structured response:")
        print(json.dumps(result["response"], indent=2))


def cmd_ask(args: argparse.Namespace) -> int:
    agent = _build_agent(args)
    result = agent.answer(args.question)
    _emit(result, args)
    return 0


def cmd_samples(args: argparse.Namespace) -> int:
    payload = json.loads(SAMPLE_QUESTIONS_PATH.read_text(encoding="utf-8"))
    questions = payload["questions"]
    if args.only:
        wanted = set(args.only)
        questions = [q for q in questions if q["question_id"] in wanted]

    agent = _build_agent(args)
    results = []
    for item in questions:
        result = agent.answer(item["question"], item["question_id"])
        results.append(result)
        if not (args.json or args.full_json):
            print(render(result, color=sys.stdout.isatty()))

    if args.json or args.full_json:
        print(json.dumps(results if args.full_json else [r["response"] for r in results], indent=2, default=str))

    if args.save:
        target = Path(args.save) if isinstance(args.save, str) else OUTPUT_DIR / "sample_runs.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
        print(f"\nSaved {len(results)} runs to {target}", file=sys.stderr)

        summary = target.parent / "sample_runs.md"
        summary.write_text(_markdown_summary(results), encoding="utf-8")
        print(f"Saved readable transcript to {summary}", file=sys.stderr)
    return 0


def _markdown_summary(results: list[dict[str, Any]]) -> str:
    lines = ["# Sample runs", ""]
    lines.append("| ID | Route | Path | Revisions | Latency | Confidence |")
    lines.append("|---|---|---|---|---|---|")
    for r in results:
        resp = r["response"]
        lines.append(
            f"| {r['question_id']} | `{resp['classification']}` | "
            f"{' → '.join(r['trace']['path'])} | {r['trace']['revisions']} | "
            f"{r['metrics']['latency_ms']:.0f} ms | {resp['confidence']:.2f} |"
        )
    lines.append("")
    for r in results:
        resp = r["response"]
        lines += [
            f"## {r['question_id']} — `{resp['classification']}`",
            "",
            f"**Question:** {r['question']}",
            "",
            "**Answer:**",
            "",
            "```",
            resp["answer"],
            "```",
            "",
            "**Sources:** " + (", ".join(s["source_id"] for s in resp["sources"]) or "—"),
            "",
            f"**Graph path:** `{' → '.join(r['trace']['path'])}`",
            "",
        ]
        if resp.get("warnings"):
            lines += ["**Warnings:**", ""] + [f"- {w}" for w in resp["warnings"]] + [""]
        if r.get("verification"):
            v = r["verification"]
            lines += [
                f"**Verification:** {'passed' if v['passed'] else 'FAILED'} "
                f"(grounding {v['grounding_score']:.2f}, unsupported {v['unsupported_ratio']:.0%})",
                "",
            ]
            if v["failures"]:
                lines += [f"- {f}" for f in v["failures"]] + [""]
        lines += ["---", ""]
    return "\n".join(lines)


def cmd_demo(args: argparse.Namespace) -> int:
    """Run the required demonstration cases and check each took its expected path."""
    from .config import REPO_ROOT

    cases = json.loads((REPO_ROOT / "demo_cases.json").read_text(encoding="utf-8"))["cases"]
    if args.only:
        wanted = set(args.only)
        cases = [c for c in cases if c["case_id"] in wanted or c["question_id"] in wanted]

    agent = _build_agent(args)
    results, rows = [], []
    for case in cases:
        print(f"\n\033[1m{case['case_id']} — {case['requirement']}\033[0m", file=sys.stderr)
        result = agent.answer(case["question"], case["question_id"])
        result["demo"] = case
        results.append(result)

        actual_path = " → ".join(result["trace"]["path"])
        route_ok = result["response"]["classification"] == case["expected_route"]
        path_ok = actual_path == case["expected_path"]
        rows.append((case, result, route_ok, path_ok))

        if not (args.json or args.full_json):
            print(render(result, color=sys.stdout.isatty()))

    print("\n" + "=" * 96)
    print(f"{'CASE':<7} {'REQUIREMENT':<48} {'ROUTE':<8} {'PATH':<6} LATENCY")
    print("-" * 96)
    failures = 0
    for case, result, route_ok, path_ok in rows:
        failures += (not route_ok) + (not path_ok)
        print(
            f"{case['case_id']:<7} {case['requirement'][:47]:<48} "
            f"{'ok' if route_ok else 'MISS':<8} {'ok' if path_ok else 'MISS':<6} "
            f"{result['metrics']['latency_ms']:>7.0f} ms"
        )
        if not route_ok:
            print(f"        expected route {case['expected_route']}, got {result['response']['classification']}")
        if not path_ok:
            print(f"        expected path  {case['expected_path']}")
            print(f"        actual path    {' → '.join(result['trace']['path'])}")
    print("=" * 96)
    print(f"{len(rows)} cases, {failures} deviation(s) from the expected route/path.")

    if args.save:
        target = OUTPUT_DIR / "demo_runs.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(results, indent=2, default=str) + "\n", encoding="utf-8")
        (OUTPUT_DIR / "demo_runs.md").write_text(_markdown_summary(results), encoding="utf-8")
        print(f"Saved to {target} and {OUTPUT_DIR / 'demo_runs.md'}", file=sys.stderr)

    # Routes are checked here, but only as a report: generation is sampled, so a
    # non-zero exit would make this command flaky. The authoritative,
    # non-flaky routing assertions live in tests/test_routing.py.
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    """Serve the demo chat UI on localhost."""
    from .server import check_port_free, serve

    # Before loading 3 GB of models, not after.
    check_port_free(args.host, args.port)
    agent = _build_agent(args)
    serve(agent=agent, host=args.host, port=args.port, open_browser=not args.no_browser)
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    """Report pinned models, resolved revisions and measured load times."""
    from .config import all_model_pins
    from .runtime import build_local_runtime

    print("Pinned models\n")
    for pin in all_model_pins():
        print(f"  {pin.repo_id}")
        print(f"    revision : {pin.revision}")
        print(f"    role     : {pin.note}\n")

    if args.load:
        runtime = build_local_runtime(fast=args.fast, device=args.device)
        print(f"Loading on device '{runtime.device}' …\n")
        t0 = time.perf_counter()
        runtime.embed(["warm up"])
        print(f"  embedder  {runtime.load_times_ms.get('embedder', 0):7.0f} ms")
        runtime.rerank("warm up", ["warm up"])
        print(f"  reranker  {runtime.load_times_ms.get('reranker', 0):7.0f} ms")
        t1 = time.perf_counter()
        out = runtime.generate("You are terse.", "Reply with the single word OK.", max_new_tokens=8)
        print(f"  generator {runtime.load_times_ms.get('generator', 0):7.0f} ms")
        print(f"\n  first generation (load + decode): {(time.perf_counter() - t1) * 1000:.0f} ms → {out!r}")
        print(f"  total warm-up: {(time.perf_counter() - t0):.1f} s")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="orbitdesk_agent", description="Local-first OrbitDesk support agent"
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="show the node-by-node execution log")
    parser.add_argument("--fast", action="store_true", help="use the 0.5B generator instead of 1.5B")
    parser.add_argument("--device", default=None, help="mps | cpu | cuda (default: auto-detect)")
    parser.add_argument("--offline", action="store_true", help="force HF_HUB_OFFLINE=1")
    parser.add_argument("--stub", action="store_true", help="run with the model-free stub runtime")
    parser.add_argument("--json", action="store_true", help="print only the schema-conformant response")
    parser.add_argument("--full-json", action="store_true", help="print the full run record including trace")

    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="answer one question")
    ask.add_argument("question")
    ask.set_defaults(func=cmd_ask)

    samples = sub.add_parser("samples", help="run the supplied sample questions")
    samples.add_argument("--only", nargs="*", help="restrict to specific question ids, e.g. Q-001 Q-005")
    samples.add_argument("--save", nargs="?", const=True, default=False, help="write results to outputs/")
    samples.set_defaults(func=cmd_samples)

    demo = sub.add_parser("demo", help="run the required demonstration cases and check their graph paths")
    demo.add_argument("--only", nargs="*", help="restrict to specific case ids, e.g. D-005")
    demo.add_argument("--save", action="store_true", help="write results to outputs/")
    demo.set_defaults(func=cmd_demo)

    serve = sub.add_parser("serve", help="run the demo chat web UI on localhost")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--no-browser", action="store_true", help="do not open a browser window")
    serve.set_defaults(func=cmd_serve)

    models = sub.add_parser("models", help="show pinned model names, revisions and load times")
    models.add_argument("--load", action="store_true", help="actually load them and measure")
    models.set_defaults(func=cmd_models)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    return args.func(args)
