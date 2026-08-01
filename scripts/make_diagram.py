"""Render the graph diagram to docs/graph.png.

Drawn with matplotlib rather than LangGraph's `draw_mermaid_png`, which posts the
graph to mermaid.ink — a network call, which this project is supposed to be able
to run without.

    python scripts/make_diagram.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib

matplotlib.use("Agg")

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from orbitdesk_agent.config import REPO_ROOT  # noqa: E402

INK = "#12161f"
MUTED = "#6b7280"
EDGE_PLAIN = "#94a3b8"

STYLES = {
    "terminal": ("#e2e8f0", "#94a3b8", INK),
    "model": ("#dbeafe", "#3b82f6", "#1e3a8a"),      # nodes that call a model
    "deterministic": ("#dcfce7", "#22c55e", "#14532d"),  # pure code
    "guard": ("#fef3c7", "#f59e0b", "#78350f"),      # verification / retry
    "fallback": ("#fee2e2", "#ef4444", "#7f1d1d"),   # safe failure / refusal
}

# name: (x, y, w, h, label, sublabel, style)
NODES = {
    "START":        (0.0, 9.40, 1.6, 0.50, "START", "", "terminal"),
    "triage":       (0.0, 8.30, 2.8, 0.85, "triage", "rules → zero-shot", "model"),
    "clarify":      (-4.1, 6.80, 2.7, 0.85, "clarify", "deterministic", "deterministic"),
    "retrieve":     (0.0, 6.80, 2.8, 0.85, "retrieve", "dense → rerank → policy", "model"),
    "refuse":       (4.1, 6.80, 2.7, 0.85, "refuse", "deterministic", "fallback"),
    "generate":     (0.0, 5.30, 2.8, 0.85, "generate", "local LLM", "model"),
    "revise":       (-4.1, 3.80, 2.7, 0.85, "revise", "max 1 retry", "guard"),
    "verify":       (0.0, 3.80, 2.8, 0.85, "verify", "6 checks", "guard"),
    "safe_failure": (4.1, 3.80, 2.7, 0.85, "safe_failure", "fallback", "fallback"),
    "finalize":     (0.0, 2.00, 2.8, 0.85, "finalize", "build envelope", "deterministic"),
    "END":          (0.0, 0.95, 1.6, 0.50, "END", "", "terminal"),
}

# (src, dst, label, style, rad, src_side, dst_side, label_offset)
# Sides are explicit rather than inferred: auto-routing sent three edges straight
# through other boxes.
EDGES = [
    ("START", "triage", "", "plain", 0.0, "B", "T", (0, 0)),
    ("triage", "retrieve", "answerable /\nrequires_escalation", "cond", 0.0, "B", "T", (0.95, 0)),
    ("triage", "clarify", "requires_\nclarification", "cond", 0.0, "L", "T", (-0.25, 0.15)),
    ("triage", "refuse", "out_of_scope", "cond", 0.0, "R", "T", (0.35, 0.2)),
    ("retrieve", "generate", "evidence found", "cond", 0.0, "B", "T", (0.72, 0)),
    ("retrieve", "safe_failure", "no evidence\nabove threshold", "cond", 0.0, "R", "T", (0.5, 0.15)),
    ("generate", "verify", "", "plain", 0.0, "B", "T", (0, 0)),
    ("verify", "revise", "failed &\nretries left", "cond", 0.32, "L", "R", (0, -0.42)),
    ("revise", "verify", "retry", "retry", 0.32, "R", "L", (0, 0.36)),
    ("verify", "safe_failure", "failed &\nbudget spent", "cond", 0.0, "R", "L", (-0.3, 0.45)),
    ("verify", "finalize", "passed", "cond", 0.0, "B", "T", (0.45, 0)),
    ("clarify", "finalize", "", "plain", 0.55, "L", "L", (0, 0)),
    ("refuse", "finalize", "", "plain", -0.55, "R", "R", (0, 0)),
    ("safe_failure", "finalize", "", "plain", 0.0, "B", "R", (0, 0)),
    ("finalize", "END", "", "plain", 0.0, "B", "T", (0, 0)),
]


def anchor(name: str, side: str) -> tuple[float, float]:
    x, y, w, h, *_ = NODES[name]
    return {
        "T": (x, y + h / 2),
        "B": (x, y - h / 2),
        "L": (x - w / 2, y),
        "R": (x + w / 2, y),
    }[side]


def main() -> int:
    fig, ax = plt.subplots(figsize=(13.5, 11.5))
    ax.set_xlim(-6.8, 6.8)
    ax.set_ylim(-0.2, 10.5)
    ax.axis("off")
    fig.patch.set_facecolor("white")

    ax.text(
        -6.7, 10.35, "OrbitDesk Support Agent — LangGraph workflow",
        fontsize=17, fontweight="bold", color=INK, va="top",
    )
    ax.text(
        -6.7, 9.98,
        "Shared typed state (AgentState) · 3 conditional edges · 1 bounded cycle · 2 fallback entry points",
        fontsize=10.5, color=MUTED, va="top",
    )

    for src, dst, label, kind, rad, s_side, d_side, (lx, ly) in EDGES:
        x1, y1 = anchor(src, s_side)
        x2, y2 = anchor(dst, d_side)
        dashed = kind == "cond"
        color = {"plain": EDGE_PLAIN, "cond": "#475569", "retry": "#f59e0b"}[kind]
        ax.add_patch(
            FancyArrowPatch(
                (x1, y1), (x2, y2),
                connectionstyle=f"arc3,rad={rad}",
                arrowstyle="-|>", mutation_scale=15,
                linewidth=1.9 if kind == "retry" else 1.5,
                linestyle=(0, (5, 3)) if dashed else "solid",
                color=color, zorder=1,
            )
        )
        if label:
            # Midpoint of an arc3 bezier sits at rad/2 perpendicular to the chord.
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if rad:
                mx += -(y2 - y1) * rad / 2
                my += (x2 - x1) * rad / 2
            ax.text(
                mx + lx, my + ly, label,
                fontsize=8.4, color=color, ha="center", va="center", linespacing=1.25,
                path_effects=[pe.withStroke(linewidth=4.5, foreground="white")], zorder=4,
            )

    for name, (x, y, w, h, label, sublabel, style) in NODES.items():
        face, edge, text_color = STYLES[style]
        ax.add_patch(
            FancyBboxPatch(
                (x - w / 2, y - h / 2), w, h,
                boxstyle="round,pad=0.03,rounding_size=0.14",
                facecolor=face, edgecolor=edge, linewidth=1.8, zorder=2,
            )
        )
        dy = 0.11 if sublabel else 0.0
        ax.text(x, y + dy, label, fontsize=11.5, fontweight="bold",
                color=text_color, ha="center", va="center", zorder=3)
        if sublabel:
            ax.text(x, y - 0.17, sublabel, fontsize=8.2, color=text_color,
                    alpha=0.85, ha="center", va="center", zorder=3)

    legend = [
        ("model", "calls a local Hugging Face model"),
        ("deterministic", "deterministic code only"),
        ("guard", "verification and bounded retry"),
        ("fallback", "safe refusal / safe failure"),
    ]
    for i, (style, text) in enumerate(legend):
        y = 1.95 - i * 0.42
        face, edge, _ = STYLES[style]
        ax.add_patch(
            FancyBboxPatch((-6.7, y - 0.13), 0.34, 0.26,
                           boxstyle="round,pad=0.02,rounding_size=0.06",
                           facecolor=face, edgecolor=edge, linewidth=1.4, zorder=3)
        )
        ax.text(-6.27, y, text, fontsize=8.8, color=INK, va="center", zorder=3)

    ax.text(
        -6.7, 0.05,
        "Loop protection: revision_count ≤ 1 · step_count ≤ 24 · LangGraph recursion_limit = 30",
        fontsize=8.8, color=MUTED, va="center",
    )

    out = REPO_ROOT / "docs" / "graph.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
