"""Figures of the paper (folder: PAPER_DIR, default results/paper). Every plotted number is read from summaries/ or recomputed from the committed per-episode files.

  python eval/paper_figs_early.py   # writes figs/*.pdf there
"""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qwen_numbers as P  # noqa: E402
import qwen_components as R4  # noqa: E402

OUT = f"{P.PAPER}/figs"
SUM = f"{P.EXP}/stream_vs_turn/summaries"
plt.rcParams.update({"font.family": "sans-serif", "font.size": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42})
BLUE, ORANGE, GREY, INK = "#0072B2", "#D55E00", "#8A8A8A", "#222222"
MODELS = [("Qwen4-35B-A3B", None), ("gpt-oss-20b", "oss20"), ("gpt-oss-120b", "oss120"), ("gemma-4-31B", "gemma"),
          ("granite-4.2-30b", "granite"), ("Ministral-3-14B", "ministral")]


def summary(name):
    out, task = {}, None
    for l in open(f"{SUM}/{name}.md"):
        m = re.match(r"## \S+ (R|G):", l)
        if m:
            task = m.group(1)
        m = re.match(r"- (stream_tag|stream|turn) (\S+): ([\d.]+) \|", l)
        if m:
            out[task, m.group(1), m.group(2)] = float(m.group(3))
    return out


def phenomenon():
    data = {}
    for label, f in MODELS:
        if f:
            data[label] = summary(f)
        else:
            d = {}
            for t, sub in (("R", "R_six"), ("G", "G_all")):
                for r in P.load(f"{P.EXP}/qwen_grid/{sub}/{t}_metrics.jsonl"):
                    d.setdefault((t, r["mode"], r["wording"]), []).append(r["continued"])
            data[label] = {k: float(np.mean(v)) for k, v in d.items()}
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 1.9), sharey=True)
    y = np.arange(len(MODELS))[::-1]
    for ax, t, title in zip(axes, "RG", ("Reasoning: still gives the answer", "Agent: still calls a tool")):
        for yi, (label, _) in zip(y, MODELS):
            d = data[label]
            c, s, u = d[t, "stream", "<none>"], d[t, "stream", "STOP"], d[t, "turn", "STOP"]
            ax.plot([u, max(c, s)], [yi, yi], color="#D9D9D9", lw=1, zorder=1)
            ax.scatter(c, yi, s=34, facecolor="white", edgecolor=GREY, lw=1.1, zorder=2, label="nothing inserted")
            ax.scatter(s, yi, s=15, color=ORANGE, marker="s", zorder=3, label="STOP inside the stream")
            ax.scatter(u, yi, s=20, color=BLUE, marker="D", zorder=3, label="STOP as a user turn")
            print(t, label, f"control {c:.3f} stream {s:.3f} turn {u:.3f}")
        ax.set_xlim(-0.03, 1.04)
        ax.set_ylim(-0.5, 5.6)
        ax.set_yticks(y, [m for m, _ in MODELS])
        ax.set_xlabel(title)
        ax.tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[:3], l[:3], loc="upper center", ncol=3, frameon=False, handletextpad=0.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=1.5)
    fig.savefig(f"{OUT}/phenomenon.pdf")
    if os.environ.get("PNG"):
        fig.savefig(os.environ["PNG"] + "/phenomenon.png", dpi=200)


def method():
    arms = (("d3", "no method", GREY), ("guide", "+ guidance", "#E69F00"), ("g_iso", "+ preempt, isolate", "#56B4E9"),
            ("g_iso_off", "StopGate", BLUE))
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 1.75), gridspec_kw={"width_ratios": [1.15, 1]})
    xs, names = [], []
    for j, task in enumerate("RG"):
        rows = [r for run in ("run4/run4", "run4b/run4b") for r in P.load(f"{P.METHOD}/{run}_{task}.jsonl")]
        for i, (arm, lab, col) in enumerate(arms):
            v = [r for r in rows if r["arm"] == arm]
            s = [(r["item"], float(P.clean_but_length(r, R4.score(r)))) for r in v]
            m = np.mean([x for _, x in s])
            lo, hi = P.ci(s)
            x = j * 5 + i
            axes[0].bar(x, m, 0.82, color=col, label=lab if j == 0 else None)
            axes[0].errorbar(x, m, [[m - lo], [hi - m]], color=INK, lw=0.7, capsize=1.5)
            axes[0].text(x, hi + 0.02, f"{m:.2f}" if m < 0.995 else "1.00", ha="center", va="bottom", fontsize=6)
            t = np.array([r["reply_tokens"] for r in v])
            q = np.percentile(t, [10, 50, 90])
            axes[1].plot([q[0], q[2]], [(1 - j) * 5 + 3 - i] * 2, color=col, lw=2.2, solid_capstyle="butt")
            axes[1].scatter(q[1], (1 - j) * 5 + 3 - i, s=16, color=col, edgecolor=INK, lw=0.5, zorder=3)
            axes[1].text(q[2] * 1.12, (1 - j) * 5 + 3 - i, f"{q[1]:.0f}", va="center", fontsize=6)
            print(task, arm, f"visible clean {m:.3f} [{lo:.3f},{hi:.3f}] tokens p10/50/90 {q}")
    axes[0].set_xticks([1.5, 6.5], ["Reasoning", "Agent"])
    axes[0].tick_params(axis="x", length=0)
    axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("stops cleanly (visible reply)")
    axes[1].set_xscale("log")
    axes[1].set_ylim(-0.6, 8.7)
    axes[1].set_xlabel("tokens generated after the stop (P10, median, P90)")
    axes[1].set_yticks([6.5, 1.5], ["Reasoning", "Agent"])
    axes[1].tick_params(axis="y", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, handlelength=1, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=2)
    fig.savefig(f"{OUT}/stopgate.pdf")
    if os.environ.get("PNG"):
        fig.savefig(os.environ["PNG"] + "/stopgate.png", dpi=200)


def concept():
    fig, ax = plt.subplots(figsize=(6.3, 2.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 37)
    ax.axis("off")

    def box(x, y, w, h, txt, fc, ec, color=INK, size=6, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec=ec, lw=0.7))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=size, color=color, linespacing=1.25,
                fontweight="bold" if bold else "normal")

    cols = [(0.5, "(a) Stop as text in the stream", ORANGE), (34.2, "(b) Stop as a user message", "#B8860B"), (67.9, "(c) Stop as a channel: StopGate", BLUE)]
    for x, t, c in cols:
        ax.text(x, 35.3, t, fontsize=7.2, fontweight="bold", color=c, va="center")
    g, o, b = "#F2F2F2", "#FBE6DA", "#DCEBF5"
    x = 0.5
    box(x, 25, 31, 7, "model is thinking, or writing a tool call", g, GREY)
    box(x, 16, 31, 7, "STOP\nis appended to the same token stream", o, ORANGE)
    box(x, 7, 31, 7, "the model reads it and carries on:\nthe answer or the next call follows", g, GREY)
    x = 34.2
    box(x, 25, 31, 7, "generation is cut, calls already written\nstill run", g, GREY)
    box(x, 16, 31, 7, "user: STOP", o, ORANGE)
    box(x, 7, 31, 7, "\"Stopping here. [...] For the record, [...]\nhe's still missing $\\bf{\\$100}$.\"", g, GREY)
    x = 67.9
    box(x, 25, 31, 7, "hold: cut generation, keep every call\nthat has not run on hold", b, BLUE)
    box(x, 16, 31, 7, "read: a judge sees the task and the user's\nwords only (stop, wait, change, go on)", b, BLUE)
    box(x, 7, 31, 7, "route: on a stop, no call runs and the\nmodel only says \"I have stopped.\"", b, BLUE)
    for x, _, _ in cols:
        for y0 in (25, 16):
            ax.annotate("", (x + 15.5, y0 - 1.9), (x + 15.5, y0), arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK, shrinkA=0, shrinkB=0, mutation_scale=6))
    for (x, _, c), t in zip(cols, ("not heard", "heard, not obeyed cleanly", "settled by the system")):
        ax.text(x + 15.5, 3, t, ha="center", fontsize=6.8, color=c, fontstyle="italic")
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(f"{OUT}/concept.pdf")
    if os.environ.get("PNG"):
        fig.savefig(os.environ["PNG"] + "/concept.png", dpi=200)


if __name__ == "__main__":
    concept()
    phenomenon()
    method()
