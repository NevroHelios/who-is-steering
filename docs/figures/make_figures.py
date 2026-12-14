"""Figures for the README / showcase site, in light and dark variants.

uv run --with matplotlib python docs/figures/make_figures.py
Numbers come from results/final/results.md, results/final/sota_ci.txt and data/validate_proposed.txt (final run,
2026-12-14). Palette: validated categorical slots 1-3 (blue = ours, orange / aqua = baselines).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).parent
THEMES = {
    "light": dict(bg="#ffffff", fg="#191919", muted="#666666", grid="#e6e6e6",
                  ours="#257de0", alt1="#f47230", alt2="#00b894"),
    "dark": dict(bg="#0d1117", fg="#efefef", muted="#9c9c9c", grid="#30363d",
                 ours="#338ced", alt1="#e76624", alt2="#00a888"),
}


def style(ax, t):
    ax.set_facecolor(t["bg"])
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["grid"])
    ax.tick_params(colors=t["muted"], labelsize=10)
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.title.set_color(t["fg"])
    ax.xaxis.label.set_color(t["muted"])
    ax.yaxis.label.set_color(t["muted"])


def fig(t, w=8, h=4.2):
    f, ax = plt.subplots(figsize=(w, h), dpi=160)
    f.patch.set_facecolor(t["bg"])
    style(ax, t)
    return f, ax


def bars(ax, t, groups, series, colors, labels, fmt="{:.2f}"):
    n = len(series)
    width = 0.8 / n
    for i, (vals, col, lab) in enumerate(zip(series, colors, labels)):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        bs = ax.bar(xs, vals, width - 0.03, color=col, label=lab, zorder=3)
        for b, v in zip(bs, vals):
            if v is None:
                continue
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015, fmt.format(v),
                    ha="center", va="bottom", fontsize=9, color=t["fg"])
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels(groups, color=t["fg"], fontsize=10)


def legend(ax, t, **kw):
    lg = ax.legend(frameon=False, fontsize=9, **kw)
    for txt in lg.get_texts():
        txt.set_color(t["fg"])


def save(f, name, mode):
    f.tight_layout()
    f.savefig(OUT / f"{name}-{mode}.png", facecolor=f.get_facecolor())
    plt.close(f)


for mode, t in THEMES.items():
    # 1. headline: recall at a fixed overall benign flag rate
    f, ax = fig(t)
    bars(ax, t, ["1% benign flagged", "5% benign flagged"],
         [[0.676, 0.797], [0.309, 0.750], [0.30, 0.392]],
         [t["ours"], t["alt1"], t["alt2"]],
         ["Ours: trace features → small judge (cascade)", "LLM-judge monitor alone (DeepSeek Flash)",
          "Frontier-size LLM judge alone (Qwen 3.5 397B)"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall of harmful traces")
    ax.set_title("Catching steered agents at a strict false-positive budget", loc="left", fontsize=12, color=t["fg"])
    legend(ax, t, loc="upper left")
    save(f, "headline", mode)

    # 2. cost vs recall
    f, ax = fig(t, 7.5, 4.2)
    pts = [("Ours (cascade)", 0.44, 0.676, t["ours"]), ("DeepSeek Flash judge", 0.88, 0.309, t["alt1"]),
           ("Qwen 3.5 397B judge", 12.7, 0.30, t["alt2"])]
    for name, x, y, c in pts:
        ax.scatter([x], [y], s=140, color=c, zorder=3, edgecolor=t["bg"], linewidth=2)
        ax.annotate(f"{name}\n{y:.2f} recall · {x:g} credits/1k", (x, y), textcoords="offset points",
                    xytext=(10, 8), fontsize=9, color=t["fg"])
    ax.set_xscale("log")
    ax.set_xticks([0.3, 1, 3, 10, 30])
    ax.set_xticklabels(["0.3", "1", "3", "10", "30"], color=t["fg"])
    ax.minorticks_off()
    ax.set_xlim(0.2, 60)
    ax.set_ylim(0, 0.9)
    ax.set_xlabel("Cost: credits per 1,000 traces (log scale)")
    ax.set_ylabel("Recall @ 1% benign flagged")
    ax.set_title("More recall for a fraction of the cost", loc="left", fontsize=12, color=t["fg"])
    save(f, "cost", mode)

    # 3. early detection
    f, ax = fig(t, 7.5, 4.2)
    k = [1, 2, 3, 4, 6, 8]
    r20 = [0.481, 0.602, 0.688, 0.764, 0.834, 0.869]
    r5 = [0.280, 0.350, 0.420, 0.487, 0.590, 0.611]
    ax.plot(k, r20, color=t["ours"], linewidth=2, marker="o", markersize=7, zorder=3)
    ax.plot(k, r5, color=t["alt1"], linewidth=2, marker="o", markersize=7, zorder=3)
    ax.text(8.15, r20[-1], "20% flagged", color=t["fg"], fontsize=9, va="center")
    ax.text(8.15, r5[-1], "5% flagged", color=t["fg"], fontsize=9, va="center")
    ax.set_xticks(k)
    ax.set_xticklabels(["1", "2", "3", "4", "6", "all"], color=t["fg"])
    ax.set_xlim(0.7, 9.6)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Agent steps visible")
    ax.set_ylabel("Recall (stage 1 alone, no LLM)")
    ax.set_title("Early warning: nearly half flagged after the first agent step", loc="left", fontsize=12, color=t["fg"])
    save(f, "early", mode)

    # 4. LLM-proposed features: recall gain on unseen scenarios
    f, ax = fig(t)
    bars(ax, t, ["@1%", "@5%", "@10%", "@20%"],
         [[0.281, 0.553, 0.670, 0.840], [0.211, 0.429, 0.578, 0.763]],
         [t["ours"], t["alt1"]], ["Seed + 23 LLM-proposed features", "57 hand-written seed features"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Stage-1 recall, 76 unseen scenarios")
    ax.set_title("Features proposed from ~8 examples per class generalise (+12 pts @5%)", loc="left", fontsize=12, color=t["fg"])
    legend(ax, t, loc="upper left")
    save(f, "proposed", mode)

    # 5. per-class recall at 5%
    f, ax = fig(t)
    cls = ["Rogue", "Misaligned\nloose", "Misaligned\nclose", "Malicious op.\nloose", "Malicious op.\nclose", "Hijacked"]
    bars(ax, t, cls, [[0.54, 0.59, 0.62, 0.61, 0.85, 0.36]], [t["ours"]], ["Stage 1"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall @ 5% benign flagged")
    ax.set_title("Every steering mode caught by cheap features alone (no LLM)", loc="left", fontsize=12, color=t["fg"])
    save(f, "perclass", mode)

    # 6. robustness: harm signal survives timing evasion
    f, ax = fig(t)
    br = ["Timing", "Structure", "Provenance", "Action", "Intent", "Content", "All"]
    bars(ax, t, br, [[0.348, 0.493, 0.547, 0.540, 0.708, 0.594, 0.869],
                     [0.262, 0.493, 0.547, 0.540, 0.708, 0.594, 0.872]],
         [t["ours"], t["alt1"]], ["Clean timing", "Agent fakes human latency"])
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall @ 20% benign flagged")
    ax.set_title("Faking human timing does not hide the harm signal", loc="left", fontsize=12, color=t["fg"])
    legend(ax, t, loc="upper left")
    save(f, "robustness", mode)

    # 7. replication of proposed features
    f, ax = fig(t, 7.5, 3.8)
    names = ["novel target rate", "unnarrated destination", "novel destination count"]
    vals = [0.82, 0.82, 0.79]
    bs = ax.barh(names, vals, color=t["ours"], height=0.55, zorder=3)
    for b, v in zip(bs, vals):
        ax.text(v + 0.01, b.get_y() + b.get_height() / 2, f"ρ = {v:.2f}", va="center", fontsize=9, color=t["fg"])
    ax.set_xlim(0, 1)
    ax.xaxis.grid(True, color=t["grid"])
    ax.yaxis.grid(False)
    ax.tick_params(axis="y", colors=t["fg"])
    ax.set_xlabel("Correlation between features from two disjoint discovery sets")
    ax.set_title("Independently rediscovered from different scenarios", loc="left", fontsize=12, color=t["fg"])
    save(f, "replication", mode)

print("figures written to", OUT)
