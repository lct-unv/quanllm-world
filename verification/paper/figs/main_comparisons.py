"""Rebuild the seven main-text comparison figures from published and archived results."""
import json
from pathlib import Path
from statistics import mean

import numpy as np

from fig3456_data import BLUE, GRAY, GRID, INK, PALE, ROOT, plt, style

OUT = ROOT / "paper/submission_nc"
BASE = "#88572B"


OURS = "QuanLLM-V3-Carbon-14B (Ours)"


def read(name):
    return json.loads((ROOT / "outputs/rollout_eval" / f"{name}.json").read_text())


def panels(left, right, height=2.85):
    fig, axes = plt.subplots(1, 2, figsize=(8.4, height), layout="constrained")
    for ax, letter, title in zip(axes, "ab", (left, right)):
        style(ax)
        ax.set_title(f"({letter}) {title}", pad=10)
    return fig, axes


def save(fig, name):
    fig.savefig(OUT / name, facecolor="white", bbox_inches="tight", pad_inches=.08)
    if name == "figure_1.pdf":
        fig.savefig(OUT / "figure_1.png", dpi=220, facecolor="white", bbox_inches="tight", pad_inches=.08)
    if name == "figure_public_model_comparison.pdf":
        fig.savefig(ROOT / "paper/figures/fig2_carbon_archive.png", dpi=220, facecolor="white", bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def paired(ax, labels, reference, method, names, xlabel, limit, fmt, *, accent=BLUE, comparison=" / ", reference_color=GRAY):
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, np.minimum(reference, method), np.maximum(reference, method),
              color=PALE, lw=1.15)
    ax.scatter(reference, y, facecolors="white", edgecolors=reference_color, s=33, linewidths=1, zorder=3,
               label=names[0])
    ax.scatter(method, y, facecolors="white", edgecolors=accent, marker="D",
               s=22, linewidths=1, zorder=4, label=names[1])
    for x0, x1, h in zip(reference, method, y):
        ax.annotate(f"{fmt(x0)}{comparison}{fmt(x1)}", (max(x0, x1), h), xytext=(7, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.set(yticks=y, yticklabels=labels, xlim=limit, xlabel=xlabel,
           ylim=(-.55, len(labels) - .45))
    ax.grid(axis="x", color=GRID, linewidth=.55)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles[::-1], labels[::-1], loc="upper center", bbox_to_anchor=(.5, -.21),
              frameon=False, ncol=2, fontsize=9, handletextpad=.25, columnspacing=.8)


def budget(ax, curves, ylabel):
    for label, values, color, linestyle, marker in curves:
        ax.plot(range(1, 1 + len(values)), values, color=color, ls=linestyle, marker=marker, markerfacecolor="white",
                ms=4, lw=1.1, label=label)
    ax.set(xlabel="Full-suite runs per problem", ylabel=ylabel, xticks=range(1, 9))
    ax.grid(axis="y", color=GRID, linewidth=.55)


archive = read("public_archive_verification_comparison")["generators"]
deepseek = archive["DSCoder-6.7b-Ins"]["policies"]
codestral = archive["Codestral-Latest"]["policies"]


models = {"4B": read("public_archive_verification_comparison_carbon4b")["generators"],
          "8B": read("public_archive_verification_comparison_carbon8b")["generators"]}
pool_names = {"A": "DSCoder-6.7b-Ins", "B": "Codestral-Latest"}


def carbon_curve(size, pool):
    key = f"carbon{size.lower()}"
    policies = models[size][pool_names[pool]]["policies"] if size in models else archive[pool_names[pool]]["policies"]
    return policies[key if size in models else "surrogate"]["verified_count_by_budget"]


public = json.loads(Path(__file__).with_name("public_large_model_grades.json").read_text())
closed = json.loads(Path(__file__).with_name("public_closed_model_grades.json").read_text())
assert closed["revision"] == public["revision"]
assert closed["target_ids"] == public["target_ids"]
public["models"].update(closed["models"])
matched = read("public_leaderboard_matched_metrics")
assert public["revision"] == matched["revision"]
public_ids = set(public["target_ids"])
public_names = {
    'OpenCodeReasoning-Nemotron-1.1-32B': 'OpenCodeReasoning 1.1 32B',
    'Qwen2-Ins-72B': 'Qwen2 72B',
    'Qwen2.5-Ins-32B': 'Qwen2.5 32B',
    'OpenReasoning-Nemotron-32B': 'OpenReasoning-Nemotron 32B',
    'DeepSeek-R1-Preview': 'DeepSeek-R1-Preview',
    "EXAONE-4.0-32B": "EXAONE 4.0 32B",
    "LLama3.3-70b-Ins": "Llama 3.3 70B",
    "Qwen2.5-Ins-72B": "Qwen2.5 72B",
    "Qwen3-235B-A22B": "Qwen3-235B-A22B",
    "Llama-3_1-Nemotron-Ultra-253B-v1": "Nemotron Ultra 253B",
    "DeepSeek-R1-0528": "DeepSeek-R1-0528",
    "DeepSeek-V3": "DeepSeek-V3",
    "GPT-4-Turbo-2024-04-09": "GPT-4 Turbo (Apr 2024)",
    "GPT-4O-2024-08-06": "GPT-4o (Aug 2024)",
    "GPT-4O-mini-2024-07-18": "GPT-4o mini (Jul 2024)",
    "Claude-3.5-Sonnet-20241022": "Claude 3.5 Sonnet (Oct 2024)",
    "Claude-3.7-Sonnet": "Claude 3.7 Sonnet",
    "Claude-Sonnet-4": "Claude Sonnet 4",
    "Gemini-Pro-1.5-002": "Gemini 1.5 Pro 002",
    "Gemini-Flash-1.5-002": "Gemini 1.5 Flash 002",
    "Gemini-2.5-Pro-06-05": "Gemini 2.5 Pro (Jun 2025)",
}
large_curves = {}
for key, label in public_names.items():
    grades = public["models"].get(key, {}).get("grades", {})
    if set(grades) != public_ids:
        continue
    max_budget = min(map(len, grades.values()))
    large_curves[label] = [sum(any(row[:k]) for row in grades.values())
                           for k in range(1, max_budget + 1)]
for key, label in [("Mistral-Large", "Mistral Large"),
                   ("Qwen2.5-Coder-Ins-32B", "Qwen2.5-Coder 32B"),
                   ("DSCoder-33b-Ins", "DeepSeek-Coder 33B")]:
    result = matched["models"][key]
    assert result["matched_tasks"] == len(public_ids)
    large_curves[label] = result["verified_count_by_budget"]

ours_curves = {
    f"Carbon-{size} (Ours), {pool}": carbon_curve(size, pool)
    for size in ("4B", "8B", "14B") for pool in ("A", "B")
}
thresholds = (85, 90, 95, 100)
complete_pools = {name: curve for name, curve in large_curves.items() if len(curve) == 8}


def threshold_budgets(curve):
    return [
        next(i for i, count in enumerate(curve, 1) if 100 * count >= target * curve[-1])
        for target in thresholds
    ]


groups = ("coder7b", "base14b")
reports = read("structured_summary")
metrics = ("public_accuracy", "suite_accuracy")
labels = [f"{pool} / {title}" for pool in ("7B", "14B")
          for title in ("public tests", "full suite")]
accuracy = [[100 * reports[g][judge][metric] for g in groups for metric in metrics]
            for judge in ("base14b", "surrogate")]


def plot_paired_accuracy_gains(ax):
    differences = np.subtract(accuracy[1], accuracy[0])
    intervals = [(5.62, 11.63), (-1.56, 3.61), (3.49, 10.05), (3.90, 12.79)]
    y = np.arange(len(labels))[::-1]
    for position, value, (lo, hi) in zip(y, differences, intervals):
        ax.hlines(position, lo, hi, color=BLUE, linewidth=1.2)
        ax.scatter(value, position, edgecolors=BLUE, facecolors="white",
                   marker="D", s=25, zorder=3)
        ax.annotate(f"{value:+.1f}", (hi, position), xytext=(5, 0),
                    textcoords="offset points", va="center", fontsize=9)
    ax.axvline(0, color=GRAY, linestyle=":", linewidth=.8)
    ax.set(yticks=y, yticklabels=labels, ylim=(-.55, 3.55), xlim=(-3, 16),
           xlabel=f"{OURS} minus untuned (pp)")
    ax.grid(axis="x", color=GRID, linewidth=.55)


fig, (ax, bx) = panels("Execution supervision improves prediction",
                       "Learned ranking finds passing programs earlier", height=3.5)
plot_paired_accuracy_gains(ax)
budget(bx, [
    ("Archive order", deepseek["published_order"]["verified_count_by_budget"], GRAY, "--", "o"),
    ("Carbon-4B (Ours)", carbon_curve("4B", "A"), BLUE, "-", "D"),
], "Verified problems out of 85")
bx.set(ylim=(20.8, 34), xlim=(.75, 8.25))
bx.axhline(30, color=GRID, ls=":")
bx.text(7.95, 30.5, "Eight-candidate ceiling: 30", ha="right", fontsize=8)
bx.plot([1, 3], [27, 27], color=BLUE, ls=":")
bx.text(1.1, 33.15, "One run: 22 to 27 verified", color=BLUE,
        fontsize=10, fontweight="bold")
bx.text(1.1, 31.95, "To verify 27: 3 runs to 1", color=BLUE, fontsize=9)
bx.legend(reverse=True, loc="upper center", bbox_to_anchor=(.5, -.22), ncol=1, frameon=False,
          fontsize=9, handlelength=2)
save(fig, "figure_1.pdf")

fig, (ax, bx) = panels("Budget across four recovery targets",
                       "First-candidate yield on fixed pools", height=6.8)
grid_rows = [*ours_curves.items(), *sorted(complete_pools.items(),
                                          key=lambda row: threshold_budgets(row[1]))]
grid = np.array([threshold_budgets(curve) for _, curve in grid_rows])
colors = plt.get_cmap("Blues_r")
ax.imshow(grid, aspect="auto", cmap=colors, vmin=0, vmax=8)
for i, (name, _) in enumerate(grid_rows):
    for j, value in enumerate(grid[i]):
        ax.text(j, i, str(value), ha="center", va="center", fontsize=9,
                color="white" if value <= 3 else INK,
                fontweight="bold" if name in ours_curves else "normal")
ax.set(xticks=range(len(thresholds)), xticklabels=[f"{x}%" for x in thresholds],
       yticks=range(len(grid_rows)), yticklabels=[name for name, _ in grid_rows],
       xlabel="Target share of eight-candidate yield")
for label in ax.get_yticklabels()[:len(ours_curves)]:
    label.set_color(BLUE)
    label.set_fontweight("bold")
archive_labels = [f"Pool {pool} / Carbon-{size}" for size in ("4B", "8B", "14B") for pool in ("A", "B")]
reference = [deepseek["published_order"]["verified_count_by_budget"][0],
             codestral["published_order"]["verified_count_by_budget"][0]] * 3
paired(bx, archive_labels, reference, [curve[0] for curve in ours_curves.values()],
       ("Archive order", "Carbon (Ours)"), "Verified problems out of 85",
       (20, 38), lambda count: f"{count:.0f}")
save(fig, "figure_public_model_comparison.pdf")

ties = read("public_suite_tiebreaks")
timing = read("score_timing_surrogate")
pool_labels = ["7B candidate pool", "14B candidate pool"]
fig, axes = panels(*pool_labels)
for ax, group in zip(axes, groups):
    data = ties[group]["budgets"]
    series = [(label, [100 * data[str(k)][key]["verified_rate"] for k in range(1, 9)],
               color, style, marker) for label, key, color, style, marker in [
                   ("Generator likelihood", "generator", GRAY, "-.", "^"),
                   ("Untuned judge", "base", BASE, "--", "s"),
                   (OURS, "surrogate", BLUE, "-", "D")]]
    budget(ax, series, "Verified problems (%)")
    ax.plot(range(1, 9), series[1][1], color=BASE, ls="none", marker="s",
            markerfacecolor="none", ms=6)
    ax.legend(reverse=True, frameon=False, fontsize=8, loc="lower right")
save(fig, "figure_4.pdf")

strata = [ties[group]["public_test_strata"]["multiple_public_pass"] for group in groups]
fig, (ax, bx) = panels("Verification yield on public-test ties",
                       "Value of ranking tied candidates")
paired(ax, [f"{name} (n={item['problems']})" for name, item in zip(pool_labels, strata)],
       [100 * item["uniform_ties_rate"] for item in strata],
       [100 * item["methods"]["surrogate"]["verified_rate"] for item in strata],
       ("Uniform tie-breaking", OURS), "Verified problems (%)", (65, 87),
       lambda x: f"{x:.1f}")
for group_i, s in enumerate(strata):
    for offset, method, color, marker in [
        (.22, "generator", GRAY, "^"), (0, "base", BASE, "s"),
        (-.22, "surrogate", BLUE, "D"),
    ]:
        result = s["methods"][method]
        lo, hi = result["paired_ci_pp"]
        y = 1 - group_i + offset
        bx.hlines(y, lo, hi, color=color)
        bx.plot(result["change_pp"], y, marker=marker, color=color, markerfacecolor="white", ms=5,
                ls="none", label={"generator": "Likelihood", "base": "Untuned judge",
                                  "surrogate": OURS}[method] if group_i == 0 else None)
bx.axvline(0, color=GRID, ls=":")
bx.set(yticks=[1, 0], yticklabels=["7B", "14B"], ylim=(-.5, 1.5),
       xlabel="Gain over uniform tie-breaking (pp)")
bx.legend(reverse=True, loc="upper center", bbox_to_anchor=(.5, -.21), frameon=False,
          ncol=3, fontsize=8, handletextpad=.15, columnspacing=.6)
save(fig, "figure_public_test_ties.pdf")

fig, (ax, bx) = panels("Verified yield with one full test",
                       "Scoring work retained with Ours", height=3.55)
for i, group in enumerate(groups):
    full = ties[group]["budgets"]["1"]["surrogate"]["verified_rate"] * 128
    selective = ties[group]["selective_model_scoring"]["policies"]
    counts = [selective["surrogate"]["verified_problems"], full,
              selective["base"]["verified_problems"], selective["generator"]["verified_problems"]]
    for method_i, (value, marker, color, legend) in enumerate(zip(
        counts, ("D", "o", "s", "^"), (BLUE, GRAY, BASE, INK),
        ("Ours, selective", "Ours, full", "Untuned, selective", "Generator likelihood")
    )):
        y = 1 - i + (.27 - .18 * method_i)
        ax.scatter(value, y, marker=marker, facecolors="white", edgecolors=color,
                   s=24, label=legend if i == 0 else None)
        ax.text(value + .6, y, f"{value:g}", va="center", color=color, fontsize=8)
ax.set(yticks=[1, 0], yticklabels=pool_labels, ylim=(-.53, 1.53), xlim=(43, 68),
       xlabel="Verified problems out of 128")
ax.grid(axis="x", color=GRID, linewidth=.55)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2, frameon=False, fontsize=8)
work = []
for group in groups:
    data = timing[group]
    work.extend(100 * data[key]["selective"] / data[key]["full"]
                for key in ("candidate_scores", "prompt_tokens"))
    work.append(100 * mean(data["seconds"]["selective"]) / mean(data["seconds"]["full"]))
work_labels = [f"{pool} / {metric}" for pool in ("7B", "14B")
               for metric in ("candidates", "prompt tokens", "batch time")]
paired(bx, work_labels, [100] * len(work), work, ("Ours, full", "Ours, selective"),
       "Share of full scoring (%)", (0, 132), lambda x: f"{x:.1f}")
bx.set_xticks([0, 25, 50, 75, 100])
save(fig, "figure_selective_scoring.pdf")

fig, (ax, bx) = panels("Absolute outcome accuracy", "Paired gain from execution training",
                       height=3.2)
paired(ax, labels, *accuracy, ("Untuned judge", OURS),
       "Accuracy (%)", (58, 99), lambda x: f"{x:.1f}", reference_color=BASE)
plot_paired_accuracy_gains(bx)
save(fig, "figure_2.pdf")

fig, (ax, bx) = panels("Recover a passing edit within budget", "Enrich the pool for passing edits")
paired(ax, ["One run (557 pools)", "Two runs (556 pools)", "Three runs (549 pools)",
            "Four runs (538 pools)"], [25.6, 51.0, 75.5, 100], [99.1, 99.8, 99.8, 100],
       ("Uniform selection", OURS), "Pools with a verified pass (%)",
       (0, 131), lambda x: f"{x:.1f}")
paired(bx, ["2,200 mutants"], [25.3], [97.8], ("All candidates", "Predicted pass (Ours)"),
       "Measured pass share (%)", (0, 130), lambda x: f"{x:.1f}")
for ax in (ax, bx):
    ax.set_xticks([0, 25, 50, 75, 100])
save(fig, "figure_3.pdf")
