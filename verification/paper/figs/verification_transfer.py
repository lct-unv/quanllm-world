"""Plot fixed-candidate verification results from archived evaluation summaries."""
import json

import numpy as np

from fig3456_data import BLUE, GRAY, GRID, ROOT, plt, style


def load(path):
    return json.loads((ROOT / 'outputs' / path).read_text(encoding='utf-8'))


published = load('nvidia_carbon/comparison.json')
carbon = published['carbon_results']
public = published['public_top1_pct']
fig, (top, bottom) = plt.subplots(2, 1, figsize=(8.4, 5.7), layout='constrained')
for ax in (top, bottom):
    style(ax)
    ax.grid(axis='x', color=GRID, linewidth=.55)

models = [*carbon, *public]
for index, model in enumerate(models):
    color = BLUE if model in carbon else GRAY
    for offset, dataset, marker in [(-.15, 'HE-R+', 'o'), (.15, 'MBPP-R+', 'D')]:
        value = 100 * carbon[model][dataset]['success_by_verification_budget']['1'] if model in carbon else public[model][dataset]
        top.scatter(value, index + offset, marker=marker, s=28, color=color,
                    facecolors='white' if dataset == 'HE-R+' else color, linewidths=.9,
                    label=dataset if index == 0 else None, zorder=3)
top.set(yticks=range(len(models)), yticklabels=[f'{m} (Ours)' if m in carbon else m for m in models],
        xlabel='Tasks solved with one verification (%)', xlim=(56, 81), ylim=(6.55, -.55),
        title='(a) Public reward models score the same five candidates')
top.legend(loc='upper right', bbox_to_anchor=(1, 1.04), frameon=False, fontsize=8)
for tick, model in zip(top.get_yticklabels(), models):
    if model in carbon:
        tick.set_color(BLUE)

tasks = {
    'parallel_radix_sort': 'Parallel radix sort',
    'parbutterfly': 'ParButterfly',
    'hypergraph_core_numbers': 'Hypergraph cores',
    'kmeans_gpu_kernel_optimization': 'GPU k-means',
    'dbscan_gpu_kernel_optimization': 'GPU DBSCAN',
}
for index, (model, file, marker) in enumerate([
    ('Carbon-4B (Ours)', 'carbon4b', 'o'), ('Carbon-8B (Ours)', 'carbon8b', '^'),
    ('Carbon-14B (Ours)', 'surrogate', 'D'), ('Uniform random', 'surrogate', 's'),
]):
    summary = load(f'frontiercs2_extended_carbon/{file}_summary.json')
    metric = 'random_expected_checks' if index == 3 else 'expected_checks'
    values = [summary['per_task'][task][metric] for task in tasks]
    values.append(summary['task_macro_mean'][metric])
    color = GRAY if index == 3 else BLUE
    bottom.scatter(values, np.arange(len(values)) + (index - 1.5) * .15, marker=marker,
                   color=color, facecolors='white' if index == 3 else color,
                   linewidths=.9, s=25, label=model, zorder=3)
bottom.axhline(4.5, color=GRID, linewidth=.7)
bottom.set(yticks=range(6), yticklabels=[*tasks.values(), 'Task mean'],
           xlabel='Mean full verifications to first passing candidate', xlim=(.65, 12), ylim=(5.55, -.55),
           title='(b) Verification of fixed research software candidates')
bottom.legend(loc='center right', frameon=False, ncol=2, fontsize=8)

fig.savefig(ROOT / 'paper/submission_nc/figure_verification_transfer.pdf')
fig.savefig(ROOT / 'paper/figures/fig_verification_transfer.png', dpi=220)
