# Verification cost from execution-labelled edits

This release reproduces the analysis from frozen model scores and measured costs. Run it offline with Python 3.13 after installing the dependencies. A GPU and model downloads are unnecessary for replay.

```sh
python -m pip install -r requirements.txt
python reproduce.py
```

Run from this directory. The script regenerates Figures 2 to 6 in paper/submission_nc, CSVs in outputs/carbon_pool_scale/{density,normalized} and prints the four additional repository replays. Figure 1 is a conceptual illustration. The original training scripts and research-data archive are linked from the repository root. The present package starts after model inference and excludes model weights, third-party programs, issue text and test bodies.

## Inputs and units

* Figure 2 uses the published pointwise comparison in outputs/nvidia_carbon/comparison.json and the five task summaries in frontiercs2_extended_carbon. Figure 3 uses outputs/rollout_eval and public grade summaries in paper/figs. Archive-order comparisons across generators use separate pools. Only within-pool comparisons hold candidate identity fixed.
* Figures 4 and 5 and Table 1 use 85 LiveCodeBench problems. Each truth.json row pairs archive slots with zero-based score indices and binary verdicts. A repeated index denotes an identical program on that problem. The nonempty vector replaces program text. Each scores.json contains 7,163 scores in index order. The legacy directory surrogate denotes Carbon-14B. The matched32 rows in normalized/controlled.csv give Table 1. Intervals resample problems 10,000 times using seed 71. Output percentages are in percentage units. The 64-program solvable row gives 6.21 random runs and 2.24 Carbon-14B runs. The mixed row excludes all-pass pools as well as unsolvable pools for normalized savings.
* Figure 6 reads the timing summaries in carbon_breakeven. Table 2 uses carbon_astropy_e2e and science_e2e, with measured trials and enumerations of 120 and 78 orders respectively. Times are seconds.
* replay.py reads outputs/repairs.json. Patch indices are zero-based. Each digest identifies patched production files, archive_pass is the public verdict and failures are local test identifiers. Rejected patches incur measured early exit costs. CPU verification is serial in replay. GPU ranking time excludes model loading. The random expectation sums passing costs divided by the number of passes and failing costs divided by one plus that number. With no passes, all patches run.
* The original SymPy 21379 baseline accepts no patches. The two repeat-sensitivity analyses use the nine full-suite records in sympy21379_full3. Only candidates 07 and 22 were retested against three baselines. One timeout for 22 was replaced by a separate completed run. These repeats assess verdicts and do not replace the original cost measurements. In each scenario, all models and the random policy use identical acceptance sets.

## Sources

The analysis draws on [LiveCodeBench submissions](https://github.com/LiveCodeBench/submissions), [reward-model comparisons](https://arxiv.org/abs/2502.13820), FrontierCS 2 and [SWE-bench experiments](https://github.com/SWE-bench/experiments). The JSON summaries retain source identifiers where available. Refer to the upstream projects for their respective terms and raw materials.
