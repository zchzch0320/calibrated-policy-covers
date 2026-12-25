# Reproducing the paper

Run these commands at the repository root after [installing the dependencies](../README.md#quick-start). The paper experiments used Python 3.11.15. Keep the package versions pinned. LP solvers can choose different optimal weights when there are ties. Leave Python assertions enabled. All generated files go in `derived/`.

## Choose a check

| Command | Work performed |
|---|---|
| `python reproduce.py --check-only` | Verify the input hashes, episode counts, seed grids, and calibration records. |
| `python check_extended.py` | Recompute the shared, conditional, noisy-lane and paired statistics and check 504 table entries. |
| `python reproduce.py` | Run the base checks and 33 tests, replay 960 fits, and compare regenerated summaries and eight LaTeX tables. |
| `python check_extended.py --replay` | Also refit 512 models from 32 seeds, four rewards, and four combinations of early and final buffers. |
| `python rerun_extended.py tests` | Run the 12 tests for the extended studies in an isolated copy. |

The replay paths consume saved observations or histograms. Fresh simulation samples trajectories again. The latter can take considerably longer. For a new installation, start with the [two examples](../examples/), then use the first two checks.

## Locate a result

| Paper | Directory under `results/` | What it contains |
|---|---|---|
| Figure 1, Appendix G | `current/` | 720 public-entrance, 1,008 unknown-entrance and 288 shared-calibration PCE records |
| Figures 2–3, Appendix H | `calibration/formal/` | 704 calibration-scan and 336 reward-reuse records, saved calibration data and fitting histograms |
| Appendix I | `fitting_routes/` | 288 PCE trials, 432 library trials, 24 matched-context and 12 reward-decoded controls |
| Appendices I and P | `recurrent_reward/` | 432 records. The known-reward baseline uses the 12 largest H = 5 PCE-model budgets |
| Appendix S | `shared/` | 38,400 task records over five settings, six methods, five budgets and eight tasks |
| Appendix T | `conditional/` | Stage diagnostics for S and 19,968 task records with matched fitting counts |
| Table 1, Appendix U | `lanes/` | 12,288 task records, eight planned comparisons and four post hoc comparisons with equal PCE |
| Appendix U.5 | `lanes/original/` and `lanes/holdout/` | Original mixture panel (20000–20031) and independent confirmation (20032–20063) |
| Appendix U.5 | `paired/` | LP and greedy with the same 10% uniform component (20064–20095), including the buffers used for replay |

The six-method study reports the budget multiplier as one plus `budget_fraction`. Appendix T fixes the number of fitting episodes and reports different total costs. The primary noisy-lane comparison uses the largest complete budget within each seed. Take the maximum gap over the fixed task bank before averaging across seeds. Pair the methods by seed. Do not pool separate panels or count tasks and budget prefixes as independent replicates.

The paper's figures and numeric tables are in `reference/`. Use unrounded records to compute differences. For example, at the largest cap in `results/paired/paired_summary.csv`, the mean gaps are 0.015565 and 0.017346. The paired LP-minus-greedy interval is [−0.003326, −0.000235]. Neither method left a cell empty. Visit counts and buffer swaps are post hoc diagnostics on the same seeds.

## Fresh simulation

The following commands generate new trajectories. Full grids can take hours and require more disk space than the replay checks. The launchers set one BLAS thread per worker. Run each command in a fresh output directory. The base launcher writes to `derived/reruns/`, and the extended launcher writes to `derived/runs/` and accepts an optional `--output` path.

```sh
python rerun_experiments.py --group current --workers 8
python rerun_experiments.py --group calibration --workers 8
python rerun_experiments.py --group recurrent-reward --workers 8
python rerun_experiments.py --group fitting-routes --workers 8
python rerun_extended.py shared --workers 8
python rerun_extended.py lanes --workers 16
python rerun_extended.py holdout --workers 16
python rerun_extended.py paired --workers 16
```

For small checks use `python rerun_extended.py tests`, `python rerun_extended.py smoke`, or `python rerun_experiments.py --group smoke`. Fresh runs keep the recorded data intact. The fitting-route control uses the archived recurrent-reward budgets. The shared-task command reuses the same covers for Appendix T. The lanes command creates the original mixture panel from its fitted data. The other two panels use independent seeds.


## Output directories and integrity

- Inspect `derived/validation_report.json` for the base run and `derived/extended/` for the extended summaries. A failed check exits with an error.
- The two experiment trees each have a package called `acmg_experiments`. The launchers select the matching version in a separate process. Run the test suites through their launchers to avoid importing both packages in one Python session.
- Training and test launchers protect nonempty output directories. For another extended test run, choose a new path such as `python rerun_extended.py tests --output derived/tests-2`. For a new base simulation, move the previous group directory out of `derived/reruns/` first.
- [CHECKSUMS.sha256](../CHECKSUMS.sha256) covers the archived results, references and [source versions](../source_versions.json). The recorded hashes identify the original training code. The distributed hashes identify the released implementation after file renaming and cleanup. Changing those implementation files can trigger the reproduction checks.
- Keep the original bytes of tracked data files. Git attributes preserve CSV and LaTeX line endings. If a checksum fails, compare the named file with a clean checkout before rerunning.
- [Calibration protocol](CALIBRATION_PROTOCOL.md) describes the allocation and diagnostics used in Appendix H.
