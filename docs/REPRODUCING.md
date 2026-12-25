# Reproducing the paper

Run these commands at the repository root after [installing the dependencies](../README.md#quick-start). The paper experiments used Python 3.11.15. Keep the package versions pinned. LP solvers can choose different optimal weights when there are ties. Leave Python assertions enabled. All generated files go in `derived/`.

## Choose a check

| Command | Work performed |
|---|---|
| `python reproduce.py --check-only` | Verify the input hashes, episode counts, seed grids, and calibration records. |
| `python check_extended.py` | Recompute the shared, conditional, noisy-lane and paired statistics and check 504 gap entries plus Tables 1, 17, 21, 22, 24, 26 and 28. |
| `python reproduce.py` | Run the base checks and 33 tests, replay 960 fits, and compare regenerated summaries and eight LaTeX tables. |
| `python check_extended.py --replay` | Also refit 512 models from 32 seeds, four rewards, and four combinations of early and final buffers. |
| `python rerun_extended.py tests` | Run the 12 tests for the extended studies in an isolated copy. |

The replay paths consume saved observations or histograms. Fresh simulation samples trajectories again. The latter can take considerably longer. For a new installation, start with the [two examples](../examples/), then use the first two checks.

## Locate a result

| Paper | Directory under `results/` | What it contains |
|---|---|---|
| Figure 1, Tables 3–5, Appendix G | `current/` | 720 public-entrance, 1,008 unknown-entrance and 288 shared-calibration PCE records |
| Figures 2–3, Tables 6–11, Appendix H | `calibration/formal/` | 704 calibration-scan and 336 reward-reuse records, saved calibration data and fitting histograms |
| Tables 12–14, Appendix I | `fitting_routes/` | 288 PCE trials, 432 library trials, 24 matched-context and 12 reward-decoded controls |
| Figure 4, Appendices I and P | `recurrent_reward/` | 432 records. The known-reward control uses the H = 5 PCE-model budget at allocation 1,024 for each of 12 seeds |
| Figure 6, Tables 16–21, Appendix S | `shared/` | 38,400 task records over five settings, six methods, five budgets and eight tasks |
| Tables 22–24, Appendix T | `conditional/` | Stage diagnostics for S and 19,968 task records with matched fitting counts |
| Tables 1, 25–26, Appendix U | `lanes/` | 12,288 task records, eight planned comparisons and four post hoc comparisons with equal PCE |
| Tables 27–28, Appendix U.5 | `lanes/original/` and `lanes/holdout/` | Original mixture panel (20000–20031) and independent confirmation (20032–20063) |
| Table 29, Appendix U.5 | `paired/` | LP and greedy with the same 10% uniform component (20064–20095), including the buffers used for replay |

Table 2 and Table 15 compare methods and guarantees. Figure 5 is an analytical example. Their source is in the paper. For numerical results, the two roots are `results/` and `reference/`. The latter includes the five experimental figure PDFs and LaTeX table inputs. The base checks regenerate eight LaTeX inputs covering Tables 3–14. The extended checks use the recorded data and recomputed summaries.

The six-method study reports the budget multiplier as one plus `budget_fraction`. Appendix T fixes the number of fitting episodes and reports different total costs. For the noisy lanes, B0 is the per-seed PCE cost plus 256 calibration episodes per relevant cover member. The primary comparison uses the same cap of 5 B0 within a seed. Integer allocation leaves fewer than H − 1 episodes unused per arm. Take the maximum gap over the fixed task bank before averaging across seeds. Pair the methods by seed. Do not pool separate panels or count tasks and budget prefixes as independent replicates.

Use unrounded records to compute differences. For example, at the largest cap in `results/paired/paired_summary.csv`, the mean gaps are 0.015565 and 0.017346. The paired LP-minus-greedy interval is [−0.003326, −0.000235]. Neither method left a cell empty. Visit counts and buffer swaps are post hoc diagnostics on the same seeds.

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

For small checks use `python rerun_extended.py tests`, `python rerun_extended.py smoke`, or `python rerun_experiments.py --group smoke`. Fresh runs keep the recorded data intact. The fitting-route control uses the archived recurrent-reward budgets. The shared-task command reuses the same covers for Appendix T. The lanes command constructs the original mixture panel by thinning the LP buffers and adding fresh uniform trajectories. The holdout and paired commands sample the mixtures directly. The other two panels use independent seeds.

### What a fresh run writes

| Command group | Output under `derived/` |
|---|---|
| `current` | `reruns/current/{public,unknown,pce}/all_results.csv` |
| `calibration` | `reruns/calibration/{scan,reuse}/all_results.csv` and the shared calibration cache |
| `recurrent-reward` | `reruns/recurrent-reward/all_results.csv` and per-case files |
| `fitting-routes` | `reruns/fitting-routes/{main,library}/all_results.csv` and `controls/summary.json` |
| `shared` | `runs/shared/games/` with `shared/`, `audit/`, `followup/` and `summary/` |
| `lanes` | `runs/lanes/games/outputs/formal/` and `runs/lanes/noisy_mix_followup/original/` |
| `holdout` | `runs/holdout/noisy_mix_followup/holdout/` |
| `paired` | `runs/paired/noisy_floor_pair/` with both paired CSVs, buffer-swap diagnostics and individual cases under `results/` |

The archive contains the seed-level results and sufficient statistics used by the two replay commands. To limit its size, it omits large intermediate files such as the per-seed shared-task policy covers and full calibration traces for the noisy lanes. Use fresh simulation to regenerate the intermediate files. The paired run recomputes the three budget summaries from individual cases, then runs the diagnostic refits at the largest budget. Recorded runtimes are hardware-dependent. The main reproduction checks always read `results/`, never `derived/reruns/` or `derived/runs/`.

## Output directories and integrity

- Inspect `derived/validation_report.json` for the base run and `derived/extended/` for the extended summaries. A failed check exits with an error.
- The two experiment trees each have a package called `acmg_experiments`. The launchers select the matching version in a separate process. Run the test suites through their launchers to avoid importing both packages in one Python session.
- Training and test launchers protect nonempty output directories. For another extended test run, choose a new path such as `python rerun_extended.py tests --output derived/tests-2`. For a new base simulation, move the previous group directory out of `derived/reruns/` first.
- [CHECKSUMS.sha256](../CHECKSUMS.sha256) covers the archived results, references and [source versions](../source_versions.json). The recorded hashes identify the original training code. The distributed hashes identify the released implementation after file renaming and cleanup. Changing those implementation files can trigger the reproduction checks.
- Keep the original bytes of tracked data files. Git attributes preserve CSV and LaTeX line endings. If a checksum fails, compare the named file with a clean checkout before rerunning.
- [Calibration protocol](CALIBRATION_PROTOCOL.md) describes the allocation and diagnostics used in Appendix H.
