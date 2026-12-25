# Calibrating Policy Covers for Nash Equilibrium Learning

**ICLR 2027** · [Paper on OpenReview](https://openreview.net/forum?id=l4MAf7JUTf) · [Reproduction guide](docs/REPRODUCING.md) · [Citation](CITATION.cff)

Chenhao Zhou, Chufan Chen, Chao Zhang, Hanbin Zhao, and Hui Qian

College of Computer Science and Technology, Zhejiang University

[Public repository](https://github.com/zchzch0320/calibrated-policy-covers) · [Automated checks](https://github.com/zchzch0320/calibrated-policy-covers/actions/workflows/checks.yml)

How often should a learner execute each policy in a cover? This repository implements calibration from observable decoder frequencies in zero-sum Block games. It includes the synthetic games, the linear program (LP), baselines, and the seed-level results used in the paper.

## Quick start

Use Python 3.11 and a clean environment. Run all commands from the directory containing this README, whether you cloned the repository or extracted the supplementary ZIP. All experiments run on CPU. The experiments need no private data, model downloads, or credentials.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python examples/calibrate.py
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1`. For Conda, use `conda env create -f environment.yml` and `conda activate cover_learning` instead of the venv and pip steps.

The first example sends three policies to event A and one to B. Equal weights visit B one quarter of the time. The example uses zero slack to illustrate the population objective. The LP balances the two events.

```text
Equal  P(A)=0.75  P(B)=0.25  min coverage=0.25
LP     P(A)=0.50  P(B)=0.50  min coverage=0.50
```

This illustrates the coverage objective. To measure the Nash gap after fitting, run the small three-stage game below.

## Run one game from scratch

```sh
python code/run_library_mixture.py --sizes 8 --budgets 8192 --seeds 1 --workers 1 --output derived/demo
```

Open `derived/demo/all_results.csv`. Each method has 8,192 episodes. The calibrated method spends 256 on calibration and 7,936 on fitting. The two baselines spend all 8,192 on fitting. Use a fresh output directory when changing the grid. A single seed is useful for checking the pipeline. The paper averages over the full grid.

## Match the paper's settings

- **Calibration.** The empirical LP and greedy runs use β = 0.005. The additive allowance in the event constraint is **2β = 0.01**. The theoretical schedule in Theorem 2 chooses β from the target accuracy.
- **Fitting.** Algorithm 1 uses observed successors. Algorithms 2 and 3 use a fitted transition model. The experiments solve the local matrix games directly and use the known terminal reward. In the calibrated PCE comparisons, calibration covers stages 2 through H−1 and fitting covers stages 1 through H−1.
- **Budgets.** Each method pays its own collection costs. The [reproduction guide](docs/REPRODUCING.md#sampling-and-budget-conventions) explains the stage counts, integer rounding, and experiments with matched fitting counts.

## Recompute a paper result

```sh
python examples/paired_gap.py
```

This reads [32 paired seeds](results/paired/paired_seeds.csv) from Appendix U.5 (Table 29, seeds 20064–20095) and checks the estimates against the [archived summary](results/paired/paired_summary.csv). At the largest budget, both mixtures use a 10% uniform-action component.

| Weights for the other 90% | Mean worst-task Nash gap ↓ | Seeds with an unvisited critical cell |
|---|---:|---:|
| LP | 0.015565 | 0/32 |
| Greedy | 0.017346 | 0/32 |

The paired LP-minus-greedy difference is −0.001781 (95% CI [−0.003326, −0.000235]). This comparison applies to the specified game and budget. At the smallest cap (1.25 B0), the corresponding means are 0.080227 and 0.071966. The paired interval includes zero.

## Verify the full results

```sh
python reproduce.py
python check_extended.py --replay
python rerun_extended.py tests
```

These commands run 45 tests across the two suites, regenerate base summaries and tables, verify 504 gap entries and seven additional tables, and replay 1,472 fits from saved data (960 in Appendix H and 512 in Appendix U.5). Outputs go under `derived/`. See the [reproduction guide](docs/REPRODUCING.md) for faster checks, fresh training, seed ranges, and the correspondence between files and paper sections.

## Code map

| Where to start | What to look for |
|---|---|
| [Calibration](code/acmg_experiments/mixture.py) | `solve_frequency_mixture` solves the LP. `calibrate_mixtures` estimates the event frequencies. |
| [Cover construction](code/acmg_experiments/pce.py) and [baselines](code/acmg_experiments/mixture_baselines.py) | Policy cover exploration (PCE) and alternative weighting rules |
| [Fitting](code/acmg_experiments/coordinate.py) and [evaluation](code/acmg_experiments/core.py) | Post-cover fitting, exact dynamic best responses, and Nash gap |
| [Extended games](extended/games/) | Shared tasks, fixed fitting counts, and noisy bottlenecks |
| [Mixture experiments](extended/noisy_mix_followup/) and [paired comparisons](extended/noisy_floor_pair/) | Independent confirmation, matched uniform mixtures, and buffer swaps |
| [Recorded inputs](results/) and [references](reference/) | Seed-level records, fitting histograms, and figures and tables used for verification |

## Citation

```bibtex
@inproceedings{zhou2027calibrating,
  title     = {Calibrating Policy Covers for Nash Equilibrium Learning},
  author    = {Zhou, Chenhao and Chen, Chufan and Zhang, Chao and Zhao, Hanbin and Qian, Hui},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=l4MAf7JUTf}
}
```

## License

The code is released under the [MIT License](LICENSE).
