# Calibration and reuse study: protocol fixed before formal execution

We vary the calibration count at fixed total budgets and at matched fitting counts.

- Environment: hidden-progress coupled game, H=10, p=4, seeds 0--7.
- Provider: PCE (64 regression, 24 tests, 24 centers,
  gamma=.15, gamma_prime=.4, 2H rounds); provider seed is 100+case seed.
- Calibration: 16, 32, 64, 128 full episodes per relevant member. Each count
  uses a prefix of the same saved observation/action trajectories. The parameter β is .005. The LP constraint and greedy score use 2β = .01.
- Methods: LP, 256-step greedy, empirical L1 (alpha=.01, convex epigraph
  optimization), event max, event subset, equal PCE, uniform actions.
- Fixed caps: N_PCE + 64*sum(M_h, h=2..H-1) + 2*(H-1)*n_ref,
  n_ref in {4096,16384}. The number 64 is fixed for every scan point.
- Total-budget comparison: subtract each method's own provider/calibration
  episode costs, then allocate the remaining episodes equally by fitting stage.
- Equal-fitting diagnostic: all methods use floor((cap-N_PCE-128*sum(M_h))/(H-1))
  samples per stage. Unspent budget is reported; this slice is not an efficiency
  comparison at equal spend.
- Reuse phase: fixed n_cal=64, not chosen from scan outcomes. Three tasks:
  success (terminal public bit), failure (one minus that bit), action_tradeoff
  (terminal half-bit and .5/(H-1) times identity action payoff at earlier stages).
  Each method reuses exactly the same stage buffers for all three tasks. All
  tasks' fitting and matrix work is charged, and collection is charged once.
- Fitting: real-successor squared-loss coordinate ERM, tau=1e-4, exact local
  matrix solves. Stage buffers are independent. Integer transition histograms
  are sufficient for exact replay; the tuple and histogram fits are tested
  against each other. Calibration trajectories and all fitted heads are saved.
- Diagnostics: exact evaluator-only dynamic best responses, their two expected
  absolute Bellman residuals, sampling-law squared residuals, Nash gap, coverage,
  empirical numerical checks, episode and timing decomposition.
- Failures: no dropped settings or seeds. An optimizer exception is recorded,
  its time/data charged, and equal weights are used as a declared fallback.
  Empty practical-provider stages are recorded and replaced by uniform policies.
  Empirical threshold failures are separately recorded without being mistaken
  for statistical confidence failures. A whole-case failure is saved and flagged.
- Inference: paired differences by seed; two-sided 95% Student intervals are
  descriptive without multiplicity correction. All grid points are reported.


Every method in this batch uses the same batched simulator and finite histogram
implementation at width 16. This is a benchmark acceleration with observed-data
sufficient statistics, not an additional latent-state oracle. It does not replace
the original tuple-based polynomial implementation for general coordinate size.
Timing comparisons stay within this batch. Complete method costs sum measured
provider, applicable calibration-prefix, optimization, collection-prefix, and
fitting work. Shared computation reduces experiment execution cost but is charged
in full to every hypothetical learner that uses it. Evaluation/export I/O is
excluded consistently. Source hashes, protocol, per-case summaries, and arrays
are preserved with the results.

For the eight-seed summaries, the reference JSON uses the two-sided 95% Student t critical value for seven degrees of freedom from SciPy 1.17.1 (2.36462425159277). Older SciPy versions can differ in the last decimal places of confidence limits. The recorded observations, means, standard errors and rendered tables are unchanged.
