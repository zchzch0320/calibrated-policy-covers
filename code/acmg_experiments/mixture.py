"""Learn roll-in weights from observable decoder frequencies only.

No latent state, transition model, reward, or evaluator is accessed here.
The paper's certified schedule is separate from finite experimental budgets.
"""
from time import perf_counter
import numpy as np
from scipy.optimize import linprog


def solve_frequency_mixture(frequencies, beta):
    """Maximize t with D w >= t max_i D_i - 2 beta, w in simplex.

    Rows are (candidate decoder, decoded state); columns are roll-in policies.
    """
    d = np.asarray(frequencies, dtype=float)
    if d.ndim != 2 or d.shape[1] < 1 or not np.all(np.isfinite(d)):
        raise ValueError('expected a nonempty finite frequency matrix')
    if np.any(d < 0) or np.any(d > 1) or beta < 0:
        raise ValueError('invalid frequencies or calibration slack')
    m = d.shape[1]
    c = np.r_[np.zeros(m), -1.]
    result = linprog(c, A_ub=np.c_[-d, d.max(axis=1)],
                     b_ub=np.full(d.shape[0], 2*beta),
                     A_eq=np.r_[np.ones(m), 0.][None, :], b_eq=[1.],
                     bounds=[(0, 1)]*(m+1), method='highs')
    if not result.success:
        raise RuntimeError('mixture LP failed: '+result.message)
    w = np.maximum(result.x[:-1], 0)
    w /= w.sum()
    t = float(result.x[-1])
    violation = float(np.max(t*d.max(axis=1)-d@w-2*beta))
    if violation > min(1e-7,beta):
        raise RuntimeError('mixture LP failed its feasibility check')
    return w, dict(t=t, max_violation=violation, support_size=int(np.sum(w > 1e-9)))


def calibrate_mixtures(env, covers, decoders, n_per_policy, beta, seed, effective_size=None):
    if n_per_policy < 1 or not all(covers):
        raise ValueError('calibration requires positive counts and nonempty covers')
    if effective_size is None:
        effective_size = min(env.S, max(map(len, covers)))
    start, initial = perf_counter(), env.training_episodes
    rng = np.random.default_rng(seed)
    weights, records = [], []
    lp_seconds = 0.0
    for h, policies in enumerate(covers):
        # The initial state law is policy independent; terminal reward is known.
        if h == 0 or h == env.H-1:
            weights.append(np.ones(len(policies))/len(policies))
            records.append(dict(stage=h, episodes=0, t=1., support_size=len(policies)))
            continue
        d = np.zeros((len(decoders)*env.S, len(policies)))
        for k, policy in enumerate(policies):
            xs = np.asarray([env.rollout(policy, rng)[0][h] for _ in range(n_per_policy)])
            for j, decoder in enumerate(decoders):
                d[j*env.S:(j+1)*env.S, k] = np.bincount(decoder(xs), minlength=env.S)/n_per_policy
        lp_start = perf_counter()
        w, info = solve_frequency_mixture(d, beta)
        lp_seconds += perf_counter()-lp_start
        if info['t'] < 7/(10*effective_size):
            raise RuntimeError('calibration has insufficient simultaneous coverage; increase its budget')
        weights.append(w)
        records.append(dict(stage=h, episodes=len(policies)*n_per_policy, weights=w.tolist(),
                            frequencies=d.tolist(), **info))
    elapsed = perf_counter()-start
    return weights, dict(calibration_episodes=env.training_episodes-initial,
                         calibration_seconds=elapsed,
                         calibration_collection_seconds=elapsed-lp_seconds,
                         calibration_lp_seconds=lp_seconds,
                         calibration_per_policy=n_per_policy, calibration_beta=beta,
                         effective_size=effective_size,
                         calibration_stages=records)


def certified_calibration_count(eta, effective_size, h, m, n_decoders, s, delta):
    """Sufficient count for |Dhat-D| <= D/8 + eta/(64 R)."""
    if min(eta, effective_size, delta) <= 0 or delta >= 1:
        raise ValueError('invalid accuracy, effective size, or confidence')
    beta = eta/(64*effective_size)
    log_factor = np.log(2*h*m*n_decoders*s/delta)
    return int(np.ceil(5*log_factor/beta)), beta


def calibrate_from_accuracy(env,covers,decoders,eta,delta,seed,effective_size=None):
    """Implement the sufficient schedule conditional on the supplied cover event.

    The caller must supply a (1, eta) cover and a valid simultaneous-size
    bound. This routine does not assert that a practical PCE run meets them.
    """
    if effective_size is None:
        effective_size=min(env.S,max(map(len,covers)))
    n,beta=certified_calibration_count(eta,effective_size,env.H,max(map(len,covers)),
                                     len(decoders),env.S,delta)
    weights,record=calibrate_mixtures(env,covers,decoders,n,beta,seed,effective_size)
    record['sufficient_schedule']=dict(eta=eta,delta=delta,effective_size=effective_size)
    return weights,record


def evaluate_weighted_cover(env, covers, weights):
    """Evaluator-only exact occupancies; never called by calibration or fitting."""
    from .algorithms import target_reachability_policy
    records=[]
    for target_h, policies in enumerate(covers):
        occupancies=[]
        for policy in policies:
            law=np.repeat(env._latent_game.d0[:, None]/env.nuisance_size,env.nuisance_size,axis=1)
            for h in range(target_h):
                nxt=np.zeros_like(law)
                for z in range(env.S):
                    for k in range(env.nuisance_size):
                        x=env.observation_id(h,z,k)
                        joint=policy.action_probabilities(h,x).reshape(env.A,env.B)
                        mass=np.einsum('ab,abz->z',joint,env._latent_game.P[h,z])*law[z,k]
                        nxt+=mass[:,None]/env.nuisance_size
                law=nxt
            occupancies.append(law.sum(axis=1))
        d=np.asarray(occupancies).T
        q=d@weights[target_h]
        maximum=np.asarray([target_reachability_policy(env._latent_game,target_h,z)[1]
                            for z in range(env.S)])
        mask=maximum>1e-12
        ratios=q[mask]/maximum[mask]
        records.append(dict(stage=target_h, mixture=q.tolist(), max_reach=maximum.tolist(),
                            cover_occupancies=d.tolist(), min_ratio=float(min(ratios)),
                            max_deficit=float(max(maximum-d.max(axis=1)))))
    # Terminal has zero Bellman and transition residual in these experiments.
    used=records[:-1]
    return dict(weighted_min_ratio=min(r['min_ratio'] for r in used),
                weighted_max_deficit=max(r['max_deficit'] for r in used),
                weighted_cover_stages=records)
