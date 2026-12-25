"""Weight selection from the same observable frequency table."""
from time import perf_counter
import numpy as np
from .mixture import solve_frequency_mixture


def empirical_objective(d, w, beta):
    maximum = d.max(axis=1)
    mask = maximum > 0
    return min(1., float(np.min((d[mask] @ w+2*beta)/maximum[mask])))


def frequency_weights(d, method, beta=.005, iterations=256):
    d = np.asarray(d, dtype=float)
    m = d.shape[1]
    if method == 'lp':
        return solve_frequency_mixture(d, beta)[0]
    if method == 'equal':
        return np.ones(m)/m
    if method in ['event_max', 'event_subset']:
        selected = np.argmax(d, axis=1)
        if method == 'event_subset':
            selected = np.unique(selected)
        w = np.bincount(selected, minlength=m).astype(float)
        return w/w.sum()
    if method != 'greedy':
        raise ValueError(method)
    # Coordinate addition on the LP's own slack-adjusted max-min objective.
    # Keep the best visited mixture, including the uniform initialization.
    maximum = d.max(axis=1); mask = maximum > 0
    a, c = d[mask], maximum[mask]
    w = np.ones(m)/m
    best, best_score = w.copy(), empirical_objective(d, w, beta)
    for step in range(1, iterations+1):
        gamma = 1/(step+1)
        candidates = (1-gamma)*(a @ w)[:, None]+gamma*a
        scores = np.min((candidates+2*beta)/c[:, None], axis=0)
        selected = int(np.argmax(scores))
        w *= 1-gamma; w[selected] += gamma
        score = min(1., float(scores[selected]))
        if score > best_score:
            best, best_score = w.copy(), score
    return best


def weights_from_calibration(covers, record, method):
    start = perf_counter()
    weights = []
    for policies, stage in zip(covers, record['calibration_stages']):
        if method == 'equal' or 'frequencies' not in stage:
            weights.append(np.ones(len(policies))/len(policies))
        else:
            weights.append(frequency_weights(stage['frequencies'], method,
                                           record['calibration_beta']))
    return weights, perf_counter()-start
