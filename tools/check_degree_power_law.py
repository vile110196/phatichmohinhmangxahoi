"""Fit discrete power-law tails to Taobao's distinct-neighbor degree histograms."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import zeta


ROOT = Path(__file__).resolve().parents[1]
EDA = ROOT / 'outputs/taobao_eda_outputs'
HISTOGRAMS = {
    'user': ('03_user_degree_distribution.csv', 467, 987991),
    'item': ('04_item_degree_distribution.csv', 2454, 4161138),
}


def fit(degrees, counts, xmin):
    tail = degrees >= xmin
    x, weights = degrees[tail], counts[tail]
    n = int(weights.sum())
    if n == 0 or x[-1] == xmin:
        raise ValueError(f'No finite power-law fit at xmin={xmin}')
    mean_log = np.dot(weights, np.log(x)) / n
    optimum = minimize_scalar(
        lambda alpha: alpha * mean_log + np.log(zeta(alpha, xmin)),
        bounds=(1.000001, 50), method='bounded', options={'xatol': 1e-8},
    )
    if not optimum.success or optimum.x >= 49.999:
        raise ValueError(f'Power-law optimization failed at xmin={xmin}')
    alpha = float(optimum.x)
    normalizer = zeta(alpha, xmin)
    empirical_after = np.cumsum(weights) / n
    empirical_before = empirical_after - weights / n
    model_after = 1 - zeta(alpha, x + 1) / normalizer
    model_before = 1 - zeta(alpha, x) / normalizer
    distance = np.maximum(abs(empirical_before - model_before), abs(empirical_after - model_after))
    return {'xmin': int(xmin), 'tail_nodes': n, 'alpha': alpha, 'ks': float(distance.max())}


def select_tail(degrees, counts, min_tail, grid_size):
    surviving = np.cumsum(counts[::-1])[::-1]
    eligible = degrees[(surviving >= min_tail) & (degrees < degrees[-1])]
    if len(eligible) == 0:
        raise ValueError('No nondegenerate tail meets the minimum sample size')
    positions = np.geomspace(1, len(eligible), min(grid_size, len(eligible)))
    grid = np.unique(np.rint(positions).astype(int) - 1)
    candidates = eligible[grid]
    return min((fit(degrees, counts, x) for x in candidates), key=lambda row: (row['ks'], row['xmin']))


def draw_tail(rng, n, alpha, xmin):
    """Invert the exact discrete survival function at random probabilities."""
    threshold = (1 - rng.random(n)) * zeta(alpha, xmin)
    low = np.full(n, xmin, dtype=np.int64)
    high = low.copy()
    while np.any(expand := (zeta(alpha, high + 1) > threshold)):
        low[expand] = high[expand] + 1
        if np.any(high[expand] > np.iinfo(np.int64).max // 4):
            raise OverflowError('Simulated degree exceeds the supported integer range')
        high[expand] *= 2
    while np.any(low < high):
        middle = low + (high - low) // 2
        above = zeta(alpha, middle + 1) > threshold
        low = np.where(above, middle + 1, low)
        high = np.where(above, high, middle)
    return np.unique(low, return_counts=True)


def bootstrap(degrees, counts, chosen, rng, repeats, min_tail, grid_size):
    total = int(counts.sum())
    body = degrees < chosen['xmin']
    body_x, body_n = degrees[body], counts[body]
    body_prob = body_n / body_n.sum() if body_n.size else None
    distances = []
    for _ in range(repeats):
        n_tail = rng.binomial(total, chosen['tail_nodes'] / total)
        tail_x, tail_n = draw_tail(rng, n_tail, chosen['alpha'], chosen['xmin'])
        sampled_body = rng.multinomial(total - n_tail, body_prob) if body_prob is not None else body_n
        x = np.concatenate((body_x, tail_x))
        n = np.concatenate((sampled_body, tail_n))
        nonzero = n > 0
        distances.append(select_tail(x[nonzero], n[nonzero], min_tail, grid_size)['ks'])
    exceedances = sum(distance >= chosen['ks'] for distance in distances)
    return {'repeats': repeats, 'exceedances': exceedances, 'p_value': exceedances / repeats}


def bootstrap_fixed_cutoff(chosen, rng, repeats):
    """Check the tail conditional on the published cutoff and tail size."""
    exceedances = 0
    for _ in range(repeats):
        x, n = draw_tail(rng, chosen['tail_nodes'], chosen['alpha'], chosen['xmin'])
        refit = fit(x, n, chosen['xmin'])
        exceedances += refit['ks'] >= chosen['ks']
    return {'repeats': repeats, 'exceedances': exceedances, 'p_value': exceedances / repeats}


def read_histogram(path, kind, expected_total):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        entries = sorted((int(row['degree']), int(row[f'{kind}_count'])) for row in csv.DictReader(stream))
    degrees, counts = np.asarray(entries, dtype=np.int64).T
    if degrees[0] < 1 or np.any(np.diff(degrees) <= 0) or np.any(counts <= 0):
        raise ValueError(f'Invalid degree histogram: {path}')
    if counts.sum() != expected_total or np.dot(degrees, counts) != 75928600:
        raise ValueError(f'Histogram totals do not match the complete clean dataset: {path}')
    return degrees, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'outputs/report_validation/degree_power_law.json')
    parser.add_argument('--bootstrap', type=int, default=199)
    parser.add_argument('--min-tail', type=int, default=500)
    parser.add_argument('--grid-size', type=int, default=96)
    parser.add_argument('--seed', type=int, default=20261121)
    args = parser.parse_args()
    if min(args.bootstrap, args.min_tail, args.grid_size) < 2:
        parser.error('bootstrap, min-tail and grid-size must each be at least 2')

    rng = np.random.default_rng(args.seed)
    results = {}
    for kind, (filename, reported_xmin, total) in HISTOGRAMS.items():
        source = EDA / filename
        degrees, counts = read_histogram(source, kind, total)
        selected = select_tail(degrees, counts, args.min_tail, args.grid_size)
        reported_fit = fit(degrees, counts, reported_xmin)
        results[kind] = {
            'nodes': total,
            'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'full_range_fit': fit(degrees, counts, 1),
            'fit_at_reported_xmin': reported_fit,
            'refit_tail': selected,
            'bootstrap': bootstrap(degrees, counts, selected, rng, args.bootstrap, args.min_tail, args.grid_size),
            'bootstrap_at_fixed_reported_xmin': bootstrap_fixed_cutoff(
                reported_fit, np.random.default_rng(args.seed + reported_xmin), args.bootstrap,
            ),
        }
        print(kind, selected, results[kind]['bootstrap'], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        'method': 'Discrete MLE, two-sided discrete KS, semiparametric bootstrap with cutoff refit',
        'cutoff_grid': 'Geometric spacing over eligible observed degree indices, including both endpoints',
        'min_tail': args.min_tail, 'grid_size': args.grid_size, 'seed': args.seed,
        'scope': 'Independent reproduction. The report does not specify the historical cutoff grid or RNG seed.',
        'results': results,
    }, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
