"""Contribution-norm calibration for the two aggregation modes.

The clip threshold C must bound what the client actually sends, and that
quantity differs between modes:
  relaxed -> weight * delta (weight = events of the user in the round)
  strict  -> delta

Usage
  python dp_calib.py --limit 200000
"""
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

REPO = r'C:\Users\Matt\Desktop\estagio\stream-based-federated'
sys.path.insert(0, REPO)

import argparse
import math
import pickle

import numpy as np

import fisgd_dp as model

CACHE = os.path.join(REPO, 'datasets', 'ml-32m.pkl')
BEST = dict(hidden_dim=200, reg=0.40, lr=0.12, iter=8, b_iter=1)


def measure(mode, stream, batch, aggregations):
    weighted = mode == 'relaxed'
    normalize = 'observed' if mode == 'relaxed' else 'public'
    record = []
    model.hidden_dim = BEST['hidden_dim']
    model.reg_u = BEST['reg']
    model.reg_v = BEST['reg']
    model.lr = BEST['lr']
    model.iter = BEST['iter']
    model.b_iter = BEST['b_iter']
    model.aggregations = aggregations
    model.k = 20
    model.configure_privacy(placement='none', clip_norm=float('inf'),
                            noise_scale=0.0, divisor=1.0, weighted=weighted,
                            normalize=normalize, record=record, seed=42)
    np.random.seed(42)
    users_init, items_global = model.init_global_model(batch)
    items_global = model.train_batch(
        users_init, items_global, batch, epochs=BEST['b_iter']
    )
    model.incremental_phase(items_global, stream, phase=f'calib-{mode}',
                            evaluate=False, collect_history=False,
                            seen_history=batch)
    return np.asarray(record, dtype=float)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--limit', type=int, default=200000)
    args = parser.parse_args()

    with open(CACHE, 'rb') as handle:
        data = pickle.load(handle)
    batch = data['train_data']
    stream = data['validation_data'][:args.limit]
    aggregations = max(1, math.ceil(len(stream) / 20))

    for mode in ('relaxed', 'strict'):
        norms = measure(mode, stream, batch, aggregations)
        p = np.percentile(norms, [50, 90, 95, 99])
        print(
            f'{mode:8s} n={norms.size} mean={norms.mean():.4f} '
            f'p50={p[0]:.4f} p90={p[1]:.4f} p95={p[2]:.4f} '
            f'p99={p[3]:.4f} max={norms.max():.4f}',
            flush=True,
        )


if __name__ == '__main__':
    main()
