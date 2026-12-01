"""Diagnose the non-monotonic HR curve of the privacy sweep.

For a given sigma, run the validation window and report:
  - HR per stream segment (to see if the bump comes from the early stream,
    when the catalog is still small)
  - norm distribution of the global item vectors at the end
  - fraction of item vectors sitting on the MAX_VECTOR_NORM cap
  - mean cosine between final global vectors and the pre-phase trained ones

Usage
  python dp_diag.py --sigmas 0.02,0.5 --placement central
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
import os

import numpy as np

import fisgd_dp as model

CACHE = os.path.join(REPO, 'datasets', 'ml-32m.pkl')
OUT_DIR = os.path.join(REPO, 'logs', 'fisgd_dp')
BEST = dict(hidden_dim=200, reg=0.40, lr=0.12, iter=8, b_iter=1)
CLIP = 0.40
SEED = 42


def cosine_mean(a, b):
    na = np.linalg.norm(a, axis=1)
    nb = np.linalg.norm(b, axis=1)
    denom = np.where((na * nb) > 0, na * nb, 1.0)
    return float(np.mean(np.sum(a * b, axis=1) / denom))


def run(sigma, placement, stream, batch, aggregations, seed=SEED):
    model.hidden_dim = BEST['hidden_dim']
    model.reg_u = BEST['reg']
    model.reg_v = BEST['reg']
    model.lr = BEST['lr']
    model.iter = BEST['iter']
    model.b_iter = BEST['b_iter']
    model.aggregations = aggregations
    model.k = 20
    model.configure_privacy(placement=placement, clip_norm=CLIP,
                            noise_scale=sigma, noise_fraction=1.0, seed=seed)

    np.random.seed(SEED)
    users_init, items_global = model.init_global_model(batch)
    items_global = model.train_batch(
        users_init, items_global, batch, epochs=BEST['b_iter']
    )

    trained = {iid: vec.copy() for iid, vec in items_global.items()}

    _, items_final, _, _, metrics = model.incremental_phase(
        items_global, stream, phase=f'diag-s{sigma:g}-seed{seed}', evaluate=True,
        collect_history=True, seen_history=batch,
    )

    shared = [iid for iid in trained if iid in items_final]
    before = np.stack([trained[iid] for iid in shared])
    after = np.stack([items_final[iid] for iid in shared])
    norms = np.linalg.norm(after, axis=1)
    cap = model.MAX_VECTOR_NORM

    hit = np.asarray(metrics['hit_history'], dtype=np.float64)
    n = hit.size
    edges = [0.0, 0.02, 0.10, 0.30, 1.0]
    segments = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        a, b = int(lo * n), int(hi * n)
        segments.append((lo, hi, float(hit[a:b].mean()) if b > a else
                         float('nan')))

    row = {
        'sigma': sigma,
        'placement': placement,
        'seed': seed,
        'hit_rate': metrics['hits'] / metrics['total_predictions'],
        'ndcg': metrics['ndcg_sum'] / metrics['total_predictions'],
        'n_items': len(items_final),
        'norm_mean': float(norms.mean()),
        'norm_p50': float(np.percentile(norms, 50)),
        'norm_max': float(norms.max()),
        'frac_at_cap': float(np.mean(norms >= cap * 0.999)),
        'cos_vs_trained': cosine_mean(before, after),
        'segments': segments,
    }
    return row, hit


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--sigmas', default='0.02,0.5')
    parser.add_argument('--placement', default='central',
                        choices=['local', 'central'])
    parser.add_argument('--seed', type=int, default=SEED,
                        help='Noise RNG seed (the model seed stays 42).')
    parser.add_argument('--interval', type=int, default=20)
    args = parser.parse_args()

    import pickle
    with open(CACHE, 'rb') as handle:
        data = pickle.load(handle)
    batch = data['train_data']
    stream = data['validation_data']
    aggregations = math.ceil(len(stream) / args.interval)

    os.makedirs(OUT_DIR, exist_ok=True)
    for text in args.sigmas.split(','):
        sigma = float(text)
        print(f'=== sigma={sigma:g} placement={args.placement} '
              f'noise_seed={args.seed} ===', flush=True)
        row, hit = run(sigma, args.placement, stream, batch, aggregations,
                       args.seed)
        np.savez_compressed(
            os.path.join(OUT_DIR,
                         f'diag_s{sigma:g}_{args.placement}_seed{args.seed}.npz'),
            hit=hit.astype(np.int8),
        )
        print(
            f"HR={row['hit_rate']:.6f} NDCG={row['ndcg']:.6f} "
            f"items={row['n_items']} "
            f"norm mean={row['norm_mean']:.3f} p50={row['norm_p50']:.3f} "
            f"max={row['norm_max']:.3f} at_cap={row['frac_at_cap']:.1%} "
            f"cos_vs_trained={row['cos_vs_trained']:.3f} "
            f"signal={row['cos_vs_trained'] * row['norm_mean']:.3f}",
            flush=True,
        )
        for lo, hi, value in row['segments']:
            print(f'  segment {lo:.0%}-{hi:.0%}: HR={value:.6f}', flush=True)


if __name__ == '__main__':
    main()
