import csv
import itertools
import json
import logging
import os
import time
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import isgd
from load_isgd_cache import validation_data, split_ratios
from logs_paths import output_path


logger = logging.getLogger('isgd_grid')
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    file_handler = logging.FileHandler(
        output_path('isgd_grid', 'isgd_grid.log'),
        mode='a',
    )
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s'
    ))
    logger.addHandler(file_handler)


PARAM_GRID = {
    'hidden_dim': [185],
    'reg': [0.475],
    'lr': [0.110],
    'iter': [8],
    'b_iter': [1],
}

RANDOM_SEED = 42
K = 20
# FISGD evaluates with the "no repeat" protocol: items the user already
# interacted with during batch training are masked out of the ranking. The
# baseline must use the same protocol, otherwise the comparison is not fair.
MASK_TRAIN_HISTORY = True
_BATCH_CACHE = {}
PARAMETER_NAMES = list(PARAM_GRID)
RESULT_FIELDS = [
    'config_id',
    *PARAMETER_NAMES,
    'dataset',
    'train_ratio',
    'validation_ratio',
    'test_ratio',
    'k',
    'seen_masked',
    'hit_rate',
    'ndcg',
    'test_samples',
    'elapsed_seconds',
    'status',
    'error',
]


def parameter_combinations():
    names = list(PARAM_GRID)
    values = [PARAM_GRID[name] for name in names]
    for combination in itertools.product(*values):
        yield dict(zip(names, combination))


def configuration_id(parameters):
    experiment = {
        **parameters,
        'dataset': 'datasets/ml-32m-isgd',
        'train_ratio': split_ratios['train'],
        'validation_ratio': split_ratios['validation'],
        'test_ratio': split_ratios['test'],
    }
    return json.dumps(experiment, sort_keys=True, separators=(',', ':'))


def normalized_parameters(row):
    return {
        name: type(PARAM_GRID[name][0])(row[name])
        for name in PARAMETER_NAMES
    }


def results_path():
    name = 'grid_results_masked.csv' if MASK_TRAIN_HISTORY else 'grid_results.csv'
    return output_path('isgd_grid', name)


def load_results():
    path = results_path()
    if not path.exists():
        return []

    with path.open(newline='') as result_file:
        rows = list(csv.DictReader(result_file))

    valid_rows = []
    for row in rows:
        if not all(row.get(name) for name in PARAMETER_NAMES):
            continue
        row.setdefault('status', 'ok')
        row.setdefault('error', '')
        row.setdefault('dataset', 'datasets/ml-32m-isgd')
        row.setdefault('train_ratio', str(split_ratios['train']))
        row.setdefault('validation_ratio', str(split_ratios['validation']))
        row.setdefault('test_ratio', str(split_ratios['test']))
        row['config_id'] = configuration_id(normalized_parameters(row))
        valid_rows.append(row)
    return valid_rows


def prepare_results_file():
    path = results_path()
    existing_rows = load_results()
    needs_header = not path.exists() or path.stat().st_size == 0
    has_current_header = False

    if path.exists() and path.stat().st_size > 0:
        with path.open(newline='') as result_file:
            has_current_header = next(csv.reader(result_file), []) == RESULT_FIELDS

    if not needs_header and not has_current_header:
        with path.open('w', newline='') as result_file:
            writer = csv.DictWriter(result_file, fieldnames=RESULT_FIELDS)
            writer.writeheader()
            writer.writerows(
                {field: row.get(field, '') for field in RESULT_FIELDS}
                for row in existing_rows
            )
            result_file.flush()
            os.fsync(result_file.fileno())
    elif needs_header:
        with path.open('w', newline='') as result_file:
            csv.DictWriter(result_file, fieldnames=RESULT_FIELDS).writeheader()
            result_file.flush()
            os.fsync(result_file.fileno())


def append_result(result):
    with results_path().open('a', newline='') as result_file:
        writer = csv.DictWriter(result_file, fieldnames=RESULT_FIELDS)
        writer.writerow({field: result.get(field, '') for field in RESULT_FIELDS})
        result_file.flush()
        os.fsync(result_file.fileno())


def validate_parameters(parameters):
    if parameters['hidden_dim'] < 1:
        raise ValueError('hidden_dim must be at least 1')
    if parameters['iter'] < 1:
        raise ValueError('iter must be at least 1')
    if parameters['b_iter'] < 1:
        raise ValueError('b_iter must be at least 1')
    if parameters['lr'] <= 0:
        raise ValueError('lr must be greater than 0')
    if parameters['reg'] < 0:
        raise ValueError('regularization value must be non-negative')
    if K < 1:
        raise ValueError('K must be at least 1')


def run_phase(data, users, items, seen_online, evaluate, scale):
    hits = 0
    ndcg_sum = 0.0
    total_predictions = 0
    item_ids = list(items) if evaluate else []
    item_positions = {
        item_id: position
        for position, item_id in enumerate(item_ids)
    }
    active_item_count = len(item_ids)
    if evaluate:
        unseen_items = {item_id for _, item_id in data}
        unseen_items.difference_update(item_positions)
        capacity = active_item_count + len(unseen_items)
        items_matrix = np.empty((capacity, isgd.hidden_dim))
        if item_ids:
            items_matrix[:active_item_count] = np.stack(
                [items[item_id] for item_id in item_ids]
            )
    else:
        items_matrix = np.empty((0, isgd.hidden_dim))
    next_progress = 100_000

    for interaction_count, (uid, item_id) in enumerate(data, start=1):
        user_vector = isgd.get_init(users, uid, scale)
        item_vector = isgd.get_init(items, item_id, scale)

        if evaluate:
            if item_id not in item_positions:
                item_positions[item_id] = len(item_ids)
                item_ids.append(item_id)
                items_matrix[active_item_count] = item_vector
                active_item_count += 1
            scores = np.dot(items_matrix[:active_item_count], user_vector)
            seen = seen_online.get(uid, set())
            if seen:
                seen_positions = [
                    item_positions[candidate_id]
                    for candidate_id in seen
                    if candidate_id in item_positions
                ]
                scores[seen_positions] = -np.inf

            top_k = min(K, len(item_ids))
            top_k_positions = np.argpartition(-scores, top_k - 1)[:top_k]
            item_position = item_positions[item_id]
            if item_position in top_k_positions:
                hits += 1
                item_score = scores[item_position]
                rank = int(np.count_nonzero(
                    scores[top_k_positions] > item_score
                ))
                ndcg_sum += 1.0 / np.log2(rank + 2)
            total_predictions += 1

        users[uid], items[item_id] = isgd.user_item_update(
            user_vector,
            item_vector,
        )
        if evaluate:
            items_matrix[item_positions[item_id]] = items[item_id]
        seen_online.setdefault(uid, set()).add(item_id)

        if interaction_count >= next_progress:
            logger.info(
                f'[{("VALIDATION" if evaluate else "TRAIN")}] '
                f'{interaction_count}/{len(data)} interactions'
            )
            next_progress += 100_000

    return {
        'hits': hits,
        'ndcg_sum': ndcg_sum,
        'total_predictions': total_predictions,
    }


def train_batch(data, users, items, epochs, scale):
    training_data = list(data)
    for uid, item_id in training_data:
        isgd.get_init(users, uid, scale)
        isgd.get_init(items, item_id, scale)

    for _ in range(epochs):
        np.random.shuffle(training_data)
        for uid, item_id in training_data:
            users[uid], items[item_id] = isgd.user_item_update(
                users[uid],
                items[item_id],
            )


def run_configuration(parameters):
    validate_parameters(parameters)

    isgd.hidden_dim = parameters['hidden_dim']
    isgd.reg_u = parameters['reg']
    isgd.reg_v = parameters['reg']
    isgd.lr = parameters['lr']
    isgd.iter = parameters['iter']
    isgd.k = K

    np.random.seed(RANDOM_SEED)
    isgd.np.random.seed(RANDOM_SEED)
    start = time.perf_counter()
    scale = 0.1 / np.sqrt(isgd.hidden_dim)

    cache_key = (
        parameters['hidden_dim'],
        parameters['reg'],
        parameters['lr'],
        parameters['iter'],
        parameters['b_iter'],
    )
    cached_batch = _BATCH_CACHE.get(cache_key)
    if cached_batch is None:
        users = {}
        items = {}
        train_batch(
            isgd.train_data,
            users,
            items,
            epochs=parameters['b_iter'],
            scale=scale,
        )
        _BATCH_CACHE[cache_key] = (
            {uid: vector.copy() for uid, vector in users.items()},
            {iid: vector.copy() for iid, vector in items.items()},
        )
    users = {
        uid: vector.copy()
        for uid, vector in _BATCH_CACHE[cache_key][0].items()
    }
    items = {
        iid: vector.copy()
        for iid, vector in _BATCH_CACHE[cache_key][1].items()
    }
    seen_online = {}
    if MASK_TRAIN_HISTORY:
        # Same "no repeat" protocol as FISGD: everything the user interacted
        # with during batch training is already seen at evaluation time.
        for uid, item_id in isgd.train_data:
            seen_online.setdefault(uid, set()).add(item_id)
    metrics = run_phase(
        validation_data,
        users,
        items,
        seen_online,
        evaluate=True,
        scale=scale,
    )

    total_predictions = metrics['total_predictions']
    return {
        **parameters,
        'dataset': 'datasets/ml-32m-isgd',
        'train_ratio': split_ratios['train'],
        'validation_ratio': split_ratios['validation'],
        'test_ratio': split_ratios['test'],
        'k': K,
        'seen_masked': MASK_TRAIN_HISTORY,
        'hit_rate': (
            metrics['hits'] / total_predictions
            if total_predictions else 0.0
        ),
        'ndcg': (
            metrics['ndcg_sum'] / total_predictions
            if total_predictions else 0.0
        ),
        'test_samples': total_predictions,
        'elapsed_seconds': time.perf_counter() - start,
    }


def run_worker(parameters):
    logger.info(
        f'[worker_pid={os.getpid()}] Starting '
        f'config={json.dumps(parameters, sort_keys=True, separators=(",", ":"))}'
    )
    result = run_configuration(parameters)
    result['worker_pid'] = os.getpid()
    logger.info(
        f'[worker_pid={os.getpid()}] Finished '
        f'config={json.dumps(parameters, sort_keys=True, separators=(",", ":"))}'
        f' | HR@{K}={result["hit_rate"]:.4f}'
        f' | NDCG@{K}={result["ndcg"]:.4f}'
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--workers',
        type=int,
        default=1,
        help='number of configurations to process in parallel',
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be at least 1')

    prepare_results_file()
    results = load_results()
    combinations = list(parameter_combinations())
    logger.info(f'Running {len(combinations)} parameter combinations')
    completed = {
        row['config_id']
        for row in results
        if (
            row.get('status', 'ok') == 'ok'
            and row.get('dataset') == 'datasets/ml-32m-isgd'
            and float(row.get('train_ratio', 0)) == split_ratios['train']
            and float(row.get('validation_ratio', 0)) == split_ratios['validation']
            and float(row.get('test_ratio', 0)) == split_ratios['test']
            and int(row.get('k', K)) == K
        )
    }

    if args.workers > 1:
        pending = [
            (index, parameters)
            for index, parameters in enumerate(combinations, start=1)
            if configuration_id(parameters) not in completed
        ]
        logger.info(
            f'Processing {len(pending)} configurations with '
            f'{args.workers} workers'
        )
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(run_worker, parameters): (
                    index,
                    parameters,
                )
                for index, parameters in pending
            }
            for future in as_completed(futures):
                index, parameters = futures[future]
                config_id = configuration_id(parameters)
                start = time.perf_counter()
                try:
                    result = future.result()
                    result.update({
                        'config_id': config_id,
                        'status': 'ok',
                        'error': '',
                    })
                except Exception as error:
                    logger.exception(
                        f'Configuration failed: {parameters}'
                    )
                    result = {
                        **parameters,
                        'dataset': 'datasets/ml-32m-isgd',
                        'train_ratio': split_ratios['train'],
                        'validation_ratio': split_ratios['validation'],
                        'test_ratio': split_ratios['test'],
                        'config_id': config_id,
                        'status': 'failed',
                        'error': repr(error),
                        'hit_rate': '',
                        'ndcg': '',
                        'test_samples': '',
                        'elapsed_seconds': time.perf_counter() - start,
                    }

                append_result(result)
                results.append(result)
                completed.add(config_id)
                if result['status'] == 'ok':
                    logger.info(
                        f"[worker_pid={result.get('worker_pid', 'unknown')}] "
                        f"[{index}/{len(combinations)}] "
                        f"HR@{K}={result['hit_rate']:.4f} | "
                        f"NDCG@{K}={result['ndcg']:.4f}"
                    )

    for index, parameters in enumerate(combinations, start=1):
        config_id = configuration_id(parameters)
        if config_id in completed:
            logger.info(f'[{index}/{len(combinations)}] already completed; skipping')
            continue

        logger.info(f'[{index}/{len(combinations)}] {parameters}')
        start = time.perf_counter()
        try:
            result = run_configuration(parameters)
            result.update({
                'config_id': config_id,
                'status': 'ok',
                'error': '',
            })
        except Exception as error:
            logger.exception(f'Configuration failed: {parameters}')
            result = {
                **parameters,
                'dataset': 'datasets/ml-32m-isgd',
                'train_ratio': split_ratios['train'],
                'validation_ratio': split_ratios['validation'],
                'test_ratio': split_ratios['test'],
                'config_id': config_id,
                'status': 'failed',
                'error': repr(error),
                'hit_rate': '',
                'ndcg': '',
                'test_samples': '',
                'elapsed_seconds': time.perf_counter() - start,
            }

        append_result(result)
        results.append(result)
        if result['status'] == 'ok':
            completed.add(config_id)
            logger.info(
                f"  HR@{K}={result['hit_rate']:.4f} | "
                f"NDCG@{K}={result['ndcg']:.4f}"
            )

    successful_results = [
        result for result in results
        if (
            result.get('status', 'ok') == 'ok'
            and result.get('dataset') == 'datasets/ml-32m-isgd'
            and float(result.get('train_ratio', 0)) == split_ratios['train']
            and float(result.get('validation_ratio', 0)) == split_ratios['validation']
            and float(result.get('test_ratio', 0)) == split_ratios['test']
            and int(result.get('k', K)) == K
        )
    ]
    successful_results.sort(
        key=lambda result: (float(result['ndcg']), float(result['hit_rate'])),
        reverse=True,
    )
    logger.info(f'Results saved incrementally to {results_path()}')

    if successful_results:
        best = successful_results[0]
        logger.info(
            f"Best configuration: HR@{K}={float(best['hit_rate']):.4f} | "
            f"NDCG@{K}={float(best['ndcg']):.4f} | "
            f"parameters={{{', '.join(f'{key}={best[key]}' for key in PARAM_GRID)}}}"
        )
    return results


if __name__ == '__main__':
    main()
