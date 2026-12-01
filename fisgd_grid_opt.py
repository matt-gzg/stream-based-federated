import csv
import itertools
import json
import logging
import os
import time

import numpy as np

os.environ.setdefault('FISGD_LOG_MODE', 'a')

import fisgd_optimized as fisgd
from logs_paths import output_path
from params import dataset as DATASET


logger = logging.getLogger('fisgd_grid')
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    file_handler = logging.FileHandler(
        output_path('fisgd_grid', 'fisgd_grid.log'),
        mode='a',
    )
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s | %(process)d | %(levelname)s | %(message)s'
    ))
    logger.addHandler(file_handler)


PARAM_GRID = {
    'hidden_dim': [180],
    'reg': [0.70],
    'lr': [0.55],
    'iter': [10],
    'b_iter': [1],
    'aggregations': [1],
}

# PARAM_GRID = {
#     'hidden_dim': [100],
#     'reg': [0.5],
#     'lr': [0.7],
#     'iter': [5],
#     'b_iter': [1],
#     'aggregations': [5000],
# }

RANDOM_SEED = 42
K = 20
PARAMETER_NAMES = list(PARAM_GRID)
RESULT_FIELDS = [
    'config_id',
    *PARAMETER_NAMES,
    'dataset',
    'k',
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
        'dataset': DATASET,
        'train_ratio': fisgd.train_ratio,
        'validation_ratio': fisgd.validation_ratio,
        'test_ratio': fisgd.test_ratio,
    }
    return json.dumps(experiment, sort_keys=True, separators=(',', ':'))


def normalized_parameters(row):
    parameters = {}
    for name in PARAMETER_NAMES:
        expected_type = type(PARAM_GRID[name][0])
        parameters[name] = expected_type(row[name])
    return parameters


def results_path():
    return output_path('fisgd_grid', 'grid_results_opt.csv')


def load_results():
    path = results_path()
    if not path.exists():
        return []

    with path.open(newline='') as result_file:
        rows = list(csv.DictReader(result_file))

    for row in rows:
        if not all(row.get(name) for name in PARAMETER_NAMES):
            continue
        row.setdefault('status', 'ok')
        row.setdefault('error', '')
        row.setdefault('dataset', '')
        if not row.get('config_id'):
            row['config_id'] = configuration_id(normalized_parameters(row))
    return rows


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
    path = results_path()
    with path.open('a', newline='') as result_file:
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
    if parameters['aggregations'] < 1:
        raise ValueError('aggregations must be at least 1')
    if K < 1:
        raise ValueError('K must be at least 1')
    if parameters['lr'] <= 0:
        raise ValueError('lr must be greater than 0')
    if parameters['reg'] < 0:
        raise ValueError('regularization value must be non-negative')


def run_configuration(parameters, collect_history=False):
    validate_parameters(parameters)
    logger.info(
        f'[config] starting seed={RANDOM_SEED} '
        f'{json.dumps(parameters, sort_keys=True)}'
    )

    for name, value in parameters.items():
        if name != 'reg':
            setattr(fisgd, name, value)
    fisgd.reg_u = parameters['reg']
    fisgd.reg_v = parameters['reg']
    fisgd.k = K

    np.random.seed(RANDOM_SEED)
    fisgd.np.random.seed(RANDOM_SEED)
    start = time.perf_counter()

    users_init, items_global = fisgd.init_global_model(fisgd.train_data)
    items_global = fisgd.train_batch(
        users_init,
        items_global,
        fisgd.train_data,
        epochs=parameters['b_iter'],
    )

    _, items_global, _, _, metrics = fisgd.incremental_phase(
        items_global,
        fisgd.validation_data,
        phase='VALIDATION',
        evaluate=True,
        collect_history=collect_history,
        seen_history=fisgd.train_data,
    )

    total_predictions = metrics['total_predictions']
    hit_rate = metrics['hits'] / total_predictions if total_predictions else 0.0
    ndcg = metrics['ndcg_sum'] / total_predictions if total_predictions else 0.0
    elapsed = time.perf_counter() - start
    logger.info(
        f'[config] finished seed={RANDOM_SEED} '
        f'{json.dumps(parameters, sort_keys=True)} | '
        f'HR@{K}={hit_rate:.4f} | NDCG@{K}={ndcg:.4f} | '
        f'samples={total_predictions} | elapsed={elapsed:.1f}s'
    )

    return {
        **parameters,
        'dataset': DATASET,
        'k': K,
        'hit_rate': hit_rate,
        'ndcg': ndcg,
        'test_samples': total_predictions,
        'elapsed_seconds': elapsed,
        'hit_history': metrics['hit_history'],
        'ndcg_history': metrics['ndcg_history'],
    }


def main():
    prepare_results_file()
    results = load_results()
    combinations = list(parameter_combinations())
    logger.info(f'Running {len(combinations)} parameter combinations')
    completed = {
        row['config_id']
        for row in results
        if (
            row.get('status', 'ok') == 'ok'
            and row.get('dataset') == DATASET
            and int(row.get('k', K)) == K
        )
    }
    best_live = None
    best_live_metrics = None

    for index, parameters in enumerate(combinations, start=1):
        config_id = configuration_id(parameters)
        if config_id in completed:
            logger.info(f'[{index}/{len(combinations)}] already completed; skipping')
            continue

        logger.info(f'[{index}/{len(combinations)}] {parameters}')
        start = time.perf_counter()
        try:
            result = run_configuration(parameters, collect_history=True)
            result.update({
                'config_id': config_id,
                'status': 'ok',
                'error': '',
            })
        except Exception as error:
            logger.exception(f'Configuration failed: {parameters}')
            result = {
                **parameters,
                'dataset': DATASET,
                'config_id': config_id,
                'status': 'failed',
                'error': repr(error),
                'hit_rate': '',
                'ndcg': '',
                'test_samples': '',
                'elapsed_seconds': time.perf_counter() - start,
            }

        append_result(result)
        history_result = {
            key: value
            for key, value in result.items()
            if key not in ('hit_history', 'ndcg_history')
        }
        results.append(history_result)
        if result['status'] == 'ok':
            completed.add(config_id)
            logger.info(
                f"  HR@{K}={result['hit_rate']:.4f} | "
                f"NDCG@{K}={result['ndcg']:.4f}"
            )
            if (
                best_live is None
                or (
                    float(result['ndcg']),
                    float(result['hit_rate']),
                ) > (
                    float(best_live['ndcg']),
                    float(best_live['hit_rate']),
                )
            ):
                best_live = history_result
                best_live_metrics = result

    successful_results = [
        result for result in results
        if (
            result.get('status', 'ok') == 'ok'
            and result.get('dataset') == DATASET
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
        if (
            best_live is not None
            and best.get('config_id') == best_live.get('config_id')
        ):
            fisgd.plot_metrics(
                best_live_metrics['hit_history'],
                best_live_metrics['ndcg_history'],
                fisgd.win,
            )
            logger.info(
                f'Moving-average plot saved to '
                f'{output_path("fisgd", "fisgd_metrics.png")}'
            )
    return results


if __name__ == '__main__':
    main()
