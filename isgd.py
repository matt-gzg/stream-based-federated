import time
import numpy as np
import logging
from params import *
from load_isgd_cache import (train_data, test_data)
from logs_paths import output_path

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s',
    handlers=[
        logging.FileHandler(output_path('isgd', 'isgd.log'), mode='w'),
    ]
)
logger = logging.getLogger(__name__)

def user_item_update(user_vector, item_vector):
    p_ui = 1.0
    for _ in range(iter):
        error = p_ui - np.dot(user_vector, item_vector)
        grad_user = -2 * error * item_vector + 2 * reg_u * user_vector
        grad_item = -2 * error * user_vector + 2 * reg_v * item_vector
        user_vector = user_vector - lr * grad_user
        item_vector = item_vector - lr * grad_item
    return user_vector, item_vector

def get_init(matrix, key, scale):
    if key not in matrix:
        matrix[key] = scale * np.random.randn(hidden_dim)
    return matrix[key]

def process_iter(users, items, seen_online, uid, item_id, evaluate, scale):
    hit = None
    hit_rate_time = 0.0

    user_vector = get_init(users, uid, scale)
    item_vector = get_init(items, item_id, scale)

    if evaluate:
        eval = time.perf_counter()

        item_ids = list(items.keys())
        items_stack = np.stack([items[iid] for iid in item_ids])
        p = np.dot(items_stack, user_vector)
        seen = seen_online.get(uid, set())
        if seen:
            seen_pos = [pos for pos, iid in enumerate(item_ids) if iid in seen]
            p[seen_pos] = -np.inf
        kk = min(k, len(item_ids))
        topk_pos = np.argpartition(-p, kk-1)[:kk]
        topk_items = {item_ids[pos] for pos in topk_pos}
        hit = item_id in topk_items
        hit_rate_time = time.perf_counter() - eval

    new_user_vector, new_item_vector = user_item_update(user_vector, item_vector)
    users[uid] = new_user_vector
    items[item_id] = new_item_vector

    seen_online.setdefault(uid, set()).add(item_id)

    return hit, hit_rate_time


def run_phase(data, phase, evaluate, users, items, seen_online, scale, time_dataset,
              collect_history=False):
    logger.info(f'[{phase}] starting | Time={time.perf_counter() - time_dataset:.2f}s')
    hits = 0
    ndcg_sum = 0.0
    total_predictions = 0
    total_hit_rate_time = 0.0
    hit_history = []
    ndcg_history = []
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
        items_matrix = np.empty((capacity, hidden_dim))
        if item_ids:
            items_matrix[:active_item_count] = np.stack(
                [items[item_id] for item_id in item_ids]
            )
    else:
        items_matrix = np.empty((0, hidden_dim))

    phase_start = time.perf_counter()

    for uid, item_id in data:
        user_vector = get_init(users, uid, scale)
        item_vector = get_init(items, item_id, scale)
        hit = None
        hit_rate_time = 0.0
        ndcg = 0.0

        if evaluate:
            eval_start = time.perf_counter()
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

            top_k = min(k, len(item_ids))
            top_k_positions = np.argpartition(-scores, top_k - 1)[:top_k]
            item_position = item_positions[item_id]
            hit = item_position in top_k_positions
            if hit:
                rank = int(np.count_nonzero(
                    scores[top_k_positions] > scores[item_position]
                ))
                ndcg = 1.0 / np.log2(rank + 2)
            hit_rate_time = time.perf_counter() - eval_start

        users[uid], items[item_id] = user_item_update(
            user_vector,
            item_vector,
        )
        if evaluate:
            items_matrix[item_positions[item_id]] = items[item_id]
        seen_online.setdefault(uid, set()).add(item_id)

        if evaluate:
            if hit:
                hits += 1
            ndcg_sum += ndcg
            total_predictions += 1
            total_hit_rate_time += hit_rate_time
            if collect_history:
                hit_history.append(1 if hit else 0)
                ndcg_history.append(float(ndcg))
    logger.info(f'[{phase}] Finished | Time={time.perf_counter() - phase_start:.2f}s')
    if evaluate:
        logger.info(f'HR@{k}: {hits / total_predictions:.4f}')
        logger.info(f'NDCG@{k}: {ndcg_sum / total_predictions:.4f}')
        logger.info(f'Hit Rate Total Time: {total_hit_rate_time:.4f}s')
        logger.info(f'Hit Rate Avg Time: {total_hit_rate_time / total_predictions:.6f}s')
        logger.info(f'NDCG Total: {ndcg_sum:.4f}')
    return {
        'hits': hits,
        'ndcg_sum': ndcg_sum,
        'total_predictions': total_predictions,
        'hit_history': hit_history,
        'ndcg_history': ndcg_history,
    }

def main():
    np.random.seed(42)
    time_dataset = time.perf_counter()

    scale = 0.1 / np.sqrt(hidden_dim)

    users = {}
    items = {}
    seen_online = {}

    run_phase(train_data, 'TRAIN', evaluate=False, users=users, items=items, seen_online=seen_online, scale=scale, time_dataset=time_dataset)
    run_phase(test_data, 'TEST', evaluate=True, users=users, items=items, seen_online=seen_online, scale=scale, time_dataset=time_dataset)

    logger.info(f'Total Time: {time.perf_counter() - time_dataset:.4f} seconds')
    logger.info(f'Total Users Seen: {len(users)} | Total Items Seen: {len(items)}')

if __name__ == '__main__':
    logger.info(
        f'\n'
        f'hidden_dim: {hidden_dim} | reg: {reg_u} | lr: {lr} | iter: {iter}\n'
        f'Dataset size: {len(train_data) + len(test_data)} | Train size: {len(train_data)} | Test size: {len(test_data)}'
    )

    main()