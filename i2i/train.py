from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
from catboost import CatBoostRanker, Pool

from i2i.batches import get_features
from i2i.features import DAY, NAMES
from i2i.prepare import PARTS


def sample(work, day, shard):
    x, _, y, ptr, targets, _ = get_features(work, shard, -day * DAY)
    sizes = np.diff(ptr)
    if day > 1:
        # Для PairLogit нужна пара с разными метками. На валидации оставляем все запросы.
        hits = np.diff(np.r_[0, y.cumsum(dtype=np.int64)][ptr])
        keep = (hits > 0) & (hits < sizes)
        mask = np.repeat(keep, sizes)
        return x[mask], y[mask], sizes[keep], targets[keep]
    return x, y, sizes, targets


def dataset(work, days, jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches = pool.map(sample, repeat(work), np.repeat(days, PARTS), list(range(PARTS)) * len(days))
        return tuple(np.concatenate(parts) for parts in zip(*batches))


def metrics(scores, y, sizes, targets):
    discount = 1 / np.log2(2 + np.arange(10))
    ideal = np.cumsum(discount)[np.minimum(targets, 10) - 1]
    end = sizes.cumsum()
    dcg = np.zeros(len(targets))
    hits = np.diff(np.r_[0, y.cumsum(dtype=np.int64)][np.r_[0, end]])
    for q, (lo, hi) in enumerate(zip(end - sizes, end)):
        top = np.argsort(-scores[lo:hi], kind="stable")[:10]
        dcg[q] = np.dot(discount[:len(top)], y[lo:hi][top])
    return {"Recall@100": float(np.mean(hits / targets)), "NDCG@10": float(np.mean(dcg / ideal))}


def train(work, output, jobs):
    x, y, sizes, _ = dataset(work, [4, 3, 2], jobs)
    pool = Pool(x, y, group_id=np.repeat(np.arange(len(sizes)), sizes), feature_names=NAMES)
    model = CatBoostRanker(
        loss_function="PairLogit",
        iterations=210,
        learning_rate=0.075,
        depth=7,
        l2_leaf_reg=3.0,
        random_seed=42,
        allow_writing_files=False,
        thread_count=5,
        verbose=70,
    )
    model.fit(pool)
    path = output / "model.cbm"
    model.save_model(str(path))
    return path


def evaluate(work, model_path, jobs):
    x, y, sizes, targets = dataset(work, [1], jobs)
    model = CatBoostRanker().load_model(str(model_path))
    print(f"Запросов: {len(sizes)}, целевых объявлений: {targets.sum()}")
    print("До ранжирования", metrics(x[:, NAMES.index("candidate_score")], y, sizes, targets))
    print("PairLogit", metrics(model.predict(x), y, sizes, targets))
