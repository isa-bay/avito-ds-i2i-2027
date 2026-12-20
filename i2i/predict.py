import csv
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from tempfile import TemporaryDirectory
from pathlib import Path

import duckdb
import numpy as np
from catboost import CatBoostRanker

from i2i.batches import get_features
from i2i.features import NAMES
from i2i.prepare import PARTS
from i2i.validate import validate


def rank_batch(shard, work, model_path):
    model = CatBoostRanker().load_model(str(model_path))
    if model.feature_names_ != NAMES:
        raise ValueError("Unexpected feature order")
    x, ids, _, ptr, _, requests = get_features(work, shard, 0)
    scores = model.predict(x, thread_count=1)
    rows = []
    for rid, lo, hi in zip(requests, ptr[:-1], ptr[1:]):
        best = lo + np.argsort(-scores[lo:hi], kind="stable")[:10]
        rows.append((rid, " ".join(map(str, ids[best].tolist()))))
    return rows


def predict(data, work, output, model_path, jobs):
    with duckdb.connect() as db:
        queries = db.read_parquet(str(data / "requests.parquet")).select("request_id")
        main = {rid for (rid,) in queries.fetchall()}

    # Обе выдачи строятся за один проход. Заменяем файлы только после проверки.
    with TemporaryDirectory(dir=output) as temp:
        dest = Path(temp)
        with (
            (dest / "answer.csv").open("w", encoding="utf-8", newline="") as a,
            (dest / "answer_extra.csv").open("w", encoding="utf-8", newline="") as b,
            ProcessPoolExecutor(max_workers=jobs) as pool,
        ):
            small, large = (csv.writer(f, lineterminator="\n") for f in (a, b))
            for writer in (small, large):
                writer.writerow(["request_id", "item_ids"])
            batches = pool.map(rank_batch, range(PARTS), repeat(work), repeat(model_path))
            for i, rows in enumerate(batches, 1):
                large.writerows(rows)
                small.writerows(row for row in rows if row[0] in main)
                if i % 8 == 0:
                    print(f"{i}/{PARTS}", flush=True)

        validate(data, dest)
        for name in ("answer.csv", "answer_extra.csv"):
            (dest / name).replace(output / name)
