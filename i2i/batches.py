from pathlib import Path

import duckdb
import numpy as np

from i2i.features import DAY, aggregate, retrieve


def codes(a, b):
    # Сохраняем знаковые 32-битные ключи в двух половинах int64.
    return (a.astype(np.int64) << 32) | (b.astype(np.int64) & 0xFFFFFFFF)


def factor(keys):
    return np.unique(keys, return_inverse=True)[1].astype(np.int32)


def item_index(catalog, ids):
    # Каталог отсортирован по item_id в обоих срезах.
    index = np.searchsorted(catalog, ids).astype(np.int32)
    if np.any(index == len(catalog)) or not np.array_equal(catalog[index], ids):
        raise ValueError("Unknown item_id")
    return index


def ptr(ids, size=None):
    counts = np.bincount(ids, minlength=size or 0)
    return np.r_[np.int64(0), counts.cumsum()]


def sort_keys(ids, key):
    return np.lexsort((key, ids)).astype(np.int32)


def snapshot(folder, shard, cut):
    with duckdb.connect() as db:
        db.execute("SET threads=2;SET memory_limit='2GB';SET enable_progress_bar=false")

        def table(name):
            db.read_parquet(
                str(Path(folder) / name / f"s={shard}" / "*.parquet")
            ).create_view(name)

        if cut == 0:
            for name in ["items", "test", "live"]:
                table(name)
            cat = db.execute("SELECT i,mc,rg,loc FROM items ORDER BY i").fetchnumpy()
            q = db.execute("SELECT rid,u,a,ta FROM test ORDER BY rid").fetchnumpy()
            h = db.execute("SELECT u,i,t,k FROM live").fetchnumpy()
            target = np.empty(0, np.int32)
            yp = np.zeros(len(q["u"]) + 1, np.int64)
        else:
            table("hist")
            db.execute(f"""
            CREATE TEMP TABLE pre AS SELECT u,i,t-({cut}) AS t,k,mc,rg,loc
                FROM hist WHERE t<={cut};
            CREATE TEMP TABLE past AS
                SELECT i,mc,rg,loc FROM pre
                QUALIFY row_number() OVER (PARTITION BY i ORDER BY t DESC,mc,rg,loc)=1;
            CREATE TEMP TABLE labeled AS
                WITH a AS (
                    SELECT u,i AS a,t AS ta,mc,rg FROM pre
                    WHERE k=0 AND t>=-21600
                    QUALIFY row_number() OVER (PARTITION BY u,mc,rg ORDER BY t DESC,i)=1
                ), future AS (
                    SELECT DISTINCT u,i FROM hist
                    ANTI JOIN (SELECT u,i FROM pre WHERE k=2) USING(u,i)
                    WHERE t>{cut} AND t<={cut + DAY} AND k=2
                )
                SELECT a.u,a.a,a.ta,f.i FROM a JOIN future f ON a.u=f.u AND a.a<>f.i
                JOIN past c ON c.i=f.i AND c.mc=a.mc AND c.rg=a.rg
                JOIN past d ON a.a=d.i AND d.mc=a.mc AND d.rg=a.rg;
            """)
            cat = db.execute("SELECT i,mc,rg,loc FROM past ORDER BY i").fetchnumpy()
            q = db.execute(
                "SELECT u,a,ta,count(*) AS n FROM labeled GROUP BY u,a,ta ORDER BY u,a"
            ).fetchnumpy()
            h = db.execute("SELECT u,i,t,k FROM pre").fetchnumpy()
            target = db.execute("SELECT i FROM labeled ORDER BY u,a,i").fetchnumpy()[
                "i"
            ]
            yp = np.r_[np.int64(0), q["n"].cumsum()]
    return cat, h, q, target, yp


def get_features(folder, shard, cut):
    cat, h, q, target, yp = snapshot(folder, shard, cut)
    raw = cat["i"]
    item = item_index(raw, h["i"])
    qa = item_index(raw, q["a"])
    target = item_index(raw, target)
    g = factor(codes(cat["mc"], cat["rg"]))
    loc = factor(codes(g, cat["loc"]))
    # При совпадении времени сортируем события разных покупателей по ID.
    buyers = factor(np.r_[codes(g[item], h["u"]), codes(g[qa], q["u"])])
    user = buyers[: len(item)]
    qu = buyers[len(item) :]
    up = ptr(user, int(buyers.max()) + 1)
    t, k = h["t"], h["k"]
    del h, cat
    order = np.lexsort((k, item, t, user))
    item, t, k, user = (np.ascontiguousarray(v[order]) for v in (item, t, k, user))
    del order
    # up и ip задают границы событий покупателя и объявления соответственно.
    byitem = sort_keys(item, t)
    ip = ptr(item, len(raw))
    stats = aggregate(item, t, k, user, len(raw))
    hot = sort_keys(g, -stats[:, 15])
    local = sort_keys(loc, -stats[:, 15])
    x, ids, y, qp = retrieve(
        item,
        t,
        k,
        user,
        up,
        byitem,
        ip,
        loc,
        g,
        stats,
        hot,
        ptr(g),
        local,
        ptr(loc),
        qu,
        qa,
        q["ta"],
        target,
        yp,
    )
    return x, raw[ids], y, qp, np.diff(yp), q.get("rid")
