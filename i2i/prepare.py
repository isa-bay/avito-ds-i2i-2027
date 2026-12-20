from pathlib import Path

import duckdb

PARTS = 64


def split_groups(db):
    groups = db.sql("""
        SELECT mc, rg, count(*) AS n
        FROM queries GROUP BY mc, rg ORDER BY n DESC, mc, rg
    """).fetchall()

    # Все объявления одной группы нужны в одной части. Крупные группы раздаём первыми.
    loads = [0] * PARTS
    mapping = []
    for mc, region, n in groups:
        part = min(range(PARTS), key=loads.__getitem__)
        mapping.append((mc, region, part))
        loads[part] += n

    db.execute("CREATE TEMP TABLE mapping(mc INTEGER, rg INTEGER, s INTEGER)")
    db.executemany("INSERT INTO mapping VALUES (?, ?, ?)", mapping)


def partition(db, path, sql):
    dest = str(path.resolve()).replace("'", "''")
    db.execute(f"""
        COPY ({sql}) TO '{dest}'
        (FORMAT parquet, PARTITION_BY (s), COMPRESSION snappy, ROW_GROUP_SIZE 65536)
    """)


def prepare(data, work, historical=False, inference=True):
    work = Path(work)
    with duckdb.connect() as db:
        db.execute("SET threads=5; SET memory_limit='4GB'; SET preserve_insertion_order=false")
        db.execute("SET temp_directory=?", [str(work / "spill")])
        for name in ("catalog", "requests_extra", "history"):
            db.read_parquet(str(data / f"{name}.parquet")).create_view(name)

        db.execute("""
            CREATE TEMP TABLE queries AS
                SELECT request_id AS rid, user_id AS u, anchor_item_id AS a,
                       (anchor_view_offset_us // 1000000)::INT AS ta,
                       microcat_id AS mc, region_id AS rg, location_id AS loc
                FROM requests_extra LEFT JOIN catalog ON anchor_item_id = item_id;

            CREATE TEMP VIEW events AS
                SELECT user_id AS u, item_id AS i,
                       (event_time_offset_us // 1000000)::INT AS t,
                       CASE event_type
                           WHEN 'view' THEN 0
                           WHEN 'favorite' THEN 1
                           WHEN 'first_text_message' THEN 2
                           ELSE error('Unexpected event type')
                       END::UTINYINT AS k,
                       microcat_id AS mc, region_id AS rg, location_id AS loc
                FROM history WHERE event_time_offset_us <= 0;
        """)
        if db.sql("SELECT 1 FROM queries WHERE mc IS NULL OR rg IS NULL OR ta > 0 LIMIT 1").fetchall():
            raise ValueError("Invalid anchor metadata or time")
        split_groups(db)

        if historical:
            partition(db, work / "hist", "SELECT * FROM events JOIN mapping USING (mc, rg)")
        if inference:
            partition(db, work / "test", "SELECT * FROM queries JOIN mapping USING (mc, rg)")
            db.execute("""
                CREATE TEMP TABLE items AS
                SELECT item_id AS i, mc, rg, location_id AS loc, s
                FROM catalog JOIN mapping ON microcat_id = mc AND region_id = rg
            """)
            partition(db, work / "items", "SELECT * FROM items")
            # Для фильтра контактов важен ID, даже если у объявления сменился регион.
            partition(db, work / "live", """
                SELECT u, i, t, k, s FROM events JOIN items USING (i)
            """)
