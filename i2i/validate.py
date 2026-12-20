from pathlib import Path

import duckdb


def validate(folder, output):
    output = Path(output)
    if (output / "answer.csv").stat().st_size > 5_000_000:
        raise ValueError("The Stepik file exceeds 5 MB")
    with duckdb.connect() as db:
        db.execute(
            "SET threads=5; SET memory_limit='4GB'; SET enable_progress_bar=false"
        )
        for table in ("catalog", "history", "requests", "requests_extra"):
            db.read_parquet(str(Path(folder) / (table + ".parquet"))).create_view(table)
        for suffix in ("", "_extra"):
            path = output / ("answer" + suffix + ".csv")
            with path.open(encoding="utf-8") as f:
                if f.readline() != "request_id,item_ids\n":
                    raise ValueError("CSV header")
            db.read_csv(str(path), header=True, all_varchar=True).create_view(
                "answer" + suffix
            )
            n, unique, wrong = db.sql(f"""
                SELECT count(*), count(DISTINCT a.request_id),count(*) FILTER (
                    WHERE a.request_id IS NULL OR r.request_id IS NULL OR
                    NOT regexp_full_match(coalesce(a.item_ids,''),'(-?[0-9]+( -?[0-9]+){{0,9}})?'))
                FROM requests{suffix} r FULL OUTER JOIN answer{suffix} a USING(request_id)
            """).fetchall()[0]
            if n != unique or wrong:
                raise ValueError(f"Incorrect request ids or syntax {suffix}")
        if db.sql("SELECT * FROM requests EXCEPT SELECT * FROM requests_extra LIMIT 1").fetchall():
            raise ValueError("Main requests are not a subset of extended requests")
        if db.sql("""
            SELECT 1 FROM requests_extra r LEFT JOIN catalog c ON c.item_id=r.anchor_item_id
            WHERE c.item_id IS NULL OR c.microcat_id IS NULL OR c.region_id IS NULL LIMIT 1
        """).fetchall():
            raise ValueError("Invalid anchor metadata")
        if db.sql("SELECT * FROM answer EXCEPT SELECT * FROM answer_extra").fetchall():
            raise ValueError("Mismatched predictions between the two files")
        db.execute("""
        CREATE TEMP TABLE contacts AS
        SELECT DISTINCT user_id, item_id FROM history
        WHERE event_type='first_text_message' AND event_time_offset_us<=0;
        CREATE TEMP TABLE q AS
        SELECT request_id AS rid,user_id AS u,anchor_item_id AS a,microcat_id AS mc,region_id AS rg,
               coalesce(item_ids,'') AS ids
        FROM requests_extra JOIN answer_extra USING(request_id)
        JOIN catalog c ON c.item_id=anchor_item_id;
        CREATE TEMP TABLE recs AS
        SELECT rid,u,a,mc,rg,unnest(string_split(ids,' '))::INTEGER AS i FROM q WHERE ids<>'';
        """)
        bad = db.sql("""
            SELECT count(*) FROM recs r LEFT JOIN catalog c ON c.item_id=r.i
            LEFT JOIN contacts m ON m.user_id=r.u AND m.item_id=r.i
            WHERE i=a OR c.item_id IS NULL OR c.microcat_id IS DISTINCT FROM r.mc
                OR c.region_id IS DISTINCT FROM r.rg OR m.item_id IS NOT NULL
        """).fetchall()[0][0]
        if bad:
            raise ValueError(f"Invalid candidates: {bad}")
        bad_length = db.sql("""
            WITH sizes AS (
                SELECT microcat_id AS mc,region_id AS rg,count(*) AS total FROM catalog GROUP BY mc,rg
            ), blocked AS (
                SELECT q.rid,count(*) AS n FROM q JOIN contacts h ON h.user_id=q.u
                JOIN catalog c ON c.item_id=h.item_id AND c.region_id=q.rg AND c.microcat_id=q.mc
                WHERE h.item_id<>q.a GROUP BY q.rid
            ), provided AS (
                SELECT rid,count(*) AS n,count(DISTINCT i) AS uniq FROM recs GROUP BY rid
            )
            SELECT count(*) FROM q JOIN sizes s USING(mc,rg)
            LEFT JOIN blocked b USING(rid) LEFT JOIN provided p USING(rid)
            WHERE coalesce(p.n,0)<>least(10,s.total-1-coalesce(b.n,0)) OR p.n<>p.uniq
        """).fetchall()[0][0]
        if bad_length:
            raise ValueError(f"Wrong lengths or duplicates: {bad_length}")
