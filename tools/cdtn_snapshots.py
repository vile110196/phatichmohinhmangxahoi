"""Export incremental multi-behavior graph snapshots from Train only."""
import argparse
from pathlib import Path
import duckdb

def run(source, output):
    files=sorted(Path(source).glob("part_*.parquet"))
    if not files: raise FileNotFoundError(source)
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    con=duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=2")
    con.from_parquet([str(p) for p in files]).create_view("events")
    n, bad=con.execute("SELECT count(*), count(*) FILTER (WHERE user_id IS NULL OR item_id IS NULL OR timestamp IS NULL OR behavior IS NULL OR behavior NOT IN ('pv','fav','cart','buy')) FROM events").fetchone()
    if not n or bad: raise ValueError("Empty or invalid Train events")
    for hours in (6,12,24):
        width=hours*3600
        # UTC+8 aligned buckets; event belongs to exactly one incremental snapshot.
        query=f"""SELECT user_id,item_id,behavior,timestamp,
          CAST(floor((timestamp+28800)/{width}) AS BIGINT)*{width}-28800 AS snapshot_start
          FROM events"""
        folder=out/f"{hours}h"; folder.mkdir(exist_ok=True)
        target=str(folder/"edges.parquet").replace("'","''")
        con.execute(f"COPY ({query}) TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD)")
        con.read_parquet(str(folder/"edges.parquet")).create_view("edges",replace=True)
        count,invalid=con.execute(f"SELECT count(*),count(*) FILTER (WHERE timestamp<snapshot_start OR timestamp>=snapshot_start+{width}) FROM edges").fetchone()
        assert count==n and invalid==0
        con.execute("SELECT snapshot_start,behavior,count(*) AS events FROM edges GROUP BY 1,2 ORDER BY 1,2").df().to_csv(folder/"manifest.csv",index=False)
        print(hours,count)
    con.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--source",default="data/kaggle-cache/datasets/huy2008/dataset-trainvalidationtest/versions/1/taobao_temporal_split/train")
    p.add_argument("--output",default="outputs/cdtn_snapshots")
    a=p.parse_args();run(a.source,a.output)
