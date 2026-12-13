"""Train-only temporal EDA for CDTN; run from repository root."""
import argparse
from pathlib import Path
import duckdb

def run(source, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(source).glob("part_*.parquet"))
    if not files:
        raise FileNotFoundError(source)
    con = duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=2")
    con.from_parquet([str(p) for p in files]).create_view("events")
    # Exclude tied timestamps from directional transitions: order is unknown.
    con.execute("""CREATE TEMP VIEW pairs AS
      WITH grouped AS (
        SELECT user_id, timestamp, min(behavior) AS behavior, count(*) AS n
        FROM events GROUP BY user_id, timestamp
      ), ordered AS (
        SELECT *, lag(timestamp) OVER w AS prev_ts,
          lag(behavior) OVER w AS prev_behavior, lag(n) OVER w AS prev_n
        FROM grouped WINDOW w AS (PARTITION BY user_id ORDER BY timestamp)
      )
      SELECT *, timestamp-prev_ts AS gap_seconds FROM ordered
      WHERE prev_ts IS NOT NULL""")
    queries = {
      "behavior_transition": """SELECT prev_behavior, behavior, count(*) AS transitions
        FROM pairs WHERE n=1 AND prev_n=1 GROUP BY 1,2 ORDER BY 1,2""",
      "temporal_intervals": """SELECT count(*) AS intervals, min(gap_seconds) AS min_seconds,
        approx_quantile(gap_seconds, 0.5) AS median_seconds,
        approx_quantile(gap_seconds, 0.9) AS p90_seconds, max(gap_seconds) AS max_seconds FROM pairs""",
      "transition_coverage": """SELECT count(*) AS adjacent_groups,
        count(*) FILTER (WHERE n=1 AND prev_n=1) AS eligible_groups FROM pairs"""
    }
    for name, query in queries.items():
        frame = con.execute(query).df()
        frame.to_csv(output / (name + ".csv"), index=False)
        print(name, frame.to_string(index=False))
    con.close()

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="data/kaggle-cache/datasets/huy2008/dataset-trainvalidationtest/versions/1/taobao_temporal_split/train")
    p.add_argument("--output", default="outputs/cdtn_temporal_eda")
    a = p.parse_args()
    run(a.source, a.output)
