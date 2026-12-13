import json
from pathlib import Path
import duckdb

def main():
    base=Path("data/kaggle-cache/datasets/huy2008")
    raw=base/"taobao-00/versions/1/UserBehavior.csv"
    clean=base/"taobao-clean/versions/1/taobao_clean"
    splits=base/"dataset-trainvalidationtest/versions/1/taobao_temporal_split"
    out=Path("outputs/cdtn_verification");out.mkdir(parents=True,exist_ok=True)
    con=duckdb.connect()
    con.execute("SET memory_limit='2GB'")
    con.execute("SET threads=2")
    raw_count=0
    with raw.open("rb") as f:
        for line in f:
            if line.strip(): raw_count+=1
    report={"raw_rows":raw_count,"splits":{}}
    assert raw_count==100150807
    for name,folder,expected,start,end in [
        ("clean",clean,100095231,"2017-11-25","2017-12-04"),
        ("train",splits/"train",61795767,"2017-11-25","2017-12-01"),
        ("validation",splits/"validation",10859436,"2017-12-01","2017-12-02"),
        ("test",splits/"test",27440028,"2017-12-02","2017-12-04")]:
        con.from_parquet([str(p) for p in sorted(folder.glob("part_*.parquet"))]).create_view("events",replace=True)
        rows,bad=con.execute("""SELECT count(*),count(*) FILTER (WHERE user_id IS NULL OR item_id IS NULL OR timestamp IS NULL OR behavior IS NULL OR behavior NOT IN ('pv','fav','cart','buy') OR timestamp+28800 < epoch(CAST(? AS TIMESTAMP)) OR timestamp+28800 >= epoch(CAST(? AS TIMESTAMP))) FROM events""",[start,end]).fetchone()
        counts=dict(con.execute("SELECT behavior,count(*) FROM events GROUP BY behavior").fetchall())
        report["splits"][name]={"rows":rows,"invalid":bad,"behaviors":counts}
        (out/"verification.json").write_text(json.dumps(report,indent=2))
        assert rows==expected and bad==0,(name,rows,bad)
    report["removed_rows"]=raw_count-report["splits"]["clean"]["rows"]
    report["status"]="PASS"
    (out/"verification.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
if __name__=="__main__":main()
