"""Prepare and check the three Taobao datasets before opening JupyterLab."""
import argparse
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("taobao-00", "taobao-clean", "dataset-trainvalidationtest")
SPLIT_ROWS = {"train": 61_795_767, "validation": 10_859_436, "test": 27_440_028}


def check_parquet(folder, expected, expected_files=None):
    import pyarrow.parquet as pq

    files = sorted(folder.glob("part_*.parquet"))
    if not files or (expected_files is not None and len(files) != expected_files):
        raise ValueError(f"Missing or incomplete Parquet files: {folder}")
    rows = sum(pq.read_metadata(path).num_rows for path in files)
    if rows != expected:
        raise ValueError(f"{folder}: {rows:,} rows; expected {expected:,}")
    print(f"{folder.name}: {len(files)} Parquet files, {rows:,} rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Verify the local cache without downloading.")
    parser.add_argument("--cache", type=Path, default=ROOT / "data/kaggle-cache")
    args = parser.parse_args()
    cache = args.cache.resolve()
    os.environ["KAGGLEHUB_CACHE"] = str(cache)
    base = cache / "datasets/huy2008"
    versions = {name: base / name / "versions/1" for name in DATASETS}
    raw_override = os.environ.get("TAOBAO_RAW_CSV")
    if not args.check_only:
        import kagglehub

        for name, folder in versions.items():
            if name == "taobao-00" and raw_override:
                continue
            if not folder.is_dir() or not any(folder.iterdir()):
                print(kagglehub.dataset_download(f"huy2008/{name}/versions/1"))

    raw = Path(raw_override).expanduser() if raw_override else versions["taobao-00"] / "UserBehavior.csv"
    try:
        if not raw.is_file() or raw.stat().st_size == 0:
            raise ValueError(f"Missing original CSV: {raw}")
        clean = versions["taobao-clean"] / "taobao_clean"
        if not (clean / "cleaning_report.json").is_file():
            raise ValueError(f"Missing cleaning_report.json: {clean}")
        check_parquet(clean, 100_095_231, expected_files=201)
        splits = versions["dataset-trainvalidationtest"] / "taobao_temporal_split"
        for split, rows in SPLIT_ROWS.items():
            check_parquet(splits / split, rows)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\nVerify the cache layout and confirm all Taobao datasets are version 1.\n")
    print(f"Original CSV: {raw}")
    print("Taobao input files: OK")


if __name__ == "__main__":
    main()
