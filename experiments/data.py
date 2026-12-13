from pathlib import Path
import hashlib
import json
import numpy as np
import pyarrow.parquet as pq


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Dataset:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.out = self.root / "outputs/stage03_models_training"
        self.out.mkdir(parents=True, exist_ok=True)
        self.indices = self.out / "indices"
        self.indices.mkdir(exist_ok=True)
        self.graph = self.root / "outputs/04_graph_temporal"
        self.sampling = self.root / "outputs/05_sampling_leakage"
        self.mapping = self.root / "outputs/03_id_mapping"
        stage2 = self.root / "outputs/stage02_graph_acceptance/stage_completion_report.json"
        gate = json.loads(stage2.read_text(encoding="utf-8"))
        if gate["status"] != "STAGE_COMPLETE" or gate["passed_items"] != 6:
            raise ValueError("Stage 2 must be accepted before Stage 3")
        manifest = json.loads((self.graph / "data_manifest.json").read_text(encoding="utf-8"))
        self.nu = manifest["lightgcn"]["n_users"]
        self.ni = manifest["lightgcn"]["n_items"]
        self.au = manifest["tgn"]["n_users"]
        self.ai = manifest["tgn"]["n_items"]
        self.unique_pairs = manifest["lightgcn"]["unique_pairs"]
        self.split_info = {s["split"]: s for s in manifest["tgn"]["splits"]}
        self.arrays = {
            split: {
                key: np.load(self.graph / "temporal" / split / (key + ".npy"), mmap_mode="r")
                for key in ("user_index", "item_index", "timestamp", "behavior_id")
            }
            for split in self.split_info
        }
        self.starts = np.load(self.sampling / "train_timestamp_group_starts.npy", mmap_mode="r")
        self.ends = np.load(self.sampling / "train_timestamp_group_ends.npy", mmap_mode="r")
        self.fingerprint = {
            "stage2": sha256(stage2),
            "graph": sha256(self.graph / "graph_temporal_report.json"),
            "sampling": sha256(self.sampling / "sampling_leakage_report.json"),
        }

    def prepare_pair_lookup(self):
        """Exact Train pair membership and first timestamp; never read eval labels."""
        import duckdb
        path = self.indices / "train_pair_first_seen.parquet"
        meta = self.indices / "pair_lookup_manifest.json"
        if meta.exists():
            old = json.loads(meta.read_text(encoding="utf-8"))
            if old["fingerprint"] == self.fingerprint and all(
                (self.indices / name).exists() and sha256(self.indices / name) == h
                for name, h in old["sha256"].items()
            ):
                return old
        c = duckdb.connect()
        c.execute("SET memory_limit='2GB'").fetchall()
        c.execute("SET threads=2").fetchall()
        temp = self.indices / "duckdb_temp"
        temp.mkdir(exist_ok=True)
        c.execute("SET temp_directory='" + temp.as_posix().replace("'", "''") + "'").fetchall()
        source = (self.graph / "temporal/train/events.parquet").as_posix().replace("'", "''")
        dest = path.as_posix().replace("'", "''")
        c.execute(f"""COPY (
            SELECT user_index::BIGINT * {self.ni} + item_index::BIGINT AS pair_key,
                   MIN(timestamp)::BIGINT AS first_seen
            FROM read_parquet('{source}') GROUP BY user_index,item_index ORDER BY pair_key
        ) TO '{dest}' (FORMAT PARQUET, COMPRESSION ZSTD)""").fetchall()
        c.close()
        assert pq.read_metadata(path).num_rows == self.unique_pairs
        keys = np.lib.format.open_memmap(self.indices / "train_pair_keys.npy", mode="w+", dtype=np.int64, shape=(self.unique_pairs,))
        times = np.lib.format.open_memmap(self.indices / "train_pair_first_seen.npy", mode="w+", dtype=np.int64, shape=(self.unique_pairs,))
        position = 0
        last = -1
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1_000_000):
            k = batch.column("pair_key").to_numpy()
            t = batch.column("first_seen").to_numpy()
            assert np.all(k[1:] > k[:-1]) and int(k[0]) > last
            keys[position:position+len(k)] = k
            times[position:position+len(k)] = t
            position += len(k)
            last = int(k[-1])
        assert position == self.unique_pairs
        keys.flush(); times.flush()
        report = {"status": "PASS", "rows": position, "fingerprint": self.fingerprint,
                  "source_split": "train", "sha256": {
                      p.name: sha256(p) for p in [path, self.indices / "train_pair_keys.npy", self.indices / "train_pair_first_seen.npy"]}}
        meta.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    def prepare_bloom(self):
        """A negative-only fast filter; every possible hit still receives exact lookup."""
        from .sampling import bloom_bits
        path=self.indices/'pair_bloom.npy';meta=self.indices/'bloom_manifest.json'
        source=self.indices/'train_pair_keys.npy'
        source_hash=sha256(source)
        if path.exists() and meta.exists():
            old=json.loads(meta.read_text())
            if old['source_keys_sha256']==source_hash and old['sha256']==sha256(path):return old
        keys=np.load(source,mmap_mode='r');bloom=np.zeros(1<<26,dtype=np.uint8);mask=len(bloom)*8-1
        for start in range(0,len(keys),1_000_000):
            for bits in bloom_bits(keys[start:start+1_000_000],mask):
                byte=(bits>>np.uint64(3)).astype(np.int64);bit=(np.uint8(1)<<(bits&np.uint64(7)).astype(np.uint8))
                np.bitwise_or.at(bloom,byte,bit)
        # Exhaustively establish that no known Train pair is rejected by the filter.
        for start in range(0,len(keys),1_000_000):
            for bits in bloom_bits(keys[start:start+1_000_000],mask):
                assert np.all((bloom[(bits>>np.uint64(3)).astype(np.int64)]&(np.uint8(1)<<(bits&np.uint64(7)).astype(np.uint8)))!=0)
        np.save(path,bloom)
        report={'status':'PASS','source_keys_sha256':source_hash,'sha256':sha256(path),'all_train_keys_verified':len(keys),
                'semantics':'Only definitely-absent pairs bypass exact binary search. No approximate positive decision.'}
        meta.write_text(json.dumps(report,indent=2),encoding='utf-8');return report
