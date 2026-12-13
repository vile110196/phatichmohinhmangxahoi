"""Check fused scores on real Train checkpoint rows before notebook 11 cell 4."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gpu_bootstrap
import numpy as np
import torch

from experiments.data import Dataset, sha256
from experiments.tgn import TGN
from experiments.tgn_scoring import FrozenTGNScorer, latest_history
from experiments.training import atomic_json


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The fused scorer check requires CUDA")
    data = Dataset(ROOT)
    checkpoint_path = data.out / "tgn/20261118/last.pt"
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    if not checkpoint["training_complete"] or checkpoint["fingerprint"] != data.fingerprint:
        raise ValueError("The checkpoint must complete Train on the current data")
    dim = checkpoint["config"]["dim"]
    size = checkpoint["config"]["history_k"]
    rng = np.random.default_rng(20261119)
    history = latest_history(data, size)
    keys = ("neighbors", "timestamps", "behaviors", "mask")
    index = {key: np.load(history / f"{key}.npy", mmap_mode="r") for key in keys}
    users = np.unique(rng.integers(0, data.nu, 128))
    items = np.unique(np.r_[np.arange(16), rng.integers(0, data.ni, 512), data.ni + 10])
    query_nodes = np.unique(np.r_[users, data.au + items])
    neighbor_ids = index["neighbors"][query_nodes]
    valid = index["mask"][query_nodes]
    nodes = np.unique(np.r_[query_nodes, neighbor_ids[valid]])
    user_count = int((nodes < data.au).sum())
    rows = np.searchsorted(nodes, query_nodes)
    compact = {key: np.zeros((len(nodes), size), dtype=index[key].dtype) for key in keys}
    compact["neighbors"][rows] = np.where(valid, np.searchsorted(nodes, neighbor_ids), 0)
    for key in ("timestamps", "behaviors", "mask"):
        compact[key][rows] = index[key][query_nodes]

    model = TGN(user_count, len(nodes) - user_count, dim, size).cuda()
    model.load_state_dict(checkpoint["model"])
    saved = checkpoint["memory"]
    active_ids = saved["ids"].numpy()
    positions = np.searchsorted(active_ids, nodes).clip(max=len(active_ids) - 1)
    present = active_ids[positions] == nodes
    checkpoint_rows = torch.from_numpy(positions[present])
    compact_state = {key: saved[key][checkpoint_rows] for key in ("raw_messages", "previous_memory", "last_update")}
    compact_state["ids"] = torch.from_numpy(np.flatnonzero(present))
    model.restore_memory(compact_state)
    with torch.no_grad():
        memory = model.memory(np.arange(len(nodes))).cpu().numpy()
    checkpoint_hash = sha256(checkpoint_path)
    cache = FrozenTGNScorer(model, memory, *(compact[key] for key in keys),
                            cutoff=1512057599, time_origin=1511539200, max_time=1512316799, device="cuda")
    u = np.searchsorted(nodes, rng.choice(users, 3000))
    i = np.searchsorted(nodes, data.au + rng.choice(items, 3000)) - user_count
    t = rng.integers(1512057600, 1512316800, 3000)
    t[:8] = [1512057600, 1512057601, 1512057660, 1512061200, 1512100800, 1512143999, 1512200000, 1512316799]
    expected = cache.paired_score(u, i, t)
    cache.enable_fused(ROOT / ".local/fused_oracle_cache", checkpoint_hash + json.dumps(data.fingerprint, sort_keys=True))
    actual = cache.paired_score(u, i, t)
    np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=2e-5)

    test_users, targets = u[:24], i[:24]
    times = np.full(24, 1512061200)
    candidates = np.searchsorted(nodes, data.au + items[:128]) - user_count
    cache.prepare_queries(test_users, targets, times)
    grid = cache.candidate_scores(test_users, times, candidates)
    paired = cache.paired_score(np.repeat(test_users, len(candidates)), np.tile(candidates, len(test_users)),
                               np.repeat(times, len(candidates))).reshape(grid.shape)
    np.testing.assert_array_equal(grid, paired)
    target_scores = cache.paired_score(test_users, targets, times)
    better = (grid > target_scores[:, None]) | ((grid == target_scores[:, None]) & (candidates < targets[:, None]))
    better &= candidates != targets[:, None]
    counts = cache.candidate_counts(test_users, targets, times, candidates, target_scores)
    np.testing.assert_array_equal(counts, better.sum(1))

    path = data.out / "fused_inference_real_oracle_report.json"
    report = {
        "status": "PASS",
        "real_train_checkpoint": True,
        "checkpoint_sha256": checkpoint_hash,
        "fingerprint": data.fingerprint,
        "source_fingerprint": cache.source_fingerprint,
        "nodes": len(nodes),
        "pairs_compared": len(u),
        "max_score_absolute_difference": float(np.max(np.abs(expected - actual))),
        "target_candidate_scores_bitwise_identical": True,
        "rank_counts_match_scores": True,
    }
    atomic_json(report, path)
    print(path)


if __name__ == "__main__":
    main()
