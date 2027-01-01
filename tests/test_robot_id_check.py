import json, os, sys, tempfile
import numpy as np, pyarrow as pa, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot_id_check as r

RANGES = [2369, 2363, 2259, 1532]

def fake(root):
    rng = np.random.default_rng(0); n = 6000
    walk = np.clip(np.cumsum(rng.integers(-9, 10, (n, 4)), 0) + 1000, 5, 1500)
    m = np.stack([walk[:, j] / RANGES[j] * (200 if j < 3 else 100) - (100 if j < 3 else 0) for j in range(4)], 1).astype(np.float32)
    ep = np.repeat(np.arange(10), n // 10)
    os.makedirs(f"{root}/data/chunk-000"); os.makedirs(f"{root}/meta")
    for i in range(2):   # two shards must share one secret map
        s = slice(i * n // 2, (i + 1) * n // 2)
        pq.write_table(pa.table({"observation.state": pa.array(m[s].tolist(), pa.list_(pa.float32())), "episode_index": ep[s]}), f"{root}/data/chunk-000/file-00{i}.parquet")
    json.dump({"observation.state": {k: r.stat(m.astype(float), k) for k in ("min", "max", "mean", "std", "count", "q01")}}, open(f"{root}/meta/stats.json", "w"))
    with open(f"{root}/meta/episodes_stats.jsonl", "w") as f:
        for e in range(10): f.write(json.dumps({"episode_index": e, "stats": {"observation.state": {"min": m[ep == e].min(0).tolist()}}}) + "\n")
    return m

def test_finds_and_cleans():
    with tempfile.TemporaryDirectory() as d:
        m = fake(d + "/a")
        assert [x[0] for x in r.scan(d + "/a")["observation.state"][1]] == RANGES
        assert r.clean(d + "/a", d + "/b") == 0
        new = r.scan(d + "/b")["observation.state"][0]
        assert 0 < np.abs(new - m).max() < 0.7
        for v in np.unique(m[:, 0])[:50]: assert len(np.unique(new[m[:, 0] == v, 0])) == 1
        s = json.load(open(d + "/b/meta/stats.json"))["observation.state"]
        assert np.allclose(s["min"], new.min(0)) and np.allclose(s["q01"], np.quantile(new, .01, axis=0))
        row = json.loads(open(d + "/b/meta/episodes_stats.jsonl").readline())
        assert np.allclose(row["stats"]["observation.state"]["min"], new[:600].min(0))
        assert [x[0] for x in r.scan(d + "/a")["observation.state"][1]] == RANGES   # source untouched

def test_degrees_are_not_reported():
    v = np.arange(-900, 1100) * 360 / 4095
    assert r.hidden_range(v[(v > -99) & (v < 99)]) is None

def test_unknown_statistic_is_refused():
    try: r.stat(np.zeros((3, 1)), "median")
    except ValueError: return
    assert False

def test_model_check():
    from safetensors.numpy import save_file
    rng = np.random.default_rng(1); f32 = lambda x: np.array(x, np.float32)
    with tempfile.TemporaryDirectory() as d:
        k = [(311, 2001), (207, 1888), (400, 2100), (150, 2200)]
        save_file({"observation.state.min": f32([a / R * 200 - 100 for (a, _), R in zip(k, [2369, 2363, 2259, 2333])]),
                   "observation.state.max": f32([b / R * 200 - 100 for (_, b), R in zip(k, [2369, 2363, 2259, 2333])]),
                   "timestamp.min": f32([.1]), "timestamp.max": f32([9.3])}, d + "/leak.safetensors")
        assert r.model(d + "/leak.safetensors") == 4
        bad = 0
        for i in range(200):    # random numbers must not be called a leak
            save_file({"observation.state.min": f32(rng.uniform(-90, -10, 6)), "observation.state.max": f32(rng.uniform(10, 90, 6))}, d + "/n.safetensors")
            bad += r.model(d + "/n.safetensors") > 0
        assert bad <= 6
        deg = lambda sign: f32(sign * rng.integers(100, 2200, 12) / 2 * 360 / 4095)
        save_file({"observation.state.min": deg(-1), "observation.state.max": deg(1)}, d + "/d.safetensors")
        assert r.model(d + "/d.safetensors") == 0

def test_hidden_copies_of_the_original_are_left_behind():
    with tempfile.TemporaryDirectory() as d:
        fake(d + "/a")
        for h in (".git", ".cache"): os.makedirs(f"{d}/a/{h}"); open(f"{d}/a/{h}/original", "w").close()
        r.clean(d + "/a", d + "/b")
        assert not os.path.exists(d + "/b/.git") and not os.path.exists(d + "/b/.cache")

def test_short_ranges_get_a_larger_offset():
    rng = np.random.default_rng(0)
    for R, want in ((353, 0.283), (2369, 0.1)):
        u = np.arange(1, R) / R * 200 - 100
        _, new = r.make_map(u, (R, -100, 200), rng)
        assert abs(np.std(new - u) / np.hypot(want, 0.1 / 12 ** .5) - 1) < 0.15

def test_rounded_data_is_pointed_out():
    assert r.hidden_range(np.arange(-500, 500) / 10) == "rounded"
