#!/usr/bin/env python3
"""Find and remove the calibration ID hidden in LeRobot joint data.

    robot_id_check.py check DATASET_DIR
    robot_id_check.py clean DATASET_DIR OUTPUT_DIR
    robot_id_check.py model NORMALIZER.safetensors

Works on local files only. Nothing is uploaded. Videos are not looked at or changed.
"""
import argparse, glob, json, os, secrets, shutil, sys
import numpy as np
import pyarrow as pa, pyarrow.parquet as pq

GRID, SD = 0.1, 0.1            # output grid and smallest secret offset, in the data's own percent units
SKIP = shutil.ignore_patterns(".git", ".cache", ".huggingface")   # these can hold the original values
RANGES = np.arange(300, 4096)  # plausible calibration ranges, in 12-bit servo ticks
DEGREE_ALIAS = 2275            # degree data (360/4095 per tick) imitates this range; it is not an ID
MIN_VALUES = 25


def hidden_range(values):
    """Return (range, low, span) if the values sit on a calibration grid, 'few' if undecidable, else None."""
    v = np.unique(np.asarray(values, float))
    v = v[np.isfinite(v)]
    if len(v) < MIN_VALUES:
        return "few"
    if v[0] < -100.001 or v[-1] > 100.001:
        return None            # not in percent units
    if np.abs(v / GRID - np.round(v / GRID)).max() < 1e-3:
        return "rounded"       # on a shared 0.1 grid: output of `clean`, or data that was only rounded
    # 0..100 first: a 0..100 grid also fits -100..100 with twice the range
    for low, span in ([(0, 100)] if v[0] >= 0 else []) + [(-100, 200)]:
        u = (v - low) / span
        u = u[(u > 1e-6) & (u < 1 - 1e-6)]
        if len(u) < MIN_VALUES:
            continue
        if len(u) > 400:
            u = u[np.linspace(0, len(u) - 1, 400).astype(int)]
        x = u[None] * RANGES[:, None]
        ok = RANGES[np.quantile(np.abs(x - np.round(x)), 0.97, axis=1) < 0.01]
        if len(ok) and ok[0] not in (DEGREE_ALIAS, 4095):
            return int(ok[0]), low, span
    return None


def data_files(root):
    f = sorted(glob.glob(os.path.join(root, "data", "**", "*.parquet"), recursive=True))
    if not f:
        sys.exit(f"No parquet files under {root}/data")
    return f


def vector_columns(schema):
    ok = lambda t: (pa.types.is_list(t) or pa.types.is_fixed_size_list(t) or pa.types.is_large_list(t)) and pa.types.is_floating(t.value_type)
    return [f.name for f in schema if ok(f.type)]


def matrix(col):
    return np.array(col.to_pylist(), dtype=np.float64)


def names_of(root, key, n):
    try:
        names = json.load(open(os.path.join(root, "meta", "info.json")))["features"][key]["names"]
        names = names if isinstance(names, list) else next(iter(names.values()))
        if len(names) == n:
            return names
    except (OSError, KeyError, TypeError, StopIteration, ValueError):
        pass
    return [str(i) for i in range(n)]


def scan(root):
    files = data_files(root)
    out = {}
    for key in vector_columns(pq.read_schema(files[0])):
        m = np.concatenate([matrix(pq.read_table(f, columns=[key])[key]) for f in files])
        if m.ndim == 2:
            out[key] = (m, [hidden_range(c) for c in m.T])
    return out


def report(root, found):
    leaks = rounded = 0
    for key, (m, res) in found.items():
        for name, r in zip(names_of(root, key, m.shape[1]), res):
            if isinstance(r, tuple):
                leaks += 1
                print(f"  LEAK   {key} / {name}: calibration range {r[0]}{' (or twice that)' if r[1] == 0 and 'gripper' not in str(name) else ''} ticks")
            elif r == "few":
                print(f"  UNSURE {key} / {name}: too few different values to tell")
            elif r == "rounded":
                rounded += 1
    if rounded:
        print(f"  NOTE   {rounded} joint(s) are rounded to {GRID}. Fine if `clean` made this copy; plain rounding alone can still leak.")
    print(f"{leaks} joint(s) reveal a calibration range." if leaks else "No calibration range found by this check.")
    return leaks


def make_map(col, r, rng):
    """One secret offset per distinct value: averaging repeated readings then gains nothing."""
    ticks, low, span = r
    sd = max(SD, 0.5 * span / ticks)      # a short range has wide steps and needs a larger offset
    u = np.unique(col)
    new = np.clip(np.round((u + rng.normal(0, sd, len(u))) / GRID) * GRID, low, low + span)
    limit = (u <= low + 1e-6) | (u >= low + span - 1e-6)
    return u, np.where(limit, u, new)


def stat(m, k):
    if k == "count":
        return [len(m)]
    fn = {"min": lambda: m.min(0), "max": lambda: m.max(0), "mean": lambda: m.mean(0), "std": lambda: m.std(0)}
    if k in fn:
        return fn[k]().tolist()
    if k[0] == "q" and k[1:].isdigit():
        return np.quantile(m, int(k[1:]) / 100, axis=0).tolist()
    raise ValueError(f"Unknown statistic {k!r}; refusing to leave a stale value behind.")


def clean(src, dst):
    if os.path.exists(dst):
        sys.exit(f"{dst} already exists; choose a new folder.")
    if os.path.abspath(dst).startswith(os.path.abspath(src) + os.sep):
        sys.exit("The output folder must not be inside the dataset.")
    found = scan(src)
    print("Before:"); report(src, found)
    rng = np.random.default_rng(secrets.randbits(128))   # the offsets are never saved
    maps = {(k, j): make_map(m[:, j], r, rng) for k, (m, res) in found.items() for j, r in enumerate(res) if isinstance(r, tuple)}
    keys = sorted({k for k, _ in maps})
    if not keys:
        print("Nothing to clean."); return 0
    shutil.copytree(src, dst, ignore=SKIP)
    fresh, episodes = {k: [] for k in keys}, []
    for f in data_files(dst):
        t = pq.read_table(f)
        episodes.append(np.array(t["episode_index"].to_pylist()))
        for k in keys:
            m = matrix(t[k])
            for j in range(m.shape[1]):
                if (k, j) in maps:
                    u, new = maps[k, j]
                    m[:, j] = new[np.searchsorted(u, m[:, j])]
            i, field = t.schema.get_field_index(k), t.schema.field(k)
            m = m.astype(f"f{field.type.value_type.bit_width // 8}")     # float16, 32 or 64, as in the source
            t = t.set_column(i, field, pa.array(m.tolist(), type=field.type))
            fresh[k].append(m.astype(np.float64))
        pq.write_table(t, f)
    fresh, ep = {k: np.concatenate(v) for k, v in fresh.items()}, np.concatenate(episodes)
    rewrite_stats(dst, keys, fresh, ep)
    print("After:"); left = report(dst, scan(dst))
    shift = max(np.abs(fresh[k] - found[k][0]).max() for k in keys)
    print(f"Largest change to any value: {shift:.2f} (units of the data). Videos and names were not changed.")
    return left


def rewrite_stats(dst, keys, fresh, ep):
    p = os.path.join(dst, "meta", "stats.json")
    if os.path.exists(p):
        s = json.load(open(p))
        for k in keys:
            if k in s:
                s[k] = {n: stat(fresh[k], n) for n in s[k]}
        json.dump(s, open(p, "w"), indent=4)
    for f in glob.glob(os.path.join(dst, "meta", "episodes", "**", "*.parquet"), recursive=True):
        t = pq.read_table(f)
        ids = t["episode_index"].to_pylist()
        for c in t.schema.names:
            part = c.split("/")
            if len(part) == 3 and part[0] == "stats" and part[1] in keys:
                i = t.schema.get_field_index(c)
                t = t.set_column(i, t.schema.field(c), pa.array([stat(fresh[part[1]][ep == e], part[2]) for e in ids], type=t.schema.field(c).type))
        pq.write_table(t, f)
    p = os.path.join(dst, "meta", "episodes_stats.jsonl")     # older dataset format
    if os.path.exists(p):
        rows = [json.loads(x) for x in open(p) if x.strip()]
        for r in rows:
            for k in keys:
                if k in r["stats"]:
                    r["stats"][k] = {n: stat(fresh[k][ep == r["episode_index"]], n) for n in r["stats"][k]}
        with open(p, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)


def model(path):
    """A model's saved min and max are two raw readings, which is often enough.

    About 1 joint in 20 fits some range by chance, so fewer than 3 hits count as nothing found."""
    from safetensors.numpy import load_file
    t, hits = load_file(path), 0
    R = np.arange(900, 4096)
    for k in sorted(x[:-4] for x in t if x.endswith(".min") and x[:-4] + ".max" in t):
        if t[k + ".min"].size < 2 or "image" in k:
            continue           # counters, timestamps and pictures
        for j, (a, b) in enumerate(zip(np.ravel(t[k + ".min"]).astype(float), np.ravel(t[k + ".max"]).astype(float))):
            if a < -100.001 or b > 100.001 or max(abs(x / GRID - round(x / GRID)) for x in (a, b)) < 1e-3:
                continue       # not in percent units, or already on the shared output grid
            if max(abs(x * 8190 / 360 - round(x * 8190 / 360)) for x in (a, b)) < 0.01:
                continue       # degrees: whole or half servo ticks, the same step for every arm
            for low, span in ([(0, 100)] if a >= 0 else []) + [(-100, 200)]:
                u = (np.array([a, b]) - low) / span
                if (u < 1e-6).any() or (u > 1 - 1e-6).any():
                    continue
                x = u[None] * R[:, None]
                ok = R[np.abs(x - np.round(x)).max(1) < 2e-3]
                if len(ok) and ok[0] < 4090 and ok[0] != DEGREE_ALIAS:
                    hits += 1; print(f"  LIKELY {k} / {j}: calibration range {ok[0]} ticks"); break
    leak = hits if hits >= 3 else 0
    print(f"{hits} joints likely reveal a calibration range." if leak else f"No reliable calibration range ({hits} chance-level fits).")
    return leak


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = a.add_subparsers(dest="cmd", required=True)
    s.add_parser("check").add_argument("src")
    c = s.add_parser("clean"); c.add_argument("src"); c.add_argument("dst")
    s.add_parser("model").add_argument("src")
    a = a.parse_args()
    n = report(a.src, scan(a.src)) if a.cmd == "check" else clean(a.src, a.dst) if a.cmd == "clean" else model(a.src)
    sys.exit(1 if n else 0)      # exit code 1 = something still leaks, so it can gate an upload


if __name__ == "__main__":
    main()
