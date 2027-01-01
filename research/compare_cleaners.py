"""Why rounding or plain noise is not enough: attack several ways of cleaning joint data.

    python research/compare_cleaners.py                  # made-up arm motion, no download
    python research/compare_cleaners.py DATASET_DIR ...  # your own LeRobot datasets, local folders

For each joint whose calibration range is readable in the original, apply each cleaner and try to get the range back.
A joint counts as recovered if any of three attacks returns the exact range.
"""
import os, sys
import numpy as np, pyarrow.parquet as pq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import robot_id_check as tool

RANGES = np.arange(300, 4090)
BINS = 1 << 18


def best_range(x, low, span, grid):
    """The range whose spacing shows up most strongly, judged against its neighbours."""
    u = np.clip((x - low) / span, 0, 1 - 1e-9)
    power = np.abs(np.fft.rfft(np.bincount((u * BINS).astype(int), minlength=BINS)))[RANGES] / len(u)
    score = power / (np.convolve(power, np.ones(61) / 61, "same") + 1e-9)
    if grid:                                   # ignore peaks made by the rounding itself
        g = span / grid
        score[(np.abs(RANGES - g * np.round(RANGES / g)) <= 25) & (RANGES > 25 + g / 2)] = 0
    return int(RANGES[score.argmax()])


def recovered(v, episode, truth, low, span, grid):
    keep = (v > low + 0.15) & (v < low + span - 0.15)
    v, episode = v[keep], episode[keep]
    if len(v) < 200:
        return None
    if truth in (best_range(v, low, span, grid), best_range(np.unique(v), low, span, grid)):
        return True
    for jump in (0.25, 0.4, 0.6):              # average the frames in which the arm stands still
        run = np.cumsum(np.r_[True, (np.abs(np.diff(v)) > jump) | (np.diff(episode) != 0)]) - 1
        n = np.bincount(run)
        mean = np.bincount(run, v) / n
        var = np.bincount(run, v ** 2) / n - mean ** 2
        for frames in (6, 15, 40):
            for calm in (0.0002, 0.0105, 0.0125):
                k = (n >= frames) & (var < calm)
                if k.sum() >= 15 and best_range(mean[k], low, span, grid) == truth:
                    return True
    return False


def secret(v, found, rng):
    u, new = tool.make_map(v, found, rng)
    return new[np.searchsorted(u, v)]


CLEANERS = {
    "original": (lambda v, f, r: v, None),
    "round to 0.1": (lambda v, f, r: np.round(v, 1), 0.1),
    "round to 0.2": (lambda v, f, r: np.round(v / 0.2) * 0.2, 0.2),
    "new Gaussian noise every frame, sd 0.1": (lambda v, f, r: v + r.normal(0, 0.1, len(v)), None),
    "this tool": (secret, 0.1),
}


def made_up(rng, episodes=60, frames=400):
    """Six joints that move between random poses and rest there, read by a servo with whole-number steps."""
    out = []
    for j in range(6):
        ticks = int(rng.integers(1100, 3000))
        parts = []
        for _ in range(episodes):
            pose = rng.uniform(0.1, 0.9, 7)
            path = np.interp(np.arange(frames), np.sort(rng.choice(frames, 14, replace=False)), np.repeat(pose, 2))
            parts.append(np.round(path * ticks) / ticks)
        low, span = (-100, 200) if j < 5 else (0, 100)
        out.append(np.concatenate(parts) * span + low)
    return np.array(out).T, np.repeat(np.arange(episodes), frames)


def load(root):
    t = [pq.read_table(f, columns=["observation.state", "episode_index"]) for f in tool.data_files(root)]
    return np.concatenate([tool.matrix(x["observation.state"]) for x in t]), np.concatenate([np.array(x["episode_index"].to_pylist()) for x in t])


def main():
    rng = np.random.default_rng(0)
    data = [load(d) for d in sys.argv[1:]] or [made_up(rng) for _ in range(8)]
    hits = {k: [] for k in CLEANERS}
    for m, episode in data:
        for v in m.T:
            found = tool.hidden_range(v)
            if not isinstance(found, tuple):
                continue
            for name, (fn, grid) in CLEANERS.items():
                ok = recovered(fn(v, found, rng), episode, *found, grid)
                if ok is not None:
                    hits[name].append(ok)
    for name, h in hits.items():
        print(f"{name:40s} range recovered for {sum(h):3d} of {len(h)} joints")


if __name__ == "__main__":
    main()
