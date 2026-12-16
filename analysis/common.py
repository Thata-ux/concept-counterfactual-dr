"""Shared loading and statistics. Result keys keep the names used in the notebooks (see docs/DATA_DICTIONARY.md)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parents[1]
ARCHS = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121"}
SEEDS, KS = range(5), (5, 8, 16, 32)
STAGE2 = {a: [np.load(ROOT / f"results/stage2/{a}_s{s}.npz") for s in SEEDS] for a in ARCHS}
STAGE3 = {a: [np.load(ROOT / f"results/stage3/mek_{a}_s{s}.npz") for s in SEEDS] for a in ARCHS}


def s2(arch, key, seeds=5):
    """Stage 2 array, seeds x images."""
    return np.stack([z[key] for z in STAGE2[arch][:seeds]])


def s3(arch, key, seeds=5):
    """Stage 3 array, seeds x images."""
    return np.stack([z[key] for z in STAGE3[arch][:seeds]])


def metrics():
    """Long table of model-level metrics saved by the notebooks."""
    return pd.concat([pd.DataFrame(json.loads((ROOT / f"results/stage2/{a}_s{s}.json").read_text())) for a in ARCHS for s in SEEDS])


def interval(x, stat=np.nanmean, level=.95, n_boot=5000, seed=0):
    """Two-level bootstrap: seeds first, then images (the same images for all seeds in a resample)."""
    rng = np.random.default_rng(seed)
    x = x[:, np.isfinite(x).any(0)]
    n_seed, n_img = x.shape
    draws = np.empty(n_boot)
    for b in range(n_boot):
        rows, cols = rng.integers(0, n_seed, n_seed), rng.integers(0, n_img, n_img)
        draws[b] = np.mean([stat(x[r][cols]) for r in rows])
    tail = 50 * (1 - level)
    return np.mean([stat(r) for r in x]), *np.percentile(draws, [tail, 100 - tail])


def t_interval(x, stat=np.nanmean, level=.95):
    """t interval over seeds, used as a check on the bootstrap."""
    v = np.array([stat(r) for r in x])
    h = student_t.ppf(.5 + level / 2, len(v) - 1) * v.std(ddof=1) / len(v) ** .5
    return v.mean(), v.mean() - h, v.mean() + h


def fmt(r, d=3):
    return f"{r[0]:.{d}f} [{r[1]:.{d}f}, {r[2]:.{d}f}]"
