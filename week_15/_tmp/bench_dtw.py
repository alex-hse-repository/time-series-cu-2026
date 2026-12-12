# /// script
# requires-python = ">=3.11"
# dependencies = ["tslearn", "aeon", "dtaidistance", "skforecast", "numba", "scikit-learn", "pandas", "pyarrow"]
# ///
"""Benchmark DTW / k-Shape clustering implementations on ASHRAE daily (1214 x 365).

Run:  OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 uv run week_15/_tmp/bench_dtw.py [dtai aeon_pw aeon_km tslearn]
(no args = all benchmarks; 2 threads ~ Colab CPU)
"""
import sys
import time

import numpy as np
from skforecast.datasets import fetch_dataset

N_JOBS = 2
K = 4
which = sys.argv[1:] or ["dtai", "aeon_pw", "aeon_km", "tslearn"]


def timed(name, fn):
    t0 = time.perf_counter()
    out = fn()
    print(f"{name:<55s} {time.perf_counter() - t0:8.1f} s", flush=True)
    return out


data = fetch_dataset("ashrae_daily", verbose=False)
wide = data.pivot_table(index="timestamp", columns="building_id", values="meter_reading")
X = wide.T.to_numpy(dtype=float)
X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
print("X shape:", X.shape, flush=True)

if "dtai" in which:
    from dtaidistance import dtw
    if not dtw.try_import_c():
        print("dtaidistance: C library unavailable (macOS needs `brew install libomp`), skipping", flush=True)
        which = [w for w in which if w != "dtai"]
if "dtai" in which:
    Xc = np.ascontiguousarray(X)
    timed("dtaidistance matrix, full", lambda: dtw.distance_matrix_fast(Xc, parallel=True))
    timed("dtaidistance matrix, window=7", lambda: dtw.distance_matrix_fast(Xc, window=7, parallel=True))

if "aeon_pw" in which:
    from aeon.distances import dtw_pairwise_distance
    timed("aeon dtw pairwise (warm-up 50)", lambda: dtw_pairwise_distance(X[:50]))
    timed("aeon dtw pairwise, full", lambda: dtw_pairwise_distance(X, n_jobs=N_JOBS))
    timed("aeon dtw pairwise, window=0.02", lambda: dtw_pairwise_distance(X, window=0.02, n_jobs=N_JOBS))

if "aeon_km" in which:
    from aeon.clustering import KASBA, KShape, TimeSeriesKMeans
    timed("aeon KShape", lambda: KShape(n_clusters=K, random_state=0).fit(X[:, None, :]))
    timed("aeon KASBA (msm, fast elastic k-means)", lambda: KASBA(n_clusters=K, random_state=0).fit(X[:, None, :]))
    timed("aeon TSKMeans dtw+mean, w=0.02", lambda: TimeSeriesKMeans(
        n_clusters=K, distance="dtw", distance_params={"window": 0.02}, averaging_method="mean",
        n_init=1, max_iter=20, random_state=0, n_jobs=N_JOBS).fit(X[:, None, :]))
    timed("aeon TSKMeans dtw+DBA, w=0.02", lambda: TimeSeriesKMeans(
        n_clusters=K, distance="dtw", distance_params={"window": 0.02}, averaging_method="ba",
        n_init=1, max_iter=10, random_state=0, n_jobs=N_JOBS).fit(X[:, None, :]))

if "tslearn" in which:
    from tslearn.clustering import KShape, TimeSeriesKMeans
    timed("tslearn KShape", lambda: KShape(n_clusters=K, random_state=0).fit(X[:, :, None]))
    timed("tslearn TSKMeans dtw (DBA), sakoe r=7", lambda: TimeSeriesKMeans(
        n_clusters=K, metric="dtw", metric_params={"global_constraint": "sakoe_chiba", "sakoe_chiba_radius": 7},
        max_iter=10, n_jobs=N_JOBS, random_state=0).fit(X[:, :, None]))
