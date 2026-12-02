from __future__ import annotations

from pathlib import Path


# ---------------------------------------------------------------------------
# Paths: every folder this experiment writes to and reads from, and the two
# files one step writes and later steps read. Every other module uses these
# names instead of building its own paths.
#   - RESULTS_DIR: everything the steps produce, except the statistics.
#   - CACHE_DIR: one folder per stream with the tree's 0/1 errors (steps
#     `cache` and `test`).
#   - TUNING_DIR: the tuning results (steps `tune` and `select`).
#   - TUNING_RUNS_CSV: one row per detector combination x tuning stream.
#     Written by `tune`, read by `select`.
#   - SELECTED_PARAMS: each detector's tuned params per tuning mode and the
#     two clusters. Written by `select`, read by `test`, `stats` and DDD.
#   - TEST_DIR: one folder per method x test stream (step `test`).
#   - STATISTICS_DIR: the tables and plots of step `stats`.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "results_drift_experiment"
CACHE_DIR = RESULTS_DIR / "cache"
TUNING_DIR = RESULTS_DIR / "tuning"
TUNING_RUNS_CSV = TUNING_DIR / "tuning_runs.csv"
SELECTED_PARAMS = TUNING_DIR / "selected_params.json"
TEST_DIR = RESULTS_DIR / "test"
STATISTICS_DIR = PROJECT_ROOT / "statistics" / "drift_experiment"

# ---------------------------------------------------------------------------
# Streams: what the shared streams.py generates for this experiment.
#   - GENERATORS: Agrawal, SEA and Sine (their concepts are in streams.py).
#   - STREAM_SIZES: 30 drifts, one every 10,000 instances. A gradual drift
#     lasts 2,000 instances, during which the old and the new concept are
#     mixed.
#   - MODES: the modes the methods run on and are scored on:
#       ABRUPT   30 abrupt drifts                        310,000 instances
#       GRADUAL  30 gradual drifts                       370,000 instances
#       MIXED    15 abrupt + 15 gradual, random order    340,000 instances
#   - TUNING_MODES: the modes the detectors are tuned on. Each one also
#     names a cluster.
# ---------------------------------------------------------------------------
GENERATORS = ["Agrawal", "SEA", "Sine"]
STREAM_SIZES = {
    "n_drifts": 30,
    "drift_every_n": 10_000,
    "gradual_width": 2_000,
}
MODES = ["ABRUPT", "GRADUAL", "MIXED"]
TUNING_MODES = ("ABRUPT", "GRADUAL")

# ---------------------------------------------------------------------------
# Seeds: a stream is fully defined by (generator, mode, seed).
#   - TUNING_SEEDS 1-17: 3 generators x 2 tuning modes x 17 seeds = 102
#     tuning streams.
#   - TEST_SEEDS 101-117: 3 generators x 3 modes x 17 seeds = 153 test
#     streams.
#   - The two never overlap (the assert stops the program if they do), so
#     params are never scored on the streams they were picked on.
# ---------------------------------------------------------------------------
TUNING_SEEDS = list(range(1, 18))
TEST_SEEDS = list(range(101, 118))
assert not set(TUNING_SEEDS) & set(TEST_SEEDS), "tuning and test seeds overlap"

# ---------------------------------------------------------------------------
# Learner: one Hoeffding tree per stream learns prequentially (predict, then
# train) and is never reset. The detectors watch its 0/1 error.
#   - HT_PARAMS: the tree's settings, with capymoa's parameter names
#     (capymoa's defaults).
#   - MIN_TRAINING_SIZE = 1,000: warm-up. The tree only trains on these
#     instances; their errors are not recorded, so the detectors start at
#     instance 1,000.
# ---------------------------------------------------------------------------
HT_PARAMS = {
    "grace_period": 200,
    "split_criterion": "InfoGainSplitCriterion",
    "confidence": 1e-3,
    "tie_threshold": 0.05,
    "leaf_prediction": "NaiveBayesAdaptive",
}
MIN_TRAINING_SIZE = 1000

# ---------------------------------------------------------------------------
# Scoring: how alarms are matched to the drifts (stats.py).
#   - MAX_DELAY = 500: an alarm detects a drift (TP) if it fires between the
#     drift's start and its end + 500 instances. The first alarm in that
#     window is the drift's one TP; further alarms in it count as nothing.
#     An alarm outside every window is a false alarm (FP).
# ---------------------------------------------------------------------------
MAX_DELAY = 500

# ---------------------------------------------------------------------------
# Tuning: every combination of a detector's grid values runs on the 102
# tuning streams. Per detector and tuning mode the combination with the
# best mean TF2 wins, and per mode the 2 best detectors form that mode's
# cluster.
#   - TUNING_GRIDS: the values tried, with capymoa's parameter names.
#     Parameters not in a grid keep capymoa's defaults (warning levels are
#     not tuned: no method uses warnings). Combinations: STEPD 36, SEED 25,
#     HDDMWeighted 50, RDDM 56, DDM 49, HDDMAverage 10, ADWIN 7.
#   - STEPD's, SEED's, HDDMWeighted's and RDDM's grids follow Cerqueira et
#     al.'s drift detector benchmark; DDM's, HDDMAverage's and ADWIN's are
#     our own ranges.
#   - The order of the grids is the detector order: it breaks ties in
#     tuning, orders the members of a cluster, and is the order the
#     ensembles check their members in.
# ---------------------------------------------------------------------------
TUNING_GRIDS = {
    "STEPD": {
        "window_size": [30, 50, 100, 300, 500, 1000],
        "alpha_drift": [0.001, 0.002, 0.003, 0.005, 0.01, 0.1],
    },
    "SEED": {
        "delta": [0.0001, 0.001, 0.01, 0.05, 0.1],
        "block_size": [32, 50, 100, 150, 256],
    },
    "HDDMWeighted": {
        "drift_confidence": [0.0001, 0.001, 0.002, 0.005, 0.01],
        "lambda_": [0.0001, 0.001, 0.01, 0.05, 0.1],
        "test_type": ["One-sided", "Two-sided"],
    },
    "RDDM": {
        "min_n_instances": [30, 50, 100, 300, 500, 1000, 2000],
        "drift_level": [1.5, 1.75, 1.9, 2.0, 2.1, 2.25, 2.5, 3.0],
    },
    "DDM": {
        "min_n_instances": [30, 50, 100, 300, 500, 1000, 2000],
        "out_control_level": [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0],
    },
    "HDDMAverage": {
        "drift_confidence": [0.0001, 0.001, 0.002, 0.005, 0.01],
        "test_type": ["One-sided", "Two-sided"],
    },
    "ADWIN": {
        "delta": [0.0001, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.1],
    },
}

# ---------------------------------------------------------------------------
# ens_cluster_vote: a drift needs 2 votes (fires) from the same cluster
# within VOTE["WINDOW"] = 250 instances, or 1 vote from a member whose weight
# has reached W_MAX. Every alarm resets all 4 members.
#   - Every member starts with weight W_INIT = 0.75.
#   - When a pair confirms a drift, the member that fired first gains
#     STEP x (1 - gap / WINDOW) and its partner loses the same: the full 0.1
#     when the partner confirms at once, almost nothing near the end of the
#     window. A pair firing at the same instant changes nothing.
#   - Weights stay between W_FLOOR = 0.5 and W_MAX = 1.0; a member at 1.0
#     raises an alarm alone.
# ---------------------------------------------------------------------------
VOTE = {
    "WINDOW": 250,
    "W_INIT": 0.75,
    "W_MAX": 1.0,
    "W_FLOOR": 0.5,
    "STEP": 0.1,
}

# ---------------------------------------------------------------------------
# ens_cluster_sens: the same pair rule as ens_cluster_vote (2 votes from the
# same cluster within SENS["WINDOW"] = 250 instances; every alarm resets all
# 4 members), but no weights. Instead each member has a sensitivity level:
#   - Every level starts at 0, the member's tuned threshold.
#   - When a pair confirms a drift, the member that fired LATER gains
#     LATE_STEP x gap / WINDOW levels (1.0 for a gap of 250). A pair firing
#     at the same instant changes nothing. Levels only rise, up to L_MAX = 3.
#   - A raised level replaces the member by a new detector with the new
#     threshold (the alarm resets it anyway).
#   - SCALE: per detector, which parameter is its drift threshold and how a
#     level changes it. "mul": x2 per level (higher = more alarms), at most
#     PROB_MAX = 0.5. "add": -0.15 per level (RDDM's and DDM's thresholds
#     are in std units, lower = more alarms), at least STD_LEVEL_MIN = 1.0.
#     Every detector in TUNING_GRIDS needs an entry.
# ---------------------------------------------------------------------------
SENS = {
    "WINDOW": 250,
    "LATE_STEP": 1.0,
    "L_MAX": 3.0,
    "SCALE": {
        "STEPD": ("alpha_drift", "mul", 2.0),
        "SEED": ("delta", "mul", 2.0),
        "HDDMWeighted": ("drift_confidence", "mul", 2.0),
        "RDDM": ("drift_level", "add", -0.15),
        "DDM": ("out_control_level", "add", -0.15),
        "HDDMAverage": ("drift_confidence", "mul", 2.0),
        "ADWIN": ("delta", "mul", 2.0),
    },
    "PROB_MAX": 0.5,
    "STD_LEVEL_MIN": 1.0,
}

# ---------------------------------------------------------------------------
# Methods: the same 7 in both experiments. pipeline.methods() puts one
# single_<member> per cluster member (4) before these 3 ensembles of the 4
# members.
# ---------------------------------------------------------------------------
ENSEMBLE_METHODS = [
    "ens_raw_resetall",
    "ens_cluster_vote",
    "ens_cluster_sens",
]
