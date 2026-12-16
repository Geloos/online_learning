from drift_experiment import config as base

# ---------------------------------------------------------------------------
# Paths: every folder this experiment writes to and reads from. Every other
# module uses these names instead of building its own paths.
#   - RESULTS_DIR: everything the steps produce, except the statistics.
#   - RUNS_DIR: one folder per synthetic run (step `ddd`).
#   - REAL_RUNS_DIR: one folder per real-data run (step `real`).
#   - POOL_RUNS_DIR: one folder per version of the pool comparison, with one
#     folder per run in it (step `pool`).
#   - STATISTICS_DIR: the tables and plots of step `ddd-stats`.
#   - REAL_STATS_DIR: the statistics of the real-data runs (`ddd-stats`).
#   - DATA_DIR: the real datasets' ARFF files (committed in data/).
# ---------------------------------------------------------------------------
RESULTS_DIR = base.PROJECT_ROOT / "results" / "results_ensemble"
RUNS_DIR = RESULTS_DIR / "runs"
REAL_RUNS_DIR = RESULTS_DIR / "real"
POOL_RUNS_DIR = RESULTS_DIR / "pool"
STATISTICS_DIR = base.PROJECT_ROOT / "statistics" / "ensemble_experiment"
REAL_STATS_DIR = STATISTICS_DIR / "real"
DATA_DIR = base.PROJECT_ROOT / "data"

# ---------------------------------------------------------------------------
# Extended DDD: Minku & Yao 2011, plus the fast/slow drift classification,
# an adaptive per-kind cap on the after-drift mode and a concept pool.
#   - Ensembles: n_learners = 10 Hoeffding trees each (grace_period = 50,
#     NaiveBayesAdaptive leaves; ht_baseline uses the same tree), trained by
#     online bagging with Poisson lambda_low = 1.0 (low diversity) or
#     lambda_high = 0.05 (high diversity).
#   - W: multiplier on old-low's vote weight (1.0 = plain accuracy weights).
#   - min_steps = 40: after a detection, no exit and no fast/slow
#     classification before this many instances.
#   - ref_window = 200: acc_ref, the main model's accuracy before the drift,
#     is its accuracy over its last 200 instances.
#   - tau = 0.10: an accuracy drop of old-low from acc_ref above tau makes
#     the drift "fast", otherwise "slow".
#   - The cap on the after-drift mode, per kind: cap_init = 500 until the
#     kind has cap_min_history = 3 natural exits, then cap_margin = 1.5 x
#     the 90th percentile of its last cap_history = 10 natural exit times,
#     kept within [cap_floor, cap_ceil] = [100, 2000]. A forced exit
#     multiplies it by cap_growth = 1.25 (at most cap_ceil).
#   - pool_size = 5: at most 5 frozen ensembles in the concept pool (0 = no
#     pool).
#   - pool_rule: when the model frozen at an alarm enters the pool.
#     "always": at the alarm. "confirmed": when the after-drift mode ends,
#     and only if neither old-low nor the frozen model itself won it (if one
#     of them did, the alarm was probably false and the frozen model is
#     dropped). Until then it is held aside, in one of the pool_size places.
#   - forced_exit: False turns the cap off (plain DDD exits only).
# ---------------------------------------------------------------------------
DDD = {
    "n_learners": 10,
    "lambda_low": 1.0,
    "lambda_high": 0.05,
    "grace_period": 50,
    "leaf_prediction": "NaiveBayesAdaptive",
    "W": 1.0,
    "min_steps": 40,
    "ref_window": 200,
    "tau": 0.10,
    "cap_init": 500,
    "cap_floor": 100,
    "cap_ceil": 2000,
    "cap_margin": 1.5,
    "cap_growth": 1.25,
    "cap_history": 10,
    "cap_min_history": 3,
    "pool_size": 5,
    "pool_rule": "confirmed",
    "forced_exit": True,
}

# ---------------------------------------------------------------------------
# Streams: what the shared streams.py generates for this experiment. They
# are shorter than experiment 1's because DDD runs live (its errors depend
# on its own alarms, so they can't be cached).
#   - GENERATORS: the same 3 as experiment 1.
#   - STREAM_SIZES: 8 drifts, one every 5,000 instances. A gradual drift
#     lasts 1,000 instances. RECURRING cycles through n_concepts = 3
#     concepts.
#   - MODES: all 4 run and are scored:
#       ABRUPT     8 abrupt drifts                        45,000 instances
#       GRADUAL    8 gradual drifts                       53,000 instances
#       MIXED      4 abrupt + 4 gradual, random order     49,000 instances
#       RECURRING  like MIXED, cycling through 3 concepts 49,000 instances
# ---------------------------------------------------------------------------
GENERATORS = list(base.GENERATORS)
STREAM_SIZES = {
    "n_drifts": 8,
    "drift_every_n": 5_000,
    "gradual_width": 1_000,
    "n_concepts": 3,
}
MODES = ["ABRUPT", "GRADUAL", "MIXED", "RECURRING"]

# ---------------------------------------------------------------------------
# Seeds: SEEDS 201-210. A seed fixes the stream and the online-bagging
# Poisson draws of DDD's ensembles: 3 generators x 4 modes x 10 seeds = 120
# streams, each run once per method. They must not overlap experiment 1's
# seeds (the asserts stop the program if they do).
# ---------------------------------------------------------------------------
SEEDS = list(range(201, 211))
assert not set(SEEDS) & set(base.TUNING_SEEDS), "seeds overlap tuning seeds"
assert not set(SEEDS) & set(base.TEST_SEEDS), "seeds overlap test seeds"

# ---------------------------------------------------------------------------
# Methods and scoring.
#   - DDD's drift signal is one of experiment 1's 7 methods, with its tuned
#     params (selected_params.json), watching new-low's 0/1 error.
#   - BASELINES: ht_baseline, one Hoeffding tree with DDD's tree settings,
#     prequential, never reset, no detection. It is deterministic, so it
#     runs once per stream.
#   - MIN_TRAINING_SIZE (warm-up) and MAX_DELAY (TP window): the same as
#     experiment 1's.
# ---------------------------------------------------------------------------
BASELINES = ["ht_baseline"]
MIN_TRAINING_SIZE = base.MIN_TRAINING_SIZE
MAX_DELAY = base.MAX_DELAY

# ---------------------------------------------------------------------------
# Statistics (step `ddd-stats`), for one method.
#   - STATS["method"]: ens_raw_resetall. It is also the only method run on
#     the real data.
#   - STATS["recovery"]: after a detected real drift, the instances after
#     the detection until the accuracy counted from the detection first
#     reaches level = 95% of the accuracy of the stable period before the
#     drift. It is only checked after min_instances = 50 instances (after 1
#     instance the accuracy is 0% or 100%).
#   - STATS["acc_block"]: the accuracy plots show one point per block of 200
#     instances. MIXED and RECURRING plots are aligned on each drift (their
#     drift positions differ per seed), from pre = 1,000 instances before to
#     post = 5,000 after its start.
# ---------------------------------------------------------------------------
STATS = {
    "method": "ens_raw_resetall",
    "recovery": {"level": 0.95, "min_instances": 50},
    "acc_block": 200,
    "pre": 1000,
    "post": 5000,
}

# ---------------------------------------------------------------------------
# Pool comparison (step `pool`): does freezing models pay off when a concept
# comes back? STATS["method"] runs on RECURRING streams of its own seeds,
# 3 generators x 10 seeds = 30 streams, once per version of the pool.
#   - POOL_SEEDS 211-220: not SEEDS, because the "confirmed" rule was chosen
#     by looking at the runs of SEEDS.
#   - POOL_VERSIONS: what each version changes in DDD.
#   - POOL_STATS["after"]: the accuracy is compared over the first 1,000
#     instances after each drift's end, separately for drifts to a concept
#     seen before and to a new one.
#   - POOL_STATS["comparisons"]: the pairs of versions that are tested.
# ---------------------------------------------------------------------------
POOL_SEEDS = list(range(211, 221))
assert not set(POOL_SEEDS) & set(SEEDS + base.TUNING_SEEDS
                                 + base.TEST_SEEDS), "pool seeds overlap"
POOL_VERSIONS = {
    "no_pool": {"pool_size": 0},
    "keep_all": {"pool_size": 5, "pool_rule": "always"},
    "keep_confirmed": {"pool_size": 5, "pool_rule": "confirmed"},
}
POOL_STATS = {
    "after": 1000,
    "comparisons": [("keep_all", "no_pool"), ("keep_confirmed", "no_pool"),
                    ("keep_confirmed", "keep_all")],
}

# ---------------------------------------------------------------------------
# Real datasets (step `real`): STATS["method"], one run per dataset with
# bagging seed REAL_SEED. Their drift positions are unknown, so only the
# accuracy after the warm-up, the number of detections and the accuracy
# over time are reported.
#   - REAL_DATASETS: per dataset its ARFF file in data/, its length, its
#     md5 (checked before every run: a wrong file would silently change
#     every result) and acc_block, the instances per point of its plot.
#   - From OpenML (MOA's versions):
#       Electricity  OpenML 151, elecNormNew
#       Airlines     OpenML 1169, flight delayed or not
#       Covtype      OpenML 150, covtypeNorm (normalized, original order),
#                    7 classes
#       Poker        OpenML 155, poker-lsn (Poker Hand), 10 classes
#   - From the USP Data Stream Repository (Souza et al.):
#       INSECTS_*    33 features, 6 balanced classes, drifts caused by lab
#                    temperature changes (their positions are not in the
#                    data): abrupt, gradual and incremental-reoccurring
#       NOAA         rain or not, 8 features, 50 years of daily weather
#       Rialto       10 Venice buildings from webcam images, 27 features;
#                    day and night light changes recur
#       GasSensor    6 gases, 128 features, 36 months of sensor ageing
#       Posture      11 activities from body sensors, 3 features
# ---------------------------------------------------------------------------
REAL_SEED = 201
REAL_DATASETS = {
    "Electricity": {
        "file": "electricity.arff",
        "length": 45_312,
        "md5": "8ca97867d960ae029ae3a9ac2c923d34",
        "acc_block": 500,
    },
    "Airlines": {
        "file": "airlines.arff",
        "length": 539_383,
        "md5": "2c1189a18602a2cfdfe952b7d262562b",
        "acc_block": 5_000,
    },
    "Covtype": {
        "file": "covtype.arff",
        "length": 581_012,
        "md5": "9aed5f745bd2f9bea46e1622e9d5a5f3",
        "acc_block": 5_000,
    },
    "Poker": {
        "file": "pokerhand.arff",
        "length": 829_201,
        "md5": "21773aa4931b1815ee7eaa7aaf4c7ac1",
        "acc_block": 5_000,
    },
    "INSECTS_abrupt": {
        "file": "insects_abrupt_balanced.arff",
        "length": 52_848,
        "md5": "09703fa858ee41ecebbb43d18cf1ced2",
        "acc_block": 500,
    },
    "INSECTS_gradual": {
        "file": "insects_gradual_balanced.arff",
        "length": 24_150,
        "md5": "56a737d88dd804551cb1d5d6265411b9",
        "acc_block": 250,
    },
    "INSECTS_incr_reoccurring": {
        "file": "insects_incremental_reoccurring_balanced.arff",
        "length": 79_986,
        "md5": "f0c19875bc9088688205320a07e56a0a",
        "acc_block": 500,
    },
    "NOAA": {
        "file": "noaa.arff",
        "length": 18_159,
        "md5": "43158974ed169303218357082736b98a",
        "acc_block": 200,
    },
    "Rialto": {
        "file": "rialto.arff",
        "length": 82_250,
        "md5": "a9def96c517dd954809971fc803b008f",
        "acc_block": 500,
    },
    "GasSensor": {
        "file": "gas_sensor.arff",
        "length": 13_910,
        "md5": "01415d918926a2dc4872977372fd9cfb",
        "acc_block": 200,
    },
    "Posture": {
        "file": "posture.arff",
        "length": 164_860,
        "md5": "44dc6285b3ad01fd43fda2dc02f65fff",
        "acc_block": 1_000,
    },
}
