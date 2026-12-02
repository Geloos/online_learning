# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Thesis repo with two chained experiments on synthetic CapyMOA drift streams:

1. **`drift_experiment/`**: build and test drift-detection methods. Seven detectors are tuned
   on a Hoeffding tree's 0/1 error, the best ones form two clusters, and three ensemble
   methods combine their alarms. Stream design and tuning grids follow Cerqueira et al.'s
   benchmark; all code is our own (their repo is unlicensed, never copy from it).
2. **`ensemble_experiment/`**: an extended DDD learner (Minku & Yao 2011) that uses those
   detection methods as its drift detector, on synthetic streams and on real datasets.

## File system

```
main.py                    the only entry point; every step is a subcommand
streams.py                 shared stream generator: SEA, Agrawal, Sine;
                           ABRUPT / GRADUAL / MIXED / RECURRING
data/                      the 11 real datasets as ARFF (committed, md5-checked)

drift_experiment/          experiment 1
  config.py                every setting and path
  detectors.py             make_detector / reset_detector, and the 4 method classes:
                           SingleDetector and the 3 ensembles (one common interface)
  pipeline.py              steps cache, tune, select, test; build_method builds any
                           of the 7 methods
  stats.py                 scoring (alarm <-> drift matching, TF2), step stats, plots
  tests/                   test_detectors, test_pipeline, test_stats

ensemble_experiment/       experiment 2
  config.py                every setting and path (imports experiment 1's config as base)
  ddd.py                   DDD: Hoeffding trees + online bagging, accuracy trackers,
                           adaptive cap, concept pool, the ExtendedDDD state machine,
                           and ht_correct (the single-tree baseline)
  pipeline.py              steps ddd and real: run, save one folder per run
  stats.py                 step ddd-stats: tables and plots of the synthetic and real runs
  tests/                   test_ddd, test_pipeline, test_stats

results/                   run outcomes (gitignored)
  results_drift_experiment/
    cache/<gen>,<mode>,<seed>/          errors.npy, ht_accuracy.npy, ground_truth.json, meta.json
    tuning/                             tuning_runs.csv, selected_params.json, tuning_summary.csv
    test/<gen>,<mode>,<seed>,<method>/  alarms.json, weights.csv, sensitivity.csv,
                                        raw_fires.csv, meta.json
  results_ensemble/
    runs/<gen>,<mode>,<seed>,<method>/  episodes.csv, correct.npy, alarms.json, meta.json
                                        (ht_baseline: correct.npy, meta.json)
    real/<dataset>,<seed>,<method>/     the same files, without the ground-truth fields

statistics/                tables and plots (gitignored)
  drift_experiment/        runs.csv, delays.csv, metrics.csv, significance.csv,
                           per_type_mixed.csv, runtime.csv, <MODE>/{singles,ensembles}.png
  ensemble_experiment/     drifts.csv, recovery.csv, baseline.csv, accuracy_200_<MODE>.png,
                           real/<dataset>/{accuracy.csv, accuracy_over_time.png}
```

- Both experiments have a `pipeline.py` and a `stats.py`; they are always imported by
  package (`drift_experiment.pipeline`, `ensemble_experiment.stats`, ...).
- The repo root must be on `sys.path` (`import streams`): `main.py` and pytest
  (`pythonpath = .`) handle it.
- `drift_experiment/pipeline.py` imports `stats.compute_metrics`, so
  `drift_experiment/stats.py` never imports from `pipeline.py`.

## Workflow

```
.venv\Scripts\python.exe main.py [--workers N] [--only drift_experiment|ensemble_experiment] [--dry-run]
.venv\Scripts\python.exe main.py STEP [--workers N] [step options]   # one step; STEP -h
.venv\Scripts\python.exe -m pytest                  # both suites
.venv\Scripts\python.exe -m pytest -m "not jvm"     # unit tests only, no JVM
```

Without a step, `main.py` runs all 8 steps in the order below, each as a subprocess, and
stops at the first failure. Every step is resumable: a run folder is done when its
`meta.json` exists (written last), a tuning combination when it has a row for every
tuning stream.

| Step | Reads | Writes |
|---|---|---|
| `cache` | streams | `cache/` for the 102 tuning streams |
| `tune` | `cache/` | `tuning/tuning_runs.csv` (233 combinations × 102 streams) |
| `select` | `tuning_runs.csv` | `selected_params.json` (params + clusters), `tuning_summary.csv` |
| `test` | `selected_params.json`, `cache/` | caches the 153 test streams, then `test/` (7 methods each) |
| `stats` | `test/` only | `statistics/drift_experiment/` |
| `ddd` | `selected_params.json`, streams | `results_ensemble/runs/` (960 runs: DDD × 7 methods + `ht_baseline`) |
| `real` | `selected_params.json`, `data/` | `results_ensemble/real/` (11 runs) |
| `ddd-stats` | `runs/` and `real/` only | `statistics/ensemble_experiment/` |

- `selected_params.json` feeds everything after `select`: changing a grid or the scoring
  means rerunning `tune` → `select` → `test` → `stats`, then `ddd` → `real` → `ddd-stats`.
  Experiment 1's `stats` skips test runs whose `meta.selected_params` differ from the
  current file.
- Each worker starts its own JVM. On this machine (12 cores, 16 GB) use 6 workers and
  `CAPYMOA_JVM_ARGS="-Xmx1g -Xss10M"` (capymoa's default lets each JVM grow to 8 GB).
- JVM tests carry the `jvm` marker.

## Logic

### Streams (`streams.py`)
- A stream is fully defined by (generator, mode, seed). A drift switches the
  classification function: abrupt drifts instantly, gradual drifts blend the old and new
  concept over a width. MIXED shuffles half abrupt, half gradual. RECURRING cycles through 3
  functions, so concepts come back (same function, fresh instance seed).
- The RNG consumption order is documented in the module and must not change, or every
  cached stream and ground truth changes.
- capymoa's `GradualDrift(position=...)` is the drift center, so streams pass `start`/`end`.

| | Experiment 1 | Experiment 2 |
|---|---|---|
| Drifts | 30, one every 10,000 | 8, one every 5,000 |
| Gradual width | 2,000 | 1,000 |
| Modes | ABRUPT, GRADUAL (tuning + test), MIXED (test) | all 4 |
| Seeds | tuning 1–17, test 101–117 | 201–210 (real data: 201) |

All seed sets are disjoint (asserted in the configs).

### Experiment 1: detection methods
1. **Cache.** One Hoeffding tree per stream (capymoa defaults, `HT_PARAMS`) learns
   prequentially and is never reset. Its first 1,000 instances are warm-up (errors stored
   as -1). Since nothing ever changes the tree, its 0/1 errors are the same whatever
   detector watches them: they're computed once and every method replays them
   (`pipeline.replay`).
2. **Scoring** (`stats.py`, also used by tuning and DDD). Drift k's window is
   [start_k, end_k + 500]. The first alarm in the window is the drift's one TP, with delay =
   alarm − start_k. Further alarms in the same window count as nothing (only `n_dup`). An
   alarm outside every window is an FP; a drift without an alarm is an FN.
   - NDT_k = delay_k / (end_k − start_k + 500), in [0, 1].
   - Timely recall R_t = recall × (1 − mean NDT).
   - **TF2** = 5·P·R_t / (4·P + R_t): recall and speed count twice as much as precision,
     and precision still stops a detector that fires all the time.
   - `far` = false alarms per 1,000 monitored instances.
3. **Tune.** Every grid combination of the 7 detectors (STEPD, SEED, HDDMWeighted, RDDM,
   DDM, HDDMAverage, ADWIN; 233 combinations) runs on the 102 tuning streams. Parameters
   not in a grid keep capymoa's defaults.
4. **Select.** Per detector and mode (ABRUPT, GRADUAL), the combination with the best mean
   TF2 wins (ties: higher precision). Per mode, the 2 detectors with the best winning TF2
   form that mode's cluster (ties: precision, then grid order). A detector can be in both
   clusters with different params. Members are named `<detector>_<cluster>`.
5. **Methods** (the same 7 in both experiments, built by `pipeline.build_method`). All share
   one interface (`detectors.py`): `update(t, err)` is True on an alarm, `alarms` and
   `raw_fires` record them, and `reset()` clears the detectors' statistics and any waiting
   vote but keeps what an ensemble has learned (weights, levels).
   - `single_<member>` × 4 (`SingleDetector`): one detector alone.
   - `ens_raw_resetall`: any member's alarm is an alarm, and resets all members.
   - `ens_cluster_vote`: an alarm needs 2 votes from the same cluster within 250
     instances, or 1 vote from a member at full weight. The member that fired first
     gains weight, the later one loses it (weights within [0.5, 1.0]). Every alarm resets
     all members.
   - `ens_cluster_sens`: the same pair rule, no weights. The member that fired later gets
     more sensitive (its threshold moves by levels, up to 3). A raised level builds a new
     detector with the new threshold, because capymoa caches thresholds in Java fields
     that can't be changed mid-stream.
   - capymoa detectors restart their own statistics after firing; `reset_detector` also
     calls MOA's `resetLearning()` because `reset()` only clears the Python side.
6. **Test.** The 7 methods run on the 153 test streams (seeds never used in tuning).
7. **Stats.** Per method × mode (51 runs: 3 generators × 17 seeds): mean ± std of
   precision, recall, TF2, NDT and far, and the median delay over detected drifts
   (`metrics.csv`, bar charts). Wilcoxon on TF2: each ensemble vs each single, each cluster
   ensemble vs the other ensembles. MIXED's abrupt vs gradual drifts separately. Run times.

### Experiment 2: extended DDD
1. **Learner** (`ddd.py`). DDD keeps online-bagging ensembles of 10 Hoeffding trees
   (grace 50, NB-adaptive leaves). Each tree trains k ~ Poisson(λ) times per instance, as k
   separate calls (one weight-k call is not equivalent for NB-adaptive trees). Before a
   drift, new-low (λ = 1) predicts alone and new-high (λ = 0.05) only learns. New
   ensembles come from an `EnsembleFactory` seeded with the run's seed.
2. **Drift detector.** One of experiment 1's 7 methods, built by `pipeline.build_method`
   with `selected_params.json` and passed to `ExtendedDDD`, watching new-low's 0/1 error.
   It resets on every alarm and on every exit whose winner isn't new-low (the watched
   model changes).
3. **After an alarm.** The ending concept's main model is frozen into the concept pool (MOA
   `copy()`, since Python `deepcopy` doesn't copy the Java trees; at most 5 entries). The
   ensembles are reassigned as in the paper, and new-low, old-low, old-high and a recalled
   pool model vote, weighted by their accuracy since the detection.
4. **Extensions.**
   - At `min_steps` (40) after the detection the drift is classified "fast" if old-low's
     accuracy dropped from before the drift by more than τ (0.10), else "slow", and the
     best-scoring pool entry is recalled as a voter.
   - From then on, every instance checks the exits in order: new-low beats every voter;
     old-high clearly beats every other (acc − std > other acc + std); the recalled model
     clearly beats every other; or, **forced**, the phase has lasted the cap of its kind,
     and the most accurate voter wins (only here can old-low win).
   - The cap per kind starts at 500; after 3 natural exits it is 1.5 × the 90th percentile
     of the last 10 natural exit times (within 100–2000); a forced exit multiplies it by
     1.25. `forced_exit = False` gives plain DDD exits.
   - An alarm during the after-drift phase **interrupts** it: no pool entry, the ensembles
     are reassigned again, the reference accuracy from before the first alarm is kept, and
     the phase restarts.
5. **Runs** (step `ddd`). 3 generators × 4 modes × 10 seeds × (7 methods + `ht_baseline`) =
   960 live runs (no cache: DDD's errors depend on its own alarms). `ht_baseline`
   (`ddd.ht_correct`) is one Hoeffding tree with DDD's tree settings, never reset, no
   detection; it is deterministic, so it runs once per stream.
6. **Ground truth** meets DDD only in `pipeline.RunLogger`: alarms are labelled TP /
   duplicate / FP with experiment 1's matching rule, fast/slow is graded (fast = abrupt
   drift), pool entries are tagged with their true concept, and recalls are checked
   against it. `_save_run` writes every run's files; real-data runs leave out the
   ground-truth fields.
7. **Real data** (step `real`). `ens_raw_resetall`, seed 201, one run per dataset: OpenML
   Electricity, Airlines, Covtype, Poker; USP INSECTS (abrupt, gradual,
   incremental-reoccurring), NOAA, Rialto, GasSensor, Posture.
8. **Statistics** (step `ddd-stats`, `stats.stats()`), for `ens_raw_resetall`:
   - synthetic runs: per detected real drift, the accuracy over the stable period before
     it, from the drift to its detection, and the instances until accuracy since the
     detection reaches 95% of the before accuracy (medians per mode); DDD vs `ht_baseline`
     accuracy per mode × generator; median accuracy per 200-instance block (whole stream
     for ABRUPT/GRADUAL, aligned on each drift for MIXED/RECURRING);
   - real runs (no drift positions): accuracy after the warm-up, number of detections,
     accuracy over time.
