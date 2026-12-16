from __future__ import annotations

import csv
import hashlib
import json
import math
import multiprocessing as mp
import time
from bisect import bisect_right
from collections import Counter
from pathlib import Path

import numpy as np

from drift_experiment import config as base
from drift_experiment.pipeline import (
    build_method,
    load_selected_params,
    methods as roster,
)
from drift_experiment.stats import compute_metrics, match_alarms
from ensemble_experiment import config
from ensemble_experiment.ddd import EnsembleFactory, ExtendedDDD, ht_correct
from streams import (
    INIT_FUNCTION,
    concept_ids,
    mark_recurring,
    plan_stream,
    stream_from_plan,
)


# ===========================================================================
# One DDD run, shared by all steps: _run_ddd drives ExtendedDDD over a
# stream, with one of the 7 methods as its drift detector, and RunLogger
# records it: every instance's correctness and number of active ensembles,
# and one row per detection (EPISODE_FIELDS). _save_run writes the run's
# files; meta.json stores the settings that define it (_config_snapshot).
# DDD's settings (ddd_cfg) are config.DDD, except in step `pool`.
# Real data has no ground truth, so its runs leave out TRUTH_FIELDS and
# keep only the NO_TRUTH_SUMMARY values. The logger is the only place where
# DDD meets the ground truth:
#   - each detection is labelled TP / duplicate / FP with the detection
#     study's matching rule (label_alarms), and a TP's fast/slow kind is
#     graded (fast = an abrupt drift);
#   - each pool entry is tagged with the majority true concept over the
#     period its model was main (from the previous exit, or the stream
#     start, to the detection); a recalled entry that wins its episode is
#     re-tagged with that episode's majority concept;
#   - each recall is checked against the true concept. The entry frozen at
#     the same detection is a copy of old-low, so recalling it is not a
#     recall of an earlier concept: it is tracked as recalled_just_added
#     and left out of recall_hit_rate_older;
#   - in_pool: at a TP, whether a model tagged with the concept the drift
#     leads to was stored (pool and waiting copy).
# pool_kept is filled only with pool_rule "confirmed", on the row of the
# exit: whether the model frozen at the alarm entered the pool.
# The files store NaN as empty (CSV) or null (JSON).
# ===========================================================================
EPISODE_FIELDS = [
    "t_detect", "mode_at_detection", "label", "drift_idx", "delay",
    "true_type", "true_recurring", "kind", "kind_correct", "drop", "acc_ref",
    "steps_after", "t_exit", "exit_type", "winner", "cap_used",
    "cap_fast_after", "cap_slow_after", "pool_add_id", "pool_add_tag",
    "pool_evicted_id", "pool_kept", "in_pool", "recalled_pool_id",
    "recalled_just_added",
    "recall_score", "recalled_tag", "true_concept_at_recall", "recall_hit",
]

EXIT_TYPES = ["natural_new_low", "natural_old_high", "natural_recalled",
              "forced", "interrupted", "unfinished"]

TRUTH_FIELDS = ["label", "drift_idx", "delay", "true_type", "true_recurring",
                "kind_correct", "pool_add_tag", "in_pool", "recalled_tag",
                "true_concept_at_recall", "recall_hit"]

NO_TRUTH_SUMMARY = ["acc", "acc_all", "n_detections", "frac_after",
                    "mean_steps_after", "final_cap_fast", "final_cap_slow",
                    "n_recalls"]


def _majority(ids: np.ndarray) -> int | None:
    if len(ids) == 0:
        return None
    return int(Counter(ids.tolist()).most_common(1)[0][0])


def label_alarms(alarms, ground_truth, max_delay):
    truth = sorted(ground_truth, key=lambda d: d["start"])
    m = match_alarms(alarms, truth, max_delay)
    first = {a: k for k, a in enumerate(m.matched) if a is not None}
    starts = [d["start"] for d in truth]
    out = {}
    for a in alarms:
        if a in first:
            k = first[a]
            out[a] = ("TP", k, a - starts[k])
            continue
        k = bisect_right(starts, a) - 1
        if k >= 0 and a <= truth[k]["end"] + max_delay:
            out[a] = ("duplicate", k, a - starts[k])
        else:
            out[a] = ("FP", None, None)
    return out


class RunLogger:
    def __init__(self, concepts: np.ndarray, *, min_training_size: int):
        self.concepts = concepts
        self.min_training_size = min_training_size
        n = len(concepts)
        self.correct = np.zeros(n, dtype=np.int8)
        self.n_active = np.zeros(n, dtype=np.int8)
        self.ddd = None

        self.pool_tags: dict[int, int | None] = {}
        self.pool_add_tag: dict[int, int | None] = {}
        self.stored_tags: dict[int, set] = {}
        self.recall_info: dict[int, dict] = {}
        self.main_since = 0
        self.t_detect = None

    def attach(self, ddd) -> None:
        self.ddd = ddd

    def on_event(self, ev: dict) -> None:
        t = ev["t"]
        kind = ev["type"]
        if kind == "pool_add":
            tag = _majority(self.concepts[self.main_since:t + 1])
            self.pool_tags[ev["id"]] = tag
            self.pool_add_tag[t] = tag
        elif kind == "detection":
            self.t_detect = t
            self.stored_tags[t] = {self.pool_tags.get(i)
                                   for i in self.ddd.pool.ids()}
        elif kind == "recall":
            tag = self.pool_tags.get(ev["id"])
            truth = int(self.concepts[t])
            self.recall_info[self.t_detect] = {
                "recalled_tag": tag,
                "true_concept_at_recall": truth,
                "recall_hit": tag is not None and tag == truth,
            }
        elif kind == "pool_replace":
            self.pool_tags[ev["id"]] = _majority(
                self.concepts[self.t_detect:t + 1])
        elif kind == "exit":
            self.main_since = t + 1

    def record(self, t: int, info: dict) -> None:
        self.correct[t] = bool(info["correct"])
        self.n_active[t] = self.ddd.n_active_ensembles()

    def episode_rows(self, ground_truth, max_delay):
        episodes = self.ddd.episodes
        labels = label_alarms([e["t_detect"] for e in episodes],
                              ground_truth, max_delay)
        truth = sorted(ground_truth, key=lambda d: d["start"])
        rows = []
        for e in episodes:
            label, k, delay = labels[e["t_detect"]]
            true_type = truth[k]["type"] if k is not None else None
            kind_correct = None
            if label == "TP" and e["kind"] is not None:
                kind_correct = ((e["kind"] == "fast")
                                == (true_type == "ABRUPT"))
            rec = self.recall_info.get(e["t_detect"], {})
            rid = e.get("recalled_pool_id")
            rows.append({
                **{f: e.get(f) for f in EPISODE_FIELDS if f in e},
                "label": label,
                "drift_idx": k,
                "delay": delay,
                "true_type": true_type,
                "true_recurring": (truth[k].get("recurring")
                                   if k is not None else None),
                "kind_correct": kind_correct,
                "pool_add_tag": self.pool_add_tag.get(e["t_detect"]),
                "in_pool": (truth[k]["function_after"]
                            in self.stored_tags[e["t_detect"]]
                            if label == "TP" else None),
                "recalled_just_added": (None if rid is None
                                        else rid == e.get("pool_add_id")),
                "recalled_tag": rec.get("recalled_tag"),
                "true_concept_at_recall": rec.get("true_concept_at_recall"),
                "recall_hit": rec.get("recall_hit"),
            })
        return rows

    def summary(self, episode_rows, alarms, ground_truth, length,
                max_delay) -> dict:
        n = len(self.correct)
        warm = self.correct[self.min_training_size:]
        out = {
            "acc": float(warm.mean()) if len(warm) else float("nan"),
            "acc_all": float(self.correct.mean()) if n else float("nan"),
            "n_detections": len(alarms),
        }
        out.update(compute_metrics(alarms, ground_truth, max_delay, length,
                                   self.min_training_size))
        out["frac_after"] = float((self.n_active >= 4).mean())
        out["frac_4"] = float((self.n_active == 4).mean())
        out["frac_5"] = float((self.n_active == 5).mean())
        for et in EXIT_TYPES:
            out[f"exit_{et}"] = sum(r["exit_type"] == et
                                    for r in episode_rows)
        graded = [r for r in episode_rows if r["kind_correct"] is not None]
        out["n_kind_graded"] = len(graded)
        out["kind_acc"] = (sum(r["kind_correct"] for r in graded)
                           / len(graded) if graded else float("nan"))
        recalls = [r for r in episode_rows if r["recall_hit"] is not None]
        out["n_recalls"] = len(recalls)
        out["recall_hit_rate"] = (sum(r["recall_hit"] for r in recalls)
                                  / len(recalls) if recalls
                                  else float("nan"))
        older = [r for r in recalls if not r["recalled_just_added"]]
        out["n_recalls_older"] = len(older)
        out["recall_hit_rate_older"] = (sum(r["recall_hit"] for r in older)
                                        / len(older) if older
                                        else float("nan"))
        steps = [r["steps_after"] for r in episode_rows
                 if r["exit_type"] not in ("interrupted", "unfinished")]
        out["mean_steps_after"] = (float(np.mean(steps)) if steps
                                   else float("nan"))
        cap = self.ddd.cap
        out["final_cap_fast"] = cap.get("fast")
        out["final_cap_slow"] = cap.get("slow")
        return out


def _clean(v):
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def _write_csv(path: Path, fields, rows) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({f: _clean(r.get(f)) for f in fields})


def _json(obj) -> str:
    return json.dumps(obj, indent=1, default=_clean)


def _config_snapshot(ddd_cfg: dict) -> dict:
    return {
        "DDD": ddd_cfg,
        "STREAM_SIZES": config.STREAM_SIZES,
        "MIN_TRAINING_SIZE": config.MIN_TRAINING_SIZE,
        "MAX_DELAY": config.MAX_DELAY,
        "INIT_FUNCTION": INIT_FUNCTION,
        "DETECTOR_ORDER": list(base.TUNING_GRIDS),
        "VOTE": base.VOTE,
        "SENS": base.SENS,
    }


def _alarm_log(det) -> dict:
    return {
        "alarms": list(det.alarms),
        "raw_fires": det.raw_fires,
        **{key: getattr(det, key) for key in ("weights_log", "sens_log")
           if hasattr(det, key)},
        "final_weights": dict(getattr(det, "weights", {})),
        "final_levels": dict(getattr(det, "levels", {})),
    }


def _run_ddd(stream, length: int, concepts, seed: int, method: str,
             params: dict, min_training_size: int, ddd_cfg: dict):
    detector = build_method(method, params)
    logger = RunLogger(concepts, min_training_size=min_training_size)
    ddd = ExtendedDDD(ddd_cfg,
                      EnsembleFactory(stream.get_schema(), ddd_cfg, seed),
                      detector, min_training_size=min_training_size,
                      listener=logger.on_event)
    logger.attach(ddd)
    for t in range(length):
        logger.record(t, ddd.step(t, stream.next_instance()))
    ddd.finish(length - 1)
    return logger, detector


def _save_run(out: Path, logger, detector, meta: dict, params: dict,
              ground_truth, length: int, t0: float, ddd_cfg: dict) -> None:
    truth = ground_truth is not None
    alarms = list(detector.alarms)
    episodes = logger.episode_rows(ground_truth or [], config.MAX_DELAY)
    summary = logger.summary(episodes, alarms, ground_truth or [], length,
                             config.MAX_DELAY)
    if not truth:
        summary = {k: v for k, v in summary.items()
                   if k in NO_TRUTH_SUMMARY or k.startswith("exit_")}
    fields = (EPISODE_FIELDS if truth
              else [f for f in EPISODE_FIELDS if f not in TRUTH_FIELDS])

    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "episodes.csv", fields, episodes)
    np.save(out / "correct.npy", logger.correct)
    (out / "alarms.json").write_text(_json(_alarm_log(detector)))
    (out / "meta.json").write_text(_json({
        **meta,
        "summary": {k: _clean(v) for k, v in summary.items()},
        "config": _config_snapshot(ddd_cfg),
        "detector_params": params,
        "runtime_s": time.perf_counter() - t0,
    }))


# ===========================================================================
# ddd: every (generator, mode, seed, method) run on the synthetic streams,
# by default 3 generators x 4 modes x 10 seeds x (the 7 methods +
# ht_baseline) = 960 runs (run_specs). Each run gets its own folder under
# RUNS_DIR, named <generator>,<mode>,<seed>,<method>:
#   correct.npy   the system's correctness at every instance (int8)
#   episodes.csv  one row per detection (EPISODE_FIELDS)
#   alarms.json   the detector's alarms, raw detector fires, weight and
#                 sensitivity logs, final weights and levels
#   meta.json     the stream, a summary (accuracy, TP/FP/FN, exits, fast/slow
#                 and recall accuracy, caps), the config and the detector
#                 params; written last, so it marks the run as done
# ht_baseline runs one tree instead (ddd.ht_correct): its folder holds
# only correct.npy and meta.json (n_detections = 0).
# ===========================================================================
def run_specs(generators=None, modes=None, seeds=None, methods=None):
    generators = config.GENERATORS if generators is None else generators
    modes = config.MODES if modes is None else modes
    seeds = config.SEEDS if seeds is None else seeds
    methods = (roster(load_selected_params()) + config.BASELINES
               if methods is None else methods)
    return [(g, m, s, meth) for g in generators for m in modes
            for s in seeds for meth in methods]


def run_one(spec: tuple[str, str, int, str], *, overrides: dict | None = None,
            out_root=None, min_training_size: int | None = None,
            ddd_cfg: dict | None = None) -> str:
    ddd_cfg = config.DDD if ddd_cfg is None else ddd_cfg
    generator, mode, seed, method = spec
    name = ",".join(map(str, spec))
    out = (config.RUNS_DIR if out_root is None else Path(out_root)) / name
    if (out / "meta.json").exists():
        return name
    min_training_size = (config.MIN_TRAINING_SIZE
                         if min_training_size is None else min_training_size)

    t0 = time.perf_counter()
    plan = plan_stream(generator, mode, seed,
                       **{**config.STREAM_SIZES, **(overrides or {})})
    stream = stream_from_plan(plan)
    ground_truth = mark_recurring(plan)
    length = plan["length"]
    meta = {
        "generator": generator,
        "mode": mode,
        "seed": seed,
        "method": method,
        "length": length,
        "n_drifts": len(ground_truth),
        "ground_truth": ground_truth,
        "functions": plan["functions"],
        "overrides": overrides,
        "min_training_size": min_training_size,
    }

    if method in config.BASELINES:
        correct = ht_correct(stream, length, ddd_cfg)
        warm = correct[min_training_size:]
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "correct.npy", correct)
        (out / "meta.json").write_text(_json({
            **meta,
            "summary": {
                "acc": float(warm.mean()) if len(warm) else float("nan"),
                "acc_all": (float(correct.mean()) if len(correct)
                            else float("nan")),
                "n_detections": 0,
            },
            "config": _config_snapshot(ddd_cfg),
            "runtime_s": time.perf_counter() - t0,
        }))
        return name

    params = load_selected_params()
    logger, detector = _run_ddd(stream, length, concept_ids(plan), seed,
                                method, params, min_training_size, ddd_cfg)
    _save_run(out, logger, detector, meta, params, ground_truth, length, t0,
              ddd_cfg)
    return name


def ddd(workers: int, generators=None, modes=None, seeds=None,
        methods=None) -> None:
    specs = run_specs(generators, modes, seeds, methods)
    pending = [s for s in specs if not (
        config.RUNS_DIR / ",".join(map(str, s)) / "meta.json").exists()]
    print(f"{len(specs)} runs, {len(pending)} to do.")
    if pending:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            results = pool.imap_unordered(run_one, pending)
            for i, name in enumerate(results, 1):
                print(f"  [{i}/{len(pending)}] {name}", flush=True)


# ===========================================================================
# pool: the pool comparison. STATS["method"] on the RECURRING streams of
# POOL_SEEDS, once per version of config.POOL_VERSIONS (config.DDD with that
# version's settings): 3 generators x 10 seeds x 3 versions = 90 runs. All
# versions see the same streams. A run's folder is
# POOL_RUNS_DIR/<version>/<generator>,RECURRING,<seed>,<method>, with the
# same files as a run of step ddd.
# ===========================================================================
def pool_specs() -> list[tuple[str, tuple]]:
    return [(version, (g, "RECURRING", s, config.STATS["method"]))
            for g in config.GENERATORS for s in config.POOL_SEEDS
            for version in config.POOL_VERSIONS]


def pool_run_one(task: tuple[str, tuple]) -> str:
    version, spec = task
    name = run_one(spec, out_root=config.POOL_RUNS_DIR / version,
                   ddd_cfg={**config.DDD, **config.POOL_VERSIONS[version]})
    return f"{version}/{name}"


def pool(workers: int) -> None:
    tasks = pool_specs()
    pending = [(v, s) for v, s in tasks if not (
        config.POOL_RUNS_DIR / v / ",".join(map(str, s))
        / "meta.json").exists()]
    print(f"{len(tasks)} runs, {len(pending)} to do.")
    if pending:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as procs:
            results = procs.imap_unordered(pool_run_one, pending)
            for i, name in enumerate(results, 1):
                print(f"  [{i}/{len(pending)}] {name}", flush=True)


# ===========================================================================
# real: DDD on the real datasets (STATS["method"] with seed REAL_SEED, one
# run each); their statistics are made by step ddd-stats. Every dataset's
# ARFF in data/ is checked against its md5 first. A run's folder under
# REAL_RUNS_DIR, named <dataset>,<seed>,<method>, holds the same files as a
# synthetic DDD run, minus everything that needs a ground truth: no TP/FP
# labels, fast/slow grading or pool tags in episodes.csv, and a summary of
# accuracy, detections, exits, caps and recalls only.
# ===========================================================================
def dataset_path(name: str) -> Path:
    spec = config.REAL_DATASETS[name]
    path = config.DATA_DIR / spec["file"]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found — it is committed in "
                                f"data/ (git checkout data/)")
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != spec["md5"]:
        raise ValueError(f"{path}: md5 {md5} != {spec['md5']} — "
                         f"restore it with git checkout data/")
    return path


def real_run_one(spec: tuple[str, int, str]) -> str:
    from capymoa.stream import ARFFStream

    dataset, seed, method = spec
    name = ",".join(map(str, spec))
    out = config.REAL_RUNS_DIR / name
    if (out / "meta.json").exists():
        return name
    t0 = time.perf_counter()
    length = config.REAL_DATASETS[dataset]["length"]
    stream = ARFFStream(str(dataset_path(dataset)))
    params = load_selected_params()
    logger, detector = _run_ddd(stream, length,
                                np.zeros(length, dtype=np.int64), seed,
                                method, params, config.MIN_TRAINING_SIZE,
                                config.DDD)
    assert not stream.has_more_instances(), \
        f"{dataset}: more than {length} instances"
    meta = {"dataset": dataset, "seed": seed, "method": method,
            "length": length}
    _save_run(out, logger, detector, meta, params, None, length, t0,
              config.DDD)
    return name


def real(workers: int, datasets=None) -> None:
    datasets = list(config.REAL_DATASETS) if datasets is None else datasets
    for d in datasets:
        dataset_path(d)
    specs = [(d, config.REAL_SEED, config.STATS["method"]) for d in datasets]
    pending = [s for s in specs if not (
        config.REAL_RUNS_DIR / ",".join(map(str, s)) / "meta.json").exists()]
    print(f"{len(specs)} runs, {len(pending)} to do.")
    if pending:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            results = pool.imap_unordered(real_run_one, pending)
            for i, name in enumerate(results, 1):
                print(f"  [{i}/{len(pending)}] {name}", flush=True)
