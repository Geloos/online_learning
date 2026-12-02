from __future__ import annotations

import csv
import itertools
import json
import multiprocessing as mp
import time

import numpy as np
import pandas as pd

from drift_experiment import config
from drift_experiment.detectors import (
    ClusterSensitivityEnsemble,
    ClusterVoteEnsemble,
    make_detector,
    RawResetAllEnsemble,
    SingleDetector,
)
from drift_experiment.stats import compute_metrics
from streams import INIT_FUNCTION, make_stream, stream_id


# ===========================================================================
# cache: one prequential Hoeffding-tree pass per stream, saved under
# cache/<stream id>/ as errors.npy (0/1 per instance, -1 during the
# warm-up), ht_accuracy.npy, ground_truth.json and meta.json (written last,
# so it marks the stream as done). The tree is never reset and no detector
# changes it, so its errors are the same whatever detector watches them:
# tune and test replay them instead of rerunning the tree. Default streams:
# the tuning ones (every generator x tuning mode x tuning seed); test()
# passes the test streams.
# ===========================================================================
def tuning_stream_specs() -> list[tuple[str, str, int]]:
    return [(g, mode, s) for g in config.GENERATORS
            for mode in config.TUNING_MODES for s in config.TUNING_SEEDS]


def is_cached(sid: str) -> bool:
    d = config.CACHE_DIR / sid
    return (d / "meta.json").exists() and (d / "errors.npy").exists()


def load_cache(sid: str) -> tuple[np.ndarray, list[dict], dict]:
    if not is_cached(sid):
        raise FileNotFoundError(
            f"stream {sid!r} is not cached yet — run "
            f"`python main.py cache` (tuning) or `test` first"
        )
    d = config.CACHE_DIR / sid
    errors = np.load(d / "errors.npy")
    ground_truth = json.loads((d / "ground_truth.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    return errors, ground_truth, meta


def cache_stream(spec: tuple[str, str, int], **plan_overrides) -> str:
    generator, mode, seed = spec
    sid = stream_id(generator, mode, seed)
    if is_cached(sid):
        return sid

    from capymoa.classifier import HoeffdingTree

    t0 = time.perf_counter()
    stream, ground_truth, plan = make_stream(
        generator, mode, seed, **{**config.STREAM_SIZES, **plan_overrides})
    n = plan["length"]
    ht = HoeffdingTree(schema=stream.get_schema(), **config.HT_PARAMS)
    errors = np.full(n, -1, dtype=np.int8)
    accuracy = np.full(n, np.nan, dtype=np.float32)
    seen = 0
    correct = 0
    for t in range(n):
        inst = stream.next_instance()
        if t >= config.MIN_TRAINING_SIZE:
            pred = ht.predict(inst)
            err = int(pred is None or int(pred) != int(inst.y_index))
            errors[t] = err
            seen += 1
            correct += 1 - err
            accuracy[t] = correct / seen
        ht.train(inst)

    out = config.CACHE_DIR / sid
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "errors.npy", errors)
    np.save(out / "ht_accuracy.npy", accuracy)
    (out / "ground_truth.json").write_text(json.dumps(ground_truth, indent=1))
    meta = {
        "generator": generator,
        "mode": mode,
        "seed": seed,
        "length": n,
        "min_training_size": config.MIN_TRAINING_SIZE,
        "plan_overrides": plan_overrides,
        "final_accuracy": float(accuracy[n - 1]),
        "runtime_s": time.perf_counter() - t0,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return sid


def cache(workers: int, specs=None) -> None:
    specs = tuning_stream_specs() if specs is None else specs
    pending = [s for s in specs if not is_cached(stream_id(*s))]
    print(f"Cache dir: {config.CACHE_DIR}")
    print(f"{len(specs)} streams, {len(pending)} to cache.")
    if pending:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            results = pool.imap_unordered(cache_stream, pending)
            for i, sid in enumerate(results, 1):
                print(f"  [{i}/{len(pending)}] {sid}", flush=True)


# ===========================================================================
# tune: every combination of every detector's grid (all_tasks, as
# sorted-key JSON) runs on the cached errors of the 102 tuning streams.
# Each run is scored by stats.compute_metrics (the matching rule and TF2
# are explained there) and saved as one row per stream in tuning_runs.csv.
# A combination with a row for every tuning stream is done, so tune
# resumes where it stopped.
# ===========================================================================
def replay(det, errors) -> list[int]:
    for t, e in enumerate(errors):
        if e >= 0:
            det.update(t, int(e))
    return det.alarms


ROW_FIELDS = [
    "detector", "params", "generator", "mode", "seed",
    "tp", "fp", "fn", "precision", "recall", "ndt", "tf2",
    "mean_delay", "far",
]


def all_tasks() -> list[tuple[str, str]]:
    tasks = []
    for name, grid in config.TUNING_GRIDS.items():
        combos = [dict(zip(grid, values))
                  for values in itertools.product(*grid.values())]
        tasks += [(name, json.dumps(c, sort_keys=True)) for c in combos]
    return tasks


_STREAMS: list = []


def _load_streams(ids: list[str]) -> None:
    _STREAMS[:] = [(sid, *load_cache(sid)) for sid in ids]


def _run_config(task: tuple[str, str]) -> list[dict]:
    detector, params_json = task
    params = json.loads(params_json)
    rows = []
    for sid, errors, truth, meta in _STREAMS:
        alarms = replay(SingleDetector(detector,
                                       make_detector(detector, params)),
                        errors)
        generator, mode, seed = sid.split(",")
        rows.append({
            "detector": detector, "params": params_json,
            "generator": generator, "mode": mode, "seed": int(seed),
            **compute_metrics(alarms, truth, config.MAX_DELAY,
                              meta["length"], config.MIN_TRAINING_SIZE),
        })
    return rows


def tune(workers: int, limit: int | None = None) -> None:
    ids = [stream_id(*spec) for spec in tuning_stream_specs()]
    missing = [s for s in ids if not is_cached(s)]
    if missing:
        raise SystemExit(f"{len(missing)} tuning streams are not cached yet "
                         f"(e.g. {missing[0]}) - run `python main.py cache` "
                         f"first")
    tasks = all_tasks()[:limit]
    csv_path = config.TUNING_RUNS_CSV
    done = {}
    if csv_path.exists():
        done = (pd.read_csv(csv_path)
                .groupby(["detector", "params"]).size().to_dict())
    pending = [t for t in tasks if done.get(t, 0) < len(ids)]
    print(f"{len(tasks)} configs x {len(ids)} streams; {len(pending)} still "
          f"to evaluate.")
    if pending:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(workers, initializer=_load_streams, initargs=(ids,))
        with pool:
            results = pool.imap_unordered(_run_config, pending)
            for i, rows in enumerate(results, 1):
                pd.DataFrame(rows, columns=ROW_FIELDS).to_csv(
                    csv_path, mode="a", index=False,
                    header=not csv_path.exists())
                print(f"  [{i}/{len(pending)}] configs done", flush=True)
    print(f"Done - {csv_path}")


# ===========================================================================
# select: reads tuning_runs.csv, ignoring rows of combinations no longer in
# a grid, and stops if any combination is not fully tuned. Per tuning mode
# and detector, the combination with the best mean TF2 over the mode's
# streams wins (ties: higher precision). Per mode, the 2 detectors with the
# best winning TF2 form that mode's cluster (ties: higher precision, then
# grid order). Writes selected_params.json (each detector's winner per
# mode, plus "clusters") and tuning_summary.csv (the winners with their
# mean scores, rank and in_cluster).
# ===========================================================================
METRIC_COLS = ["tf2", "precision", "recall", "ndt", "mean_delay", "far"]


def pick(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    means = (df.groupby(["mode", "detector", "params"])
             .agg(n_streams=("tf2", "size"),
                  **{f"mean_{c}": (c, "mean") for c in METRIC_COLS})
             .reset_index())
    best = (means.sort_values(["mean_tf2", "mean_precision", "params"],
                              ascending=[False, False, True])
            .groupby(["mode", "detector"]).head(1))
    best = (best.assign(_order=best["detector"].map(
                list(config.TUNING_GRIDS).index))
            .sort_values(["mode", "mean_tf2", "mean_precision", "_order"],
                         ascending=[True, False, False, True]))
    best["rank"] = best.groupby("mode").cumcount() + 1
    best["in_cluster"] = best["rank"] <= 2
    selected, clusters = {}, {}
    for mode in config.TUNING_MODES:
        rows = best[best["mode"] == mode].sort_values("_order")
        selected[mode] = {d: json.loads(p)
                          for d, p in zip(rows["detector"], rows["params"])}
        clusters[mode] = rows[rows["in_cluster"]]["detector"].tolist()
    selected["clusters"] = clusters
    return selected, best.drop(columns="_order").reset_index(drop=True)


def select() -> None:
    df = pd.read_csv(config.TUNING_RUNS_CSV).drop_duplicates(
        subset=["detector", "params", "generator", "mode", "seed"],
        keep="last")
    tasks = all_tasks()
    keep = set(tasks)
    df = df[[t in keep for t in zip(df["detector"], df["params"])]]
    counts = df.groupby(["detector", "params"]).size().to_dict()
    unfinished = [t for t in tasks
                  if counts.get(t, 0) < len(tuning_stream_specs())]
    if unfinished:
        raise SystemExit(f"{len(unfinished)} of {len(tasks)} combinations "
                         f"are not fully tuned - run `python main.py tune` "
                         f"first")
    selected, summary = pick(df)
    out_json = config.SELECTED_PARAMS
    out_json.write_text(json.dumps(selected, indent=2))
    summary.to_csv(config.TUNING_DIR / "tuning_summary.csv", index=False)

    print("Best config per detector x mode (mean over the mode's tuning "
          "streams), ranked by TF2:")
    print(summary[["mode", "rank", "detector", "in_cluster", "mean_tf2",
                   "mean_precision", "mean_recall", "mean_ndt",
                   "mean_mean_delay", "mean_far"]]
          .to_string(index=False, float_format="{:.3f}".format))
    print("\nClusters (top 2 per mode by TF2): "
          + "; ".join(f"{mode} = {' + '.join(dets)}"
                      for mode, dets in selected["clusters"].items()))
    print(f"\nWrote {out_json} and tuning_summary.csv")


# ===========================================================================
# test: caches the test streams (every generator x mode x test seed), then
# runs the 7 roster methods on each, replaying the cached errors. The
# members are select's clusters (2 detectors per mode), named
# <detector>_<cluster> and run with that cluster's tuned params:
# single_<member> x4, ens_raw_resetall, ens_cluster_vote and
# ens_cluster_sens (detectors.py). One run = one method on one stream, saved
# under test/<stream id>,<method>/ as alarms.json, weights.csv,
# sensitivity.csv, raw_fires.csv and meta.json (written last, so it marks
# the run as done). stats.load_runs reads them back.
# ===========================================================================
def test_stream_specs() -> list[tuple[str, str, int]]:
    return [(g, mode, s) for g in config.GENERATORS
            for mode in config.MODES for s in config.TEST_SEEDS]


def load_selected_params() -> dict:
    path = config.SELECTED_PARAMS
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — run tuning first "
            f"(`python main.py tune`, then `select`)")
    return json.loads(path.read_text())


def members(selected_params: dict) -> dict[str, tuple[str, str]]:
    clusters = selected_params["clusters"]
    return {f"{det}_{cluster}": (det, cluster)
            for cluster in config.TUNING_MODES
            for det in config.TUNING_GRIDS if det in clusters[cluster]}


def methods(selected_params: dict) -> list[str]:
    return ([f"single_{m}" for m in members(selected_params)]
            + config.ENSEMBLE_METHODS)


def build_method(method: str, selected_params: dict):
    if method not in methods(selected_params):
        raise ValueError(f"unknown detection method: {method!r}")
    mem = members(selected_params)
    order = list(mem)
    cluster_of = {m: c for m, (_, c) in mem.items()}
    detector_of = {m: d for m, (d, _) in mem.items()}
    params_of = {m: selected_params[c][d] for m, (d, c) in mem.items()}
    if method.startswith("single_"):
        m = method.removeprefix("single_")
        return SingleDetector(m, make_detector(detector_of[m], params_of[m]))
    detectors = {m: make_detector(detector_of[m], params_of[m]) for m in order}
    if method == "ens_raw_resetall":
        return RawResetAllEnsemble(detectors=detectors, order=order)
    if method == "ens_cluster_vote":
        return ClusterVoteEnsemble(
            detectors=detectors,
            clusters=cluster_of,
            order=order,
            window=config.VOTE["WINDOW"],
            w_init=config.VOTE["W_INIT"],
            w_max=config.VOTE["W_MAX"],
            w_floor=config.VOTE["W_FLOOR"],
            step=config.VOTE["STEP"],
        )
    if method == "ens_cluster_sens":
        sens = config.SENS
        scales = {m: sens["SCALE"][detector_of[m]] for m in order}
        return ClusterSensitivityEnsemble(
            detectors=detectors,
            clusters=cluster_of,
            order=order,
            base_thresholds={m: float(params_of[m][scales[m][0]])
                             for m in order},
            scales=scales,
            prob_max=sens["PROB_MAX"],
            std_level_min=sens["STD_LEVEL_MIN"],
            window=sens["WINDOW"],
            late_step=sens["LATE_STEP"],
            l_max=sens["L_MAX"],
            rebuild_fn=lambda m, value: make_detector(
                detector_of[m], {**params_of[m], scales[m][0]: value}),
        )
    raise ValueError(f"no builder for detection method: {method!r}")


_PARAMS: dict = {}


def _run_and_save(task: tuple[str, str, int, str]) -> tuple[str, str, float]:
    if not _PARAMS:
        _PARAMS.update(load_selected_params())
    generator, mode, seed, method = task
    sid = stream_id(generator, mode, seed)
    errors, ground_truth, cached = load_cache(sid)
    t0 = time.perf_counter()
    det = build_method(method, _PARAMS)
    alarms = replay(det, errors)
    runtime = time.perf_counter() - t0

    out = config.TEST_DIR / f"{sid},{method}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "alarms.json").write_text(
        json.dumps({"alarms": [int(t) for t in alarms]}))
    raw = det.raw_fires
    tables = {
        "weights.csv": (["t", "detector", "w"],
                        getattr(det, "weights_log", [])),
        "sensitivity.csv": (["t", "detector", "level", "threshold",
                             "reason"], getattr(det, "sens_log", [])),
        "raw_fires.csv": (["t", "detector"], raw),
    }
    for name, (fields, rows) in tables.items():
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    meta = {
        "method": method,
        "generator": generator,
        "mode": mode,
        "seed": seed,
        "sid": sid,
        "length": cached["length"],
        "runtime_s": runtime,
        "n_alarms": len(alarms),
        "n_raw_fires": len(raw),
        "final_weights": (dict(det.weights)
                          if method == "ens_cluster_vote" else None),
        "final_levels": (dict(det.levels)
                         if method == "ens_cluster_sens" else None),
        "ground_truth": ground_truth,
        "selected_params": _PARAMS,
        "config": {
            "STREAM_SIZES": config.STREAM_SIZES,
            "INIT_FUNCTION": INIT_FUNCTION,
            "HT_PARAMS": config.HT_PARAMS,
            "MIN_TRAINING_SIZE": config.MIN_TRAINING_SIZE,
            "MAX_DELAY": config.MAX_DELAY,
            "DETECTOR_ORDER": list(config.TUNING_GRIDS),
            "VOTE": config.VOTE,
            "SENS": config.SENS,
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return sid, method, runtime


def test(workers: int, only: list[str] | None = None) -> None:
    selected = load_selected_params()
    print(f"Tuned params: {config.SELECTED_PARAMS}")

    specs = test_stream_specs()
    print("Test streams:")
    cache(workers, specs)

    roster = methods(selected)
    chosen = only or roster
    unknown = sorted(set(chosen) - set(roster))
    if unknown:
        raise SystemExit(f"not in the roster {roster}: {unknown}")
    units = [(g, m, s, meth) for (g, m, s) in specs for meth in chosen
             if not (config.TEST_DIR / f"{stream_id(g, m, s)},{meth}"
                     / "meta.json").exists()]
    print(f"\nTest runs: {len(specs)} streams x {len(chosen)} methods; "
          f"{len(units)} still to run.")
    config.TEST_DIR.mkdir(parents=True, exist_ok=True)
    if units:
        ctx = mp.get_context("spawn")
        with ctx.Pool(workers) as pool:
            results = pool.imap_unordered(_run_and_save, units)
            for i, (sid, method, secs) in enumerate(results, 1):
                print(f"  [{i}/{len(units)}] {sid},{method} ({secs:.1f}s)",
                      flush=True)
    print(f"Done — results under {config.TEST_DIR}")
