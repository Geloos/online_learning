"""The pipeline in step order: the streams it caches, the cached-error
replay, the tuning task list, selection of the configs and clusters, and
the test step's helpers (ens_cluster_sens's new detectors)."""

from __future__ import annotations

import json
import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest

import streams
from drift_experiment import config, pipeline
from drift_experiment.detectors import SingleDetector, make_detector
from drift_experiment.pipeline import (
    build_method,
    cache_stream,
    load_cache,
    load_selected_params,
    members,
    methods,
    replay,
    test_stream_specs as _test_specs,
    tuning_stream_specs as _tuning_specs,
)
from streams import make_stream, stream_id

N_DRIFTS = config.STREAM_SIZES["n_drifts"]
EVERY = config.STREAM_SIZES["drift_every_n"]
WIDTH = config.STREAM_SIZES["gradual_width"]


# ===========================================================================
# Streams
#
# The shared streams.py as used by the drift experiment (its
# stream sizes from drift_experiment.config). RECURRING is covered by
# ensemble_experiment/tests/test_pipeline.py.
# ===========================================================================
def plan(generator, mode, seed, **overrides):
    return streams.plan_stream(generator, mode, seed,
                               **{**config.STREAM_SIZES, **overrides})


# ---------------------------------------------------------------------------
# Plan-level tests (no JVM)
# ---------------------------------------------------------------------------
def test_abrupt_plan_positions_and_length():
    p = plan("SEA", "ABRUPT", 1)
    gt = p["ground_truth"]
    assert len(gt) == N_DRIFTS
    assert [d["start"] for d in gt] == [
        (i + 1) * EVERY for i in range(N_DRIFTS)]
    assert all(d["end"] == d["start"] for d in gt)
    assert all(d["type"] == "ABRUPT" for d in gt)
    assert p["length"] == N_DRIFTS * EVERY + EVERY


def test_gradual_plan_widths_and_length():
    p = plan("Agrawal", "GRADUAL", 2)
    gt = p["ground_truth"]
    assert all(d["end"] - d["start"] == WIDTH for d in gt)
    assert all(d["type"] == "GRADUAL" for d in gt)
    # start positions shift by the widths of earlier drifts
    assert gt[0]["start"] == EVERY
    assert gt[1]["start"] == 2 * EVERY + WIDTH
    assert p["length"] == N_DRIFTS * EVERY + N_DRIFTS * WIDTH + EVERY


def test_mixed_plan_split():
    p = plan("Agrawal", "MIXED", 3)
    types = [d["type"] for d in p["ground_truth"]]
    assert types.count("ABRUPT") == N_DRIFTS // 2  # 15 / 15
    assert types.count("GRADUAL") == N_DRIFTS - N_DRIFTS // 2
    # the permutation actually mixes the two kinds
    assert len(set(types[:10])) > 1


def test_same_seed_same_plan_different_seed_differs():
    a = plan("SEA", "MIXED", 5)
    b = plan("SEA", "MIXED", 5)
    c = plan("SEA", "MIXED", 6)
    assert a == b
    assert a != c


def test_adjacent_functions_differ_and_chain():
    for gen in config.GENERATORS:
        p = plan(gen, "ABRUPT", 4)
        fns = p["functions"]
        assert all(fns[i] != fns[i + 1] for i in range(len(fns) - 1))
        assert all(f in streams.FUNCTIONS[gen] for f in fns)
        gt = p["ground_truth"]
        assert all(gt[i]["function_after"] == gt[i + 1]["function_before"]
                   for i in range(len(gt) - 1))
        assert gt[0]["function_before"] == streams.INIT_FUNCTION


def test_plan_overrides():
    p = plan("SEA", "ABRUPT", 1, n_drifts=4, drift_every_n=1500)
    assert [d["start"] for d in p["ground_truth"]] == [1500, 3000, 4500,
                                                       6000]
    assert p["length"] == 7500


def test_stream_sets():
    tuning = _tuning_specs()
    test = _test_specs()
    assert len(tuning) == 102  # 3 generators x 2 modes x 17 seeds
    assert len(test) == 153  # 3 generators x 3 modes x 17 seeds
    assert {m for _, m, _ in test} == set(config.MODES)
    tuning_seeds = {s for _, _, s in tuning}
    test_seeds = {s for _, _, s in test}
    assert not tuning_seeds & test_seeds
    assert len({stream_id(*s) for s in tuning + test}) == 255


def test_tuning_and_test_seeds_disjoint():
    assert not set(config.TUNING_SEEDS) & set(config.TEST_SEEDS)


# ---------------------------------------------------------------------------
# JVM tests
# ---------------------------------------------------------------------------
@pytest.mark.jvm
def test_same_seed_identical_instances():
    def read(n):
        stream, _, _ = make_stream("SEA", "ABRUPT", 3, n_drifts=1,
                                   drift_every_n=200, gradual_width=0)
        xs, ys = [], []
        for _ in range(n):
            inst = stream.next_instance()
            xs.append(np.asarray(inst.x, dtype=float))
            ys.append(int(inst.y_index))
        return np.array(xs), ys

    x1, y1 = read(400)
    x2, y2 = read(400)
    assert y1 == y2
    assert np.array_equal(x1, x2)


@pytest.mark.jvm
def test_all_generators_build_and_run():
    for gen in config.GENERATORS:
        stream, gt, p = make_stream(gen, "GRADUAL", 2, n_drifts=1,
                                    drift_every_n=150, gradual_width=50)
        assert gt[0] == {"start": 150, "end": 200, "type": "GRADUAL",
                         "function_before": gt[0]["function_before"],
                         "function_after": gt[0]["function_after"]}
        ys = {int(stream.next_instance().y_index)
              for _ in range(p["length"])}
        assert len(ys) >= 1


# ===========================================================================
# cache: the cached replay
#
# Cached HT errors must reproduce a live prequential run exactly: the same
# stream seed gives the same HT, so detector alarms replayed from the cache
# equal the alarms of a detector attached to a live HT run.
# ===========================================================================
OVERRIDES = dict(n_drifts=3, drift_every_n=1500)  # length 6000
SPEC = ("SEA", "ABRUPT", 1)


def run_single_live(name, params, generator, mode, seed, **overrides):
    from capymoa.classifier import HoeffdingTree

    stream, _, p = make_stream(generator, mode, seed,
                               **{**config.STREAM_SIZES, **overrides})
    ht = HoeffdingTree(schema=stream.get_schema(), **config.HT_PARAMS)
    det = make_detector(name, params)
    alarms = []
    for t in range(p["length"]):
        inst = stream.next_instance()
        if t >= config.MIN_TRAINING_SIZE:
            pred = ht.predict(inst)
            det.add_element(
                float(pred is None or int(pred) != int(inst.y_index)))
            if det.detected_change():
                alarms.append(t)
        ht.train(inst)
    return alarms


@pytest.mark.jvm
def test_cached_replay_equals_live_run(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    sid = cache_stream(SPEC, **OVERRIDES)
    errors, ground_truth, meta = load_cache(sid)
    assert meta["length"] == 6000
    assert (errors[:config.MIN_TRAINING_SIZE] == -1).all()
    assert set(errors[config.MIN_TRAINING_SIZE:].tolist()) <= {0, 1}

    params = {"min_n_instances": 30, "drift_level": 1.9}
    replayed = replay(SingleDetector("RDDM", make_detector("RDDM", params)),
                      errors)
    live = run_single_live("RDDM", params, *SPEC, **OVERRIDES)
    assert replayed == live
    assert len(replayed) > 0  # the test is vacuous if nothing ever fires


# ===========================================================================
# tune: the grids and the task list (no JVM)
# ===========================================================================
def params_key(params: dict) -> str:
    """A combination's ID in the task list and the CSV."""
    return json.dumps(params, sort_keys=True)


def test_sens_scale_covers_every_detector():
    assert set(config.SENS["SCALE"]) == set(config.TUNING_GRIDS)


def test_grid_sizes():
    sizes = {name: math.prod(len(v) for v in grid.values())
             for name, grid in config.TUNING_GRIDS.items()}
    assert sizes == {"STEPD": 36, "SEED": 25, "HDDMWeighted": 50,
                     "RDDM": 56, "DDM": 49, "HDDMAverage": 10, "ADWIN": 7}
    per = Counter(d for d, _ in pipeline.all_tasks())
    assert per == sizes


def test_all_tasks_are_every_config_of_every_detector_once():
    tasks = pipeline.all_tasks()
    assert len(tasks) == len(set(tasks)) == 36 + 25 + 50 + 56 + 49 + 10 + 7
    assert ("ADWIN", params_key({"delta": 0.1})) in tasks
    assert ("SEED", params_key({"delta": 0.05, "block_size": 32})) in tasks


# ===========================================================================
# select: configs and clusters by TF2 (no JVM)
# ===========================================================================
def _rows(det, params, mode, scores, precision=0.5):
    return [{"detector": det, "params": params_key(params), "mode": mode,
             "generator": "SEA", "seed": i, "tf2": f, "precision": precision,
             "recall": f, "ndt": 0.5, "mean_delay": 100.0 * (i + 1),
             "far": 0.0}
            for i, f in enumerate(scores)]


def _study_rows(scores):
    """scores: {(mode, detector): [(params, tf2, precision), ...]}"""
    rows = []
    for (mode, det), configs in scores.items():
        for params, score, precision in configs:
            rows += _rows(det, params, mode, [score, score], precision)
    return pd.DataFrame(rows)


def test_select_uses_only_current_grid_rows_and_needs_finished_tuning(
        tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TUNING_DIR", tmp_path)
    monkeypatch.setattr(config, "TUNING_RUNS_CSV", tmp_path / "runs.csv")
    monkeypatch.setattr(config, "SELECTED_PARAMS",
                        tmp_path / "selected_params.json")
    monkeypatch.setattr(pipeline, "tuning_stream_specs",
                        lambda: [("SEA", "ABRUPT", 0)])  # 1 stream
    current = {"delta": 0.1}
    monkeypatch.setattr(pipeline, "all_tasks",
                        lambda: [("ADWIN", params_key(current))])
    old_seed = {"delta": 0.1, "epsilon_prime": 0.005, "block_size": 32,
                "alpha": 0.2}  # SEED's grid before 2026-12-01
    rows = (_rows("ADWIN", current, "ABRUPT", [0.4])
            + _rows("ADWIN", {"delta": 1e-6}, "ABRUPT", [0.9])  # off grid
            + _rows("SEED", old_seed, "ABRUPT", [0.9]))  # off grid
    pd.DataFrame(rows).to_csv(config.TUNING_RUNS_CSV, index=False)
    pipeline.select()
    chosen = json.loads(config.SELECTED_PARAMS.read_text())
    assert chosen["ABRUPT"] == {"ADWIN": current}
    assert chosen["clusters"]["ABRUPT"] == ["ADWIN"]

    # a combination with too few rows -> stop instead of selecting
    monkeypatch.setattr(pipeline, "tuning_stream_specs",
                        lambda: [("SEA", "ABRUPT", 0), ("SEA", "ABRUPT", 1)])
    with pytest.raises(SystemExit):
        pipeline.select()


def test_clusters_are_the_top_two_of_all_seven_by_tf2():
    scores = {
        ("ABRUPT", "HDDMWeighted"): [({"a": 1}, 0.6, 0.5),
                                     ({"a": 2}, 0.1, 0.9)],
        # a former screening detector takes the second ABRUPT place
        ("ABRUPT", "HDDMAverage"): [({"h": 1}, 0.55, 0.5)],
        ("ABRUPT", "RDDM"): [({"r": 1}, 0.5, 0.5)],
        ("ABRUPT", "STEPD"): [({"s": 1}, 0.4, 0.5)],
        ("ABRUPT", "SEED"): [({"e": 1}, 0.3, 0.5)],
        ("ABRUPT", "DDM"): [({"d": 1}, 0.2, 0.5)],
        ("ABRUPT", "ADWIN"): [({"w": 1}, 0.1, 0.5)],
        ("GRADUAL", "HDDMWeighted"): [({"a": 3}, 0.7, 0.5)],
        # STEPD and SEED tie on TF2: SEED wins on precision
        ("GRADUAL", "STEPD"): [({"s": 2}, 0.5, 0.4)],
        ("GRADUAL", "SEED"): [({"e": 2}, 0.5, 0.6)],
        ("GRADUAL", "ADWIN"): [({"w": 2}, 0.3, 0.5)],
        ("GRADUAL", "RDDM"): [({"r": 2}, 0.2, 0.5)],
        # DDM and HDDMAverage tie on TF2 and precision: the grid order
        ("GRADUAL", "HDDMAverage"): [({"h": 2}, 0.1, 0.5)],
        ("GRADUAL", "DDM"): [({"d": 2}, 0.1, 0.5)],
    }
    selected, summary = pipeline.pick(_study_rows(scores))
    assert selected["ABRUPT"]["HDDMWeighted"] == {"a": 1}  # best TF2
    assert selected["clusters"] == {"ABRUPT": ["HDDMWeighted", "HDDMAverage"],
                                    "GRADUAL": ["SEED", "HDDMWeighted"]}
    g = summary[summary["mode"] == "GRADUAL"].set_index("detector")
    assert g["rank"].to_dict() == {"HDDMWeighted": 1, "SEED": 2,
                                   "STEPD": 3, "ADWIN": 4, "RDDM": 5,
                                   "DDM": 6, "HDDMAverage": 7}
    assert g["in_cluster"].sum() == 2

    assert list(members(selected)) == [
        "HDDMWeighted_ABRUPT", "HDDMAverage_ABRUPT",
        "SEED_GRADUAL", "HDDMWeighted_GRADUAL"]
    # a member runs with the params tuned for its cluster's mode
    det, cluster = members(selected)["HDDMAverage_ABRUPT"]
    assert selected[cluster][det] == {"h": 1}
    det, cluster = members(selected)["HDDMWeighted_GRADUAL"]
    assert selected[cluster][det] == {"a": 3}
    assert methods(selected) == [
        "single_HDDMWeighted_ABRUPT", "single_HDDMAverage_ABRUPT",
        "single_SEED_GRADUAL", "single_HDDMWeighted_GRADUAL",
        "ens_raw_resetall", "ens_cluster_vote", "ens_cluster_sens"]


# ===========================================================================
# test: selected params and ens_cluster_sens
#
# A raised level replaces the member's detector by a NEW one built with the
# member's tuned params and the new threshold (rebuild_fn).
# ===========================================================================
def test_load_selected_params(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SELECTED_PARAMS",
                        tmp_path / "selected_params.json")
    with pytest.raises(FileNotFoundError, match="select"):
        load_selected_params()
    config.SELECTED_PARAMS.write_text('{"ABRUPT": {}}')
    assert load_selected_params() == {"ABRUPT": {}}


SELECTED = {  # a small selected_params.json: one detector type per member
    "ABRUPT": {"STEPD": {"window_size": 100, "alpha_drift": 0.001},
               "HDDMWeighted": {"drift_confidence": 0.001, "lambda_": 0.01,
                                "test_type": "One-sided"}},
    "GRADUAL": {"SEED": {"delta": 0.1, "epsilon_prime": 0.005,
                         "block_size": 32, "alpha": 0.2},
                "RDDM": {"min_n_instances": 1000, "drift_level": 1.5}},
    "clusters": {"ABRUPT": ["STEPD", "HDDMWeighted"],
                 "GRADUAL": ["SEED", "RDDM"]},
}


@pytest.mark.jvm
def test_sens_rebuild_is_a_new_detector_with_only_the_threshold_changed():
    ens = build_method("ens_cluster_sens", SELECTED)
    for member, (det, _) in members(SELECTED).items():
        old = ens.detectors[member]
        ens.levels[member] = 1.0
        value = ens.threshold(member)
        new = ens.rebuild_fn(member, value)
        assert new is not old and type(new) is type(old)
        before, after = old.get_params(), new.get_params()
        changed = [k for k in before if str(before[k]) != str(after[k])]
        assert len(changed) == 1, (member, changed)
        assert float(str(after[changed[0]])) == pytest.approx(value)
