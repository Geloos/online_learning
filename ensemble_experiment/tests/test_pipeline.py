"""RECURRING streams, and full runs with capymoa (JVM).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import streams
from ensemble_experiment import config
from ensemble_experiment.pipeline import run_specs


# ===========================================================================
# RECURRING streams
#
# The shared streams.py as used by the DDD experiment: the RECURRING mode,
# concept ids, recurrence flags and the run grid.
# ===========================================================================
SIZES = config.STREAM_SIZES


def plan(generator, mode, seed, **overrides):
    return streams.plan_stream(generator, mode, seed,
                               **{**SIZES, **overrides})


@pytest.mark.parametrize("gen", config.GENERATORS)
def test_recurring_plan_concepts_recur(gen):
    p = plan(gen, "RECURRING", 201)
    fns = p["functions"]
    assert len(set(p["concepts"])) == SIZES["n_concepts"]
    assert set(fns) <= set(p["concepts"])
    assert all(fns[i] != fns[i + 1] for i in range(len(fns) - 1))
    assert all(f in streams.FUNCTIONS[gen] for f in fns)
    # some concept comes back after a different one
    assert any(fns[j] == fns[i] for i in range(len(fns))
               for j in range(i + 2, len(fns)))
    gt = p["ground_truth"]
    assert all(gt[i]["function_after"] == gt[i + 1]["function_before"]
               for i in range(len(gt) - 1))


def test_recurring_plan_deterministic_and_seed_dependent():
    a = plan("Agrawal", "RECURRING", 205)
    assert a == plan("Agrawal", "RECURRING", 205)
    assert a != plan("Agrawal", "RECURRING", 206)


def test_recurring_widths_half_half_and_same_layout_as_mixed():
    p = plan("SEA", "RECURRING", 203)
    types = [d["type"] for d in p["ground_truth"]]
    n = SIZES["n_drifts"]
    assert types.count("ABRUPT") == n // 2
    assert types.count("GRADUAL") == n - n // 2
    ref = plan("SEA", "MIXED", 203)
    assert set(p) == set(ref) | {"concepts"}
    assert set(p["ground_truth"][0]) == set(ref["ground_truth"][0])
    pos = 0
    for d, w in zip(p["ground_truth"], p["widths"]):
        pos += SIZES["drift_every_n"]
        assert d["start"] == pos and d["end"] == pos + w
        pos += w
    assert p["length"] == pos + SIZES["drift_every_n"]


def test_recurring_concepts_are_distinct_functions():
    concepts = plan("Sine", "RECURRING", 201)["concepts"]
    assert len(set(concepts)) == 3 and set(concepts) <= {1, 2, 3, 4}


def test_recurring_needs_a_valid_concept_count():
    with pytest.raises(ValueError):
        plan("Sine", "RECURRING", 1, n_concepts=5)
    with pytest.raises(ValueError):
        plan("SEA", "RECURRING", 1, n_concepts=None)


def test_concept_ids_switch_points():
    p = plan("SEA", "RECURRING", 202)
    ids = streams.concept_ids(p)
    assert len(ids) == p["length"]
    assert ids[0] == p["functions"][0]
    for d in p["ground_truth"]:
        switch = d["start"] + (d["end"] - d["start"]) // 2
        assert ids[switch - 1] == d["function_before"]
        assert ids[switch] == d["function_after"]


def test_mark_recurring_flags():
    p = {"functions": [1, 2, 1, 3, 2],
         "ground_truth": [{"function_after": f} for f in [2, 1, 3, 2]]}
    assert [d["recurring"] for d in streams.mark_recurring(p)] == [
        False, True, False, True]


def test_pure_modes_ignore_n_concepts():
    a = plan("Agrawal", "GRADUAL", 201)
    b = plan("Agrawal", "GRADUAL", 201, n_concepts=None)
    assert a == b and "concepts" not in a
    assert len(a["ground_truth"]) == SIZES["n_drifts"]


def test_run_specs_grid_and_seed_disjointness():
    from drift_experiment import config as base

    specs = run_specs(methods=["single_x", "ens_raw_resetall"])
    assert len(specs) == (len(config.GENERATORS) * len(config.MODES)
                          * len(config.SEEDS) * 2)
    assert len(set(specs)) == len(specs)
    assert "ens_raw" not in base.ENSEMBLE_METHODS
    assert "RECURRING" in config.MODES  # DDD keeps RECURRING


def test_pool_specs_same_new_streams_for_every_version():
    from ensemble_experiment.pipeline import pool_specs

    tasks = pool_specs()
    assert len(tasks) == len(set(tasks)) == 90
    by_version = {v: {s for w, s in tasks if w == v}
                  for v in config.POOL_VERSIONS}
    assert len({frozenset(s) for s in by_version.values()}) == 1
    assert {s[1] for _, s in tasks} == {"RECURRING"}
    assert not {s[2] for _, s in tasks} & set(config.SEEDS)


def test_matching_windows_do_not_overlap_on_experiment_streams():
    from drift_experiment.stats import match_alarms

    for mode in config.MODES:
        p = plan("SEA", mode, 201)
        match_alarms([], p["ground_truth"], config.MAX_DELAY)  # asserts
        assert np.all(np.diff([d["start"] for d in p["ground_truth"]]) > 0)


# ===========================================================================
# With a JVM
#
# Integration tests that need capymoa and a JVM.
# ===========================================================================
def _params():
    """A fixed selected_params.json-style dict (capymoa defaults), so
    these tests don't depend on a tuning run. HDDMWeighted is in both
    clusters, as the TF2 rule allows."""
    defaults = {
        "SEED": {"delta": 0.05, "epsilon_prime": 0.01, "block_size": 32,
                 "alpha": 0.8},
        "HDDMWeighted": {"drift_confidence": 0.001, "lambda_": 0.05,
                         "test_type": "Two-sided"},
        "RDDM": {"min_n_instances": 129, "drift_level": 2.258},
    }
    out = {c: {n: dict(p) for n, p in defaults.items()}
           for c in ("ABRUPT", "GRADUAL")}
    out["clusters"] = {"ABRUPT": ["HDDMWeighted", "RDDM"],
                       "GRADUAL": ["SEED", "HDDMWeighted"]}
    return out


# (not ens_raw_resetall: STEPD with capymoa's default params fires every
# 60 instances on an all-zero error stream, a MOA STEPD edge case)
@pytest.mark.parametrize("method", ["single_HDDMWeighted_ABRUPT",
                                    "ens_cluster_sens"])
@pytest.mark.jvm
def test_detector_fires_and_resets(method):
    from drift_experiment.pipeline import build_method

    det = build_method(method, _params())
    errs = [0] * 3000 + [1] * 1000
    fired = [t for t, e in enumerate(errs) if det.update(t, e)]
    assert fired, "no alarm on a 0 -> 1 error jump"
    assert fired[0] >= 3000
    assert det.alarms == fired
    det.reset()  # must not raise; statistics wiped
    assert not any(det.update(4000 + t, 0) for t in range(200))


@pytest.mark.jvm
def test_smoke_run_writes_all_files(tmp_path, monkeypatch):
    from ensemble_experiment import pipeline

    monkeypatch.setattr(pipeline, "load_selected_params", _params)
    spec = ("Agrawal", "RECURRING", 201, "ens_cluster_sens")
    out = tmp_path / pipeline.run_one(
        spec, overrides={"n_drifts": 2, "drift_every_n": 1000,
                         "gradual_width": 200},
        out_root=tmp_path, min_training_size=300)
    assert {p.name for p in out.iterdir()} == {
        "episodes.csv", "correct.npy", "alarms.json", "meta.json"}
    meta = json.loads((out / "meta.json").read_text())
    s = meta["summary"]
    assert 0.0 <= s["acc"] <= 1.0
    assert meta["length"] == 3200
    assert len(np.load(out / "correct.npy")) == 3200
    assert meta["detector_params"] == _params()
    # re-run is skipped (resumable)
    mtime = (out / "meta.json").stat().st_mtime
    pipeline.run_one(spec, overrides={"n_drifts": 2, "drift_every_n": 1000,
                                  "gradual_width": 200},
                 out_root=tmp_path, min_training_size=300)
    assert (out / "meta.json").stat().st_mtime == mtime


@pytest.mark.parametrize("version", list(config.POOL_VERSIONS))
@pytest.mark.jvm
def test_pool_versions_run(tmp_path, monkeypatch, version):
    import pandas as pd

    from ensemble_experiment import pipeline

    monkeypatch.setattr(pipeline, "load_selected_params", _params)
    cfg = {**config.DDD, **config.POOL_VERSIONS[version]}
    out = tmp_path / pipeline.run_one(
        ("Sine", "RECURRING", 211, "ens_cluster_sens"),
        overrides={"n_drifts": 4, "drift_every_n": 1500,
                   "gradual_width": 200},
        out_root=tmp_path, min_training_size=300, ddd_cfg=cfg)
    assert json.loads((out / "meta.json").read_text())["config"]["DDD"] == cfg
    ep = pd.read_csv(out / "episodes.csv")
    assert len(ep)
    assert ep["pool_add_id"].notna().any() == (version != "no_pool")
    assert ep["recalled_pool_id"].notna().any() == (version != "no_pool")
    assert ep["pool_kept"].notna().any() == (version == "keep_confirmed")


def test_run_specs_default_is_roster_plus_baseline(monkeypatch):
    from drift_experiment.pipeline import methods as roster
    from ensemble_experiment import pipeline

    monkeypatch.setattr(pipeline, "load_selected_params", _params)
    methods = list(dict.fromkeys(s[3] for s in pipeline.run_specs()))
    assert methods == roster(_params()) + ["ht_baseline"]
    assert config.BASELINES == ["ht_baseline"]
    assert config.STATS["method"] == "ens_raw_resetall"  # real data: DDD only


@pytest.mark.jvm
def test_baseline_run_is_one_tree_never_reset(tmp_path):
    from ensemble_experiment.ddd import _tree_vote, new_tree
    from ensemble_experiment.pipeline import run_one

    ov = {"n_drifts": 2, "drift_every_n": 1000, "gradual_width": 200}
    out = tmp_path / run_one(("Agrawal", "MIXED", 201, "ht_baseline"),
                             overrides=ov, out_root=tmp_path,
                             min_training_size=300)
    assert {p.name for p in out.iterdir()} == {"correct.npy", "meta.json"}
    correct = np.load(out / "correct.npy")
    meta = json.loads((out / "meta.json").read_text())

    # The same thing by hand: one tree, test-then-train, never reset.
    plan = streams.plan_stream("Agrawal", "MIXED", 201,
                               **{**config.STREAM_SIZES, **ov})
    stream = streams.stream_from_plan(plan)
    tree = new_tree(stream.get_schema(),
                    grace_period=config.DDD["grace_period"],
                    leaf_prediction=config.DDD["leaf_prediction"])
    hand = []
    for _ in range(plan["length"]):
        inst = stream.next_instance()
        hand.append(_tree_vote(tree, inst.java_instance)
                    == int(inst.y_index))
        tree.trainOnInstance(inst.java_instance)

    assert meta["length"] == len(correct) == plan["length"]
    assert correct.tolist() == [int(h) for h in hand]
    assert meta["summary"]["acc"] == pytest.approx(np.mean(hand[300:]))
    assert meta["summary"]["n_detections"] == 0
    assert meta["ground_truth"] == streams.mark_recurring(plan)


