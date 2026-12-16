"""Statistics of the synthetic runs and of the real-data runs (fake run
folders, no JVM, no download).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from ensemble_experiment import config, stats


# ===========================================================================
# Synthetic streams
#
# stats.py: recovery after real drifts, median accuracy curves, and the
# statistics folder on fake run folders.
# ===========================================================================
# --- recovery_instances -----------------------------------------------------
def test_recovery_counts_accuracy_since_detection():
    c = np.ones(1000)
    c[11:41] = 0  # 30 wrong right after the detection at 10
    # accuracy since detection after n instances = (n - 30) / n >= 0.9
    # first at n = 300
    assert stats.recovery_instances(c, 10, 1000, 0.9, 50) == 300


def test_recovery_not_checked_before_min_instances():
    # all right: 100% after 1 instance, but only checked from 50 on
    assert stats.recovery_instances(np.ones(1000), 10, 1000, 0.95,
                                       50) == 50


def test_recovery_none_when_never_reached_before_next_drift():
    assert stats.recovery_instances(np.zeros(1000), 10, 1000, 0.5,
                                       50) is None
    # fewer than min_instances before the next drift
    assert stats.recovery_instances(np.ones(1000), 10, 40, 0.5,
                                       50) is None


# --- median curves ------------------------------------------------------------
def test_block_acc_non_overlapping_blocks():
    out = stats.block_acc([1, 0, 1, 1, 0], 2)  # partial last block dropped
    assert out.tolist() == [0.5, 1.0]


def test_median_blocks_aligned_uses_each_drift_in_range():
    a = np.ones(100)
    a[50:60] = 0
    b = np.ones(100)
    b[20:30] = 0
    # drifts at 50 (run a) and 20 (run b) line up at offset 0; the drift at
    # 95 does not fit the window and is skipped. Blocks of 5 from -10..+20.
    curve, n = stats.median_blocks_aligned([(a, [50, 95]), (b, [20])],
                                              5, 10, 20)
    assert n == 2
    assert curve.tolist() == [1.0, 1.0, 0.0, 0.0, 1.0, 1.0]


# --- fake run folders -------------------------------------------------------------
LEN = 12_000
GT = [{"start": 2000, "end": 2000, "type": "ABRUPT", "recurring": False},
      {"start": 6000, "end": 7000, "type": "GRADUAL", "recurring": False},
      {"start": 9000, "end": 9000, "type": "ABRUPT", "recurring": True}]
GT_SHIFTED = [{**g, "start": g["start"] + 500, "end": g["end"] + 500}
              for g in GT]
BEST = config.STATS["method"]


def _write_run(root, method, correct, episodes, seed=201, gt=GT):
    """episodes=None: a baseline run (no episodes.csv)."""
    d = root / f"SEA,MIXED,{seed},{method}"
    d.mkdir(parents=True)
    np.save(d / "correct.npy", correct.astype(np.int8))
    if episodes is not None:
        pd.DataFrame(episodes, columns=["t_detect", "label", "drift_idx"]
                     ).to_csv(d / "episodes.csv", index=False)  # header always
    (d / "meta.json").write_text(json.dumps({
        "generator": "SEA", "mode": "MIXED", "seed": seed, "method": method,
        "length": LEN, "ground_truth": gt,
        "summary": {"acc": float(correct[1000:].mean())}}))


def _ep(t, label, k):
    return {"t_detect": t, "label": label, "drift_idx": k}


@pytest.fixture
def fake_runs(tmp_path):
    runs = tmp_path / "runs"
    # The best method detects all 3 drifts.
    a = np.ones(LEN)
    a[2000:2101] = 0      # drift 0 at 2000, detected at 2040
    a[6500:6600] = 0      # inside drift 1's transition, detected at 6500
    a[9000::2] = 0        # after drift 2 it stays at 0.5: never recovers
    _write_run(runs, BEST, a, [
        _ep(2040, "TP", 0),
        _ep(4000, "FP", None),  # a false alarm: never used
        _ep(6500, "TP", 1),
        _ep(9010, "TP", 2),
    ])
    # Another method: misses drifts 0 and 2, ends every concept at 0.8.
    b = np.ones(LEN)
    b[np.arange(0, LEN, 5)] = 0
    _write_run(runs, "single_SEED", b, [_ep(6800, "TP", 1)])
    # A second run of the best method whose drifts sit 500 later.
    _write_run(runs, BEST, np.ones(LEN), [], seed=202, gt=GT_SHIFTED)
    return tmp_path


def _drifts(fake_runs, method=BEST):
    episodes, metas = stats.load_runs(fake_runs / "runs", method)
    return stats.drift_table(metas, episodes, config.STATS["recovery"],
                               warmup=1000)


def test_drift_table_real_drifts_only(fake_runs):
    d = _drifts(fake_runs)
    assert len(d) == 6  # 2 runs x 3 real drifts; the FP is not a drift
    a = d[d["seed"] == 201].set_index("drift")
    assert a["next_start"].tolist() == [6000, 9000, LEN]
    # before = the stable period before the drift: warm-up end (1000) ..
    # 2000, then 2000 (drift 0 end) .. 6000 with 101 wrong, then 7000 .. 9000
    assert a["acc_before"].tolist() == pytest.approx([1.0, 3899 / 4000, 1.0])
    assert a.loc[0, "delay"] == 40
    assert a.loc[0, "acc_drift_to_detect"] == 0.0  # 2000..2040 all wrong
    # abrupt: 60 wrong after the detection (2041..2100); accuracy since the
    # detection (n - 60) / n >= 0.95 first at n = 1200
    assert a.loc[0, "rec_instances"] == 1200
    # gradual: 99 wrong after the detection (6501..6599); target 0.95 x
    # 3899/4000; (n - 99) / n reaches it first at n = 1339
    assert a.loc[1, "rec_instances"] == 1339
    # stays at 0.5 after drift 2: never back to 0.95
    assert a.loc[2, "acc_drift_to_detect"] == pytest.approx(5 / 11)
    assert np.isnan(a.loc[2, "rec_instances"])
    assert a["recovered"].tolist() == [True, True, False]
    b = _drifts(fake_runs, "single_SEED").set_index("drift")
    assert not b.loc[0, "detected"] and np.isnan(b.loc[0, "rec_instances"])
    assert b.loc[0, "recovered"] is None


def test_mode_summary_medians(fake_runs):
    s = stats.mode_summary(_drifts(fake_runs))
    assert s["mode"].tolist() == ["MIXED"]
    r = s.iloc[0]
    assert r["drifts"] == 6 and r["detected"] == 3
    assert r["acc_before_median"] == 1.0  # of 1.0, 0.975, 1.0
    # drift -> detection: 0.0, 500/501, 5/11
    assert r["acc_drift_to_detect_median"] == pytest.approx(5 / 11)
    assert r["rec_instances_median"] == pytest.approx((1200 + 1339) / 2)
    assert r["recovered_pct"] == pytest.approx(200 / 3)


def test_ddd_stats_writes_statistics(fake_runs):
    out = fake_runs / "statistics"
    s, base = stats.ddd_stats(fake_runs / "runs", out)
    assert (out / "recovery.csv").exists()
    assert (out / "accuracy_200_MIXED.png").exists()  # drift-aligned branch
    assert not (out / "accuracy_200_ABRUPT.png").exists()  # no ABRUPT runs
    drifts = pd.read_csv(out / "drifts.csv")
    assert set(drifts["method"]) == {BEST}
    assert s.iloc[0]["detected"] == 3
    assert base.empty and not (out / "baseline.csv").exists()  # no HT runs


# --- the pool comparison ------------------------------------------------------------
POOL_GT = [
    {"start": 2000, "end": 2000, "type": "ABRUPT", "function_after": 2,
     "recurring": False},
    {"start": 6000, "end": 7000, "type": "GRADUAL", "function_after": 1,
     "recurring": True}]
POOL_EP = ["t_detect", "label", "drift_idx", "exit_type", "winner",
           "pool_add_id", "pool_kept", "in_pool", "recalled_tag"]


def _write_pool_run(root, version, seed, wrong, episodes):
    """wrong: errors right after the end of (new, returning) drift."""
    d = root / version / f"SEA,RECURRING,{seed},{BEST}"
    d.mkdir(parents=True)
    c = np.ones(LEN, dtype=np.int8)
    for g, n in zip(POOL_GT, wrong):
        c[g["end"]:g["end"] + n] = 0
    np.save(d / "correct.npy", c)
    pd.DataFrame(episodes, columns=POOL_EP).to_csv(d / "episodes.csv",
                                                   index=False)
    (d / "meta.json").write_text(json.dumps({
        "generator": "SEA", "mode": "RECURRING", "seed": seed,
        "method": BEST, "ground_truth": POOL_GT,
        "config": {"DDD": {**config.DDD, **config.POOL_VERSIONS[version]}},
        "summary": {"acc": 0.9}}))


def test_pool_stats(tmp_path):
    new = [2010, "TP", 0, "natural_new_low", "nl", 0, True, False, 1]
    back = [
        [6100, "TP", 1, "interrupted", None, 1, None, True, 1],
        [6400, "duplicate", 1, "natural_recalled", "rc", None, False, None,
         1]]
    for seed in (211, 212):
        _write_pool_run(tmp_path, "no_pool", seed, (200, 400), [])
        _write_pool_run(tmp_path, "keep_all", seed, (200, 300),
                        [new, *back])
        _write_pool_run(tmp_path, "keep_confirmed", seed, (200, 100),
                        [new, *back])
    versions, tests = stats.pool_stats(tmp_path, tmp_path / "out")
    assert {p.name for p in (tmp_path / "out").iterdir()} == {
        "drifts.csv", "versions.csv", "significance.csv"}

    v = versions.set_index(["version", "concept"])
    assert v.loc[("no_pool", "returning"), "acc_after"] == pytest.approx(0.6)
    assert v.loc[("keep_confirmed", "returning"),
                 "acc_after"] == pytest.approx(0.9)
    assert v.loc[("keep_all", "new"), "acc_after"] == pytest.approx(0.8)
    assert v.loc[("no_pool", "returning"), "detected"] == 0
    # the win comes after an interruption, still the same after-drift mode
    r = v.loc[("keep_all", "returning")]
    assert (r["in_pool_pct"], r["recalled_pct"], r["won_pct"]) == (100,) * 3
    n = v.loc[("keep_all", "new")]
    assert (n["in_pool_pct"], n["recalled_pct"], n["won_pct"]) == (0,) * 3
    # always: every frozen model; confirmed: only the kept ones
    assert r["models_kept"] == 2
    assert v.loc[("keep_confirmed", "new"), "models_kept"] == 1

    t = tests.set_index(["comparison", "concept"])
    assert t.loc[("keep_all_vs_no_pool", "returning"),
                 "mean_diff"] == pytest.approx(0.1)
    assert t.loc[("keep_confirmed_vs_keep_all", "returning"), "better"] == 2
    assert t.loc[("keep_all_vs_no_pool", "new"), "mean_diff"] == 0
    assert np.isnan(t.loc[("keep_all_vs_no_pool", "new"), "p_value"])
    assert t.loc[("keep_confirmed_vs_no_pool", "returning - new"),
                 "mean_diff"] == pytest.approx(0.3)


def test_pool_stats_without_runs(tmp_path):
    assert stats.pool_stats(tmp_path / "none", tmp_path / "out") is None


# --- the single-tree baseline -------------------------------------------------------
def _m(gen, mode, seed, acc):
    return (None, {"generator": gen, "mode": mode, "seed": seed,
                   "summary": {"acc": acc}})


def test_baseline_table_pairs_streams():
    ddd = [_m("SEA", "ABRUPT", 201, 0.9), _m("SEA", "ABRUPT", 202, 0.8),
           _m("Sine", "ABRUPT", 201, 0.7),
           _m("SEA", "GRADUAL", 201, 0.9)]  # no baseline run: left out
    ht = [_m("SEA", "ABRUPT", 201, 0.85), _m("SEA", "ABRUPT", 202, 0.85),
          _m("Sine", "ABRUPT", 201, 0.6)]
    t = stats.baseline_table(ddd, ht).set_index(["mode", "generator"])
    assert list(t.index) == [("ABRUPT", "SEA"), ("ABRUPT", "Sine"),
                             ("ABRUPT", "all")]
    assert t.loc[("ABRUPT", "SEA"), "runs"] == 2
    assert t.loc[("ABRUPT", "SEA"), "acc_ddd_mean"] == pytest.approx(0.85)
    assert t.loc[("ABRUPT", "SEA"), "diff_mean"] == pytest.approx(0.0)
    assert t.loc[("ABRUPT", "SEA"), "ddd_wins"] == 1
    a = t.loc[("ABRUPT", "all")]
    assert a["runs"] == 3 and a["ddd_wins"] == 2
    assert a["acc_ht_mean"] == pytest.approx((0.85 + 0.85 + 0.6) / 3)
    assert a["diff_mean"] == pytest.approx((0.05 - 0.05 + 0.1) / 3)
    assert stats.baseline_table(ddd, []).empty


def test_ddd_stats_with_baseline_runs(fake_runs):
    runs, out = fake_runs / "runs", fake_runs / "statistics"
    ht = np.ones(LEN)
    ht[np.arange(0, LEN, 4)] = 0  # accuracy 0.75 everywhere
    _write_run(runs, config.BASELINES[0], ht, None)  # seed 201 only
    episodes, metas = stats.load_runs(runs, config.BASELINES[0])
    assert len(metas) == 1 and episodes.empty  # no episodes.csv: fine
    _, base = stats.ddd_stats(runs, out)
    assert (out / "baseline.csv").exists()
    assert (out / "accuracy_200_MIXED.png").exists()
    row = base.set_index("generator").loc["all"]
    assert row["runs"] == 1  # BEST's seed 202 has no baseline run
    assert row["acc_ht_mean"] == pytest.approx(0.75)
    assert row["ddd_wins"] == 1


# ===========================================================================
# Real datasets
#
# Run list and statistics, on fake run folders (no JVM, no
# download).
# ===========================================================================
def _fake_run(root, method, correct, alarms=None):
    d = root / f"Electricity,{config.REAL_SEED},{method}"
    d.mkdir(parents=True)
    c = np.asarray(correct, dtype=np.int8)
    np.save(d / "correct.npy", c)
    if alarms is not None:
        (d / "alarms.json").write_text(json.dumps({"alarms": alarms}))
    (d / "meta.json").write_text(json.dumps({
        "dataset": "Electricity", "seed": config.REAL_SEED, "method": method,
        "length": len(c),
        "summary": {"acc": float(c[config.MIN_TRAINING_SIZE:].mean()),
                    "acc_all": float(c.mean()),
                    "n_detections": len(alarms or [])}}))


def test_statistics_table_and_files(tmp_path):
    runs_dir, out = tmp_path / "runs", tmp_path / "out"
    n = config.MIN_TRAINING_SIZE + 1000
    _fake_run(runs_dir, "ens_raw_resetall", [1] * (n - 500) + [0] * 500,
              alarms=[1500, 1700])
    # Folders of other methods are ignored.
    _fake_run(runs_dir, "no_change", [0] * n)
    _fake_run(runs_dir, "ht_baseline", [1] * n)
    table = stats.real_stats(runs_dir, out).set_index("method")
    assert list(table.index) == ["ens_raw_resetall"]
    assert table.loc["ens_raw_resetall", "acc"] == pytest.approx(0.5)
    assert table.loc["ens_raw_resetall", "n_detections"] == 2
    assert {p.name for p in (out / "Electricity").iterdir()} == {
        "accuracy.csv", "accuracy_over_time.png"}


def test_every_real_dataset_is_fully_specified():
    assert set(config.REAL_DATASETS) == {
        "Electricity", "Airlines", "Covtype", "Poker",  # OpenML
        "INSECTS_abrupt", "INSECTS_gradual", "INSECTS_incr_reoccurring",
        "NOAA", "Rialto", "GasSensor", "Posture"}  # USP, in data/
    for name, spec in config.REAL_DATASETS.items():
        assert set(spec) == {"file", "length", "md5", "acc_block"}
        assert spec["length"] > config.MIN_TRAINING_SIZE
        assert len(spec["md5"]) == 32
