"""Scoring (alarm <-> drift matching) and the statistics.
"""

from __future__ import annotations

import json
import math

import pytest

from drift_experiment import config, stats
from drift_experiment.stats import compute_metrics, load_runs, match_alarms


# ===========================================================================
# Scoring
# ===========================================================================
def gt(*drifts):
    """drifts: (start, width, type)"""
    return [{"start": s, "end": s + w, "type": ty,
             "function_before": 1, "function_after": 2}
            for s, w, ty in drifts]


TRUTH = gt((1000, 0, "ABRUPT"), (3000, 0, "ABRUPT"))


def test_tp_with_delay():
    m = match_alarms([1100], TRUTH, max_delay=1000)
    assert (m.tp, m.fp, m.fn) == (1, 0, 1)
    assert m.delays == [100]


def test_alarm_at_exact_start_and_window_edge():
    m = match_alarms([1000, 4000], TRUTH, max_delay=1000)
    assert (m.tp, m.fp, m.fn) == (2, 0, 0)
    assert m.delays == [0, 1000]


def test_alarm_just_outside_window_is_fp():
    m = match_alarms([999, 4001], TRUTH, max_delay=1000)
    assert (m.tp, m.fp, m.fn) == (0, 2, 2)


def test_duplicates_are_neither_tp_nor_fp():
    # one TP per drift; further alarms in its window count as nothing
    m = match_alarms([1100, 1200, 1300], TRUTH, max_delay=1000)
    assert (m.tp, m.fp, m.fn) == (1, 0, 1)
    assert m.duplicate_alarms == [1200, 1300]


def test_fn_when_no_alarm():
    m = match_alarms([], TRUTH, max_delay=1000)
    assert (m.tp, m.fp, m.fn) == (0, 0, 2)


def test_gradual_window_includes_width():
    truth = gt((1000, 500, "GRADUAL"))
    # window = [1000, 1500 + max_delay]
    m = match_alarms([2400], truth, max_delay=1000)
    assert m.tp == 1 and m.delays == [1400]
    m2 = match_alarms([2501], truth, max_delay=1000)
    assert m2.tp == 0 and m2.fp == 1


def test_overlapping_windows_assert():
    truth = gt((1000, 0, "ABRUPT"), (1500, 0, "ABRUPT"))
    with pytest.raises(AssertionError):
        match_alarms([1100], truth, max_delay=1000)


def tf2(p, r_t):
    return 5 * p * r_t / (4 * p + r_t)


def test_compute_metrics():
    r = compute_metrics([1100, 500], TRUTH, max_delay=1000,
                        n_instances=11000, min_training_size=1000)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 1)
    assert r["precision"] == 0.5 and r["recall"] == 0.5
    assert r["ndt"] == pytest.approx(100 / 1000)
    # timely recall = recall x (1 - NDT) = 0.5 x 0.9
    assert r["tf2"] == pytest.approx(tf2(0.5, 0.45))
    assert r["mean_delay"] == 100.0
    assert r["far"] == pytest.approx(1 / 10.0)  # 1 FP per 10k monitored
    assert "f1" not in r


def test_metrics_no_alarms():
    r = compute_metrics([], TRUTH, 1000, 11000, 1000)
    assert r["precision"] == 0.0 and r["recall"] == 0.0 and r["tf2"] == 0.0
    assert math.isnan(r["mean_delay"]) and math.isnan(r["ndt"])


def test_ndt_of_a_gradual_drift_uses_its_whole_window():
    truth = gt((1000, 500, "GRADUAL"))
    # window = width 500 + max delay 1000 = 1500; detected 600 in
    r = compute_metrics([1600], truth, 1000, 5000, 0)
    assert r["ndt"] == pytest.approx(600 / 1500)
    assert r["tf2"] == pytest.approx(tf2(1.0, 1 - 0.4))


def test_tf2_rewards_fast_detection_and_punishes_firing_all_the_time():
    fast = compute_metrics([1050, 3050], TRUTH, 1000, 11000, 1000)["tf2"]
    late = compute_metrics([1900, 3900], TRUTH, 1000, 11000, 1000)["tf2"]
    spam = compute_metrics(list(range(1000, 11000, 10)), TRUTH, 1000,
                           11000, 1000)
    assert spam["recall"] == 1.0 and spam["ndt"] == 0.0
    assert fast > late > spam["tf2"]


def test_compute_metrics_counts_duplicates():
    r = compute_metrics([1100, 1200, 1300, 500], TRUTH, 1000, 11000, 1000)
    assert (r["tp"], r["fp"], r["n_dup"]) == (1, 1, 2)


# ===========================================================================
# Statistics
#
# stats.py: per-run metrics, delays, medians and the statistics folder, on
# fake run folders (no JVM).
# ===========================================================================
# One abrupt drift at 2000 and one gradual drift over [5000, 7000].
RUN_TRUTH = [{"start": 2000, "end": 2000, "type": "ABRUPT"},
         {"start": 5000, "end": 7000, "type": "GRADUAL"}]


def _write_run(root, seed, alarms, method="single_SEED_GRADUAL",
               mode="MIXED"):
    d = root / f"SEA,{mode},{seed},{method}"
    d.mkdir(parents=True)
    (d / "alarms.json").write_text(json.dumps({"alarms": alarms}))
    meta = {"method": method, "generator": "SEA", "mode": mode,
            "seed": seed, "sid": f"SEA,{mode},{seed}", "length": 10_000,
            "runtime_s": 0.1, "n_alarms": len(alarms),
            "ground_truth": RUN_TRUTH,
            "config": {"MIN_TRAINING_SIZE": 1000}}
    (d / "meta.json").write_text(json.dumps(meta))


SEED1_TF2 = tf2(2 / 3, 1.0 * (1 - 0.3))
SEED2_TF2 = tf2(1.0, 0.5 * (1 - 0.6))


@pytest.fixture
def runs(tmp_path):
    # seed 1: both drifts detected (delays 100 and 1000) + one FP at 9000
    #         -> P 2/3, R 1, NDT (100/500 + 1000/2500) / 2 = 0.3
    # seed 2: abrupt drift detected (delay 300), gradual missed
    #         -> P 1, R 0.5, NDT 300/500 = 0.6
    _write_run(tmp_path, 1, [2100, 6000, 9000])
    _write_run(tmp_path, 2, [2300])
    return load_runs(tmp_path)


def test_run_table(runs):
    df = stats.run_table(runs).set_index("seed")
    assert df.loc[1, ["tp", "fp", "fn"]].tolist() == [2, 1, 0]
    assert df.loc[1, "precision"] == pytest.approx(2 / 3)
    assert df.loc[1, "ndt"] == pytest.approx(0.3)
    assert df.loc[1, "tf2"] == pytest.approx(SEED1_TF2)
    assert df.loc[2, "tf2"] == pytest.approx(SEED2_TF2)
    assert df.loc[2, ["tp", "fp", "fn"]].tolist() == [1, 0, 1]
    assert df.loc[2, "recall"] == pytest.approx(0.5)


def test_delay_table_has_only_detected_drifts(runs):
    df = stats.delay_table(runs)
    assert sorted(zip(df["seed"], df["type"], df["delay"])) == [
        (1, "ABRUPT", 100), (1, "GRADUAL", 1000), (2, "ABRUPT", 300)]


def test_method_summary_means_and_median_delay(runs):
    s = stats.method_summary(stats.run_table(runs), stats.delay_table(runs))
    assert len(s) == 1
    row = s.iloc[0]
    assert (row["mode"], row["method"], row["n_runs"]) == (
        "MIXED", "single_SEED_GRADUAL", 2)
    assert (row["tp"], row["fp"], row["fn"]) == (3, 1, 1)
    assert row["precision_mean"] == pytest.approx((2 / 3 + 1) / 2)
    assert row["recall_mean"] == pytest.approx(0.75)
    assert row["tf2_mean"] == pytest.approx((SEED1_TF2 + SEED2_TF2) / 2)
    assert row["ndt_mean"] == pytest.approx((0.3 + 0.6) / 2)
    # sample std of two values a, b is |a - b| / sqrt(2)
    assert row["recall_std"] == pytest.approx(0.5 / 2 ** 0.5)
    assert row["n_detected"] == 3
    assert row["delay_median"] == 300  # delays 100, 1000, 300


def test_mean_differs_from_median_on_a_failed_generator(tmp_path):
    # 3 runs, one failing (TF2 0): the mean counts the failure, a median
    # would not.
    for seed, alarms in [(1, [2100, 6000, 9000]), (2, [2100, 6000, 9000]),
                         (3, [])]:
        _write_run(tmp_path, seed, alarms)
    runs = load_runs(tmp_path)
    s = stats.method_summary(stats.run_table(runs), stats.delay_table(runs))
    assert s.iloc[0]["tf2_mean"] == pytest.approx(2 * SEED1_TF2 / 3)


def test_run_table_counts_duplicates_and_false_alarm_rate(tmp_path):
    _write_run(tmp_path, 1, [2100, 2200, 9000])
    row = stats.run_table(load_runs(tmp_path)).iloc[0]
    assert row["n_dup"] == 1  # 2200 repeats the drift found at 2100
    assert row["fp"] == 1  # only 9000: the duplicate is not an FP
    assert row["far"] == pytest.approx(1 / 9)  # per 1000 after warm-up


def test_per_type_mixed_splits_abrupt_and_gradual(runs):
    df = stats.per_type_mixed(runs).set_index("drift_type")
    assert df.loc["ABRUPT", "recall"] == 1.0  # both seeds found it
    assert df.loc["GRADUAL", "recall"] == 0.5  # only seed 1
    assert df.loc["ABRUPT", "mean_delay"] == 200.0  # delays 100 and 300
    assert df.loc["GRADUAL", "mean_delay"] == 1000.0  # seed 1 only


def test_significance_pairs_each_ensemble_with_each_single(tmp_path):
    for seed in range(1, 7):  # the ensemble wins on every pair
        _write_run(tmp_path, seed, [2100, 6000], method="ens_raw_resetall")
        _write_run(tmp_path, seed, [2100, 6000, 9000])
    sig = stats.significance(stats.run_table(load_runs(tmp_path)))
    row = sig.set_index("comparison").loc[
        "ens_raw_resetall_vs_single_SEED_GRADUAL"]
    assert row["n_pairs"] == 6
    assert row["mean_diff"] == pytest.approx(tf2(1.0, 0.7) - SEED1_TF2)
    assert row["p_value"] < 0.05


def test_runtime(tmp_path):
    _write_run(tmp_path, 1, [2100], method="ens_cluster_sens")
    rt = stats.runtime(load_runs(tmp_path)).iloc[0]
    assert (rt["method"], rt["n_runs"]) == ("ens_cluster_sens", 1)


def test_stats_writes_every_file(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SELECTED_PARAMS",
                        tmp_path / "no_tuning" / "selected_params.json")
    test_dir, out = tmp_path / "test", tmp_path / "out"
    for seed, alarms in [(1, [2100, 6000, 9000]), (2, [2300])]:
        _write_run(test_dir, seed, alarms)
        _write_run(test_dir, seed, alarms, mode="ABRUPT",
                   method="ens_raw_resetall")
    summary = stats.stats(test_dir, out)
    assert len(summary) == 2
    names = {p.relative_to(out).as_posix() for p in out.rglob("*")
             if p.is_file()}
    assert names == {"runs.csv", "delays.csv", "metrics.csv",
                     "significance.csv", "per_type_mixed.csv", "runtime.csv",
                     "ABRUPT/ensembles.png", "MIXED/singles.png"}
    assert {"n_dup", "far_mean", "far_std"} <= set(summary.columns)
    # ABRUPT has only an ensemble run, MIXED only a single-detector run
    assert "ABRUPT/singles.png" not in names
    assert "MIXED/ensembles.png" not in names
    assert not (out / "GRADUAL").exists()  # no runs of that mode


def test_roster_order_and_stale_runs(tmp_path):
    assert stats.roster(["ens_cluster_vote", "single_RDDM_GRADUAL",
                         "ens_raw_resetall", "single_RDDM_ABRUPT",
                         "single_HDDMWeighted_GRADUAL"]) == [
        "single_RDDM_ABRUPT", "single_HDDMWeighted_GRADUAL",
        "single_RDDM_GRADUAL", "ens_raw_resetall", "ens_cluster_vote"]
    _write_run(tmp_path, 1, [2100])  # meta without selected_params
    assert len(load_runs(tmp_path)) == 1
    assert load_runs(tmp_path, {"clusters": {}}) == []  # stale


def test_stats_without_runs(tmp_path):
    assert stats.stats(tmp_path / "none", tmp_path / "out").empty
