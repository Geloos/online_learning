"""Detectors and ensembles: the ensembles' state machines (StubDetector
fakes, no JVM), and the full reset (with a JVM).
"""

from __future__ import annotations

import pytest

from drift_experiment import config
from drift_experiment.detectors import (
    ClusterSensitivityEnsemble,
    ClusterVoteEnsemble,
    RawResetAllEnsemble,
    reset_detector,
)


# ===========================================================================
# Fakes
#
# Duck-typed fakes for JVM-free unit tests of the detector ensembles.
# ===========================================================================
class StubDetector:
    """Fires exactly on its scripted add_element call indices."""

    def __init__(self, fire_at=()):
        self.fire_at = set(fire_at)
        self.n_calls = 0
        self._fired = False
        self.reset_count = 0

    def add_element(self, element):
        self._fired = self.n_calls in self.fire_at
        self.n_calls += 1

    def detected_change(self):
        return self._fired

    def reset(self):
        self.reset_count += 1


# ===========================================================================
# RawResetAllEnsemble
#
# RawResetAllEnsemble with stub detectors (no JVM). The cluster ensembles
# have their own sections below.
# ===========================================================================
ORDER = ["STEPD", "SEED", "HDDMWeighted", "RDDM"]


def test_raw_resetall_ensemble():
    detectors = {name: StubDetector({"STEPD": [5, 20],
                                     "SEED": [5]}.get(name, ()))
                 for name in ORDER}
    ens = RawResetAllEnsemble(detectors, ORDER)
    for t in range(30):
        ens.update(t, 0)
    # Every fire instant is an alarm and each alarm resets ALL detectors.
    assert ens.alarms == [5, 20]
    assert [f["detector"] for f in ens.raw_fires] == ["STEPD", "SEED",
                                                      "STEPD"]
    assert all(d.reset_count == 2 for d in detectors.values())


# ===========================================================================
# ClusterVoteEnsemble
#
# Unit tests for ClusterVoteEnsemble (no JVM; StubDetector fakes).
#
# StubDetector fires on scripted add_element call indices; the loops below
# call update(t, 0) once per t, so call index == t.
# ===========================================================================
CLUSTERS = {"SEED": "ABRUPT", "RDDM": "ABRUPT",
            "STEPD": "GRADUAL", "HDDMWeighted": "GRADUAL"}
WINDOW = 250
STEP = 0.1
W_INIT = 0.75


def make_vote(fire_at: dict[str, tuple]) -> ClusterVoteEnsemble:
    return ClusterVoteEnsemble(
        detectors={n: StubDetector(fire_at.get(n, ())) for n in ORDER},
        clusters=dict(CLUSTERS),
        order=ORDER,
        window=WINDOW,
        w_init=W_INIT,
        w_max=1.0,
        w_floor=0.5,
        step=STEP,
    )


def run(ens, until: int) -> None:
    for t in range(until):
        ens.update(t, 0)


def test_single_vote_no_alarm_even_after_expiry():
    ens = make_vote({"SEED": (100,)})
    run(ens, 500)
    assert ens.alarms == []
    assert ens.pending["ABRUPT"] is None  # expired
    assert all(w == W_INIT for w in ens.weights.values())


def test_pair_within_window_alarms_and_moves_weights():
    ens = make_vote({"SEED": (100,), "RDDM": (150,)})
    run(ens, 200)
    assert ens.alarms == [150]
    delta = STEP * (1 - 50 / WINDOW)  # 0.08
    assert abs(ens.weights["SEED"] - (W_INIT + delta)) < 1e-12
    assert abs(ens.weights["RDDM"] - (W_INIT - delta)) < 1e-12
    # the other cluster is untouched
    assert ens.weights["STEPD"] == ens.weights["HDDMWeighted"] == W_INIT


def test_pair_outside_window_does_not_alarm():
    ens = make_vote({"SEED": (100,), "RDDM": (351,)})  # dt = 251 > WINDOW
    run(ens, 400)
    assert ens.alarms == []
    assert ens.pending["ABRUPT"] == ("RDDM", 351)  # became the new vote
    assert all(w == W_INIT for w in ens.weights.values())


def test_same_instant_pair_is_tie():
    ens = make_vote({"SEED": (100,), "RDDM": (100,)})
    run(ens, 150)
    assert ens.alarms == [100]
    assert all(w == W_INIT for w in ens.weights.values())


def test_same_instant_pair_with_earlier_pending_rewards_first():
    ens = make_vote({"SEED": (100, 150), "RDDM": (150,)})
    run(ens, 200)
    assert ens.alarms == [150]
    delta = STEP * (1 - 50 / WINDOW)
    assert abs(ens.weights["SEED"] - (W_INIT + delta)) < 1e-12
    assert abs(ens.weights["RDDM"] - (W_INIT - delta)) < 1e-12


def test_full_weight_detector_alarms_alone_and_floor_holds():
    # Three pairings with dt=25 (delta 0.09) push SEED to the 1.0 cap and
    # RDDM onto the 0.5 floor; then SEED alarms alone.
    ens = make_vote({"SEED": (100, 300, 500, 700),
                    "RDDM": (125, 325, 525)})
    run(ens, 800)
    assert ens.alarms == [125, 325, 525, 700]
    assert ens.weights["SEED"] == 1.0
    assert ens.weights["RDDM"] == 0.5
    # the solo alarm changed no weights
    last_logged = [r for r in ens.weights_log if r["t"] == 700]
    assert last_logged == []


def test_alarm_resets_all_detectors_and_clears_other_cluster_pending():
    ens = make_vote({"STEPD": (90,), "SEED": (100,), "RDDM": (120,),
                    "HDDMWeighted": (130,)})
    run(ens, 350)  # before the 130-vote expires at t > 380
    assert ens.alarms == [120]
    assert all(d.reset_count == 1 for d in ens.detectors.values())
    # STEPD's pre-alarm vote was cleared; HDDM's post-alarm fire is the
    # only live vote until it expires.
    assert ens.pending["GRADUAL"] == ("HDDMWeighted", 130)


def test_vote_cross_cluster_fires_never_pair():
    ens = make_vote({"SEED": (100,), "STEPD": (120,)})
    run(ens, 200)
    assert ens.alarms == []
    assert ens.pending["ABRUPT"] == ("SEED", 100)
    assert ens.pending["GRADUAL"] == ("STEPD", 120)


# ===========================================================================
# ClusterSensitivityEnsemble
#
# Unit tests for ClusterSensitivityEnsemble and its threshold rule
# (no JVM; StubDetector fakes + a recording rebuild_fn).
#
# StubDetector fires on scripted add_element call indices; the loops below
# call update(t, 0) once per t, so call index == t.
# ===========================================================================
BASE = {"STEPD": 0.01, "SEED": 0.01, "HDDMWeighted": 0.001, "RDDM": 2.0,
        "DDM": 3.0, "HDDMAverage": 0.001, "ADWIN": 0.002}
LATE = 1.0
L_MAX = 3.0
SCALE = config.SENS["SCALE"]
LIMITS = dict(prob_max=config.SENS["PROB_MAX"],
              std_level_min=config.SENS["STD_LEVEL_MIN"])


def make_sens(fire_at: dict[str, tuple]):
    applied = []

    def rebuild(name, value):
        """Records the call and returns a NEW stub that continues the old
        one's script (stubs fire by script, not by threshold)."""
        applied.append((name, value))
        old = ens.detectors[name]
        new = StubDetector(old.fire_at)
        new.n_calls = old.n_calls
        return new

    ens = ClusterSensitivityEnsemble(
        detectors={n: StubDetector(fire_at.get(n, ())) for n in ORDER},
        clusters=dict(CLUSTERS),
        order=ORDER,
        base_thresholds=dict(BASE),
        scales={n: SCALE[n] for n in ORDER},
        **LIMITS,
        window=WINDOW,
        late_step=LATE,
        l_max=L_MAX,
        rebuild_fn=rebuild,
    )
    return ens, applied


def test_late_voter_becomes_more_sensitive_first_untouched():
    ens, applied = make_sens({"SEED": (100,), "RDDM": (150,)})
    old = dict(ens.detectors)
    run(ens, 200)
    # only the late voter was replaced by a new detector
    assert {n for n in ORDER if ens.detectors[n] is not old[n]} == {"RDDM"}
    assert ens.alarms == [150]
    assert ens.levels["RDDM"] == pytest.approx(LATE * 50 / WINDOW)  # 0.2
    assert ens.levels["SEED"] == 0.0
    # RDDM's drift_level 2.0 - 0.15 x 0.2: the new detector's threshold
    expected = BASE["RDDM"] + SCALE["RDDM"][2] * ens.levels["RDDM"]
    assert applied == [("RDDM", pytest.approx(expected))]
    assert ens.sens_log == [{"t": 150, "detector": "RDDM",
                             "level": ens.levels["RDDM"],
                             "threshold": applied[0][1], "reason": "late"}]
    # other cluster untouched
    assert ens.levels["STEPD"] == ens.levels["HDDMWeighted"] == 0.0


def test_same_instant_tie_changes_nothing():
    ens, applied = make_sens({"SEED": (100,), "RDDM": (100,)})
    run(ens, 500)
    assert ens.alarms == [100]
    assert applied == [] and ens.sens_log == []


def test_same_instant_pair_with_earlier_pending_rewards_partner():
    ens, _ = make_sens({"SEED": (100, 150), "RDDM": (150,)})
    run(ens, 200)
    assert ens.alarms == [150]
    assert ens.levels["RDDM"] == pytest.approx(LATE * 50 / WINDOW)
    assert ens.levels["SEED"] == 0.0


def test_expired_lone_vote_changes_nothing():
    # No stricter rule: an unconfirmed vote just expires.
    ens, applied = make_sens({"STEPD": (100,)})
    run(ens, 400)
    assert ens.alarms == []
    assert ens.pending["GRADUAL"] is None
    assert all(lv == 0.0 for lv in ens.levels.values())
    assert applied == [] and ens.sens_log == []


def test_vote_wiped_by_other_cluster_alarm_changes_nothing():
    # STEPD votes, then an ABRUPT pair alarms and resets everything.
    ens, _ = make_sens({"STEPD": (90,), "SEED": (100,), "RDDM": (120,)})
    run(ens, 600)
    assert ens.alarms == [120]
    assert ens.levels["STEPD"] == 0.0
    assert all(d.reset_count == 1 for d in ens.detectors.values())
    assert all(p is None for p in ens.pending.values())


def test_pair_outside_window_does_not_alarm_or_adjust():
    ens, _ = make_sens({"SEED": (100,), "RDDM": (351,)})  # gap 251
    run(ens, 400)
    assert ens.alarms == []
    assert all(lv == 0.0 for lv in ens.levels.values())
    assert ens.pending["ABRUPT"] == ("RDDM", 351)


def test_levels_only_rise_and_cap_at_l_max():
    # RDDM confirms SEED a full window late 5 times: +1.0 each -> capped at 3.
    seed_fires = tuple(range(100, 100 + 5 * 600, 600))
    rddm_fires = tuple(t + WINDOW for t in seed_fires)
    ens, applied = make_sens({"SEED": seed_fires, "RDDM": rddm_fires})
    run(ens, 100 + 5 * 600)
    assert ens.alarms == list(rddm_fires)
    assert ens.levels["RDDM"] == L_MAX
    assert ens.levels["SEED"] == 0.0
    assert len(applied) == 3  # the 4th and 5th pairings hit the cap
    levels = [r["level"] for r in ens.sens_log]
    assert levels == sorted(levels)  # monotone non-decreasing


def test_sens_cross_cluster_fires_never_pair():
    ens, _ = make_sens({"SEED": (100,), "STEPD": (120,)})
    run(ens, 200)
    assert ens.alarms == []
    assert ens.pending == {"ABRUPT": ("SEED", 100),
                           "GRADUAL": ("STEPD", 120)}
    assert all(lv == 0.0 for lv in ens.levels.values())


# ---------------------------------------------------------------------------
# ClusterSensitivityEnsemble.threshold (driven by config.SENS)
# ---------------------------------------------------------------------------
def _threshold(name, base, level):
    """The threshold the sens ensemble gives detector ``name`` (tuned
    threshold ``base``) at ``level``: a 2-member ensemble of that detector."""
    ens = ClusterSensitivityEnsemble(
        detectors={"a": StubDetector(), "b": StubDetector()},
        clusters={"a": "c", "b": "c"}, order=["a", "b"],
        base_thresholds={"a": base, "b": base},
        scales={"a": SCALE[name], "b": SCALE[name]}, **LIMITS,
        window=WINDOW, late_step=LATE, l_max=L_MAX, rebuild_fn=None)
    ens.levels["a"] = level
    return ens.threshold("a")


def test_threshold_level_zero_is_base():
    for name, base in BASE.items():
        assert _threshold(name, base, 0.0) == pytest.approx(base)


def test_threshold_mul_and_cap():
    f = config.SENS["SCALE"]["STEPD"][2]
    assert _threshold("STEPD", 0.01, 1.0) == pytest.approx(0.01 * f)
    assert _threshold("STEPD", 0.01, -2.0) == pytest.approx(
        0.01 / f ** 2)
    assert _threshold("STEPD", 0.3, 3.0) == config.SENS["PROB_MAX"]


def test_threshold_std_add_and_floor():
    # RDDM's drift_level and DDM's out_control_level (std units)
    for name in ("RDDM", "DDM"):
        a = config.SENS["SCALE"][name][2]
        assert _threshold(name, 2.0, 2.0) == pytest.approx(
            2.0 + 2 * a)
        assert _threshold(name, 2.0, -1.0) > 2.0  # stricter
        floor = config.SENS["STD_LEVEL_MIN"]
        assert _threshold(name, 1.2, 3.0) == floor


def test_positive_level_is_always_more_sensitive():
    # For all 7 detectors: mul thresholds rise (higher p-value / delta /
    # confidence = more alarms); the std-unit thresholds of RDDM and DDM
    # fall.
    assert set(BASE) == set(config.SENS["SCALE"])
    for name, (_, kind, _) in config.SENS["SCALE"].items():
        base = BASE[name]
        lo = _threshold(name, base, -1.0)
        hi = _threshold(name, base, 1.0)
        if kind == "add":
            assert hi < base < lo, name
        else:
            assert lo < base < hi, name


# ===========================================================================
# Full reset
#
# reset_detector (used by ens_raw_resetall and the cluster ensembles) must
# really reset the MOA detector state: capymoa's own reset() only clears
# Python-side flags (regression test: without resetLearning() a reset-all
# ensemble behaved exactly like one without resets).
# ===========================================================================
def _fires(with_reset: bool) -> list[int]:
    from capymoa.drift.detectors import RDDM

    det = RDDM()
    fires = []
    seq = [0.0] * 2000 + [1.0] * 500 + [0.0] * 2000 + [1.0] * 500
    for t, v in enumerate(seq):
        det.add_element(v)
        if det.detected_change():
            fires.append(t)
        if t == 2100 and with_reset:
            reset_detector(det)
    return fires


@pytest.mark.jvm
def test_reset_detector_changes_moa_state():
    assert _fires(False) != _fires(True)
