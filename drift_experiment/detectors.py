from __future__ import annotations

from drift_experiment import config


def _detector_classes():
    from capymoa.drift.detectors import (
        ADWIN,
        DDM,
        RDDM,
        SEED,
        STEPD,
        HDDMAverage,
        HDDMWeighted,
    )

    return {
        "STEPD": STEPD,
        "SEED": SEED,
        "HDDMWeighted": HDDMWeighted,
        "RDDM": RDDM,
        "DDM": DDM,
        "HDDMAverage": HDDMAverage,
        "ADWIN": ADWIN,
    }


def make_detector(name: str, params: dict):
    cls = _detector_classes()[name]
    return cls(**params)


def reset_detector(det) -> None:
    det.reset()
    moa = getattr(det, "moa_detector", None)
    if moa is not None:
        moa.resetLearning()


# Every detection method (one detector alone, or one of the 3 ensembles)
# has the same interface: update(t, err) is True on an alarm at t, the
# alarms and raw_fires lists record them, and reset() clears the detectors'
# statistics and any waiting vote but keeps what an ensemble has learned
# (ens_cluster_vote's weights, ens_cluster_sens's levels).
class SingleDetector:
    def __init__(self, name: str, detector):
        self.name = name
        self.detector = detector
        self.alarms: list[int] = []
        self.raw_fires: list[dict] = []

    def update(self, t: int, err: int) -> bool:
        self.detector.add_element(float(err))
        if not self.detector.detected_change():
            return False
        self.alarms.append(t)
        self.raw_fires.append({"t": t, "detector": self.name})
        return True

    def reset(self) -> None:
        reset_detector(self.detector)


class RawResetAllEnsemble:
    def __init__(self, detectors, order):
        assert set(order) == set(detectors)
        self.detectors = detectors
        self.order = list(order)
        self.alarms: list[int] = []
        self.raw_fires: list[dict] = []

    def update(self, t: int, err: int) -> bool:
        fired = []
        for name in self.order:
            det = self.detectors[name]
            det.add_element(float(err))
            if det.detected_change():
                fired.append(name)
        for name in fired:
            self.raw_fires.append({"t": t, "detector": name})
        if fired:
            self.alarms.append(t)
            self.reset()
        return bool(fired)

    def reset(self) -> None:
        for det in self.detectors.values():
            reset_detector(det)


def _cluster_partners(order, clusters) -> dict[str, str]:
    partner = {}
    for name in order:
        mates = [n for n in order
                 if n != name and clusters[n] == clusters[name]]
        assert len(mates) == 1, "clusters must have exactly 2 members"
        partner[name] = mates[0]
    return partner


def _reset_all(ens) -> None:
    for det in ens.detectors.values():
        reset_detector(det)
    for c in ens.pending:
        ens.pending[c] = None


# ens_cluster_vote. The 4 members form 2 clusters of 2, and every fire is a
# vote for its cluster:
#   - A lone vote waits up to `window` (250) instances for the other member
#     of its cluster. If that one fires in time -> alarm; if not, the vote
#     expires. Two votes at the same instant -> alarm at once.
#   - A member whose weight has reached w_max (1.0) raises an alarm alone.
#   - Every alarm resets all 4 members and clears the waiting votes.
# Weights start at w_init (0.75) and stay in [w_floor, w_max] = [0.5, 1.0].
# When a pair confirms a drift, the member that fired first gains
# step x (1 - gap / window) and the other loses the same, so a member that
# keeps firing first soon enough can end up alarming alone.
class ClusterVoteEnsemble:
    def __init__(self, detectors, clusters, order, *, window, w_init,
                 w_max, w_floor, step):
        assert set(order) == set(detectors) == set(clusters)
        self.detectors = detectors
        self.clusters = clusters
        self.order = list(order)
        self.window = window
        self.w_max = w_max
        self.w_floor = w_floor
        self.step = step

        self.partner = _cluster_partners(order, clusters)

        self.weights = {name: w_init for name in order}
        self.pending: dict[str, tuple[str, int] | None] = {
            c: None for c in set(clusters.values())
        }

        self.alarms: list[int] = []
        self.raw_fires: list[dict] = []
        self.weights_log: list[dict] = []

    def _log_weight(self, t: int, name: str) -> None:
        self.weights_log.append(
            {"t": t, "detector": name, "w": self.weights[name]}
        )

    def _reward_pair(self, t: int, *, first: str, t_first: int) -> None:
        second = self.partner[first]
        delta = self.step * (1.0 - (t - t_first) / self.window)
        self.weights[first] = min(self.w_max, self.weights[first] + delta)
        self.weights[second] = max(self.w_floor,
                                   self.weights[second] - delta)
        self._log_weight(t, first)
        self._log_weight(t, second)

    def update(self, t: int, err: int) -> bool:
        fired = []
        for name in self.order:
            det = self.detectors[name]
            det.add_element(float(err))
            if det.detected_change():
                fired.append(name)
        for name in fired:
            self.raw_fires.append({"t": t, "detector": name})

        for c, p in self.pending.items():
            if p is not None and t - p[1] > self.window:
                self.pending[c] = None

        alarmed: set[str] = set()
        for cluster in sorted({self.clusters[n] for n in fired}):
            members = [n for n in fired if self.clusters[n] == cluster]
            p = self.pending[cluster]
            if len(members) == 2:
                alarmed.add(cluster)
                if p is not None:
                    self._reward_pair(t, first=p[0], t_first=p[1])
                self.pending[cluster] = None
            else:
                name, mate = members[0], self.partner[members[0]]
                if p is not None and p[0] == mate:
                    alarmed.add(cluster)
                    self._reward_pair(t, first=mate, t_first=p[1])
                    self.pending[cluster] = None
                elif self.weights[name] >= self.w_max:
                    alarmed.add(cluster)
                elif p is None:
                    self.pending[cluster] = (name, t)

        if alarmed:
            self.alarms.append(t)
            self.reset()
        return bool(alarmed)

    def reset(self) -> None:
        _reset_all(self)


# ens_cluster_sens. The same pair rule as ens_cluster_vote (a lone vote waits
# up to `window` instances for the other member of its cluster; every alarm
# resets all 4 members), but no weights and no alarms from one member.
# Instead each member has a sensitivity level, 0 = its tuned threshold:
#   - When a pair confirms a drift, the member that fired LATER gains
#     late_step x gap / window levels (at most l_max = 3 in total), so a
#     member that is often late becomes more sensitive. Levels only go up.
#   - `threshold` turns the level into a threshold with the member's rule
#     in `scales` (x2 per level, or -0.15 for RDDM / DDM).
#   - The member is then replaced by a new detector with that threshold,
#     because a running MOA detector can't take a new one. Nothing is lost:
#     the alarm resets every member right after.
class ClusterSensitivityEnsemble:
    def __init__(self, detectors, clusters, order, *, base_thresholds,
                 scales, prob_max, std_level_min, window, late_step, l_max,
                 rebuild_fn):
        assert set(order) == set(detectors) == set(clusters) \
            == set(base_thresholds) == set(scales)
        self.detectors = detectors
        self.clusters = clusters
        self.order = list(order)
        self.base_thresholds = dict(base_thresholds)
        self.scales = dict(scales)
        self.prob_max = prob_max
        self.std_level_min = std_level_min
        self.window = window
        self.late_step = late_step
        self.l_max = l_max
        self.rebuild_fn = rebuild_fn

        self.partner = _cluster_partners(order, clusters)
        self.levels = {name: 0.0 for name in order}
        self.pending: dict[str, tuple[str, int] | None] = {
            c: None for c in set(clusters.values())
        }

        self.alarms: list[int] = []
        self.raw_fires: list[dict] = []
        self.sens_log: list[dict] = []

    def threshold(self, name: str) -> float:
        _, kind, factor = self.scales[name]
        base, level = self.base_thresholds[name], self.levels[name]
        if kind == "mul":
            return min(self.prob_max, base * factor ** level)
        if kind == "add":
            return max(self.std_level_min, base + factor * level)
        raise ValueError(f"unknown scale kind {kind!r} for {name}")

    def _raise(self, t: int, name: str, delta: float) -> None:
        new = min(self.l_max, self.levels[name] + delta)
        if new <= self.levels[name]:
            return
        self.levels[name] = new
        value = self.threshold(name)
        self.detectors[name] = self.rebuild_fn(name, value)
        self.sens_log.append({"t": t, "detector": name, "level": new,
                              "threshold": value, "reason": "late"})

    def _reward_late(self, t: int, *, first: str, t_first: int) -> None:
        gap = t - t_first
        if gap > 0:
            self._raise(t, self.partner[first],
                        self.late_step * gap / self.window)

    def update(self, t: int, err: int) -> bool:
        fired = []
        for name in self.order:
            det = self.detectors[name]
            det.add_element(float(err))
            if det.detected_change():
                fired.append(name)
        for name in fired:
            self.raw_fires.append({"t": t, "detector": name})

        for c, p in self.pending.items():
            if p is not None and t - p[1] > self.window:
                self.pending[c] = None

        alarmed: set[str] = set()
        for cluster in sorted({self.clusters[n] for n in fired}):
            members = [n for n in fired if self.clusters[n] == cluster]
            p = self.pending[cluster]
            if len(members) == 2:
                alarmed.add(cluster)
                if p is not None:
                    self._reward_late(t, first=p[0], t_first=p[1])
                self.pending[cluster] = None
            else:
                name, mate = members[0], self.partner[members[0]]
                if p is not None and p[0] == mate:
                    alarmed.add(cluster)
                    self._reward_late(t, first=mate, t_first=p[1])
                    self.pending[cluster] = None
                elif p is None:
                    self.pending[cluster] = (name, t)

        if alarmed:
            self.alarms.append(t)
            self.reset()
        return bool(alarmed)

    def reset(self) -> None:
        _reset_all(self)
