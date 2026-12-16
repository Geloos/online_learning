from __future__ import annotations

import math
from collections import deque

import numpy as np


# ===========================================================================
# Hoeffding trees and online bagging (Oza & Russell), the ensembles DDD is
# made of. The Java learners behind capymoa's HoeffdingTree are driven
# directly to skip the wrapper's overhead. Each tree trains k ~
# Poisson(lambda) times on an instance, as k separate calls (k = 0 skips
# it). MOA's OzaBag trains once with weight k instead, which is NOT the same
# for NB-adaptive trees (93-100% prediction agreement).
#   - A tree votes the class with the most votes (ties: the lowest index)
#     and abstains without votes; an ensemble takes the majority of the
#     trees that vote (ties: the lowest label). Abstaining counts as wrong.
#   - Frozen copies use MOA's copy(): Python's deepcopy doesn't duplicate
#     the Java trees. A copy gets its own RNG, spawned from the original's.
#   - EnsembleFactory: every ensemble gets its own RNG, spawned from the
#     run's seed, so a run is reproducible.
#   - ht_correct: the ht_baseline, ONE tree with DDD's tree settings,
#     prequential (test-then-train), never reset; its correctness per
#     instance.
# ===========================================================================
def _tree_vote(tree, ji) -> int | None:
    from moa.core import Utils

    votes = tree.getVotesForInstance(ji)
    if len(votes) == 0:
        return None
    idx = int(Utils.maxIndex(votes))
    if votes[idx] <= 0.0:
        return None
    return idx


def majority(preds) -> int | None:
    counts: dict[int, int] = {}
    for p in preds:
        if p is not None:
            counts[p] = counts.get(p, 0) + 1
    if not counts:
        return None
    best = max(counts.values())
    return min(label for label, c in counts.items() if c == best)


def new_tree(schema, *, grace_period: int, leaf_prediction: str,
             seed: int = 1):
    from capymoa.classifier import HoeffdingTree

    return HoeffdingTree(schema=schema, grace_period=grace_period,
                         leaf_prediction=leaf_prediction,
                         random_seed=seed).moa_learner


def ht_correct(stream, n: int, cfg: dict) -> np.ndarray:
    tree = new_tree(stream.get_schema(), grace_period=cfg["grace_period"],
                    leaf_prediction=cfg["leaf_prediction"])
    correct = []
    while stream.has_more_instances() and len(correct) < n:
        inst = stream.next_instance()
        ji = inst.java_instance
        pred = _tree_vote(tree, ji)
        correct.append(pred is not None and pred == int(inst.y_index))
        tree.trainOnInstance(ji)
    return np.asarray(correct, dtype=np.int8)


class OnlineBaggingEnsemble:
    def __init__(self, trees: list, rng: np.random.Generator):
        self.trees = trees
        self.rng = rng

    def predict(self, inst) -> int | None:
        ji = inst.java_instance
        return majority(_tree_vote(tree, ji) for tree in self.trees)

    def learn(self, inst, lam: float) -> None:
        ji = inst.java_instance
        ks = self.rng.poisson(lam, size=len(self.trees))
        for tree, k in zip(self.trees, ks):
            for _ in range(int(k)):
                tree.trainOnInstance(ji)

    def frozen_copy(self) -> "OnlineBaggingEnsemble":
        return OnlineBaggingEnsemble([t.copy() for t in self.trees],
                                     self.rng.spawn(1)[0])


class EnsembleFactory:
    def __init__(self, schema, cfg: dict, seed: int):
        self.schema = schema
        self.cfg = cfg
        self.seed_seq = np.random.SeedSequence(seed)

    def __call__(self) -> OnlineBaggingEnsemble:
        rng = np.random.default_rng(self.seed_seq.spawn(1)[0])
        trees = [new_tree(self.schema, grace_period=self.cfg["grace_period"],
                          leaf_prediction=self.cfg["leaf_prediction"],
                          seed=i + 1)
                 for i in range(self.cfg["n_learners"])]
        return OnlineBaggingEnsemble(trees, rng)


# ===========================================================================
# Accuracy trackers. PrequentialTracker: accuracy since the last reset and
# its binomial std sqrt(acc (1 - acc) / n), 0 when n = 0 (Minku & Yao don't
# define std; the binomial form is our choice). SlidingAcc: accuracy over
# the last `window` values, None when empty.
# ===========================================================================
class PrequentialTracker:
    __slots__ = ("n", "n_correct")

    def __init__(self):
        self.n = 0
        self.n_correct = 0

    def reset(self) -> None:
        self.n = 0
        self.n_correct = 0

    def update(self, correct: bool) -> None:
        self.n += 1
        self.n_correct += int(bool(correct))

    @property
    def acc(self) -> float:
        return self.n_correct / self.n if self.n else 0.0

    @property
    def std(self) -> float:
        if self.n == 0:
            return 0.0
        a = self.acc
        return math.sqrt(a * (1.0 - a) / self.n)

    def copy(self) -> "PrequentialTracker":
        other = PrequentialTracker()
        other.n = self.n
        other.n_correct = self.n_correct
        return other


class SlidingAcc:
    def __init__(self, window: int):
        self.values: deque = deque(maxlen=window)
        self._sum = 0

    def reset(self) -> None:
        self.values.clear()
        self._sum = 0

    def update(self, correct: bool) -> None:
        v = int(bool(correct))
        if len(self.values) == self.values.maxlen:
            self._sum -= self.values[0]
        self.values.append(v)
        self._sum += v

    @property
    def acc(self) -> float | None:
        return self._sum / len(self.values) if self.values else None


# ===========================================================================
# Adaptive cap on the length of the after-drift mode, one per drift kind
# ("fast" / "slow"). It starts at cap_init. After cap_min_history natural
# exits of its kind it becomes clip(cap_margin x p90(recent natural exit
# times), cap_floor, cap_ceil). A forced exit multiplies it by cap_growth
# (at most cap_ceil) and is NOT recorded as an exit time: recording
# cap-length episodes would feed the cap back into itself.
# ===========================================================================
KINDS = ("fast", "slow")


class AdaptiveCap:
    def __init__(self, cfg: dict):
        self.floor = cfg["cap_floor"]
        self.ceil = cfg["cap_ceil"]
        self.margin = cfg["cap_margin"]
        self.growth = cfg["cap_growth"]
        self.min_history = cfg["cap_min_history"]
        self.cap = {k: float(cfg["cap_init"]) for k in KINDS}
        self.exit_times = {k: deque(maxlen=cfg["cap_history"])
                           for k in KINDS}
        self.n_natural = {k: 0 for k in KINDS}
        self.n_forced = {k: 0 for k in KINDS}

    def get(self, kind: str) -> float:
        return self.cap[kind]

    def on_natural_exit(self, kind: str, steps: int) -> None:
        self.exit_times[kind].append(steps)
        self.n_natural[kind] += 1
        if len(self.exit_times[kind]) >= self.min_history:
            p90 = float(np.percentile(list(self.exit_times[kind]), 90))
            self.cap[kind] = float(np.clip(self.margin * p90,
                                           self.floor, self.ceil))

    def on_forced_exit(self, kind: str) -> None:
        self.n_forced[kind] += 1
        self.cap[kind] = min(self.ceil, self.cap[kind] * self.growth)


# ===========================================================================
# Concept pool: frozen ensembles of past concepts, at most max_size of them
# (0 = no pool), oldest evicted first. add() returns (new id, evicted id).
# Stored ensembles never learn: a recall trains a copy, and a recalled
# ensemble that wins its episode overwrites its own entry, keeping the
# entry's place in the eviction order (replace() is False if the entry was
# evicted meanwhile).
# rule "always": add() puts the ensemble in the pool. rule "confirmed":
# add() only holds it aside as pending, evicting nothing, and settle() then
# puts it in the pool (returning the evicted id) or drops it. The pending
# ensemble takes one of the max_size places, so both rules store at most
# max_size ensembles. stored() lists the entries and the pending one, which
# is scored and recalled like any entry.
# ===========================================================================
POOL_RULES = ("always", "confirmed")


class ConceptPool:
    def __init__(self, max_size: int, rule: str = "always"):
        if rule not in POOL_RULES:
            raise ValueError(f"unknown pool rule: {rule!r}")
        self.max_size = max_size
        self.rule = rule
        self.entries: list[dict] = []
        self.pending: dict | None = None
        self._next_id = 0

    def __len__(self) -> int:
        return len(self.stored())

    def stored(self) -> list[dict]:
        return self.entries + ([] if self.pending is None
                               else [self.pending])

    def add(self, ensemble, step: int) -> tuple[int | None, int | None]:
        if self.max_size <= 0:
            return None, None
        entry = {"id": self._next_id, "ensemble": ensemble,
                 "created_step": step, "updated_step": step}
        self._next_id += 1
        if self.rule == "confirmed":
            self.pending = entry
            return entry["id"], None
        return entry["id"], self._append(entry, self.max_size)

    def settle(self, keep: bool) -> int | None:
        entry, self.pending = self.pending, None
        if entry is None or not keep:
            return None
        return self._append(entry, self.max_size - 1)

    def _append(self, entry: dict, places: int) -> int | None:
        self.entries.append(entry)
        if len(self.entries) > places:
            return self.entries.pop(0)["id"]
        return None

    def get(self, entry_id: int) -> dict | None:
        for e in self.stored():
            if e["id"] == entry_id:
                return e
        return None

    def replace(self, entry_id: int, ensemble, step: int) -> bool:
        e = self.get(entry_id)
        if e is None:
            return False
        e["ensemble"] = ensemble
        e["updated_step"] = step
        return True

    def ids(self) -> list[int]:
        return [e["id"] for e in self.stored()]


# ===========================================================================
# Extended DDD (Minku & Yao, "DDD: A New Ensemble Approach For Dealing With
# Concept Drift", IEEE TKDE 2011). The voters are new-low (nl), old-low
# (ol), old-high (oh) and the recalled model (rc). Before a drift new-low is
# the main model and predicts alone; new-high (high diversity) only learns.
# One step():
#   1. Every model predicts before any learns. After a drift the system
#      prediction is a weighted vote (ties: lowest label): weights = the
#      voters' accuracies since the detection, old-low's x W, normalized
#      (all zero: equal). Pool entries are scored too, until min_steps.
#   2. The drift detector sees new-low's 0/1 error (after the warm-up).
#   3. An alarm: the main model of the ending concept goes to the pool (a
#      frozen copy, only from before-mode), the ensembles are reassigned as
#      in the paper's Algorithm 2, and an after-drift episode starts. An
#      alarm during after-mode interrupts the open episode and keeps acc_ref.
#      With pool_rule "confirmed" the frozen copy waits outside the pool
#      until the exit (step 5).
#   4. At min_steps after the detection the drift is classified: "fast" if
#      old-low's accuracy dropped from acc_ref by more than tau, else "slow"
#      (also "slow" without an acc_ref). At the same step the pool entry
#      that scored best since the detection (ties: the most recent) is
#      recalled as a fifth voter, as a copy.
#   5. From min_steps on, an exit when new-low beats every other voter, or
#      old-high / the recalled model beats every other by more than their
#      stds (acc - std > acc + std), or, forced, at the kind's cap: the most
#      accurate voter wins (ties: VOTERS order; old-low can only win here,
#      likely after a false alarm). The winner becomes new-low; a recalled
#      winner also overwrites its pool entry. A frozen copy that waits for
#      the exit is dropped if old-low or the copy itself won (the old
#      concept goes on: probably a false alarm), else it enters the pool.
#   6. Learning: new-low with lambda_low and new-high with lambda_high;
#      after a drift old-low, old-high (now low diversity) and the recalled
#      model with lambda_low.
# Two choices beyond the paper, both because the watched model changes:
# every alarm resets the whole drift detector, and so does an exit whose
# winner isn't new-low. The detector is one of experiment 1's 7 methods
# (update(t, err) -> bool, reset()), built by the caller from the tuned
# params. It and the ensemble maker (make_ensemble(), an EnsembleFactory)
# are passed in, so the tests use fakes; the ground truth is never seen
# here.
# ===========================================================================
VOTERS = ("nl", "ol", "oh", "rc")
WINNER_ATTR = {"nl": "new_low", "ol": "old_low", "oh": "old_high",
               "rc": "recalled"}


class ExtendedDDD:
    def __init__(self, cfg: dict, make_ensemble, detector, *,
                 min_training_size: int = 0, listener=None):
        self.cfg = cfg
        self.make_ensemble = make_ensemble
        self.detector = detector
        self.min_training_size = min_training_size
        self.listener = listener

        self.mode = "before"
        self.new_low = make_ensemble()
        self.new_high = make_ensemble()
        self.old_low = None
        self.old_high = None
        self.recalled = None
        self.recalled_pool_id: int | None = None

        self.trackers = {v: PrequentialTracker() for v in VOTERS}
        self.pool_trackers: dict[int, PrequentialTracker] = {}
        self.main_window = SlidingAcc(cfg["ref_window"])

        self.acc_ref: float | None = None
        self.steps_since_drift = 0
        self.kind: str | None = None
        self.drop: float | None = None

        self.pool = ConceptPool(cfg["pool_size"], cfg["pool_rule"])
        self.cap = AdaptiveCap(cfg)

        self.episode: dict | None = None
        self.episodes: list[dict] = []
        self.last_weights: dict[str, float] = {}

    def _emit(self, event: dict) -> None:
        if self.listener is not None:
            self.listener(event)

    def active_voters(self) -> list[str]:
        if self.mode == "before":
            return ["nl"]
        return ["nl", "ol", "oh"] + (["rc"] if self.recalled is not None
                                     else [])

    def n_active_ensembles(self) -> int:
        if self.mode == "before":
            return 2
        return 4 + (self.recalled is not None)

    def _ensemble(self, voter: str):
        return getattr(self, WINNER_ATTR[voter])

    def vote_weights(self) -> dict[str, float]:
        voters = self.active_voters()
        raw = {v: self.trackers[v].acc for v in voters}
        raw["ol"] *= self.cfg["W"]
        s = sum(raw.values())
        if s == 0:
            return {v: 1.0 / len(voters) for v in voters}
        return {v: raw[v] / s for v in voters}

    @staticmethod
    def weighted_vote(preds: dict, weights: dict) -> int | None:
        scores: dict[int, float] = {}
        for v, p in preds.items():
            if p is not None:
                scores[p] = scores.get(p, 0.0) + weights[v]
        if not scores:
            return None
        best = max(scores.values())
        return min(label for label, s in scores.items() if s == best)

    def step(self, t: int, inst) -> dict:
        y = int(inst.y_index)

        preds = {v: self._ensemble(v).predict(inst)
                 for v in self.active_voters()}
        if self.mode == "before":
            system_pred = preds["nl"]
            self.last_weights = {"nl": 1.0}
        else:
            self.last_weights = self.vote_weights()
            system_pred = self.weighted_vote(preds, self.last_weights)
        scoring = (self.mode == "after"
                   and self.steps_since_drift < self.cfg["min_steps"]
                   and self.pool_trackers)
        pool_preds = ({e["id"]: e["ensemble"].predict(inst)
                       for e in self.pool.stored()
                       if e["id"] in self.pool_trackers}
                      if scoring else {})

        if self.mode == "before":
            self.main_window.update(preds["nl"] == y)
        else:
            for v, p in preds.items():
                self.trackers[v].update(p is not None and p == y)
            for pid, p in pool_preds.items():
                self.pool_trackers[pid].update(p is not None and p == y)

        detected = False
        exited = None
        if t >= self.min_training_size:
            err = int(preds["nl"] is None or preds["nl"] != y)
            detected = bool(self.detector.update(t, err))
        if detected:
            self._on_detection(t)
        elif self.mode == "after":
            self.steps_since_drift += 1
            if self.steps_since_drift >= self.cfg["min_steps"]:
                if self.steps_since_drift == self.cfg["min_steps"]:
                    self._classify()
                    self._recall(t)
                exited = self._check_exit(t)

        lo, hi = self.cfg["lambda_low"], self.cfg["lambda_high"]
        self.new_low.learn(inst, lo)
        self.new_high.learn(inst, hi)
        if self.mode == "after":
            self.old_low.learn(inst, lo)
            self.old_high.learn(inst, lo)
            if self.recalled is not None:
                self.recalled.learn(inst, lo)

        return {
            "pred": system_pred,
            "correct": system_pred is not None and system_pred == y,
            "detected": detected,
            "exited": exited,
        }

    def _on_detection(self, t: int) -> None:
        was = self.mode
        if self.episode is not None:
            self._close_episode(t, "interrupted", winner=None)

        pool_add_id = evicted = None
        if was == "before":
            pool_add_id, evicted = self.pool.add(self.new_low.frozen_copy(),
                                                 t)
            if pool_add_id is not None:
                self._emit({"type": "pool_add", "t": t, "id": pool_add_id,
                            "evicted": evicted})

        if was == "before" or (self.trackers["nl"].acc
                               > self.trackers["oh"].acc):
            self.old_low = self.new_low
        else:
            self.old_low = self.old_high
        self.old_high = self.new_high
        self.new_low = self.make_ensemble()
        self.new_high = self.make_ensemble()

        self.recalled = None
        self.recalled_pool_id = None

        if was == "before":
            self.acc_ref = self.main_window.acc

        for tr in self.trackers.values():
            tr.reset()
        self.pool_trackers = {pid: PrequentialTracker()
                              for pid in self.pool.ids()}
        self.steps_since_drift = 0
        self.kind = None
        self.drop = None
        self.detector.reset()
        self.mode = "after"

        self.episode = {
            "t_detect": t,
            "mode_at_detection": was,
            "pool_add_id": pool_add_id,
            "pool_evicted_id": evicted,
            "acc_ref": self.acc_ref,
            "kind": None,
            "drop": None,
            "recalled_pool_id": None,
            "recall_score": None,
        }
        self._emit({"type": "detection", "t": t, "mode_before": was})

    def _classify(self) -> None:
        if self.acc_ref is None:
            self.kind = "slow"
            self.drop = None
        else:
            self.drop = self.acc_ref - self.trackers["ol"].acc
            self.kind = "fast" if self.drop > self.cfg["tau"] else "slow"
        self.episode["kind"] = self.kind
        self.episode["drop"] = self.drop

    def _recall(self, t: int) -> None:
        candidates = [e for e in self.pool.stored()
                      if e["id"] in self.pool_trackers]
        if not candidates:
            return
        best = None
        for e in candidates:
            acc = self.pool_trackers[e["id"]].acc
            if best is None or acc >= best[1]:
                best = (e, acc)
        entry, acc = best
        self.recalled = entry["ensemble"].frozen_copy()
        self.recalled_pool_id = entry["id"]
        self.trackers["rc"] = self.pool_trackers[entry["id"]].copy()
        self.episode["recalled_pool_id"] = entry["id"]
        self.episode["recall_score"] = acc
        self._emit({"type": "recall", "t": t, "id": entry["id"]})

    def _dominates(self, v: str, others: list[str]) -> bool:
        a = self.trackers[v]
        return all(a.acc - a.std > self.trackers[x].acc + self.trackers[x].std
                   for x in others)

    def _check_exit(self, t: int) -> str | None:
        voters = self.active_voters()
        tr = self.trackers
        has_rc = "rc" in voters

        winner = exit_type = None
        nl = tr["nl"].acc
        if (nl > tr["ol"].acc and nl > tr["oh"].acc
                and (not has_rc or nl > tr["rc"].acc)):
            winner, exit_type = "nl", "natural_new_low"
        elif self._dominates("oh", [v for v in voters if v != "oh"]):
            winner, exit_type = "oh", "natural_old_high"
        elif has_rc and self._dominates("rc",
                                        [v for v in voters if v != "rc"]):
            winner, exit_type = "rc", "natural_recalled"
        elif (self.cfg.get("forced_exit", True)
              and self.steps_since_drift >= self.cap.get(self.kind)):
            best = max(tr[v].acc for v in voters)
            winner = next(v for v in voters if tr[v].acc == best)
            exit_type = "forced"
        if winner is None:
            return None

        cap_used = self.cap.get(self.kind)
        if exit_type == "forced":
            self.cap.on_forced_exit(self.kind)
        else:
            self.cap.on_natural_exit(self.kind, self.steps_since_drift)

        main = self._ensemble(winner)
        if winner == "rc":
            if self.pool.replace(self.recalled_pool_id,
                                 self.recalled.frozen_copy(), t):
                self._emit({"type": "pool_replace", "t": t,
                            "id": self.recalled_pool_id})
        if self.pool.pending is not None:
            keep = not (winner == "ol" or (
                winner == "rc"
                and self.recalled_pool_id == self.pool.pending["id"]))
            self.episode["pool_kept"] = keep
            self.episode["pool_evicted_id"] = self.pool.settle(keep)
        if winner != "nl":
            self.detector.reset()
        self.new_low = main

        self.episode["cap_used"] = cap_used
        self._close_episode(t, exit_type, winner)
        self.old_low = None
        self.old_high = None
        self.recalled = None
        self.recalled_pool_id = None
        for v in VOTERS:
            self.trackers[v].reset()
        self.pool_trackers = {}
        self.main_window.reset()
        self.mode = "before"
        self._emit({"type": "exit", "t": t, "exit_type": exit_type,
                    "winner": winner})
        return exit_type

    def _close_episode(self, t: int, exit_type: str, winner) -> None:
        ep = self.episode
        ep["t_exit"] = t
        ep["steps_after"] = self.steps_since_drift
        ep["exit_type"] = exit_type
        ep["winner"] = winner
        ep.setdefault("cap_used", None)
        ep["cap_fast_after"] = self.cap.get("fast")
        ep["cap_slow_after"] = self.cap.get("slow")
        self.episodes.append(ep)
        self.episode = None

    def finish(self, t_end: int) -> None:
        if self.episode is not None:
            self._close_episode(t_end, "unfinished", winner=None)
