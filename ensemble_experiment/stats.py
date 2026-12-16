from __future__ import annotations

import json
import math
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ensemble_experiment import config


# ===========================================================================
# Synthetic-stream statistics (ddd_stats) of one method, STATS["method"]
# (ens_raw_resetall), read from the run folders under RUNS_DIR only (no
# stream is re-run) and written to STATISTICS_DIR:
#   drifts.csv               one row per run x real drift
#   recovery.csv             per mode, medians over the detected real drifts
#   baseline.csv             the method vs ht_baseline: mean accuracy after
#                            the warm-up per mode x generator and over all
#                            generators, their difference, and on how many
#                            paired streams DDD is more accurate
#   accuracy_200_<MODE>.png  the median accuracy per 200-instance block
# Recovery uses only real drifts and the TP alarm that detected each one;
# false alarms never count. Per detected drift:
#   acc_before           accuracy over the stable period before the drift,
#                        from the previous drift's end (the first drift:
#                        the end of the warm-up) to the drift start
#   acc_drift_to_detect  accuracy from the drift start to its detection
#   rec_instances        instances after the detection until the accuracy
#                        counted from the detection first reaches
#                        STATS["recovery"]["level"] x acc_before, checked
#                        only after STATS["recovery"]["min_instances"];
#                        NaN = not before the next drift
# Plots: one dot per block of STATS["acc_block"] instances, the median over
# the runs of that block's accuracy. When every run of a mode has its
# drifts at the same positions (ABRUPT, GRADUAL) the x-axis is the whole
# stream and ht_baseline is a grey line. Otherwise (MIXED, RECURRING: the
# order of abrupt and gradual drifts differs per seed) the blocks are
# aligned on each drift start, from STATS["pre"] before to STATS["post"]
# after, with the median over drifts and one line for abrupt and one for
# gradual drifts (ht_baseline dashed).
# ===========================================================================
KEYS = ["generator", "mode", "seed", "method"]
DOTS = dict(marker="o", ms=3, lw=1.0)
TYPE_COLORS = {"ABRUPT": "C0", "GRADUAL": "C1"}
BASELINE_COLOR = "#898781"


def load_runs(runs_dir=None, method: str | None = None
              ) -> tuple[pd.DataFrame, list]:
    runs_dir = config.RUNS_DIR if runs_dir is None else runs_dir
    eps, metas = [], []
    if not runs_dir.exists():
        return pd.DataFrame(), []
    for d in sorted(runs_dir.iterdir()):
        meta_path = d / "meta.json"
        if not meta_path.exists():
            continue
        meta = json.loads(meta_path.read_text())
        if method is not None and meta["method"] != method:
            continue
        ep_path = d / "episodes.csv"
        ep = pd.read_csv(ep_path) if ep_path.exists() else pd.DataFrame()
        if len(ep):
            for k in KEYS:
                ep.insert(0, k, meta[k])
            eps.append(ep)
        metas.append((d, meta))
    episodes = pd.concat(eps, ignore_index=True) if eps else pd.DataFrame()
    return episodes, metas


def recovery_instances(correct, t_detect: int, stop: int, target: float,
                       min_instances: int) -> int | None:
    c = np.asarray(correct[t_detect + 1:stop], dtype=float)
    n = np.arange(1, len(c) + 1)
    acc = np.cumsum(c) / n
    hit = np.flatnonzero((acc >= target - 1e-12) & (n >= min_instances))
    return int(n[hit[0]]) if len(hit) else None


def drift_table(metas, episodes: pd.DataFrame, rec: dict | None = None,
                warmup: int | None = None) -> pd.DataFrame:
    rec = config.STATS["recovery"] if rec is None else rec
    warmup = config.MIN_TRAINING_SIZE if warmup is None else warmup
    tp = {}
    if not episodes.empty:
        e = episodes[episodes["label"] == "TP"]
        for r in e[KEYS + ["drift_idx", "t_detect"]].itertuples(index=False):
            tp[(r.generator, r.mode, r.seed, r.method,
                int(r.drift_idx))] = int(r.t_detect)
    rows = []
    for d, m in metas:
        c = np.load(d / "correct.npy").astype(float)
        key = tuple(m[k] for k in KEYS)
        truth = sorted(m["ground_truth"], key=lambda g: g["start"])
        nexts = [g["start"] for g in truth[1:]] + [len(c)]
        prev_end = warmup
        for k, (g, nxt) in enumerate(zip(truth, nexts)):
            s, e = g["start"], g["end"]
            td = tp.get((*key, k))
            before = float(c[prev_end:s].mean())
            n = (None if td is None else recovery_instances(
                c, td, nxt, rec["level"] * before, rec["min_instances"]))
            rows.append({
                **dict(zip(KEYS, key)), "drift": k, "type": g["type"],
                "recurring": g.get("recurring"), "start": s, "end": e,
                "next_start": nxt, "detected": td is not None,
                "t_detect": td, "delay": None if td is None else td - s,
                "acc_before": before,
                "acc_drift_to_detect": (np.nan if td is None
                                        else float(c[s:td + 1].mean())),
                "rec_instances": np.nan if n is None else n,
                "recovered": None if td is None else n is not None,
            })
            prev_end = e
    return pd.DataFrame(rows)


def mode_summary(drifts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode in config.MODES:
        x = drifts[drifts["mode"] == mode]
        if x.empty:
            continue
        det = x[x["detected"]]
        rec = det["rec_instances"]
        rows.append({
            "mode": mode,
            "drifts": len(x),
            "detected": len(det),
            "acc_before_median": det["acc_before"].median(),
            "acc_drift_to_detect_median": det["acc_drift_to_detect"].median(),
            "rec_instances_median": rec.median(),
            "recovered_pct": (100 * rec.notna().mean() if len(det)
                              else np.nan),
        })
    return pd.DataFrame(rows)


def baseline_table(ddd_metas, ht_metas) -> pd.DataFrame:
    def accs(metas):
        return {(m["generator"], m["mode"], m["seed"]): m["summary"]["acc"]
                for _, m in metas}

    ddd, ht = accs(ddd_metas), accs(ht_metas)
    pairs = pd.DataFrame([{"generator": g, "mode": mo, "seed": s,
                           "ddd": ddd[(g, mo, s)], "ht": ht[(g, mo, s)]}
                          for g, mo, s in sorted(ddd.keys() & ht.keys())])
    rows = []
    if pairs.empty:
        return pd.DataFrame()
    for mode in config.MODES:
        x = pairs[pairs["mode"] == mode]
        if x.empty:
            continue
        groups = [(g, x[x["generator"] == g]) for g in config.GENERATORS]
        for gen, y in groups + [("all", x)]:
            if y.empty:
                continue
            rows.append({
                "mode": mode, "generator": gen, "runs": len(y),
                "acc_ddd_mean": y["ddd"].mean(),
                "acc_ht_mean": y["ht"].mean(),
                "diff_mean": (y["ddd"] - y["ht"]).mean(),
                "ddd_wins": int((y["ddd"] > y["ht"]).sum()),
            })
    return pd.DataFrame(rows)


def block_acc(correct, block: int) -> np.ndarray:
    c = np.asarray(correct, dtype=float)
    n = len(c) // block
    return c[:n * block].reshape(n, block).mean(axis=1)


def _nanmedian(stack: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(stack, axis=0)


def median_blocks_aligned(runs, block: int, pre: int, post: int
                          ) -> tuple[np.ndarray, int]:
    segs = []
    for correct, starts in runs:
        for s in starts:
            if s - pre >= 0 and s + post <= len(correct):
                segs.append(block_acc(correct[s - pre:s + post], block))
    if not segs:
        return np.full((pre + post) // block, np.nan), 0
    return _nanmedian(np.stack(segs)), len(segs)


def plot_accuracy_200(metas, arrays, mode: str, method: str, out_dir,
                      baseline_metas=None) -> None:
    b = config.STATS["acc_block"]
    if not metas:
        return
    baseline_metas = baseline_metas or []
    base_name = config.BASELINES[0]
    fig, ax = plt.subplots(figsize=(11, 4))
    positions = {tuple((g["start"], g["end"]) for g in m["ground_truth"])
                 for _, m in metas}
    if len(positions) == 1:
        for g in metas[0][1]["ground_truth"]:
            if g["end"] > g["start"]:
                ax.axvspan(g["start"], g["end"], color="0.85", lw=0)
            else:
                ax.axvline(g["start"], color="0.5", lw=0.8, ls="--")
        lines = [(metas, f"{method} (DDD)", "C0")]
        if baseline_metas:
            lines.append((baseline_metas, f"{base_name} (one tree, no "
                                          f"detection)", BASELINE_COLOR))
        for ms, label, color in lines:
            runs = [arrays[d.name] for d, _ in ms]
            n = min(len(a) for a in runs)
            curve = _nanmedian(np.stack([block_acc(a[:n], b) for a in runs]))
            ax.plot(np.arange(len(curve)) * b + b / 2, curve, label=label,
                    color=color, **DOTS)
        if baseline_metas:
            ax.legend(fontsize=8, loc="lower right")
        ax.set(xlabel="instance (dashed = abrupt drift, grey = gradual "
                      "transition)",
               title=f"{method}, {mode}: median accuracy per {b} instances "
                     f"over {len(metas)} runs")
    else:
        pre, post = config.STATS["pre"], config.STATS["post"]
        x = np.arange(-pre, post, b) + b / 2
        widths = {g["end"] - g["start"] for _, m in metas
                  for g in m["ground_truth"]} - {0}
        if widths:
            ax.axvspan(0, max(widths), color="0.9", lw=0,
                       label="gradual transition")
        ax.axvline(0, color="0.5", lw=0.8, ls="--", label="drift start")
        lines = [(metas, "", "-")]
        if baseline_metas:
            lines = [(metas, f"{method}, ", "-"),
                     (baseline_metas, f"{base_name}, ", "--")]
        for ms, prefix, ls in lines:
            for typ in ["ABRUPT", "GRADUAL"]:
                curve, n = median_blocks_aligned(
                    [(arrays[d.name], [g["start"] for g in m["ground_truth"]
                                       if g["type"] == typ])
                     for d, m in ms], b, pre, post)
                if n:
                    ax.plot(x, curve, ls=ls, color=TYPE_COLORS[typ],
                            label=f"{prefix}{typ.lower()} drifts (n={n})",
                            **DOTS)
        ax.legend(fontsize=8, loc="lower right")
        ax.set(xlabel="instances since drift start",
               title=f"{method}, {mode}: median accuracy per {b} instances, "
                     f"aligned on each drift ({len(metas)} runs)")
    ax.set_ylabel("accuracy")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / f"accuracy_{b}_{mode}.png", dpi=130)
    plt.close(fig)


def ddd_stats(runs_dir=None, out_dir=None, method: str | None = None
              ) -> tuple[pd.DataFrame, pd.DataFrame]:
    out_dir = config.STATISTICS_DIR if out_dir is None else out_dir
    method = config.STATS["method"] if method is None else method
    episodes, metas = load_runs(runs_dir, method)
    if not metas:
        print(f"No finished runs of {method} found.")
        return pd.DataFrame(), pd.DataFrame()
    out_dir.mkdir(parents=True, exist_ok=True)

    drifts = drift_table(metas, episodes)
    drifts.to_csv(out_dir / "drifts.csv", index=False)
    summary = mode_summary(drifts)
    summary.to_csv(out_dir / "recovery.csv", index=False)

    _, base_metas = load_runs(runs_dir, config.BASELINES[0])
    baseline = baseline_table(metas, base_metas)
    if not baseline.empty:
        baseline.to_csv(out_dir / "baseline.csv", index=False)

    arrays = {d.name: np.load(d / "correct.npy")
              for d, _ in metas + base_metas}
    for mode in config.MODES:
        sel = [(d, m) for d, m in metas if m["mode"] == mode]
        base_sel = [(d, m) for d, m in base_metas if m["mode"] == mode]
        plot_accuracy_200(sel, arrays, mode, method, out_dir,
                          baseline_metas=base_sel)

    print(f"{method}: recovery after detected real drifts (medians)")
    print(summary.to_string(index=False, float_format="{:.3f}".format))
    if not baseline.empty:
        print(f"\n{method} vs {config.BASELINES[0]} (one tree, no "
              f"detection): mean accuracy after the warm-up")
        print(baseline.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nStatistics written to {out_dir}")
    return summary, baseline


# ===========================================================================
# Real-data statistics (real_stats), read from the run folders under
# REAL_RUNS_DIR only, of STATS["method"] (folders of other methods are
# ignored). Per dataset, under
# REAL_STATS_DIR/<dataset>/:
#   accuracy.csv            accuracy after the warm-up (acc) and over every
#                           instance (acc_all), and the number of detections
#   accuracy_over_time.png  accuracy per block of the dataset's acc_block
#                           instances, with the detections as ticks
# ===========================================================================
COLOR = "#2a78d6"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def load_real_runs(root=None) -> list[dict]:
    root = config.REAL_RUNS_DIR if root is None else Path(root)
    runs = []
    for d in sorted(root.glob("*")) if root.exists() else []:
        if not (d / "meta.json").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        if meta["method"] != config.STATS["method"]:
            continue
        alarms = (json.loads((d / "alarms.json").read_text())["alarms"]
                  if (d / "alarms.json").exists() else [])
        runs.append({"meta": meta, "correct": np.load(d / "correct.npy"),
                     "alarms": alarms})
    return runs


def accuracy_table(runs):
    df = pd.DataFrame([{"dataset": r["meta"]["dataset"],
                        "method": r["meta"]["method"],
                        "seed": r["meta"]["seed"],
                        "acc": r["meta"]["summary"]["acc"],
                        "acc_all": r["meta"]["summary"]["acc_all"],
                        "n_detections": r["meta"]["summary"]["n_detections"]}
                       for r in runs])
    return df.sort_values("dataset").reset_index(drop=True)


def plot_accuracy(run: dict, out, block: int) -> None:
    meta, alarms = run["meta"], run["alarms"]
    acc = block_acc(run["correct"], block)
    x = (np.arange(len(acc)) + 0.5) * block
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.plot(x, acc, color=COLOR, lw=1.8, ls="-",
            label=f"{meta['method']} (acc {meta['summary']['acc']:.3f})")
    if alarms:
        ax.plot(alarms, np.full(len(alarms), 0.0), "|", color=COLOR, ms=12,
                mew=1.2, transform=ax.get_xaxis_transform(),
                label=f"{meta['method']} detections ({len(alarms)})")
    ax.axvline(config.MIN_TRAINING_SIZE, color=MUTED, lw=0.8)
    ax.set_xlabel("instance", fontsize=9, color=MUTED)
    ax.set_ylabel(f"accuracy per {block} instances", fontsize=9, color=MUTED)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=9,
              frameon=False)
    fig.suptitle(f"{meta['dataset']}: prequential accuracy over time",
                 fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)


def real_stats(root=None, out_dir=None):
    out_dir = config.REAL_STATS_DIR if out_dir is None else Path(out_dir)
    runs = load_real_runs(root)
    if not runs:
        print("No finished real-data runs found.")
        return None
    table = accuracy_table(runs)
    for r in runs:
        dataset = r["meta"]["dataset"]
        d = out_dir / dataset
        d.mkdir(parents=True, exist_ok=True)
        table[table["dataset"] == dataset].to_csv(d / "accuracy.csv",
                                                  index=False)
        plot_accuracy(r, d / "accuracy_over_time.png",
                      config.REAL_DATASETS[dataset]["acc_block"])
    print(table.to_string(index=False, float_format="{:.4f}".format))
    print(f"\nStatistics written to {out_dir}")
    return table


# ===========================================================================
# Pool comparison (pool_stats): the versions of step `pool`, read from the
# run folders under POOL_RUNS_DIR only, written to STATISTICS_DIR/pool/:
#   drifts.csv        one row per version x run x real drift
#   versions.csv      per version x concept ("returning" = the drift leads to
#                     a concept seen before, "new" = it doesn't)
#   significance.csv  per pair of POOL_STATS["comparisons"] x concept, the
#                     difference in acc_after and its Wilcoxon test
# acc_after is the accuracy over the first POOL_STATS["after"] instances
# after the drift's end. Every drift counts, detected or not, and the window
# does not depend on the alarms, so the versions are compared on the same
# instances. It is first averaged per stream (the drifts of one stream are
# not independent); the tests pair the streams. "returning - new" tests
# whether the gain on returning concepts is bigger than on new ones.
# The other columns explain the result, over the detected drifts:
#   in_pool   a model of the drift's new concept was stored at the detection
#   recalled  that concept's model was the one recalled at the detection
#   won       it also won the after-drift mode the detection led to (through
#             interruptions, until the exit)
# models_kept is the number of frozen models that entered the pool per run.
# ===========================================================================
CONCEPTS = ("returning", "new")


def pool_drift_table(version: str, runs_dir, after: int) -> pd.DataFrame:
    _, metas = load_runs(runs_dir, config.STATS["method"])
    rows = []
    for d, m in metas:
        c = np.load(d / "correct.npy").astype(float)
        ep = pd.read_csv(d / "episodes.csv")
        kept = (ep["pool_kept"].eq(True).sum()
                if m["config"]["DDD"]["pool_rule"] == "confirmed"
                else ep["pool_add_id"].notna().sum())
        truth = sorted(m["ground_truth"], key=lambda g: g["start"])
        for k, g in enumerate(truth):
            row = {"version": version, **{key: m[key] for key in KEYS},
                   "drift": k, "type": g["type"],
                   "concept": "returning" if g["recurring"] else "new",
                   "acc_after": float(c[g["end"]:g["end"] + after].mean()),
                   "acc_run": m["summary"]["acc"], "models_kept": int(kept)}
            hit = ep.index[(ep["label"] == "TP") & (ep["drift_idx"] == k)]
            row["detected"] = len(hit) > 0
            if len(hit):
                phase = ep.loc[hit[0]:]
                last = phase[phase["exit_type"] != "interrupted"]
                first, target = phase.iloc[0], g["function_after"]
                row["in_pool"] = bool(first["in_pool"])
                row["recalled"] = bool(first["recalled_tag"] == target)
                row["won"] = bool(len(last)
                                  and last.iloc[0]["winner"] == "rc"
                                  and last.iloc[0]["recalled_tag"] == target)
            rows.append(row)
    return pd.DataFrame(rows)


def pool_version_table(drifts: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for version in config.POOL_VERSIONS:
        for concept in CONCEPTS:
            x = drifts[(drifts["version"] == version)
                       & (drifts["concept"] == concept)]
            if x.empty:
                continue
            det = x[x["detected"]]
            runs = x.groupby(["generator", "seed"])
            rows.append({
                "version": version, "concept": concept, "runs": len(runs),
                "drifts": len(x), "detected": len(det),
                "acc_after": runs["acc_after"].mean().mean(),
                "acc_run": runs["acc_run"].first().mean(),
                "models_kept": runs["models_kept"].first().mean(),
                **{f"{f}_pct": 100 * det[f].astype(float).mean()
                   for f in ("in_pool", "recalled", "won")},
            })
    return pd.DataFrame(rows)


def pool_significance(drifts: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import wilcoxon

    acc = drifts.pivot_table(index=["generator", "seed"],
                             columns=["version", "concept"],
                             values="acc_after")
    rows = []
    for a, b in config.POOL_STATS["comparisons"]:
        if not {a, b} <= set(drifts["version"]):
            continue
        diff = {c: (acc[a][c] - acc[b][c]).dropna() for c in CONCEPTS}
        diff["returning - new"] = (diff["returning"] - diff["new"]).dropna()
        for concept, x in diff.items():
            p = (wilcoxon(x).pvalue if len(x) and (x != 0).any()
                 else math.nan)
            rows.append({"comparison": f"{a}_vs_{b}", "concept": concept,
                         "runs": len(x), "mean_diff": x.mean(),
                         "median_diff": x.median(),
                         "better": int((x > 0).sum()),
                         "worse": int((x < 0).sum()), "p_value": p})
    return pd.DataFrame(rows)


def pool_stats(root=None, out_dir=None):
    root = config.POOL_RUNS_DIR if root is None else Path(root)
    out_dir = (config.STATISTICS_DIR / "pool" if out_dir is None
               else Path(out_dir))
    tables = [pool_drift_table(v, root / v, config.POOL_STATS["after"])
              for v in config.POOL_VERSIONS]
    drifts = pd.concat([t for t in tables if not t.empty] or tables)
    if drifts.empty:
        print("No finished pool runs found.")
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    versions, tests = pool_version_table(drifts), pool_significance(drifts)
    drifts.to_csv(out_dir / "drifts.csv", index=False)
    versions.to_csv(out_dir / "versions.csv", index=False)
    tests.to_csv(out_dir / "significance.csv", index=False)
    print(f"Pool versions: accuracy over the {config.POOL_STATS['after']} "
          f"instances after each drift")
    print(versions.to_string(index=False, float_format="{:.3f}".format))
    print()
    print(tests.to_string(index=False, float_format="{:.4f}".format))
    print(f"\nStatistics written to {out_dir}")
    return versions, tests


# ===========================================================================
# ddd-stats: the statistics of the synthetic runs, then of the pool
# comparison, then of the real-data runs. A part is skipped if it has no
# finished runs yet.
# ===========================================================================
def stats() -> None:
    ddd_stats()
    print()
    pool_stats()
    print()
    real_stats()
