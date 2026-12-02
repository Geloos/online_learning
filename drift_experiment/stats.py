from __future__ import annotations

import json
import math
from bisect import bisect_right
from dataclasses import dataclass

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from drift_experiment import config


# ===========================================================================
# Scoring, shared by tune, stats and DDD. Drift k's window is [start_k,
# end_k + max_delay], and windows must not overlap (asserted). The first
# alarm in a drift's window is its one TP, with delay = alarm - start_k.
# Further alarms in that window count as nothing, neither TP nor FP, and are
# only counted as n_dup (user's rule, 2026-12-01). Alarms outside every
# window are FP, and drifts with no alarm in their window are FN.
# TF2 (timely F2) is the one detection score: NDT_k = (t_detect - start_k) /
# (end_k - start_k + max_delay) is in [0, 1], the timely recall R_t =
# sum(1 - NDT_k) / n_drifts = recall x (1 - mean NDT), and TF2 = F2(P, R_t)
# = 5 P R_t / (4 P + R_t): recall counts twice as much as precision, and
# precision still stops a detector that fires all the time. far = false
# alarms per 1000 instances after the warm-up.
# ===========================================================================
@dataclass
class MatchResult:
    tp: int
    fp: int
    fn: int
    delays: list[int]
    matched: list[int | None]
    duplicate_alarms: list[int]


def match_alarms(alarms: list[int], ground_truth: list[dict],
                 max_delay: int) -> MatchResult:
    truth = sorted(ground_truth, key=lambda d: d["start"])
    starts = [d["start"] for d in truth]
    ends = [d["end"] + max_delay for d in truth]
    for i in range(len(truth) - 1):
        assert ends[i] < starts[i + 1], (
            f"overlapping drift windows: [{starts[i]}, {ends[i]}] and "
            f"[{starts[i + 1]}, {ends[i + 1]}] — not supported")
    matched: list[int | None] = [None] * len(truth)
    fp = 0
    duplicates = []
    for a in sorted(alarms):
        k = bisect_right(starts, a) - 1
        if k >= 0 and a <= ends[k]:
            if matched[k] is None:
                matched[k] = a
            else:
                duplicates.append(a)
        else:
            fp += 1
    tp = sum(m is not None for m in matched)
    delays = [m - d["start"] for m, d in zip(matched, truth) if m is not None]
    return MatchResult(tp=tp, fp=fp, fn=len(truth) - tp, delays=delays,
                       matched=matched, duplicate_alarms=duplicates)


def _scores(m: MatchResult, ground_truth: list[dict],
            max_delay: int) -> dict:
    truth = sorted(ground_truth, key=lambda d: d["start"])
    ndt = []
    for a, d in zip(m.matched, truth):
        if a is not None:
            window = d["end"] - d["start"] + max_delay
            ndt.append((a - d["start"]) / window if window > 0 else 0.0)
    n_drifts = m.tp + m.fn
    precision = m.tp / (m.tp + m.fp) if (m.tp + m.fp) else 0.0
    recall = m.tp / n_drifts if n_drifts else 0.0
    timely_recall = (sum(1.0 - v for v in ndt) / n_drifts
                     if n_drifts else 0.0)
    denom = 4 * precision + timely_recall
    return {
        "precision": precision,
        "recall": recall,
        "ndt": float(sum(ndt) / len(ndt)) if ndt else math.nan,
        "tf2": 5 * precision * timely_recall / denom if denom else 0.0,
    }


def compute_metrics(alarms: list[int], ground_truth: list[dict],
                    max_delay: int, n_instances: int,
                    min_training_size: int) -> dict:
    m = match_alarms(alarms, ground_truth, max_delay)
    monitored_k = (n_instances - min_training_size) / 1000.0
    return {
        "tp": m.tp,
        "fp": m.fp,
        "fn": m.fn,
        **_scores(m, ground_truth, max_delay),
        "mean_delay": (float(sum(m.delays) / len(m.delays)) if m.delays
                       else math.nan),
        "far": m.fp / monitored_k if monitored_k > 0 else math.nan,
        "n_dup": len(m.duplicate_alarms),
    }


# ===========================================================================
# stats: reads only the finished run folders under test/ (never the
# streams), skipping runs made with params other than selected_params.json
# as stale, and writes these tables to statistics/drift_experiment/:
#   runs.csv / delays.csv   one row per run / per detected drift
#   metrics.csv             per method x mode: summed TP, FP, FN and n_dup;
#                           mean and std over the runs of precision, recall,
#                           TF2, NDT and far; median delay over the detected
#                           drifts
#   significance.csv        Wilcoxon on TF2: each ensemble vs each single,
#                           each cluster ensemble vs the other ensembles
#   per_type_mixed.csv      recall and delay on MIXED's abrupt vs gradual
#                           drifts
#   runtime.csv             run time per method
# then draws the plots of the block below. Scores use the mean and delays
# the median: a method x mode is 3 generators x 17 seeds, so a median would
# hide a failure on a whole generator, while delays are skewed.
# ===========================================================================
KEYS = ["generator", "mode", "seed", "method"]
METRICS = ["precision", "recall", "tf2"]


def load_runs(test_dir=None, selected_params: dict | None = None
              ) -> list[dict]:
    test_dir = config.TEST_DIR if test_dir is None else test_dir
    runs = []
    if not test_dir.exists():
        return runs
    for meta_path in sorted(test_dir.glob("*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if (selected_params is not None
                and meta.get("selected_params") != selected_params):
            continue
        folder = meta_path.parent
        alarms = json.loads((folder / "alarms.json").read_text())["alarms"]
        runs.append({"dir": folder, "meta": meta, "alarms": alarms})
    return runs


def roster(methods) -> list[str]:
    def index(seq, x):
        return list(seq).index(x) if x in seq else len(seq)

    def key(m):
        if m in config.ENSEMBLE_METHODS:
            return (1, config.ENSEMBLE_METHODS.index(m), 0, m)
        det, _, cluster = m.removeprefix("single_").rpartition("_")
        return (0, index(config.TUNING_MODES, cluster),
                index(config.TUNING_GRIDS, det), m)
    return sorted(set(methods), key=key)


def _groups(methods) -> dict[str, list[str]]:
    r = roster(methods)
    return {"singles": [m for m in r if m.startswith("single_")],
            "ensembles": [m for m in r if not m.startswith("single_")]}


def _keys(run: dict) -> dict:
    return {k: run["meta"][k] for k in KEYS}


def _ordered(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    df = df.copy()
    df["mode"] = pd.Categorical(df["mode"], categories=config.MODES,
                                ordered=True)
    df["method"] = pd.Categorical(df["method"],
                                  categories=roster(df["method"]),
                                  ordered=True)
    df = df.sort_values(by, kind="stable").reset_index(drop=True)
    df["mode"] = df["mode"].astype(str)
    df["method"] = df["method"].astype(str)
    return df


def run_table(runs) -> pd.DataFrame:
    rows = [{**_keys(r), **compute_metrics(
                r["alarms"], r["meta"]["ground_truth"], config.MAX_DELAY,
                r["meta"]["length"], r["meta"]["config"]["MIN_TRAINING_SIZE"])}
            for r in runs]
    return _ordered(pd.DataFrame(rows), ["mode", "method", "generator",
                                         "seed"])


def delay_table(runs) -> pd.DataFrame:
    rows = []
    for r in runs:
        truth = sorted(r["meta"]["ground_truth"], key=lambda d: d["start"])
        matched = match_alarms(r["alarms"], truth, config.MAX_DELAY).matched
        for k, (d, a) in enumerate(zip(truth, matched)):
            if a is None:
                continue
            window = d["end"] - d["start"] + config.MAX_DELAY
            rows.append({**_keys(r), "drift": k, "type": d["type"],
                         "start": d["start"], "end": d["end"],
                         "t_detect": a, "delay": a - d["start"],
                         "ndt": (a - d["start"]) / window})
    cols = KEYS + ["drift", "type", "start", "end", "t_detect", "delay",
                   "ndt"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return _ordered(pd.DataFrame(rows, columns=cols),
                    ["mode", "method", "generator", "seed", "drift"])


def method_summary(run_df: pd.DataFrame, delay_df: pd.DataFrame
                   ) -> pd.DataFrame:
    rows = []
    for mode in config.MODES:
        for method in roster(run_df["method"]):
            x = run_df[(run_df["mode"] == mode) & (run_df["method"] == method)]
            if x.empty:
                continue
            d = delay_df[(delay_df["mode"] == mode)
                         & (delay_df["method"] == method)]
            row = {"mode": mode, "method": method, "n_runs": len(x),
                   "tp": int(x["tp"].sum()), "fp": int(x["fp"].sum()),
                   "fn": int(x["fn"].sum()), "n_dup": int(x["n_dup"].sum())}
            for k in METRICS + ["ndt", "far"]:
                row[f"{k}_mean"] = x[k].mean()
                row[f"{k}_std"] = x[k].std(ddof=1) if len(x) > 1 else 0.0
            row["n_detected"] = len(d)
            row["delay_median"] = d["delay"].median() if len(d) else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def significance(run_df: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import wilcoxon

    groups = _groups(run_df["method"])
    singles, ensembles = groups["singles"], groups["ensembles"]
    comparisons = [(e, s) for e in ensembles for s in singles]
    for a in [m for m in ("ens_cluster_vote", "ens_cluster_sens")
              if m in ensembles]:
        for b in ensembles:
            if b != a and (b, a) not in comparisons:
                comparisons.append((a, b))
    rows = []
    for mode in config.MODES:
        sub = run_df[run_df["mode"] == mode]
        if sub.empty:
            continue
        pivot = sub.pivot_table(index=["generator", "seed"],
                                columns="method", values="tf2")
        for a, b in comparisons:
            if a not in pivot or b not in pivot:
                continue
            paired = pivot[[a, b]].dropna()
            x, y = paired[a], paired[b]
            try:
                stat, p = wilcoxon(x, y)
            except ValueError:
                stat, p = math.nan, math.nan
            rows.append({"mode": mode, "comparison": f"{a}_vs_{b}",
                         "n_pairs": len(paired),
                         "mean_tf2_a": float(x.mean()),
                         "mean_tf2_b": float(y.mean()),
                         "mean_diff": float((x - y).mean()),
                         "wilcoxon_stat": stat, "p_value": p})
    return pd.DataFrame(rows)


def per_type_mixed(runs) -> pd.DataFrame:
    rows = []
    for r in runs:
        if r["meta"]["mode"] != "MIXED":
            continue
        truth = sorted(r["meta"]["ground_truth"], key=lambda d: d["start"])
        matched = match_alarms(r["alarms"], truth, config.MAX_DELAY).matched
        for dtype in ("ABRUPT", "GRADUAL"):
            idx = [k for k, d in enumerate(truth) if d["type"] == dtype]
            if not idx:
                continue
            delays = [matched[k] - truth[k]["start"] for k in idx
                      if matched[k] is not None]
            rows.append({**_keys(r), "drift_type": dtype,
                         "recall": len(delays) / len(idx),
                         "mean_delay": (float(sum(delays) / len(delays))
                                        if delays else math.nan)})
    if not rows:
        return pd.DataFrame()
    out = (pd.DataFrame(rows)
           .groupby(["mode", "method", "drift_type"], observed=True)
           .agg(n_runs=("recall", "size"), recall=("recall", "mean"),
                mean_delay=("mean_delay", "mean")).reset_index())
    return _ordered(out, ["mode", "drift_type", "method"])


def runtime(runs) -> pd.DataFrame:
    df = pd.DataFrame([{"method": r["meta"]["method"],
                        "runtime_s": r["meta"]["runtime_s"]} for r in runs])
    out = (df.groupby("method")
           .agg(n_runs=("runtime_s", "size"),
                mean_runtime_s=("runtime_s", "mean"),
                total_runtime_s=("runtime_s", "sum")).reset_index())
    order = roster(out["method"])
    return (out.sort_values("method", key=lambda s: s.map(order.index))
            .reset_index(drop=True))


def stats(test_dir=None, out_dir=None) -> pd.DataFrame:
    test_dir = config.TEST_DIR if test_dir is None else test_dir
    out_dir = config.STATISTICS_DIR if out_dir is None else out_dir
    print(f"Statistics of the runs under {test_dir} ...")
    selected = (json.loads(config.SELECTED_PARAMS.read_text())
                if config.SELECTED_PARAMS.exists() else None)
    runs = load_runs(test_dir, selected)
    if not runs:
        print("No finished test runs found.")
        return pd.DataFrame()
    out_dir.mkdir(parents=True, exist_ok=True)

    run_df = run_table(runs)
    delay_df = delay_table(runs)
    summary = method_summary(run_df, delay_df)
    for name, df in [("runs", run_df), ("delays", delay_df),
                     ("metrics", summary),
                     ("significance", significance(run_df)),
                     ("per_type_mixed", per_type_mixed(runs)),
                     ("runtime", runtime(runs))]:
        df.to_csv(out_dir / f"{name}.csv", index=False)
    plot_bars(summary, out_dir)

    print(f"\nPer method x mode (max delay {config.MAX_DELAY}): mean and std "
          f"of precision / recall / TF2 / NDT over runs; delay = median over "
          f"detected drifts")
    print(summary.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nStatistics written to {out_dir}")
    return summary


# ===========================================================================
# Plots, drawn by stats() into statistics/drift_experiment/:
#   <MODE>/singles.png and <MODE>/ensembles.png: bar charts of metrics.csv,
#     mean precision, recall and TF2 (+- std) on top, median delay below
# ===========================================================================
METRIC_COLORS = {"precision": "#2a78d6", "recall": "#eb6834",
                 "tf2": "#1baf7a", "delay": "#6250d6"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"


def _style(ax) -> None:
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c3c2b7")
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_bars(summary: pd.DataFrame, out_dir) -> None:
    w = 0.22
    for mode in config.MODES:
        sub = summary[summary["mode"] == mode]
        if sub.empty:
            continue
        peak = sub["delay_median"].max()
        delay_top = 1.2 * (100.0 if np.isnan(peak)
                           else max(100.0, np.ceil(peak / 100) * 100))
        (out_dir / mode).mkdir(parents=True, exist_ok=True)
        for group, methods in _groups(summary["method"]).items():
            rows = sub[sub["method"].isin(methods)]
            if rows.empty:
                continue
            x = np.arange(len(rows))
            fig, (top, bot) = plt.subplots(
                2, 1, figsize=(10, 7), sharex=True,
                gridspec_kw={"height_ratios": [2.2, 1]})
            for i, metric in enumerate(METRICS):
                v = rows[f"{metric}_mean"].to_numpy(dtype=float)
                s = np.nan_to_num(rows[f"{metric}_std"].to_numpy(dtype=float))
                lo, hi = np.minimum(s, v), np.minimum(s, 1.0 - v)
                pos = x + (i - 1) * w
                top.bar(pos, v, w, color=METRIC_COLORS[metric],
                        edgecolor="white", lw=1.5,
                        label="TF2" if metric == "tf2" else metric)
                top.errorbar(pos, v, yerr=[lo, hi], fmt="none", ecolor=MUTED,
                             elinewidth=1, capsize=3)
                for p, val, h in zip(pos, v, hi):
                    if not np.isnan(val):
                        top.text(p, val + h + 0.015, f"{val:.2f}",
                                 ha="center", va="bottom", fontsize=7.5,
                                 color=MUTED)
            top.set_ylim(0, 1.12)
            top.set_yticks(np.linspace(0, 1, 6))
            top.set_ylabel("mean over runs (± std)", fontsize=9, color=MUTED)
            top.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0),
                       fontsize=9, frameon=False)
            _style(top)

            d = rows["delay_median"].to_numpy(dtype=float)
            bot.bar(x, np.nan_to_num(d), w, color=METRIC_COLORS["delay"],
                    edgecolor="white", lw=1.5)
            for p, val in zip(x, d):
                txt = "no detections" if np.isnan(val) else f"{val:.0f}"
                bot.text(p, (0 if np.isnan(val) else val) + delay_top * 0.03,
                         txt, ha="center", va="bottom", fontsize=7.5,
                         color=MUTED)
            bot.set_ylim(0, delay_top)
            bot.set_ylabel("median delay\n(instances after\nthe drift start)",
                           fontsize=9, color=MUTED)
            _style(bot)
            for ax in (top, bot):
                ax.xaxis.grid(False)
                ax.tick_params(axis="x", length=0)
            bot.set_xticks(x)
            bot.set_xticklabels([m.removeprefix("single_")
                                 for m in rows["method"]],
                                fontsize=10, color=INK)

            kind = "single members" if group == "singles" else "ensembles"
            n = int(rows["n_runs"].max())
            fig.suptitle(f"{mode}: {kind} ({n} runs per method, "
                         f"max delay {config.MAX_DELAY})",
                         fontsize=12, color=INK)
            fig.tight_layout()
            fig.savefig(out_dir / mode / f"{group}.png", dpi=130)
            plt.close(fig)
