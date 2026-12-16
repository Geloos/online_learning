"""Run both experiments end to end, or one step of them.

    python main.py [--workers N] [--only EXPERIMENT] [--dry-run]
    python main.py STEP [--workers N] [step options]

Steps, in the order of a full run:

  drift_experiment (experiment 1)
    cache      cache the HT errors of the 102 tuning streams
    tune       tuning: every grid config of the 7 detectors on the tuning
               streams
    select     tuning: the best config per detector x mode and the
               clusters (the best 2 of the 7 per mode), both by TF2
    test       cache the 153 ABRUPT / GRADUAL / MIXED test streams and run
               the 7 methods on them
    stats      statistics -> statistics/drift_experiment/
  ensemble_experiment (experiment 2)
    ddd        extended DDD on the synthetic streams, plus the single-tree
               baseline (ht_baseline)
    pool       compare DDD without a concept pool, with it, and with the
               "confirmed" pool rule, on RECURRING streams
    real       DDD on the 11 real datasets in data/ (4 from OpenML, 7 from
               the USP Data Stream Repository)
    ddd-stats  statistics of the synthetic, the pool and the real runs ->
               statistics/ensemble_experiment/

A full run starts each step as its own process and stops at the first
failure. Every step is resumable: finished work is skipped. Steps start
right away (no time estimate, no confirmation).
"""

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPERIMENTS = ("drift_experiment", "ensemble_experiment")


# ===========================================================================
# Experiment 1: drift_experiment
# ===========================================================================
def step_cache(args) -> None:
    from drift_experiment import pipeline

    pipeline.cache(args.workers)


def step_tune(args) -> None:
    from drift_experiment import pipeline

    pipeline.tune(args.workers, args.limit)


def step_select(args) -> None:
    from drift_experiment import pipeline

    pipeline.select()


def step_test(args) -> None:
    from drift_experiment import pipeline

    pipeline.test(args.workers, args.methods)


def step_stats(args) -> None:
    from drift_experiment import stats

    stats.stats()


# ===========================================================================
# Experiment 2: ensemble_experiment
# ===========================================================================
def step_ddd(args) -> None:
    from ensemble_experiment import pipeline

    pipeline.ddd(args.workers, args.generators, args.modes, args.seeds,
                 args.methods)


def step_pool(args) -> None:
    from ensemble_experiment import pipeline

    pipeline.pool(args.workers)


def step_real(args) -> None:
    from ensemble_experiment import pipeline

    pipeline.real(args.workers, args.datasets)


def step_ddd_stats(args) -> None:
    from ensemble_experiment import stats

    stats.stats()


# ===========================================================================
# Command line
# ===========================================================================
# name -> (function, experiment (None = not in the full run), description)
STEPS = {
    "cache": (step_cache, "drift_experiment",
              "cache the HT errors of the tuning streams"),
    "tune": (step_tune, "drift_experiment",
             "tuning: every grid config of the 7 detectors"),
    "select": (step_select, "drift_experiment",
               "tuning: best config per detector x mode, and the clusters"),
    "test": (step_test, "drift_experiment",
             "run the 7 methods on the test streams"),
    "stats": (step_stats, "drift_experiment", "statistics of experiment 1"),
    "ddd": (step_ddd, "ensemble_experiment",
            "run extended DDD on the synthetic streams"),
    "pool": (step_pool, "ensemble_experiment",
             "compare the concept pool's versions on RECURRING streams"),
    "real": (step_real, "ensemble_experiment",
             "run extended DDD on the real datasets"),
    "ddd-stats": (step_ddd_stats, "ensemble_experiment",
                  "statistics of the synthetic, pool and real DDD runs"),
}


def build_parser() -> argparse.ArgumentParser:
    from ensemble_experiment import config as c2

    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Run `python main.py STEP -h` for a step's options.")
    ap.add_argument("--workers", type=int, default=6,
                    help="parallel worker processes, one JVM each "
                         "(default 6)")
    ap.add_argument("--only", choices=EXPERIMENTS,
                    help="full run: only one of the two experiments")
    ap.add_argument("--dry-run", action="store_true",
                    help="full run: print the steps without running them")

    # Step parsers repeat --workers; SUPPRESS keeps the top-level value when
    # a step does not give it.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--workers", type=int, default=argparse.SUPPRESS,
                        help="parallel worker processes (default 6)")
    sub = ap.add_subparsers(dest="step", metavar="STEP")
    p = {name: sub.add_parser(name, parents=[common], help=desc,
                              description=desc)
         for name, (_, _, desc) in STEPS.items()}
    p["tune"].add_argument("--limit", type=int, default=None,
                           help="only the first N configs (smoke testing)")
    p["test"].add_argument("--methods", nargs="+",
                           help="default: the 7 of the tuned roster")
    p["ddd"].add_argument("--generators", nargs="+", choices=c2.GENERATORS)
    p["ddd"].add_argument("--modes", nargs="+", choices=c2.MODES)
    p["ddd"].add_argument("--seeds", nargs="+", type=int)
    p["ddd"].add_argument("--methods", nargs="+",
                          help="default: the 7 of the tuned roster and "
                               "the single-tree baseline ht_baseline")
    p["real"].add_argument("--datasets", nargs="+",
                           choices=list(c2.REAL_DATASETS))
    return ap


def full_run(args) -> None:
    plan = [name for name, (_, exp, _) in STEPS.items()
            if exp is not None and (args.only is None or exp == args.only)]
    for i, name in enumerate(plan, 1):
        _, exp, desc = STEPS[name]
        extra = ["--workers", str(args.workers)]
        print(f"\n=== [{i}/{len(plan)}] {exp}: {desc} "
              f"(python main.py {' '.join([name, *extra])})", flush=True)
        if args.dry_run:
            continue
        subprocess.run([sys.executable, str(ROOT / "main.py"), name, *extra],
                       check=True, cwd=ROOT)
    print("" if args.dry_run else "\nDone.")


def main() -> None:
    sys.path.insert(0, str(ROOT))
    args = build_parser().parse_args()
    if args.step is None:
        full_run(args)
    else:
        STEPS[args.step][0](args)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nStep failed (exit code {e.returncode}): "
                 f"{' '.join(map(str, e.cmd))}")
