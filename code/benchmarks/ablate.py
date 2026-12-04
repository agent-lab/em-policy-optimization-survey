"""
Generate mechanism-ablation jobs files for MPO and V-MPO: one change at a time from each
algorithm's defaults (the `base` variant), at the default budgets, plus CleanRL's PPO as a baseline.
Writes one jobs file per (algorithm, env), jobs/<name>-<algo>-<env>[-<part>].txt, in suite.py's
format, so run_local.sh / run_one.sh run them and every seed of a variant runs on the same machine.

  python ablate.py --list
  python ablate.py                                  # jobs/ablate-{mpo,vmpo,ppo}-<env>.txt, all three envs
  python ablate.py --algos vmpo --mechs topk,anchor # a subset (base is always included)
  python ablate.py --seeds 1,2,3,4,5 --part p2 --skip-existing   # only runs no jobs file lists yet

--part writes a new file instead of overwriting one that a queued Slurm array may still be reading
(each task reads its line when it starts), and --skip-existing drops the runs already listed in
jobs/<name>-<algo>-<env>*.txt.

W&B (project em-ablate): runs are named <name>__<algo>__<env>__<variant>__s<seed> and grouped by
everything but the seed. job_type is the mechanism; tags are the algo, the env and the mechanism(s).
`base` carries every mechanism's tag, so filtering on one tag shows that sweep with its baseline.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import statistics

from suite import HERE, SETTINGS, env_tag

ENVS = ("Humanoid-v4", "HalfCheetah-v4", "Walker2d-v4")
ETAS = ("0.1", "0.3", "1", "3")   # fixed-temperature sweep


def fixed_eta_vmpo(eta: str) -> str:
    return f"--eta-lr 0 --init-eta {eta}"


# algo -> [(variant, mechanisms, extra args)]; `base` gets every mechanism of its algo. Extra args
# given as {env: args} make an env-specific variant, generated only for the envs listed.
ABLATIONS = {
    "vmpo": [
        ("base", None, ""),
        # temperature: KL budget of the eta dual (base eps_eta 0.05, one SGD step on eta per batch)...
        ("eps-0.01", ("temperature",), "--eps-eta 0.01"),
        ("eps-0.1", ("temperature",), "--eps-eta 0.1"),
        ("eps-0.5", ("temperature",), "--eps-eta 0.5"),
        # ...the same budgets with the dual solved exactly on every batch...
        ("exact-0.01", ("temperature",), "--eta-solve exact --eps-eta 0.01"),
        ("exact-0.05", ("temperature",), "--eta-solve exact"),
        ("exact-0.1", ("temperature",), "--eta-solve exact --eps-eta 0.1"),
        ("exact-0.5", ("temperature",), "--eta-solve exact --eps-eta 0.5"),
        # ...and eta held fixed, on raw advantages and on advantages z-scored over the batch
        *[(f"eta-{e}", ("temperature", "advstd"), fixed_eta_vmpo(e)) for e in ETAS],
        ("std", ("advstd",), "--adv-norm batch"),
        *[(f"std-eta-{e}", ("advstd", "temperature"), "--adv-norm batch " + fixed_eta_vmpo(e)) for e in ETAS],
        # GAE lambda (base 0.92)
        ("gae-0", ("gae",), "--gae-lambda 0"),
        ("gae-0.5", ("gae",), "--gae-lambda 0.5"),
        ("gae-1", ("gae",), "--gae-lambda 1"),
        # top-k fraction of the batch's advantages (base 0.5)
        ("topk-0.25", ("topk",), "--top-k-fraction 0.25"),
        ("topk-0.75", ("topk",), "--top-k-fraction 0.75"),
        ("topk-1", ("topk",), "--top-k-fraction 1"),
        # anchor: pi_old sync period, in batches of 8 gradient updates (base 5)
        ("sync-1", ("anchor",), "--target-update-period 1"),
        ("sync-3", ("anchor",), "--target-update-period 3"),
        ("sync-10", ("anchor",), "--target-update-period 10"),
        ("sync-30", ("anchor",), "--target-update-period 30"),
    ],
    "mpo": [
        ("base", None, ""),
        # temperature: KL budget of the eta dual (base dual_epsilon 0.1), and eta held fixed
        ("eps-0.01", ("temperature",), "--dual-epsilon 0.01"),
        ("eps-0.05", ("temperature",), "--dual-epsilon 0.05"),
        ("eps-0.5", ("temperature",), "--dual-epsilon 0.5"),
        ("eta-1", ("temperature", "advstd"), "--fixed-temperature 1"),
        # eta fixed where the base run's dual settles (per env): the dual without the adaptation
        ("eta-match", ("temperature",), {"HalfCheetah-v4": "--fixed-temperature 3.7"}),
        # advantage standardization: z-score Q over each state's M samples, learned and fixed eta
        ("std", ("advstd",), "--adv-norm group"),
        ("std-eta-1", ("advstd", "temperature"), "--adv-norm group --fixed-temperature 1"),
        # top-k fraction of each state's M samples (base 1 = all)
        ("topk-0.25", ("topk",), "--top-k-fraction 0.25"),
        ("topk-0.5", ("topk",), "--top-k-fraction 0.5"),
        # anchor: policy + critic target sync period, in gradient updates (base 200)
        ("sync-1", ("anchor",), "--target-update-period 1"),
        ("sync-5", ("anchor",), "--target-update-period 5"),
        ("sync-10", ("anchor",), "--target-update-period 10"),
        ("sync-20", ("anchor",), "--target-update-period 20"),
        ("sync-30", ("anchor",), "--target-update-period 30"),
        # why sync 5-20 collapses: the policy anchor alone, the critic target alone, no policy momentum
        ("sync-10-anchor", ("anchor",), {"HalfCheetah-v4": "--target-update-period 10 --critic-target-update-period 200"}),
        ("sync-10-critic", ("anchor",), {"HalfCheetah-v4": "--target-update-period 200 --critic-target-update-period 10"}),
        ("sync-10-nomom", ("anchor",), {"HalfCheetah-v4": "--target-update-period 10 --policy-adam-beta1 0"}),
    ],
    # CleanRL's ppo_continuous_action.py (ppo.py) as it is, at its own 1M budget and at V-MPO's 20M
    "ppo": [
        ("1m", ("baseline",), ""),
        ("20m", ("baseline",), ""),
    ],
}
PPO_STEPS = {"1m": 1_000_000, "20m": 20_000_000}


def mechanisms(algo: str) -> list:
    seen = []
    for _, mechs, _ in ABLATIONS[algo]:
        seen += [m for m in mechs or () if m not in seen]
    return seen


ETA_LINE = re.compile(r"^step=\s*(\d+)\s.*?\beta=([0-9.]+)", re.M)


def plateau_eta(pattern: str) -> float:
    """Where the base runs' dual settles: the median eta over the last 40% of each run, then the
    median across runs."""
    per_run = []
    for path in sorted(glob.glob(pattern)):
        with open(path, errors="replace") as f:
            points = [(int(s), float(e)) for s, e in ETA_LINE.findall(f.read())]
        if points:
            last = points[-1][0]
            per_run.append(statistics.median(e for s, e in points if s >= 0.6 * last))
    if not per_run:
        raise SystemExit(f"no eta in logs matching {pattern}")
    return statistics.median(per_run)


def listed_runs(pattern: str, exclude: str) -> set:
    """run_ids in the jobs files matching `pattern`, other than `exclude`."""
    runs = set()
    for path in glob.glob(pattern):
        if os.path.abspath(path) != os.path.abspath(exclude):
            with open(path) as f:
                runs |= {line.split("\t", 1)[0] for line in f if line.strip()}
    return runs


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--list", action="store_true", help="list the variants, then exit")
    p.add_argument("--algos", default=",".join(ABLATIONS), help="comma-separated subset of " + ",".join(ABLATIONS))
    p.add_argument("--mechs", default=None, help="comma-separated mechanisms to keep (default: all)")
    p.add_argument("--variants", default=None, help="comma-separated variants to keep (default: all)")
    p.add_argument("--eta-match", action="append", default=[], metavar="ENV=LOGS",
                   help="MPO eta-match for ENV: fix eta where the base runs whose logs match the glob LOGS settle")
    p.add_argument("--envs", default=",".join(ENVS), help="comma-separated env ids")
    p.add_argument("--seeds", default="1,2,3", help="comma-separated seeds")
    p.add_argument("--steps", type=int, default=None, help="override every run's budget")
    p.add_argument("--extra", default="", help="extra args appended to every command")
    p.add_argument("--name", default="ablate", help="jobs/<name>-<algo>-<env>.txt, W&B run-name/group prefix")
    p.add_argument("--part", default=None, help="write jobs/<name>-<algo>-<env>-<part>.txt instead")
    p.add_argument("--skip-existing", action="store_true",
                   help="leave out runs already listed in jobs/<name>-<algo>-<env>*.txt")
    p.add_argument("--project", default="em-ablate", help="W&B project")
    p.add_argument("--entity", default=None, help="W&B entity (default: your default entity)")
    p.add_argument("--no-track", action="store_true", help="don't log to W&B (compare from logs only)")
    args = p.parse_args()

    algos = [a for a in args.algos.split(",") if a]
    for a in algos:
        if a not in ABLATIONS:
            p.error(f"unknown algorithm {a!r}")
    if args.list:
        for algo in algos:
            print(f"{algo}  (mechanisms: {', '.join(mechanisms(algo))})")
            for variant, mechs, extra in ABLATIONS[algo]:
                if isinstance(extra, dict):
                    extra = "; ".join(f"{env}: {a}" for env, a in extra.items())
                print(f"  {variant:12s} {','.join(mechs or ['all']):20s} {extra}")
        return

    for item in args.eta_match:
        env, pattern = item.split("=", 1)
        eta = plateau_eta(pattern)
        for i, (variant, mechs, extra) in enumerate(ABLATIONS["mpo"]):
            if variant == "eta-match":
                ABLATIONS["mpo"][i] = (variant, mechs, {**extra, env: f"--fixed-temperature {eta:.3g}"})
        print(f"eta-match {env}: base runs settle at eta {eta:.3g} ({pattern})")
    keep = set(args.mechs.split(",")) if args.mechs else None
    only = set(args.variants.split(",")) if args.variants else None
    seeds = [int(s) for s in args.seeds.split(",")]
    os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
    for algo in algos:
        for env in args.envs.split(","):
            stem = os.path.join(HERE, "jobs", f"{args.name}-{algo}-{env_tag(env)}")
            out = f"{stem}-{args.part}.txt" if args.part else f"{stem}.txt"
            skip = listed_runs(f"{stem}*.txt", exclude=out) if args.skip_existing else set()
            lines = []
            base_steps, env_extra = SETTINGS.get((algo, env), (0, ""))
            for variant, mechs, var_extra in ABLATIONS[algo]:
                if isinstance(var_extra, dict):
                    if env not in var_extra:
                        continue
                    var_extra = var_extra[env]
                mechs = mechs or mechanisms(algo)
                if keep and variant != "base" and not keep & set(mechs):
                    continue
                if only and variant not in only:
                    continue
                steps = args.steps or (PPO_STEPS[variant] if algo == "ppo" else base_steps)
                eval_interval = max(5_000, steps // 200)
                for seed in seeds:
                    run_id = f"{algo}__{env_tag(env)}__{variant}__s{seed}"
                    if run_id in skip:
                        continue
                    if algo == "ppo":   # CleanRL's command line
                        cmd = (f"ppo.py --env-id {env} --seed {seed} --total-timesteps {steps}"
                               f" --eval-interval {eval_interval} --no-cuda")
                    else:
                        cmd = f"{algo}.py --env-id {env} --seed {seed} --total-steps {steps} --eval-interval {eval_interval}"
                    extra = " ".join(x for x in (env_extra, var_extra, args.extra) if x)
                    if extra:
                        cmd += " " + extra
                    if not args.no_track:
                        job_type = "base" if variant == "base" else mechs[0]
                        tags = ",".join([algo, env_tag(env), *mechs])
                        project = "--wandb-project-name" if algo == "ppo" else "--wandb-project"
                        cmd += (f" --track {project} {args.project}"
                                f" --wandb-group {args.name}__{algo}__{env_tag(env)}__{variant}"
                                f" --run-name {args.name}__{run_id}"
                                f" --wandb-job-type {job_type} --wandb-tags {tags}")
                        if args.entity:
                            cmd += f" --wandb-entity {args.entity}"
                    lines.append(f"{run_id}\t{cmd}")
            if not lines:
                print(f"no new runs for {algo} {env}")
                continue
            with open(out, "w") as f:
                f.write("\n".join(lines) + "\n")
            print(f"wrote {len(lines)} runs to {os.path.relpath(out)}" + (f" ({len(skip)} already listed)" if skip else ""))


if __name__ == "__main__":
    main()
