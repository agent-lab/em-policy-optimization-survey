"""
Generate a benchmark jobs file: one run per line, `<run_id>\t<script> <args...>`, consumed by
run_local.sh (local, parallel) or run_one.sh (one line per task, e.g. as a Slurm array).

  python suite.py --list
  python suite.py smoke                                   # minutes: does every algorithm run?
  python suite.py mujoco --seeds 1,2,3                    # default budgets, 5 MuJoCo tasks
  python suite.py mujoco --steps 3000000 --algos mpo,vmpo # matched budget, subset of algorithms
"""

from __future__ import annotations

import argparse
import os

HERE = os.path.dirname(os.path.abspath(__file__))

ALGOS = ("mpo", "vmpo")
MUJOCO = ("HalfCheetah-v4", "Hopper-v4", "Walker2d-v4", "Ant-v4", "Humanoid-v4")

# (algo, env) -> (total_steps, extra args). MPO is continuous-only, so its classic task is Pendulum.
SETTINGS = {
    ("mpo", "Pendulum-v1"): (100_000, ""),
    ("mpo", "HalfCheetah-v4"): (1_000_000, ""),
    ("mpo", "Hopper-v4"): (1_000_000, ""),
    ("mpo", "Walker2d-v4"): (1_000_000, ""),
    ("mpo", "Ant-v4"): (2_000_000, ""),
    ("mpo", "Humanoid-v4"): (3_000_000, ""),

    ("vmpo", "CartPole-v1"): (200_000, "--num-envs 4 --rollout-steps 128"),
    ("vmpo", "HalfCheetah-v4"): (20_000_000, ""),
    ("vmpo", "Hopper-v4"): (10_000_000, ""),
    ("vmpo", "Walker2d-v4"): (20_000_000, ""),
    ("vmpo", "Ant-v4"): (20_000_000, ""),
    ("vmpo", "Humanoid-v4"): (20_000_000, ""),
}


def classic_env(algo: str) -> str:
    return "Pendulum-v1" if algo == "mpo" else "CartPole-v1"


# suite -> (envs for an algo, default seeds, per-algo (steps, extra) override or None, eval interval or None)
SUITES = {
    "smoke": dict(
        envs=lambda a: [classic_env(a)], seeds=[1], eval_interval=5_000,
        override={"mpo": (15_000, "--start-steps 5000"), "vmpo": (30_000, None)},
        help="1 seed, tiny budgets on CartPole/Pendulum: checks the pipeline end to end in minutes"),
    "classic": dict(
        envs=lambda a: [classic_env(a)], seeds=[1, 2, 3], eval_interval=None, override={},
        help="CartPole (Pendulum for MPO) at default budgets, 3 seeds"),
    "mujoco": dict(
        envs=lambda a: list(MUJOCO), seeds=[1, 2, 3], eval_interval=None, override={},
        help="HalfCheetah/Hopper/Walker2d/Ant/Humanoid at default budgets, 3 seeds"),
}


def env_tag(env_id: str) -> str:
    return env_id.replace("/", "-").replace(":", "-")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("suite", nargs="?", choices=sorted(SUITES))
    p.add_argument("--list", action="store_true", help="list suites and settings, then exit")
    p.add_argument("--algos", default=",".join(ALGOS), help="comma-separated subset of " + ",".join(ALGOS))
    p.add_argument("--envs", default=None, help="comma-separated env ids (default: the suite's)")
    p.add_argument("--seeds", default=None, help="comma-separated seeds (default: the suite's)")
    p.add_argument("--steps", type=int, default=None,
                   help="override every run's budget (matched-budget comparison)")
    p.add_argument("--extra", default="", help="extra args appended to every command")
    p.add_argument("--name", default=None,
                   help="benchmark name: jobs/<name>.txt, logs/<name>/, W&B run-name prefix "
                        "(default: suite, plus -<steps> when --steps is set)")
    p.add_argument("--project", default="em-bench", help="W&B project")
    p.add_argument("--entity", default=None, help="W&B entity (default: your default entity)")
    p.add_argument("--no-track", action="store_true", help="don't log to W&B (compare from logs only)")
    args = p.parse_args()

    if args.list or not args.suite:
        for name, s in SUITES.items():
            print(f"{name:8s} {s['help']}")
        print("\nper-(algo, env) budgets and args:")
        for (algo, env), (steps, extra) in SETTINGS.items():
            print(f"  {algo:7s} {env:15s} {steps:>11,}  {extra}")
        return

    suite = SUITES[args.suite]
    algos = [a for a in args.algos.split(",") if a]
    for a in algos:
        if a not in ALGOS:
            p.error(f"unknown algorithm {a!r}")
    seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else suite["seeds"]
    name = args.name or (args.suite + (f"-{args.steps}" if args.steps else ""))

    lines, skipped = [], []
    for algo in algos:
        envs = args.envs.split(",") if args.envs else suite["envs"](algo)
        for env in envs:
            if (algo, env) not in SETTINGS:
                skipped.append(f"{algo}/{env}")
                continue
            steps, extra = SETTINGS[(algo, env)]
            o_steps, o_extra = suite["override"].get(algo, (None, None))
            steps = args.steps or o_steps or steps
            extra = " ".join(x for x in (extra, o_extra, args.extra) if x)
            eval_interval = suite["eval_interval"] or max(5_000, steps // 200)
            for seed in seeds:
                run_id = f"{algo}__{env_tag(env)}__s{seed}"
                cmd = f"{algo}.py --env-id {env} --seed {seed} --total-steps {steps} --eval-interval {eval_interval}"
                if extra:
                    cmd += " " + extra
                if not args.no_track:
                    cmd += (f" --track --wandb-project {args.project}"
                            f" --wandb-group {name}__{algo}__{env_tag(env)} --run-name {name}__{run_id}")
                    if args.entity:
                        cmd += f" --wandb-entity {args.entity}"
                lines.append(f"{run_id}\t{cmd}")

    os.makedirs(os.path.join(HERE, "jobs"), exist_ok=True)
    out = os.path.join(HERE, "jobs", f"{name}.txt")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} runs to {os.path.relpath(out)}")
    if skipped:
        print(f"skipped (no settings, MPO is continuous-only): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
