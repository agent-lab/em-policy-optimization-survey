"""
Compare algorithms from a benchmark: per env, mean ± std over seeds of the eval return at matched
env-step checkpoints (the last eval at or before each checkpoint), best mean in bold.

  python compare.py logs/mujoco                                   # from run_one.sh logs
  python compare.py logs/ablate-vmpo-Humanoid-v4*              # several log dirs, merged
  python compare.py --wandb ENTITY/em-bench --name mujoco  # from W&B (needs `wandb`)
  python compare.py logs/mujoco --plot mujoco.png --out mujoco.md

A seed only counts at a checkpoint it actually reached, so runs with different budgets (or still
in progress) can share one table; cells show (n) when fewer than all seeds contribute.
"""

from __future__ import annotations

import argparse
import glob
import os
import re
from collections import defaultdict

import numpy as np

EVAL_LINE = re.compile(r"step=\s*(\d+)\s+=== eval_return=\s*(-?[\d.]+(?:e[-+]?\d+)?|nan)")
# <algo>__<env>__s<seed>, or <algo>__<env>__<variant>__s<seed> from ablate.py (rows "<algo> <variant>")
RUN_NAME = re.compile(r"^(?P<algo>[a-z]+)__(?P<env>.+?)(?:__(?P<variant>[^_]+))?__s(?P<seed>\d+)$")
DEFAULT_CHECKPOINTS = [100e3, 250e3, 500e3, 1e6, 2e6, 3e6, 5e6, 10e6, 20e6, 40e6]

# data[env][algo][seed] = sorted [(step, eval_return), ...]
Data = dict


def row(m: re.Match) -> str:
    return m["algo"] + (f" {m['variant']}" if m["variant"] else "")


def load_logs(log_dirs: list) -> Data:
    data = defaultdict(lambda: defaultdict(dict))
    for path in sorted(p for d in log_dirs for p in glob.glob(os.path.join(d, "*.log"))):
        m = RUN_NAME.match(os.path.basename(path)[:-4])
        if not m:
            continue
        with open(path, errors="replace") as f:
            curve = [(int(s), float(v)) for s, v in EVAL_LINE.findall(f.read())]
        if curve:
            data[m["env"]][row(m)][int(m["seed"])] = sorted(curve)
    return data


def load_wandb(project: str, name: str) -> Data:
    import wandb
    api = wandb.Api(timeout=120)
    data = defaultdict(lambda: defaultdict(dict))
    prefix = f"{name}__"
    for run in api.runs(project, filters={"display_name": {"$regex": f"^{re.escape(prefix)}"}}):
        m = RUN_NAME.match(run.name[len(prefix):])
        if not m:
            continue
        curve = [(int(r["_step"]), float(r["eval/episodic_return"]))
                 for r in run.scan_history(keys=["_step", "eval/episodic_return"])
                 if r.get("eval/episodic_return") is not None]
        if curve:
            data[m["env"]][row(m)][int(m["seed"])] = sorted(curve)
    return data


def value_at(curve, step: float):
    """Last eval at or before `step`, or None if the run never got (close to) that far."""
    if curve[-1][0] < 0.98 * step:
        return None
    vals = [v for s, v in curve if s <= 1.02 * step]
    return vals[-1] if vals else None


def fmt_steps(x: float) -> str:
    return f"{x / 1e6:.3g}M" if x >= 1e6 else f"{x / 1e3:.3g}k"


def table(env: str, algos: dict, checkpoints) -> str:
    max_step = max(c[-1][0] for seeds in algos.values() for c in seeds.values())
    cps = [c for c in checkpoints if c <= 1.02 * max_step]
    cols = [fmt_steps(c) for c in cps] + ["final"]
    cells = {}                                   # (algo, col) -> (mean, std, n)
    for algo, seeds in algos.items():
        for c, col in zip(cps, cols):
            vals = [v for v in (value_at(curve, c) for curve in seeds.values()) if v is not None]
            if vals:
                cells[algo, col] = (np.mean(vals), np.std(vals), len(vals))
        finals = [curve[-1][1] for curve in seeds.values()]
        final_step = int(np.median([curve[-1][0] for curve in seeds.values()]))
        cells[algo, "final"] = (np.mean(finals), np.std(finals), len(finals), final_step)
    best = {col: max((cells[a, col][0] for a in algos if (a, col) in cells), default=None) for col in cols}

    lines = [f"### {env}", "", "| algo | seeds | " + " | ".join(cols) + " |",
             "|---|---|" + "---|" * len(cols)]
    for algo in sorted(algos):
        n_all = len(algos[algo])
        row = [algo, str(n_all)]
        for col in cols:
            if (algo, col) not in cells:
                row.append("–")
                continue
            mean, std, n, *rest = cells[algo, col]
            s = f"{mean:,.0f} ± {std:,.0f}"
            if mean == best[col] and len(algos) > 1:
                s = f"**{s}**"
            if n < n_all:
                s += f" ({n})"
            if rest:
                s += f" @ {fmt_steps(rest[0])}"
            row.append(s)
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def plot(data: Data, path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    envs = sorted(data)
    fig, axes = plt.subplots(1, len(envs), figsize=(4.5 * len(envs), 3.6), squeeze=False)
    for ax, env in zip(axes[0], envs):
        for algo in sorted(data[env]):
            curves = list(data[env][algo].values())
            reach = min(c[-1][0] for c in curves)        # plot only where every seed has data
            grid = np.linspace(0, reach, 200)
            ys = np.stack([np.interp(grid, [s for s, _ in c], [v for _, v in c]) for c in curves])
            mean, std = ys.mean(0), ys.std(0)
            line, = ax.plot(grid / 1e6, mean, label=f"{algo} (n={len(curves)})")
            ax.fill_between(grid / 1e6, mean - std, mean + std, color=line.get_color(), alpha=0.2)
        ax.set_title(env)
        ax.set_xlabel("env steps (M)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("eval return")
    axes[0][-1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print(f"wrote {path}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log_dirs", nargs="*", help="logs/<name> directories written by run_one.sh (merged)")
    p.add_argument("--wandb", metavar="ENTITY/PROJECT", help="read runs from W&B instead of logs")
    p.add_argument("--name", help="benchmark name (W&B run-name prefix); required with --wandb")
    p.add_argument("--checkpoints", default=None,
                   help="comma-separated env steps, e.g. 250000,1000000 (default: 100k..40M)")
    p.add_argument("--out", help="also write the markdown tables to this file")
    p.add_argument("--plot", help="save mean ± std learning curves to this image (needs matplotlib)")
    args = p.parse_args()

    if args.wandb:
        if not args.name:
            p.error("--name is required with --wandb")
        data = load_wandb(args.wandb, args.name)
    elif args.log_dirs:
        data = load_logs(args.log_dirs)
    else:
        p.error("give a log directory or --wandb ENTITY/PROJECT --name NAME")
    if not data:
        raise SystemExit("no eval results found")

    cps = [float(x) for x in args.checkpoints.split(",")] if args.checkpoints else DEFAULT_CHECKPOINTS
    report = "\n\n".join(table(env, data[env], cps) for env in sorted(data))
    print(report)
    if args.out:
        with open(args.out, "w") as f:
            f.write(report + "\n")
    if args.plot:
        plot(data, args.plot)


if __name__ == "__main__":
    main()
