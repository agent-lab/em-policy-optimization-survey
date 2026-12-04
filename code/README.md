# Code for the ablations in Appendix C

- `mpo.py` and `vmpo.py` are our single-file implementations of MPO and V-MPO.
- `ppo.py` is CleanRL's PPO, the policy-gradient reference, with the changes listed at the top of the file.
- `benchmarks/ablate.py` writes the jobs files for the sweeps, one run per line, from the settings in `benchmarks/suite.py`.
- `benchmarks/run_local.sh` runs a jobs file on one machine through `benchmarks/run_one.sh`, which writes one log per run.
- `benchmarks/paper_ablations.py` builds the tables and figures of Appendix C from those logs, with the log parser in `benchmarks/compare.py`.
- `benchmarks/logs/paper/ablations/` holds the evaluation logs of the runs reported in Appendix C.
- `benchmarks/logs/wandb/` holds the W&B records of the same runs. `<algo>_runs.csv` lists each run with the run’s log and full configuration, and `<algo>_history.csv.gz` has one row per evaluation with the evaluation return, the run time, and the mean of each training metric (temperature, KL, losses, ...) over the steps since the previous evaluation. The sweeps shared machines, so these run times are not the timings of the wall-clock table.

Two notebooks run this code in Colab: [`02_appendix_c_ablations.ipynb`](../notebooks/02_appendix_c_ablations.ipynb) rebuilds the tables and figures from the included logs [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/agent-lab/em-policy-optimization-survey/blob/main/notebooks/02_appendix_c_ablations.ipynb), and [`03_train_mpo_vmpo.ipynb`](../notebooks/03_train_mpo_vmpo.ipynb) trains MPO and V-MPO on short budgets [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/agent-lab/em-policy-optimization-survey/blob/main/notebooks/03_train_mpo_vmpo.ipynb).

The runs need PyTorch, Gymnasium with MuJoCo, NumPy and tyro. Building the figures also needs matplotlib, and W&B logging (`--track`) needs `wandb`.

To rebuild the tables and figures from the included logs:

```bash
cd benchmarks
python paper_ablations.py logs/paper/*/* --out out
```

To rerun the sweeps, write the jobs files and run each one, for example:

```bash
cd benchmarks
python ablate.py --algos mpo,vmpo,ppo --no-track
./run_local.sh jobs/ablate-mpo-HalfCheetah-v4.txt
```

`python ablate.py --list` lists the sweeps, and Appendix C gives the seeds and budget of each.
