# A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning

One *materialize-then-project* loop that unifies EM-based policy optimization across continuous control, offline RL, LLM alignment, verifiable-reward reasoning, and generative policies.

[![Project page](https://img.shields.io/badge/project-page-1f3f99)](https://agent-lab.github.io/em-policy-optimization-survey/)
[![Paper](https://img.shields.io/badge/paper-PDF-a51866)](website/public/static/paper/em-policy-optimization-survey.pdf)
[![arXiv](https://img.shields.io/badge/arXiv-2612.11873-b31b1b)](https://arxiv.org/abs/2612.11873)
[![Notebooks](https://github.com/agent-lab/em-policy-optimization-survey/actions/workflows/notebooks.yml/badge.svg)](https://github.com/agent-lab/em-policy-optimization-survey/actions/workflows/notebooks.yml)
[![Colab: bandit](https://img.shields.io/badge/Colab-01%20bandit-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/agent-lab/em-policy-optimization-survey/blob/main/notebooks/01_two_action_bandit.ipynb)
[![Colab: Appendix C](https://img.shields.io/badge/Colab-02%20Appendix%20C-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/agent-lab/em-policy-optimization-survey/blob/main/notebooks/02_appendix_c_ablations.ipynb)
[![Colab: training](https://img.shields.io/badge/Colab-03%20training-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/agent-lab/em-policy-optimization-survey/blob/main/notebooks/03_train_mpo_vmpo.ipynb)

[**Project page**](https://agent-lab.github.io/em-policy-optimization-survey/) | [Paper (PDF)](website/public/static/paper/em-policy-optimization-survey.pdf) | [arXiv](https://arxiv.org/abs/2612.11873) | [Code](code/) | [Notebooks](notebooks/) | [Markdown for agents](website/public/static/paper/em-policy-optimization-survey.md)

## Abstract

Policy optimization is a central problem in reinforcement learning (RL) for which many approaches have been developed to address convergence, stability, and sample efficiency. Expectation-Maximization (EM) brings a probabilistic perspective on policy optimization, viewing it as maximum-likelihood estimation in a latent-variable model, spanning continuous control and robotics, offline RL, preference-based alignment of large language models, self-training with verifiable rewards, learning in world models, diffusion and flow-matching models. In this view, optimality is introduced as observed evidence. Policy optimization is accomplished by inferring which actions are most likely conditioned on achieving future returns. We survey and unify EM-based methods for policy optimization in deep RL through a framework that we term *materialize-then-project*. In the canonical *E-step*, a non-parametric target policy is materialized by reweighting an anchor policy by exponentiated advantages. In the *M-step*, a parametric policy is projected onto that target through weighted maximum-likelihood estimation. We organize the surveyed literature according to modifications that methods make to the canonical EM loop's *E-step* or *M-step*. In addition, we consolidate the practical implementation techniques, including temperature adaptation, advantage estimation and filtering, and trust-region constraints. Finally, we empirically examine a subset of these techniques and provide diagnostics, code-level optimizations, and reproducible implementations.

## Notebooks

| Notebook | |
| --- | --- |
| [EM in a two-action bandit](notebooks/01_two_action_bandit.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/agent-lab/em-policy-optimization-survey/blob/main/notebooks/01_two_action_bandit.ipynb) |
| [Rebuild the Appendix C ablations](notebooks/02_appendix_c_ablations.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/agent-lab/em-policy-optimization-survey/blob/main/notebooks/02_appendix_c_ablations.ipynb) |
| [Train MPO and V-MPO](notebooks/03_train_mpo_vmpo.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/agent-lab/em-policy-optimization-survey/blob/main/notebooks/03_train_mpo_vmpo.ipynb) |

## Citation

```bibtex
@article{nenu2026emsurvey,
  title         = {A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning},
  author        = {Nenu, Adrian Mircea and Dash, Satya Prakash and Yeom-Song, Victor M. and Huo, Yingxiao and Zhang, Beining and Zhou, Yihe and Abdi, Hossein and Bennett, Brendan and Kaski, Samuel and Sun, Mingfei},
  journal       = {Transactions on Machine Learning Research (under review)},
  year          = {2026},
  eprint        = {2612.11873},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.11873}
}
```

