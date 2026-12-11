// Everything about the project that the page shows outside the paper's text: title, authors, links, citation.
// Edit here, not in the components.

export const site = {
  short: 'EM for Policy Optimization',
  title: 'A Survey of Expectation-Maximization Methods for Policy Optimization in Deep Reinforcement Learning',
  description:
    'A survey unifying Expectation-Maximization (EM) policy-optimization methods across continuous control, offline RL, LLM alignment, verifiable-reward reasoning and generative policies under one materialize-then-project loop.',
  ogDescription:
    'One materialize-then-project loop that unifies EM-based policy optimization across control, offline RL, alignment, reasoning and generative policies.',
  // Shown under the title.
  dek: 'One <span class="mtp">materialize-then-project</span> loop for EM-based policy optimization, from continuous control and offline RL to the alignment of language models, verifiable-reward reasoning and generative policies.',
  // equal: true marks equal contribution, the * of the paper's title footnote.
  authors: [
    { name: 'Adrian Mircea Nenu', affiliations: [1], url: 'https://scholar.google.com/citations?user=nrKouOEAAAAJ' },
    { name: 'Satya Prakash Dash', affiliations: [1], equal: true, url: 'https://scholar.google.com/citations?hl=en&user=xMJKojkAAAAJ' },
    { name: 'Victor M. Yeom-Song', affiliations: [2], equal: true, url: 'https://scholar.google.com/citations?user=Q9d8UN8AAAAJ&hl=en&oi=ao' },
    { name: 'Yingxiao Huo', affiliations: [1], url: 'https://scholar.google.com/citations?user=Mqjy1pAAAAAJ&hl=en' },
    { name: 'Beining Zhang', affiliations: [1], url: 'https://scholar.google.com/citations?hl=en&user=iZuJ3wMAAAAJ' },
    { name: 'Yihe Zhou', affiliations: [1], url: 'https://scholar.google.com/citations?user=pR_1KMIAAAAJ&hl=zh-CN&oi=ao' },
    { name: 'Hossein Abdi', affiliations: [1], url: 'https://scholar.google.com/citations?user=zF8QxsEAAAAJ&hl=en' },
    { name: 'Brendan Bennett', affiliations: [1], url: 'https://brendanbb.com/' },
    { name: 'Samuel Kaski', affiliations: [1, 2], url: 'https://scholar.google.com/citations?user=uF6H9jMAAAAJ&hl=en&oi=ao' },
    { name: 'Mingfei Sun', affiliations: [1], url: 'https://scholar.google.com/citations?user=2Uzgp5kAAAAJ&hl=en&oi=ao' },
  ],
  affiliations: ['The University of Manchester', 'Aalto University'],
  labs: [
    { name: 'AgentLab', url: 'https://agent-lab.github.io/' },
    { name: 'Manchester Centre for AI Fundamentals', url: 'https://ai-fundamentals.github.io/' },
    { name: 'AI Hub in Generative Models', url: 'https://www.genai.ac.uk/' },
  ],
  // href: null shows the link as coming soon.
  links: [
    { label: 'Paper', note: 'PDF', href: 'static/paper/em-policy-optimization-survey.pdf', icon: 'paper', primary: true },
    { label: 'arXiv', note: '2612.11873', href: 'https://arxiv.org/abs/2612.11873', icon: 'external', title: 'The preprint on arXiv' },
    { label: 'Markdown', href: 'static/paper/em-policy-optimization-survey.md', icon: 'markdown', title: 'A plain-Markdown rendering of the paper, generated from the paper’s LaTeX source' },
    { label: 'Code', href: 'https://github.com/agent-lab/em-policy-optimization-survey', icon: 'code' },
    { label: 'Notebooks', href: '#notebooks', icon: 'play', title: 'Notebooks that run in Google Colab' },
    { label: 'BibTeX', href: '#bibtex', icon: 'quote' },
    { label: 'OpenReview', note: 'soon', href: null, title: 'The OpenReview thread opens with the TMLR decision' },
  ] as { label: string; note?: string; href: string | null; icon?: string; primary?: boolean; title?: string }[],
  code: 'https://github.com/agent-lab/em-policy-optimization-survey',
  // The notebooks in the code repository's notebooks/ folder, listed in the Notebooks section.
  notebooks: [
    {
      file: '01_two_action_bandit.ipynb', title: 'EM in a two-action bandit',
      text: 'The worked example in NumPy. It reproduces the paper’s numbers, runs EM with exact and partial M-steps, and checks the return-improvement identity on random draws.',
    },
    {
      file: '02_appendix_c_ablations.ipynb', title: 'Rebuild the Appendix C ablations',
      text: 'Rebuilds the appendix’s tables and figures from the evaluation logs that ship with the code, then reads the W&B records to show how the E-step’s KL budget sets MPO’s temperature.',
    },
    {
      file: '03_train_mpo_vmpo.ipynb', title: 'Train MPO and V-MPO',
      text: 'Trains V-MPO on CartPole and MPO on Pendulum with the single-file implementations, then runs V-MPO on HalfCheetah for 2M steps next to the paper’s seeds.',
    },
  ],
  license: { name: 'CC BY-SA 4.0', url: 'https://creativecommons.org/licenses/by-sa/4.0/' },
  bibtex: `@article{nenu2026emsurvey,
  title         = {A Survey of Expectation-Maximization Methods for Policy
                   Optimization in Deep Reinforcement Learning},
  author        = {Nenu, Adrian Mircea and Dash, Satya Prakash
                   and Yeom-Song, Victor M. and Huo, Yingxiao and Zhang, Beining
                   and Zhou, Yihe and Abdi, Hossein and Bennett, Brendan
                   and Kaski, Samuel and Sun, Mingfei},
  journal       = {Transactions on Machine Learning Research (under review)},
  year          = {2026},
  eprint        = {2612.11873},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.11873}
}`,
};

/** A notebook in the code repository, opened in Colab or viewed on GitHub. */
export const colabUrl = (file: string) =>
  `${site.code.replace('https://github.com/', 'https://colab.research.google.com/github/')}/blob/main/notebooks/${file}`;
export const githubUrl = (file: string) => `${site.code}/blob/main/notebooks/${file}`;
