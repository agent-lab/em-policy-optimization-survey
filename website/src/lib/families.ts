// The five families, in the order of the page. Each family's text comes from the paper; `extra` is TeX in \( \).
export type Fam = 'canon' | 'exact' | 'hard' | 'nonw' | 'match';

export const FAMILIES: {
  key: Fam; title: string; short: string; step: 'E' | 'M'; key3: ('anch' | 'tilt' | 'proj')[]; extra?: string;
}[] = [
  {
    key: 'canon', title: 'The canonical EM loop', short: 'The canonical EM loop', step: 'E', key3: ['anch', 'tilt'],
    extra: String.raw`<p>The members share the closed-form Boltzmann E-step and the forward-KL weighted-MLE M-step, and differ in which anchor they tilt (the current policy \(\pi_k\), a behavior policy \(\mu\) or the data distribution) and in how they estimate the advantage that tilts it.</p>`,
  },
  {
    key: 'exact', title: 'Exact-projection variants', short: 'Exact-projection variants', step: 'E', key3: ['anch', 'tilt', 'proj'],
  },
  {
    key: 'hard', title: 'Zero-temperature EM', short: 'Zero-temperature EM', step: 'E', key3: ['anch', 'tilt', 'proj'],
  },
  {
    key: 'nonw', title: 'Non-weighted-MLE M-step methods', short: 'Non-weighted-MLE M-steps', step: 'M', key3: ['anch', 'tilt', 'proj'],
  },
  {
    key: 'match', title: 'Matching losses as M-steps for generative policies', short: 'Matching-loss M-steps', step: 'M', key3: ['tilt', 'proj'],
  },
];

export const FAM_NAME: Record<Fam, string> = {
  canon: 'Canonical EM loop', exact: 'Exact-projection variants', hard: 'Zero-temperature EM',
  nonw: 'Non-weighted-MLE M-step', match: 'Matching-loss M-step',
};
export const FAM_LEGEND: Record<Fam, string> = {
  canon: 'Canonical', exact: 'Exact-projection', hard: 'Zero-temperature', nonw: 'Non-weighted-MLE', match: 'Matching-loss',
};
