// TeX macros shared by the build-time renderer (math.ts) and the bandit's live lines (scripts/page.ts).
export const MACROS: Record<string, string> = {
  '\\class': '\\htmlClass{#1}{#2}',
  '\\ygt': '{y^{\\mathrm{gt}}}',
  '\\agt': '{a^{\\mathrm{gt}}}',
};
