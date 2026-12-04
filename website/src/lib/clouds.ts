// Hand-drawn EM loop diagrams: an E-step cloud and an M-step cloud joined by two loop arrows, as in the survey's
// TikZ figures (survey.tex, \handcloud). Each cloud is an ellipse with nine seeded puffs; the union is stroked thick
// and filled on top so only the outer half of the stroke shows. Labels sit in an HTML overlay; their math is rendered
// at build time.
import { tex } from './math';

const W = 720;            // viewBox width
const S = 60;             // px per TikZ cm
const E_C = { x: 180, y: 118 };
const M_C = { x: 540, y: 118 };

type Step = { title: string; sub: string; math?: string; text?: string };
type Loop = { e: Step; m: Step; top: string; bottom: string; tab: { step: 'E' | 'M'; text: string } | null; seeds: [number, number]; animate?: boolean };

// Formulas use \class{anch|tilt|proj}{...} for the paper's colour key.
const CANON_E = String.raw`q^\star\!\propto\!\class{anch}{\pi_k}\,\class{tilt}{e^{A/\alpha}}`;
const LOOPS: Record<string, Loop> = {
  canon: {
    e: { title: 'E-step', sub: 'target', math: CANON_E },
    m: { title: 'M-step', sub: 'projection', text: String.raw`fit \(\pi_\theta\) to \(q^\star\)` },
    top: String.raw`q^\star`, bottom: String.raw`\pi_\theta\!\to\!\pi_k`,
    tab: { step: 'E', text: 'anchors and advantages' }, seeds: [11, 12],
  },
  exact: {
    e: { title: 'E-step', sub: 'target reshaped', text: String.raw`from \(${CANON_E}\)` },
    m: { title: 'M-step', sub: 'projection kept', text: String.raw`fit \(\pi_\theta\) to \(q^\star\)` },
    top: String.raw`\text{reshaped } q^\star`, bottom: String.raw`\pi_\theta\!\to\!\pi_k`,
    tab: { step: 'E', text: 'reshaped targets' }, seeds: [21, 22],
  },
  hard: {
    e: { title: 'E-step', sub: 'hard gate', math: String.raw`\hat q\!\propto\!\class{anch}{\pi_k}\,\class{tilt}{\mathbf{1}[\mathrm{correct}]}` },
    m: { title: 'M-step', sub: 'unweighted SFT', text: 'on the accepted set' },
    top: String.raw`\hat q`, bottom: String.raw`\pi_\theta\!\to\!\pi_k`,
    tab: { step: 'E', text: 'hard gates' }, seeds: [31, 32],
  },
  nonw: {
    e: { title: 'E-step', sub: 'Boltzmann kept', math: CANON_E },
    m: { title: 'M-step', sub: 'projection replaced', text: String.raw`\(\neq\) weighted MLE` },
    top: String.raw`q^\star`, bottom: String.raw`\pi_\theta\!\to\!\pi_k`,
    tab: { step: 'M', text: 'replaced projections' }, seeds: [41, 42],
  },
  match: {
    e: { title: 'E-step', sub: 'Boltzmann kept', math: CANON_E },
    m: { title: 'M-step', sub: 'projection replaced', text: String.raw`by \(\class{tilt}{w_k}\,\class{proj}{\mathcal{L}_{\mathrm{match}}}\)` },
    top: String.raw`q^\star`, bottom: String.raw`\pi_\theta\!\to\!\pi_k`,
    tab: { step: 'M', text: 'weighted matching losses' }, seeds: [51, 52],
  },
};
LOOPS.teaser = { ...LOOPS.canon, tab: null, animate: true };

const PALETTE = {
  E: { line: '#2a54a0', fill: '#eef3fc' },
  M: { line: '#b45d0c', fill: '#fff4e8' },
};

// mulberry32: a small deterministic PRNG, so every build draws the same clouds.
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

type P = { x: number; y: number };

function cloudShapes(c: P, seed: number) {
  const rnd = rng(seed);
  const shapes = [`<ellipse cx="${c.x}" cy="${c.y}" rx="${1.25 * S}" ry="${0.6 * S}"/>`];
  for (let i = 0; i < 9; i++) {
    const a = ((i * 40 + 14 * rnd() - 7) * Math.PI) / 180;
    const r = 0.48 + 0.2 * rnd() + 0.1 * Math.max(Math.sin(a), 0);
    const x = c.x + 1.25 * Math.cos(a) * S;
    const y = c.y - 0.6 * Math.sin(a) * S; // SVG y points down
    shapes.push(`<circle cx="${x.toFixed(1)}" cy="${y.toFixed(1)}" r="${(r * S).toFixed(1)}"/>`);
  }
  return shapes.join('');
}

function cloud(uid: string, c: P, seed: number, step: 'E' | 'M') {
  const p = PALETTE[step];
  const sh = cloudShapes(c, seed);
  return `<g class="cloud cloud-${step}">
      <g fill="${p.line}" stroke="${p.line}" stroke-width="3.4" stroke-linejoin="round" filter="url(#${uid}-pencil)">${sh}</g>
      <g fill="${p.fill}">${sh}</g>
    </g>`;
}

// Quadratic Bezier helpers for the loop arrows.
function qpt(p0: P, p1: P, p2: P, t: number): P {
  const u = 1 - t;
  return { x: u * u * p0.x + 2 * u * t * p1.x + t * t * p2.x, y: u * u * p0.y + 2 * u * t * p1.y + t * t * p2.y };
}
const qpath = (p0: P, p1: P, p2: P) => `M${p0.x},${p0.y} Q${p1.x},${p1.y} ${p2.x},${p2.y}`;
function qsub(p0: P, p1: P, p2: P, t1: number) {
  // the curve on [0, t1], as a quadratic
  const a = { x: p0.x + (p1.x - p0.x) * t1, y: p0.y + (p1.y - p0.y) * t1 };
  return qpath(p0, a, qpt(p0, p1, p2, t1));
}

// Arrows are drawn in currentColor; .arr-E and .arr-M set it from the theme's E-step and M-step colours, so they read
// on the page background in both themes. A marker takes its colour from where it is defined, so each barb sits in
// such a group too.
function loopArrow(uid: string, p0: P, p1: P, p2: P, step: 'E' | 'M') {
  return `<g class="arr-${step}"><path d="${qpath(p0, p1, p2)}" fill="none" stroke="currentColor" stroke-width="1.3" marker-end="url(#${uid}-barb-${step})"/>
    <path d="${qsub(p0, p1, p2, 0.93)}" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" filter="url(#${uid}-pencil)" opacity=".92"/></g>`;
}

function barb(uid: string, step: 'E' | 'M') {
  return `<g class="arr-${step}"><marker id="${uid}-barb-${step}" viewBox="0 0 12 12" refX="10" refY="6" markerWidth="13" markerHeight="13" markerUnits="userSpaceOnUse" orient="auto-start-reverse">
      <path d="M1.5,1.5 L10.5,6 L1.5,10.5" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></marker></g>`;
}

const overlay = (cls: string, x: number, y: number, H: number, html: string) =>
  `<div class="loop-label ${cls}" style="left:${((100 * x) / W).toFixed(3)}%;top:${((100 * y) / H).toFixed(3)}%">${html}</div>`;

function stepHtml(s: Step, step: 'E' | 'M') {
  const body = s.math ? `\\(${s.math}\\)` : (s.text ?? '');
  return `<span class="ll-title ll-${step}">${s.title}</span><span class="ll-sub">${s.sub}</span><span class="ll-eq">${tex(body)}</span>`;
}

/** The diagram for one loop ('teaser', 'canon', 'exact', 'hard', 'nonw', 'match') as HTML. */
export function loopDiagram(key: string, label?: string): string {
  const cfg = LOOPS[key];
  if (!cfg) throw new Error(`no loop diagram ${key}`);
  const uid = 'lp-' + key;
  const H = cfg.tab ? 292 : 232;
  // Loop arrows: E -> M across the top, M -> E across the bottom (TikZ bend left).
  const t0 = { x: 292, y: 88 }, t1 = { x: 360, y: 26 }, t2 = { x: 428, y: 88 };
  const b0 = { x: 428, y: 152 }, b1 = { x: 360, y: 214 }, b2 = { x: 292, y: 152 };

  let tabArrow = '';
  if (cfg.tab) {
    const step = cfg.tab.step;
    const X = (x: number) => (step === 'M' ? W - x : x);
    const d = `M${X(110)},${H - 4} C${X(106)},${H - 62} ${X(18)},${152} ${X(62)},${132}`;
    tabArrow = `<g class="arr-${step}"><path d="${d}" fill="none" stroke="currentColor" stroke-width="1.3" marker-end="url(#${uid}-barb-${step})"/>
      <path d="${d}" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" filter="url(#${uid}-pencil)" opacity=".85"/></g>`;
  }

  let token = '';
  if (cfg.animate) {
    const loopD = `${qpath(t0, t1, t2)} L${b0.x},${b0.y} Q${b1.x},${b1.y} ${b2.x},${b2.y} Z`;
    token = `<circle class="loop-token" r="4.2" fill="#a51866" opacity=".85"><animateMotion dur="5.5s" repeatCount="indefinite" path="${loopD}"/></circle>`;
  }

  const svg = `<svg class="loop-svg" viewBox="0 0 ${W} ${H}" aria-hidden="true" focusable="false">
      <defs>
        <filter id="${uid}-pencil" x="-5%" y="-5%" width="110%" height="110%">
          <feTurbulence type="fractalNoise" baseFrequency="0.04" numOctaves="2" seed="${cfg.seeds[0]}" result="n"/>
          <feDisplacementMap in="SourceGraphic" in2="n" scale="2.4" xChannelSelector="R" yChannelSelector="G"/>
        </filter>
        ${barb(uid, 'E')}${barb(uid, 'M')}
      </defs>
      ${cloud(uid, E_C, cfg.seeds[0], 'E')}
      ${cloud(uid, M_C, cfg.seeds[1], 'M')}
      ${loopArrow(uid, t0, t1, t2, 'E')}
      ${loopArrow(uid, b0, b1, b2, 'M')}
      ${tabArrow}
      ${token}
    </svg>`;

  // The tray's tab, where the hand-drawn arrow into the modified step starts.
  const tabLabel = cfg.tab
    ? overlay(`ll-tab ll-tab-${cfg.tab.step}`, cfg.tab.step === 'M' ? W - 110 : 110, H - 11, H, cfg.tab.text)
    : '';
  const labels =
    tabLabel +
    // the clouds keep their light fill in both themes, so their labels keep the light palette (.on-paper)
    overlay('ll-cloud on-paper', E_C.x, E_C.y + 2, H, stepHtml(cfg.e, 'E')) +
    overlay('ll-cloud on-paper', M_C.x, M_C.y + 2, H, stepHtml(cfg.m, 'M')) +
    overlay('ll-flow', 360, 84, H, tex(`\\(${cfg.top}\\)`)) + // between the arcs, clear of both
    overlay('ll-flow', 360, 156, H, tex(`\\(${cfg.bottom}\\)`));

  const aria = label ?? `EM loop: the E-step (${cfg.e.sub}) passes its target to the M-step (${cfg.m.sub}), whose fitted policy becomes the next anchor.`;
  return `<div class="loop-diagram${cfg.tab ? ` has-tab tab-${cfg.tab.step}` : ''}" role="img" aria-label="${aria.replace(/"/g, '&quot;')}" style="aspect-ratio:${W} / ${H}">${svg}${labels}</div>`;
}
