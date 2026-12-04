// Page behaviour. Everything is rendered at build time; this script adds the timeline's filters and search, the
// method drawer (its content is a <template> per method), the header (reading progress, current section, contents),
// the theme toggle, the BibTeX copy button, and the two-action bandit.
import '../scripts/bandit.js';

declare global {
  interface Window { initBandit?: () => void; renderMathIn?: (els: Element[]) => void }
}

const FAMS = ['canon', 'exact', 'hard', 'nonw', 'match'];

/* ---- Timeline: show or hide a family, and search ---------------------------------------------------------------- */
function wireFilters() {
  const buttons = [...document.querySelectorAll<HTMLButtonElement>('#legend button')];
  const search = document.getElementById('tl-search') as HTMLInputElement | null;
  const status = document.getElementById('tl-status');
  const chips = [...document.querySelectorAll<HTMLElement>('.chip')];
  const active = new Set(FAMS);
  const apply = () => {
    const q = (search?.value ?? '').trim().toLowerCase();
    let shown = 0;
    for (const c of chips) {
      const on = active.has(c.dataset.fam!) && (!q || c.dataset.search!.includes(q));
      c.classList.toggle('dim', !on);
      if (on) shown++;
    }
    if (status) status.textContent = `${shown} of ${chips.length} shown`;
  };
  for (const btn of buttons) {
    btn.addEventListener('click', () => {
      const fam = btn.dataset.fam!;
      // A click on the only family shown shows them all; a click while all are shown isolates that family.
      if (active.has(fam) && active.size === 1) FAMS.forEach((f) => active.add(f));
      else if (active.size === FAMS.length) { active.clear(); active.add(fam); }
      else if (active.has(fam)) active.delete(fam);
      else active.add(fam);
      buttons.forEach((b) => b.setAttribute('aria-pressed', String(active.has(b.dataset.fam!))));
      apply();
    });
  }
  search?.addEventListener('input', apply);
}

/* ---- Method drawer ------------------------------------------------------------------------------------------------- */
const drawer = document.getElementById('drawer') as HTMLElement;
let lastFocus: HTMLElement | null = null;

function openDrawer(id: string, from?: Element | null) {
  const tpl = document.querySelector<HTMLTemplateElement>(`template[data-method="${CSS.escape(id)}"]`);
  if (!tpl || !drawer) return;
  lastFocus = (from as HTMLElement) ?? (document.activeElement as HTMLElement);
  const body = drawer.querySelector('.drawer-body')!;
  body.replaceChildren(tpl.content.cloneNode(true));
  body.querySelectorAll('[data-close]').forEach((a) => a.addEventListener('click', closeDrawer));
  drawer.hidden = false;
  requestAnimationFrame(() => drawer.classList.add('is-open'));
  document.body.classList.add('drawer-open');
  drawer.querySelector<HTMLElement>('.drawer-close')!.focus();
  const hash = '#method=' + encodeURIComponent(id);
  if (location.hash !== hash) history.replaceState(null, '', hash);
}

function closeDrawer() {
  if (!drawer || drawer.hidden) return;
  drawer.classList.remove('is-open');
  document.body.classList.remove('drawer-open');
  setTimeout(() => { drawer.hidden = true; }, 220);
  if (location.hash.startsWith('#method=')) history.replaceState(null, '', location.pathname + location.search);
  lastFocus?.focus({ preventScroll: true });
}

function wireDrawer() {
  drawer.querySelector('.drawer-close')!.addEventListener('click', closeDrawer);
  drawer.querySelector('.drawer-backdrop')!.addEventListener('click', closeDrawer);
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape') closeDrawer(); });
  document.addEventListener('click', (e) => {
    const t = e.target as Element;
    const trigger = t.closest<HTMLElement>('.chip, .mcard, .linkish');
    if (trigger?.dataset.id) { openDrawer(trigger.dataset.id, trigger); return; }
    // In-text links of the form #method=NAME.
    const a = t.closest<HTMLAnchorElement>('a[href^="#method="]');
    if (a) { e.preventDefault(); openDrawer(decodeURIComponent(a.getAttribute('href')!.slice(8)), a); }
  });
  const fromHash = () => { if (location.hash.startsWith('#method=')) openDrawer(decodeURIComponent(location.hash.slice(8))); };
  addEventListener('hashchange', fromHash);
  fromHash();
}

/* ---- Header: border once scrolled, reading progress, the current section, the contents -------------------------------- */
function wireHeader() {
  const header = document.getElementById('site-header')!;
  const progress = document.getElementById('progress')!;
  const current = document.getElementById('current-section')!;
  const menu = document.getElementById('toc-menu') as HTMLDetailsElement | null;
  const heads = [...document.querySelectorAll<HTMLElement>('.sec-head[id], #abstract, #notebooks')];
  const tocLinks = new Map([...document.querySelectorAll<HTMLAnchorElement>('[data-toc]')].map((a) => [a.dataset.toc!, a]));

  menu?.querySelectorAll('a').forEach((a) => a.addEventListener('click', () => { menu.open = false; }));
  document.addEventListener('click', (e) => { if (menu?.open && !menu.contains(e.target as Node)) menu.open = false; });

  let ticking = false;
  const onScroll = () => {
    ticking = false;
    header.classList.toggle('scrolled', scrollY > 80);
    const max = document.documentElement.scrollHeight - innerHeight;
    progress.style.width = `${max > 0 ? Math.min(100, (scrollY / max) * 100) : 0}%`;
    let active: HTMLElement | null = null;
    for (const h of heads) { if (h.getBoundingClientRect().top < 160) active = h; else break; }
    if (active) {
      const title = active.id === 'abstract' ? 'Abstract' : active.id === 'notebooks' ? 'Notebooks' : [...active.querySelector('h2')!.childNodes]
        .filter((c) => !(c instanceof HTMLElement && c.classList.contains('anchor'))).map((c) => c.textContent).join('').trim();
      current.textContent = title;
    } else current.textContent = '';
    tocLinks.forEach((a) => a.classList.remove('active'));
    if (active) tocLinks.get(active.id)?.classList.add('active');
  };
  addEventListener('scroll', () => { if (!ticking) { ticking = true; requestAnimationFrame(onScroll); } }, { passive: true });
  addEventListener('resize', onScroll);
  onScroll();
}

/* ---- Theme ------------------------------------------------------------------------------------------------------- */
function wireTheme() {
  const root = document.documentElement;
  document.getElementById('theme-toggle')?.addEventListener('click', () => {
    const dark = root.dataset.theme ? root.dataset.theme === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.dataset.theme = dark ? 'light' : 'dark';
    try { localStorage.setItem('theme', root.dataset.theme); } catch {}
  });
}

/* ---- BibTeX -------------------------------------------------------------------------------------------------------- */
function wireCopy() {
  const btn = document.getElementById('copy-bibtex');
  const block = document.getElementById('bibtex-block');
  if (!btn || !block) return;
  btn.addEventListener('click', async () => {
    const label = btn.querySelector('span')!;
    try { await navigator.clipboard.writeText(block.textContent!.trim()); label.textContent = 'Copied'; }
    catch { label.textContent = 'Select and copy'; }
    setTimeout(() => { label.textContent = 'Copy'; }, 1800);
  });
}

/* ---- The bandit: its log and status lines are written as you step, so their math is rendered here ---------------- */
function wireBandit() {
  if (!document.getElementById('bandit-demo') || !window.initBandit) return;
  let render: ((els: Element[]) => void) | null = null;
  let pending: Element[] = [];
  window.renderMathIn = (els) => { if (render) render(els); else pending.push(...els); };
  Promise.all([import('katex/contrib/auto-render'), import('../lib/math-macros')]).then(([mod, { MACROS }]) => {
    const renderMathInElement = mod.default;
    render = (els) => els.forEach((el) => renderMathInElement(el as HTMLElement, {
      delimiters: [{ left: '\\(', right: '\\)', display: false }],
      throwOnError: false, output: 'html', strict: 'ignore', macros: { ...MACROS },
    }));
    render(pending);
    pending = [];
  });
  window.initBandit();
}

wireFilters();
wireDrawer();
wireHeader();
wireTheme();
wireCopy();
wireBandit();
