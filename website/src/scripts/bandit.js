/* =========================================================================
   Interactive two-action bandit (the survey's worked example, survey/elbo_em.tex).

   Policy  pi_theta = (sigma(theta), 1 - sigma(theta)), one logit theta.
   Signal  S = (A1, A2) / alpha, optionally re-centred at the anchor
           (S = (A - E_{pi_k}[A]) / alpha, the "re-estimated advantage").
   Evidence  log p(O=1; theta) = log E_{a ~ pi_theta}[exp S(a)].
   Bound     ELBO(q, theta) = E_q[S] - KL(q || pi_theta)
                            = log p(O=1; theta) - KL(q || p_theta(a | O=1)).
   E-step    q <- p_theta(a | O=1), proportional to pi_theta * exp(S): its logit is
             theta + (A1 - A2) / alpha, and the bound becomes tight.
   M-step    theta <- argmax_theta ELBO(q, theta) = logit(q) (the bound is concave
             in theta and its gradient is q1 - sigma(theta)). A partial M-step moves a
             fraction lambda of the way, which cannot lower a concave function.

   Every probability is kept as a logit and evaluated with log-sigmoid and
   log-sum-exp so the numbers stay exact far into the tails.
   ========================================================================= */
(function (root) {
  'use strict';

  // ---------------------------------------------------------------- math core
  function softplus(x) { return x > 0 ? x + Math.log1p(Math.exp(-x)) : Math.log1p(Math.exp(x)); }
  function logsig(x) { return -softplus(-x); }
  function sig(x) { return x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x)); }
  function lse2(a, b) { const m = Math.max(a, b); return m + Math.log(Math.exp(a - m) + Math.exp(b - m)); }

  /** log E_{pi_theta}[exp S] for the signal S = (s1, s2). */
  function logEvidence(theta, s1, s2) { return lse2(logsig(theta) + s1, logsig(-theta) + s2); }
  /** logit of the E-step target q proportional to pi_theta * exp(S). */
  function posteriorLogit(theta, s1, s2) { return theta + (s1 - s2); }
  /** KL(Bern(sigma(eta)) || Bern(sigma(theta))), with 0 log 0 = 0. */
  function kl(eta, theta) {
    const p1 = sig(eta), p2 = sig(-eta);
    let k = 0;
    if (p1 > 0) k += p1 * (logsig(eta) - logsig(theta));
    if (p2 > 0) k += p2 * (logsig(-eta) - logsig(-theta));
    return k;
  }
  /** ELBO(q, theta) = E_q[S] - KL(q || pi_theta), q given by its logit eta. */
  function elbo(eta, theta, s1, s2) { return sig(eta) * s1 + sig(-eta) * s2 - kl(eta, theta); }
  /** E_{Bern(sigma(eta))}[A]. */
  function expect(eta, a1, a2) { return sig(eta) * a1 + sig(-eta) * a2; }

  const core = { softplus, logsig, sig, lse2, logEvidence, posteriorLogit, kl, elbo, expect };

  // Reproduce the numbers printed in the paper's example; returns a list of failures.
  function selfTest() {
    const fails = [];
    const near = (name, got, want, tol) => { if (!(Math.abs(got - want) <= tol)) fails.push(`${name}: ${got} vs ${want}`); };
    const s1 = 1, s2 = -1, th = -1.5;
    const q1 = posteriorLogit(th, s1, s2);
    near('q1(a1)', sig(q1), 0.62246, 5e-6);
    near('theta_{k+1}', q1, 0.5, 1e-12);
    near('log p(theta_k)', logEvidence(th, s1, s2), -0.22733629, 5e-9);
    near('ELBO(q1,theta_k) tight', elbo(q1, th, s1, s2), logEvidence(th, s1, s2), 1e-12);
    near('ELBO(q1,theta_{k+1})', elbo(q1, q1, s1, s2), 0.24491866, 5e-9);
    near('log p(theta_{k+1})', logEvidence(q1, s1, s2), 0.60481275, 5e-9);
    near('ELBO(q1,-0.4)', elbo(q1, -0.4, s1, s2), 0.14576700, 5e-8);
    near('log p(-0.4)', logEvidence(-0.4, s1, s2), 0.27088549, 5e-9);
    near('gain = alpha * Jeffreys', expect(q1, 1, -1) - expect(th, 1, -1), kl(q1, th) + kl(th, q1), 1e-12);
    for (const t of [-7, -0.4, 3]) {
      // log p(theta) = ELBO(q, theta) + KL(q || posterior at theta)
      near('identity@' + t, logEvidence(t, s1, s2), elbo(q1, t, s1, s2) + kl(q1, posteriorLogit(t, s1, s2)), 1e-12);
    }
    return fails;
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = Object.assign({ selfTest }, core);
    if (typeof document === 'undefined') return;   // Node (npm test): the self-test only
  }

  // ---------------------------------------------------------------- UI
  const fmt = (x, d = 4) => {
    if (!Number.isFinite(x)) return '—';
    const v = Math.abs(x) < 0.5 * Math.pow(10, -d) ? 0 : x;
    return (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
  };
  const fmtp = (x, d = 3) => x.toFixed(d);
  const TOL = 1e-12;
  const COL = { lik: '#1f3f99', bnd: '#a51866', grid: '#e7eaf0', axis: '#9aa3af', ink: '#1f2733', muted: '#5b6675' };

  function init(el) {
    const $ = sel => el.querySelector(sel);
    const ui = {
      a1: $('#bd-a1'), a2: $('#bd-a2'), al: $('#bd-alpha'), th0: $('#bd-theta0'), lam: $('#bd-lambda'),
      a1v: $('#bd-a1-v'), a2v: $('#bd-a2-v'), alv: $('#bd-alpha-v'), th0v: $('#bd-theta0-v'), lamv: $('#bd-lambda-v'),
      mode: el.querySelectorAll('input[name="bd-mode"]'),
      bE: $('#bd-estep'), bM: $('#bd-mstep'), bP: $('#bd-partial'), bRun: $('#bd-run'), bReset: $('#bd-reset'), bPaper: $('#bd-paper'),
      plot: $('#bd-plot'), bars: $('#bd-bars'), log: $('#bd-log'), read: $('#bd-readout'), status: $('#bd-status'),
    };

    let st;            // state
    let runTimer = null;

    function params() {
      return { A1: +ui.a1.value, A2: +ui.a2.value, alpha: +ui.al.value, theta0: +ui.th0.value,
        mode: [...ui.mode].find(r => r.checked).value };
    }
    function reset() {
      stopRun();
      const p = params();
      st = Object.assign(p, {
        theta: p.theta0,
        anchor: p.theta0,      // where the signal was last estimated
        c: 0,                  // re-centring of the signal, E_{pi_anchor}[A] / alpha
        eta: null,             // logit of the current E-step target q
        etaAnchor: null,       // anchor at which q was built
        prev: null,            // previous (eta, c) for the faded curves
        hist: [{ theta: p.theta0, kind: 'start' }],
        rows: [],
        iter: 0,
      });
      if (st.mode === 'reest') st.c = expect(st.theta, st.A1, st.A2) / st.alpha;
      syncLabels();
      draw();
    }
    function s() { return [st.A1 / st.alpha - st.c, st.A2 / st.alpha - st.c]; }
    function ev(theta) { const [a, b] = s(); return logEvidence(theta, a, b); }
    function bound(eta, theta, c) {
      const cc = c === undefined ? st.c : c;
      return elbo(eta, theta, st.A1 / st.alpha - cc, st.A2 / st.alpha - cc);
    }
    function ret(theta) { return expect(theta, st.A1, st.A2); }

    // ---- steps ---------------------------------------------------------
    function eStep() {
      const before = st.eta === null ? null : bound(st.eta, st.theta);
      const evBefore = ev(st.theta);
      const cOld = st.c;
      if (st.mode === 'reest') st.c = expect(st.theta, st.A1, st.A2) / st.alpha;
      st.prev = st.eta === null ? null : { eta: st.eta, c: cOld };
      const [a, b] = s();
      st.eta = posteriorLogit(st.theta, a, b);
      st.etaAnchor = st.theta;
      st.anchor = st.theta;
      st.iter += 1;
      const after = bound(st.eta, st.theta);
      const tight = Math.abs(after - ev(st.theta)) <= 1e-10;
      let msg;
      if (st.mode === 'reest') {
        msg = `Signal re-estimated at the anchor, \\(\\mathbb{E}_{\\pi_k}[A]=${fmt(st.c * st.alpha, 4)}\\). ` +
          `Target \\(q=(${fmtp(sig(st.eta))},\\,${fmtp(sig(-st.eta))})\\); bound tight at ${fmt(after)}` +
          (before === null ? '.' : ` (this iteration's evidence; the previous one read ${fmt(evBefore)} here).`);
      } else {
        msg = `Target \\(q=(${fmtp(sig(st.eta))},\\,${fmtp(sig(-st.eta))})\\). Bound raised at fixed \\(\\theta\\)` +
          (before === null ? ` to ${fmt(after)}` : ` from ${fmt(before)} to ${fmt(after)}`) + ', touching the evidence.';
      }
      const ok = tight && (before === null || st.mode === 'reest' || after >= before - TOL);
      push('E', msg, ok);
      st.hist.push({ theta: st.theta, kind: 'E' });
    }
    function mStep(lambda) {
      if (st.eta === null) return;
      const t0 = st.theta;
      const t1 = lambda >= 1 ? st.eta : t0 + lambda * (st.eta - t0);
      const b0 = bound(st.eta, t0), b1 = bound(st.eta, t1);
      const e0 = ev(t0), e1 = ev(t1), r0 = ret(t0), r1 = ret(t1);
      st.theta = t1;
      const ok = b1 >= b0 - TOL && e1 >= e0 - TOL;
      const what = lambda >= 1 ? 'Exact projection' : `Partial ascent (\\(\\lambda=${(+lambda).toFixed(2)}\\))`;
      const msg = `${what}: \\(\\theta\\) ${fmt(t0, 3)} → ${fmt(t1, 3)}. ` +
        `ELBO ${fmt(b0)} → ${fmt(b1)}, evidence ${fmt(e0)} → ${fmt(e1)}, return \\(\\mathbb{E}_\\pi[A]\\) ${fmt(r0)} → ${fmt(r1)}.`;
      push(lambda >= 1 ? 'M' : 'm', msg, ok);
      st.hist.push({ theta: t1, kind: lambda >= 1 ? 'M' : 'partial' });
    }
    function push(kind, msg, ok) {
      st.rows.push({ kind, msg, ok, iter: st.iter });
      draw();
    }

    // ---- auto run --------------------------------------------------------
    function stopRun() {
      if (runTimer) { clearTimeout(runTimer); runTimer = null; }
      if (ui.bRun) { ui.bRun.textContent = 'Run 3 iterations'; ui.bRun.setAttribute('aria-pressed', 'false'); }
    }
    function run() {
      if (runTimer) { stopRun(); return; }
      let n = 0;
      ui.bRun.textContent = 'Stop';
      ui.bRun.setAttribute('aria-pressed', 'true');
      const tick = () => {
        if (n >= 6) { stopRun(); return; }
        if (n % 2 === 0) eStep(); else mStep(1);
        n += 1;
        runTimer = setTimeout(tick, 750);
      };
      tick();
    }

    // ---- drawing -----------------------------------------------------------
    function syncLabels() {
      ui.a1v.textContent = (+ui.a1.value).toFixed(1);
      ui.a2v.textContent = (+ui.a2.value).toFixed(1);
      ui.alv.textContent = (+ui.al.value).toFixed(2);
      ui.th0v.textContent = (+ui.th0.value).toFixed(1);
      ui.lamv.textContent = (+ui.lam.value).toFixed(2);
    }

    function niceStep(range, target) {
      const raw = range / target;
      const p = Math.pow(10, Math.floor(Math.log10(raw)));
      const m = raw / p;
      return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
    }

    function draw() {
      drawPlot();
      drawBars();
      drawReadout();
      drawLog();
      ui.bM.disabled = st.eta === null;
      ui.bP.disabled = st.eta === null;
      // The log and status lines carry math; the page renders it with KaTeX (window.renderMathIn).
      if (root.renderMathIn) root.renderMathIn([ui.log, ui.status]);
    }

    function drawPlot() {
      const Wd = 640, Ht = 360, L = 50, R = 14, T = 14, B = 40;
      const thetas = st.hist.map(h => h.theta).concat([st.theta]);
      if (st.eta !== null) thetas.push(st.eta);
      let x0 = Math.min(-6, ...thetas.map(t => t - 1));
      let x1 = Math.max(6, ...thetas.map(t => t + 1));
      x0 = Math.max(x0, -40); x1 = Math.min(x1, 40);
      const N = 240;
      const xs = Array.from({ length: N + 1 }, (_, i) => x0 + (x1 - x0) * i / N);
      const evs = xs.map(ev);
      let y0 = Math.min(...evs), y1 = Math.max(...evs);
      if (st.eta !== null) {
        y0 = Math.min(y0, bound(st.eta, st.theta), ...st.hist.map(h => bound(st.eta, h.theta)).filter(v => v > y0 - 3 * (y1 - y0 + 1)));
      }
      const pad = Math.max(0.25, 0.12 * (y1 - y0));
      y0 -= pad; y1 += pad;
      const X = t => L + (t - x0) / (x1 - x0) * (Wd - L - R);
      const Y = v => T + (y1 - v) / (y1 - y0) * (Ht - T - B);
      const path = (f) => {
        let d = '', pen = false;
        for (const t of xs) {
          const v = f(t);
          if (!Number.isFinite(v)) { pen = false; continue; }
          d += (pen ? 'L' : 'M') + X(t).toFixed(2) + ',' + Y(Math.max(v, y0 - 10 * (y1 - y0))).toFixed(2);
          pen = true;
        }
        return d;
      };

      let g = '';
      // grid and ticks
      const xs_ = niceStep(x1 - x0, 8), ys_ = niceStep(y1 - y0, 6);
      for (let t = Math.ceil(x0 / xs_) * xs_; t <= x1 + 1e-9; t += xs_) {
        g += `<line x1="${X(t)}" x2="${X(t)}" y1="${T}" y2="${Ht - B}" stroke="${COL.grid}"/>`;
        g += `<text x="${X(t)}" y="${Ht - B + 14}" class="bd-tick" text-anchor="middle">${Math.abs(t) < 1e-9 ? 0 : +t.toFixed(2)}</text>`;
      }
      for (let v = Math.ceil(y0 / ys_) * ys_; v <= y1 + 1e-9; v += ys_) {
        g += `<line x1="${L}" x2="${Wd - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="${COL.grid}"/>`;
        g += `<text x="${L - 6}" y="${Y(v) + 4}" class="bd-tick" text-anchor="end">${Math.abs(v) < 1e-9 ? 0 : +v.toFixed(2)}</text>`;
      }
      if (y0 < 0 && y1 > 0) g += `<line x1="${L}" x2="${Wd - R}" y1="${Y(0)}" y2="${Y(0)}" stroke="${COL.axis}" stroke-width="1"/>`;
      g += `<text x="${Wd - R}" y="${Ht - 6}" class="bd-axis" text-anchor="end">θ (logit of action 1)</text>`;

      let curves = '';
      // previous bound and, with a re-estimated signal, the previous evidence curve
      if (st.prev) {
        curves += `<path d="${path(t => bound(st.prev.eta, t, st.prev.c))}" fill="none" stroke="${COL.bnd}" stroke-width="1.6" opacity=".28"/>`;
        if (st.mode === 'reest' && Math.abs(st.prev.c - st.c) > 1e-12) {
          const cPrev = st.prev.c;
          curves += `<path d="${path(t => logEvidence(t, st.A1 / st.alpha - cPrev, st.A2 / st.alpha - cPrev))}" fill="none" stroke="${COL.lik}" stroke-width="2" stroke-dasharray="5 4" opacity=".35"/>`;
        }
      }
      if (st.eta !== null) {
        curves += `<path d="${path(t => bound(st.eta, t))}" fill="none" stroke="${COL.bnd}" stroke-width="2.2"/>`;
        // marker at the bound's maximiser theta* = logit(q)
        if (st.eta >= x0 && st.eta <= x1) {
          curves += `<line x1="${X(st.eta)}" x2="${X(st.eta)}" y1="${Y(bound(st.eta, st.eta))}" y2="${Ht - B}" stroke="${COL.bnd}" stroke-dasharray="2 3" opacity=".6"/>`;
          curves += `<text x="${X(st.eta) + 4}" y="${Ht - B - 6}" class="bd-note" fill="${COL.bnd}">argmax of the bound</text>`;
        }
      }
      curves += `<path d="${path(ev)}" fill="none" stroke="${COL.lik}" stroke-width="3"/>`;

      // gap at the current theta
      let marks = '';
      const xt = X(st.theta), yev = Y(ev(st.theta));
      marks += `<line x1="${xt}" x2="${xt}" y1="${T}" y2="${Ht - B}" stroke="${COL.ink}" stroke-dasharray="1 3" opacity=".55"/>`;
      if (st.eta !== null) {
        const yb = Y(bound(st.eta, st.theta));
        if (Math.abs(yb - yev) > 6) {
          marks += `<line x1="${xt + 8}" x2="${xt + 8}" y1="${yev + 3}" y2="${yb - 3}" stroke="${COL.muted}" stroke-width="1.2" marker-start="url(#bd-tip)" marker-end="url(#bd-tip)"/>`;
          marks += `<text x="${xt + 14}" y="${(yev + yb) / 2 + 4}" class="bd-note">gap = KL(q ‖ pθ(a | O))</text>`;
        }
        marks += `<circle cx="${xt}" cy="${yb}" r="4.5" fill="#fff" stroke="${COL.bnd}" stroke-width="2"/>`;
      }
      // iterates: filled on the evidence after exact steps, hollow on the bound after partial ones
      let k = 0;
      st.hist.forEach((h, i) => {
        if (h.kind === 'E') return;
        const cx = X(h.theta);
        if (h.kind === 'partial') {
          marks += `<circle cx="${cx}" cy="${Y(ev(h.theta))}" r="3.2" fill="${COL.lik}" opacity=".45"/>`;
        } else {
          marks += `<circle cx="${cx}" cy="${Y(ev(h.theta))}" r="4.6" fill="${COL.lik}"/>`;
          const show = i >= st.hist.length - 7;
          if (show) marks += `<text x="${cx}" y="${Ht - B + 28}" class="bd-tick bd-iter" text-anchor="middle">θ${sub(k)}</text>`;
          k += 1;
        }
      });
      marks += `<circle cx="${xt}" cy="${yev}" r="6.5" fill="none" stroke="${COL.lik}" stroke-width="2"/>`;

      // legend
      const leg = `
        <g transform="translate(${L + 10},${T + 8})" class="bd-legend">
          <rect x="-6" y="-6" width="250" height="${st.prev ? 62 : 46}" rx="6" fill="#fff" opacity=".88"/>
          <line x1="0" x2="26" y1="6" y2="6" stroke="${COL.lik}" stroke-width="3"/><text x="32" y="10">log p(O=1; θ), the evidence</text>
          <line x1="0" x2="26" y1="24" y2="24" stroke="${COL.bnd}" stroke-width="2.2"/><text x="32" y="28">ELBO(q, θ) at the current target q</text>
          ${st.prev ? `<line x1="0" x2="26" y1="42" y2="42" stroke="${COL.bnd}" stroke-width="1.6" opacity=".3"/><text x="32" y="46">the previous target's bound</text>` : ''}
        </g>`;

      ui.plot.innerHTML = `
        <svg viewBox="0 0 ${Wd} ${Ht}" role="img" aria-label="Evidence and evidence lower bound as functions of theta">
          <defs>
            <marker id="bd-tip" viewBox="0 0 10 10" refX="5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="${COL.muted}"/></marker>
            <clipPath id="bd-clip"><rect x="${L}" y="${T}" width="${Wd - L - R}" height="${Ht - T - B}"/></clipPath>
          </defs>
          ${g}
          <g clip-path="url(#bd-clip)">${curves}${marks}</g>
          ${leg}
        </svg>`;
    }

    function sub(n) { return String(n).split('').map(d => '₀₁₂₃₄₅₆₇₈₉'[+d]).join(''); }

    function drawBars() {
      const [a, b] = s();
      const post = posteriorLogit(st.theta, a, b);
      const rows = [
        ['policy πθ', st.theta, 'bd-bar-pi'],
        ['target q', st.eta, 'bd-bar-q'],
        ['posterior pθ(a | O=1)', post, 'bd-bar-post'],
      ];
      ui.bars.innerHTML = rows.map(([lab, logit, cls]) => {
        if (logit === null) return `<div class="bd-bar-row"><span class="bd-bar-lab">${lab}</span><span class="bd-bar-empty">run an E-step</span></div>`;
        const p = sig(logit);
        return `<div class="bd-bar-row"><span class="bd-bar-lab">${lab}</span>
          <span class="bd-bar ${cls}"><span class="bd-bar-a1" style="width:${(100 * p).toFixed(2)}%"></span></span>
          <span class="bd-bar-num">${fmtp(p)} / ${fmtp(sig(-logit))}</span></div>`;
      }).join('');
    }

    function drawReadout() {
      const [a, b] = s();
      const e = ev(st.theta);
      const set = (k, v) => { const n = ui.read.querySelector(`[data-k="${k}"]`); if (n) n.textContent = v; };
      set('theta', fmt(st.theta, 4));
      set('ev', fmt(e));
      set('ret', fmt(ret(st.theta)));
      if (st.eta === null) {
        ['elbo', 'gap', 'gap2', 'gain', 'jeff'].forEach(k => set(k, '—'));
      } else {
        const bd = bound(st.eta, st.theta);
        set('elbo', fmt(bd));
        set('gap', fmt(e - bd));
        set('gap2', fmt(kl(st.eta, posteriorLogit(st.theta, a, b))));
        const th = st.etaAnchor;
        set('gain', fmt(expect(st.eta, st.A1, st.A2) - expect(th, st.A1, st.A2)));
        set('jeff', fmt(st.alpha * (kl(st.eta, th) + kl(th, st.eta))));
      }
      ui.status.innerHTML = st.mode === 'reest'
        ? 'Re-estimated signal \\(\\hat A=A-\\mathbb{E}_{\\pi_k}[A]\\): every E-step shifts the evidence curve by a constant, so the per-iteration guarantee does not chain.'
        : 'Fixed signal \\(A\\), as with a frozen reward: every step ascends the same evidence, which therefore never decreases.';
    }

    function drawLog() {
      if (!st.rows.length) {
        ui.log.innerHTML = '<li class="bd-log-empty">Press <strong>E-step</strong> to build the first target.</li>';
        return;
      }
      ui.log.innerHTML = st.rows.slice(-8).map(r => {
        const tag = r.kind === 'E' ? 'E' : 'M';
        return `<li class="bd-log-${tag}"><span class="bd-log-tag">${r.kind === 'm' ? 'M½' : tag}<sub>${r.iter}</sub></span>
          <span class="bd-log-msg">${r.msg}</span><span class="bd-log-ok ${r.ok ? 'ok' : 'warn'}" title="${r.ok ? 'monotone, as the theory says' : 'check failed'}">${r.ok ? '✓' : '!'}</span></li>`;
      }).join('');
      ui.log.scrollTop = ui.log.scrollHeight;
    }

    // ---- wiring ---------------------------------------------------------------
    [ui.a1, ui.a2, ui.al, ui.th0].forEach(inp => inp.addEventListener('input', () => { syncLabels(); reset(); }));
    ui.lam.addEventListener('input', syncLabels);
    ui.mode.forEach(r => r.addEventListener('change', reset));
    ui.bE.addEventListener('click', () => { stopRun(); eStep(); });
    ui.bM.addEventListener('click', () => { stopRun(); mStep(1); });
    ui.bP.addEventListener('click', () => { stopRun(); mStep(+ui.lam.value); });
    ui.bRun.addEventListener('click', run);
    ui.bReset.addEventListener('click', reset);
    ui.bPaper.addEventListener('click', () => {
      ui.a1.value = 1; ui.a2.value = -1; ui.al.value = 1; ui.th0.value = -1.5; ui.lam.value = 0.55;
      [...ui.mode].forEach(r => { r.checked = r.value === 'fixed'; });
      syncLabels(); reset();
    });

    const fails = selfTest();
    if (fails.length) console.warn('[bandit] self-test failed:', fails);
    reset();
  }

  root.initBandit = function () {
    const el = document.getElementById('bandit-demo');
    if (el) init(el);
  };
})(typeof window !== 'undefined' ? window : globalThis);
