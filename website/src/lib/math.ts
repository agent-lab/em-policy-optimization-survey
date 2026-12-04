// TeX to KaTeX HTML, at build time. Content keeps MathJax-style delimiters, \( .. \) inline and \[ .. \] display,
// so the generated paper text and the hand-written HTML can be read and diffed as plain HTML. \class{anch|tilt|proj}{..}
// (the paper's anchor / tilt / projection colour key) becomes a span with that class.
import katex from 'katex';
import { MACROS } from './math-macros';

const failures = new Set<string>();

const unescape = (t: string) => t.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');

export function math(t: string, display = false): string {
  const src = unescape(t).trim();
  try {
    return katex.renderToString(src, {
      displayMode: display,
      throwOnError: true,
      output: 'html',
      strict: 'ignore',
      trust: (ctx) => ctx.command === '\\htmlClass',
      macros: { ...MACROS },
    });
  } catch (e) {
    if (!failures.has(src)) {
      failures.add(src);
      console.warn(`[math] KaTeX could not render: ${src}\n  ${(e as Error).message}`);
    }
    return `<code class="tex-error">${t}</code>`;
  }
}

/** Render every \( .. \) and \[ .. \] in an HTML string. */
export function tex(html: string): string {
  return html
    .replace(/\\\[([\s\S]+?)\\\]/g, (_, t: string) => math(t, true))
    .replace(/\\\(([\s\S]+?)\\\)/g, (_, t: string) => math(t));
}
