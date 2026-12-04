// @ts-check
import { defineConfig } from 'astro/config';

// SITE_URL and BASE_PATH are optional, for serving under a sub-path (the Pages workflow sets them, e.g. /em-policy-optimization-survey/).
// Math is rendered by src/lib/math.ts (KaTeX at build time); the paper's text and method data come from
// src/generated/, which ../../sync_website.py writes from the paper's LaTeX source.
export default defineConfig({
  site: process.env.SITE_URL,
  base: process.env.BASE_PATH ?? '/',
  build: { inlineStylesheets: 'auto' },
});
