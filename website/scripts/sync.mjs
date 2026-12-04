// Runs before `npm run dev` and `npm run build`: regenerates src/generated/ from the paper with ../../sync_website.py
// when the paper's source is next to the site (the private repository). Where it is not (the public repository),
// the committed src/generated/ files are used as they are.
import { existsSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { dirname, resolve } from 'node:path';

const here = dirname(fileURLToPath(import.meta.url));
const script = resolve(here, '../../../sync_website.py');
const paper = resolve(here, '../../../survey/survey.tex');
if (!existsSync(script) || !existsSync(paper)) {
  console.log('sync: no paper source next to the site; using the committed src/generated/');
  process.exit(0);
}
const r = spawnSync('python3', [script, '--out', resolve(here, '../src/generated')], { stdio: 'inherit' });
process.exit(r.status ?? 1);
