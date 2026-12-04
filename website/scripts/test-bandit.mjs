// `npm test`: the two-action bandit's self-test, which reproduces the numbers printed in the paper's example.
// bandit.js is a classic script (it exports through `module` when there is one), so it runs here in a sandbox.
import { readFileSync } from 'node:fs';
import vm from 'node:vm';

const module = { exports: {} };
vm.runInNewContext(readFileSync(new URL('../src/scripts/bandit.js', import.meta.url), 'utf8'), { module, Math, Number, console, globalThis: {} });
const fails = module.exports.selfTest();
console.log(fails.length ? fails : 'bandit self-test: ok, the paper’s numbers reproduce');
process.exit(fails.length ? 1 : 0);
