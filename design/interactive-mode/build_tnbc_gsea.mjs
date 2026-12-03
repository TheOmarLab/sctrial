import { resolve } from 'node:path';
// Run after build_tnbc_paired_rankings.py has written participant differences to a local scratch directory.
import { readFile, writeFile, readdir } from 'node:fs/promises';
import { join } from 'node:path';
import { gzipSync } from 'node:zlib';
import { runVisitSwapGsea } from '../../src/sctrial/interactive/atlas/paired-gsea.js';

const directory = process.argv[2];
if (!directory) throw Error('Supply the scratch directory created by build_tnbc_paired_rankings.py.');
const data = new URL('../../src/sctrial/interactive/atlas/data/', import.meta.url);
const gmt = await readFile(new URL('h.all.v2026.2.Hs.symbols.gmt', data), 'utf8');
const sets = gmt
  .trim()
  .split(/\r?\n/)
  .map((line) => {
    const [label, , ...members] = line.split('\t');
    return { id: 'Hs:h.all:' + label, label, members, source: 'MSigDB v2026.2.Hs · Hallmark' };
  });
const results = {};
for (const filename of (await readdir(directory)).filter((f) => f.endsWith('.json')).sort()) {
  const input = JSON.parse(await readFile(join(directory, filename), 'utf8'));
  if (!input.genes?.length || !input.deltas?.length)
    throw Error('Missing paired gene measurements in ' + filename);
  const key = input.population + '|' + input.arm;
  const { rows, parameters, audit } = runVisitSwapGsea(input, sets);
  results[key] = { rows, parameters, audit };
  console.log(key, input.participants, rows.length);
}
if (Object.keys(results).length !== 32) throw Error('Missing eligible public TNBC contrasts.');
await writeFile(
  resolve(directory, 'tnbc-hallmark-swaps.json.gz'),
  gzipSync(JSON.stringify(results), { level: 9 })
);
