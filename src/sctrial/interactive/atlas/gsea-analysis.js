import { openH5ad } from './h5-reader.js';
import { createPairedRankingSession } from './study-builder.js';
import { runPrerankedGSEA, gseaCurve } from './preranked-gsea.js';
import { runVisitSwapGsea } from './paired-gsea.js';

export function analysisWorker() {
  let session, cachedKey, ranking, lastSets, lastWeight;
  async function run({ file, config, params }, onProgress) {
    const { population, arm, nullModel, sets } = params;
    if (!['paired', 'preranked'].includes(nullModel)) throw Error('Choose a GSEA permutation method.');
    const key = JSON.stringify([population, arm, params.fieldScope]);
    if (!ranking || key !== cachedKey) {
      onProgress('Preparing gene ranks for participants measured at both visits…');
      if (!file) throw Error('Open the source H5AD to run paired gene set enrichment.');
      if (!session) session = await createPairedRankingSession(await openH5ad(file), config);
      ranking = await session.pairedRanking(
        { population, arm, fieldScope: params.fieldScope, includeArtifacts: config.includeArtifacts },
        onProgress
      );
      cachedKey = key;
    }
    const { genes, deltas, ...contrast } = ranking;
    contrast.rankedGenes = genes.length;
    contrast.unpairedParticipants =
      contrast.availableParticipants.pre + contrast.availableParticipants.post - 2 * contrast.participants;
    const options = {
      weight: params.weight ?? 1,
      minSize: params.minSize ?? 15,
      maxSize: params.maxSize ?? 500,
      seed: params.seed ?? 1729,
      permutations: params.permutations ?? 1000,
      onProgress
    };
    let result;
    if (nullModel === 'paired') result = runVisitSwapGsea(ranking, sets, options);
    else result = await runPrerankedGSEA(genes, sets, options);
    result.parameters = { ...result.parameters, nullModel, requestedPermutations: options.permutations };
    lastSets = new Map(sets.map((s) => [s.id, s]));
    lastWeight = options.weight;
    return { ...result, contrast };
  }
  function detail(id) {
    const set = lastSets?.get(id);
    if (!set || !ranking) throw Error('Rerun the analysis to inspect this gene set.');
    return gseaCurve(ranking.genes, set, { weight: lastWeight });
  }
  return { run, detail };
}
