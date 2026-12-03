import { openH5ad } from './h5-reader.js';
import { createPairedRankingSession } from './study-builder.js';
import { runPrerankedGSEA, gseaCurve } from './preranked-gsea.js';
import { runParticipantGsea } from './paired-gsea.js';

export function analysisWorker() {
  let session, cachedKey, ranking, lastSets, lastWeight;
  async function run({ file, config, params }, onProgress) {
    const { analysisScope = 'cellType', population, arm, nullModel, sets } = params;
    const independent = params.contrastSpec?.design === 'independent';
    if (![independent ? 'independent' : 'paired', 'preranked'].includes(nullModel)) throw Error('Choose a GSEA permutation method.');
    const key = JSON.stringify([analysisScope, population, params.populationLabel, arm, params.armValue, params.fieldScope, params.contrastSpec]);
    if (!ranking || key !== cachedKey) {
      onProgress(independent ? 'Preparing participants in each contrast group…' : 'Preparing gene ranks for participants measured at both levels…');
      if (!file) throw Error('Open the source H5AD to run gene set enrichment.');
      if (!session) session = await createPairedRankingSession(await openH5ad(file), config);
      ranking = await session.pairedRanking(
        {
          analysisScope, population, populationLabel: params.populationLabel, arm,
          armValue: params.armValue, contrastSpec: params.contrastSpec, fieldScope: params.fieldScope, includeArtifacts: config.includeArtifacts
        },
        onProgress
      );
      cachedKey = key;
    } else onProgress('Using cached participant-level gene ranks…');
    const { genes, deltas, participantMeans, ...contrast } = ranking;
    contrast.rankedGenes = genes.length;
    if (!independent) contrast.unpairedParticipants =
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
    if (nullModel !== 'preranked') result = runParticipantGsea(ranking, sets, options);
    else result = await runPrerankedGSEA(genes, sets, options);
    onProgress('Preparing completed pathway results…');
    result.parameters = {
      ...result.parameters, nullModel, requestedPermutations: options.permutations,
      fdrFamily: 'Tested gene sets within this scope and contrast, separately by NES sign.'
    };
    lastSets = new Map(sets.map((s) => [s.id, s]));
    lastWeight = options.weight;
    const ranked = { genes: genes.map(row => row.gene), scores: Float64Array.from(genes, row => row.score) };
    return { ...result, contrast, ranking: ranked };
  }
  function detail(id) {
    const set = lastSets?.get(id);
    if (!set || !ranking) throw Error('Rerun the analysis to inspect this gene set.');
    return gseaCurve(ranking.genes, set, { weight: lastWeight });
  }
  return { run, detail };
}
