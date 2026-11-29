import { openH5ad } from './h5-reader.js';
import { createPairedRankingSession } from './study-builder.js';
import { runPrerankedGSEA, gseaCurve } from './preranked-gsea.js';
import { runVisitSwapGsea } from './paired-gsea.js';

async function publicAsset(url) {
  const response = await fetch(url);
  if (!response.ok) throw Error('The public example GSEA data could not be opened.');
  // Static hosts can serve this asset as gzip bytes or decode Content-Encoding in transit.
  const bytes = new Uint8Array(await response.arrayBuffer());
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const decoded = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(decoded).json();
  }
  return JSON.parse(new TextDecoder().decode(bytes));
}

// Each analysis worker belongs to a single opened H5AD or the published example.
export function analysisWorker() {
  let session, cachedKey, ranking, lastSets, lastWeight, catalog, savedResults;
  async function run({ file, config, params }, onProgress) {
    const { population, arm, nullModel, sets, collectionId } = params;
    if (!['paired', 'preranked'].includes(nullModel)) throw Error('Choose a GSEA permutation method.');
    const key = JSON.stringify([population, arm]);
    if (!ranking || key !== cachedKey) {
      onProgress('Preparing gene ranks for participants measured at both visits…');
      if (file) {
        if (!session) session = await createPairedRankingSession(await openH5ad(file), config);
        ranking = await session.pairedRanking(
          { population, arm, includeArtifacts: config.includeArtifacts },
          onProgress
        );
      } else {
        catalog ??= await publicAsset(new URL('./data/tnbc-paired-rankings.json.gz', import.meta.url));
        const item = catalog.contexts[population + '|' + arm];
        if (!item?.indices?.length)
          throw Error(item?.unavailable || 'Too few participant pairs for this population and arm.');
        const { indices, scores, ...contrast } = item;
        ranking = {
          ...contrast,
          genes: indices.map((index, i) => ({ gene: catalog.genes[index], score: scores[i] }))
        };
      }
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
    if (nullModel === 'paired' && file) {
      result = runVisitSwapGsea(ranking, sets, options);
    } else if (nullModel === 'paired') {
      if (
        collectionId !== 'Hs:h.all' ||
        options.weight !== 1 ||
        options.minSize !== 15 ||
        options.maxSize !== 500 ||
        options.permutations !== 1000 ||
        options.seed !== 1729
      )
        throw Error(
          'The example includes paired visit swaps for Hallmark at the default settings. Choose preranked GSEA to test other collections or parameters.'
        );
      savedResults ??= await publicAsset(new URL('./data/tnbc-hallmark-swaps.json.gz', import.meta.url));
      result = savedResults[population + '|' + arm];
      if (!result) throw Error('The example has no paired Hallmark result for this selection.');
      result = { ...result, precomputed: true };
    } else {
      result = await runPrerankedGSEA(genes, sets, options);
    }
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
