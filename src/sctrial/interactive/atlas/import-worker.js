import { openH5ad } from './h5-reader.js';
import { createAtlasSession } from './study-builder.js';
import { analysisWorker } from './gsea-analysis.js';
import { exportStudy } from './h5-export.js';

let reader;
let session;
const enrichment = analysisWorker();
let queued = Promise.resolve();
self.onmessage = ({ data }) => {
  queued = queued.then(async () => {
    const { id, type } = data;
    try {
      let result;
      const progress = (message) => self.postMessage({ id, progress: message });
      const transfer = [];
      if (type === 'open') {
        reader = await openH5ad(data.file);
        result = { schema: reader.schema, organism: reader.studyMetadata().organism };
      } else if (type === 'exportH5ad') {
        result = await exportStudy(data.file, data.runs, (message, fraction) => {
          progress(Number.isFinite(fraction) ? message + ' · ' + Math.round(fraction * 100) + '%' : message);
        });
      } else if (type === 'storedGsea') {
        if (!reader) throw Error('Open an H5AD before loading its GSEA results.');
        result = await reader.readStoredGsea(data.resultId);
      } else if (type === 'storedGseaCurve') {
        if (!reader) throw Error('Open an H5AD before loading its enrichment curve.');
        result = reader.readStoredGseaCurve(data.resultId, data.rowId);
        if (result) transfer.push(result.running.buffer, result.hits.buffer);
      } else if (type === 'levels') {
        const values = await reader.readColumn(data.name);
        result = [...new Set(values.filter((v) => v !== null && v !== ''))];
      } else if (type === 'genes') {
        result = await reader.genes(data.layer, data.symbolColumn);
      } else if (type === 'build') {
        session = await createAtlasSession(reader, data.config, progress);
        const ranking =
          data.config.geneCatalog === 'top4000'
            ? data.savedRanking ?? await session.rankGenes(progress, {
                metric: data.config.rankMetric || 'variance',
                includeArtifacts: data.config.includeArtifacts !== false
              })
            : null;
        const { study, points, mapParticipants, mapFacetColumns } = session;
        result = { study, points, ranking, mapParticipants, mapFacetColumns };
        transfer.push(points);
        if (mapParticipants) transfer.push(mapParticipants.codes.buffer);
      } else if (type === 'mapFacet') {
        if (!session) throw Error('Open a study before selecting a map grouping.');
        result = await session.readMapFacet(data.column);
        transfer.push(result.codes.buffer);
      } else if (type === 'gsea') {
        result = await enrichment.run(data, progress);
        transfer.push(result.ranking.scores.buffer);
      } else if (type === 'gseaCurve') {
        result = enrichment.detail(data.setId);
        transfer.push(result.running.buffer, result.hits.buffer);
      } else if (type === 'mapSignal') {
        if (!session) throw Error('Open a study before selecting a measurement.');
        result = await session.readMapSignal(data.feature);
        transfer.push(result.buffer);
      } else if (type === 'scopedMembers') {
        if (!session) throw Error('Open a study before selecting a measurement.');
        result = await session.scopedMembers(data);
        for (const group of result) if (group.memberMeans) transfer.push(group.memberMeans.buffer);
      } else if (type === 'measure') {
        if (!session) throw Error('Open a study before selecting a measurement.');
        result = await session.measure(data.feature, progress);
        transfer.push(result.values.buffer, result.exactValues.buffer);
      } else {
        throw Error('Unknown atlas import operation.');
      }
      self.postMessage({ id, result }, transfer);
    } catch (error) {
      self.postMessage({ id, error: error?.message || 'The H5AD could not be read.' });
    }
  });
};
