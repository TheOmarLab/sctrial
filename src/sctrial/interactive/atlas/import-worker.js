import { openH5ad } from './h5-reader.js';
import { createAtlasSession, createContrastMap } from './study-builder.js';
import { analysisWorker } from './gsea-analysis.js';
import { exportStudy } from './h5-export.js';
import { participantSummary, participantScoreColumns } from './participant-summary.js';

let reader;
let session;
let participantMetadata;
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
        session = participantMetadata = null;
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
        if (result) {
          transfer.push(result.running.buffer);
          if (result.hits) transfer.push(result.hits.buffer);
        }
      } else if (type === 'levels') {
        const values = await reader.readColumn(data.name);
        result = [...new Set(values.filter((v) => v !== null && v !== ''))];
      } else if (type === 'contrastLevels') {
        const { field, visit, atVisit } = data;
        const meta = reader.schema.obsColumns.find(c => c.name === field);
        const mapping = session?.study.study.mapping;
        if (!mapping || !meta || visit !== mapping.visit ||
            ![mapping.arm, mapping.population, ...session.mapFacetColumns].includes(field))
          throw Error('Choose an available categorical contrast field.');
        const visits = reader.readColumn(visit), values = reader.readColumn(field);
        const levels = new Set();
        let observed = 0;
        for (let i = 0; i < values.length; i++) {
          if (visits[i] == null || String(visits[i]) !== atVisit || values[i] == null) continue;
          let label = String(values[i]);
          if (!label.trim()) continue;
          if (meta.kind === 'boolean' && field !== mapping.arm && field !== mapping.population) {
            if (label === '0' || label === 'false') label = 'False';
            if (label === '1' || label === 'true') label = 'True';
          }
          levels.add(label);
          observed++;
        }
        if (levels.size > 1 && levels.size === observed)
          throw Error(field + ' has a distinct value for every annotated cell at this visit. Choose a grouping field.');
        result = [...levels].sort((a, b) => a.localeCompare(b));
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
      } else if (type === 'participantSetup') {
        const {mapping} = data.metadata;
        const names = new Set(reader.schema.obsColumns.map(c => c.name));
        if (!mapping.participant || [mapping.participant, mapping.visit, mapping.population, mapping.arm]
          .some(field => field && !names.has(field))) throw Error('Choose the study columns for participant analysis.');
        const matrix = reader.schema.layers.find(option => option.id === mapping.layer);
        participantMetadata = {...data.metadata, uploaded: true, overview: {...reader.studyMetadata(),
          fileName: reader.schema.name, fileCells: reader.schema.nObs, fileFeatures: reader.schema.nVars,
          selectedMatrixFeatures: matrix?.shape[1] ?? null}};
        result = participantMetadata;
      } else if (type === 'participantScoreColumns' || type === 'participantStudy') {
        const metadata = participantMetadata || session?.study.study;
        if (!metadata) throw Error('Open a mapped H5AD to inspect participant measurements.');
        result = type === 'participantScoreColumns' ? participantScoreColumns(reader, metadata.mapping)
          : await participantSummary(reader, metadata, data, progress);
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
      } else if (type === 'contrastMap') {
        result = await createContrastMap(reader, data.run, data.pathway, progress);
        transfer.push(result.points, result.scores.buffer);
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
