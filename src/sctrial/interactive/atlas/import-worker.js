import { openH5ad } from './h5-reader.js';
import { createAtlasSession, listPathways } from './study-builder.js';

let reader;
let session;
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
        result = { schema: reader.schema, pathways: await listPathways() };
      } else if (type === 'levels') {
        const values = await reader.readColumn(data.name);
        result = [...new Set(values.filter((v) => v !== null && v !== ''))];
      } else if (type === 'genes') {
        result = await reader.genes(data.layer, data.symbolColumn);
      } else if (type === 'build') {
        session = await createAtlasSession(reader, data.config, progress);
        const ranking =
          data.config.geneCatalog === 'top4000'
            ? await session.rankGenes(progress, {
                metric: data.config.rankMetric || 'variance',
                includeArtifacts: data.config.includeArtifacts !== false
              })
            : null;
        result = { study: session.study, points: session.points, ranking };
        transfer.push(result.points);
      } else if (type === 'measure') {
        if (!session) throw Error('Open a study before selecting a measurement.');
        result = await session.measure(data.feature, progress);
        transfer.push(result.values.buffer);
      } else {
        throw Error('Unknown atlas import operation.');
      }
      self.postMessage({ id, result }, transfer);
    } catch (error) {
      self.postMessage({ id, error: error?.message || 'The H5AD could not be read.' });
    }
  });
};
