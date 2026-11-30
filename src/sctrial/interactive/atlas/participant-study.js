export { fitParticipantStudy } from './participant-fit.js';

function activeStudy(state, library) {
  if (!state?.study?.study?.mapping?.participant || !library?.request)
    throw Error('Open a study with a mapped participant identifier to analyze participant measurements.');
  return state.study;
}

export async function participantCatalog(state, library) {
  const study = activeStudy(state, library);
  const scoreColumns = await library.request('participantScoreColumns', {});
  const sets = new Map();
  for (const item of [...(library.pathways || []), ...study.features,
    ...(state.selectedFeatures?.savedSelections() || [])]) {
    if (item.members?.length) sets.set(item.id, item);
  }
  return { scoreColumns, genes: library.allGenes || [], pathways: [...sets.values()] };
}

export async function buildParticipantStudy(state, library, options = {}) {
  const study = activeStudy(state, library);
  const features = options.features ?? study.features;
  const scoreColumns = options.scoreColumns ?? [];
  const progress = options.onProgress || (() => {});
  progress('Reading participant, visit and population measurements…');
  const result = await library.request('participantStudy', {
    features: features.map(({id, label, kind, members}) => ({id, label, kind, members})),
    scoreColumns, includeCaptureOutcome: options.includeCaptureOutcome === true
  }, progress);
  if (library.sessionId) result.studyId = library.sessionId;
  return result;
}
