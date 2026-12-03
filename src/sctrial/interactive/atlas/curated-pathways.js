const pathwayNames = [
  ['ifn_ab', 'Interferon alpha/beta signaling', 'R-HSA-909733'],
  ['tcr', 'TCR signaling', 'R-HSA-202403'],
  ['mhc_ii', 'MHC class II antigen presentation', 'R-HSA-2132295']
];
let pathwayCache;

export async function listPathways() {
  if (!pathwayCache) {
    // The reference study and uploaded studies use the same frozen Enrichr Reactome_2022 GMT.
    const response = await fetch(new URL('./data/reactome-2022.gmt', import.meta.url));
    if (!response.ok)
      throw Error('Could not load the bundled Reactome gene sets. Reload the atlas to retry.');
    const lines = (await response.text()).trim().split(/\r?\n/);
    const byAccession = new Map(
      lines.map((line) => {
        const [name, , ...members] = line.split('\t');
        return [name.split(' ').pop(), [...new Set(members.filter(Boolean))]];
      })
    );
    pathwayCache = pathwayNames.map(([id, label, accession]) => {
      const members = byAccession.get(accession);
      if (!members?.length) throw Error('The bundled Reactome gene set is incomplete: ' + accession);
      return { id, label, accession, members };
    });
  }
  return pathwayCache.map((set) => ({ ...set, members: [...set.members] }));
}
