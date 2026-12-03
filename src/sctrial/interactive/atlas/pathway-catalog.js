// Symbol memberships come from one pinned human or mouse MSigDB release.
// Public library requests take only an enumerated collection ID.
import { release, collections } from './data/msigdb-collections.js';
import { hallmarks } from './data/bundled-hallmarks.js';

export const MSIGDB_RELEASE = release;
export const MSIGDB_TERMS = 'https://www.gsea-msigdb.org/gsea/msigdb_license_terms.jsp';
const repository = 'https://data.broadinstitute.org/gsea-msigdb/msigdb/release/';

export const CATALOG_COLLECTIONS = collections.map(([species, code, label, count, bytes, sha256]) => {
  const id = species + ':' + code;
  const version = release + '.' + species;
  const url = repository + version + '/' + code + '.v' + version + '.symbols.gmt';
  return Object.freeze({
    id,
    species,
    code,
    label,
    count,
    url,
    bytes,
    sha256,
    bundled: Object.hasOwn(hallmarks, id)
  });
});

export function parseGMT(text, { source = 'Local GMT', idPrefix = 'local' } = {}) {
  const sets = [];
  const names = new Set();
  // Large collections repeat gene identifiers. Reuse the original-cased symbols.
  const symbols = new Map();
  let offset = 0;
  let row = 0;
  while (offset < text.length) {
    const newline = text.indexOf('\n', offset);
    const end = newline < 0 ? text.length : newline;
    const line = text.slice(offset, end).trimEnd();
    offset = end + 1;
    row++;
    if (!line.trim()) continue;
    const fields = line.split('\t');
    const label = fields[0].trim();
    if (!label || fields.length < 3)
      throw Error('GMT row ' + row + ' needs a name, description and genes.');
    if (names.has(label)) throw Error('Duplicate GMT set name at row ' + row + ': ' + label);
    names.add(label);
    const members = new Set();
    for (let i = 2; i < fields.length; i++) {
      const symbol = fields[i].trim();
      if (!symbol) continue;
      if (!symbols.has(symbol)) symbols.set(symbol, symbol);
      members.add(symbols.get(symbol));
    }
    if (!members.size) throw Error('GMT row ' + row + ' contains no gene identifiers.');
    sets.push({
      id: idPrefix + ':' + label,
      label,
      name: label,
      source,
      description: fields[1].trim(),
      members: [...members]
    });
  }
  return sets;
}

export async function collectionDigest(bytes) {
  if (!globalThis.crypto?.subtle) return null;
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes));
  return Array.from(digest, n => n.toString(16).padStart(2, '0')).join('');
}

async function verify(bytes, entry) {
  if (bytes.byteLength !== entry.bytes) return false;
  const digest = await collectionDigest(bytes);
  return digest == null || digest === entry.sha256;
}

async function loadBytes(entry, signal) {
  // Cache only immutable public GMT files, independent of every study. Users can
  // also open a downloaded GMT when persistent browser storage is unavailable.
  let cache;
  if (entry.bundled) {
    const bytes = new TextEncoder().encode(hallmarks[entry.id]);
    if (!(await verify(bytes, entry)))
      throw Error('The embedded Hallmark definitions did not match the release checksum.');
    return bytes;
  }
  try {
    cache = await globalThis.caches?.open('sctrial-msigdb-' + release);
    const stored = await cache?.match(entry.url);
    if (stored) {
      const bytes = await stored.arrayBuffer();
      if (await verify(bytes, entry)) return bytes;
      await cache.delete(entry.url);
    }
  } catch {
    // A private window or opaque origin can disallow CacheStorage.
  }
  let response;
  try {
    response = await fetch(entry.url, {
      signal,
      credentials: 'omit',
      referrerPolicy: 'no-referrer',
      redirect: 'error'
    });
    if (!response.ok) throw Error('HTTP ' + response.status);
  } catch (error) {
    if (signal?.aborted) throw error;
    throw Error(
      'Could not download ' +
        entry.label +
        ' from Broad. Open a saved GMT or choose a bundled Hallmark collection.'
    );
  }
  const bytes = await response.arrayBuffer();
  if (!(await verify(bytes, entry)))
    throw Error('The downloaded GMT does not match MSigDB ' + release + '.');
  if (cache) {
    try {
      await cache.put(entry.url, new Response(bytes));
    } catch {
      // The complete in-memory library is still available when the browser quota is full.
    }
  }
  return bytes;
}

export async function loadCollection(id, { signal } = {}) {
  const entry = CATALOG_COLLECTIONS.find((collection) => collection.id === id);
  if (!entry) throw Error('Unknown MSigDB collection: ' + id);
  const bytes = await loadBytes(entry, signal);
  signal?.throwIfAborted();
  const source = 'MSigDB v' + release + '.' + entry.species + ' · ' + entry.label;
  let sets = parseGMT(new TextDecoder('utf-8', { fatal: true }).decode(bytes), { source, idPrefix: id });
  // In 2026.2 the MP-only download also contains the 108 MPT_ tumor rows.
  // The release builder verifies that these MP_ rows equal MPO minus its official MPT GMT.
  if (release === '2026.2' && id === 'Mm:m5.mpo.mp') {
    sets = sets.filter((set) => set.name.startsWith('MP_'));
  }
  if (sets.length !== entry.count)
    throw Error('The MSigDB collection is incomplete. Expected ' + entry.count + ' sets.');
  return sets;
}
