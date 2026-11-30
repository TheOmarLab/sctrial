import h5wasm from './vendor/hdf5_hl.js';
import { scanGeneMoments } from './gene-ranking.js';
import { storedGseaCatalog } from './stored-gsea.js';

let mountSerial = 0;
let library;
export function hdf5Library() {
  if (!library) {
    library = h5wasm.ready
      .then(async (module) => {
        module.activate_throwing_error_handler();
        const response = await fetch(new URL('./vendor/libH5Zlzf.wasm', import.meta.url));
        if (!response.ok) throw Error('The local HDF5 compression library could not load.');
        const dir = module.get_plugin_search_paths()[0];
        module.FS.mkdirTree(dir);
        module.FS.writeFile(dir + '/libH5Zlzf.so', new Uint8Array(await response.arrayBuffer()));
        return module;
      })
      .catch((error) => {
        library = null;
        throw error;
      });
  }
  return library;
}
const numeric = (dataset) => dataset?.type === 'Dataset' && [0, 1].includes(dataset.metadata.type);
const attribute = (node, key) => node?.attrs?.[key]?.value;
const optional = (group, name) => (group?.keys().includes(name) ? group.get(name) : null);
const dimension = (value) => {
  const n = Number(value);
  if (!Number.isSafeInteger(n) || n < 0) throw Error('Invalid H5AD dimension or sparse matrix index.');
  return n;
};

// A local CLI session supplies an authenticated, loopback-only range endpoint.
// A dropped File uses WORKERFS directly. Neither path materializes the whole file.
export function localStudyEndpoint(source) {
  const endpoint = new URL(source.url, self.location.href);
  if (
    endpoint.origin !== self.location.origin ||
    endpoint.pathname !== '/local/h5ad' ||
    endpoint.search ||
    endpoint.hash ||
    !source.session
  )
    throw Error('Invalid local H5AD endpoint.');
  return endpoint;
}

export function rangeReader(source) {
  const endpoint = localStudyEndpoint(source);
  const blockSize = 1024 * 1024,
    cache = new Map();
  const size = dimension(source.size);
  function block(start) {
    let bytes = cache.get(start);
    if (bytes) cache.delete(start);
    else {
      const last = Math.min(size, start + blockSize) - 1;
      const xhr = new XMLHttpRequest();
      xhr.open('GET', endpoint.href, false);
      xhr.responseType = 'arraybuffer';
      xhr.setRequestHeader('Range', 'bytes=' + start + '-' + last);
      xhr.setRequestHeader('X-sctrial-session', source.session);
      xhr.send();
      if (
        xhr.status !== 206 ||
        xhr.getResponseHeader('Content-Range') !== 'bytes ' + start + '-' + last + '/' + size ||
        xhr.response?.byteLength !== last - start + 1
      ) {
        throw Error(
          'The local launcher could not read this H5AD byte range. Reopen the study in its launcher.'
        );
      }
      bytes = new Uint8Array(xhr.response);
    }
    cache.set(start, bytes);
    if (cache.size > 24) cache.delete(cache.keys().next().value);
    return bytes;
  }
  return (_stream, buffer, offset, length, position) => {
    const available = Math.min(length, Math.max(0, size - position));
    for (let done = 0; done < available; ) {
      const pos = position + done,
        start = Math.floor(pos / blockSize) * blockSize;
      const bytes = block(start),
        within = pos - start;
      const count = Math.min(available - done, bytes.length - within);
      buffer.set(bytes.subarray(within, within + count), offset + done);
      done += count;
    }
    return available;
  };
}

function vectorLength(node) {
  if (!node) return null;
  if (node.type === 'Dataset') return node.shape?.length === 1 ? node.shape[0] : null;
  const encoding = attribute(node, 'encoding-type');
  if (encoding === 'categorical') return vectorLength(optional(node, 'codes'));
  if (encoding?.startsWith('nullable-')) return vectorLength(optional(node, 'values'));
  return null;
}

function describeColumn(node) {
  const encoding = attribute(node, 'encoding-type');
  if (encoding === 'categorical') {
    const count = vectorLength(node.get('categories'));
    return {
      kind: 'categorical',
      levelCount: count,
      ordered: Number(attribute(node, 'ordered')) === 1,
      ...(count !== null && count <= 256 ? { levels: columnValues(node.get('categories')) } : {})
    };
  }
  if (encoding === 'nullable-boolean') return { kind: 'boolean' };
  if (encoding?.startsWith('nullable-')) return describeColumn(node.get('values'));
  const enumMembers = node.metadata?.enum_type?.members;
  if (enumMembers?.FALSE === 0 && enumMembers?.TRUE === 1 && Object.keys(enumMembers).length === 2)
    return { kind: 'boolean' };
  if (node.metadata?.type === 3) return { kind: 'string' };
  if (numeric(node)) return { kind: 'numeric', integer: node.metadata.type === 0 };
  return { kind: 'other' };
}

function textValue(value) {
  if (value === null || value === undefined || (typeof value === 'number' && !Number.isFinite(value)))
    return null;
  return String(value);
}

function columnValues(node, legacyCategories) {
  const encoding = attribute(node, 'encoding-type');
  if (encoding === 'categorical' || legacyCategories) {
    const cats = columnValues(legacyCategories || node.get('categories'));
    const codes = (legacyCategories ? node : node.get('codes')).value;
    return Array.from(codes, (code) => {
      if (Number(code) === -1) return null;
      const index = dimension(code);
      if (index >= cats.length) throw Error('Categorical annotation has a code outside its categories.');
      return cats[index];
    });
  }
  if (encoding?.startsWith('nullable-')) {
    const items = columnValues(node.get('values')),
      mask = node.get('mask').value;
    if (items.length !== mask.length)
      throw Error('The nullable annotation has an invalid missing-value mask.');
    return items.map((value, i) => (mask[i] ? null : value));
  }
  if (node.type !== 'Dataset' || node.shape?.length !== 1)
    throw Error('Expected a one-dimensional H5AD annotation.');
  // Read strings in bounded batches: variable-length HDF5 strings need native
  // memory for each value in addition to the JS strings returned to the caller.
  const length = node.shape[0],
    result = new Array(length);
  for (let i = 0; i < length; i += 16384) {
    const data = node.slice([[i, Math.min(i + 16384, length)]]);
    for (let j = 0; j < data.length; j++) result[i + j] = textValue(data[j]);
  }
  return result;
}

function frameIndex(group) {
  const indexName = attribute(group, '_index') ?? '_index';
  return optional(group, indexName) || optional(group, 'index');
}

const ambiguous = Symbol('multiple recorded values');
const organismField = name => /^(organism|species|organism_ontology_term_id)$/i.test(name);
function agree(a, b) {
  if (!a || !b) return a || b;
  if (a === ambiguous || b === ambiguous) return ambiguous;
  return a.toLowerCase() === b.toLowerCase() ? a : ambiguous;
}
function concise(value, limit) {
  if (!['string', 'number', 'bigint'].includes(typeof value)) return null;
  const text = String(value).trim();
  return text.length && text.length <= limit && !/[\x00-\x1f\x7f<>]/.test(text) ? text : null;
}
function organismLabel(value) {
  const text = concise(value, 100);
  if (!text || /^(?:na|n\/a|none|null|unknown|not available|unspecified)$/i.test(text)) return null;
  if (/^(?:homo sapiens|human|ncbitaxon[:_]9606|9606)$/i.test(text)) return 'Homo sapiens';
  if (/^(?:mus musculus|mouse|ncbitaxon[:_]10090|10090)$/i.test(text)) return 'Mus musculus';
  return text;
}

// Scalar strings in AnnData are usually variable length. Their datatype size
// is just a pointer, so also bound native HDF5 I/O while reading optional uns.
function boundedScalar(uns, name, module, withBudget, limit) {
  return withBudget(() => {
    const node = uns.get(name);
    if (node?.type !== 'Dataset') return null;
    const m = node.metadata;
    if (m.shape?.length !== 0 || ![0, 3].includes(m.type) || m.size > 4 * limit) return null;
    if (!m.vlen) return node.value;
    if (m.type !== 3 || m.size !== 4) return null;
    // h5wasm uses wasm32 char* for H5T_STRING. Bound UTF-8 decoding as well
    // as disk reads when HDF5 already cached the backing string heap.
    const slot = module._malloc(m.size);
    if (!slot) return null;
    module.HEAPU8.fill(0, slot, slot + m.size);
    const address = () => new DataView(module.HEAPU8.buffer).getUint32(slot, true);
    try {
      module.get_dataset_data(node.file_id, node.path, null, null, null, BigInt(slot));
      const start = address();
      if (!start) return null;
      const bytes = module.HEAPU8.subarray(start, start + 4 * limit + 1);
      const end = bytes.indexOf(0);
      return end < 0 ? null : new TextDecoder('utf-8', {fatal: true}).decode(bytes.subarray(0, end));
    } finally {
      try {
        if (address()) module.reclaim_vlen_memory(node.file_id, node.path, '', BigInt(slot));
      } finally { module._free(slot); }
    }
  });
}

function declaredStudyMetadata(file, module, withBudget) {
  const uns = withBudget(() => optional(file, 'uns'));
  const keys = new Set(uns?.type === 'Group' ? withBudget(() => uns.keys()) || [] : []);
  function field(names, normalize, limit = 256, preserveConflict = false) {
    let found = null;
    for (const name of names) {
      if (!keys.has(name)) continue;
      const value = boundedScalar(uns, name, module, withBudget, limit);
      if (value != null) found = agree(found, normalize(value));
    }
    return found === ambiguous && !preserveConflict ? null : found;
  }
  const title = field(['title', 'study_title', 'dataset_title'], v => concise(v, 220));
  const accession = field(['accession', 'geo_accession', 'dataset', 'data_source', 'dataset_accession'],
    v => concise(v, 80)?.match(/^(?:GSE\d+|PRJ(?:NA|EB|DB)\d+|[SED]RP\d+|E-[A-Z]{4}-\d+)$/i)?.[0].toUpperCase() || null);
  const trial = field(['trial', 'clinical_trial', 'trial_id'], v => concise(v, 100));
  const organism = field(['organism', 'species', 'organism_ontology_term_id'], organismLabel, 100, true);
  const doi = field(['doi', 'publication_doi', 'article_doi'], v =>
    concise(v, 256)?.match(/^(?:(?:doi:\s*)|(?:https?:\/\/(?:dx\.)?doi\.org\/))?(10\.\d{4,9}\/[A-Z0-9.!$&'()*+,;=_:/\-]+)$/i)?.[1] || null);
  const pmid = field(['pmid', 'pubmed_id', 'publication_pmid'], v =>
    concise(v, 100)?.match(/^(?:PMID:\s*|https?:\/\/pubmed\.ncbi\.nlm\.nih\.gov\/)?([1-9]\d{0,8})\/?$/i)?.[1] || null);
  const citation = field(['citation', 'paper', 'publication', 'publication_citation'],
    v => typeof v === 'string' ? concise(v.replace(/\s+/g, ' '), 1024) : null, 1024);
  return {title, accession, trial, organism, publication: citation || doi || pmid ? {citation, doi, pmid} : null};
}

function describeFrame(frame, length) {
  const legacyGroup = optional(frame, '__categories');
  const indexName = attribute(frame, '_index') || '_index';
  const names = frame.keys().filter((k) => k !== '__categories');
  function describe(name) {
    const node = frame.get(name);
    if (vectorLength(node) !== length) return [];
    const legacy = optional(legacyGroup, name);
    const desc = legacy ? { kind: 'categorical', levelCount: vectorLength(legacy) } : describeColumn(node);
    return [{ name, ...desc, ...(name === indexName ? { isIndex: true } : {}) }];
  }
  return names.flatMap((name) => {
    if (!organismField(name)) return describe(name);
    try { return describe(name); } catch { return []; }
  });
}

function matrixLayout(node) {
  if (node?.type === 'Dataset' && numeric(node) && node.shape?.length === 2) {
    return { node, encoding: 'dense', shape: node.shape.map(dimension) };
  }
  if (node?.type !== 'Group') return null;
  const fmt = attribute(node, 'encoding-type') || attribute(node, 'h5sparse_format');
  const encoding = { csr: 'csr', csc: 'csc', csr_matrix: 'csr', csc_matrix: 'csc' }[fmt];
  if (!encoding) return null;
  const shape = Array.from(attribute(node, 'shape') ?? attribute(node, 'h5sparse_shape') ?? [], dimension);
  if (shape.length !== 2) throw Error('Invalid sparse H5AD matrix dimensions.');
  return { node, encoding, shape };
}

// H5AD inputs are read-only. Every gene block and scope can share the validated sparse index.
const sparseIndex = new WeakMap();
function sparseArrays(layout) {
  if (sparseIndex.has(layout)) return sparseIndex.get(layout);
  const { node, shape, encoding } = layout;
  const pointers = node.get('indptr').value,
    indices = node.get('indices'),
    data = node.get('data');
  const major = encoding === 'csr' ? shape[0] : shape[1];
  if (
    !numeric(data) ||
    !numeric(indices) ||
    data.shape.length !== 1 ||
    indices.shape.length !== 1 ||
    pointers.length !== major + 1 ||
    Number(pointers[0]) !== 0 ||
    Number(pointers[major]) !== data.shape[0] ||
    data.shape[0] !== indices.shape[0]
  ) {
    throw Error('Sparse matrix dimensions disagree with the index arrays.');
  }
  for (let i = 1; i < pointers.length; i++) {
    if (dimension(pointers[i]) < Number(pointers[i - 1]))
      throw Error('Invalid sparse matrix row or column pointers.');
  }
  const arrays = { pointers, indices, data };
  sparseIndex.set(layout, arrays);
  return arrays;
}

function checkScalar(value, counts) {
  if (!Number.isFinite(value)) throw Error('The selected expression data contain a non-finite value.');
  if (counts && (!Number.isSafeInteger(value) || value < 0)) {
    throw Error(
      'Counts normalization requires nonnegative integer counts. Check the matrix and its expression scale.'
    );
  }
  return value;
}

// A CSC file stores each gene contiguously. Keep one bounded read cursor per
// requested gene so output blocks do not repeatedly decompress entire columns.
// Scipy also permits unsorted indices. Those columns use a full bounded scan
// for each block to preserve every entry, including duplicate coordinates.
function cscReaders(sparse, targets, nObs) {
  const batch = Math.max(128, Math.min(8192, Math.floor(524288 / targets.size)));
  return Array.from(targets, ([gene, column]) => {
    const start = Number(sparse.pointers[gene]),
      stop = Number(sparse.pointers[gene + 1]);
    let sorted = true,
      previous = -1;
    for (let a = start; a < stop; a += 1048576) {
      const ix = sparse.indices.slice([[a, Math.min(stop, a + 1048576)]]);
      for (const value of ix) {
        const row = dimension(value);
        if (row >= nObs) throw Error('A CSC row index is outside the matrix.');
        if (row < previous) sorted = false;
        previous = row;
      }
    }
    let cursor = start,
      index = 0,
      indices = [],
      values = [];
    return (lastRow, write) => {
      if (!sorted) {
        cursor = start;
        index = 0;
        indices = [];
      }
      while (cursor < stop || index < indices.length) {
        if (index === indices.length) {
          const next = Math.min(stop, cursor + batch);
          indices = sparse.indices.slice([[cursor, next]]);
          values = sparse.data.slice([[cursor, next]]);
          index = 0;
          cursor = next;
        }
        const row = Number(indices[index]);
        if (sorted && row > lastRow) return;
        write(row, column, Number(values[index]));
        index++;
      }
    };
  });
}

function cscLibrarySizes(sparse, dest, n) {
  const nObs = dest.length;
  const totals = new Float64Array(n);
  const total = sparse.data.shape[0];
  for (let a = 0; a < total; a += 1048576) {
    const b = Math.min(total, a + 1048576);
    const ix = sparse.indices.slice([[a, b]]),
      values = sparse.data.slice([[a, b]]);
    for (let t = 0; t < ix.length; t++) {
      const r = Number(ix[t]);
      if (!Number.isSafeInteger(r) || r < 0 || r >= nObs)
        throw Error('A CSC row index is outside the matrix.');
      const out = dest[r];
      if (out >= 0) totals[out] += checkScalar(Number(values[t]), true);
    }
  }
  return totals;
}

async function extractMatrix(layout, { indices: genes, rows, scale = 'stored', onBlock, onProgress, libraryTotals }) {
  const [nObs, nVars] = layout.shape;
  if (!['counts', 'stored'].includes(scale)) throw Error('Choose the expression scale for this matrix.');
  if (!genes || !genes.length) throw Error('Choose at least one measured gene.');
  const n = rows ? rows.length : nObs,
    k = genes.length,
    counts = scale === 'counts';
  const targets = new Map();
  let minColumn = nVars, maxColumn = -1, allColumns = k === nVars;
  for (let j = 0; j < k; j++) {
    const gene = dimension(genes[j]);
    if (gene >= nVars || targets.has(gene))
      throw Error('Gene indices must be unique and within the selected expression matrix.');
    minColumn = Math.min(minColumn, gene);
    maxColumn = Math.max(maxColumn, gene);
    allColumns = allColumns && gene === j;
    targets.set(gene, j);
  }
  if (rows) {
    let previous = -1;
    for (const row of rows) {
      if (dimension(row) >= nObs || row <= previous)
        throw Error('Selected matrix rows must be unique and sorted.');
      previous = row;
    }
  }
  const rowAt = (i) => (rows ? rows[i] : i);
  const output = onBlock ? null : new Float64Array(n * k);
  const sparse = layout.encoding === 'dense' ? null : sparseArrays(layout);
  const dest = new Int32Array(nObs).fill(-1);
  for (let i = 0; i < n; i++) dest[rowAt(i)] = i;

  // CSC count normalization needs every gene for each selected cell, including
  // genes outside the panel. Scan the sparse data in bounded contiguous reads.
  let cscTotals;
  if (counts && !libraryTotals && layout.encoding === 'csc') {
    cscTotals = cscLibrarySizes(sparse, dest, n);
  }
  const majorReaders = layout.encoding === 'csc' ? cscReaders(sparse, targets, nObs) : null;
  const maxElements = 1048576;
  const blockRows = Math.min(
    4096,
    Math.max(1, Math.floor(maxElements / (layout.encoding === 'dense' ? Math.max(k, nVars) : k)))
  );
  for (let offset = 0; offset < n; offset += blockRows) {
    const end = Math.min(n, offset + blockRows),
      length = end - offset;
    const result = new Float64Array(length * k);
    const totals = counts && !cscTotals && !libraryTotals ? new Float64Array(length) : null;
    if (majorReaders) {
      const last = rowAt(end - 1);
      const write = (row, column, value) => {
        const j = dest[row];
        if (j >= offset && j < end) result[(j - offset) * k + column] += checkScalar(value, counts);
      };
      for (const read of majorReaders) read(last, write);
    } else {
      // Keep each physical read bounded even when the filtered rows are far apart.
      let at = offset;
      while (at < end) {
        const first = rowAt(at);
        let stop = at + 1;
        while (stop < end) {
          const next = rowAt(stop),
            span = next - first + 1;
          const entries = sparse
            ? Number(sparse.pointers[next + 1]) - Number(sparse.pointers[first])
            : span * nVars;
          if (entries > maxElements || span > 4096) break;
          stop++;
        }
        const last = rowAt(stop - 1) + 1;
        if (sparse) {
          const startPtr = Number(sparse.pointers[first]),
            endPtr = Number(sparse.pointers[last]);
          if (endPtr > startPtr) {
            const ix = sparse.indices.slice([[startPtr, endPtr]]),
              val = sparse.data.slice([[startPtr, endPtr]]);
            for (let i = at; i < stop; i++) {
              const r = rowAt(i),
                j = i - offset;
              for (
                let t = Number(sparse.pointers[r]) - startPtr,
                  lim = Number(sparse.pointers[r + 1]) - startPtr;
                t < lim;
                t++
              ) {
                const g = Number(ix[t]);
                if (!Number.isSafeInteger(g) || g < 0 || g >= nVars)
                  throw Error('A CSR column index is outside the matrix.');
                const c = targets.get(g);
                if (counts || c !== undefined) {
                  const v = checkScalar(Number(val[t]), counts);
                  if (totals) totals[j] += v;
                  if (c !== undefined) result[j * k + c] += v;
                }
              }
            }
          }
        } else {
          // A contiguous dense matrix can span gigabytes. A single stored
          // feature needs one column; request just that hyperslab. For wider
          // panels group nearby columns to bound the number of reads.
          const left = totals ? 0 : minColumn, right = totals ? nVars : maxColumn + 1;
          const data = layout.node.slice([
            [first, last],
            [left, right]
          ]);
          for (let i = at; i < stop; i++) {
            const base = (rowAt(i) - first) * (right - left),
              j = i - offset;
            if (totals)
              for (let g = 0; g < nVars; g++) totals[j] += checkScalar(Number(data[base + g]), true);
            if (allColumns) {
              for (let g = 0; g < k; g++) result[j * k + g] = checkScalar(Number(data[base + g]), counts);
            } else {
              for (const [g, c] of targets) result[j * k + c] = checkScalar(Number(data[base + g - left]), counts);
            }
          }
        }
        at = stop;
      }
    }
    if (counts) {
      for (let j = 0; j < length; j++) {
        const sum = libraryTotals ? libraryTotals[offset + j] : cscTotals ? cscTotals[offset + j] : totals[j];
        if (!Number.isSafeInteger(sum))
          throw Error('A cell library size exceeds precise integer representation.');
        if (sum > 0)
          for (let c = 0; c < k; c++) result[j * k + c] = Math.log1p((10000 * result[j * k + c]) / sum);
      }
    }
    if (onBlock) await onBlock({ offset, values: result, rowCount: length });
    else output.set(result, offset * k);
    if (onProgress) onProgress(end, n);
  }
  return output ?? undefined;
}

export async function openH5ad(source) {
  const module = await hdf5Library();
  const fs = module.FS,
    directory = '/study-' + ++mountSerial;
  const isFile = source instanceof Blob;
  const backendRead = isFile ? null : rangeReader(source);
  fs.mkdir(directory);
  let handle,
    mounted = false;
  function close() {
    try {
      handle?.close();
    } finally {
      handle = null;
      if (mounted) {
        fs.unmount(directory);
        mounted = false;
        fs.rmdir(directory);
      }
    }
  }
  try {
    // The internal mount name is fixed. No study filename becomes a filesystem path.
    const root = fs.mount(
      fs.filesystems.WORKERFS,
      { blobs: [{ name: 'input.h5ad', data: isFile ? source : { size: dimension(source.size) } }] },
      directory
    );
    mounted = true;
    const fileNode = root.contents['input.h5ad'];
    const sourceRead = backendRead || fileNode.stream_ops.read;
    let budget = null;
    fileNode.stream_ops = {...fileNode.stream_ops, read(stream, buffer, offset, length, position) {
      if (budget !== null) {
        if (length > budget) return 0;
        budget -= length;
      }
      return sourceRead(stream, buffer, offset, length, position);
    }};
    function withBudget(read) {
      budget = 256 * 1024;
      try { return read(); } catch { return null; } finally { budget = null; }
    }
    handle = new h5wasm.File(directory + '/input.h5ad', 'r');
    const obs = optional(handle, 'obs'),
      varFrame = optional(handle, 'var');
    if (obs?.type !== 'Group' || varFrame?.type !== 'Group')
      throw Error('Choose an AnnData H5AD with obs and var dataframes.');
    const nObs = vectorLength(frameIndex(obs));
    if (nObs === null) throw Error('The H5AD observation index is missing.');
    const stored = storedGseaCatalog(optional(handle, 'uns'), {
      attribute, vectorLength, columnValues,
      readScalar: (group, name) => boundedScalar(group, name, module, withBudget, 1024)
    });
    if (nObs === 0 && !stored.descriptors.some((record) => record.terms.length))
      throw Error('The H5AD observation index is empty and no stored GSEA results were found.');
    const obsColumns = describeFrame(obs, nObs);
    const matrices = new Map(),
      frames = new Map();
    function register(id, node, frame) {
      if (!node || !frame) return;
      const layout = matrixLayout(node);
      if (!layout || layout.shape[0] !== nObs || vectorLength(frameIndex(frame)) !== layout.shape[1])
        return;
      if (!frames.has(frame.path))
        frames.set(
          frame.path,
          describeFrame(frame, layout.shape[1])
            .filter((f) => ['string', 'categorical'].includes(f.kind))
            .map((f) => f.name)
        );
      matrices.set(id, {
        layout,
        frame,
        meta: { id, shape: layout.shape, encoding: layout.encoding, geneColumns: frames.get(frame.path),
          hasArtifactFlag: vectorLength(optional(frame, 'is_artifact')) === layout.shape[1] }
      });
    }
    register('X', optional(handle, 'X'), varFrame);
    const layers = optional(handle, 'layers');
    for (const key of layers?.keys() ?? []) register('layers/' + key, layers.get(key), varFrame);
    const raw = optional(handle, 'raw');
    if (raw?.type === 'Group') register('raw/X', optional(raw, 'X'), optional(raw, 'var'));
    const obsm = optional(handle, 'obsm'),
      maps = new Map();
    for (const key of obsm?.keys() ?? []) {
      const node = obsm.get(key);
      const layout = matrixLayout(node);
      if (layout?.shape[0] === nObs && layout.shape[1] >= 2) maps.set(key, { layout });
      else if (
        node.type === 'Group' &&
        attribute(node, 'encoding-type') === 'dataframe' &&
        vectorLength(frameIndex(node)) === nObs
      ) {
        const cols = Array.from(attribute(node, 'column-order') ?? []);
        if (cols.length >= 2 && cols.slice(0, 2).every((c) => numeric(node.get(c))))
          maps.set(key, { node, cols: cols.slice(0, 2) });
      }
    }
    const schema = {
      storedGsea: stored.descriptors,
      name: source.name,
      nObs,
      nVars: vectorLength(frameIndex(varFrame)),
      obsColumns,
      embeddings: [...maps.keys()],
      coordinateSources: [...maps].map(([key, info]) => {
        const units = attribute(info.node || info.layout.node, 'units') ?? attribute(info.node || info.layout.node, 'unit');
        return { key, axes: info.cols || null, unit: typeof units === 'string' ? units : null,
          recognized: /^(?:X_)?(?:umap|tsne|pca|diffmap|phate|spatial)(?:$|[_-])/i.test(key) };
      }),
      layers: [...matrices.values()].map((s) => s.meta)
    };
    const legacy = optional(obs, '__categories');
    const organismColumns = new Map(obsColumns
      .filter(c => !c.isIndex && ['string', 'categorical', 'numeric'].includes(c.kind) && organismField(c.name))
      .map(c => [c.name, undefined]));
    const readColumn = (name) => {
      if (!obsColumns.some((c) => c.name === name)) throw Error('Choose an available observation column.');
      const values = columnValues(obs.get(name), optional(legacy, name));
      if (organismColumns.has(name) && organismColumns.get(name) === undefined) {
        let single = null;
        for (const value of values) {
          single = agree(single, organismLabel(value));
          if (single === ambiguous) break;
        }
        organismColumns.set(name, single);
      }
      return values;
    };
    let metadata;
    return {
      schema,
      readColumn,
      readScoreColumn(name) {
        if (!obsColumns.some(c => c.name === name && c.kind === 'numeric' && !c.isIndex))
          throw Error('Choose a numeric observation column.');
        const node = obs.get(name);
        const nullable = node.type === 'Group';
        const values = (nullable ? node.get('values') : node).value;
        const mask = nullable ? node.get('mask').value : null;
        return Float64Array.from(values, (value, i) => {
          if (mask?.[i]) return NaN;
          const n = Number(value);
          if (n === Infinity || n === -Infinity) throw Error(name + ' contains infinite values.');
          return n;
        });
      },
      listStoredGsea: () => stored.descriptors,
      readStoredGsea: stored.read,
      readStoredGseaCurve: stored.readCurve,
      studyMetadata() {
        if (metadata) return metadata;
        const declared = declaredStudyMetadata(handle, module, withBudget);
        let organism = declared.organism;
        for (const [name, cached] of organismColumns) {
          if (cached === undefined) {
            try { readColumn(name); } catch { organismColumns.set(name, null); }
          }
          organism = agree(organism, organismColumns.get(name));
        }
        metadata = {...declared, organism: organism === ambiguous ? null : organism};
        return metadata;
      },
      close,
      genes(id, symbolColumn = '') {
        const m = matrices.get(id);
        if (!m || (symbolColumn && !m.meta.geneColumns.includes(symbolColumn)))
          throw Error('Choose an available matrix and gene-symbol column.');
        const node = symbolColumn ? m.frame.get(symbolColumn) : frameIndex(m.frame);
        return columnValues(
          node,
          symbolColumn ? optional(optional(m.frame, '__categories'), symbolColumn) : null
        ).map((v) => v ?? '');
      },
      async readCells({ columns, embedding }) {
        const annotation = Object.fromEntries(
          Array.from(new Set(columns), (name) => [name, readColumn(name)])
        );
        if (embedding == null) return { columns: annotation, xy: null };
        const info = maps.get(embedding);
        if (!info) throw Error('Choose a stored embedding with at least two coordinates per observation.');
        let xy;
        if (info.node) {
          const x = info.node.get(info.cols[0]).value,
            y = info.node.get(info.cols[1]).value;
          xy = new Float64Array(nObs * 2);
          for (let i = 0; i < nObs; i++) {
            xy[i * 2] = Number(x[i]);
            xy[i * 2 + 1] = Number(y[i]);
          }
        } else if (info.layout.encoding === 'dense') {
          xy = Float64Array.from(
            info.layout.node.slice([
              [0, nObs],
              [0, 2]
            ]),
            Number
          );
        } else xy = await extractMatrix(info.layout, { indices: [0, 1], scale: 'stored' });
        return { columns: annotation, xy };
      },
      async readAllGenes({ layer, rows, scale, libraryTotals, onBlock, onProgress }) {
        const matrix = matrices.get(layer);
        if (!matrix) throw Error('Select a measured expression matrix.');
        const { layout } = matrix;
        const nVars = layout.shape[1];
        // Read CSC column groups once, with one full-library normalization
        // pass for counts. CSR and dense matrices stream all genes by row.
        const csc = layout.encoding === 'csc';
        if (csc && scale === 'counts' && !libraryTotals) {
          const dest = new Int32Array(nObs).fill(-1);
          for (let i = 0; i < rows.length; i++) dest[rows[i]] = i;
          libraryTotals = cscLibrarySizes(sparseArrays(layout), dest, rows.length);
        }
        const size = csc ? 256 : nVars;
        for (let first = 0; first < nVars; first += size) {
          const columns = Math.min(size, nVars - first);
          const indices = Array.from({length: columns}, (_, i) => first + i);
          await extractMatrix(layout, {
            indices, rows, scale, libraryTotals,
            onBlock: block => onBlock({...block, first, columns}),
            onProgress: (done, total) => onProgress(first * total + columns * done, nVars * total)
          });
        }
      },
      geneMoments({ layer, rows, scale = 'stored', onProgress }) {
        const matrix = matrices.get(layer);
        if (!matrix) throw Error('Select an expression matrix before ranking genes.');
        const { layout } = matrix;
        const sparse = layout.encoding === 'dense' ? null : sparseArrays(layout);
        return scanGeneMoments(layout, rows, scale === 'counts', sparse, onProgress);
      },
      artifactMask(layer) {
        const m = matrices.get(layer);
        if (!m?.meta.hasArtifactFlag) return null;
        const values = columnValues(m.frame.get('is_artifact'), optional(optional(m.frame, '__categories'), 'is_artifact'));
        return Uint8Array.from(values, (v) => {
          if (v == null || /^(false|0)$/i.test(v)) return 0;
          if (/^(true|1)$/i.test(v)) return 1;
          throw Error('is_artifact must contain Boolean flags. Include all features to rank this matrix.');
        });
      },
      readExpression({ layer, ...options }) {
        const m = matrices.get(layer);
        if (!m) throw Error('Choose an available expression matrix.');
        return extractMatrix(m.layout, options);
      }
    };
  } catch (error) {
    close();
    throw error;
  }
}
