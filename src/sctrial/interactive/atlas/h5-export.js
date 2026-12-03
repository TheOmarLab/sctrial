import h5wasm from './vendor/hdf5_hl.js';
import { hdf5Library, localStudyEndpoint, rangeReader } from './h5-reader.js';
import { writeRunArchive } from './run-archive.js';

const PAGE_SIZE = 64 * 1024;
let mountSerial = 0;

// Large launcher studies must download through the browser's attachment stream.
// Only the HDF5 pages edited by this worker are sent to the authenticated loopback process.
async function launcherDownload(source, size, sourceEnd, pages) {
  const endpoint = localStudyEndpoint(source);
  const header = new DataView(new ArrayBuffer(24));
  new Uint8Array(header.buffer).set(new TextEncoder().encode('SCTGSEA1'));
  header.setBigUint64(8, BigInt(size));
  header.setBigUint64(16, BigInt(sourceEnd));
  const parts = [header.buffer];
  for (const [start, page] of pages) {
    const record = new DataView(new ArrayBuffer(12));
    record.setBigUint64(0, BigInt(start));
    record.setUint32(8, page.length);
    parts.push(record.buffer, page);
  }
  const response = await fetch(endpoint.href + '/export', {
    method: 'POST', redirect: 'error',
    headers: { 'X-sctrial-session': source.session },
    body: new Blob(parts, { type: 'application/octet-stream' })
  });
  if (!response.ok) throw Error('The launcher could not prepare the updated H5AD. Reopen the study and try again.');
  const { url } = await response.json();
  if (typeof url !== 'string' || !/^\/local\/h5ad\/download\/[a-zA-Z0-9_-]{43}$/.test(url))
    throw Error('The launcher returned an invalid H5AD download.');
  return { url };
}

// HDF5 needs random writes to its metadata, including bytes near the start of the
// file. Keep only modified pages in memory. All other reads use the original file.
function writableOverlay(node, source) {
  const pages = new Map();
  let sourceEnd = source.size;
  const readOriginal = source instanceof Blob ? node.stream_ops.read : rangeReader(source);
  const originalSetattr = node.node_ops.setattr;

  function readSource(stream, target, offset, length, position) {
    const available = Math.min(length, Math.max(0, sourceEnd - position));
    if (available && readOriginal(stream, target, offset, available, position) !== available)
      throw Error('The source H5AD could not be read in full.');
    target.fill(0, offset + available, offset + length);
  }

  node.stream_ops = {
    ...node.stream_ops,
    read(stream, buffer, offset, length, position) {
      const count = Math.min(length, Math.max(0, node.size - position));
      for (let done = 0; done < count; ) {
        const pos = position + done;
        const start = Math.floor(pos / PAGE_SIZE) * PAGE_SIZE;
        const within = pos - start;
        const n = Math.min(count - done, PAGE_SIZE - within);
        const page = pages.get(start);
        if (page) buffer.set(page.subarray(within, within + n), offset + done);
        else readSource(stream, buffer, offset + done, n, pos);
        done += n;
      }
      return count;
    },
    write(stream, buffer, offset, length, position) {
      for (let done = 0; done < length; ) {
        const pos = position + done;
        const start = Math.floor(pos / PAGE_SIZE) * PAGE_SIZE;
        const within = pos - start;
        const n = Math.min(length - done, PAGE_SIZE - within);
        let page = pages.get(start);
        if (!page) {
          page = new Uint8Array(PAGE_SIZE);
          if (n !== PAGE_SIZE) readSource(stream, page, 0, PAGE_SIZE, start);
          pages.set(start, page);
        }
        page.set(buffer.subarray(offset + done, offset + done + n), within);
        done += n;
      }
      node.size = Math.max(node.size, position + length);
      return length;
    }
  };
  node.node_ops = {
    ...node.node_ops,
    setattr(file, attributes) {
      originalSetattr(file, attributes);
      const size = attributes.size;
      if (size === undefined) return;
      if (size < file.size) {
        sourceEnd = Math.min(sourceEnd, size);
        for (const [start, page] of pages) {
          if (start >= size) pages.delete(start);
          else if (start + PAGE_SIZE > size) page.fill(0, size - start);
        }
      }
      file.size = size;
    }
  };

  function appendOriginal(parts, start, end) {
    if (start < sourceEnd) {
      const next = Math.min(end, sourceEnd);
      parts.push(source.slice(start, next));
      start = next;
    }
    // A truncate followed by extension must leave zero bytes in the gap.
    if (start < end) {
      const zeros = new Blob([new Uint8Array(PAGE_SIZE)]);
      while (start < end) {
        const count = Math.min(PAGE_SIZE, end - start);
        parts.push(count === PAGE_SIZE ? zeros : zeros.slice(0, count));
        start += count;
      }
    }
  }

  return async function download() {
    const ordered = [...pages].sort((a, b) => a[0] - b[0]).map(([start, page]) =>
      [start, page.subarray(0, Math.min(PAGE_SIZE, node.size - start))]);
    if (!(source instanceof Blob)) return launcherDownload(source, node.size, sourceEnd, ordered);
    const parts = [];
    let cursor = 0;
    for (const [start, bytes] of ordered) {
      if (cursor < start) appendOriginal(parts, cursor, start);
      parts.push(bytes);
      cursor = start + bytes.length;
    }
    if (cursor < node.size) appendOriginal(parts, cursor, node.size);
    return new Blob(parts, { type: 'application/octet-stream' });
  };
}

// Run in a worker so HDF5 can perform synchronous, random-access file reads.
export async function exportStudy(source, runs, progress = () => {}) {
  if (!Number.isSafeInteger(source?.size) || source.size < 1)
    throw Error('Open the source H5AD before downloading an updated study.');
  if (!Array.isArray(runs)) throw Error('The GSEA run history is unavailable.');
  if (!runs.length) {
    if (source instanceof Blob) return source;
    return launcherDownload(source, source.size, source.size, []);
  }
  progress('Writing GSEA results', 0);
  const { FS: fs } = await hdf5Library();
  const directory = '/export-' + ++mountSerial;
  fs.mkdir(directory);
  let mounted = false;
  try {
    const root = fs.mount(
      fs.filesystems.WORKERFS,
      { blobs: [{ name: 'study.h5ad', data: source instanceof Blob ? source : { size: source.size } }] },
      directory
    );
    mounted = true;
    const download = writableOverlay(root.contents['study.h5ad'], source);
    const file = new h5wasm.File(directory + '/study.h5ad', 'a');
    try {
      writeRunArchive(file, runs);
      file.flush();
    } finally {
      file.close();
    }
    const result = await download();
    progress('Updated H5AD ready', 1);
    return result;
  } finally {
    if (mounted) fs.unmount(directory);
    fs.rmdir(directory);
  }
}
