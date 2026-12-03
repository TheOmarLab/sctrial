// Store each uploaded study and each completed run under independent keys. Editing
// the view never rewrites the H5AD, and separate tabs cannot replace one another's runs.
const namespace = 'sctrial-atlas-session' + (location.protocol === 'file:' ? ':' + location.pathname : '');
const tabKey = namespace + ':active';
const clearKey = namespace + ':cleared';

function requestValue(request) {
  return new Promise((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

function transaction(db, stores, mode, work) {
  const tx = db.transaction(stores, mode);
  const committed = new Promise((resolve, reject) => {
    tx.oncomplete = resolve;
    tx.onabort = () => reject(tx.error || Error('The browser canceled the local storage transaction.'));
  });
  const result = Promise.resolve().then(() => work(tx)).catch(error => {
    try { tx.abort(); } catch { /* already closed */ }
    throw error;
  });
  return Promise.all([result, committed]).then(([value]) => value);
}

function tabStudy() {
  try { return sessionStorage.getItem(tabKey); } catch { return null; }
}

function rememberTab(id) {
  try { sessionStorage.setItem(tabKey, id || ''); } catch { /* IndexedDB also holds the most recent study. */ }
}

async function launcherKey(token) {
  const hash = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(token));
  return Array.from(new Uint8Array(hash), n => n.toString(16).padStart(2, '0')).join('');
}

async function sourceValue(source) {
  if (source instanceof Blob) return {
    kind: 'file', file: source, name: source.name, lastModified: source.lastModified, created: Date.now()
  };
  if (!source?.session || source.url !== '/local/h5ad') throw Error('The local study source is unavailable.');
  return {kind: 'launcher', created: Date.now(), name: source.name, size: source.size, url: source.url,
    sha256: source.sha256, key: await launcherKey(source.session)};
}

function studyLabel(config) {
  return {title: config.title || '', mode: config.mode || 'atlas', embeddedTables: config.embeddedTables};
}

const recoverySettings = ['title', 'mode', 'population', 'visit', 'participant', 'arm', 'baseline', 'followup',
  'embedding', 'axisGenes', 'layer', 'symbolColumn', 'normalization', 'geneCatalog', 'rankMetric',
  'includeArtifacts', 'genes', 'pathways', 'customPathways', 'catalog', 'gmtText', 'gmtNamespace',
  'ranking', 'definitions', 'embeddedTables'];

function recoveryJson(value) {
  return JSON.stringify(value, (key, item) => {
    if (ArrayBuffer.isView(item) && !(item instanceof DataView)) return Array.from(item);
    if (item instanceof Blob || item instanceof ArrayBuffer || item instanceof DataView)
      throw Error('The saved work contains an unsupported binary field.');
    return item;
  }, 2);
}

// Some WebKit storage contexts accept standard IndexedDB records but reject File
// and Blob values. A dedicated worker can read the original bytes synchronously
// in each request callback, keeping one atomic transaction open for the entire copy.
const blockSize = 4 * 1024 * 1024;
if (typeof DedicatedWorkerGlobalScope !== 'undefined' && self instanceof DedicatedWorkerGlobalScope) {
  self.onmessage = async ({data}) => {
    let db;
    try {
      const {database, id, file, config} = data;
      db = await requestValue(indexedDB.open(database));
      const reader = new FileReaderSync();
      await transaction(db, ['meta', 'studies', 'sources'], 'readwrite', async tx => {
        const sources = tx.objectStore('sources');
        for (let offset = 0; offset < file.size; offset += blockSize) {
          const bytes = reader.readAsArrayBuffer(file.slice(offset, offset + blockSize));
          await requestValue(sources.add(bytes, [id, offset]));
        }
        sources.add({kind: 'fileBlocks', created: Date.now(), name: file.name, lastModified: file.lastModified,
          size: file.size, type: file.type, blockSize}, id);
        tx.objectStore('studies').add(config, id);
        tx.objectStore('meta').put(studyLabel(config), ['summary', id]);
      });
      self.postMessage({saved: true});
    } catch (e) {
      self.postMessage({error: e.message, name: e.name});
    } finally {
      db?.close();
    }
  };
}

async function copyFileBlocks(id, file, config) {
  const writer = new Worker(import.meta.url, {type: 'module'});
  try {
    await new Promise((resolve, reject) => {
      writer.onmessage = ({data}) => data.saved ? resolve() : reject(new DOMException(data.error, data.name));
      writer.onerror = event => reject(Error(event.message || 'The local file storage worker could not start.'));
      writer.postMessage({database: namespace, id, file, config});
    });
  } finally {
    writer.terminate();
  }
}

async function restoredSource(sources, id, source) {
  if (source.kind === 'fileBlocks') {
    const parts = [];
    for (let offset = 0; offset < source.size; offset += source.blockSize) {
      const bytes = await requestValue(sources.get([id, offset]));
      if (bytes?.byteLength !== Math.min(source.blockSize, source.size - offset))
        throw Error('The saved H5AD byte blocks are incomplete.');
      parts.push(new Blob([bytes]));
    }
    return new File(parts, source.name, {type: source.type, lastModified: source.lastModified});
  }
  if (source.kind !== 'file') return source;
  return source.file.name === source.name ? source.file
    : new File([source.file], source.name, {lastModified: source.lastModified});
}

export function createSessionStore() {
  let opening = null, fileCapability = null;
  const collectionIds = new WeakMap();
  const cleared = new EventTarget();
  let channel;
  try { channel = new BroadcastChannel(namespace); } catch { /* Use storage events below. */ }
  function notifyCleared(id) {
    if (tabStudy() === id) rememberTab(null);
    cleared.dispatchEvent(new CustomEvent('clear', {detail: id}));
  }
  if (channel) channel.onmessage = ({data}) => { if (typeof data === 'string') notifyCleared(data); };
  window.addEventListener('storage', event => {
    if (event.key === clearKey && event.newValue) notifyCleared(event.newValue);
  });
  function newId() {
    return Array.from(crypto.getRandomValues(new Uint32Array(4)), n => n.toString(16).padStart(8, '0')).join('');
  }
  function database() {
    if (opening) return opening;
    opening = new Promise((resolve, reject) => {
      const request = indexedDB.open(namespace, 2);
      request.onupgradeneeded = () => {
        const db = request.result;
        if (!db.objectStoreNames.contains('studies')) {
          for (const name of ['meta', 'studies', 'sources', 'views']) db.createObjectStore(name);
          const records = db.createObjectStore('runs', {autoIncrement: true});
          records.createIndex('study', 'studyId');
          records.createIndex('run', ['studyId', 'record.id'], {unique: true});
        }
        if (!db.objectStoreNames.contains('collections'))
          db.createObjectStore('collections', {keyPath: ['studyId', 'id']}).createIndex('study', 'studyId');
      };
      request.onerror = () => reject(request.error);
      request.onblocked = () => reject(Error('Close older atlas tabs to open local session storage.'));
      request.onsuccess = () => {
        const db = request.result;
        db.onversionchange = () => { db.close(); opening = null; };
        resolve(db);
      };
    }).catch(error => { opening = null; throw error; });
    return opening;
  }
  function supportsFiles(db, file) {
    if (!fileCapability) {
      fileCapability = transaction(db, ['sources'], 'readwrite', async tx => {
        const sources = tx.objectStore('sources');
        const key = 'probe-' + newId();
        // Test only storage support here; the saved study always includes every byte.
        const probe = new File([file.slice(0, 1)], file.name, {lastModified: file.lastModified});
        await requestValue(sources.add(probe, key));
        sources.delete(key);
        return true;
      }).catch(error => {
        if (['UnknownError', 'DataCloneError', 'NotSupportedError'].includes(error.name)) return false;
        fileCapability = null;
        throw error;
      });
    }
    return fileCapability;
  }
  async function writeExisting(id, stores, work) {
    if (!id) throw Error('No saved study was selected.');
    const written = await transaction(await database(), ['studies', ...stores], 'readwrite', async tx => {
      if (await requestValue(tx.objectStore('studies').getKey(id)) === undefined) return false;
      await work(tx);
      return true;
    });
    if (!written) {
      notifyCleared(id);
      throw Error('This saved study has been cleared. Reopen its H5AD to save a new study.');
    }
    return true;
  }
  async function getStudy(id, launcherOnly = false) {
    if (!id) return null;
    return transaction(await database(), ['studies', 'sources', 'views', 'runs', 'collections'], 'readonly', async tx => {
      const [storedSource, config, view, rows, collections] = await Promise.all([
        requestValue(tx.objectStore('sources').get(id)),
        requestValue(tx.objectStore('studies').get(id)),
        requestValue(tx.objectStore('views').get(id)),
        requestValue(tx.objectStore('runs').index('study').getAll(id)),
        requestValue(tx.objectStore('collections').index('study').getAll(id))
      ]);
      if (!storedSource || !config) return null;
      if (launcherOnly && storedSource.kind !== 'launcher') throw Error('This saved study is not a launcher session.');
      const source = await restoredSource(tx.objectStore('sources'), id, storedSource);
      const definitions = new Map(collections.map(c => [c.id, c.definitions]));
      const runs = rows.map(entry => {
        if (!entry.collection) return entry.record;
        const library = definitions.get(entry.collection);
        if (!library) throw Error('The saved GSEA collection is missing.');
        collectionIds.set(library, entry.collection);
        const ids = new Set(entry.tested);
        return {...entry.record, rerunCollection: library, sets: library.filter(s => ids.has(s.id))};
      });
      return {id, source, config, view, runs};
    });
  }
  async function matchesLauncher(source, local) {
    if (source?.kind !== 'launcher' || !local?.session || !local.file ||
      source.url !== local.file.url || source.size !== local.file.size) return false;
    if (source.sha256) return source.sha256 === local.file.sha256;
    return source.name === local.file.name && source.key === await launcherKey(local.session);
  }
  async function listStudies() {
    return transaction(await database(), ['meta', 'studies', 'sources', 'runs'], 'readonly', async tx => {
      const studies = tx.objectStore('studies'), sources = tx.objectStore('sources');
      const runs = tx.objectStore('runs').index('study');
      const ids = await requestValue(studies.getAllKeys());
      const rows = await Promise.all(ids.map(async id => {
        const [label, source, count] = await Promise.all([
          requestValue(tx.objectStore('meta').get(['summary', id])), requestValue(sources.get(id)), requestValue(runs.count(id))
        ]);
        if (!source) return null;
        const {title, mode, embeddedTables} = label || studyLabel(await requestValue(studies.get(id)));
        return {id, title: title || source.name, source, count, mode, embeddedTables};
      }));
      return rows.filter(Boolean).sort((a, b) => (b.source.created || 0) - (a.source.created || 0));
    });
  }
  // Compare the entire original file, including legacy copies saved as byte blocks.
  async function sameFile(file, {source, id}, current, local) {
    if ((source.file?.size ?? source.size) !== file.size) return false;
    if (source.kind === 'launcher' && !await matchesLauncher(source, local)) return false;
    const step = source.blockSize || blockSize;
    const db = await database();
    async function savedBlock(offset, end) {
      if (source.kind === 'fileBlocks') {
        return transaction(db, ['sources'], 'readonly', tx => requestValue(tx.objectStore('sources').get([id, offset])));
      }
      if (source.kind === 'file') return source.file.slice(offset, end).arrayBuffer();
      const response = await fetch('/local/h5ad', {headers: {
        Range: 'bytes=' + offset + '-' + (end - 1), 'X-sctrial-session': local.session
      }});
      if (response.status !== 206 || response.headers.get('Content-Range') !== 'bytes ' + offset + '-' + (end - 1) + '/' + file.size)
        throw Error('The local launcher could not verify its original H5AD.');
      return response.arrayBuffer();
    }
    for (let offset = 0; offset < file.size; offset += step) {
      if (!current()) return false;
      const end = Math.min(offset + step, file.size);
      const [left, right] = await Promise.all([file.slice(offset, end).arrayBuffer(), savedBlock(offset, end)]);
      if (!right || left.byteLength !== right.byteLength) return false;
      const a = new Uint8Array(left), b = new Uint8Array(right);
      for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    }
    return true;
  }
  return {
    getStudy, listStudies, matchesLauncher, sameFile,
    async downloadLauncherWork(id) {
      const saved = await getStudy(id, true);
      if (!saved) throw Error('This saved study is no longer available.');
      const {source, config, view, runs} = saved;
      const basename = name => String(name || '').split(/[\\/]/).pop();
      const name = basename(source.name) || 'study';
      const identity = {name, size: source.size};
      if (/^[a-f0-9]{64}$/i.test(source.sha256 || '')) identity.sha256 = source.sha256;
      const settings = Object.fromEntries(recoverySettings.filter(key => Object.hasOwn(config, key)).map(key => [key, config[key]]));
      if (config.gmtFile?.name) settings.gmtFilename = basename(config.gmtFile.name);
      // Each completed run keeps its tested definitions, original collection and full ranking.
      // Serialize one run at a time so the complete archive need not fit in one JS string.
      const header = recoveryJson({format: 'sctrial-atlas-saved-work', version: 1, source: identity, settings, view: view ?? null});
      const parts = [header.slice(0, -2), ',\n  "runs": ['];
      runs.forEach((run, index) => {
        if (index) parts.push(',');
        parts.push('\n', new Blob([recoveryJson(run)]));
      });
      parts.push('\n  ]\n}\n');
      return {name, blob: new Blob(parts, {type: 'application/json'})};
    },
    async recordInspection(saved, original, embeddedTables) {
      const upgradeLauncher = saved.source.kind === 'launcher' && !saved.source.sha256 && original.sha256 &&
        await matchesLauncher(saved.source, {session: original.session, file: original});
      await writeExisting(saved.id, ['meta', 'sources'], async tx => {
        const meta = tx.objectStore('meta'), key = ['summary', saved.id];
        const label = await requestValue(meta.get(key)) || studyLabel(saved.config);
        if (label.embeddedTables !== embeddedTables) meta.put({...label, embeddedTables}, key);
        if (upgradeLauncher) tx.objectStore('sources').put({...saved.source, sha256: original.sha256}, saved.id);
      });
    },
    onClear(callback) { cleared.addEventListener('clear', event => callback(event.detail)); },
    async activate(id, local, current) {
      const key = local?.session ? await launcherKey(local.session) : '';
      if (!current()) return;
      await writeExisting(id, ['meta'], tx => {
        if (current()) tx.objectStore('meta').put(id, 'active');
      });
      if (!current()) return;
      rememberTab(id);
      try { sessionStorage.setItem(tabKey + ':launcher', key); } catch { /* The active record is also in IndexedDB. */ }
    },
    async createStudy(source, config) {
      const id = newId();
      const savedSource = await sourceValue(source);
      const db = await database();
      if (source instanceof Blob && !await supportsFiles(db, source)) {
        await copyFileBlocks(id, source, config);
      } else {
        await transaction(db, ['meta', 'studies', 'sources'], 'readwrite', async tx => {
          await requestValue(tx.objectStore('sources').add(savedSource, id));
          tx.objectStore('studies').add(config, id);
          tx.objectStore('meta').put(studyLabel(config), ['summary', id]);
        });
      }
      return id;
    },
    async getActive(local) {
      const db = await database();
      const tab = tabStudy();
      const id = tab ?? await transaction(db, ['meta'], 'readonly', tx => requestValue(tx.objectStore('meta').get('active')));
      if (local?.file && local.session) {
        const key = await launcherKey(local.session);
        let sameLaunch = false;
        try {
          const previous = sessionStorage.getItem(tabKey + ':launcher');
          sameLaunch = previous === key ||
            (previous === null && performance.getEntriesByType('navigation')[0]?.type === 'reload');
        } catch { /* Validate the saved launcher source when tab storage is unavailable. */ }
        if (id && !(tab && sameLaunch)) {
          const source = await transaction(db, ['sources'], 'readonly', tx => requestValue(tx.objectStore('sources').get(id)));
          if (!await matchesLauncher(source, local)) return null;
        }
      }
      return getStudy(id);
    },
    updateConfig(id, config) {
      return writeExisting(id, ['meta'], tx => {
        tx.objectStore('studies').put(config, id);
        tx.objectStore('meta').put(studyLabel(config), ['summary', id]);
      });
    },
    saveView(id, view) {
      return writeExisting(id, ['views'], tx => tx.objectStore('views').put(view, id));
    },
    saveRun(id, record) {
      if (record?.origin !== 'computed' || !record.id || !Array.isArray(record.rows) ||
          !Array.isArray(record.rerunCollection)) return Promise.reject(Error('The GSEA run is incomplete.'));
      const {sets, rerunCollection, ...result} = record;
      if (!collectionIds.has(rerunCollection)) collectionIds.set(rerunCollection, newId());
      const collection = collectionIds.get(rerunCollection);
      return writeExisting(id, ['runs', 'collections'], async tx => {
        const runs = tx.objectStore('runs');
        if (await requestValue(runs.index('run').getKey([id, record.id])) !== undefined) return;
        const libraries = tx.objectStore('collections');
        if (await requestValue(libraries.getKey([id, collection])) === undefined)
          libraries.add({studyId: id, id: collection, definitions: rerunCollection});
        runs.add({studyId: id, record: result, collection, tested: sets.map(s => s.id)});
      });
    },
    async clear(id) {
      if (!id) return;
      await transaction(await database(), ['meta', 'studies', 'sources', 'views', 'runs', 'collections'], 'readwrite', async tx => {
        for (const name of ['studies', 'sources', 'views']) tx.objectStore(name).delete(id);
        tx.objectStore('sources').delete(IDBKeyRange.bound([id], [id, []]));
        for (const name of ['runs', 'collections']) {
          const rows = tx.objectStore(name);
          const keys = await requestValue(rows.index('study').getAllKeys(id));
          for (const key of keys) rows.delete(key);
        }
        const meta = tx.objectStore('meta');
        meta.delete(['summary', id]);
        if (await requestValue(meta.get('active')) === id) meta.delete('active');
      });
      notifyCleared(id);
      channel?.postMessage(id);
      try { localStorage.setItem(clearKey, id); } catch { /* A later write also detects deletion. */ }
    }
  };
}
