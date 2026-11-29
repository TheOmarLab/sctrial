// Store each uploaded study and each completed run under independent keys. Editing
// the view never rewrites the H5AD, and separate tabs cannot replace one another's runs.
const namespace = 'sctrial-atlas-session' + (location.protocol === 'file:' ? ':' + location.pathname : '');
const tabKey = namespace + ':active';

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
    kind: 'file', file: source, name: source.name, lastModified: source.lastModified
  };
  if (!source?.session || source.url !== '/local/h5ad') throw Error('The local study source is unavailable.');
  return {kind: 'launcher', name: source.name, size: source.size, url: source.url, key: await launcherKey(source.session)};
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
        sources.add({kind: 'fileBlocks', name: file.name, lastModified: file.lastModified,
          size: file.size, type: file.type, blockSize}, id);
        tx.objectStore('studies').add(config, id);
        tx.objectStore('meta').put(id, 'active');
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
    if (!id) return false;
    return transaction(await database(), ['studies', ...stores], 'readwrite', async tx => {
      if (await requestValue(tx.objectStore('studies').getKey(id)) === undefined) return false;
      await work(tx);
      return true;
    });
  }
  return {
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
          tx.objectStore('meta').put(id, 'active');
        });
      }
      rememberTab(id);
      return id;
    },
    async matchesLauncher(saved, local) {
      if (!local?.file) return saved?.source?.kind !== 'launcher';
      const s = saved?.source;
      return s?.kind === 'launcher' && s.url === local.file.url && s.name === local.file.name &&
        s.size === local.file.size && Boolean(local.session) && s.key === await launcherKey(local.session);
    },
    async getActive() {
      const db = await database();
      const tab = tabStudy();
      return transaction(db, ['meta', 'studies', 'sources', 'views', 'runs', 'collections'], 'readonly', async tx => {
        const id = tab ?? await requestValue(tx.objectStore('meta').get('active'));
        if (!id) return null;
        const [storedSource, config, view, rows, collections] = await Promise.all([
          requestValue(tx.objectStore('sources').get(id)),
          requestValue(tx.objectStore('studies').get(id)),
          requestValue(tx.objectStore('views').get(id)),
          requestValue(tx.objectStore('runs').index('study').getAll(id)),
          requestValue(tx.objectStore('collections').index('study').getAll(id))
        ]);
        if (!storedSource || !config) return null;
        const source = await restoredSource(tx.objectStore('sources'), id, storedSource);
        rememberTab(id);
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
    },
    updateConfig(id, config) {
      return writeExisting(id, [], tx => tx.objectStore('studies').put(config, id));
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
        if (await requestValue(meta.get('active')) === id) meta.delete('active');
      });
      if (tabStudy() === id) rememberTab(null);
    }
  };
}
