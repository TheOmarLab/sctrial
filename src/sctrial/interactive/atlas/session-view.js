// A small tab-local checkpoint covers a refresh before the IndexedDB view write finishes.
// The H5AD and completed analyses are stored separately in IndexedDB.
const viewKey = 'sctrial.atlas.last-view.v1';

export function createViewCheckpoint(store, current, capture, onError) {
  let last = '', scheduled = false, suspended = false;
  const flush = () => {
    scheduled = false;
    const library = current();
    if (suspended || !library?.sessionId || library.resultsOnly) return;
    const id = library.sessionId, view = capture();
    if (!view) return;
    const json = JSON.stringify({ id, view });
    if (json === last) return;
    last = json;
    try { sessionStorage.setItem(viewKey, json); } catch { /* IndexedDB is independent. */ }
    store.saveView(id, view).catch(error => {
      if (current() === library && last === json) { last = ''; onError(error.message); }
    });
  };
  function schedule() {
    if (scheduled || suspended || !current()?.sessionId) return;
    scheduled = true;
    queueMicrotask(flush);
  }
  window.addEventListener('pagehide', flush);
  document.addEventListener('visibilitychange', () => { if (document.hidden) flush(); });
  // Plot controls can update their own local state without rerendering the atlas.
  for (const type of ['click', 'input', 'change', 'pointerup', 'keyup'])
    document.addEventListener(type, schedule);
  return {
    schedule, flush,
    suspend(value) { suspended = value; if (value) last = ''; },
    read(saved) {
      try {
        const local = JSON.parse(sessionStorage.getItem(viewKey));
        if (local?.id === saved.id) return local.view;
      } catch { /* Use the durable view when tab storage is unavailable. */ }
      return saved.view;
    },
    clear() {
      last = '';
      try { sessionStorage.removeItem(viewKey); } catch { /* No tab checkpoint. */ }
    }
  };
}
