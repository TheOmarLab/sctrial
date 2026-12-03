// A completed user action is announced to the page as a DOM event. The atlas itself sends nothing:
// only the copy hosted at www.omar-lab.com carries a script that counts these announcements.
export function announce(action) {
  document.dispatchEvent(new CustomEvent('sctrial:activity', { detail: { action } }));
}
