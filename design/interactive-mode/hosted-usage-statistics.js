// Usage statistics of the hosted cell atlas.
//
// build_hosted_atlas.py adds this script to the copy of the atlas that is served at
// https://www.omar-lab.com/sctrial/atlas/. The installed package, the local launcher and the single
// HTML file do not contain it and send no usage data.
//
// The script counts page visits, the functions used and the minutes of use with Umami
// (https://umami.is). It loads no script of another party. Every request is written out below:
// a constant page address and title, the browser language, the screen size, the referring site and
// an action name from a fixed list. Nothing is read from the study, the page title or the page
// address, and no cookie is set.
(() => {
  'use strict';

  const service = 'https://gateway.umami.is/api/send';
  const website = 'de8aa470-fd28-451e-a955-748a7112b2f4';
  const host = 'www.omar-lab.com';
  const address = '/sctrial/atlas/';
  const title = 'sctrial cell atlas';
  const actions = new Set([
    'h5ad-opened',
    'csv-opened',
    'stored-gsea-opened',
    'study-reopened',
    'expression-opened',
    'pathways-opened',
    'participants-opened',
    'gsea-run',
    'export'
  ]);
  const notice =
    'This page records anonymous visit and feature-use counts with Umami, without cookies. ' +
    'No study data, file name or result is transmitted.';
  const minuteLimit = 180;

  // A visitor who has asked not to be tracked, and the owner who has excluded a browser in the way
  // Umami documents, are not counted.
  const declined = () => {
    const asked = window.doNotTrack || navigator.doNotTrack || navigator.msDoNotTrack;
    if (asked === '1' || asked === 1 || asked === 'yes' || navigator.globalPrivacyControl === true) return true;
    try {
      return Boolean(localStorage.getItem('umami.disabled'));
    } catch {
      return false;
    }
  };
  const footer = document.querySelector('.site-footer');
  if (
    location.protocol !== 'https:' ||
    location.hostname !== host ||
    !location.pathname.startsWith(address) ||
    !footer ||
    declined()
  )
    return;

  const stated = document.createElement('small');
  stated.textContent = notice;
  stated.style.cssText = 'display:block;margin:7px 2px 0;font-size:11px;color:#97a8ae';
  footer.append(stated);

  // The site a visitor came from, without its path. A page of this site is named by its path.
  const referrer = (() => {
    try {
      const from = new URL(document.referrer);
      return from.origin === location.origin ? from.pathname : from.origin + '/';
    } catch {
      return '';
    }
  })();

  // Umami returns a token that keeps the requests of one visit together; it is sent back unchanged.
  let token;
  let failures = 0;
  let pending = Promise.resolve();
  const send = async (name) => {
    if (failures > 1) return;
    const payload = {
      website,
      hostname: host,
      url: address,
      title,
      language: navigator.language || '',
      screen: screen.width + 'x' + screen.height,
      referrer
    };
    if (name) payload.name = name;
    const headers = {
      'Content-Type': 'application/json',
      'x-umami-website-id': website,
      'x-umami-hostname': host
    };
    if (token) headers['x-umami-cache'] = token;
    try {
      const response = await fetch(service, {
        method: 'POST',
        keepalive: true,
        credentials: 'omit',
        referrerPolicy: 'no-referrer',
        headers,
        body: JSON.stringify({ type: 'event', payload })
      });
      if (!response.ok) throw Error(String(response.status));
      const answer = await response.json();
      failures = answer.disabled ? 2 : 0;
      if (typeof answer.cache === 'string') token = answer.cache;
    } catch {
      // Counting never affects the atlas: after two failed requests in a row it stops for this page.
      failures += 1;
    }
  };
  const report = (name) => {
    pending = pending.then(() => send(name));
  };

  // Each function is reported once per page load, so a count is the number of page loads that used
  // it. Umami joins the page loads of one browser within an hour into one visit.
  const used = new Set();
  document.addEventListener('sctrial:activity', (event) => {
    const action = event.detail?.action;
    if (!actions.has(action) || used.has(action)) return;
    used.add(action);
    report(action);
  });

  // One signal for each minute in which the page was visible and in focus. Umami measures the length
  // of a visit from its first to its last request, so these signals are what give a visit its length.
  const step = 5000;
  let engaged = 0;
  let minutes = 0;
  let last = performance.now();
  setInterval(() => {
    const now = performance.now();
    const elapsed = Math.min(now - last, 2 * step);
    last = now;
    if (minutes >= minuteLimit || document.visibilityState !== 'visible' || !document.hasFocus()) return;
    engaged += elapsed;
    if (engaged < 60000) return;
    engaged -= 60000;
    minutes += 1;
    report('active');
  }, step);

  report();
})();
