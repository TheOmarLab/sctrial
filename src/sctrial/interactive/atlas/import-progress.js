// The ring follows the current worker stage. Stages without a denominator
// display a scan indicator and leave the native progress element indeterminate.
export function createImportProgress(cancel) {
  const panel = document.createElement('section');
  panel.className = 'im-progress';
  panel.hidden = true;
  panel.setAttribute('aria-label', 'Study import progress');
  panel.innerHTML = `
    <div class="im-scan-head"><span class="im-scan-tag">Study import</span><span data-scan="file"></span></div>
    <div class="im-scan-hero">
      <div class="im-dial" aria-hidden="true"><div class="im-dial-face"><strong data-scan="number"></strong><span data-scan="unit"></span></div></div>
      <div class="im-scan-readout"><span class="im-scan-eyebrow">Current operation</span><h2 data-scan="stage"></h2><p data-scan="detail"></p></div>
    </div>
    <div class="im-scan-rail" aria-hidden="true"><span></span></div>
    <progress class="im-scan-native" data-scan="progress" max="100"></progress>
    <span class="im-scan-native" role="status" aria-live="polite" aria-atomic="true" data-scan="live"></span>
    <div class="im-scan-observed"><div><strong data-scan="cells"></strong><span data-scan="cellScope"></span></div><div><strong data-scan="genes"></strong><span>matrix features</span></div><div><strong data-scan="visits"></strong><span>selected visits</span></div></div>
    <div class="im-scan-foot"><span data-scan="matrix"></span><button type="button">Cancel</button></div>`;
  const ui = Object.fromEntries(
    [...panel.querySelectorAll('[data-scan]')].map((el) => [el.dataset.scan, el])
  );
  panel.querySelector('button').onclick = cancel;
  let context, prior, bucket;
  const format = new Intl.NumberFormat('en-US');
  function start(metadata) {
    context = metadata;
    prior = bucket = null;
    panel.hidden = false;
    ui.file.textContent = context.name;
    ui.cells.textContent = format.format(context.cells);
    ui.cellScope.textContent = 'cells in file';
    ui.genes.parentElement.hidden = !context.features;
    ui.genes.textContent = context.features ? format.format(context.features) : '';
    ui.visits.textContent = context.baseline + ' → ' + context.followup;
    ui.matrix.textContent = context.layer ? 'Matrix · ' + context.layer : 'Population abundance';
    update('Preparing your selected visits…');
  }
  function update(text) {
    if (panel.hidden || !text) return true;
    const pct = text.match(/·\s*(\d{1,3})%\s*$/);
    const percent = pct && +pct[1] <= 100 ? +pct[1] : null;
    const chosen = text.match(/Ranking genes across\s+(.+?)\s+cells/);
    let stage, detail;
    if (chosen) {
      stage = 'Ranking genes';
      detail =
        context.metric === 'mean'
          ? 'Ordering genes by mean expression across the selected cells.'
          : 'Ordering genes by expression variance across the selected cells.';
      ui.cells.textContent = chosen[1];
      ui.cellScope.textContent = 'cells at selected visits';
    } else if (text.startsWith('Reading measured expression')) {
      stage = 'Reading expression';
      detail = 'Measuring the selected genes and pathway members across both visits.';
    } else if (text.startsWith('Reading observation')) {
      stage = 'Reading annotations';
      detail = 'Matching the mapped populations and visits to their cell coordinates.';
    } else if (text.startsWith('Preparing cell coordinates')) {
      stage = 'Building the map';
      detail = 'Preparing cell coordinates and population comparisons.';
    } else if (text.includes('gene set definitions')) {
      stage = 'Reading gene sets';
      detail = text.includes('MSigDB')
        ? 'Opening the selected MSigDB collection.'
        : 'Reading the selected local GMT.';
    } else {
      stage = 'Preparing the atlas';
      detail = text.replace(/…$/, '.');
    }
    const measured = percent !== null;
    panel.classList.toggle('im-determinate', measured);
    ui.number.textContent = measured ? percent + '%' : '';
    ui.unit.textContent = measured ? 'of stage' : '';
    panel.style.setProperty('--im-progress', measured ? percent + '%' : '0%');
    ui.progress.setAttribute('aria-label', stage);
    if (measured) ui.progress.value = percent;
    else ui.progress.removeAttribute('value');
    ui.stage.textContent = stage;
    ui.detail.textContent = detail;
    const currentBucket = measured ? Math.floor(percent / 10) : null;
    const announce = prior !== stage || bucket !== currentBucket;
    if (announce) ui.live.textContent = measured ? stage + ', ' + percent + ' percent.' : stage + '.';
    prior = stage;
    bucket = currentBucket;
    return announce;
  }
  return {
    panel,
    start,
    update,
    stop() {
      panel.hidden = true;
    }
  };
}
