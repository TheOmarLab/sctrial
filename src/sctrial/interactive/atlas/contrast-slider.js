// Each stop selects an observed category or an existing enrichment contrast.
export function createContrastSlider({ options, onSelect }) {
  const axis = document.getElementById('contrastAxis'),
    track = document.getElementById('timeTrack');
  const labels = [...document.querySelectorAll('.playback [data-visit]')];
  const readout = document.getElementById('blendLabel');
  let choices = [],
    keys = '',
    current;
  function refresh() {
    choices = options();
    const next = choices.map((x) => x.id).join('/');
    if (next !== keys) {
      const old = axis.value;
      axis.replaceChildren(...choices.map((item) => new Option(item.name, item.id)));
      if (choices.some((item) => item.id === old)) axis.value = old;
      keys = next;
    }
    current = choices.find((x) => x.id === axis.value);
    if (!current) {
      track.disabled = true;
      labels.forEach((b) => {
        b.textContent = '';
      });
      readout.textContent = '';
      return;
    }
    const items = current.items;
    const i = Math.max(
      0,
      items.findIndex((item) => item.id === current.value)
    );
    const max = items.length - 1;
    axis.disabled = choices.length < 2;
    track.min = '0';
    track.max = String(current.id === 'visit' ? 100 : Math.max(1, max));
    track.step = current.id === 'visit' ? '100' : '1';
    track.value = String(current.id === 'visit' ? i * 100 : i);
    track.disabled = !max;
    track.setAttribute('aria-label', current.name + ' slider');
    track.setAttribute('aria-valuetext', items[i]?.label || '');
    track.style.setProperty('--played', (max ? (100 * i) / max : 0) + '%');
    labels.forEach((b, j) => {
      const index = j ? max : 0;
      b.textContent = items[index]?.label || '';
      b.setAttribute('aria-pressed', String(i === index));
    });
    readout.textContent = max > 1 && i > 0 && i < max ? items[i].label : '';
  }
  function select(i) {
    if (current?.items[i]) onSelect(current.id, current.items[i].id);
  }
  track.oninput = () =>
    select(current?.id === 'visit' ? Math.round(track.valueAsNumber / 100) : track.valueAsNumber);
  axis.onchange = refresh;
  return {
    refresh,
    endpoint(last) {
      if (current) select(last ? current.items.length - 1 : 0);
    }
  };
}
