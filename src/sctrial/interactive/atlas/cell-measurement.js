const format = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 6 });

export function displayCellMeasurement(output, state, feature, row) {
  const unavailable = feature.label + ' · cell measurement unavailable';
  output.textContent = unavailable;
  if (!state.readMapSignal) return;
  output.textContent = feature.label + ' · reading cell measurement…';
  state.readMapSignal(feature.id).then(values => {
    const value = values?.[row];
    output.textContent = Number.isFinite(value) ? feature.label + ' ' + format.format(value) + ' ' + feature.unit : unavailable;
  }).catch(() => { output.textContent = unavailable; });
}
