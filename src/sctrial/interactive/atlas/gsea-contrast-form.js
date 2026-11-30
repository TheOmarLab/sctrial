// The configured visit pair defines the atlas. A run may compare another
// observed field within a visit or use another pair of observed visits.
export const contrastFieldsMarkup = `
  <div class="gs-contrast">
    <label>Contrast field<select data-gs="contrastField"></select></label>
    <label><span data-gs="referenceLabel">Reference level</span><select data-gs="referenceLevel"></select></label>
    <button type="button" data-gs="reverse">Swap</button>
    <label><span data-gs="comparisonLabel">Comparison level</span><select data-gs="comparisonLevel"></select></label>
    <label data-gs="visitField">At visit<select data-gs="atVisit"></select></label>
    <label data-gs="armField"><span data-gs="armLabel">Arm filter</span><select data-gs="arm"></select></label>
    <label data-gs="designField">Participant design<select data-gs="design">
      <option value="independent">Independent groups</option>
      <option value="paired">Within participant</option>
    </select></label>
    <p data-gs="designHint" class="gs-design-hint" aria-live="polite"></p>
  </div>`;

function options(select, values, selected) {
  select.replaceChildren(...values.map(value => new Option(value, value)));
  select.value = selected;
}

function remainingFilter(scope, field) {
  const remaining = [];
  for (let clause = scope; clause; clause = clause.and)
    if (clause.column !== field) remaining.push({column: clause.column, code: clause.code, label: clause.label});
  return remaining.reduceRight((and, clause) => and ? {...clause, and} : clause, null);
}

export function createContrastForm(ui, onChange) {
  let source, spec, filters, available = [], request = 0, error = '', ready = false, arm;
  function current() {
    const visit = spec.kind === 'visit';
    const filter = remainingFilter(filters, spec.field);
    const activeArm = spec.kind === 'arm' ? 'all' : arm;
    const armValue = arm === source.arm && source.redo?.armValue != null
      ? source.redo.armValue : source.arms?.find(item => item.id === activeArm)?.label;
    const groupLabel = spec.kind === 'arm' || (activeArm === 'all' && !source.mapping?.arm) ? '' : armValue;
    const armLabel = [groupLabel, filter?.column, filter?.label, filter?.and?.column, filter?.and?.label]
      .filter(Boolean).join(' · ');
    const visits = visit ? [spec.reference, spec.comparison] : source.visits.includes(spec.atVisit)
      ? [...source.visits] : [source.visits[0], spec.atVisit];
    return { ...source, contrastSpec: {...spec}, arm: activeArm, armLabel,
      armValue: activeArm === 'all' ? null : armValue, fieldScope: filter, visits,
      mapping: {...source.mapping, baseline: visits[0], followup: visits[1]} };
  }
  function render() {
    const visit = spec.kind === 'visit';
    const arms = source.arms || [];
    ui.referenceLabel.textContent = visit ? 'Reference visit' : 'Reference level';
    ui.comparisonLabel.textContent = visit ? 'Comparison visit' : 'Comparison level';
    options(ui.referenceLevel, available, spec.reference);
    options(ui.comparisonLevel, available, spec.comparison);
    for (const option of ui.referenceLevel.options) option.disabled = option.value === spec.comparison;
    for (const option of ui.comparisonLevel.options) option.disabled = option.value === spec.reference;
    ui.reverse.disabled = !ready;
    ui.referenceLevel.disabled = ui.comparisonLevel.disabled = !ready;
    ui.reverse.textContent = visit ? 'Swap visits' : 'Swap levels';
    ui.atVisit.parentElement.hidden = visit;
    options(ui.atVisit, source.visitLevels?.length ? source.visitLevels : source.visits, spec.atVisit);
    ui.armLabel.textContent = 'Arm filter' + (source.mapping?.arm ? ' · ' + source.mapping.arm : '');
    ui.armField.hidden = spec.kind === 'arm' || arms.length < 2;
    ui.arm.replaceChildren(...arms.map(item => new Option(item.label, item.id)));
    ui.arm.value = spec.kind === 'arm' ? 'all' : arm;
    ui.designField.hidden = visit;
    ui.design.value = spec.design;
    ui.design.disabled = !visit && spec.field === source.mapping.population;
    const conditional = ui.model.value === 'preranked';
    ui.model.replaceChildren(new Option(spec.design === 'independent' ? 'Participant group-label permutations'
      : visit ? 'Paired visit swaps' : 'Paired level swaps', spec.design), new Option('Size-matched gene sets', 'preranked'));
    ui.model.value = conditional ? 'preranked' : spec.design;
    const repeat = spec.design === 'paired';
    ui.designHint.textContent = error || (!ready ? 'Reading observed levels…' :
      'Positive NES indicates enrichment toward the upper end of the ' + spec.comparison + ' − ' + spec.reference +
      ' ranking. Negative NES indicates enrichment toward the lower end. ' +
      (repeat ? 'Genes are ranked by the mean within-participant change in expression.'
        : 'Genes are ranked by the difference in group means of participant-specific mean expression at the selected visit.'));
  }
  function notify(restoring = false) {
    render();
    onChange(current(), restoring);
  }
  function defaults() {
    const mapping = source.mapping;
    return {kind:'visit', field: mapping?.visit || 'Visit', reference: source.visits[0],
      comparison:source.visits[1], design:'paired', atVisit:null};
  }
  function populate(suggested, initial) {
    const token = ++request;
    available = [];
    ready = false;
    error = '';
    const apply = (values) => {
      if (token !== request) return;
      available = [...new Set(values)];
      ready = available.length >= 2;
      if (!ready) error = 'This field needs at least two observed levels for a contrast.';
      const defaults = available.filter(value => value !== suggested.comparison);
      spec.reference = available.includes(suggested.reference) ? suggested.reference : defaults[0] || '';
      spec.comparison = available.includes(suggested.comparison) && suggested.comparison !== spec.reference
        ? suggested.comparison : available.find(value => value !== spec.reference) || '';
      if (initial && source.contrastSpec && (!available.includes(suggested.reference) || !available.includes(suggested.comparison))) {
        ready = false;
        error = 'A level in the saved contrast is unavailable. Choose another field or visit.';
      }
    };
    if (spec.kind === 'visit') {
      apply(source.visitLevels?.length ? source.visitLevels : source.visits);
      return;
    }
    Promise.resolve().then(() => source.readContrastLevels(spec.field, spec.atVisit)).then(values => {
      if (token !== request) return;
      apply(values);
      notify(initial);
    }).catch(cause => {
      if (token !== request) return;
      error = cause.message || 'Unable to read the observed levels.';
      notify(initial);
    });
  }
  function open(next) {
    source = next;
    arm = next.arm;
    filters = next.fieldScope;
    spec = {...(next.contrastSpec || defaults())};
    const columns = [new Option('Visit · ' + (source.mapping?.visit || 'Visit'), 'visit')];
    if (source.mapping?.arm && source.mapping.arm !== source.mapping.visit)
      columns.push(new Option('Study arm · ' + source.mapping.arm, 'arm'));
    if (source.mapping?.population) columns.push(new Option('Cell type · ' + source.mapping.population, 'obs:' + source.mapping.population));
    const group = document.createElement('optgroup');
    group.label = 'Observation fields';
    for (const field of source.observationFields || []) group.append(new Option(field, 'obs:' + field));
    if (group.children.length) columns.push(group);
    ui.contrastField.replaceChildren(...columns);
    ui.contrastField.value = spec.kind === 'obs' ? 'obs:' + spec.field : spec.kind;
    populate({...spec}, true);
    render();
    return current();
  }
  ui.contrastField.onchange = () => {
    const key = ui.contrastField.value;
    spec = key === 'visit' ? defaults() : {kind: key === 'arm' ? 'arm' : 'obs',
      field: key === 'arm' ? source.mapping.arm : key.slice(4), reference:'', comparison:'',
      design: key === 'obs:' + source.mapping.population ? 'paired' : 'independent', atVisit: source.visits.includes(source.selectedVisit) ? source.selectedVisit : source.visits[0]};
    populate({...spec}, false);
    notify();
  };
  ui.referenceLevel.onchange = () => { spec.reference = ui.referenceLevel.value; notify(); };
  ui.comparisonLevel.onchange = () => { spec.comparison = ui.comparisonLevel.value; notify(); };
  ui.reverse.onclick = () => { [spec.reference,spec.comparison] = [spec.comparison,spec.reference]; notify(); };
  ui.atVisit.onchange = () => {
    spec.atVisit = ui.atVisit.value;
    populate({...spec}, false);
    notify();
  };
  ui.arm.onchange = () => { arm = ui.arm.value; notify(); };
  ui.design.onchange = () => { spec.design = ui.design.value; notify(); };
  return { open, close() { request++; source = null; }, get ready() { return ready; } };
}
