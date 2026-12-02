/* Omitted rows mark unobserved specimens. Blank outcomes mark unmeasured scores. */
(() => {
  'use strict';

  const required = ['participant', 'arm', 'visit', 'population', 'cells'];
  const captureFields = ['specimen:total_cells', 'specimen:observation_status'];
  const maxRows = 50000;
  const maxFeatures = 32;
  const maxBytes = 8 * 1024 * 1024;
  const decimal = /^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/;

  function fieldLabel(value, name, line) {
    const result = value.trim();
    if (!result) throw new Error('Row ' + line + ' has an empty ' + name + '.');
    if (result.length > 160 || /[\u0000-\u001f\u007f]/.test(result)) {
      throw new Error(
        'Row ' + line + ' has an invalid ' + name + '. Use a single line of up to 160 characters.',
      );
    }
    return result;
  }

  const units = {
    gene: 'Recorded expression',
    pathway: 'Pathway score',
    module: 'Module score',
    score: 'Recorded score',
  };

  function featureColumn(header, index) {
    const fraction = header.toLowerCase() === 'fraction:cell fraction';
    const match = /^(gene|pathway|module):(.*)$/i.exec(header);
    const kind = match ? match[1].toLowerCase() : 'score';
    const label = fraction ? 'Cell fraction' : match ? match[2].trim() : header;
    if (!label) throw new Error('Add a name after the molecular prefix in “' + header + '”.');
    return {
      id: 'score_' + (index + 1),
      kind,
      label,
      unit: fraction ? 'Percentage of captured cells' : units[kind],
      inputName: header,
      inputSource: 'csv',
      index,
    };
  }

  function parseRows(text, accept) {
    let field = '',
      fields = [],
      quoted = false,
      closed = false;
    let line = 1,
      start = 1;

    function endField() {
      fields.push(field);
      if (fields.length > required.length + captureFields.length + maxFeatures) {
        throw new Error(
          'Row ' + start + ' has too many fields. Include up to ' + maxFeatures + ' score columns.',
        );
      }
      field = '';
      closed = false;
    }

    function endRow() {
      endField();
      if (fields.length !== 1 || fields[0].trim()) accept(fields, start);
      fields = [];
    }

    for (let i = 0; i < text.length; i++) {
      const character = text[i];
      if (character === '\r' || character === '\n') {
        if (character === '\r' && text[i + 1] === '\n') i++;
        if (quoted) field += '\n';
        else endRow();
        line++;
        if (!quoted) start = line;
      } else if (quoted) {
        if (character !== '"') field += character;
        else if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          quoted = false;
          closed = true;
        }
      } else if (character === ',') {
        endField();
      } else if (closed) {
        if (character !== ' ' && character !== '\t') {
          throw new Error(
            'Row ' + line + ' has text after a closing quote. Use a comma between fields.',
          );
        }
      } else if (character === '"') {
        if (field.trim())
          throw new Error('Row ' + line + ' has a misplaced quote. Enclose the whole field in quotes.');
        field = '';
        quoted = true;
      } else field += character;
    }
    if (quoted) throw new Error('Row ' + start + ' has an unclosed quoted field.');
    endRow();
  }

  function readStudyCSV(text, fileName) {
    if (typeof text !== 'string') throw new Error('Choose a UTF-8 CSV file.');
    if (text.length > maxBytes || new Blob([text]).size > maxBytes) {
      throw new Error(
        'This preview supports CSV files up to 8 MiB. Select a smaller set of participant summaries.',
      );
    }
    const people = new Map(),
      visits = new Set(),
      populations = new Set();
    const keys = new Set(),
      observations = [];
    const specimenTotals = new Map();
    let positions, features, columnCount, hasCapture;

    function readHeader(fields, line) {
      const headers = fields.map((value) => fieldLabel(value, 'column name', line));
      const names = headers.map((name) => name.toLowerCase());
      if (new Set(names).size !== names.length)
        throw new Error('The header has duplicate column names. Give each column a unique name.');
      const missing = required.filter((name) => !names.includes(name));
      if (missing.length) throw new Error('Add the required CSV columns ' + missing.join(', ') + '.');
      hasCapture = captureFields.every(name => names.includes(name));
      const metadata = hasCapture ? [...required, ...captureFields] : required;
      positions = Object.fromEntries(metadata.map(name => [name, names.indexOf(name)]));
      features = headers.flatMap((label, index) =>
        metadata.includes(names[index]) ? [] : [featureColumn(label, index)],
      );
      const duplicateNames = new Set(
        features
          .filter((feature, i) => features.some((other, j) => i !== j && other.label === feature.label))
          .map((feature) => feature.label),
      );
      for (const feature of features) {
        if (duplicateNames.has(feature.label)) feature.label = feature.inputName;
      }
      if (features.length > maxFeatures)
        throw new Error('Include up to ' + maxFeatures + ' score columns.');
      if (!features.length)
        throw new Error('Include at least one numeric score column after the study fields.');
      columnCount = fields.length;
    }

    function readObservation(fields, line) {
      if (observations.length >= maxRows)
        throw new Error('This preview supports up to 50,000 participant-level rows.');
      if (fields.length !== columnCount) {
        throw new Error(
          'Row ' + line + ' has ' + fields.length + (fields.length === 1 ? ' field' : ' fields') + '. The header has ' + columnCount + '.',
        );
      }
      const id = fieldLabel(fields[positions.participant], 'participant ID', line);
      const arm = fieldLabel(fields[positions.arm], 'group label', line);
      const visit = fieldLabel(fields[positions.visit], 'visit label', line);
      const population = fieldLabel(fields[positions.population], 'population label', line);
      const previous = people.get(id);
      if (previous !== undefined && previous !== arm) {
        throw new Error(
          'Row ' + line + ' assigns ' + id + ' to a second group. Use one group per participant.',
        );
      }
      const key = JSON.stringify([id, visit, population]);
      if (keys.has(key)) {
        throw new Error(
          'Row ' +
            line +
            ' repeats ' +
            id +
            ' / ' +
            visit +
            ' / ' +
            population +
            '. Combine replicates before import.',
        );
      }
      const countText = fields[positions.cells].trim();
      const cells = Number(countText);
      if (!decimal.test(countText) || !Number.isSafeInteger(cells) || cells < 0) {
        throw new Error(
          'Row ' + line + ' requires a nonnegative whole population cell count. Omit visits with no specimen.',
        );
      }
      let totalCells = null;
      const observationStatus = cells ? 'observed' : 'zero_population_cells';
      if (hasCapture) {
        const status = fields[positions[captureFields[1]]].trim();
        if (status !== observationStatus)
          throw new Error('Row ' + line + ' has an observation status inconsistent with the population cell count.');
        const total = fields[positions[captureFields[0]]].trim();
        totalCells = Number(total);
        if (!decimal.test(total) || !Number.isSafeInteger(totalCells) || totalCells <= 0 || cells > totalCells)
          throw new Error('Row ' + line + ' requires a positive specimen total at least as large as its population count.');
        const specimen = JSON.stringify([id, visit]);
        if (specimenTotals.has(specimen) && specimenTotals.get(specimen) !== totalCells)
          throw new Error('Row ' + line + ' has a different total cell count for the same specimen.');
        specimenTotals.set(specimen, totalCells);
      }
      const scores = {};
      for (const feature of features) {
        const value = fields[feature.index].trim();
        if (!value) {
          scores[feature.id] = null;
          continue;
        }
        const score = Number(value);
        if (!decimal.test(value) || !Number.isFinite(score)) {
          throw new Error(
            'Row ' + line + ' requires a finite number or an empty field in “' + feature.label + '”.',
          );
        }
        const fraction = feature.inputName.toLowerCase() === 'fraction:cell fraction' ||
          (!hasCapture && feature.inputName === 'Cell fraction');
        if (!cells && (!fraction || score !== 0))
          throw new Error('Row ' + line + ' has no population cells. Only a measured zero cell fraction may have a value.');
        if (feature.inputName.toLowerCase() === 'fraction:cell fraction') {
          if (score < 0 || score > 100)
            throw new Error('Row ' + line + ' requires a cell fraction between 0 and 100 percent.');
          if (totalCells != null) {
            const [mantissa, exponent] = value.toLowerCase().split('e');
            const digits = mantissa.split('.')[1]?.length || 0;
            const rounding = 0.5 * 10 ** (Number(exponent || 0) - digits);
            const expected = 100 * cells / totalCells;
            if (Math.abs(score - expected) > rounding + 4 * Number.EPSILON * Math.max(expected, score))
              throw new Error('Row ' + line + ' has a cell fraction inconsistent with its population and specimen counts.');
          }
        }
        scores[feature.id] = score;
      }
      // Older worksheet exports recorded a zero fraction, but omitted the specimen total.
      const legacyZero = !cells && !hasCapture &&
        features.some(f => f.inputName === 'Cell fraction' && scores[f.id] === 0);
      if (!cells && !hasCapture && !legacyZero)
        throw new Error('Row ' + line + ' has no measured population cells or recorded cell fraction.');
      keys.add(key);
      people.set(id, arm);
      visits.add(visit);
      populations.add(population);
      observations.push({ id, arm, visit, population, cells, scores,
        ...(hasCapture ? {observationStatus, totalCells} : {}) });
    }

    parseRows(text.replace(/^\uFEFF/, ''), (fields, line) => {
      if (positions) readObservation(fields, line);
      else readHeader(fields, line);
    });
    if (!positions) throw new Error('The CSV is empty. Start with the example template.');
    if (!observations.length)
      throw new Error('The CSV contains a header only. Add at least one participant observation.');
    const stem = String(fileName || '')
      .split(/[\\/]/)
      .pop()
      .replace(/\.csv$/i, '')
      .replace(/[\u0000-\u001f\u007f]/g, '')
      .trim();
    return {
      title: stem.slice(0, 100) || 'Imported study',
      source: 'import',
      participants: Array.from(people, ([id, arm]) => ({ id, arm })),
      visits: Array.from(visits),
      populations: Array.from(populations),
      features: features.map(({ index, ...feature }) => feature),
      observations,
      results: {},
    };
  }

  function studyCSVTemplate() {
    const lines = [
      'participant,arm,visit,population,cells,module:Interferon response,module:Cytotoxicity',
    ];
    const visits = ['Baseline', 'Week 4', 'Week 12'];
    const populations = ['CD8 T cells', 'B cells'];
    for (let person = 0; person < 6; person++) {
      const first = person < 3;
      const participant = (first ? 'A' : 'B') + '0' + ((person % 3) + 1);
      for (let t = 0; t < visits.length; t++) {
        if (person === 5 && t === 2) continue;
        for (let c = 0; c < populations.length; c++) {
          const baseline = (person % 3) * 0.08;
          const response = 0.62 + baseline + (first ? 0.27 : 0.13) * t - c * 0.11;
          const cytotoxicity = 0.88 + baseline + (first ? 0.16 : 0.09) * t - c * 0.49;
          lines.push(
            [
              participant,
              first ? 'Arm A' : 'Arm B',
              visits[t],
              populations[c],
              32 + person * 3 + t * 4 + c,
              response.toFixed(2),
              cytotoxicity.toFixed(2),
            ].join(','),
          );
        }
      }
    }
    return lines.join('\r\n') + '\r\n';
  }

  globalThis.readStudyCSV = readStudyCSV;
  globalThis.studyCSVTemplate = studyCSVTemplate;
})();
