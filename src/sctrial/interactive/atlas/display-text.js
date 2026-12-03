// The form of a noun that agrees with a count: nounFor(1, 'participant') is 'participant' and
// nounFor(12, 'participant') is 'participants'. An irregular plural is given: nounFor(n, 'entry', 'entries').
export function nounFor(count, singular, plural = singular + 's') {
  return count === 1 ? singular : plural;
}

// A value for hover text: more digits than the rounded value shown on the page, without the trailing
// digits of a binary floating-point number (0.43672803172534813 reads 0.43672803).
export function hoverNumber(value) {
  return String(Number(value.toPrecision(8)));
}
