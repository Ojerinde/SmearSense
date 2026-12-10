// Microscope scale calibration from white blood cells, as in smearsense/scale.py (change C,
// docs/PROTOCOL_V2.md section 7). A microscope and phone fix the magnification, so the scale is
// calibrated once per setup, without labels, from the size of the white cells the model finds.
//
// While uncalibrated, each field is read at the factors 2^(-k/2), k = 0..8, and the white cell
// sides (square root of box area, in the pixels the detector saw) are pooled per factor. After
// each field the rule of scale.py chooses: keep f = 1 when at least MIN_WBC cells are found and
// their median lies in the validated range widened by TOLERANCE; otherwise the factor whose
// median is closest to the target on a log scale among those with MIN_WBC cells. The setup is
// locked at the first unflagged choice, or at f = 1 with a flag after PROBE_FIELDS fields.

export const N_FACTORS = 9;
export const factorOf = (k) => 2 ** (-k / 2);
export const MIN_WBC = 20;
export const TOLERANCE = 1.25;
export const PROBE_FIELDS = 32;

// Median as numpy computes it: the mean of the two middle values for an even count.
export function median(values) {
  if (!values.length) return 0;
  const v = [...values].sort((a, b) => a - b);
  const m = v.length >> 1;
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

// stats: k -> [white cells found, median side in detector pixels]; ref: { range_px: [lo, hi] }.
// Returns [k, flagged]. Ties on distance go to the larger factor index, as Python's min over
// (distance, factor) tuples picks the smaller factor.
export function choose(stats, ref) {
  const [lo, hi] = ref.range_px;
  const target = Math.sqrt(lo * hi);
  const [n1, m1] = stats[0] || [0, 0];
  if (n1 >= MIN_WBC && lo / TOLERANCE <= m1 && m1 <= hi * TOLERANCE) return [0, false];
  let best = null;
  for (let k = 0; k < N_FACTORS; k++) {
    const [n, m] = stats[k] || [0, 0];
    if (n < MIN_WBC || !(m > 0)) continue;
    const d = Math.abs(Math.log(m / target));
    if (!best || d < best[0] || (d === best[0] && factorOf(k) < factorOf(best[1]))) best = [d, k];
  }
  return best ? [best[1], false] : [0, true];
}

export function statsOf(sidesByK) {
  const out = {};
  for (const [k, s] of Object.entries(sidesByK)) out[k] = [s.length, median(s)];
  return out;
}
