// Microscope scale calibration from white blood cells, as smearsense/scale.py chooses it.

export const N_FACTORS = 9;
export const MIN_WBC = 20;
export const TOLERANCE = 1.25;
export const PROBE_FIELDS = 32;

export const factorOf = (k) => 2 ** (-k / 2);

export function median(values) {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = sorted.length >> 1;
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

export function statsOf(sidesByFactor) {
  const stats = {};
  for (const [k, sides] of Object.entries(sidesByFactor)) stats[k] = [sides.length, median(sides)];
  return stats;
}

// stats: factor index -> [white cells, median side in detector pixels]. Returns [factor index, flagged].
export function choose(stats, ref) {
  const [lo, hi] = ref.range_px;
  const target = Math.sqrt(lo * hi);
  const [n1, m1] = stats[0] || [0, 0];
  if (n1 >= MIN_WBC && lo / TOLERANCE <= m1 && m1 <= hi * TOLERANCE) return [0, false];
  let best = null;
  for (let k = 0; k < N_FACTORS; k++) {
    const [n, m] = stats[k] || [0, 0];
    if (n < MIN_WBC || !(m > 0)) continue;
    const distance = Math.abs(Math.log(m / target));
    if (!best || distance < best[0] || (distance === best[0] && k > best[1])) best = [distance, k];
  }
  return best ? [best[1], false] : [0, true];
}
