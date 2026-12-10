// SmearSense slide decision; mirrors smearsense/score.py.
//
// Rule v1 (the rule in use; docs/PROTOCOL_V2.md section 7): the slide is called infected
// when its predicted parasites per field reach the cut-off c chosen on validation
// (Youden's J). The slide logit is z = ln((n + 0.5) / (c f + 0.5)) for n parasites over f
// fields, zero exactly at the cut-off.
//
// Rule v2 (kept for comparison; it did not meet its criterion): with n predicted parasites and W predicted
// white blood cells, a blank slide of the same size would show N false parasites, N
// negative binomial with mean lam * W and variance phi * lam * W (Poisson when phi = 1),
// lam and phi fitted on blank validation fields. The slide is called infected when
// P(N >= n) < 0.05, the limit-of-blank rule of CLSI EP17-A2. z = ln 0.05 - ln P(N >= n)
// is the slide logit; temperature scaling turns it into a probability and the referral
// threshold (conformal risk control) sends low-confidence slides to a microscopist.

export const BLANK_LEVEL = 0.05;
export const WBC_PER_UL = 8000; // WHO MM-SOP-09
export const WHO_WBC_COUNT = 200; // WHO MM-SOP-09: count parasites against 200 white blood cells

// Lanczos approximation of ln Gamma (g = 7, n = 9), accurate to about 1e-15.
const LANCZOS = [0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
  -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6, 1.5056327351493116e-7];

export function lgamma(x) {
  if (x < 0.5) return Math.log(Math.PI / Math.abs(Math.sin(Math.PI * x))) - lgamma(1 - x);
  x -= 1;
  let a = LANCZOS[0];
  const t = x + 7.5;
  for (let i = 1; i < 9; i++) a += LANCZOS[i] / (x + i);
  return 0.5 * Math.log(2 * Math.PI) + (x + 0.5) * Math.log(t) - t + Math.log(a);
}

function logPmf(k, mu, phi) {
  if (phi <= 1 + 1e-9) return k * Math.log(mu) - mu - lgamma(k + 1); // Poisson
  const r = mu / (phi - 1), p = 1 / phi; // scipy nbinom(r, p): mean r (1 - p) / p = mu, variance phi mu
  return lgamma(k + r) - lgamma(r) - lgamma(k + 1) + r * Math.log(p) + k * Math.log(1 - p);
}

function logSumExp(a, b) {
  if (a === -Infinity) return b;
  if (b === -Infinity) return a;
  const m = Math.max(a, b);
  return m + Math.log(Math.exp(a - m) + Math.exp(b - m));
}

// ln P(N >= n) for a blank slide with w predicted white blood cells.
export function logTail(n, w, blank) {
  if (n <= 0) return 0;
  const mu = Math.max(blank.rate_per_wbc * Math.max(1, w), 1e-12);
  const phi = blank.dispersion;
  const variance = phi <= 1 + 1e-9 ? mu : phi * mu;
  let out;
  if (n - 1 < mu) {
    // the tail is large: one minus the lower sum
    let lower = -Infinity;
    for (let k = 0; k < n; k++) lower = logSumExp(lower, logPmf(k, mu, phi));
    out = Math.log(Math.max(1e-300, -Math.expm1(lower)));
  } else {
    // the tail is small: sum the upper terms until they no longer matter
    let s = -Infinity;
    const stop = n + 50 + Math.ceil(40 * Math.sqrt(variance));
    for (let k = n; k < stop; k++) {
      const t = logPmf(k, mu, phi);
      s = logSumExp(s, t);
      if (k > mu && t < s - 40) break;
    }
    out = s;
  }
  return Math.max(Math.min(out, 0), -700);
}

export function slideLogit(nPar, nWbc, blank) {
  return Math.log(BLANK_LEVEL) - logTail(nPar, nWbc, blank);
}

export function slideLogitV1(nPar, nFields, cutoff) {
  return Math.log((nPar + 0.5) / (cutoff * nFields + 0.5));
}

// The decision for a slide, from its running counts and the model's validation constants.
export function decide(nPar, nWbc, nFields, model) {
  const v1 = model.rule === "v1";
  const z = v1 ? slideLogitV1(nPar, nFields, model.slide_cutoff) : slideLogit(nPar, nWbc, model.blank);
  const zt = Math.max(-700, Math.min(700, z / model.temperature));
  const p = 1 / (1 + Math.exp(-zt));
  const confidence = Math.max(p, 1 - p);
  const infected = v1 ? z >= 0 : z > 0;
  const refer = confidence < model.refer_below_confidence;
  return {
    infected, refer, probability: p, confidence, z,
    density_per_ul: nWbc > 0 ? (nPar / nWbc) * WBC_PER_UL : null,
    cutoff_count: v1 ? model.slide_cutoff * nFields : null,
    wbc_progress: Math.min(1, nWbc / WHO_WBC_COUNT),
  };
}
