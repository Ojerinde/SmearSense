// Slide decision, rule v1 of smearsense/score.py.

export const WBC_PER_UL = 8000;
export const WHO_WBC_COUNT = 200;
export const WHO_NEGATIVE_FIELDS = 100;

export function slideLogit(nPar, nFields, cutoff) {
  return Math.log((nPar + 0.5) / (cutoff * nFields + 0.5));
}

export function decide(nPar, nWbc, nFields, model) {
  const z = slideLogit(nPar, nFields, model.slide_cutoff);
  const scaled = Math.max(-700, Math.min(700, z / model.temperature));
  const probability = 1 / (1 + Math.exp(-scaled));
  const confidence = Math.max(probability, 1 - probability);
  return {
    infected: z >= 0,
    refer: confidence < model.refer_below_confidence,
    probability,
    confidence,
    z,
    density_per_ul: nWbc > 0 ? (nPar / nWbc) * WBC_PER_UL : null,
    cutoff_count: model.slide_cutoff * nFields,
  };
}
