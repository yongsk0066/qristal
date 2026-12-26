// Preserve the distinction between fitted lattice weights and optical ordering.
export function observationPlan({ adaptive, rail }) {
  const features = [];
  if (adaptive) features.push('qristal-bench/adaptive-lattice');
  if (rail) features.push('qristal-bench/rail-observation');
  return {
    cargo: features.length ? ['--features', features.join(',')] : [],
    expected: (adaptive ? 'adaptive' : 'analytic') + (rail ? '+rail' : ''),
  };
}
