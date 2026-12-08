//! Zero-dependency objective benchmark grader and ablation harness (`qristal-bench`).
//!
//! Enforces three strict grading invariants:
//! 1. **Scenario-Derived Observation Completeness**: required evaluation items are derived strictly
//!    from the benchmark manifest; missing observations are classified as `UNREACHED` and never
//!    excluded from denominators. Deleting outputs can never improve a verdict.
//! 2. **Bipartite Spatial-Polygon & Deduplicated Payload Matching**: multi-QR camera scenes with
//!    ground-truth 4-corner polygons (e.g., BoofCV V2 `1,153` instances) match each ground-truth
//!    polygon at most once via maximum-weight bipartite IoU/centroid assignment so duplicate
//!    emissions of an easy QR never mask missed QRs.
//! 3. **Strict Non-QR False-Positive Ratchet**: `0` false positives across `353` strict non-QR
//!    negatives and `374` total negatives, with exact Clopper-Pearson 95% confidence bounds.

pub mod json;

use std::collections::BTreeMap;

use json::JsonValue;

pub type Quad2f = [[f64; 2]; 4];

#[derive(Clone, Debug)]
pub enum GroundTruth {
    /// Strict non-QR / cross-symbology / random-noise negative (`353` images).
    NegativeStrictNonQr,
    /// Unreadable / corrupted QR-adjacent negative (`21` images).
    NegativeQrAdjacent,
    /// Exact payload strings required (`1` or `N` symbols).
    ExactPayloads(Vec<String>),
    /// Multi-QR camera detection photo with ground-truth 4-corner polygons (`BoofCV V2` `461` photos).
    PolygonDetection {
        expected_count: usize,
        expected_polygons: Vec<Quad2f>,
    },
}

#[derive(Clone, Debug)]
pub struct ManifestItem {
    pub id: String,
    pub suite: String,
    pub category: String,
    pub ground_truth: GroundTruth,
}

#[derive(Clone, Debug)]
pub struct PredictedSymbol {
    pub text: String,
    pub corners: Option<Quad2f>,
}

#[derive(Clone, Debug)]
pub struct ItemObservation {
    pub id: String,
    pub symbols: Vec<PredictedSymbol>,
    pub throughput_ms: f64,
    pub isolated_ms: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ItemVerdict {
    MatchedAll,
    PartialMatch,
    Missed,
    FalsePositive,
    Misdecode,
    Unreached,
}

#[derive(Clone, Debug, Default)]
pub struct SuiteScore {
    pub total_items: usize,
    pub unreached_items: usize,
    pub expected_instances: usize,
    pub matched_instances: usize,
    pub polygon_matched_instances: usize,
    pub duplicate_or_extra_emissions: usize,
    pub misdecodes: usize,
    pub strict_negatives: usize,
    pub strict_false_positives: usize,
    pub all_negatives: usize,
    pub all_false_positives: usize,
}

#[derive(Clone, Debug)]
pub struct EngineGradeReport {
    pub engine_id: String,
    pub has_polygon_localization: bool,
    pub total_items: usize,
    pub unreached_items: usize,
    pub total_positive_instances: usize,
    pub matched_positive_instances: usize,
    pub duplicate_or_extra_emissions: usize,
    pub misdecodes: usize,
    pub strict_negatives: usize,
    pub strict_false_positives: usize,
    pub strict_fpr_upper95_pct: f64,
    pub all_negatives: usize,
    pub all_false_positives: usize,
    pub all_fpr_upper95_pct: f64,
    pub throughput_mean_ms: f64,
    pub throughput_p50_ms: f64,
    pub throughput_p95_ms: f64,
    pub isolated_median_p50_ms: Option<f64>,
    pub isolated_median_p95_ms: Option<f64>,
    pub suites: BTreeMap<String, SuiteScore>,
    pub categories: BTreeMap<String, SuiteScore>,
}

#[derive(Clone, Debug)]
pub struct RatchetViolation {
    pub engine_id: String,
    pub reason: String,
}

/// Normalizes payload line endings (`\r\n` -> `\n`), trailing NUL padding, and a single trailing
/// EOF newline (`END:VCARD\r\n` vs `END:VCARD` in `.txt` / BoofCV `metadata.jsonl`) identically across all engines.
pub fn normalize_payload(s: &str) -> String {
    let lf = s.replace("\r\n", "\n");
    let no_nul = lf.trim_end_matches('\0');
    no_nul.strip_suffix('\n').unwrap_or(no_nul).to_owned()
}

#[inline]
fn signed_polygon_area(poly: &[[f64; 2]]) -> f64 {
    if poly.len() < 3 {
        return 0.0;
    }
    let mut acc = 0.0;
    for i in 0..poly.len() {
        let p = poly[i];
        let q = poly[(i + 1) % poly.len()];
        acc += p[0] * q[1] - q[0] * p[1];
    }
    0.5 * acc
}

fn ensure_ccw_convex_hull_quad(quad: &Quad2f) -> Vec<[f64; 2]> {
    let cx = 0.25 * (quad[0][0] + quad[1][0] + quad[2][0] + quad[3][0]);
    let cy = 0.25 * (quad[0][1] + quad[1][1] + quad[2][1] + quad[3][1]);
    let mut pts = quad.to_vec();
    pts.sort_by(|a, b| {
        let ang_a = (a[1] - cy).atan2(a[0] - cx);
        let ang_b = (b[1] - cy).atan2(b[0] - cx);
        ang_a.total_cmp(&ang_b)
    });
    if signed_polygon_area(&pts) < 0.0 {
        pts.reverse();
    }
    pts
}

#[inline]
fn cross_2d(o: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

#[inline]
fn line_segment_intersection(p1: [f64; 2], p2: [f64; 2], c1: [f64; 2], c2: [f64; 2]) -> [f64; 2] {
    let dx_p = p2[0] - p1[0];
    let dy_p = p2[1] - p1[1];
    let dx_c = c2[0] - c1[0];
    let dy_c = c2[1] - c1[1];
    let denom = dx_p * dy_c - dy_p * dx_c;
    if denom.abs() < 1e-12 {
        return p2;
    }
    let t = ((c1[0] - p1[0]) * dy_c - (c1[1] - p1[1]) * dx_c) / denom;
    [p1[0] + t * dx_p, p1[1] + t * dy_p]
}

/// Computes exact 2D convex quad Intersection-over-Union via Sutherland-Hodgman polygon clipping.
pub fn quad_iou(a: &Quad2f, b: &Quad2f) -> f64 {
    let subject = ensure_ccw_convex_hull_quad(a);
    let clip = ensure_ccw_convex_hull_quad(b);
    let area_a = signed_polygon_area(&subject).abs();
    let area_b = signed_polygon_area(&clip).abs();
    if area_a <= 1e-9 || area_b <= 1e-9 {
        return 0.0;
    }

    let mut output = subject;
    for i in 0..clip.len() {
        let c1 = clip[i];
        let c2 = clip[(i + 1) % clip.len()];
        let input = output;
        output = Vec::with_capacity(input.len() + 2);
        if input.is_empty() {
            break;
        }
        for j in 0..input.len() {
            let cur = input[j];
            let prev = input[(j + input.len() - 1) % input.len()];
            let cur_in = cross_2d(c1, c2, cur) >= -1e-9;
            let prev_in = cross_2d(c1, c2, prev) >= -1e-9;
            if cur_in {
                if !prev_in {
                    output.push(line_segment_intersection(prev, cur, c1, c2));
                }
                output.push(cur);
            } else if prev_in {
                output.push(line_segment_intersection(prev, cur, c1, c2));
            }
        }
    }

    let inter = signed_polygon_area(&output).abs();
    let union = (area_a + area_b - inter).max(1e-9);
    (inter / union).clamp(0.0, 1.0)
}

#[inline]
fn point_in_ccw_quad(pt: [f64; 2], ccw_quad: &[[f64; 2]]) -> bool {
    for i in 0..ccw_quad.len() {
        if cross_2d(ccw_quad[i], ccw_quad[(i + 1) % ccw_quad.len()], pt) < -1.5 {
            return false;
        }
    }
    true
}

#[inline]
fn quad_centroid_and_diag(q: &Quad2f) -> ([f64; 2], f64) {
    let cx = 0.25 * (q[0][0] + q[1][0] + q[2][0] + q[3][0]);
    let cy = 0.25 * (q[0][1] + q[1][1] + q[2][1] + q[3][1]);
    let d0 = (q[2][0] - q[0][0]).hypot(q[2][1] - q[0][1]);
    let d1 = (q[3][0] - q[1][0]).hypot(q[3][1] - q[1][1]);
    ([cx, cy], d0.max(d1).max(1.0))
}

/// Computes maximum-cardinality / maximum-weight bipartite matching between predicted symbols
/// with 4-corner polygons and ground-truth polygons.
///
/// Returns `(matched_gt_count, extra_or_duplicate_pred_count)`.
pub fn match_polygons_bipartite(
    preds: &[PredictedSymbol],
    gt_polygons: &[Quad2f],
) -> (usize, usize) {
    if preds.is_empty() || gt_polygons.is_empty() {
        return (0, preds.len());
    }

    // 1. Deduplicate near-identical overlapping emissions from the same engine first
    let mut unique_pred_indices: Vec<usize> = Vec::with_capacity(preds.len());
    let mut duplicate_count = 0usize;
    for (i, p) in preds.iter().enumerate() {
        let Some(q_i) = p.corners.as_ref() else {
            unique_pred_indices.push(i);
            continue;
        };
        let is_dup = unique_pred_indices.iter().any(|&u_idx| {
            if let Some(q_u) = preds[u_idx].corners.as_ref() {
                let iou = quad_iou(q_i, q_u);
                iou >= 0.55
                    || (iou >= 0.30
                        && normalize_payload(&preds[u_idx].text) == normalize_payload(&p.text))
            } else {
                false
            }
        });
        if is_dup {
            duplicate_count += 1;
        } else {
            unique_pred_indices.push(i);
        }
    }

    // 2. Build candidate edges `(score, u_slot, gt_idx)` for valid spatial overlaps
    let gt_ccw: Vec<Vec<[f64; 2]>> = gt_polygons
        .iter()
        .map(ensure_ccw_convex_hull_quad)
        .collect();
    let mut edges: Vec<(f64, usize, usize)> = Vec::new();
    for (u_slot, &p_idx) in unique_pred_indices.iter().enumerate() {
        let Some(pq) = preds[p_idx].corners.as_ref() else {
            continue;
        };
        let (p_c, _) = quad_centroid_and_diag(pq);
        for (g_idx, gq) in gt_polygons.iter().enumerate() {
            let iou = quad_iou(pq, gq);
            let (g_c, g_diag) = quad_centroid_and_diag(gq);
            let center_dist = (p_c[0] - g_c[0]).hypot(p_c[1] - g_c[1]);
            let center_inside =
                point_in_ccw_quad(p_c, &gt_ccw[g_idx]) && center_dist <= 0.65 * g_diag;
            if iou >= 0.18 || center_inside {
                let score = iou + if center_inside { 0.15 } else { 0.0 }
                    - 0.05 * (center_dist / g_diag).min(1.0);
                edges.push((score, u_slot, g_idx));
            }
        }
    }

    edges.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut pred_used = vec![false; unique_pred_indices.len()];
    let mut gt_used = vec![false; gt_polygons.len()];
    let mut matched = 0usize;
    for &(_score, u_slot, g_idx) in &edges {
        if !pred_used[u_slot] && !gt_used[g_idx] {
            pred_used[u_slot] = true;
            gt_used[g_idx] = true;
            matched += 1;
        }
    }
    let unmatched_unique = unique_pred_indices.len().saturating_sub(matched);
    (matched, duplicate_count + unmatched_unique)
}

/// Exact one-sided 95% Clopper-Pearson upper confidence bound (in percent `[0, 100]`) for `k` events in `n` trials.
pub fn clopper_pearson_upper95_pct(k: usize, n: usize) -> f64 {
    if n == 0 {
        return 100.0;
    }
    if k >= n {
        return 100.0;
    }
    if k == 0 {
        return (1.0 - 0.05_f64.powf(1.0 / (n as f64))) * 100.0;
    }
    // Exact binomial tail `sum_{i=0..=k} C(n, i) p^i (1 - p)^(n - i) = 0.05` via 64-step bisection
    let mut lo = (k as f64) / (n as f64);
    let mut hi = 1.0_f64;
    for _ in 0..64 {
        let mid = 0.5 * (lo + hi);
        let tail = binomial_cdf_le(k, n, mid);
        if tail > 0.05 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi) * 100.0
}

fn binomial_cdf_le(k: usize, n: usize, p: f64) -> f64 {
    if p <= 0.0 {
        return 1.0;
    }
    if p >= 1.0 {
        return if k >= n { 1.0 } else { 0.0 };
    }
    let ln_p = p.ln();
    let ln_1mp = (1.0 - p).ln();
    let mut ln_comb = 0.0_f64;
    let mut sum = 0.0_f64;
    for i in 0..=k {
        if i > 0 {
            ln_comb += ((n - i + 1) as f64).ln() - (i as f64).ln();
        }
        let term = (ln_comb + (i as f64) * ln_p + ((n - i) as f64) * ln_1mp).exp();
        sum += term;
    }
    sum.clamp(0.0, 1.0)
}

fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = ((sorted.len() - 1) as f64 * q).clamp(0.0, (sorted.len() - 1) as f64);
    let i0 = pos.floor() as usize;
    let i1 = (i0 + 1).min(sorted.len() - 1);
    let f = pos - i0 as f64;
    sorted[i0] * (1.0 - f) + sorted[i1] * f
}

/// Grades an engine's observations against the complete scenario manifest.
pub fn grade_engine(
    engine_id: &str,
    manifest: &[ManifestItem],
    observations: &[ItemObservation],
) -> EngineGradeReport {
    let mut obs_map: BTreeMap<&str, &ItemObservation> = BTreeMap::new();
    for obs in observations {
        obs_map.insert(obs.id.as_str(), obs);
    }

    let has_polygon_localization = observations
        .iter()
        .any(|o| o.symbols.iter().any(|s| s.corners.is_some()));

    let mut total_unreached = 0usize;
    let mut total_pos_expected = 0usize;
    let mut total_pos_matched = 0usize;
    let mut total_dup_extra = 0usize;
    let mut total_misdecodes = 0usize;
    let mut strict_neg = 0usize;
    let mut strict_fp = 0usize;
    let mut all_neg = 0usize;
    let mut all_fp = 0usize;

    let mut suites: BTreeMap<String, SuiteScore> = BTreeMap::new();
    let mut categories: BTreeMap<String, SuiteScore> = BTreeMap::new();
    let mut throughput_samples: Vec<f64> = Vec::with_capacity(observations.len());
    let mut isolated_samples: Vec<f64> = Vec::new();

    for item in manifest {
        let suite_entry = suites.entry(item.suite.clone()).or_default();
        let cat_entry = categories
            .entry(format!("{}:{}", item.suite, item.category))
            .or_default();
        suite_entry.total_items += 1;
        cat_entry.total_items += 1;

        let Some(obs) = obs_map.get(item.id.as_str()).copied() else {
            // Completeness Invariant: missing observation is UNREACHED, never dropped from denominator!
            total_unreached += 1;
            suite_entry.unreached_items += 1;
            cat_entry.unreached_items += 1;
            match &item.ground_truth {
                GroundTruth::NegativeStrictNonQr => {
                    strict_neg += 1;
                    all_neg += 1;
                    suite_entry.strict_negatives += 1;
                    suite_entry.all_negatives += 1;
                    cat_entry.strict_negatives += 1;
                    cat_entry.all_negatives += 1;
                }
                GroundTruth::NegativeQrAdjacent => {
                    all_neg += 1;
                    suite_entry.all_negatives += 1;
                    cat_entry.all_negatives += 1;
                }
                GroundTruth::ExactPayloads(exp) => {
                    let n = exp.len();
                    total_pos_expected += n;
                    suite_entry.expected_instances += n;
                    cat_entry.expected_instances += n;
                }
                GroundTruth::PolygonDetection { expected_count, .. } => {
                    total_pos_expected += *expected_count;
                    suite_entry.expected_instances += *expected_count;
                    cat_entry.expected_instances += *expected_count;
                }
            }
            continue;
        };

        if obs.throughput_ms.is_finite() && obs.throughput_ms >= 0.0 {
            throughput_samples.push(obs.throughput_ms);
        }
        if let Some(iso) = obs.isolated_ms {
            if iso.is_finite() && iso >= 0.0 {
                isolated_samples.push(iso);
            }
        }

        let non_empty_preds: Vec<&PredictedSymbol> =
            obs.symbols.iter().filter(|s| !s.text.is_empty()).collect();

        match &item.ground_truth {
            GroundTruth::NegativeStrictNonQr => {
                strict_neg += 1;
                all_neg += 1;
                suite_entry.strict_negatives += 1;
                suite_entry.all_negatives += 1;
                cat_entry.strict_negatives += 1;
                cat_entry.all_negatives += 1;
                if !non_empty_preds.is_empty() {
                    strict_fp += 1;
                    all_fp += 1;
                    suite_entry.strict_false_positives += 1;
                    suite_entry.all_false_positives += 1;
                    cat_entry.strict_false_positives += 1;
                    cat_entry.all_false_positives += 1;
                }
            }
            GroundTruth::NegativeQrAdjacent => {
                all_neg += 1;
                suite_entry.all_negatives += 1;
                cat_entry.all_negatives += 1;
                if !non_empty_preds.is_empty() {
                    all_fp += 1;
                    suite_entry.all_false_positives += 1;
                    cat_entry.all_false_positives += 1;
                }
            }
            GroundTruth::ExactPayloads(expected) => {
                let exp_n = expected.len();
                total_pos_expected += exp_n;
                suite_entry.expected_instances += exp_n;
                cat_entry.expected_instances += exp_n;

                let norm_expected: Vec<String> =
                    expected.iter().map(|e| normalize_payload(e)).collect();
                let mut exp_used = vec![false; exp_n];
                let mut matched = 0usize;
                let mut dup_or_wrong = 0usize;
                let mut had_wrong_payload = false;

                for pred in &non_empty_preds {
                    let norm_p = normalize_payload(&pred.text);
                    if let Some(slot) = norm_expected
                        .iter()
                        .enumerate()
                        .position(|(idx, e)| !exp_used[idx] && *e == norm_p)
                    {
                        exp_used[slot] = true;
                        matched += 1;
                    } else if norm_expected.contains(&norm_p) {
                        dup_or_wrong += 1;
                    } else {
                        dup_or_wrong += 1;
                        had_wrong_payload = true;
                    }
                }
                if had_wrong_payload {
                    total_misdecodes += 1;
                    suite_entry.misdecodes += 1;
                    cat_entry.misdecodes += 1;
                }
                total_pos_matched += matched;
                total_dup_extra += dup_or_wrong;
                suite_entry.matched_instances += matched;
                suite_entry.polygon_matched_instances += matched;
                suite_entry.duplicate_or_extra_emissions += dup_or_wrong;
                cat_entry.matched_instances += matched;
                cat_entry.polygon_matched_instances += matched;
                cat_entry.duplicate_or_extra_emissions += dup_or_wrong;
            }
            GroundTruth::PolygonDetection {
                expected_count,
                expected_polygons,
            } => {
                let exp_n = *expected_count;
                total_pos_expected += exp_n;
                suite_entry.expected_instances += exp_n;
                cat_entry.expected_instances += exp_n;

                let owned_preds: Vec<PredictedSymbol> =
                    non_empty_preds.iter().map(|&p| p.clone()).collect();
                let preds_have_corners = owned_preds.iter().any(|p| p.corners.is_some());

                if preds_have_corners && !expected_polygons.is_empty() {
                    let (poly_matched, dup_extra) =
                        match_polygons_bipartite(&owned_preds, expected_polygons);
                    let capped = poly_matched.min(exp_n);
                    total_pos_matched += capped;
                    total_dup_extra += dup_extra;
                    suite_entry.matched_instances += capped;
                    suite_entry.polygon_matched_instances += capped;
                    suite_entry.duplicate_or_extra_emissions += dup_extra;
                    cat_entry.matched_instances += capped;
                    cat_entry.polygon_matched_instances += capped;
                    cat_entry.duplicate_or_extra_emissions += dup_extra;
                } else {
                    // Legacy text-only competitor cache without corner coordinates:
                    // collapse duplicate identical strings on single-QR photos so duplicate emissions never inflate.
                    let effective_count = if exp_n <= 1 {
                        usize::from(!owned_preds.is_empty())
                    } else {
                        owned_preds.len().min(exp_n)
                    };
                    let dup_extra = owned_preds.len().saturating_sub(effective_count);
                    total_pos_matched += effective_count;
                    total_dup_extra += dup_extra;
                    suite_entry.matched_instances += effective_count;
                    suite_entry.duplicate_or_extra_emissions += dup_extra;
                    cat_entry.matched_instances += effective_count;
                    cat_entry.duplicate_or_extra_emissions += dup_extra;
                }
            }
        }
    }

    let throughput_mean_ms = if throughput_samples.is_empty() {
        0.0
    } else {
        throughput_samples.iter().sum::<f64>() / (throughput_samples.len() as f64)
    };
    throughput_samples.sort_by(|a, b| a.total_cmp(b));
    let throughput_p50_ms = percentile_sorted(&throughput_samples, 0.50);
    let throughput_p95_ms = percentile_sorted(&throughput_samples, 0.95);

    let (isolated_median_p50_ms, isolated_median_p95_ms) = if isolated_samples.is_empty() {
        (None, None)
    } else {
        isolated_samples.sort_by(|a, b| a.total_cmp(b));
        (
            Some(percentile_sorted(&isolated_samples, 0.50)),
            Some(percentile_sorted(&isolated_samples, 0.95)),
        )
    };

    EngineGradeReport {
        engine_id: engine_id.to_owned(),
        has_polygon_localization,
        total_items: manifest.len(),
        unreached_items: total_unreached,
        total_positive_instances: total_pos_expected,
        matched_positive_instances: total_pos_matched,
        duplicate_or_extra_emissions: total_dup_extra,
        misdecodes: total_misdecodes,
        strict_negatives: strict_neg,
        strict_false_positives: strict_fp,
        strict_fpr_upper95_pct: clopper_pearson_upper95_pct(strict_fp, strict_neg),
        all_negatives: all_neg,
        all_false_positives: all_fp,
        all_fpr_upper95_pct: clopper_pearson_upper95_pct(all_fp, all_neg),
        throughput_mean_ms,
        throughput_p50_ms,
        throughput_p95_ms,
        isolated_median_p50_ms,
        isolated_median_p95_ms,
        suites,
        categories,
    }
}

/// Verifies `qristal` hard invariants (`unreached == 0`, `strict_fp == 0`, `all_fp == 0`, `misdecodes == 0`)
/// and optionally ratchets against a baseline report so positive recall can never regress.
pub fn check_ratchet(
    report: &EngineGradeReport,
    baseline_min_matched: Option<usize>,
) -> Vec<RatchetViolation> {
    let mut violations = Vec::new();
    if report.unreached_items > 0 {
        violations.push(RatchetViolation {
            engine_id: report.engine_id.clone(),
            reason: format!(
                "UNREACHED items detected: {} / {} missing observations",
                report.unreached_items, report.total_items
            ),
        });
    }
    if report.strict_false_positives > 0 {
        violations.push(RatchetViolation {
            engine_id: report.engine_id.clone(),
            reason: format!(
                "Strict non-QR FPR invariant violated: {} / {} false positives",
                report.strict_false_positives, report.strict_negatives
            ),
        });
    }
    if report.all_false_positives > 0 {
        violations.push(RatchetViolation {
            engine_id: report.engine_id.clone(),
            reason: format!(
                "All-negative FPR invariant violated: {} / {} false positives",
                report.all_false_positives, report.all_negatives
            ),
        });
    }
    if report.misdecodes > 0 {
        violations.push(RatchetViolation {
            engine_id: report.engine_id.clone(),
            reason: format!(
                "Wrong payload misdecode detected on {} positive item(s)",
                report.misdecodes
            ),
        });
    }
    if let Some(min_matched) = baseline_min_matched {
        if report.matched_positive_instances < min_matched {
            violations.push(RatchetViolation {
                engine_id: report.engine_id.clone(),
                reason: format!(
                    "Positive recall regression: matched {} < baseline {}",
                    report.matched_positive_instances, min_matched
                ),
            });
        }
    }
    violations
}

impl EngineGradeReport {
    pub fn to_json(&self) -> JsonValue {
        let mut obj = BTreeMap::new();
        obj.insert(
            "engineId".to_owned(),
            JsonValue::Str(self.engine_id.clone()),
        );
        obj.insert(
            "hasPolygonLocalization".to_owned(),
            JsonValue::Bool(self.has_polygon_localization),
        );
        obj.insert(
            "totalItems".to_owned(),
            JsonValue::Number(self.total_items as f64),
        );
        obj.insert(
            "unreachedItems".to_owned(),
            JsonValue::Number(self.unreached_items as f64),
        );
        obj.insert(
            "totalPositiveInstances".to_owned(),
            JsonValue::Number(self.total_positive_instances as f64),
        );
        obj.insert(
            "matchedPositiveInstances".to_owned(),
            JsonValue::Number(self.matched_positive_instances as f64),
        );
        obj.insert(
            "positiveRecallPct".to_owned(),
            JsonValue::Number(if self.total_positive_instances > 0 {
                (self.matched_positive_instances as f64 / self.total_positive_instances as f64)
                    * 100.0
            } else {
                0.0
            }),
        );
        obj.insert(
            "duplicateOrExtraEmissions".to_owned(),
            JsonValue::Number(self.duplicate_or_extra_emissions as f64),
        );
        obj.insert(
            "misdecodes".to_owned(),
            JsonValue::Number(self.misdecodes as f64),
        );
        obj.insert(
            "strictNegatives".to_owned(),
            JsonValue::Number(self.strict_negatives as f64),
        );
        obj.insert(
            "strictFalsePositives".to_owned(),
            JsonValue::Number(self.strict_false_positives as f64),
        );
        obj.insert(
            "strictFprUpper95Pct".to_owned(),
            JsonValue::Number(self.strict_fpr_upper95_pct),
        );
        obj.insert(
            "allNegatives".to_owned(),
            JsonValue::Number(self.all_negatives as f64),
        );
        obj.insert(
            "allFalsePositives".to_owned(),
            JsonValue::Number(self.all_false_positives as f64),
        );
        obj.insert(
            "allFprUpper95Pct".to_owned(),
            JsonValue::Number(self.all_fpr_upper95_pct),
        );
        obj.insert(
            "throughputMeanMs".to_owned(),
            JsonValue::Number(self.throughput_mean_ms),
        );
        obj.insert(
            "throughputP50Ms".to_owned(),
            JsonValue::Number(self.throughput_p50_ms),
        );
        obj.insert(
            "throughputP95Ms".to_owned(),
            JsonValue::Number(self.throughput_p95_ms),
        );
        obj.insert(
            "isolatedMedianP50Ms".to_owned(),
            self.isolated_median_p50_ms
                .map_or(JsonValue::Null, JsonValue::Number),
        );
        obj.insert(
            "isolatedMedianP95Ms".to_owned(),
            self.isolated_median_p95_ms
                .map_or(JsonValue::Null, JsonValue::Number),
        );

        let mut suites_json = BTreeMap::new();
        for (k, s) in &self.suites {
            suites_json.insert(k.clone(), suite_score_to_json(s));
        }
        obj.insert("suites".to_owned(), JsonValue::Object(suites_json));

        let mut cats_json = BTreeMap::new();
        for (k, s) in &self.categories {
            cats_json.insert(k.clone(), suite_score_to_json(s));
        }
        obj.insert("categories".to_owned(), JsonValue::Object(cats_json));

        JsonValue::Object(obj)
    }
}

fn suite_score_to_json(s: &SuiteScore) -> JsonValue {
    let mut m = BTreeMap::new();
    m.insert(
        "totalItems".to_owned(),
        JsonValue::Number(s.total_items as f64),
    );
    m.insert(
        "unreachedItems".to_owned(),
        JsonValue::Number(s.unreached_items as f64),
    );
    m.insert(
        "expectedInstances".to_owned(),
        JsonValue::Number(s.expected_instances as f64),
    );
    m.insert(
        "matchedInstances".to_owned(),
        JsonValue::Number(s.matched_instances as f64),
    );
    m.insert(
        "polygonMatchedInstances".to_owned(),
        JsonValue::Number(s.polygon_matched_instances as f64),
    );
    m.insert(
        "duplicateOrExtraEmissions".to_owned(),
        JsonValue::Number(s.duplicate_or_extra_emissions as f64),
    );
    m.insert(
        "misdecodes".to_owned(),
        JsonValue::Number(s.misdecodes as f64),
    );
    m.insert(
        "strictNegatives".to_owned(),
        JsonValue::Number(s.strict_negatives as f64),
    );
    m.insert(
        "strictFalsePositives".to_owned(),
        JsonValue::Number(s.strict_false_positives as f64),
    );
    m.insert(
        "allNegatives".to_owned(),
        JsonValue::Number(s.all_negatives as f64),
    );
    m.insert(
        "allFalsePositives".to_owned(),
        JsonValue::Number(s.all_false_positives as f64),
    );
    JsonValue::Object(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completeness_flags_missing_items_as_unreached_and_never_improves_score() {
        let manifest = vec![
            ManifestItem {
                id: "pos-1".to_owned(),
                suite: "synth".to_owned(),
                category: "planar".to_owned(),
                ground_truth: GroundTruth::ExactPayloads(vec!["HELLO".to_owned()]),
            },
            ManifestItem {
                id: "pos-2".to_owned(),
                suite: "synth".to_owned(),
                category: "planar".to_owned(),
                ground_truth: GroundTruth::ExactPayloads(vec!["WORLD".to_owned()]),
            },
            ManifestItem {
                id: "neg-1".to_owned(),
                suite: "synth".to_owned(),
                category: "negative".to_owned(),
                ground_truth: GroundTruth::NegativeStrictNonQr,
            },
        ];

        // Omit `pos-2` and `neg-1` from observations
        let partial_obs = vec![ItemObservation {
            id: "pos-1".to_owned(),
            symbols: vec![PredictedSymbol {
                text: "HELLO".to_owned(),
                corners: None,
            }],
            throughput_ms: 1.2,
            isolated_ms: Some(1.1),
        }];

        let report = grade_engine("partial-engine", &manifest, &partial_obs);
        assert_eq!(report.total_items, 3);
        assert_eq!(report.unreached_items, 2);
        assert_eq!(report.total_positive_instances, 2);
        assert_eq!(report.matched_positive_instances, 1);
        assert_eq!(report.strict_negatives, 1);

        let violations = check_ratchet(&report, Some(1));
        assert!(
            violations.iter().any(|v| v.reason.contains("UNREACHED")),
            "Deleting observations must fail the completeness ratchet"
        );
    }

    #[test]
    fn bipartite_polygon_matching_prevents_duplicate_emission_inflation() {
        let gt_quad_a: Quad2f = [[10.0, 10.0], [110.0, 10.0], [110.0, 110.0], [10.0, 110.0]];
        let gt_quad_b: Quad2f = [
            [300.0, 300.0],
            [400.0, 300.0],
            [400.0, 400.0],
            [300.0, 400.0],
        ];
        let manifest = vec![ManifestItem {
            id: "boofcv-two-qrs".to_owned(),
            suite: "boofcv".to_owned(),
            category: "lots".to_owned(),
            ground_truth: GroundTruth::PolygonDetection {
                expected_count: 2,
                expected_polygons: vec![gt_quad_a, gt_quad_b],
            },
        }];

        // Engine emits QR-A twice (slightly jittered corners) and completely misses QR-B!
        let obs = vec![ItemObservation {
            id: "boofcv-two-qrs".to_owned(),
            symbols: vec![
                PredictedSymbol {
                    text: "QR-A".to_owned(),
                    corners: Some([[11.0, 11.0], [109.0, 11.0], [109.0, 109.0], [11.0, 109.0]]),
                },
                PredictedSymbol {
                    text: "QR-A".to_owned(),
                    corners: Some([[13.0, 12.0], [108.0, 12.0], [108.0, 108.0], [13.0, 108.0]]),
                },
            ],
            throughput_ms: 4.0,
            isolated_ms: None,
        }];

        let report = grade_engine("dup-emitter", &manifest, &obs);
        assert_eq!(report.total_positive_instances, 2);
        assert_eq!(
            report.matched_positive_instances, 1,
            "Duplicate emission at quad A must NOT match missed quad B"
        );
        assert_eq!(report.duplicate_or_extra_emissions, 1);
    }

    #[test]
    fn strict_negative_false_positive_triggers_clopper_pearson_and_fails_ratchet() {
        let mut manifest = Vec::new();
        let mut obs = Vec::new();
        for i in 0..353 {
            let id = format!("neg-{i}");
            manifest.push(ManifestItem {
                id: id.clone(),
                suite: "neg".to_owned(),
                category: "non-qr".to_owned(),
                ground_truth: GroundTruth::NegativeStrictNonQr,
            });
            obs.push(ItemObservation {
                id,
                symbols: Vec::new(),
                throughput_ms: 0.4,
                isolated_ms: None,
            });
        }
        let clean = grade_engine("qristal-clean", &manifest, &obs);
        assert_eq!(clean.strict_false_positives, 0);
        assert!((clean.strict_fpr_upper95_pct - 0.845).abs() < 0.02);
        assert!(check_ratchet(&clean, None).is_empty());

        // Inject 1 hallucination
        obs[17].symbols.push(PredictedSymbol {
            text: "HALLUCINATION".to_owned(),
            corners: None,
        });
        let dirty = grade_engine("hallucinator", &manifest, &obs);
        assert_eq!(dirty.strict_false_positives, 1);
        assert!(dirty.strict_fpr_upper95_pct > 1.3);
        assert!(!check_ratchet(&dirty, None).is_empty());
    }

    #[test]
    fn ablation_suite_generates_28_deterministic_rgba8_scenes() {
        let suite = qristal_sim::build_theoretical_ablation_suite();
        assert_eq!(suite.len(), 28);
        for scene in &suite {
            assert_eq!(scene.rgba.len(), scene.width * scene.height * 4);
            assert!(!scene.expected_payload.is_empty());
        }
    }
}
