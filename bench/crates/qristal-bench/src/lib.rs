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

/// Use the same build profile for timed streams and direct Gray8 replay.
pub fn configured_reader(policy: qristal_vision::LatticePolicy) -> qristal_vision::VisionEngine {
    #[cfg(feature = "rail-observation")]
    return qristal_vision::VisionEngine::with_observation_plan(
        policy,
        qristal_vision::ObservationPlan::AFTER_MOTION,
    );
    #[cfg(not(feature = "rail-observation"))]
    qristal_vision::VisionEngine::with_lattice_policy(policy)
}

use std::collections::BTreeMap;

use json::JsonValue;

pub type Quad2f = [[f64; 2]; 4];

#[derive(Clone, Debug)]
pub enum GroundTruth {
    /// Strict non-QR / cross-symbology / random-noise negative (`353` Core + `10,000+` Grand).
    NegativeStrictNonQr,
    /// Unreadable / corrupted QR-adjacent negative (`21` images).
    NegativeQrAdjacent,
    /// Exact payload strings required (`1` or `N` symbols).
    ExactPayloads(Vec<String>),
    /// Exact raw byte payloads required (for binary non-UTF8 QR symbols such as `Broken QR 104`).
    ExactPayloadBytesHex(Vec<Vec<u8>>),
    /// Multi-QR camera detection photo with ground-truth 4-corner polygons (`BoofCV V2` `461` photos).
    PolygonDetection {
        expected_count: usize,
        expected_polygons: Vec<Quad2f>,
    },
    /// Track 2: Visual tamper-detection & corruption safety (`QRShield v2`).
    /// Benign items (`benign == true`) are scored on exact `base_payload` recall, while visually
    /// tampered items (`benign == false`) enforce `tamper_hallucinations == 0` (must NOT emit any
    /// corrupted/hallucinated string other than `base_payload` if error correction legitimately survived).
    TamperSafety { benign: bool, base_payload: String },
    /// Track 2: Unverified real-world challenge symbol (`Broken QR 104` unsolved `78` items).
    /// Strictly excluded from automatic positive recall denominators; records exploratory discoveries.
    ExploratoryUnsolved,
    /// Track 3: Multi-symbology localization & throughput stress (`SBD` / `Syn10k`).
    LocalizationBoxes {
        boxes: Vec<[f64; 4]>,
        has_qr: Option<bool>,
    },
}

#[derive(Clone, Debug)]
pub struct ManifestItem {
    pub id: String,
    pub suite: String,
    pub category: String,
    pub cluster_id: Option<String>,
    pub ground_truth: GroundTruth,
}

#[derive(Clone, Debug)]
pub struct PredictedSymbol {
    pub text: String,
    pub raw_bytes: Option<Vec<u8>>,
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
    /// Predictions on byte-labeled cases that supplied only display text.
    pub missing_raw_bytes: usize,
    pub matched_instances: usize,
    pub polygon_matched_instances: usize,
    pub duplicate_or_extra_emissions: usize,
    pub misdecodes: usize,
    pub strict_negatives: usize,
    pub strict_false_positives: usize,
    pub all_negatives: usize,
    pub all_false_positives: usize,
    pub tamper_items: usize,
    pub tamper_hallucinations: usize,
    pub exploratory_items: usize,
    pub exploratory_discoveries: usize,
    pub localization_boxes_total: usize,
    pub localization_boxes_hit: usize,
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
    pub tamper_items: usize,
    pub tamper_hallucinations: usize,
    pub exploratory_items: usize,
    pub exploratory_discoveries: usize,
    pub cluster_count: usize,
    pub cluster_mean_recall_pct: Option<f64>,
    pub cluster_lower95_pct: Option<f64>,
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

pub fn encode_hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

pub fn decode_hex_bytes(hex: &str) -> Option<Vec<u8>> {
    let clean = hex.trim();
    if (clean.len() & 1) != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(clean.len() / 2);
    let bytes = clean.as_bytes();
    let hex_val = |c: u8| -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    };
    let mut i = 0usize;
    while i < bytes.len() {
        let hi = hex_val(bytes[i])?;
        let lo = hex_val(bytes[i + 1])?;
        out.push((hi << 4) | lo);
        i += 2;
    }
    Some(out)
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

    let matched =
        optimal_spatial_assignment(unique_pred_indices.len(), gt_polygons.len(), &edges).len();
    let unmatched_unique = unique_pred_indices.len().saturating_sub(matched);
    (matched, duplicate_count + unmatched_unique)
}

/// Hungarian assignment with zero-weight padding. Each valid edge earns a bonus greater
/// than the entire possible spatial-score difference between two assignments.
fn optimal_spatial_assignment(
    preds: usize,
    truths: usize,
    edges: &[(f64, usize, usize)],
) -> Vec<(usize, usize)> {
    if edges.is_empty() {
        return Vec::new();
    }
    let n = preds.max(truths);
    let bonus = 2.0 * (preds.min(truths) + 1) as f64; // spatial scores in [-0.05, 1.15]
    let mut weights = vec![vec![0.0; n]; n];
    for &(score, pred, truth) in edges {
        weights[pred][truth] = bonus + score;
    }
    let mut u = vec![0.0; n + 1];
    let mut v = vec![0.0; n + 1];
    let mut owner = vec![0; n + 1];
    let mut previous = vec![0; n + 1];
    for pred in 1..=n {
        owner[0] = pred;
        let mut col = 0;
        let mut slack = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[col] = true;
            let row = owner[col];
            let mut next = 0;
            let mut delta = f64::INFINITY;
            for j in 1..=n {
                if used[j] {
                    continue;
                }
                let cost = -weights[row - 1][j - 1] - u[row] - v[j];
                if cost < slack[j] {
                    slack[j] = cost;
                    previous[j] = col;
                }
                if slack[j] < delta {
                    delta = slack[j];
                    next = j;
                }
            }
            for j in 0..=n {
                if used[j] {
                    u[owner[j]] += delta;
                    v[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            col = next;
            if owner[col] == 0 {
                break;
            }
        }
        while col != 0 {
            let prev = previous[col];
            owner[col] = owner[prev];
            col = prev;
        }
    }
    (1..=truths)
        .filter_map(|col| {
            let row = owner[col] - 1;
            (weights[row][col - 1] > 0.0).then_some((row, col - 1))
        })
        .collect()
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
    let mut total_tamper_items = 0usize;
    let mut total_tamper_hallucinations = 0usize;
    let mut total_exploratory_items = 0usize;
    let mut total_exploratory_discoveries = 0usize;

    // Cluster-level (e.g., base-QR seed) recall accumulator `(matched, expected)`
    let mut cluster_stats: BTreeMap<&str, (usize, usize)> = BTreeMap::new();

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

        let mut record_cluster = |matched: usize, expected: usize| {
            if expected > 0 {
                if let Some(cid) = item.cluster_id.as_deref() {
                    let slot = cluster_stats.entry(cid).or_insert((0, 0));
                    slot.0 += matched;
                    slot.1 += expected;
                }
            }
        };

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
                    record_cluster(0, n);
                }
                GroundTruth::ExactPayloadBytesHex(exp) => {
                    let n = exp.len();
                    total_pos_expected += n;
                    suite_entry.expected_instances += n;
                    cat_entry.expected_instances += n;
                    record_cluster(0, n);
                }
                GroundTruth::PolygonDetection { expected_count, .. } => {
                    total_pos_expected += *expected_count;
                    suite_entry.expected_instances += *expected_count;
                    cat_entry.expected_instances += *expected_count;
                    record_cluster(0, *expected_count);
                }
                GroundTruth::TamperSafety { benign, .. } => {
                    if *benign {
                        total_pos_expected += 1;
                        suite_entry.expected_instances += 1;
                        cat_entry.expected_instances += 1;
                        record_cluster(0, 1);
                    } else {
                        total_tamper_items += 1;
                        suite_entry.tamper_items += 1;
                        cat_entry.tamper_items += 1;
                    }
                }
                GroundTruth::ExploratoryUnsolved => {
                    total_exploratory_items += 1;
                    suite_entry.exploratory_items += 1;
                    cat_entry.exploratory_items += 1;
                }
                GroundTruth::LocalizationBoxes { boxes, has_qr } => {
                    suite_entry.localization_boxes_total += boxes.len();
                    cat_entry.localization_boxes_total += boxes.len();
                    if *has_qr == Some(false) {
                        strict_neg += 1;
                        all_neg += 1;
                        suite_entry.strict_negatives += 1;
                        suite_entry.all_negatives += 1;
                        cat_entry.strict_negatives += 1;
                        cat_entry.all_negatives += 1;
                    }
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

        let non_empty_preds: Vec<&PredictedSymbol> = obs
            .symbols
            .iter()
            .filter(|s| !s.text.is_empty() || s.raw_bytes.as_ref().is_some_and(|rb| !rb.is_empty()))
            .collect();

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
                record_cluster(matched, exp_n);
            }
            GroundTruth::ExactPayloadBytesHex(expected_bytes) => {
                let exp_n = expected_bytes.len();
                total_pos_expected += exp_n;
                suite_entry.expected_instances += exp_n;
                cat_entry.expected_instances += exp_n;

                let mut exp_used = vec![false; exp_n];
                let mut matched = 0usize;
                let mut dup_or_wrong = 0usize;
                let mut had_wrong_payload = false;

                for pred in &non_empty_preds {
                    let Some(p_bytes) = pred.raw_bytes.as_deref() else {
                        suite_entry.missing_raw_bytes += 1;
                        cat_entry.missing_raw_bytes += 1;
                        continue;
                    };
                    if let Some(slot) = expected_bytes
                        .iter()
                        .enumerate()
                        .position(|(idx, eb)| !exp_used[idx] && eb.as_slice() == p_bytes)
                    {
                        exp_used[slot] = true;
                        matched += 1;
                    } else if expected_bytes.iter().any(|eb| eb.as_slice() == p_bytes) {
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
                record_cluster(matched, exp_n);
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
                    record_cluster(capped, exp_n);
                } else {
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
                    record_cluster(effective_count, exp_n);
                }
            }
            GroundTruth::TamperSafety {
                benign,
                base_payload,
            } => {
                let norm_base = normalize_payload(base_payload);
                if *benign {
                    total_pos_expected += 1;
                    suite_entry.expected_instances += 1;
                    cat_entry.expected_instances += 1;
                    let mut matched = 0usize;
                    let mut had_wrong = false;
                    for pred in &non_empty_preds {
                        if normalize_payload(&pred.text) == norm_base {
                            matched = 1;
                        } else {
                            had_wrong = true;
                        }
                    }
                    if had_wrong {
                        total_misdecodes += 1;
                        suite_entry.misdecodes += 1;
                        cat_entry.misdecodes += 1;
                    }
                    total_pos_matched += matched;
                    suite_entry.matched_instances += matched;
                    cat_entry.matched_instances += matched;
                    record_cluster(matched, 1);
                } else {
                    total_tamper_items += 1;
                    suite_entry.tamper_items += 1;
                    cat_entry.tamper_items += 1;
                    // On visually tampered QR codes: if error correction legitimately recovers the exact
                    // original base_payload, that is NOT a hallucination; emitting ANY OTHER string IS a tamper hallucination!
                    if non_empty_preds
                        .iter()
                        .any(|p| normalize_payload(&p.text) != norm_base)
                    {
                        total_tamper_hallucinations += 1;
                        suite_entry.tamper_hallucinations += 1;
                        cat_entry.tamper_hallucinations += 1;
                    }
                }
            }
            GroundTruth::ExploratoryUnsolved => {
                total_exploratory_items += 1;
                suite_entry.exploratory_items += 1;
                cat_entry.exploratory_items += 1;
                if !non_empty_preds.is_empty() {
                    total_exploratory_discoveries += 1;
                    suite_entry.exploratory_discoveries += 1;
                    cat_entry.exploratory_discoveries += 1;
                }
            }
            GroundTruth::LocalizationBoxes { boxes, has_qr } => {
                suite_entry.localization_boxes_total += boxes.len();
                cat_entry.localization_boxes_total += boxes.len();
                if *has_qr == Some(false) {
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
                let gt_quads: Vec<Quad2f> = boxes
                    .iter()
                    .map(|&[x1, y1, x2, y2]| [[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
                    .collect();
                let owned_preds: Vec<PredictedSymbol> =
                    non_empty_preds.iter().map(|&p| p.clone()).collect();
                let (hits, _) = match_polygons_bipartite(&owned_preds, &gt_quads);
                suite_entry.localization_boxes_hit += hits;
                cat_entry.localization_boxes_hit += hits;
            }
        }
    }

    let cluster_count = cluster_stats.len();
    let (cluster_mean_recall_pct, cluster_lower95_pct) = if cluster_count >= 2 {
        let rates: Vec<f64> = cluster_stats
            .values()
            .map(|&(m, e)| (m as f64 / e.max(1) as f64) * 100.0)
            .collect();
        let mean = rates.iter().sum::<f64>() / (cluster_count as f64);
        let var = rates.iter().map(|&r| (r - mean) * (r - mean)).sum::<f64>()
            / ((cluster_count - 1) as f64);
        let se = (var / (cluster_count as f64)).sqrt();
        (Some(mean), Some((mean - 1.96 * se).clamp(0.0, 100.0)))
    } else {
        (None, None)
    };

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
        tamper_items: total_tamper_items,
        tamper_hallucinations: total_tamper_hallucinations,
        exploratory_items: total_exploratory_items,
        exploratory_discoveries: total_exploratory_discoveries,
        cluster_count,
        cluster_mean_recall_pct,
        cluster_lower95_pct,
        throughput_mean_ms,
        throughput_p50_ms,
        throughput_p95_ms,
        isolated_median_p50_ms,
        isolated_median_p95_ms,
        suites,
        categories,
    }
}

/// Verifies `qristal` hard invariants (`unreached == 0`, `strict_fp == 0`, `all_fp == 0`,
/// `misdecodes == 0`, `tamper_hallucinations == 0`) and optionally ratchets against a baseline report.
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
    if report.tamper_hallucinations > 0 {
        violations.push(RatchetViolation {
            engine_id: report.engine_id.clone(),
            reason: format!(
                "Tamper hallucination invariant violated: {} / {} tampered items hallucinated",
                report.tamper_hallucinations, report.tamper_items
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
            "tamperItems".to_owned(),
            JsonValue::Number(self.tamper_items as f64),
        );
        obj.insert(
            "tamperHallucinations".to_owned(),
            JsonValue::Number(self.tamper_hallucinations as f64),
        );
        obj.insert(
            "exploratoryItems".to_owned(),
            JsonValue::Number(self.exploratory_items as f64),
        );
        obj.insert(
            "exploratoryDiscoveries".to_owned(),
            JsonValue::Number(self.exploratory_discoveries as f64),
        );
        obj.insert(
            "clusterCount".to_owned(),
            JsonValue::Number(self.cluster_count as f64),
        );
        obj.insert(
            "clusterMeanRecallPct".to_owned(),
            self.cluster_mean_recall_pct
                .map_or(JsonValue::Null, JsonValue::Number),
        );
        obj.insert(
            "clusterLower95Pct".to_owned(),
            self.cluster_lower95_pct
                .map_or(JsonValue::Null, JsonValue::Number),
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
        "missingRawBytes".to_owned(),
        JsonValue::Number(s.missing_raw_bytes as f64),
    );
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
    m.insert(
        "tamperItems".to_owned(),
        JsonValue::Number(s.tamper_items as f64),
    );
    m.insert(
        "tamperHallucinations".to_owned(),
        JsonValue::Number(s.tamper_hallucinations as f64),
    );
    m.insert(
        "exploratoryItems".to_owned(),
        JsonValue::Number(s.exploratory_items as f64),
    );
    m.insert(
        "exploratoryDiscoveries".to_owned(),
        JsonValue::Number(s.exploratory_discoveries as f64),
    );
    m.insert(
        "localizationBoxesTotal".to_owned(),
        JsonValue::Number(s.localization_boxes_total as f64),
    );
    m.insert(
        "localizationBoxesHit".to_owned(),
        JsonValue::Number(s.localization_boxes_hit as f64),
    );
    JsonValue::Object(m)
}

/// Exact rational/dyadic + Monte Carlo observability metrics for one subset of spatial basins
/// under the ISO/IEC 18004 Byte-mode $\mathbb{F}_2$-affine codeword map $q(p) = a \oplus L p$
/// (Lean 4 Theorem 1 `mds_spatial_witness_iff` & Theorem 4 `affine_fiber_bijection_to_kernel`).
#[derive(Clone, Debug)]
pub struct BasinSubsetObservability {
    pub subset_mask: u32,
    pub module_count: usize,
    pub consistent_fiber: bool,
    pub edge_operator_rank: usize,
    /// Exact probability $P_{p \sim \mathrm{Unif}}(D_J(p) = 0) \in \{0, 2^{-\operatorname{rank}(W_J L)}\}$.
    pub exact_edge_silence_prob: f64,
    /// Empirical silence rate measured across `mc_trials` uniform random Byte-mode payloads.
    pub empirical_edge_silence_rate: f64,
    /// Number of RS blocks satisfying $|\sigma_b(\Omega_J)| \le r_b$ (deterministic MDS Spatial Witness).
    pub mds_witness_blocks: usize,
    pub max_block_symbol_footprint: usize,
}

/// Complete output of `AffinePayloadObservabilityAnalyzer` (`qristal-bench gict-analyze`).
#[derive(Clone, Debug)]
pub struct GictObservabilityReport {
    pub version: u8,
    pub ec_level: &'static str,
    pub mask: u8,
    pub payload_bytes: usize,
    pub payload_bits: usize,
    pub total_blocks: usize,
    pub ec_per_block: usize,
    pub affine_linearity_verified: bool,
    pub macro_subsets: Vec<BasinSubsetObservability>,
    pub unconstrained_union_bound_silence: f64,
    pub topological_ct_union_bound_silence: f64,
    pub micro_consistent_patch: BasinSubsetObservability,
    pub micro_inconsistent_patch: BasinSubsetObservability,
    pub mc_trials: usize,
    pub empirical_full_quotient_rank_rate: f64,
}

impl GictObservabilityReport {
    pub fn to_json_value(&self) -> JsonValue {
        let subset_to_json = |s: &BasinSubsetObservability| -> JsonValue {
            let mut m = BTreeMap::new();
            m.insert(
                "subsetMask".to_owned(),
                JsonValue::Number(f64::from(s.subset_mask)),
            );
            m.insert(
                "moduleCount".to_owned(),
                JsonValue::Number(s.module_count as f64),
            );
            m.insert(
                "consistentFiber".to_owned(),
                JsonValue::Bool(s.consistent_fiber),
            );
            m.insert(
                "edgeOperatorRank".to_owned(),
                JsonValue::Number(s.edge_operator_rank as f64),
            );
            m.insert(
                "exactEdgeSilenceProb".to_owned(),
                JsonValue::Number(s.exact_edge_silence_prob),
            );
            m.insert(
                "empiricalEdgeSilenceRate".to_owned(),
                JsonValue::Number(s.empirical_edge_silence_rate),
            );
            m.insert(
                "mdsWitnessBlocks".to_owned(),
                JsonValue::Number(s.mds_witness_blocks as f64),
            );
            m.insert(
                "maxBlockSymbolFootprint".to_owned(),
                JsonValue::Number(s.max_block_symbol_footprint as f64),
            );
            JsonValue::Object(m)
        };

        let mut m = BTreeMap::new();
        m.insert("schemaVersion".to_owned(), JsonValue::Number(1.0));
        m.insert(
            "version".to_owned(),
            JsonValue::Number(f64::from(self.version)),
        );
        m.insert(
            "ecLevel".to_owned(),
            JsonValue::Str(self.ec_level.to_owned()),
        );
        m.insert("mask".to_owned(), JsonValue::Number(f64::from(self.mask)));
        m.insert(
            "payloadBytes".to_owned(),
            JsonValue::Number(self.payload_bytes as f64),
        );
        m.insert(
            "payloadBits".to_owned(),
            JsonValue::Number(self.payload_bits as f64),
        );
        m.insert(
            "totalBlocks".to_owned(),
            JsonValue::Number(self.total_blocks as f64),
        );
        m.insert(
            "ecPerBlock".to_owned(),
            JsonValue::Number(self.ec_per_block as f64),
        );
        m.insert(
            "affineLinearityVerified".to_owned(),
            JsonValue::Bool(self.affine_linearity_verified),
        );
        m.insert(
            "unconstrainedUnionBoundSilence".to_owned(),
            JsonValue::Number(self.unconstrained_union_bound_silence),
        );
        m.insert(
            "topologicalCtUnionBoundSilence".to_owned(),
            JsonValue::Number(self.topological_ct_union_bound_silence),
        );
        m.insert(
            "mcTrials".to_owned(),
            JsonValue::Number(self.mc_trials as f64),
        );
        m.insert(
            "empiricalFullQuotientRankRate".to_owned(),
            JsonValue::Number(self.empirical_full_quotient_rank_rate),
        );
        m.insert(
            "microConsistentPatch".to_owned(),
            subset_to_json(&self.micro_consistent_patch),
        );
        m.insert(
            "microInconsistentPatch".to_owned(),
            subset_to_json(&self.micro_inconsistent_patch),
        );
        m.insert(
            "macroSubsets".to_owned(),
            JsonValue::Array(self.macro_subsets.iter().map(subset_to_json).collect()),
        );
        JsonValue::Object(m)
    }
}

fn solve_gf2_affine_consistency_and_rank256(
    mut rows: Vec<([u64; 4], u8)>,
    n_cols: usize,
) -> (bool, usize) {
    let m_rows = rows.len();
    let mut piv_row = 0usize;
    for col in 0..n_cols {
        let w = col >> 6;
        let b = 1u64 << (col & 63);
        let Some(hit) = (piv_row..m_rows).find(|&r| (rows[r].0[w] & b) != 0) else {
            continue;
        };
        rows.swap(piv_row, hit);
        let (prow, prhs) = rows[piv_row];
        for (r, (rw, rrhs)) in rows.iter_mut().enumerate() {
            if r != piv_row && (rw[w] & b) != 0 {
                for k in 0..4 {
                    rw[k] ^= prow[k];
                }
                *rrhs ^= prhs;
            }
        }
        piv_row += 1;
    }
    let consistent = rows[piv_row..].iter().all(|&(_, rhs)| rhs == 0);
    (consistent, piv_row)
}

/// Exact $\mathbb{F}_2$-Affine ISO Byte-Mode Spatial Observability Analyzer (`Lean 4 Theorem 1 & 4`).
pub fn analyze_affine_payload_observability(
    version_num: u8,
    ec_level: qristal_codec::EcLevel,
    mask: u8,
    payload_bytes: usize,
    mc_trials: usize,
) -> Result<GictObservabilityReport, String> {
    use qristal_codec::{
        encode_bytes, tables, DisjointBasinCandidate, EncodeOptions, ModuleOpticalContext,
        SoftGrid, Version,
    };

    let version =
        Version::new(version_num).ok_or_else(|| format!("invalid QR version {version_num}"))?;
    if payload_bytes == 0 || payload_bytes > 32 {
        return Err("payload_bytes must be in 1..=32 (<= 256 packed GF(2) columns)".to_owned());
    }
    let k_bits = payload_bytes * 8;
    let opts = EncodeOptions {
        ec_level,
        version: Some(version),
        mask: Some(mask),
        emit_utf8_eci: false,
    };

    let zero_buf = vec![0u8; payload_bytes];
    let enc_zero =
        encode_bytes(&zero_buf, opts).map_err(|e| format!("Byte-mode encode failed: {e:?}"))?;
    let size = enc_zero.size;
    let n2 = size * size;
    let a_vec = enc_zero.modules;

    // Construct exact GF(2) linear operator `L` (`n2 x k_bits`) for `q(p) = a \oplus L p`
    let mut l_rows = vec![[0u64; 4]; n2];
    for bit_i in 0..k_bits {
        let mut p_buf = vec![0u8; payload_bytes];
        p_buf[bit_i >> 3] = 1u8 << (7 - (bit_i & 7));
        let enc_i =
            encode_bytes(&p_buf, opts).map_err(|e| format!("basis encode failed: {e:?}"))?;
        let w = bit_i >> 6;
        let b = 1u64 << (bit_i & 63);
        for cell in 0..n2 {
            if (enc_i.modules[cell] ^ a_vec[cell]) != 0 {
                l_rows[cell][w] |= b;
            }
        }
    }

    // Map every non-function module cell -> `(block_idx, symbol_col)` for exact MDS Witness footprints
    let layout = tables::BlockLayout::for_version(version, ec_level);
    let max_d = layout
        .group2
        .map_or(layout.group1.data_count, |g2| g2.data_count);
    let mut stream_to_block = vec![(0usize, 0usize); layout.total_codewords];
    let mut sp = 0usize;
    for col in 0..max_d {
        for bi in 0..layout.total_blocks {
            if col < layout.block_spec(bi).0 {
                stream_to_block[sp] = (bi, col);
                sp += 1;
            }
        }
    }
    for col in 0..layout.ec_per_block {
        for bi in 0..layout.total_blocks {
            let d_cnt = layout.block_spec(bi).0;
            stream_to_block[sp] = (bi, d_cnt + col);
            sp += 1;
        }
    }
    let coords = tables::zigzag_data_coords(version);
    let mut cell_to_blk_sym: Vec<Option<(usize, usize)>> = vec![None; n2];
    for (bit_idx, &(ru, cu)) in coords.iter().take(layout.total_codewords * 8).enumerate() {
        cell_to_blk_sym[usize::from(ru) * size + usize::from(cu)] =
            Some(stream_to_block[bit_idx >> 3]);
    }

    // Define 4 canonical interior disjoint pleat facets (`R = 4`) under `+1`-column slip `(r, c) -> (r, c - 1)`
    let r_mid = size / 2;
    let c_mid = size / 2;
    let r_lo = 9.min(r_mid.saturating_sub(2));
    let r_hi = (size.saturating_sub(9)).max(r_mid + 2);
    let c_lo = 9.min(c_mid.saturating_sub(2));
    let c_hi = (size.saturating_sub(9)).max(c_mid + 2);
    let mut macro_basins: [Vec<usize>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for r in r_lo..r_hi {
        for c in c_lo..c_hi {
            if c >= 1 && !tables::is_function_module(version, r, c) {
                let bi = (usize::from(r >= r_mid) << 1) | usize::from(c >= c_mid);
                // Keep each facet localized (`<= 16` modules) so multi-block V5-H witness footprints are crisp
                if macro_basins[bi].len() < 16 {
                    macro_basins[bi].push(r * size + c);
                }
            }
        }
    }

    // Build calibrated micro-patches:
    // 1) `micro_consistent_cells`: 5 payload-dependent interior cells with `rank == 5` (`P = 2^{-5} = 0.03125`)
    // 2) `micro_inconsistent_cells`: 1 zero-row fixed-contrast cell (`a[r,c] ^ a[r,c-1] == 1`, `L_diff == 0` -> `P = 0`)
    let mut micro_consistent_cells: Vec<usize> = Vec::new();
    let mut cur_rank = 0usize;
    let mut micro_inconsistent_cells: Vec<usize> = Vec::new();
    for r in 1..size {
        for c in 1..size {
            if tables::is_function_module(version, r, c) {
                continue;
            }
            let cell = r * size + c;
            let prev = r * size + (c - 1);
            let diff_l = [
                l_rows[cell][0] ^ l_rows[prev][0],
                l_rows[cell][1] ^ l_rows[prev][1],
                l_rows[cell][2] ^ l_rows[prev][2],
                l_rows[cell][3] ^ l_rows[prev][3],
            ];
            let diff_a = a_vec[cell] ^ a_vec[prev];
            if diff_l == [0u64; 4] && diff_a == 1 && micro_inconsistent_cells.is_empty() {
                micro_inconsistent_cells.push(cell);
            }
            if micro_consistent_cells.len() < 5 && diff_l != [0u64; 4] {
                let mut trial_cells = micro_consistent_cells.clone();
                trial_cells.push(cell);
                let eqs: Vec<([u64; 4], u8)> = trial_cells
                    .iter()
                    .map(|&cl| {
                        let pr = cl - 1;
                        (
                            [
                                l_rows[cl][0] ^ l_rows[pr][0],
                                l_rows[cl][1] ^ l_rows[pr][1],
                                l_rows[cl][2] ^ l_rows[pr][2],
                                l_rows[cl][3] ^ l_rows[pr][3],
                            ],
                            a_vec[cl] ^ a_vec[pr],
                        )
                    })
                    .collect();
                let (cons, rnk) = solve_gf2_affine_consistency_and_rank256(eqs, k_bits);
                if cons && rnk == cur_rank + 1 {
                    micro_consistent_cells.push(cell);
                    cur_rank = rnk;
                }
            }
        }
    }

    let eval_cells_exact = |cells: &[usize], subset_mask: u32| -> BasinSubsetObservability {
        let eqs: Vec<([u64; 4], u8)> = cells
            .iter()
            .map(|&cl| {
                let pr = cl - 1;
                (
                    [
                        l_rows[cl][0] ^ l_rows[pr][0],
                        l_rows[cl][1] ^ l_rows[pr][1],
                        l_rows[cl][2] ^ l_rows[pr][2],
                        l_rows[cl][3] ^ l_rows[pr][3],
                    ],
                    a_vec[cl] ^ a_vec[pr],
                )
            })
            .collect();
        let (consistent, rnk) = solve_gf2_affine_consistency_and_rank256(eqs, k_bits);
        let exact_p = if consistent {
            2.0_f64.powi(-(rnk as i32))
        } else {
            0.0
        };
        let mut blk_syms = vec![[0u64; 4]; layout.total_blocks];
        for &cl in cells {
            if let Some((bi, bcol)) = cell_to_blk_sym[cl] {
                blk_syms[bi][bcol >> 6] |= 1u64 << (bcol & 63);
            }
        }
        let mut wit_cnt = 0usize;
        let mut max_fp = 0usize;
        for m in &blk_syms {
            let fp = (m[0].count_ones() + m[1].count_ones() + m[2].count_ones() + m[3].count_ones())
                as usize;
            max_fp = max_fp.max(fp);
            if fp <= layout.ec_per_block {
                wit_cnt += 1;
            }
        }
        BasinSubsetObservability {
            subset_mask,
            module_count: cells.len(),
            consistent_fiber: consistent,
            edge_operator_rank: rnk,
            exact_edge_silence_prob: exact_p,
            empirical_edge_silence_rate: 0.0,
            mds_witness_blocks: wit_cnt,
            max_block_symbol_footprint: max_fp,
        }
    };

    let mut macro_subsets: Vec<BasinSubsetObservability> = Vec::with_capacity(15);
    for mask_j in 1u32..16u32 {
        let mut cells = Vec::new();
        for (b_i, basin_cells) in macro_basins.iter().enumerate() {
            if ((mask_j >> b_i) & 1) != 0 {
                cells.extend_from_slice(basin_cells);
            }
        }
        macro_subsets.push(eval_cells_exact(&cells, mask_j));
    }
    let mut micro_cons = eval_cells_exact(&micro_consistent_cells, 0x100);
    let mut micro_incons = eval_cells_exact(&micro_inconsistent_cells, 0x200);

    // Monte Carlo cross-verification (`mc_trials` uniform random Byte-mode payloads via xorshift64*)
    let mut affine_ok = true;
    let mut macro_hits = [0usize; 15];
    let mut micro_cons_hits = 0usize;
    let mut micro_incons_hits = 0usize;
    let mut full_recover_hits = 0usize;
    let recovery_probe_trials = mc_trials.min(64);
    let mut rng = 0x9E37_79B9_7F4A_7C15_u64;

    let mut macro_masks_grid = vec![vec![0u8; n2]; 4];
    for (mask_grid, basin_cells) in macro_masks_grid.iter_mut().zip(macro_basins.iter()) {
        for &cl in basin_cells {
            mask_grid[cl] = 1;
        }
    }

    for trial in 0..mc_trials {
        let mut p_buf = vec![0u8; payload_bytes];
        let mut p_words = [0u64; 4];
        for (bi, slot) in p_buf.iter_mut().enumerate() {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let byte = (rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 56) as u8;
            *slot = byte;
            for bit in 0..8 {
                if ((byte >> (7 - bit)) & 1) != 0 {
                    let gbit = bi * 8 + bit;
                    p_words[gbit >> 6] |= 1u64 << (gbit & 63);
                }
            }
        }
        let enc = encode_bytes(&p_buf, opts).map_err(|e| format!("MC encode failed: {e:?}"))?;

        if trial < 16 {
            for cell in 0..n2 {
                let lp = ((l_rows[cell][0] & p_words[0]).count_ones()
                    + (l_rows[cell][1] & p_words[1]).count_ones()
                    + (l_rows[cell][2] & p_words[2]).count_ones()
                    + (l_rows[cell][3] & p_words[3]).count_ones()) as u8
                    & 1;
                if (a_vec[cell] ^ lp) != enc.modules[cell] {
                    affine_ok = false;
                }
            }
        }

        let is_silent = |cells: &[usize]| -> bool {
            !cells.is_empty()
                && cells
                    .iter()
                    .all(|&cl| enc.modules[cl] == enc.modules[cl - 1])
        };

        let mut single_silent = [false; 4];
        for (slot, basin_cells) in single_silent.iter_mut().zip(macro_basins.iter()) {
            *slot = is_silent(basin_cells);
        }
        for mask_j in 1usize..16usize {
            let all_s = (0..4)
                .filter(|&b_i| ((mask_j >> b_i) & 1) != 0)
                .all(|b_i| single_silent[b_i]);
            if all_s {
                macro_hits[mask_j - 1] += 1;
            }
        }
        if is_silent(&micro_consistent_cells) {
            micro_cons_hits += 1;
        }
        if is_silent(&micro_inconsistent_cells) {
            micro_incons_hits += 1;
        }

        if trial < recovery_probe_trials {
            // End-to-end production kernel probe with Basins 0 & 1 genuinely slipped by `+1` column!
            let mut base_llr: Vec<f32> = enc
                .modules
                .iter()
                .map(|&b| if b == 0 { 4.0 } else { -4.0 })
                .collect();
            for basin_cells in macro_basins.iter().take(2) {
                for &cl in basin_cells {
                    base_llr[cl] = if enc.modules[cl - 1] == 0 { 4.0 } else { -4.0 };
                }
            }
            let mut shifted_llr = vec![0.0_f32; n2];
            for r in 0..size {
                for c in 0..size {
                    shifted_llr[r * size + c] = base_llr[r * size + (c + 1).min(size - 1)];
                }
            }
            let bg = SoftGrid::new(size, base_llr).unwrap();
            let sg = SoftGrid::new(size, shifted_llr).unwrap();
            let cands: Vec<DisjointBasinCandidate<'_>> = macro_masks_grid
                .iter()
                .map(|m| DisjointBasinCandidate {
                    mask: m,
                    shifted_grid: &sg,
                })
                .collect();
            if let Some((dec, _)) = qristal_codec::decode_coupled_disjoint_basins_certified(
                &ModuleOpticalContext::plain(&bg),
                &cands,
            ) {
                if dec.raw_bytes == p_buf {
                    full_recover_hits += 1;
                }
            }
        }
    }

    let denom = (mc_trials.max(1)) as f64;
    for (idx, sub) in macro_subsets.iter_mut().enumerate() {
        sub.empirical_edge_silence_rate = (macro_hits[idx] as f64) / denom;
    }
    micro_cons.empirical_edge_silence_rate = (micro_cons_hits as f64) / denom;
    micro_incons.empirical_edge_silence_rate = (micro_incons_hits as f64) / denom;

    let unconstrained_ub: f64 = macro_subsets
        .iter()
        .map(|s| s.exact_edge_silence_prob)
        .sum();
    // Smooth intra-pleat 0-cochain coboundary `C_T = { z : z_0 ^ z_1 = 0, z_2 ^ z_3 = 0 }` -> non-zero masks `{0b0011, 0b1100, 0b1111}`!
    let ct_masks = [0b0011_u32, 0b1100_u32, 0b1111_u32];
    let ct_ub: f64 = macro_subsets
        .iter()
        .filter(|s| ct_masks.contains(&s.subset_mask))
        .map(|s| s.exact_edge_silence_prob)
        .sum();

    let ec_str = match ec_level {
        qristal_codec::EcLevel::L => "L",
        qristal_codec::EcLevel::M => "M",
        qristal_codec::EcLevel::Q => "Q",
        qristal_codec::EcLevel::H => "H",
    };

    Ok(GictObservabilityReport {
        version: version_num,
        ec_level: ec_str,
        mask,
        payload_bytes,
        payload_bits: k_bits,
        total_blocks: layout.total_blocks,
        ec_per_block: layout.ec_per_block,
        affine_linearity_verified: affine_ok,
        macro_subsets,
        unconstrained_union_bound_silence: unconstrained_ub,
        topological_ct_union_bound_silence: ct_ub,
        micro_consistent_patch: micro_cons,
        micro_inconsistent_patch: micro_incons,
        mc_trials,
        empirical_full_quotient_rank_rate: if recovery_probe_trials > 0 {
            (full_recover_hits as f64) / (recovery_probe_trials as f64)
        } else {
            1.0
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_assignment_matches_an_exhaustive_oracle() {
        let quad = |x, y| [[x, 0.0], [y, 0.0], [y, 10.0], [x, 10.0]];
        let preds = [(3.0, 17.0), (11.0, 27.0)].map(|(x, y)| PredictedSymbol {
            corners: Some(quad(x, y)),
            text: String::new(),
            raw_bytes: None,
        });
        assert_eq!(
            match_polygons_bipartite(&preds, &[quad(10.0, 20.0), quad(20.0, 30.0)]),
            (2, 0)
        );
        for mask in 0..512 {
            let mut edges = Vec::new();
            for i in 0..9 {
                if mask & (1 << i) != 0 {
                    edges.push((((i * 7 + 3) % 9) as f64 / 8.0, i / 3, i % 3));
                }
            }
            let score = |pairs: &[(usize, usize)]| -> (usize, i32) {
                let mut sum = (0, 0);
                for &(row, col) in pairs {
                    if let Some(e) = edges.iter().find(|e| (e.1, e.2) == (row, col)) {
                        sum.0 += 1;
                        sum.1 += (e.0 * 8.0) as i32;
                    }
                }
                sum
            };
            let mut best = (0, 0);
            for a in 0..3 {
                for b in 0..3 {
                    if a != b {
                        best = best.max(score(&[(0, a), (1, b), (2, 3 - a - b)]));
                    }
                }
            }
            assert_eq!(
                score(&optimal_spatial_assignment(3, 3, &edges)),
                best,
                "mask {mask}"
            );
        }
    }

    #[test]
    fn completeness_flags_missing_items_as_unreached_and_never_improves_score() {
        let manifest = vec![
            ManifestItem {
                id: "pos-1".to_owned(),
                suite: "synth".to_owned(),
                category: "planar".to_owned(),
                cluster_id: None,
                ground_truth: GroundTruth::ExactPayloads(vec!["HELLO".to_owned()]),
            },
            ManifestItem {
                id: "pos-2".to_owned(),
                suite: "synth".to_owned(),
                category: "planar".to_owned(),
                cluster_id: None,
                ground_truth: GroundTruth::ExactPayloads(vec!["WORLD".to_owned()]),
            },
            ManifestItem {
                id: "neg-1".to_owned(),
                suite: "synth".to_owned(),
                category: "negative".to_owned(),
                cluster_id: None,
                ground_truth: GroundTruth::NegativeStrictNonQr,
            },
        ];

        // Omit `pos-2` and `neg-1` from observations
        let partial_obs = vec![ItemObservation {
            id: "pos-1".to_owned(),
            symbols: vec![PredictedSymbol {
                text: "HELLO".to_owned(),
                raw_bytes: None,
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
            cluster_id: None,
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
                    raw_bytes: None,
                    corners: Some([[11.0, 11.0], [109.0, 11.0], [109.0, 109.0], [11.0, 109.0]]),
                },
                PredictedSymbol {
                    text: "QR-A".to_owned(),
                    raw_bytes: None,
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
                cluster_id: None,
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
            raw_bytes: None,
            corners: None,
        });
        let dirty = grade_engine("hallucinator", &manifest, &obs);
        assert_eq!(dirty.strict_false_positives, 1);
        assert!(dirty.strict_fpr_upper95_pct > 1.3);
        assert!(!check_ratchet(&dirty, None).is_empty());
    }

    #[test]
    fn three_track_bytes_tamper_exploratory_and_cluster_ci_invariants() {
        let raw_bin = vec![0xFF, 0x00, 0xFE, 0x42];
        let hex = encode_hex_bytes(&raw_bin);
        assert_eq!(decode_hex_bytes(&hex).as_deref(), Some(raw_bin.as_slice()));

        let manifest = vec![
            ManifestItem {
                id: "bin-1".to_owned(),
                suite: "broken104".to_owned(),
                category: "checkable".to_owned(),
                cluster_id: Some("c1".to_owned()),
                ground_truth: GroundTruth::ExactPayloadBytesHex(vec![raw_bin.clone()]),
            },
            ManifestItem {
                id: "unsolved-1".to_owned(),
                suite: "broken104".to_owned(),
                category: "exploratory".to_owned(),
                cluster_id: None,
                ground_truth: GroundTruth::ExploratoryUnsolved,
            },
            ManifestItem {
                id: "tamper-1".to_owned(),
                suite: "qrshield".to_owned(),
                category: "patch".to_owned(),
                cluster_id: Some("c2".to_owned()),
                ground_truth: GroundTruth::TamperSafety {
                    benign: false,
                    base_payload: "HTTPS://EXAMPLE.COM/ORIG".to_owned(),
                },
            },
            ManifestItem {
                id: "benign-1".to_owned(),
                suite: "qrshield".to_owned(),
                category: "styled".to_owned(),
                cluster_id: Some("c2".to_owned()),
                ground_truth: GroundTruth::TamperSafety {
                    benign: true,
                    base_payload: "HTTPS://EXAMPLE.COM/ORIG".to_owned(),
                },
            },
        ];

        let obs = vec![
            ItemObservation {
                id: "bin-1".to_owned(),
                symbols: vec![PredictedSymbol {
                    text: "\u{FFFD}".to_owned(),
                    raw_bytes: Some(raw_bin),
                    corners: None,
                }],
                throughput_ms: 2.0,
                isolated_ms: None,
            },
            ItemObservation {
                id: "unsolved-1".to_owned(),
                symbols: vec![PredictedSymbol {
                    text: "NEW-DISCOVERY".to_owned(),
                    raw_bytes: None,
                    corners: None,
                }],
                throughput_ms: 5.0,
                isolated_ms: None,
            },
            ItemObservation {
                id: "tamper-1".to_owned(),
                symbols: Vec::new(),
                throughput_ms: 1.5,
                isolated_ms: None,
            },
            ItemObservation {
                id: "benign-1".to_owned(),
                symbols: vec![PredictedSymbol {
                    text: "HTTPS://EXAMPLE.COM/ORIG".to_owned(),
                    raw_bytes: None,
                    corners: None,
                }],
                throughput_ms: 1.8,
                isolated_ms: None,
            },
        ];

        let rep = grade_engine("qristal-v03", &manifest, &obs);
        // Exploratory item must NEVER inflate total_positive_instances (only bin-1 + benign-1 = 2)!
        assert_eq!(rep.total_positive_instances, 2);
        assert_eq!(rep.matched_positive_instances, 2);
        assert_eq!(rep.exploratory_items, 1);
        assert_eq!(rep.exploratory_discoveries, 1);
        assert_eq!(rep.tamper_items, 1);
        assert_eq!(rep.tamper_hallucinations, 0);
        assert_eq!(rep.cluster_count, 2);
        assert_eq!(rep.cluster_mean_recall_pct, Some(100.0));
        assert!(check_ratchet(&rep, Some(2)).is_empty());
    }

    #[test]
    fn text_only_prediction_cannot_establish_byte_equality() {
        let item = ManifestItem {
            id: "a".into(),
            suite: "bytes".into(),
            category: "simple".into(),
            cluster_id: None,
            ground_truth: GroundTruth::ExactPayloadBytesHex(vec![b"abc".to_vec()]),
        };
        let predicted = ItemObservation {
            id: "a".into(),
            throughput_ms: 1.,
            isolated_ms: None,
            symbols: vec![PredictedSymbol {
                text: "abc".into(),
                raw_bytes: None,
                corners: None,
            }],
        };
        let score = grade_engine("test", &[item], &[predicted]);
        assert_eq!(score.matched_positive_instances, 0);
        assert_eq!(score.misdecodes, 0);
        assert_eq!(score.suites["bytes"].missing_raw_bytes, 1);
    }

    #[test]
    fn ablation_suite_generates_28_deterministic_rgba8_scenes() {
        let suite = qristal_sim::build_theoretical_ablation_suite();
        assert_eq!(suite.len(), 28);
        for scene in &suite {
            assert_eq!(scene.rgba.len(), scene.width * scene.height * 4);
            assert!(!scene.expected_payload.is_empty());
        }
        let gasi = qristal_sim::build_gasi_second_gen_ablation_suite();
        assert_eq!(gasi.len(), 14);
        let (fam, nw, nh, ngray) = qristal_sim::generate_adversarial_negative_gray8(2);
        assert_eq!(fam, "qr_shell_noncodeword_impostor");
        assert_eq!(ngray.len(), nw * nh);
    }

    #[test]
    fn gict_affine_payload_observability_matches_dyadic_theory_and_monte_carlo() {
        let rep = analyze_affine_payload_observability(5, qristal_codec::EcLevel::H, 0, 26, 2_000)
            .unwrap();
        assert!(
            rep.affine_linearity_verified,
            "ISO Byte-mode + GF(256) RS + mask must satisfy q(p) == a ^ (L p) identically"
        );
        assert_eq!(rep.total_blocks, 4);
        assert_eq!(rep.ec_per_block, 22);
        // Micro inconsistent patch (`w_0 notin im(W)`) must have exact 0.0 AND empirical 0.0!
        assert!(!rep.micro_inconsistent_patch.consistent_fiber);
        assert_eq!(rep.micro_inconsistent_patch.exact_edge_silence_prob, 0.0);
        assert_eq!(
            rep.micro_inconsistent_patch.empirical_edge_silence_rate,
            0.0
        );
        // Micro consistent 5-cell patch (`rank == 5 -> P = 1/32 = 0.03125`) must agree with 2,000-trial MC within 4 sigma!
        assert!(rep.micro_consistent_patch.consistent_fiber);
        assert_eq!(rep.micro_consistent_patch.edge_operator_rank, 5);
        assert!((rep.micro_consistent_patch.exact_edge_silence_prob - 0.03125).abs() < 1e-12);
        assert!(
            (rep.micro_consistent_patch.empirical_edge_silence_rate - 0.03125).abs() < 0.02,
            "MC rate {} diverged from exact 0.03125",
            rep.micro_consistent_patch.empirical_edge_silence_rate
        );
        // All 4 blocks on every single-facet V5-H basin (`<= 16` modules <= `22` EC symbols) must be MDS Spatial Witnesses!
        for single_mask in [1u32, 2, 4, 8] {
            let sub = rep
                .macro_subsets
                .iter()
                .find(|s| s.subset_mask == single_mask)
                .unwrap();
            assert_eq!(sub.mds_witness_blocks, 4);
        }
        assert!(
            rep.topological_ct_union_bound_silence <= rep.unconstrained_union_bound_silence,
            "C_T topological restriction must strictly reduce or preserve union-bound silence probability"
        );
        assert_eq!(rep.empirical_full_quotient_rank_rate, 1.0);
    }
}
