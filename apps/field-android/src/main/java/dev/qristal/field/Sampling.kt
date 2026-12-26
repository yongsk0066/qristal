package dev.qristal.field

internal enum class RasterUse { INPUT, DIRECT, UNKNOWN }

// QRS1 rev 0 mixed synthetic and consumed rasters. Only classify historical
// paths whose producer is known. A scheduler channel can be relabeled by a crop.
internal fun rasterUse(mode: String, channel: String, centers: Boolean): RasterUse = when (mode) {
    "RECTIFIED" -> RasterUse.INPUT
    "DIRECT", "ADAPTIVE", "GLOBAL", "ADAPTIVE_SEAM", "GLOBAL_SEAM",
    "WEIGHTED", "JOINED", "EXPOSURE", "TEMPORAL" -> RasterUse.DIRECT
    else -> when {
        channel == "chart-pde-handoff" -> RasterUse.INPUT
        centers || channel == "finder-ring-projective" || channel == "two-finder-projective" ||
            channel == "two-finder-aligned" || channel == "two-finder-reobserved" || phaseRead(channel) ||
            channel == "two-finder-similarity" || channel == "periodic-grid" || channel == "periodic-area" ||
            channel.startsWith("lattice-") || channel == "chart-rank1-atlas" ||
            channel == "chart-quotient-join" -> RasterUse.DIRECT
        else -> RasterUse.UNKNOWN
    }
}

private fun phaseRead(channel: String): Boolean =
    channel == "motion-two-finder-phase" || channel == "motion-finder-ring-phase" ||
    channel == "landmark-phase" || channel == "finder-ring-phase" || channel == "two-finder-phase"

internal fun rectifiedTitle(size: Int): String =
    if (size in 1..8192) "$size × $size px" else "전체 영상 미기록"

internal fun samplerTitle(mode: String, channel: String = ""): String = when (mode) {
    "RECTIFIED" -> "정류 좌표계 표본"
    "DIRECT" -> "직접 표본"
    "ADAPTIVE" -> "격자 · 국소 임계값"
    "GLOBAL" -> "격자 · 전역 임계값"
    "ADAPTIVE_SEAM" -> "국소 · 경계 소거"
    "GLOBAL_SEAM" -> "전역 · 경계 소거"
    "WEIGHTED" -> if (channel == "periodic-area") "모듈 내부 평균 밝기" else "격자 · 가중치 보정"
    "JOINED" -> if (phaseRead(channel)) "위상 이동 · 실제 표본 재배열" else "면별 이동 결합"
    "EXPOSURE" -> "노출 혼합"
    "TEMPORAL" -> "여러 프레임의 제약 결합"
    else -> "샘플러 미기록"
}

// Targets describe the detector's requested resolution. The scale is rounded
// and capped by area. The decoder still samples the original image plane.
internal fun observationTitle(channel: String): String? {
    if (channel.startsWith("motion-") && !channel.startsWith("motion-motion-")) {
        return observationTitle(channel.removePrefix("motion-"))?.let { "노출 이동 보정 · $it" }
    }
    // Only the source of the completed triple is known here. The wire
    // sampling mode still determines which measurements reached the codec.
    if (channel == "pose-graph-interior") return "파인더 3점 보완 · 낮은 밝기 임계값"
    if (channel == "pose-graph-envelope") return "파인더 3점 보완 · 높은 밝기 임계값"
    if (channel == "projective-remeasured") return "이전 사영 좌표 · 현재 경계 재측정"
    if (channel == "chart-edge-registered") return "격자 · 흑백 경계 보정 후 재판독"
    if (channel == "ring-edge-registered") return "파인더 · 흑백 경계 보정 후 재판독"
    if (channel == "finder-ring-projective") return "파인더 경계 · 사영 보정"
    if (channel == "two-finder-projective") return "파인더 2개 · 모듈 직접 측정"
    if (channel == "two-finder-aligned") return "파인더 2개 · 정렬 무늬로 보정 후 직접 측정"
    if (channel == "two-finder-similarity") return "파인더 2개 · 닮음 변환"
    if (channel == "two-finder-reobserved") return "파인더 2개 · 세 번째 경계 재관측"
    if (channel == "two-finder-phase") return "세 번째 경계 재관측 · 위상 보정"
    if (channel == "landmark-phase") return "기준점 사영 · 위상 보정"
    if (channel == "finder-ring-phase") return "파인더 경계 · 위상 보정"
    if (channel == "periodic-area") return "주기 격자 · 모듈 면적 측정"
    if (channel == "periodic-grid") return "주기 격자 · 모듈 직접 측정"
    if (!channel.startsWith("lattice-")) return null
    val parts = channel.removePrefix("lattice-").split('-')
    val view = when (parts.firstOrNull { it in setOf("native", "refined", "compact", "medium", "detail") }) {
        "native" -> "원본 해상도"
        "refined" -> "원본 파인더 재측정"
        "compact" -> "관측 목표 11 px/모듈"
        "medium" -> "관측 목표 13 px/모듈"
        "detail" -> "관측 목표 15 px/모듈"
        else -> return null
    }
    val address = when {
        "tree" in parts -> "트리 주소"
        "adaptive" in parts || "jump" in parts -> "학습한 정수 이동"
        "learned" in parts -> "학습 신뢰도"
        "analytic" in parts -> "기하 신뢰도"
        else -> return null
    }
    val subset = if ("sparse" in parts) " · 불확실한 점 제외" else ""
    return "$view · $address$subset"
}
