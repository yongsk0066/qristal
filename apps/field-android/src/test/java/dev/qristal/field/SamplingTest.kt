package dev.qristal.field

import org.junit.Assert.assertEquals
import org.junit.Test

class SamplingTest {
    @Test fun neverPromoteAnIllustrationToSamplerInput() {
        for (route in listOf("lattice-native-tree", "lattice-analytic", "lattice-learned", "lattice-tree-rough","lattice-remeasured","chart-rank1-atlas","chart-quotient-join"))
            assertEquals(RasterUse.DIRECT, rasterUse("", route, false))
        assertEquals(RasterUse.DIRECT, rasterUse("", "roi", true))
        assertEquals(RasterUse.UNKNOWN, rasterUse("", "roi", false))
        assertEquals(RasterUse.INPUT, rasterUse("", "chart-pde-handoff", false))
        assertEquals(RasterUse.INPUT, rasterUse("RECTIFIED", "roi", false))
        assertEquals(RasterUse.DIRECT, rasterUse("GLOBAL", "roi", true))
    }

    @Test fun thresholdSourceDoesNotIdentifyTheSamplingMode() {
        assertEquals("파인더 3점 보완 · 낮은 밝기 임계값", observationTitle("pose-graph-interior"))
        assertEquals("파인더 3점 보완 · 높은 밝기 임계값", observationTitle("pose-graph-envelope"))
        for (channel in listOf("pose-graph-interior", "pose-graph-envelope")) {
            assertEquals(RasterUse.UNKNOWN, rasterUse("", channel, false))
            assertEquals(RasterUse.DIRECT, rasterUse("DIRECT", channel, false))
            assertEquals(RasterUse.INPUT, rasterUse("RECTIFIED", channel, false))
        }
    }

    @Test fun distinguishDetectorTargetFromActualSamplerInput() {
        assertEquals("정류 좌표계 표본", samplerTitle("RECTIFIED"))
        assertEquals("전체 영상 미기록", rectifiedTitle(0))
        assertEquals("전체 영상 미기록", rectifiedTitle(8193))
        assertEquals("246 × 246 px", rectifiedTitle(246))
        assertEquals("관측 목표 13 px/모듈 · 학습 신뢰도 · 불확실한 점 제외",
            observationTitle("lattice-learned-medium-sparse"))
        assertEquals("원본 파인더 재측정 · 트리 주소", observationTitle("lattice-refined-tree"))
        assertEquals("파인더 경계 · 사영 보정", observationTitle("finder-ring-projective"))
        assertEquals(RasterUse.DIRECT, rasterUse("", "finder-ring-projective", false))
        assertEquals(RasterUse.INPUT, rasterUse("RECTIFIED", "finder-ring-projective", true))
        assertEquals("파인더 2개 · 모듈 직접 측정", observationTitle("two-finder-projective"))
        assertEquals("원본 해상도 · 기하 신뢰도", observationTitle("lattice-analytic-native"))
        assertEquals(RasterUse.DIRECT, rasterUse("", "two-finder-projective", false))
        assertEquals(RasterUse.DIRECT, rasterUse("", "two-finder-aligned", false))
        assertEquals("파인더 2개 · 정렬 무늬로 보정 후 직접 측정", observationTitle("two-finder-aligned"))
        assertEquals("파인더 2개 · 닮음 변환", observationTitle("two-finder-similarity"))
        assertEquals("주기 격자 · 모듈 직접 측정", observationTitle("periodic-grid"))
        assertEquals("주기 격자 · 모듈 면적 측정", observationTitle("periodic-area"))
        assertEquals("모듈 내부 평균 밝기", samplerTitle("WEIGHTED", "periodic-area"))
        assertEquals(RasterUse.DIRECT, rasterUse("", "periodic-area", false))
        assertEquals(RasterUse.DIRECT, rasterUse("", "two-finder-similarity", false))
        assertEquals(RasterUse.DIRECT, rasterUse("", "periodic-grid", false))
        assertEquals("파인더 2개 · 세 번째 경계 재관측", observationTitle("two-finder-reobserved"))
        assertEquals(RasterUse.DIRECT, rasterUse("", "two-finder-reobserved", false))
        for (channel in listOf("finder-ring-phase", "landmark-phase", "two-finder-phase")) {
            assertEquals(RasterUse.DIRECT, rasterUse("", channel, false))
            assertEquals("위상 이동 · 실제 표본 재배열", samplerTitle("JOINED", channel))
        }
        assertEquals("면별 이동 결합", samplerTitle("JOINED", "chart-quotient-join"))
        assertEquals(null, observationTitle("roi"))
        assertEquals(null, observationTitle("lattice-learned"))
    }
}
