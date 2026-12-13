package dev.qristal.field

import androidx.compose.ui.geometry.Offset
import dev.qristal.android.DecodeTraceSnapshot
import dev.qristal.android.Point2D
import kotlin.math.*

/** Coordinates in the original cropped, unrotated luma plane. Prefer the actual
 * winning samples, then the rectifier's controls. Four corners carry no curvature. */
internal class SymbolSurface private constructor(
    val source: String, private val extent: Int, private val knots: FloatArray,
    private val start: Float, private val span: Float,
) {
    val hasField get() = extent > 2

    companion object {
        fun live(trace: DecodeTraceSnapshot?, corners: List<Point2D>): SymbolSurface? {
            val m = trace?.manifold
            return from(trace?.qrSize ?: 0, trace?.moduleCenters,
                if (trace?.sampling?.name == "RECTIFIED") m?.gridN ?: 0 else 0, m?.controlCoords,
                m?.contentOffset ?: 0.0, m?.modulePitch ?: 0.0, m?.outputSize ?: 0,
                FloatArray(2 * corners.size) { i -> corners[i/2].let { if (i%2 == 0) it.x.toFloat() else it.y.toFloat() } })
        }

        fun from(n: Int, centers: FloatArray?, gridN: Int, controls: FloatArray?,
                 offset: Double, pitch: Double, output: Int, corners: FloatArray): SymbolSurface? {
            fun valid(k: Int, data: FloatArray?) =
                k in 2..177 && data != null && data.size == 2*k*k && data.all { it.isFinite() }
            if (valid(n, centers)) {
                // A module center is half a cell inside the boundary. Extrapolate the outer half-cell.
                return SymbolSurface("판독 중심", n, centers!!, -0.5f, n.toFloat())
            }
            if (valid(gridN, controls) && n in 21..177 && output > 1 && offset >= 0 && pitch > 0 &&
                offset + n*pitch <= output + 1.0) {
                // The warp grid covers the full output including the quiet zone.
                val scale = (gridN-1).toDouble() / (output-1)
                return SymbolSurface("정류 격자", gridN, controls!!, (offset*scale).toFloat(), (n*pitch*scale).toFloat())
            }
            if (corners.size != 8 || !corners.all { it.isFinite() }) return null
            return SymbolSurface("꼭짓점 4개", 2, floatArrayOf(corners[0], corners[1], corners[2], corners[3],
                corners[6], corners[7], corners[4], corners[5]), 0f, 1f)
        }
    }

    /** Unit square in QR order. Do not use the quadrilateral interior for analysis. */
    fun at(u: Float, v: Float): Offset {
        val x = start + u * span
        val y = start + v * span
        val c = floor(x).toInt().coerceIn(0, extent - 2)
        val r = floor(y).toInt().coerceIn(0, extent - 2)
        val dx = x - c
        val dy = y - r
        val a = 2 * (r * extent + c)
        val b = a + 2 * extent
        fun component(j: Int) = (1-dy) * ((1-dx)*knots[a+j] + dx*knots[a+j+2]) +
            dy * ((1-dx)*knots[b+j] + dx*knots[b+j+2])
        return Offset(component(0), component(1))
    }

    fun boundary(steps: Int): List<Offset> = List(4*steps) { i ->
        val t = (i % steps).toFloat() / steps
        when (i/steps) {
            0 -> at(t, 0f)
            1 -> at(1f, t)
            2 -> at(1f-t, 1f)
            else -> at(0f, 1f-t)
        }
    }
}

// One quadrant of x^4 + y^4 = 1. Both the camera clip and each bracket use this profile.
internal val cameraQuarter = List(25) { i ->
    val t = i * PI / 48
    Offset(if (i == 24) 0f else sqrt(cos(t)).toFloat(), sqrt(sin(t)).toFloat())
}

/** Fit the short arms, never the jitter of individual module cells. Each arm
 * has one direction and one bounded, signed bend. The same quartic profile
 * as CameraShape joins the two curves with matching endpoint tangents. */
internal fun hudBrackets(edge: List<Offset>, density: Float): List<List<Offset>> {
    val count = edge.size
    if (count < 96 || count % 4 != 0 || edge.any { !it.x.isFinite() || !it.y.isFinite() }) return emptyList()
    val steps = count/4
    fun point(i: Int) = edge[(i + count) % count]
    fun dot(a: Offset, b: Offset) = a.x*b.x + a.y*b.y
    fun unit(d: Offset) = d / d.getDistance().coerceAtLeast(0.001f)
    // Never let one extreme corner dictate the winding or scale of the other three.
    fun median(points: List<Offset>) = Offset(points.map { it.x }.sorted()[points.size/2],
        points.map { it.y }.sorted()[points.size/2])
    val support = max(2, steps/12)
    val origins = List(4) { k ->
        val base = k*steps
        fun intercept(dir: Int) = median((1..support).map { i ->
            point(base+dir*i)*2f - point(base+dir*2*i)
        })
        median(listOf(point(base),intercept(-1),intercept(1)))
    }
    if (origins.any { !it.x.isFinite() || !it.y.isFinite() }) return emptyList()
    val area = (0..3).sumOf { i ->
        val a = origins[i]
        val b = origins[(i+1)%4]
        a.x.toDouble()*b.y - a.y.toDouble()*b.x
    }
    if (abs(area) < 32 * density * density) return emptyList()
    val winding = sign(area).toFloat()
    val limits = FloatArray(4) { side ->
        val distances = FloatArray(steps) { i ->
            val base = side*steps+i
            (point(base+1)-point(base)).getDistance()
        }
        distances.sort()
        max(4f*density, GAP_MULTIPLIER*distances[steps/2])
    }
    return (0..3).mapNotNull { k ->
        val base = k*steps
        val origin = origins[k]
        val side = min((origins[(k+3)%4]-origin).getDistance(), (origins[(k+1)%4]-origin).getDistance())
        if (!side.isFinite() || side < 4*density) return@mapNotNull null
        val pad = min(7.5f*density, side*0.11f)
        val reach = min(32f*density, side*0.26f + pad)
        val radius = min(13f*density, reach*0.44f)

        data class Arm(val axis: Offset, val outward: Offset, val bend: Float, val clearance: Float) {
            fun delta(length: Float): Offset {
                val t = length/reach
                return axis * length + outward * (4f*bend*t*(1f-t))
            }
        }
        fun extent(dir: Int): Int {
            val chord = (origins[(k+dir+4)%4] - origin).getDistance().coerceAtLeast(1f)
            return (steps * reach / chord).roundToInt().coerceIn(steps/6, steps/3)
        }
        // Omit only an unsupported bracket. Keep the original discontinuity in
        // the saved evidence and never substitute the detector quad for that arm.
        for (dir in listOf(-1,1)) {
            val limit = limits[if (dir < 0) (k+3)%4 else k]
            for (i in 1..extent(dir)+2) {
                val step = point(base+dir*i) - point(base+dir*(i-1))
                if (step.getDistance() > limit) return@mapNotNull null
            }
        }
        fun ray(dir: Int): Offset {
            val span = extent(dir)
            return median((span-2..span+2).map { point(base+dir*it) }) - origin
        }
        val a = unit(ray(-1))
        val b = unit(ray(1))
        if (winding*(b.x*a.y-b.y*a.x) <= 0.015f) return@mapNotNull null
        // Keep a bracket silhouette even at highly compressed corners.
        val bisector = unit(a+b)
        val across = unit(b-a)
        if (bisector.getDistance() < .99f || across.getDistance() < .99f) return@mapNotNull null
        val halfAngle = (acos(dot(a,b).coerceIn(-1f,1f))/2).coerceIn(PI.toFloat()/6, PI.toFloat()/3)
        fun fit(dir: Int): Arm {
            val span = extent(dir)
            val axis = bisector*cos(halfAngle) + across*(dir*sin(halfAngle))
            val normal = Offset(axis.y,-axis.x) * (winding*dir)
            // Project the residual onto one quadratic basis. Constant curvature
            // sign precludes repeated ripples even on noisy projected corners.
            val projected = dot(point(base+dir*span)-origin,axis).coerceAtLeast(1f)
            val offsets = (1 until span).map { i ->
                val d = point(base+dir*i)-origin
                val t = dot(d,axis) / projected
                if (t in 0.15f..0.85f) dot(d,normal)/(4f*t*(1f-t)) else null
            }.filterNotNull().sorted()
            val residual = offsets.getOrNull(offsets.size/2) ?: 0f
            val bend = sign(residual) * (abs(residual)-0.65f*density).coerceIn(0f, reach*0.045f)
            // Set one offset per arm from the supported outer envelope. A
            // lone outlier cannot notch the stroke or pull its corner inside.
            val excess = (0..span).map { i ->
                val d = point(base+dir*i)-origin
                val t = (dot(d,axis)/reach).coerceIn(0f,1f)
                dot(d,normal)-4f*bend*t*(1f-t)
            }.sorted()
            return Arm(axis,normal,bend, pad+excess[span*9/10].coerceIn(0f,pad))
        }

        val left = fit(-1)
        val right = fit(1)
        val c = dot(left.outward,right.outward)
        val pivot = origin + (left.outward*(left.clearance-c*right.clearance) +
            right.outward*(right.clearance-c*left.clearance)) / (1f-c*c)
        buildList {
            for (i in 10 downTo 1) add(pivot + left.delta(radius+(reach-radius)*i/10))
            for ((x,y) in cameraQuarter) add(pivot + left.delta(radius*(1-y)) + right.delta(radius*(1-x)))
            for (i in 1..10) add(pivot + right.delta(radius+(reach-radius)*i/10))
        }
    }
}
