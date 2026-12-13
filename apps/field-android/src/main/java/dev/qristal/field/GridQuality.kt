package dev.qristal.field

import kotlin.math.hypot

/** A display diagnostic, never a rejection rule for the decoder. Compare like axes
 * separately so that perspective foreshortening of one axis cannot mask the other. */
internal const val GAP_MULTIPLIER = 5f

internal data class GridQuality(
    val across: Float, val down: Float, val largeSteps: Int, val outside: Int,
    val peak: Float, val flagged: BooleanArray, val reviewCell: Int,
) {
    fun extreme(length: Float, horizontal: Boolean) =
        length > GAP_MULTIPLIER * (if (horizontal) across else down).coerceAtLeast(0.01f)
}

internal fun centerSpacing(c: FloatArray, n: Int, w: Int, h: Int): GridQuality {
    require(n in 2..177 && c.size == 2*n*n && w > 0 && h > 0)
    val across = FloatArray(n*(n-1))
    val down = FloatArray(n*(n-1))
    val flagged = BooleanArray(n*n)
    fun length(i: Int, j: Int) = hypot(c[2*i] - c[2*j], c[2*i+1] - c[2*j+1])
    var outside = 0
    var review = -1
    for (i in flagged.indices) {
        val x = i%n
        val y = i/n
        if (c[i*2] !in 0f..<w.toFloat() || c[i*2+1] !in 0f..<h.toFloat()) {
            flagged[i] = true
            if (review < 0) review = i
            outside++
        }
        if (x < n-1) across[y*(n-1)+x] = length(i,i+1)
        if (y < n-1) down[i] = length(i,i+n)
    }
    fun median(a: FloatArray): Float {
        a.sort()
        return (a[(a.size-1)/2]+a[a.size/2]) * .5f
    }
    val dx = median(across)
    val dy = median(down)
    val scores = FloatArray(n*n)
    var gaps = 0
    var peak = 0f
    fun inspect(i: Int, j: Int, pitch: Float) {
        val distance = length(i,j)
        if (!distance.isFinite()) return
        peak = maxOf(peak, distance)
        if (distance <= GAP_MULTIPLIER*pitch.coerceAtLeast(.01f)) return
        flagged[i] = true
        flagged[j] = true
        gaps++
        scores[i] += distance
        scores[j] += distance
    }
    for (i in flagged.indices) {
        if (i%n < n-1) inspect(i,i+1,dx)
        if (i/n < n-1) inspect(i,i+n,dy)
    }
    if (outside == 0 && gaps > 0) review = scores.indices.maxBy { scores[it] }
    return GridQuality(dx,dy,gaps,outside,peak,flagged,review)
}
