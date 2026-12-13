package dev.qristal.field

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.http.HttpResponseCache
import android.util.LruCache
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.boundsInWindow
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.*
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.Semaphore
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.sync.withPermit
import java.io.File
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL
import kotlin.math.*

internal data class TileKey(val z: Int, val x: Int, val y: Int)
internal data class VisibleTile(val id: TileKey, val at: IntOffset, val dimensions: IntSize)

internal fun visibleTiles(view: MapViewPort, size: IntSize, density: Float): List<VisibleTile> {
    // Nearest native tile scale avoids almost doubling raster label sizes
    // at fractional zooms on high-density screens.
    val z = view.zoom.roundToInt().coerceIn(0,19)
    val n = 1 shl z
    val tile = view.worldSize(256.0*density)/n
    val left = size.width/2.0 - view.x*n*tile
    val top = size.height/2.0 - view.y*n*tile
    return buildList {
        for (j in floor(-top/tile).toInt().coerceAtLeast(0) until ceil((size.height-top)/tile).toInt().coerceAtMost(n))
            for (i in floor(-left/tile).toInt() until ceil((size.width-left)/tile).toInt()) {
                val x = (left+i*tile).roundToInt()
                val y = (top+j*tile).roundToInt()
                val right = (left+(i+1)*tile).roundToInt()
                val bottom = (top+(j+1)*tile).roundToInt()
                if (right>0 && bottom>0 && x<size.width && y<size.height)
                    add(VisibleTile(TileKey(z,((i%n)+n)%n,j),IntOffset(x,y),IntSize(right-x,bottom-y)))
            }
    }
}

/** Only fetch tiles visible in the user's viewport. No payload, location, or record
 * identifiers go into a request. The tile indices identify a geographic area. */
private object FieldTiles {
    private val bitmaps = object : LruCache<TileKey,Bitmap>(8*1024*1024) {
        override fun sizeOf(key: TileKey, value: Bitmap) = value.allocationByteCount
    }
    private val locks = Array(37) { Mutex() }
    private val limit = Semaphore(3)
    @Synchronized private fun cache(context: Context) {
        if (HttpResponseCache.getInstalled() == null)
            HttpResponseCache.install(File(context.cacheDir,"osm-http"),64L*1024*1024)
    }
    fun cached(tile: TileKey) = bitmaps.get(tile)
    suspend fun load(context: Context, tile: TileKey): Bitmap? = withContext(Dispatchers.IO) {
        locks[(tile.hashCode() and Int.MAX_VALUE)%locks.size].withLock {
            cached(tile) ?: limit.withPermit {
                ensureActive()
                try {
                    cache(context)
                    val url = URL("https://tile.openstreetmap.org/${tile.z}/${tile.x}/${tile.y}.png")
                    val conn = url.openConnection() as HttpURLConnection
                    try {
                        conn.connectTimeout = 4500
                        conn.readTimeout = 6000
                        conn.instanceFollowRedirects = false
                        conn.useCaches = true
                        conn.setRequestProperty("User-Agent","QristalField/${BuildConfig.VERSION_NAME} (Android; https://github.com/yongsk0066/qristal)")
                        if (conn.responseCode != 200) null
                        else conn.inputStream.use { stream ->
                            BitmapFactory.decodeStream(stream)?.also { bitmaps.put(tile,it) }
                        }
                    } finally { conn.disconnect() }
                } catch (_: IOException) { null }
                catch (_: SecurityException) { null }
            }
        }
    }
}

@Composable internal fun BoxScope.TileLayer(view: MapViewPort, size: IntSize, density: Float) {
    var visible by remember { mutableStateOf(false) }
    val context = LocalContext.current.applicationContext
    val tiles = remember(view,size,density) { visibleTiles(view,size,density) }
    val images = remember { mutableStateMapOf<TileKey,Bitmap>() }
    var retry by remember { mutableIntStateOf(0) }
    val failures = remember { mutableStateMapOf<TileKey,Boolean>() }
    val keys = tiles.map { it.id }.toSet()
    LaunchedEffect(keys,visible,retry) {
        images.keys.toList().filter { it !in keys }.forEach { images.remove(it) }
        failures.keys.toList().filter { it !in keys }.forEach { failures.remove(it) }
        if (!visible) return@LaunchedEffect
        for (id in keys) FieldTiles.cached(id)?.let { images[id] = it }
        delay(140)
        for (id in keys) if (id !in images && id !in failures) launch {
            val bitmap = FieldTiles.load(context,id)
            if (bitmap != null) images[id] = bitmap else failures[id] = true
        }
    }
    Canvas(Modifier.matchParentSize().onGloballyPositioned { visible = !it.boundsInWindow().isEmpty }) {
        drawRect(Color(0xffdfe5e3))
        for (tile in tiles) {
            val image = images[tile.id] ?: FieldTiles.cached(tile.id)
            if (image != null) drawImage(image.asImageBitmap(),dstOffset=tile.at,dstSize=tile.dimensions)
            else {
                val p = Offset(tile.at.x.toFloat(),tile.at.y.toFloat())
                drawLine(Color(0x16002a31),p,p+Offset(tile.dimensions.width.toFloat(),0f),1.dp.toPx())
                drawLine(Color(0x16002a31),p,p+Offset(0f,tile.dimensions.height.toFloat()),1.dp.toPx())
            }
        }
    }
    if (failures.isNotEmpty()) {
        Text("지도 배경 재시도", Modifier.align(Alignment.TopStart).padding(8.dp)
            .background(Color(0xf7ffffff), RoundedCornerShape(7.dp)).clickable { failures.clear(); retry++ }
            .padding(horizontal=10.dp,vertical=8.dp),color=Color(0xff24282b),fontSize=11.sp)
    }
    val links = LocalUriHandler.current
    Text("© OpenStreetMap contributors", Modifier.align(Alignment.BottomEnd)
        .background(Color(0xebffffff)).clickable { runCatching { links.openUri("https://www.openstreetmap.org/copyright") } }
        .padding(horizontal=5.dp,vertical=2.dp),fontSize=10.sp,lineHeight=13.sp,color=Color(0xff253434))
}
