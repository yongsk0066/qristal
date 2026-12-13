package dev.qristal.field

import android.Manifest
import android.app.Activity
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.BitmapFactory
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.core.content.ContextCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class MainActivity : ComponentActivity() {
    private val model: FieldModel by viewModels()
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent { FieldApp(model, this) }
    }
}

internal val Accent = Color(0xffff6744)
internal fun stamp(ms: Long): String = SimpleDateFormat("MM.dd  HH:mm", Locale.KOREA).format(Date(ms))
internal fun duration(ms: Double): String = String.format(Locale.US, "%.0f ms", ms)

@Composable
private fun FieldApp(vm: FieldModel, activity: ComponentActivity) {
    val dark = isSystemInDarkTheme()
    val paper = if (dark) Color(0xff232423) else Color(0xffe7e7e4)
    val ink = if (dark) Color(0xfff0efeb) else Color(0xff171817)
    val muted = if (dark) Color(0xffbdbdb8) else Color(0xff535451)
    val palette = if (dark) darkColorScheme(primary = ink, onPrimary = paper, surface = paper, onSurface = ink,
        onSurfaceVariant = muted, background = paper) else lightColorScheme(primary = ink, onPrimary = paper,
        surface = paper, onSurface = ink, onSurfaceVariant = muted, background = paper)
    MaterialTheme(colorScheme = palette) {
        val snackbar = remember { SnackbarHostState() }
        val notice = vm.notice
        LaunchedEffect(notice) { if (notice != null) { snackbar.showSnackbar(notice); vm.notice = null } }
        var permitted by remember { mutableStateOf(hasCamera(activity)) }
        var asked by rememberSaveable { mutableStateOf(false) }
        val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { permitted = it }
        LaunchedEffect(Unit) {
            if (!permitted && !asked) { asked = true; permission.launch(Manifest.permission.CAMERA) }
        }
        var askedLocation by rememberSaveable { mutableStateOf(false) }
        val locationPermissions = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { vm.refreshLocation() }
        LaunchedEffect(permitted) {
            if (permitted && !askedLocation && ContextCompat.checkSelfPermission(activity, Manifest.permission.ACCESS_COARSE_LOCATION) != PackageManager.PERMISSION_GRANTED) {
                askedLocation = true
                locationPermissions.launch(arrayOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION))
            }
        }
        DisposableEffect(activity) {
            val observer = LifecycleEventObserver { _, event ->
                if (event == Lifecycle.Event.ON_RESUME) { permitted = hasCamera(activity); vm.refreshLocation() }
            }
            activity.lifecycle.addObserver(observer)
            onDispose { activity.lifecycle.removeObserver(observer) }
        }
        val listing = rememberLazyListState()
        val topId = vm.samples.firstOrNull()?.id
        var previousTop by remember(listing) { mutableStateOf<String?>(null) }
        LaunchedEffect(topId) {
            val firstKey = listing.layoutInfo.visibleItemsInfo.firstOrNull { it.index == listing.firstVisibleItemIndex }?.key
            val wasAtTop = listing.firstVisibleItemIndex == 0 || firstKey == previousTop
            previousTop = topId
            // LazyColumn preserves visible keys when a capture is inserted above them.
            if (topId != null && wasAtTop && !listing.isScrollInProgress) listing.requestScrollToItem(0)
        }
        val selected = vm.samples.firstOrNull { it.id == vm.selected }
        val zip = rememberLauncherForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { it?.let(vm::export) }
        val exportAll = { zip.launch("qristal-" + SimpleDateFormat("yyyyMMdd-HHmmss", Locale.US).format(Date()) + ".zip") }
        Surface(modifier = Modifier.fillMaxSize(), color = paper, contentColor = ink) {
            Box(Modifier.fillMaxSize().safeDrawingPadding()) {
                if (selected == null) {
                    val camera: @Composable (Modifier) -> Unit = { bounds ->
                        CameraPane(vm, activity, permitted, bounds) {
                            if (asked && !activity.shouldShowRequestPermissionRationale(Manifest.permission.CAMERA)) {
                                activity.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:" + activity.packageName)))
                            } else { asked = true; permission.launch(Manifest.permission.CAMERA) }
                        }
                    }
                    val history: @Composable (Modifier) -> Unit = { bounds ->
                        LazyColumn(bounds, state = listing, contentPadding = PaddingValues(bottom = 12.dp)) {
                            if (vm.samples.isEmpty() && vm.hasMeasurements && !vm.measuring) item {
                                TextButton(onClick = exportAll, enabled = !vm.busy) { Text("측정 기록 내보내기", fontSize = 12.sp) }
                            }
                            items(vm.samples, key = { it.id }) { sample -> SampleRow(sample) { vm.show(sample) } }
                        }
                    }
                    BoxWithConstraints(Modifier.fillMaxSize().padding(horizontal = 16.dp, vertical = 8.dp)) {
                        val landscape = maxWidth > maxHeight
                        val side = if (landscape) minOf(maxHeight, maxWidth * 0.52f) else minOf(maxWidth, maxHeight * 0.75f)
                        if (landscape) {
                            Row(horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                                camera(Modifier.size(side))
                                history(Modifier.weight(1f).fillMaxHeight())
                            }
                        } else {
                            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                                camera(Modifier.size(side).align(Alignment.CenterHorizontally))
                                history(Modifier.fillMaxWidth().weight(1f))
                            }
                        }
                    }
                } else {
                    BackHandler { vm.back() }
                    key(selected.id) { DetailScreen(vm, selected, exportAll) }
                }
                SnackbarHost(snackbar, Modifier.align(Alignment.BottomCenter))
            }
        }
    }
}

private fun hasCamera(activity: Activity) =
    ContextCompat.checkSelfPermission(activity, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED

@Composable
internal fun SampleThumbnail(sample: Sample, modifier: Modifier) {
    var thumb by remember(sample.id) { mutableStateOf<android.graphics.Bitmap?>(null) }
    LaunchedEffect(sample.id) {
        thumb = withContext(Dispatchers.IO) { BitmapFactory.decodeFile(File(sample.dir, "thumb.jpg").path) }
    }
    val image = thumb
    if (image != null) Image(image.asImageBitmap(), null, modifier, contentScale=ContentScale.Crop)
    else Spacer(modifier.background(MaterialTheme.colorScheme.surfaceVariant))
}

@Composable
private fun SampleRow(sample: Sample, open: () -> Unit) {
    val sdk = sample.sdkWallUs
    val ms = sdk?.let { it / 1000.0 } ?: sample.ms
    val late = sdk != null && sample.live.optInt("deadlineMs") > 0 && sdk > sample.live.optInt("deadlineMs") * 1000L
    Column {
        Row(Modifier.fillMaxWidth().clickable(onClick = open).heightIn(min = 64.dp).padding(vertical = 7.dp),
            verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            val shape = Modifier.size(44.dp).clip(RoundedCornerShape(9.dp))
            SampleThumbnail(sample,shape)
            val large = LocalDensity.current.fontScale >= 1.5f
            Column(Modifier.weight(1f)) {
                val decoded = sample.live.getJSONArray("symbols").length() > 0
                Text(sample.text.ifBlank { if (decoded) "바이너리 QR" else "미판독 장면" }, fontSize = 14.sp,
                    fontWeight = FontWeight.Medium, maxLines = 1, overflow = TextOverflow.Ellipsis)
                val caption = stamp(sample.time) + sample.place.takeIf { it.isNotBlank() }?.let { " · $it" }.orEmpty()
                Text(caption, color = MaterialTheme.colorScheme.onSurfaceVariant, fontSize = 12.sp,
                    maxLines = 1, overflow = TextOverflow.Ellipsis)
                if (large) DurationLabel(ms, late)
            }
            if (!large) DurationLabel(ms, late)
        }
        HorizontalDivider(thickness = 0.5.dp, color = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.16f))
    }
}

@Composable private fun DurationLabel(ms: Double, late: Boolean) =
    Text((if (late) "↑ " else "") + "%.1f ms".format(Locale.US, ms), fontSize = 12.sp,
        color = if (late) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurface,
        fontFamily = FontFamily.Monospace, maxLines = 1)
