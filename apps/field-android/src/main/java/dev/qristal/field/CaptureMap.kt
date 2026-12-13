package dev.qristal.field

import android.content.Intent
import android.net.Uri
import androidx.compose.foundation.*
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.*
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.util.Locale
import kotlin.math.*

internal data class CapturePin(val sample: Sample, val fix: GeoFix) {
    val location get() = sample.location!!
    val accuracy get() = fix.accuracyM?.let { "±${distanceText(it)}" } ?: "정확도 미기록"
    val coordinates get() = "%.6f, %.6f".format(Locale.US,fix.lat,fix.lon)
}

internal val Sample.location: JSONObject? get() = meta.optJSONObject("performance")
    ?.optJSONObject("environment")?.optJSONObject("location")

// Manual labels are annotations. Never backfill a historical fix from today's phone position.
internal fun Sample.capturePin(): CapturePin? {
    val loc = location ?: return null
    val lat = loc.optDouble("latitude")
    val lon = loc.optDouble("longitude")
    if (lat !in -90.0..90.0 || lon !in -180.0..180.0) return null
    val accuracy = loc.optDouble("accuracyM").takeIf { it.isFinite() && it >= 0 }
    return CapturePin(this,GeoFix(lat,lon,accuracy))
}

internal fun distanceText(m: Double): String = if (m<1000) "${m.roundToInt()} m"
    else "%.1f km".format(Locale.US,m/1000)

@Composable internal fun CaptureLocation(pin: CapturePin?, loc: JSONObject?, pins: List<CapturePin>, open: () -> Unit) {
    val count = pins.size
    val muted = MaterialTheme.colorScheme.onSurfaceVariant
    Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
        Text("촬영 위치",Modifier.weight(1f),fontSize=13.sp,fontWeight=FontWeight.Medium)
        if (count>0) TextButton(onClick=open) { Text("기록 지도  $count  ↗",fontSize=12.sp) }
    }
    if (pin==null) {
        val note = when (loc?.optString("status")) {
            "denied" -> "촬영할 때 위치 권한이 없었습니다."
            "no_recent_fix" -> "촬영 시각에 가까운 위치 표본이 없습니다."
            "disabled" -> "촬영 당시 기기 위치가 꺼져 있었습니다."
            else -> "저장된 촬영 좌표가 없습니다."
        }
        // Never position this record using a later fix. Show the located history
        // with no selection, keeping the same map slot for older captures.
        Box(Modifier.fillMaxWidth().aspectRatio(2f).clip(RoundedCornerShape(15.dp))
            .background(MaterialTheme.colorScheme.onSurface.copy(alpha=.06f))
            .clickable(enabled=pins.isNotEmpty(),role=Role.Button,onClickLabel="기록 지도 열기",onClick=open)) {
            if (pins.isNotEmpty()) MapPanel(pins,-1,false,0,Modifier.fillMaxSize()) {}
            Text(if(pins.isEmpty()) "촬영 좌표 없음" else "이 기록은 위치 미기록 · 다른 촬영 ${count}건",
                Modifier.align(if(pins.isEmpty()) Alignment.Center else Alignment.TopStart)
                    .padding(9.dp).background(Color(0xe6222322),RoundedCornerShape(7.dp))
                    .padding(horizontal=9.dp,vertical=6.dp),fontSize=11.sp,color=Color.White)
        }
        Text(note,Modifier.padding(top=8.dp,bottom=10.dp),color=muted,fontSize=12.sp)
        return
    }
    Box(Modifier.fillMaxWidth().aspectRatio(2f).clip(RoundedCornerShape(15.dp))
        .clickable(role=Role.Button, onClickLabel="전체 촬영 위치 열기", onClick=open)) {
        MapPanel(listOf(pin),0,false,0,Modifier.fillMaxSize()) {}
    }
    val permission = when (loc?.optString("permission")) {
        "approximate" -> "대략적 위치"
        "precise" -> "정확한 위치 권한"
        else -> "기록 위치"
    }
    Text("$permission · ${pin.accuracy}",Modifier.padding(top=8.dp),fontSize=12.sp)
    Row(Modifier.fillMaxWidth(),verticalAlignment=Alignment.CenterVertically) {
        Column(Modifier.weight(1f)) {
            Text(pin.coordinates,fontFamily=FontFamily.Monospace,fontSize=12.sp,color=muted)
            val age = loc?.optLong("ageMs",-1)?.takeIf { it>=0 }?.let { "%.1f초 전".format(Locale.US,it/1000.0) }
            Text(listOfNotNull(loc?.optString("provider")?.takeIf { it.isNotBlank() },age).joinToString(" · "),fontSize=11.sp,color=muted)
        }
        val context=LocalContext.current
        var error by remember(pin.sample.id){mutableStateOf(false)}
        TextButton(onClick={
            val pair=pin.coordinates.replace(" ","")
            error=runCatching { context.startActivity(Intent(Intent.ACTION_VIEW,Uri.parse("geo:$pair?q=$pair"))) }.isFailure
        }) { Text("외부 지도", fontSize=12.sp) }
        if(error) Text("앱 없음",fontSize=11.sp)
    }
}

@Composable private fun MapPanel(pins: List<CapturePin>, selected: Int, interactive: Boolean, fit: Int,
                                 modifier: Modifier, pick: (List<Int>) -> Unit) {
    val density=LocalDensity.current.density
    val tile=256.0*density
    var size by remember { mutableStateOf(IntSize.Zero) }
    // Edge tiles and accuracy circles extend outside the viewport by design.
    // Clip the whole map so the controls and sibling records stay visible.
    Box(modifier.clipToBounds().background(Color(0xffdfe5e3)).onSizeChanged { size=it }) {
        if (size.width<=0 || size.height<=0 || pins.isEmpty()) return@Box
        val width=size.width/density
        val height=size.height/density
        val fixes=remember(pins){pins.map { it.fix }}
        var view by remember(fixes,size,fit,density) {
            mutableStateOf(if (!interactive && selected >= 0) MapViewPort.single(fixes.first(),height.toDouble())
                else MapViewPort.fit(fixes,max(40.0,width-104.0),max(40.0,height-104.0)))
        }
        val points=remember(view,fixes,size) {
            fixes.map { fix -> view.offset(fix.world,tile).let { MapPoint(it.x+size.width/2.0,it.y+size.height/2.0) } }
        }
        val groups=remember(points,selected) { pinGroups(points,39.0*density,selected) }
        LaunchedEffect(selected) {
            val margin = 26*density
            val p = points.getOrNull(selected)
            if (interactive && p != null && (p.x < margin || p.x > size.width-margin ||
                    p.y < margin || p.y > size.height-margin)) {
                val center = fixes[selected].world
                view = view.copy(x=center.x,y=center.y)
            }
        }
        val latestPick by rememberUpdatedState(pick)
        val latestGroups by rememberUpdatedState(groups)
        val controls = if (!interactive) Modifier else Modifier
            .pointerInput(size,fit,fixes) {
                detectTransformGestures { centroid,pan,zoom,_ ->
                    view=view.move(tile,centroid.x-size.width/2.0,centroid.y-size.height/2.0,
                        pan.x.toDouble(),pan.y.toDouble(),zoom.toDouble())
                }
            }.pointerInput(size,fit,fixes) {
                detectTapGestures(onDoubleTap={p ->
                    view=view.move(tile,p.x-size.width/2.0,p.y-size.height/2.0,0.0,0.0,2.0)
                }) { p ->
                    val group=latestGroups.minByOrNull { hypot(it.p.x-p.x,it.p.y-p.y) }
                    if(group!=null && hypot(group.p.x-p.x,group.p.y-p.y) <= 25.0*density)
                        latestPick(group.members)
                }
            }
        // Keep tile credits and retry controls clickable. Only the drawing plane handles map gestures.
        Box(Modifier.fillMaxSize().then(controls)) {
            TileLayer(view,size,density)
            Canvas(Modifier.matchParentSize()) {
                val fix=fixes.getOrNull(selected) ?: return@Canvas
                val accuracy=fix.accuracyM
                if(accuracy!=null && accuracy>0) {
                    val c=points[selected].let { Offset(it.x.toFloat(),it.y.toFloat()) }
                    val radius=(accuracy / fix.metersPerWorld*view.worldSize(tile)).toFloat()
                    if(radius>1 && radius.isFinite()) {
                        if(radius>hypot(c.x,c.y)+size.width+size.height) drawRect(Color(0x207b9da7))
                        else {
                            drawCircle(Color(0x24426680),radius,c)
                            drawCircle(Color(0x88426680),radius,c,style=Stroke(1.dp.toPx()))
                        }
                    }
                }
            }
            for (group in groups) {
                val pos=group.p
                if (pos.x !in -24.0*density..size.width+24.0*density || pos.y !in -24.0*density..size.height+24.0*density) continue
                val chosen=selected in group.members
                val many=group.members.size>1
                val diameter=if(many) 34.dp else if(chosen) 21.dp else 16.dp
                Box(Modifier.offset { IntOffset(pos.x.roundToInt()-diameter.roundToPx()/2,pos.y.roundToInt()-diameter.roundToPx()/2) }
                    .size(diameter).background(if(chosen)Color(0xffed542c) else Color(0xff202326),RoundedCornerShape(50))
                    .border(2.dp,Color.White,RoundedCornerShape(50))
                    .then(if(interactive) Modifier.semantics {
                        contentDescription="촬영 ${group.members.size}건" + if(chosen)" · 선택됨" else ""
                        this.onClick(label="기록 선택") { latestPick(group.members); true }
                    } else Modifier),contentAlignment=Alignment.Center) {
                    if(many)Text(if(group.members.size>99)"99+" else group.members.size.toString(),
                        fontSize=11.sp,lineHeight=12.sp,color=Color.White,fontWeight=FontWeight.Bold,maxLines=1)
                }
            }
        }
        if (interactive) {
            Column(Modifier.align(Alignment.TopEnd).padding(8.dp)
                .clip(RoundedCornerShape(10.dp)).background(Color(0xfafefefe))) {
                for (zoomIn in listOf(true,false)) {
                    Box(Modifier.size(44.dp).semantics {contentDescription=if(zoomIn)"지도 확대" else "지도 축소"}
                        .clickable(role=Role.Button) { view=view.move(tile,0.0,0.0,0.0,0.0,if(zoomIn)2.0 else .5) },
                        contentAlignment=Alignment.Center) {
                        Text(if (zoomIn) "+" else "−",fontSize=22.sp,color=Color(0xff202326))
                    }
                }
            }
            Box(Modifier.align(Alignment.BottomStart).padding(start=8.dp,bottom=19.dp)
                .background(Color(0xfaffffff),RoundedCornerShape(9.dp)).clickable(role=Role.Button) {
                    view=MapViewPort.single(fixes[selected],min(width,height).toDouble())
                }.padding(horizontal=13.dp,vertical=11.dp)) {
                Text("선택 위치",fontSize=12.sp,color=Color(0xff202326))
            }
        }
    }
}

@Composable internal fun HistoryMap(pins: List<CapturePin>, sampleId: String, total: Int, close: () -> Unit, go: (Sample) -> Unit) {
    if (pins.isEmpty()) return
    var selected by rememberSaveable(sampleId) { mutableIntStateOf(pins.indexOfFirst { it.sample.id==sampleId }.coerceAtLeast(0)) }
    if(selected !in pins.indices) return
    var fit by remember { mutableIntStateOf(0) }
    var selection by remember(pins) { mutableStateOf<List<Int>?>(null) }
    val list=rememberLazyListState(selected)
    val scope=rememberCoroutineScope()
    androidx.activity.compose.BackHandler(onBack=close)
    Surface(Modifier.fillMaxSize(),color=MaterialTheme.colorScheme.background) {
        Column(Modifier.fillMaxSize()) {
            Row(Modifier.fillMaxWidth().padding(horizontal=6.dp),verticalAlignment=Alignment.CenterVertically) {
                TextButton(onClick=close) {Text("닫기",fontSize=13.sp)}
                Column(Modifier.weight(1f)) {
                    Text("촬영 지도 · ${pins.size}건",fontWeight=FontWeight.SemiBold,fontSize=14.sp)
                    Text("전체 ${total}건 중 좌표 없음 ${total-pins.size}건",fontSize=11.sp,color=MaterialTheme.colorScheme.onSurfaceVariant)
                }
                TextButton(onClick={
                    fit++;selection=null
                    scope.launch { list.scrollToItem(selected) }
                }) { Text("전체 보기",fontSize=13.sp) }
            }
            val map: @Composable (Modifier) -> Unit = { bounds ->
                MapPanel(pins,selected,true,fit,bounds) { group ->
                    selected=group.first()
                    selection=group
                    scope.launch { list.scrollToItem(0) }
                }
            }
            val rows: @Composable (Modifier) -> Unit = { bounds ->
                Column(bounds.padding(horizontal=12.dp)) {
                    Row(Modifier.fillMaxWidth().heightIn(min=36.dp),verticalAlignment=Alignment.CenterVertically) {
                        Text(selection?.let{"이 지점 · ${it.size}건"} ?: "최근 촬영순",fontSize=12.sp,fontWeight=FontWeight.Medium)
                        if (selection != null) TextButton(onClick={
                            selection=null
                            scope.launch { list.scrollToItem(selected) }
                        }) { Text("목록 전체",fontSize=12.sp) }
                        Spacer(Modifier.weight(1f))
                        Text(pins[selected].accuracy,fontSize=12.sp,color=MaterialTheme.colorScheme.onSurfaceVariant)
                    }
                    LazyColumn(Modifier.weight(1f), state=list) {
                        items(selection ?: pins.indices.toList(),key={pins[it].sample.id}) { index ->
                            val item=pins[index]
                            val sample=item.sample
                            val isCurrent=index==selected
                            Row(Modifier.fillMaxWidth().clip(RoundedCornerShape(11.dp))
                                .background(if (isCurrent) MaterialTheme.colorScheme.onSurface.copy(alpha=.06f) else Color.Transparent)
                                .clickable(role=Role.Button,onClickLabel="지도에서 선택") { selected=index }
                                .padding(start=8.dp).heightIn(min=64.dp),verticalAlignment=Alignment.CenterVertically) {
                                val shape=RoundedCornerShape(10.dp)
                                val outline=if(isCurrent) Modifier.border(2.dp,Accent,shape) else Modifier
                                SampleThumbnail(sample,Modifier.size(42.dp).then(outline).clip(shape))
                                Column(Modifier.weight(1f).padding(horizontal=10.dp)) {
                                    Text(sample.text.ifBlank { if(sample.live.optJSONArray("symbols")?.length()==0) "미판독 장면" else "바이너리 QR" },
                                        maxLines=1,overflow=TextOverflow.Ellipsis,fontSize=13.sp,
                                        fontWeight=if(isCurrent)FontWeight.Bold else FontWeight.Normal)
                                    val annotation=sample.place.takeIf { it.isNotBlank() && sample.meta.optJSONObject("place")?.optString("source")!="capture" }
                                    Text(listOfNotNull(stamp(sample.time),annotation).joinToString(" · "),
                                        fontSize=11.sp,color=MaterialTheme.colorScheme.onSurfaceVariant,maxLines=1,overflow=TextOverflow.Ellipsis)
                                }
                                TextButton(onClick={go(sample)}) {Text("상세  ›",fontSize=12.sp)}
                            }
                        }
                    }
                }
            }
            BoxWithConstraints(Modifier.weight(1f)) {
                if(maxWidth>maxHeight) Row(Modifier.fillMaxSize()) {
                    map(Modifier.weight(1.45f).fillMaxHeight());rows(Modifier.weight(1f).fillMaxHeight())
                } else Column(Modifier.fillMaxSize()) {
                    map(Modifier.weight(1.45f).fillMaxWidth());rows(Modifier.weight(1f).fillMaxWidth())
                }
            }
        }
    }
}
