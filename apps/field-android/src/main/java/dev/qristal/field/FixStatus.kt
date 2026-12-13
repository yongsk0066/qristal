package dev.qristal.field

import android.Manifest
import android.content.Intent
import android.provider.Settings
import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.*
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.*
import androidx.compose.ui.unit.*
import androidx.compose.ui.text.style.TextOverflow

/** Foreground capture status reflects the exact fix attached to the current frame. */
@Composable internal fun FixStatus(vm: FieldModel, modifier: Modifier) {
    val context = LocalContext.current
    val location = vm.live?.frame?.perf?.optJSONObject("environment")?.optJSONObject("location")
    val permission = location?.optString("permission")
    val status = location?.optString("status")
    val accuracy = location?.optDouble("accuracyM")?.takeIf { it.isFinite() && it >= 0.0 }
    val measured = status == "matched"
    val age = location?.optLong("ageMs",-1)?.takeIf { it>=0 }
    val label = when (status) {
        "matched" -> accuracy?.let { "±"+distanceText(it) } ?: "위치 수신"
        "denied", "disabled" -> "위치 꺼짐"
        else -> "위치 대기"
    }
    var info by remember { mutableStateOf(false) }
    val request=rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) { vm.refreshLocation() }
    Box(modifier.heightIn(min=48.dp).widthIn(min=48.dp,max=103.dp)
        .clickable(role=Role.Button) { info=true }.semantics { contentDescription="촬영 위치 상태 · $label" },
        contentAlignment=Alignment.Center) {
        Row(Modifier.background(Color(0xdc171817),RoundedCornerShape(8.dp)).padding(horizontal=7.dp,vertical=5.dp),
            verticalAlignment=Alignment.CenterVertically,horizontalArrangement=Arrangement.spacedBy(5.dp)) {
            Canvas(Modifier.size(7.dp)) {
                drawCircle(if (measured && permission=="precise" && (age ?: 0)<15000) Color(0xffadeab5)
                    else if(measured)Color(0xffffd62b) else Color(0xffbabbb8))
            }
            Text(label,fontSize=11.sp,color=Color.White,maxLines=1,overflow=TextOverflow.Ellipsis)
        }
    }
    if(info) AlertDialog(onDismissRequest={info=false},title={ Text("촬영 위치",fontSize=17.sp) },text={
        Column(verticalArrangement=Arrangement.spacedBy(8.dp)) {
            Text(when {
                status=="denied" -> "앱에 위치 권한이 없습니다."
                status=="disabled" -> "기기 위치 서비스가 꺼져 있습니다."
                !measured -> "위치를 기다리고 있습니다. 수신 전에도 저장할 수 있습니다."
                else -> (if(permission=="precise") "정확한 위치 권한" else "대략적인 위치") +
                    " · $label" + (age?.let{" · ${it/1000}초 전"} ?: "")
            },fontSize=14.sp)
            Text("촬영 전 60초 안에 받은 위치만 기록합니다. 지도 배경을 볼 때 OpenStreetMap에 화면 영역의 지도 조각을 요청합니다.",fontSize=12.sp)
        }
    },confirmButton={
        TextButton(onClick={
            info=false
            when {
                status=="disabled" -> context.startActivity(Intent(Settings.ACTION_LOCATION_SOURCE_SETTINGS))
                permission=="denied" -> request.launch(arrayOf(Manifest.permission.ACCESS_FINE_LOCATION,Manifest.permission.ACCESS_COARSE_LOCATION))
                else -> context.startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS,Uri.parse("package:"+context.packageName)))
            }
        }){ Text(if(permission=="denied")"위치 권한 요청" else "설정 열기") }
    },dismissButton={TextButton(onClick={info=false}){ Text("닫기") }})
}
