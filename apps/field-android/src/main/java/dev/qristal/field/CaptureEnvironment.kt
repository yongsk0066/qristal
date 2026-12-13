package dev.qristal.field

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import android.location.Location
import android.location.LocationListener
import android.location.LocationManager
import android.os.Bundle
import android.os.Build
import android.os.Looper
import androidx.core.content.ContextCompat
import org.json.JSONArray
import org.json.JSONObject
import java.util.ArrayDeque
import java.util.Locale
import kotlin.math.abs

/** Buffers foreground measurements on Android's elapsed-realtime clock. */
internal class CaptureEnvironment(private val context: Context) : SensorEventListener, LocationListener {
    private val sensors = context.getSystemService(SensorManager::class.java)
    private val locations = context.getSystemService(LocationManager::class.java)
    private val gyro = sensors.getDefaultSensor(Sensor.TYPE_GYROSCOPE)
    private data class Angular(val t: Long, val x: Float, val y: Float, val z: Float, val accuracy: Int)
    private val rates = ArrayDeque<Angular>()
    private val fixes = ArrayDeque<Location>()
    private var running = false
    private var permission = "denied"
    private var subscribed = false
    private var disabled = false
    private fun checkServices() {
        disabled = if (Build.VERSION.SDK_INT >= 28) !locations.isLocationEnabled
            else !locations.isProviderEnabled(LocationManager.GPS_PROVIDER) && !locations.isProviderEnabled(LocationManager.NETWORK_PROVIDER)
        if (disabled) fixes.clear()
    }

    @Synchronized fun start() {
        if (!running) {
            running = true
            gyro?.let { sensors.registerListener(this, it, SensorManager.SENSOR_DELAY_GAME) }
        }
        refreshLocation()
    }

    @SuppressLint("MissingPermission")
    @Synchronized fun refreshLocation() {
        if (!running) return
        fun granted(p: String) = ContextCompat.checkSelfPermission(context, p) == PackageManager.PERMISSION_GRANTED
        val next = when {
            granted(Manifest.permission.ACCESS_FINE_LOCATION) -> "precise"
            granted(Manifest.permission.ACCESS_COARSE_LOCATION) -> "approximate"
            else -> "denied"
        }
        if (next != "denied") checkServices()
        if (subscribed && next == permission) return
        locations.removeUpdates(this)
        fixes.clear()
        subscribed = false
        permission = next
        if (next == "denied") return
        val providers = listOfNotNull(LocationManager.GPS_PROVIDER.takeIf { next == "precise" },
            if (Build.VERSION.SDK_INT >= 31) LocationManager.FUSED_PROVIDER else null,
            LocationManager.NETWORK_PROVIDER, LocationManager.PASSIVE_PROVIDER)
        for (provider in providers) {
            if (provider !in locations.allProviders) continue
            try {
                locations.requestLocationUpdates(provider, 1000L, 0f, this, Looper.getMainLooper())
                subscribed = true
                locations.getLastKnownLocation(provider)?.let(::onLocationChanged)
            } catch (_: SecurityException) { /* Permission can change while the activity is visible. */ }
        }
    }

    @Synchronized fun stop() {
        running = false
        sensors.unregisterListener(this)
        locations.removeUpdates(this)
        subscribed = false
        rates.clear()
        fixes.clear()
    }
    @Synchronized override fun onSensorChanged(event: SensorEvent) {
        if (!running || event.values.size < 3) return
        rates.addLast(Angular(event.timestamp, event.values[0], event.values[1], event.values[2], event.accuracy))
        if (rates.size > 192) rates.removeFirst()
    }
    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) {}
    @Synchronized override fun onLocationChanged(location: Location) {
        if (!running || permission == "denied" || location.elapsedRealtimeNanos <= 0 ||
            location.latitude !in -90.0..90.0 || location.longitude !in -180.0..180.0) return
        if (fixes.any { it.provider == location.provider && it.elapsedRealtimeNanos == location.elapsedRealtimeNanos }) return
        fixes.addLast(Location(location))
        if (fixes.size > 64) fixes.removeFirst()
    }
    @Synchronized override fun onProviderEnabled(provider: String) { checkServices() }
    @Synchronized override fun onProviderDisabled(provider: String) {
        val keep = fixes.filterNot { it.provider == provider }
        fixes.clear()
        fixes.addAll(keep)
        checkServices()
    }
    @Deprecated("Legacy callback") override fun onStatusChanged(provider: String?, status: Int, extras: Bundle?) {}

    @Synchronized fun snapshot(at: Long, realtime: Boolean): JSONObject {
        val result = JSONObject().put("timeBasis", if (realtime) "camera_elapsed_realtime" else "analyzer_elapsed_realtime")
            .put("targetNs", at)
        val motion = JSONObject().put("sensor", gyro?.name).put("vendor", gyro?.vendor)
            .put("units", "rad/s").put("axes", "Android device XYZ")
        val nearest = rates.minByOrNull { abs(it.t - at) }?.takeIf { abs(it.t - at) <= 100_000_000L }
        if (nearest != null) {
            motion.put("timestampNs", nearest.t).put("offsetUs", (nearest.t - at) / 1000)
                .put("x", nearest.x.toDouble()).put("y", nearest.y.toDouble()).put("z", nearest.z.toDouble())
                .put("accuracy", nearest.accuracy)
            val window = JSONArray()
            for (v in rates) if (abs(v.t-at) <= 50_000_000L)
                window.put(JSONArray().put(v.t).put(v.x.toDouble()).put(v.y.toDouble()).put(v.z.toDouble()))
            motion.put("samplesNsXYZ", window)
        }
        motion.put("status", if (nearest != null) "matched" else if (gyro == null) "unavailable" else "no_nearby_sample")
        val fix = if (disabled) null else fixes.filter { at - it.elapsedRealtimeNanos in 0L..60_000_000_000L }
            .minWithOrNull(compareBy<Location> { (at - it.elapsedRealtimeNanos) / 5_000_000_000L }
                .thenBy { if (it.hasAccuracy()) it.accuracy else Float.MAX_VALUE }
                .thenByDescending { it.elapsedRealtimeNanos })
        val loc = JSONObject().put("permission", permission).put("status",
            if (fix != null) "matched" else if (permission == "denied") "denied" else if (disabled) "disabled" else "no_recent_fix")
        if (fix != null) {
            val pair = String.format(Locale.US, "%.7f,%.7f", fix.latitude, fix.longitude)
            loc.put("latitude", fix.latitude).put("longitude", fix.longitude).put("datum", "WGS84")
                .put("provider", fix.provider).put("measuredAtMs", fix.time).put("elapsedNs", fix.elapsedRealtimeNanos)
                .put("ageMs", (at - fix.elapsedRealtimeNanos)/1_000_000).put("mapUri", "geo:$pair?q=$pair")
            if (fix.hasAccuracy() && fix.accuracy.isFinite() && fix.accuracy >= 0) loc.put("accuracyM", fix.accuracy.toDouble())
            if (fix.hasAltitude()) loc.put("altitudeM", fix.altitude)
            if (fix.hasBearing()) loc.put("bearingDeg", fix.bearing.toDouble())
            if (fix.hasSpeed()) loc.put("speedMps", fix.speed.toDouble())
        }
        return result.put("gyroscope", motion).put("location", loc)
    }
}
