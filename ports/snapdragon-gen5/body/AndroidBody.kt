package orbe.body

import android.app.Activity
import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.content.pm.PackageManager
import android.hardware.SensorManager
import android.os.BatteryManager
import android.os.Build
import android.os.PerformanceHintManager
import android.os.PowerManager
import android.os.Process
import android.os.StatFs
import android.os.SystemClock

// compileSdk 35, minSdk 29. All readings use normal Android application APIs.
class AndroidBody(context: Context) {
    private val app=context.applicationContext
    private fun <T> read(f:()->T):T?=try { f() } catch (_:Exception) { null }
    fun snapshot(): Hardware {
        // Timestamp at start, so a slow observation cannot appear fresher than it is.
        val time=SystemClock.elapsedRealtime()
        val mem=read { ActivityManager.MemoryInfo().also { app.getSystemService(ActivityManager::class.java)!!.getMemoryInfo(it) } }
        val pm=app.getSystemService(PowerManager::class.java)
        val battery=read {
            app.registerReceiver(null,IntentFilter(Intent.ACTION_BATTERY_CHANGED))?.let {
                val level=it.getIntExtra(BatteryManager.EXTRA_LEVEL,-1); val scale=it.getIntExtra(BatteryManager.EXTRA_SCALE,-1)
                if(level in 0..scale && scale>0) (100L*level/scale).toInt() else null
            }
        }
        return Hardware(Build.FINGERPRINT,Build.MODEL,if(Build.VERSION.SDK_INT>=31) Build.SOC_MODEL else null,
            Runtime.getRuntime().availableProcessors(),mem?.totalMem,mem?.availMem,mem?.threshold,mem?.lowMemory,
            read { pm!!.currentThermalStatus },battery,read { pm!!.isPowerSaveMode },
            read { StatFs(app.filesDir.absolutePath).availableBytes },time)
    }
    // Package presence is not a permission grant, inference capability or proof of accelerator use.
    data class PackageFact(val name:String,val version:String?,val state:Access)
    fun packageFact(name:String):PackageFact=try {
        @Suppress("DEPRECATION") val info=app.packageManager.getPackageInfo(name,0)
        PackageFact(name,info.versionName,Access.PRESENT)
    } catch (_:PackageManager.NameNotFoundException) { PackageFact(name,null,Access.UNKNOWN) }
      catch (_:SecurityException) { PackageFact(name,null,Access.REFUSED) }
      catch (_:Exception) { PackageFact(name,null,Access.ERROR) }
    fun packages()=listOf("com.google.android.aicore","com.oplus.aiunit","com.coloros.translate","com.coloros.ocrscanner","com.oplus.linker").map(::packageFact)
    fun sensors():List<String>?=read { app.getSystemService(SensorManager::class.java)!!.getSensorList(android.hardware.Sensor.TYPE_ALL).map { "${it.stringType}: ${it.name}" } }
    fun capabilitySnapshot():Map<Tool,Capability> {
        val c=catalog().toMutableMap(); val time=SystemClock.elapsedRealtime()
        fun permission(tool:Tool,feature:String,permission:String) {
            val state=read { if(!app.packageManager.hasSystemFeature(feature)) Access.UNAVAILABLE else
                if(app.checkSelfPermission(permission)==PackageManager.PERMISSION_GRANTED) Access.PRESENT else Access.REFUSED } ?: Access.ERROR
            c[tool]=Capability(tool,state,Origin.API,time,"Hardware/permission only; no capture performed")
        }
        permission(Tool.CAMERA,PackageManager.FEATURE_CAMERA_ANY,android.Manifest.permission.CAMERA)
        permission(Tool.MICROPHONE,PackageManager.FEATURE_MICROPHONE,android.Manifest.permission.RECORD_AUDIO)
        val sensorList=sensors(); c[Tool.SENSORS]=Capability(Tool.SENSORS,if(sensorList==null) Access.UNKNOWN else if(sensorList.isEmpty()) Access.UNAVAILABLE else Access.PRESENT,Origin.API,time,"Sensor inventory only")
        val unit=packageFact("com.oplus.aiunit")
        for(t in Tool.entries.filter { it.provider=="AIUnit" }) c[t]=Capability(t,unit.state,Origin.PACKAGE,time,"Package visible/unknown; per-function authorization and adapter not established")
        val hint=read { Build.VERSION.SDK_INT>=31 && app.getSystemService(PerformanceHintManager::class.java)!=null }
        c[Tool.PERFORMANCE_HINT]=Capability(Tool.PERFORMANCE_HINT,when(hint){true->Access.PRESENT;false->Access.UNAVAILABLE;null->Access.UNKNOWN},Origin.API,time,"Service presence only; session must be created on worker")
        return c
    }
}

// Only the app's own current worker may request a performance hint. No clocks or thermal limits are changed.
class WorkerHint private constructor(private val session:PerformanceHintManager.Session):AutoCloseable {
    fun report(actualNs:Long) { require(actualNs>0); session.reportActualWorkDuration(actualNs) }
    override fun close()=session.close()
    companion object {
        fun open(context:Context,targetNs:Long):WorkerHint? {
            require(targetNs>0)
            if(Build.VERSION.SDK_INT<31) return null
            return try { context.getSystemService(PerformanceHintManager::class.java)
                ?.createHintSession(intArrayOf(Process.myTid()),targetNs)?.let(::WorkerHint) } catch (_:Exception) { null }
        }
    }
}

// OEM UI handoff: only explicit native UI requests, allowlisted destinations, no generic IPC.
class OemUi(private val activity:Activity) {
    private fun intent(r:Request):Intent?=when(r.tool) {
        Tool.OCR_OPEN -> activity.packageManager.getLaunchIntentForPackage("com.coloros.ocrscanner")
        Tool.OCONNECT_OPEN -> activity.packageManager.getLaunchIntentForPackage("com.oplus.linker")
        Tool.TRANSLATE_OPEN -> if(r.text.isBlank()) null else Intent(Intent.ACTION_PROCESS_TEXT).setType("text/plain")
            .setPackage("com.coloros.translate").putExtra(Intent.EXTRA_PROCESS_TEXT,r.text).putExtra(Intent.EXTRA_PROCESS_TEXT_READONLY,true)
        else -> null
    }
    fun check(r:Request):Capability=try {
        val i=intent(r)
        Capability(r.tool,if(i!=null && i.resolveActivity(activity.packageManager)!=null) Access.READY else Access.UNKNOWN,Origin.API,SystemClock.elapsedRealtime(),"UI launch only; not an inference result")
    } catch (_:SecurityException) { Capability(r.tool,Access.REFUSED,Origin.API,SystemClock.elapsedRealtime(),"permission refused") }
      catch (_:Exception) { Capability(r.tool,Access.ERROR,Origin.API,SystemClock.elapsedRealtime(),"UI probe failed") }
    // The host calls this only after consuming an exact-request native approval.
    internal fun open(r:Request):Outcome { return try {
        val i=intent(r) ?: return Outcome(false,"UI unavailable")
        activity.startActivity(i); Outcome(true,"UI opened; no automatic result claimed")
    } catch (_:SecurityException) { Outcome(false,"permission refused") }
      catch (_:Exception) { Outcome(false,"UI launch failed") }
    }
}
