package orbe.body

// Pure JVM policy. Only the trusted native host may supply observations/qualifications.
enum class Access { UNKNOWN, PRESENT, DOWNLOADABLE, DOWNLOADING, READY, UNAVAILABLE, REFUSED, ERROR }
enum class Origin { CATALOG, PACKAGE, API, NATIVE_EXECUTION }
enum class Tool(val provider: String) {
    AICORE_SUMMARY("AICore"), AICORE_PROOFREAD("AICore"), AICORE_REWRITE("AICore"),
    AICORE_PROMPT("AICore"), AICORE_IMAGE("AICore"), AICORE_EMBEDDINGS("AICore"),
    AICORE_DECISIONS("AICore"), AICORE_ASR("AICore"), AICORE_SPEECH_TRANSLATE("AICore"), AICORE_TTS("AICore"),
    AIUNIT_TEXT("AIUnit"), AIUNIT_VISION("AIUnit"), AIUNIT_TRANSLATE("AIUnit"), AIUNIT_ASR("AIUnit"),
    AIUNIT_TTS("AIUnit"), AIUNIT_SUMMARY("AIUnit"), AIMEMORY("OEM"), AIWRITER("OEM"),
    OMNI("OEM"), DICTAPHONE_SUMMARY("OEM"), OSENSE("OEM"), OIFACE("OEM"), ORMS("OEM"),
    GAMEOPT("OEM"), OCR_OPEN("OEM UI"), TRANSLATE_OPEN("OEM UI"), OCONNECT_OPEN("OEM UI"),
    CAMERA("Android"), MICROPHONE("Android"), SENSORS("Android"), PERFORMANCE_HINT("Android")
}
data class Capability(val tool: Tool, val access: Access, val origin: Origin, val timeMs: Long?, val note: String) {
    fun ready(now: Long, ttl: Long): Boolean = access == Access.READY &&
        origin in setOf(Origin.API, Origin.NATIVE_EXECUTION) && fresh(timeMs, now, ttl)
}
fun catalog() = Tool.entries.associateWith { Capability(it, Access.UNKNOWN, Origin.CATALOG, null, "Adapter not verified") }
fun fresh(time: Long?, now: Long, ttl: Long) = time != null && time >= 0 && now >= time && ttl >= 0 && now-time <= ttl

data class Hardware(val build: String, val model: String, val soc: String?, val cpuThreads: Int,
    val totalRam: Long?, val availableRam: Long?, val lowThreshold: Long?, val lowMemory: Boolean?,
    val thermal: Int?, val batteryPercent: Int?, val powerSave: Boolean?, val storageFree: Long?, val timeMs: Long)
// Evidence must identify the exact running artifact, dynamics, workload and device build.
data class QualifiedMode(val build: String, val artifact: String, val dynamics: String, val neurons: Int,
    val backend: String, val dspTrace: Boolean, val parity: Boolean, val peakBytes: Long, val p95Ns: Long)
data class Limits(val freshnessMs: Long, val extraReserveBytes: Long, val maxStepNs: Long,
    val thermalStop: Int, val batteryReduce: Int, val economyMaxNeurons: Int) {
    init { require(freshnessMs > 0 && extraReserveBytes >= 0 && maxStepNs > 0 && thermalStop in 1..6 &&
        batteryReduce in 0..100 && economyMaxNeurons in setOf(100,200,300)) }
}
sealed class Plan {
    data class Hold(val reason: String): Plan()
    data class Pause(val reason: String): Plan()
    data class Apply(val mode: QualifiedMode): Plan()
}
fun choose(h: Hardware, vote: Int?, modes: List<QualifiedMode>, artifact: String, dynamics: String, now: Long, l: Limits): Plan {
    if (!fresh(h.timeMs, now, l.freshnessMs)) return Plan.Pause("stale hardware")
    val thermal = h.thermal ?: return Plan.Pause("unknown thermal")
    if (thermal !in 0..6 || thermal >= l.thermalStop) return Plan.Pause("thermal limit")
    val avail = h.availableRam ?: return Plan.Pause("unknown memory")
    val floor = h.lowThreshold ?: return Plan.Pause("unknown memory threshold")
    val total = h.totalRam ?: return Plan.Pause("unknown total memory")
    if (h.lowMemory != false || avail !in 0..total || floor !in 0..avail || l.extraReserveBytes > avail-floor)
        return Plan.Pause("memory pressure")
    if (h.powerSave == null || h.batteryPercent == null || h.batteryPercent !in 0..100) return Plan.Pause("unknown power state")
    if (vote == null) return Plan.Hold("no SNN vote")
    if (vote !in setOf(100,200,300)) return Plan.Hold("unsupported vote")
    val economy = h.powerSave || h.batteryPercent <= l.batteryReduce
    val cap = if (economy) minOf(vote,l.economyMaxNeurons) else vote
    val budget = avail-floor-l.extraReserveBytes
    val best = modes.filter { it.build == h.build && it.artifact == artifact && it.dynamics == dynamics &&
        it.backend == "HTP0" && it.dspTrace && it.parity && it.neurons in setOf(100,200,300) &&
        it.neurons <= cap && it.peakBytes in 1..budget && it.p95Ns in 1..l.maxStepNs }.maxByOrNull { it.neurons }
    return if (best == null) Plan.Pause("no qualified HTP mode") else Plan.Apply(best)
}
// Native runtime contract. A plan or requested device name is not an execution receipt.
data class RuntimeState(val running: Boolean, val backend: String?, val neurons: Int?, val artifact: String?, val dynamics: String?)
interface SnnRuntime {
    fun apply(mode: QualifiedMode)
    fun pause()
    fun readback(): RuntimeState
}
data class Outcome(val ok: Boolean, val note: String)
fun enact(plan: Plan, runtime: SnnRuntime): Outcome {
    fun stop(reason: String, success: Boolean): Outcome = try {
        runtime.pause(); if (runtime.readback().running) Outcome(false,"pause not verified: $reason") else Outcome(success,reason)
    } catch (e: Exception) { Outcome(false,"pause failed: ${e.javaClass.simpleName}") }
    return when(plan) {
        is Plan.Hold -> Outcome(false,plan.reason)
        is Plan.Pause -> stop(plan.reason,true)
        is Plan.Apply -> try {
            runtime.apply(plan.mode); val s=runtime.readback(); val m=plan.mode
            if (s.running && s.backend==m.backend && s.neurons==m.neurons && s.artifact==m.artifact && s.dynamics==m.dynamics)
                Outcome(true,"runtime readback matches qualified mode") else stop("runtime readback mismatch",false)
        } catch (e: Exception) { stop("runtime error: ${e.javaClass.simpleName}",false) }
    }
}
// Called by the trusted host on each control tick; no vote may reduce/pause a running mode,
// but cannot start a stopped cortex. The caller serializes control ticks and runtime operations.
fun reconcile(h: Hardware, vote: Int?, modes: List<QualifiedMode>, artifact: String, dynamics: String,
    now: Long, limits: Limits, runtime: SnnRuntime): Outcome {
    val s=try { runtime.readback() } catch (_:Exception) { return enact(Plan.Pause("readback unavailable"),runtime) }
    if (artifact.isBlank() || dynamics.isBlank() || (s.running && (s.backend!="HTP0" || s.artifact!=artifact || s.dynamics!=dynamics || s.neurons !in setOf(100,200,300))))
        return enact(Plan.Pause("unqualified active runtime"),runtime)
    val validVote=vote?.takeIf { it in setOf(100,200,300) }
    val p=choose(h,validVote ?: if(s.running) s.neurons else null,modes,artifact,dynamics,now,limits)
    if(p is Plan.Apply && s.running && s.neurons==p.mode.neurons) return Outcome(true,"existing mode requalified")
    return enact(p,runtime)
}
// Never let an LLM or WebView supply its own approval. This gate consumes a trusted UI decision.
// A real host creates the gate privately and does not expose approve() to model tools.
data class Request(val tool: Tool, val text: String)
class ConsentGate(private val ttlMs: Long) {
    init { require(ttlMs > 0) }
    private var approval: Pair<Request,Long>? = null
    @Synchronized fun approveFromNativeUi(r: Request, now: Long) { require(now >= 0); approval=r to now }
    @Synchronized fun revoke() { approval=null }
    @Synchronized fun consume(r: Request, now: Long): Boolean {
        val a=approval; approval=null
        return a != null && a.first==r && fresh(a.second,now,ttlMs)
    }
}
fun canInvoke(c: Capability, r: Request, now: Long, ttl: Long, foreground: Boolean, consent: ConsentGate): Boolean {
    // Consume on every attempt, including denied attempts, so an old confirmation cannot be replayed.
    val approved=consent.consume(r,now)
    return approved && foreground && c.tool==r.tool && c.ready(now,ttl) && r.text.length <= 16000
}
