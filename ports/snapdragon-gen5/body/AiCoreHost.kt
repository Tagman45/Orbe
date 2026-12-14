package orbe.body

import android.app.Activity
import android.os.SystemClock
import com.google.mlkit.genai.common.FeatureStatus
import com.google.mlkit.genai.proofreading.ProofreaderOptions
import com.google.mlkit.genai.proofreading.Proofreading
import com.google.mlkit.genai.proofreading.ProofreadingRequest
import com.google.mlkit.genai.rewriting.RewriterOptions
import com.google.mlkit.genai.rewriting.Rewriting
import com.google.mlkit.genai.rewriting.RewritingRequest
import com.google.mlkit.genai.summarization.Summarization
import com.google.mlkit.genai.summarization.SummarizationRequest
import com.google.mlkit.genai.summarization.SummarizerOptions
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.guava.await
import kotlinx.coroutines.withTimeoutOrNull

// Pinned to the public ML Kit task APIs used by Nexus. No hidden API or automatic download.
internal fun statusOf(value:Int)=when(value) {
    FeatureStatus.AVAILABLE->Access.READY
    FeatureStatus.UNAVAILABLE->Access.UNAVAILABLE
    FeatureStatus.DOWNLOADABLE->Access.DOWNLOADABLE
    FeatureStatus.DOWNLOADING->Access.DOWNLOADING
    else->Access.UNKNOWN
}
data class TextResult(val ok:Boolean,val note:String,val text:String?=null)
class AiCoreHost(private val activity:Activity) {
    private val body=AndroidBody(activity)
    private val ui=OemUi(activity)
    private val consent=ConsentGate(30_000)
    @Volatile private var foreground=false
    fun onResume() { foreground=true }
    fun onPause() { foreground=false; consent.revoke() }
    // Bind this method only to a trusted native confirmation UI, never to an LLM/JS bridge.
    fun approveFromNativeUi(r:Request) { if(foreground && r.text.length<=16000) consent.approveFromNativeUi(r,SystemClock.elapsedRealtime()) }
    private val textTools=setOf(Tool.AICORE_SUMMARY,Tool.AICORE_PROOFREAD,Tool.AICORE_REWRITE)
    private val uiTools=setOf(Tool.OCR_OPEN,Tool.TRANSLATE_OPEN,Tool.OCONNECT_OPEN)
    private suspend fun status(t:Tool):Access=when(t) {
        Tool.AICORE_SUMMARY -> {
            val c=Summarization.getClient(SummarizerOptions.builder(activity).setInputType(SummarizerOptions.InputType.ARTICLE)
                .setOutputType(SummarizerOptions.OutputType.THREE_BULLETS).setLanguage(SummarizerOptions.Language.ENGLISH).build())
            try { statusOf(c.checkFeatureStatus().await()) } finally { c.close() }
        }
        Tool.AICORE_PROOFREAD -> {
            val c=Proofreading.getClient(ProofreaderOptions.builder(activity).setInputType(ProofreaderOptions.InputType.KEYBOARD)
                .setLanguage(ProofreaderOptions.Language.FRENCH).build())
            try { statusOf(c.checkFeatureStatus().await()) } finally { c.close() }
        }
        Tool.AICORE_REWRITE -> {
            val c=Rewriting.getClient(RewriterOptions.builder(activity).setOutputType(RewriterOptions.OutputType.REPHRASE)
                .setLanguage(RewriterOptions.Language.FRENCH).build())
            try { statusOf(c.checkFeatureStatus().await()) } finally { c.close() }
        }
        else->Access.UNKNOWN
    }
    private suspend fun probe(t:Tool):Capability {
        val start=SystemClock.elapsedRealtime()
        val a=try { withTimeoutOrNull(5000) { status(t) } ?: Access.ERROR }
            catch(e:CancellationException){throw e} catch(_:SecurityException){Access.REFUSED} catch(_:Exception){Access.ERROR}
        return Capability(t,a,Origin.API,start,"ML Kit checkFeatureStatus; actual inference separate")
    }
    suspend fun inspect():Map<Tool,Capability> {
        val c=body.capabilitySnapshot().toMutableMap()
        for(t in textTools) c[t]=probe(t)
        // No fake availability for Prompt, Image, speech, embeddings, AIUnit or privileged OEM services.
        for(t in uiTools) c[t]=ui.check(Request(t,if(t==Tool.TRANSLATE_OPEN) "probe" else ""))
        return c
    }
    fun hardware()=body.snapshot()
    // Native host only: serialize ticks and obtain qualifications from the actual runtime.
    fun tickSnn(vote:Int?, modes:List<QualifiedMode>, artifact:String, dynamics:String, limits:Limits, runtime:SnnRuntime):Outcome =
        reconcile(body.snapshot(),vote,modes,artifact,dynamics,SystemClock.elapsedRealtime(),limits,runtime)
    fun packageInventory()=body.packages()
    // This method is intended to run in the Activity's foreground lifecycle coroutine, on Main.
    // Approval is consumed at the start; after a status probe the foreground is checked again.
    suspend fun invoke(r:Request):TextResult {
        if(!consent.consume(r,SystemClock.elapsedRealtime()) || !foreground || r.text.length>16000)
            return TextResult(false,"No current native approval / invalid context")
        if(r.tool in uiTools) {
            if(!ui.check(r).ready(SystemClock.elapsedRealtime(),5000) || !foreground) return TextResult(false,"UI unavailable")
            val result=ui.open(r); return TextResult(result.ok,result.note)
        }
        if(r.tool !in textTools || r.text.isBlank()) return TextResult(false,"No authorized adapter or empty input")
        return try { withTimeoutOrNull(30000) { infer(r) } ?: TextResult(false,"AICore timeout") }
        catch(e:CancellationException){throw e} catch(_:SecurityException){TextResult(false,"permission refused")}
        catch(_:Exception){TextResult(false,"AICore failed")}
    }
    private fun ready(a:Access)=a==Access.READY && foreground
    private suspend fun infer(r:Request):TextResult=when(r.tool) {
        Tool.AICORE_SUMMARY -> {
            val c=Summarization.getClient(SummarizerOptions.builder(activity).setInputType(SummarizerOptions.InputType.ARTICLE)
                .setOutputType(SummarizerOptions.OutputType.THREE_BULLETS).setLanguage(SummarizerOptions.Language.ENGLISH).build())
            try { val a=statusOf(c.checkFeatureStatus().await()); if(!ready(a)) TextResult(false,"AICore $a or background") else {
                val out=c.runInference(SummarizationRequest.builder(r.text).build()).await().summary
                TextResult(true,"AICore result",out)
            } } finally { c.close() }
        }
        Tool.AICORE_PROOFREAD -> {
            val c=Proofreading.getClient(ProofreaderOptions.builder(activity).setInputType(ProofreaderOptions.InputType.KEYBOARD)
                .setLanguage(ProofreaderOptions.Language.FRENCH).build())
            try { val a=statusOf(c.checkFeatureStatus().await()); if(!ready(a)) TextResult(false,"AICore $a or background") else {
                val out=c.runInference(ProofreadingRequest.builder(r.text).build()).await().results.firstOrNull()?.text
                TextResult(true,"AICore returned; suggestion may be absent",out)
            } } finally { c.close() }
        }
        Tool.AICORE_REWRITE -> {
            val c=Rewriting.getClient(RewriterOptions.builder(activity).setOutputType(RewriterOptions.OutputType.REPHRASE)
                .setLanguage(RewriterOptions.Language.FRENCH).build())
            try { val a=statusOf(c.checkFeatureStatus().await()); if(!ready(a)) TextResult(false,"AICore $a or background") else {
                val out=c.runInference(RewritingRequest.builder(r.text).build()).await().results.firstOrNull()?.text
                TextResult(true,"AICore returned; suggestion may be absent",out)
            } } finally { c.close() }
        }
        else->TextResult(false,"Unknown adapter")
    }
}
