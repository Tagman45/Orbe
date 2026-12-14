package orbe.body

fun main() {
    var checks=0
    fun expect(b:Boolean, name:String) { check(b){name}; checks++ }
    val h=Hardware("build","phone","soc",8,10000,8000,1000,false,0,80,false,9000,100)
    val l=Limits(50,1000,4000000,3,20,100)
    val mode=QualifiedMode("build","artifact","ALIF-Q10",100,"HTP0",true,true,2000,3000000)
    val modes=listOf(mode,mode.copy(neurons=200,peakBytes=4000),mode.copy(neurons=300,peakBytes=7000))
    fun pick(hw:Hardware=h, vote:Int?=300, ms:List<QualifiedMode> = modes, now:Long=110, dynamics:String="ALIF-Q10") =
        choose(hw,vote,ms,"artifact",dynamics,now,l)
    expect((pick() as Plan.Apply).mode.neurons==200,"budget selects largest qualified size")
    expect((pick(h.copy(powerSave=true)) as Plan.Apply).mode.neurons==100,"power save caps size")
    expect((pick(h.copy(batteryPercent=10)) as Plan.Apply).mode.neurons==100,"low battery caps size")
    expect(pick(h.copy(thermal=3)) is Plan.Pause,"thermal stop")
    expect(pick(h.copy(thermal=null)) is Plan.Pause,"unknown thermal")
    expect(pick(h.copy(lowMemory=true)) is Plan.Pause,"memory pressure")
    expect(pick(h.copy(availableRam=500)) is Plan.Pause,"reserve")
    expect(pick(h.copy(powerSave=null)) is Plan.Pause,"unknown power")
    expect(pick(now=151) is Plan.Pause,"stale")
    expect(pick(now=99) is Plan.Pause,"future snapshot")
    expect(pick(vote=null) is Plan.Hold,"no vote")
    expect(pick(vote=128) is Plan.Hold,"invalid vote")
    expect(pick(ms=listOf(mode.copy(backend="CPU"))) is Plan.Pause,"no CPU fallback")
    expect(pick(ms=listOf(mode.copy(dspTrace=false))) is Plan.Pause,"dispatch evidence required")
    expect(pick(ms=listOf(mode.copy(parity=false))) is Plan.Pause,"parity required")
    expect(pick(ms=listOf(mode.copy(build="old"))) is Plan.Pause,"build mismatch")
    expect(pick(ms=listOf(mode.copy(artifact="old"))) is Plan.Pause,"artifact mismatch")
    expect(pick(dynamics="LIF") is Plan.Pause,"dynamics mismatch")
    expect(pick(ms=listOf(mode.copy(p95Ns=5000000))) is Plan.Pause,"latency budget")
    class Fake(var fallback:Boolean=false,var stuck:Boolean=false):SnnRuntime {
        var state=RuntimeState(false,null,null,null,null)
        override fun apply(mode:QualifiedMode) { state=RuntimeState(true,if(fallback) "CPU" else mode.backend,mode.neurons,mode.artifact,mode.dynamics) }
        override fun pause() { if(!stuck) state=state.copy(running=false) }
        override fun readback()=state
    }
    val r=Fake(); expect(enact(pick(),r).ok && r.state.running,"readback success")
    expect(enact(Plan.Pause("hot"),r).ok && !r.state.running,"verified pause")
    val f=Fake(true); expect(!enact(pick(),f).ok && !f.state.running,"fallback stopped")
    val stuck=Fake(true,true); expect(!enact(pick(),stuck).ok && stuck.state.running,"failed pause not success")
    val tick=Fake()
    fun tick(vote:Int?, ms:List<QualifiedMode> = modes, hw:Hardware=h)=reconcile(hw,vote,ms,"artifact","ALIF-Q10",110,l,tick)
    expect(!tick(null).ok && !tick.state.running,"no vote cannot start")
    expect(tick(200).ok && tick.state.neurons==200,"start qualified")
    expect(tick(null,hw=h.copy(powerSave=true)).ok && tick.state.neurons==100,"reduce without new vote")
    expect(tick(128,ms=emptyList()).ok && !tick.state.running,"invalid vote cannot bypass requalification")
    tick.state=RuntimeState(true,"CPU",100,"artifact","ALIF-Q10")
    expect(tick(null).ok && !tick.state.running,"unqualified runtime stopped")
    expect(catalog().size==Tool.entries.size && catalog().values.none{it.ready(110,50)},"catalog unknown")
    val req=Request(Tool.AICORE_PROOFREAD,"test")
    val c=Capability(req.tool,Access.READY,Origin.API,100,"checkFeatureStatus")
    val g=ConsentGate(50)
    fun approve()=g.approveFromNativeUi(req,100)
    fun call(cap:Capability=c,request:Request=req,now:Long=110,fg:Boolean=true)=canInvoke(cap,request,now,50,fg,g)
    expect(!call(),"no consent"); approve(); expect(call(),"explicit consent"); expect(!call(),"one use")
    approve();expect(!call(request=req.copy(text="changed")),"bound payload");expect(!call(),"mismatch consumes")
    approve();expect(!call(c.copy(access=Access.PRESENT)),"package not ready")
    approve();expect(!call(c.copy(origin=Origin.PACKAGE)),"ready claim from package refused")
    approve();expect(!call(c.copy(access=Access.DOWNLOADING)),"download not ready")
    approve();expect(!call(c.copy(access=Access.REFUSED)),"permission refusal")
    approve();expect(!call(fg=false),"background denied")
    approve();expect(!call(now=151),"expired")
    println("BODY_POLICY_PASS checks=$checks catalog=${Tool.entries.size}")
}
