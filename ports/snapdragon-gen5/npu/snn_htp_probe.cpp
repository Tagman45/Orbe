// Standalone qualification graph, not the existing Orbe ALIF-Q10 runtime.
// SPDX-License-Identifier: MIT
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef ORBE_REFERENCE_ONLY
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#endif

constexpr int N = 128, ACTIVE = 100, STEPS = 32, T = 8, REF = 3;
using Vec = std::array<float, N>;
using Mat = std::array<float, N*N>;
struct State { Vec v{}, s{}, r{}; };
struct Fixture { Mat w{}; Vec mask{}, one{}, boundary{}; std::array<Vec, STEPS> drive{}; };
static void require(bool yes, const char *why) { if (!yes) throw std::runtime_error(why); }
static Fixture fixture() {
    Fixture f;
    f.one.fill(1); f.boundary.fill(T-1);
    for (int j=0; j<ACTIVE; ++j) {
        f.mask[j]=1;
        for (int d : {1,7,19}) f.w[((j+d)%ACTIVE)*N+j] = j%5==0 ? -2.0f : 2.0f;
    }
    for (int t=0; t<16; ++t) for (int i=0; i<ACTIVE; ++i)
        f.drive[t][i] = (i*17+t*31)%29==0 ? 9.0f : ((i+3*t)%7==0 ? 3.0f : 0.0f);
    // Explicit causal positive control: spike 1 -> neuron 2, then +2 recurrence.
    f.drive[0].fill(0); f.drive[0][1]=9;
    f.drive[1].fill(0); f.drive[1][2]=6;
    return f;
}
static State step_ref(const Fixture &f, const State &p, const Vec &drive, bool recurrent=true) {
    State q;
    for (int i=0; i<ACTIVE; ++i) {
        float c=std::max(0.0f,p.v[i]-1)+drive[i];
        if (recurrent) for(int j=0; j<N; ++j) c += f.w[i*N+j]*p.s[j];
        if(p.r[i]>0) { q.r[i]=p.r[i]-1; continue; }
        if(c>=T) { q.s[i]=1; q.r[i]=REF; }
        else q.v[i]=std::max(0.0f,c);
    }
    return q;
}
static std::array<State,STEPS> oracle(const Fixture &f, bool recurrent=true) {
    std::array<State,STEPS> rows{};
    State p;
    for(int t=0;t<STEPS;++t) { p=step_ref(f,p,f.drive[t],recurrent); rows[t]=p; }
    return rows;
}
// Independently exercise the arithmetic used by the HTP graph, including threshold boundaries.
static std::array<float,3> arithmetic(float v,float r,float input,float mask) {
    float a=1-std::clamp(r,0.0f,1.0f);
    float u=std::clamp(std::clamp(v-1,0.0f,float(T))+input,0.0f,float(T));
    float s=std::clamp(u-(T-1),0.0f,1.0f)*a*mask;
    return {u*a*(1-s)*mask,s,(std::clamp(r-1,0.0f,float(REF))+REF*s)*mask};
}
static void self_test(const Fixture &f) {
    unsigned cases=0, events=0, differences=0;
    for(int v=0;v<T;++v) for(int r=0;r<=REF;++r) for(int c=-32;c<=32;++c) for(int m=0;m<=1;++m) {
        auto x=arithmetic(v,r,c,m);
        int a=std::max(0,v-1)+c;
        float s=m && r==0 && a>=T ? 1.0f : 0.0f;
        float w=m && r==0 && s==0 ? std::max(0,a) : 0;
        float rr=m ? (r>0 ? r-1 : (s>0 ? REF : 0)) : 0;
        require(x[0]==w && x[1]==s && x[2]==rr,"threshold/reference mismatch"); ++cases;
    }
    for(int i=0;i<N;++i) for(int j=0;j<N;++j) {
        float w=f.w[i*N+j];
        require((i!=j || w==0) && (i<ACTIVE && j<ACTIVE || w==0),"mask/diagonal");
        require(j%5==0 ? w<=0 : w>=0,"Dale violation");
    }
    auto rows=oracle(f), no=oracle(f,false); State p;
    for(int t=0;t<STEPS;++t) {
        for(int i=0;i<N;++i) {
            float c=f.drive[t][i]; for(int j=0;j<N;++j)c+=f.w[i*N+j]*p.s[j];
            auto x=arithmetic(p.v[i],p.r[i],c,f.mask[i]);
            require(x[0]==rows[t].v[i] && x[1]==rows[t].s[i] && x[2]==rows[t].r[i],"trajectory mismatch");
            require(p.r[i]==0 || rows[t].s[i]==0,"refractory spike");
            events += unsigned(rows[t].s[i]); differences += rows[t].s[i]!=no[t].s[i];
        } p=rows[t];
    }
    require(events>0 && differences>0,"non-discriminating stimulus");
    require(rows[1].s[2]==1 && no[1].s[2]==0,"causal positive control");
    Fixture quiet=f; for(auto &d:quiet.drive)d.fill(0);
    for(auto &s:oracle(quiet)) for(int i=0;i<N;++i)require(s.v[i]==0&&s.s[i]==0&&s.r[i]==0,"silence");
    std::printf("REFERENCE_PASS cases=%u events=%u recurrence_differences=%u steps=%d active=%d padded=%d\n",cases,events,differences,STEPS,ACTIVE,N);
}
#ifndef ORBE_REFERENCE_ONLY
struct GraphState { ggml_tensor *v,*s,*r; };
struct Resources {
    ggml_backend_t backend=nullptr; ggml_context *ctx=nullptr; ggml_backend_buffer_t buffer=nullptr;
    ~Resources(){if(buffer)ggml_backend_buffer_free(buffer);if(ctx)ggml_free(ctx);if(backend)ggml_backend_free(backend);}
};
static void run_graph(const Fixture &f,const char *device) {
    Resources x;
    ggml_backend_load_all();
    auto dev=ggml_backend_dev_by_name(device);
    require(dev!=nullptr,"requested backend missing; no fallback");
    require(std::strcmp(ggml_backend_dev_name(dev),device)==0,"device identity mismatch");
    x.backend=ggml_backend_dev_init(dev,nullptr);
    require(x.backend!=nullptr,"requested backend initialization failed");
    std::printf("BACKEND_SELECTED device=%s backend=%s\n",device,ggml_backend_name(x.backend));
    ggml_init_params params{}; params.mem_size=8*1024*1024; params.no_alloc=true;
    x.ctx=ggml_init(params); require(x.ctx!=nullptr,"context allocation");
    auto ctx=x.ctx;
    auto vec=[&](){auto *a=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,N);ggml_set_input(a);return a;};
    auto *w=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,N,N);ggml_set_input(w);
    auto *one=vec(), *boundary=vec(), *mask=vec();
    GraphState initial{vec(),vec(),vec()},p=initial;
    std::array<ggml_tensor*,STEPS> drive{}; std::array<GraphState,STEPS> states{};
    auto *graph=ggml_new_graph_custom(ctx,4096,false);
    auto sub=[&](ggml_tensor*a,ggml_tensor*b){return ggml_sub(ctx,a,b);};
    auto add=[&](ggml_tensor*a,ggml_tensor*b){return ggml_add(ctx,a,b);};
    auto mul=[&](ggml_tensor*a,ggml_tensor*b){return ggml_mul(ctx,a,b);};
    auto clamp=[&](ggml_tensor*a,float hi){return ggml_clamp(ctx,a,0.0f,hi);};
    for(int t=0;t<STEPS;++t) {
        drive[t]=vec();
        auto *avail=sub(one,clamp(p.r,1));
        auto *u=clamp(add(add(clamp(sub(p.v,one),T),drive[t]),ggml_mul_mat(ctx,w,p.s)),T);
        auto *s=mul(mul(clamp(sub(u,boundary),1),avail),mask);
        auto *v=mul(mul(mul(u,avail),sub(one,s)),mask);
        auto *r=mul(add(clamp(sub(p.r,one),REF),ggml_scale(ctx,s,REF)),mask);
        p={v,s,r}; states[t]=p;
        for(auto *a:{v,s,r}){ggml_set_output(a);ggml_build_forward_expand(graph,a);}
    }
    x.buffer=ggml_backend_alloc_ctx_tensors(ctx,x.backend);
    require(x.buffer!=nullptr,"backend allocation failed");
    // Direct graph execution, deliberately no ggml scheduler or CPU fallback.
    for(int i=0;i<ggml_graph_n_nodes(graph);++i){auto *node=ggml_graph_node(graph,i);if(!ggml_backend_supports_op(x.backend,node)){
        std::fprintf(stderr,"UNSUPPORTED_NODE %d %s\n",i,ggml_op_name(node->op));throw std::runtime_error("unsupported graph node");}}
    auto put=[](ggml_tensor *a,const Vec &v){ggml_backend_tensor_set(a,v.data(),0,sizeof(v));};
    ggml_backend_tensor_set(w,f.w.data(),0,sizeof(f.w)); put(one,f.one);put(boundary,f.boundary);put(mask,f.mask);
    Vec zero{}, poison;poison.fill(std::numeric_limits<float>::quiet_NaN());
    put(initial.v,zero);put(initial.s,zero);put(initial.r,zero);
    for(int t=0;t<STEPS;++t){put(drive[t],f.drive[t]);for(auto *a:{states[t].v,states[t].s,states[t].r})put(a,poison);}
    const auto start=std::chrono::steady_clock::now();
    require(ggml_backend_graph_compute(x.backend,graph)==GGML_STATUS_SUCCESS,"graph compute failed");
    ggml_backend_synchronize(x.backend);
    double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    auto want=oracle(f);unsigned compared=0;
    for(int t=0;t<STEPS;++t){
        const std::array<ggml_tensor*,3> src{states[t].v,states[t].s,states[t].r};
        const std::array<const Vec*,3> ref{&want[t].v,&want[t].s,&want[t].r};
        for(int k=0;k<3;++k){Vec actual{};ggml_backend_tensor_get(src[k],actual.data(),0,sizeof(actual));
            for(int i=0;i<N;++i){if(!std::isfinite(actual[i]) || actual[i]!=(*ref[k])[i]){
                std::fprintf(stderr,"MISMATCH step=%d field=%d neuron=%d actual=%g expected=%g\n",t,k,i,actual[i],(*ref[k])[i]);throw std::runtime_error("trajectory mismatch");}++compared;}}
    }
    std::printf("GRAPH_NUMERICAL_PASS device=%s nodes=%d states_compared=%u compute_sync_ms=%.3f\n",device,ggml_graph_n_nodes(graph),compared,ms);
    if(std::strcmp(device,"HTP0")==0)std::puts("HTP_TRACE_REQUIRED: archive actual DSP dispatch/profile and matched AP/skel hashes before hardware acceptance");
}
#endif
int main(int argc,char **argv){
    try{
        if(argc>2)throw std::runtime_error("usage: snn_htp_probe [--reference|--cpu|--htp]");
        std::string mode=argc==2?argv[1]:"--htp";
        if(mode!="--reference"&&mode!="--cpu"&&mode!="--htp")throw std::runtime_error("invalid mode");
        auto f=fixture();self_test(f);if(mode=="--reference")return 0;
#ifndef ORBE_REFERENCE_ONLY
        run_graph(f,mode=="--htp"?"HTP0":"CPU");return 0;
#else
        throw std::runtime_error("reference-only build; no accelerator backend");
#endif
    }catch(const std::exception &e){std::fprintf(stderr,"FAIL: %s\n",e.what());return 2;}
}
