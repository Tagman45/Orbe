import ast, hashlib, json, math, pathlib, sys, types, warnings
from typing import Dict,List,Any,Optional,Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time
root=pathlib.Path(sys.argv[1]) if len(sys.argv)>1 else pathlib.Path('/mnt/data')
names='spiking_llm_ttfs dale_fastflow_runner topology_generator hybrid_autoscaler predictive_coding sparse_kernels synaptic_delays thalamus true_autoscaler hardware_autoscaler_v2 m11_m12_integration multi_snn_manager'.split()
def inventory():
    out={}
    for name in names:
        p=root/(name+'.py'); b=p.read_bytes(); a=ast.parse(b)
        out[p.name]={'sha256':hashlib.sha256(b).hexdigest(),'bytes':len(b),'syntax':'PASS'}
    return out
before=inventory()
np.random.seed(42); torch.manual_seed(42); torch.set_num_threads(1)
# Only reviewed definitions; no original module imports or __main__ execution.
def load(name,selected=None,**extra):
    p=root/(name+'.py'); a=ast.parse(p.read_bytes())
    ns=dict(np=np,torch=torch,nn=nn,F=F,Dict=Dict,List=List,Any=Any,Optional=Optional,Tuple=Tuple,dataclass=dataclass,Enum=Enum,time=time,Path=pathlib.Path,**extra)
    nodes=[n for n in a.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and (selected is None or n.name in selected)]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),ns)
    return ns
r={}
def spectral(s):
    q=np.asarray(s,dtype=float)**2; p=len(q); re=q.sum()**2/(q@q); aw=q.mean()/q.max(); sc=q.sum()/q.max(); qr=.4*(1-re/p)+.3*math.log(1+10*aw)/math.log(100)+.3*min(sc/50,1)
    return dict(r_eff=float(re),r_eff_norm=float(re/p),A_w=float(aw),SC=float(sc),QR=float(qr))
a_star=(3/(.4*math.log(100))-1)/10
bound=.7-.4*a_star+.3*math.log(1+10*a_star)/math.log(100)
r['spectral']={'bound_QR':bound,'A_w_at_bound':a_star,'rank1_p1000':spectral([1]+[0]*999),'flat_p1000':spectral([1]*1000),'rank63_p1000':spectral([1]*63+[0]*937),'full_rank_unequal_p2':spectral([1,.01])}
assert bound<.8 and r['spectral']['rank63_p1000']['QR']<=bound+1e-12
# TIN sensitivity to arbitrary feature units; logits of abs coefficient vectors.
def softmax(x):
    x=np.array(x); e=np.exp(x-x.max()); return (e/e.sum()).tolist()
r['TIN_rescale']={'original':softmax([1,1,1]),'after_units_change':softmax([100,1,1])}
r['K_degree_density']={'N':100,'degree':10,'density':10/99,'degree_K':1.0,'density_sqrtN':10/99*10}
# RhoNorm and non-normal transient amplification.
W=np.array([[.9,100],[0,.9]]); rho=max(abs(np.linalg.eigvals(W)))
r['RhoNorm']={'rho':float(rho),'operator_norm_2':float(np.linalg.norm(W,2)),'rho_after_scale':float(max(abs(np.linalg.eigvals(W*(.95/rho)))))}
# Topology class needs its absent config only. Use explicit fixture, not original config.
cfg=types.SimpleNamespace(k_neighbors=4,p_rewire=0.,p_connection=.25,m_edges=2,n_modules=2,p_intra=.3,p_inter=.05)
ns=load('topology_generator',['TopologyGenerator'],TopologyConfig=lambda:cfg); g=ns['TopologyGenerator'](cfg)
sw=g.generate_small_world(64,k=4,p=0); rd=g.generate_random(64,p=0); ring=g.generate_ring(64,k=4)
np.random.seed(42); disconnected=np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]],float)
r['topology']={'small_world_k4_out_degree':float(sw.sum(axis=1).mean()),'ring_k4_degree':float(ring.sum(axis=1).mean()),'random_requested_p0_nonzero_edges':int(rd.sum()),'disconnected_path_length_reported':float(g._compute_path_length(disconnected,1000)),'disconnected_reachable_pair_fraction':1/3}
assert r['topology']['small_world_k4_out_degree']==2 and rd.sum()>0
# Predictive hierarchy: no comparable feature is not zero error.
n=load('predictive_coding',['HierarchyLevel','PCConfig','PredictiveCodingHierarchy']); h=n['PredictiveCodingHierarchy'](); L=n['HierarchyLevel']; h.register_level(L.MID,{'x':1.}); e=h.bottom_up({'y':42.},L.LOW); a=h.bottom_up({'x':2.},L.LOW)['magnitude'];
for i in range(99): h.bottom_up({'x':2.},L.LOW)
b=h.bottom_up({'x':2.},L.LOW)['magnitude']
try: h.integrate_prediction_error({'x':1},{'content':None}); none_err=None
except Exception as x: none_err=type(x).__name__
r['predictive']={'unmatched_features_error':e,'initial_error':a,'error_after_100_updates':b,'prediction_weight':h.config.prediction_weight,'error_weight':h.config.error_weight,'null_content_exception':none_err};assert e['magnitude']==0 and not e['details'] and b>a
# Thalamus: threshold ignored, missing feature denominator, stale signal and no actual output.
n=load('thalamus',['ThalamusConfig','ThalamusHub']); t=n['ThalamusHub'](n['ThalamusConfig'](threshold=.99,gain=2.))
t.receive('a',{'x':10.},.1);t.receive('b',{'y':4.,'label':'test'},.1)
z=t.broadcast();z2=t.broadcast()
r['thalamus']={'winner_below_threshold':z['winner'],'active':z['active'],'integrated_x':z['integrated']['content']['x'],'label':z['integrated']['content']['label'],'b_strength_after_two_broadcasts':t.inputs['b']['strength'],'relay_data':t.relay('a','b',{'x':10})['data'],'output_buffer':t.outputs};assert z['active'] and z['integrated']['content']['x']==5
# Valid delay case; negative delay silently accesses an old slot.
n=load('synaptic_delays',['SynapticDelayBuffer']); C=n['SynapticDelayBuffer']; w=torch.eye(1)
def impulse(d):
    x=C(1,max_delay_steps=3,device='cpu',delay_steps=d)
    return [float(x.step(torch.tensor([float(i==0)]),w).item()) for i in range(5)]
r['delay']={'delay0':impulse(0),'delay2':impulse(2),'negative_delay':impulse(-1),'oversized_delay':impulse(10)};assert r['delay']['delay2']==[0,0,1,0,0]
# Sparse conversion actually prunes weights; compare to both dense baselines.
n=load('sparse_kernels',['SparseKernelConfig','SparseKernel']); k=n['SparseKernel'](n['SparseKernelConfig']('cpu')); Wt=torch.tensor([[.04,.06],[.01,-.1]]);x=torch.ones(2); dense=k.matmul(Wt,x,False); sparse=k.matmul(Wt,x,True); pruned=(Wt*(Wt.abs()>.05))@x
r['sparse']={'dense':dense.tolist(),'sparse':sparse.tolist(),'dense_pruned':pruned.tolist(),'max_abs_difference':float((dense-sparse).abs().max()),'max_abs_difference_same_weights':float((pruned-sparse).abs().max())};assert not torch.allclose(dense,sparse) and torch.allclose(pruned,sparse)
# Hybrid controller: emergency skipped during cooldown; no model mutation in controller.
n=load('hybrid_autoscaler',['AutoscalerMode','AutoscalerConfig','HybridAutoscaler']); h=n['HybridAutoscaler']();h.record_latency(150);n1=h.adjust_neurons(step=1);em1=h.emergency_override;n2=h.adjust_neurons(step=50)
r['hybrid']={'N_after_emergency_during_cooldown':n1,'emergency_flag_during_cooldown':em1,'N_after_cooldown':n2};assert n1==256 and em1 is False and n2==128
# Capacity model exact under its declared narrow assumptions; NPU excluded from planner.
n=load('hardware_autoscaler_v2',['HardwareDetector','_bytes_per_neuron']);D=n['HardwareDetector'];d=D.__new__(D);d.devices={'cpu':{'memory_gb':0.},'cuda':[],'npu':{'available':True,'memory_gb':4.}};p=d.get_optimal_distribution(2,256)
bpn=n['_bytes_per_neuron'](4096)
r['hardware']={'N4096_bytes_per_neuron':bpn,'N4096_model_MiB':4096*bpn/2**20,'20_models_MiB':20*4096*bpn/2**20,'old_100B_estimate_ratio':bpn/100,'NPU_fixture_placed':p['placed_snn']};assert p['placed_snn']==0
n=load('true_autoscaler',['TrueAutoScaler']);r['true_autoscaler']={'N4096_bytes_per_neuron':n['TrueAutoScaler']._bytes_per_neuron(4096),'status_uses_100B': ' / 100)' in (root/'true_autoscaler.py').read_text()}
# Manager stub: no source of real SNN engines supplied. Verify routing and voting only.
class Dummy:
    def __init__(self,n):self.n=n
    def step(self,x): return torch.ones(self.n)
n=load('multi_snn_manager',['MultiSNNManager'],create_unified_snn=lambda name,num,device:Dummy(num)); m=n['MultiSNNManager']('cpu');m.add_snn('LIF',4);m.add_snn('Izhikevich',8);o=m.route_input(torch.ones(4));vote=m.combine_outputs(o,'vote').tolist();tie=m.combine_outputs({'a':{'spikes':4},'b':{'spikes':4}},'vote').tolist()
r['manager']={'declared_engine_count':len(m.available_snn),'size_biased_vote':vote,'identical_counts_vote':tie,'same_activity_fraction':[o[k]['fr'] for k in o]};assert vote==[0.,1.] and tie==[0.,0.]
# TTFS: verify time code exists before pooling, then is erased; fixed seed random model.
n=load('spiking_llm_ttfs',['SpikingLLMConfig','TTFSEncoder','SpikingLinearAttention','SpikingMLP','SpikingLLMLayer','SpikingLLM']);c=n['SpikingLLMConfig'](vocab_size=16,embed_dim=8,num_layers=2,num_heads=2,seq_len=4,T=8,device='cpu');model=n['SpikingLLM'](c).eval();a=torch.tensor([[1,2,3,4]]);b=torch.tensor([[5,6,7,8]])
with torch.no_grad():
    ea=model.ttfs_encoder(a);eb=model.ttfs_encoder(b);oa=model(a);ob=model(b);om=model(a,torch.zeros_like(a))
r['TTFS']={'different_event_timing':bool(not torch.equal(ea,eb)),'identical_rate_encoding':bool(torch.equal(ea.sum(2),eb.sum(2))),'max_logits_difference_different_tokens':float((oa['logits']-ob['logits']).abs().max()),'max_logits_difference_mask':float((oa['logits']-om['logits']).abs().max()),'final_values_nonbinary':bool(((oa['spikes']!=0)&(oa['spikes']!=1)).any()),'reported_sparsity':oa['metrics']['sparsity']};assert r['TTFS']['different_event_timing'] and r['TTFS']['identical_rate_encoding'] and r['TTFS']['max_logits_difference_different_tokens']==0
# No actual LLM or NPU initialized. Test theoretical formula only.
n=load('dale_fastflow_runner',['DaleFastFlowRunner']);d=n['DaleFastFlowRunner'].__new__(n['DaleFastFlowRunner']);d.dale_ratio=.2;d.g_I=4.5;r['dale_theory']=d.get_theoretical_metrics();assert r['dale_theory']['delta_beta']==.402 and r['dale_theory']['beta']==2.23
assert before==inventory()
out={'environment':{'torch':torch.__version__,'numpy':np.__version__,'cuda_available':torch.cuda.is_available(),'seed':42,'threads':1},'sources':before,'checks':r,'originals_unchanged':True}
print(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False))
