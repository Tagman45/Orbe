# Reproduction des controles cibles, sur les originaux utilisateur seulement.
# Usage: python check.py /path/to/originals
# Ne pas executer les scripts originaux complets. Lire les definitions avant usage.
import ast, hashlib, json, math, pathlib, sys
import numpy as np
from typing import Dict,List
ROOT=pathlib.Path(sys.argv[1])
files=['consciousness_c13.py','GENESIS_META_V12_3.py','genesis_v16_autonome.py','homeostasis.py','SNN_MASTER_2026.py','49_SNN_AUTONOME_100.md','50_RESULTATS_V16_AUTONOME.md','57_PREUVES_COMPLETES_FONCTIONS.md']
def selected(path,names,namespace):
    p=ROOT/path
    tree=ast.parse(p.read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert {n.name for n in nodes}==set(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),namespace)
    return namespace
out={'files':{p:{'sha256':hashlib.sha256((ROOT/p).read_bytes()).hexdigest(),'bytes':(ROOT/p).stat().st_size} for p in files},'checks':{}}
for p in files[:5]: ast.parse((ROOT/p).read_text())
c=selected('consciousness_c13.py',['compute_tpm_fixed','jsd','compute_phi_exact'],{'np':np})
phi=c['compute_phi_exact']
constant={''.join(map(str,state)):float(phi(np.tile(state,(40,1)))) for state in [[0,0],[1,0],[0,1],[1,1]]}
assert constant['00']<1e-8 and constant['10']>.99 and constant['01']>.99
out['checks']['C13_constant_state_phi']=constant
out['checks']['C13_single_neuron_infinite']=bool(math.isinf(phi(np.zeros((40,1),dtype=int))))
p=np.zeros(4);p[1]=1;p1=np.array([0.,1.]);p2=np.array([1.,0.]);correct=np.array([p1[s&1]*p2[(s>>1)&1] for s in range(4)])
assert c['jsd'](p.copy(),correct.copy())<1e-8
out['checks']['C13_constant_state_correct_bit_order_jsd']=float(c['jsd'](p.copy(),correct.copy()))
m=selected('GENESIS_META_V12_3.py',['GenesisMetaV12'],{'np':np})['GenesisMetaV12'](N=4)
m.W[:]=0.0001;m.step(np.full(4,2.0))
out['checks']['meta_sign_flip']={'min':float(m.W.min()),'max':float(m.W.max()),'positive_to_negative':int((m.W<0).sum())}
assert (m.W<0).all()
leaks=[]
for amp in [0,1,5,10]:
    n=selected('GENESIS_META_V12_3.py',['GenesisMetaV12'],{'np':np})['GenesisMetaV12'](N=4)
    n.step(np.array([-amp,amp,-amp,amp],dtype=float));leaks.append([amp,float(n.leak)])
out['checks']['meta_leak_vs_input_amplitude']=leaks
h=selected('homeostasis.py',['HomeostaticRegulator'],{'np':np})['HomeostaticRegulator']
for rate in [0,1]:
    reg=h();reg.running_rate=rate
    out['checks'][f'homeostat_constant_rate_{rate}']=float(reg.update(np.full(8,rate),0.001))
assert out['checks']['homeostat_constant_rate_0']>1 and out['checks']['homeostat_constant_rate_1']<1
s=np.array([[1,0,0],[0,1,0],[1,0,0],[0,0,1],[0,1,0],[0,0,1]],dtype=int)
def flat_cv(a):
    isi=np.diff(np.where(a.flatten()>0)[0]);return float(isi.std()/isi.mean())
out['checks']['homeostat_flat_cv_permutation']=[flat_cv(s),flat_cv(s[:,::-1])]
assert abs(flat_cv(s)-flat_cv(s[:,::-1]))>1e-6
A=selected('genesis_v16_autonome.py',['AutoAnalysis'],{'Dict':Dict,'List':List})['AutoAnalysis']
a0=A({})._analyze_scaling();a1=A({'N':999,'d':0.001})._analyze_scaling();assert a0==a1
out['checks']['v16_scaling_constants']=a0
N=302;n=N*N;d=n/(N*(N-1));K=d*math.sqrt(N);expected=20/math.sqrt(N)
out['checks']['v16_dense_counts']={'N':N,'connections_including_diagonal':n,'d':d,'K':K,'K_expected':expected,'ratio':K/expected}
out['checks']['report57_score_possible']=[10,40]
out['checks']['master_latency_0_001_seconds']={'code_label_us':0.001*1000,'actual_us':0.001*1000000}
print(json.dumps(out,indent=2,ensure_ascii=False))
