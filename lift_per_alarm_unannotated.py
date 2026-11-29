# Accuracy lift per alarm (Lukats et al. 2024) on the 9 unannotated benchmark streams.
import json,sys,collections
import numpy as np
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics.lift_per_drift import lift_per_drift
rows=[json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experiments', 'results_benchmark', 'runs.jsonl'))]
u=[r for r in rows if r['part']=='unannotated']
D=collections.defaultdict(list)
for r in u:
    n=len(r['detections'])
    lpd=lift_per_drift(r['acc_base'],r['acc_assisted'],n)
    # self-check against the repo's formula
    assert abs(lpd-((r['acc_assisted']-r['acc_base'])/n if n else 0))<1e-12
    D[(r['variant'],r['dataset'])].append((r['acc_assisted'],n,lpd,r['acc_base'],r['seed']))
streams=['Electricity','InsectsIncrementalBalanced','Luxembourg','NOAAWeather','OutdoorObjects','Ozone','PokerHand','Powersupply','RialtoBridgeTimelapse']
ds=sorted({k[1] for k in D}); print(ds)
variants=sorted({k[0] for k in D})
for v in variants:
    acc=[100*np.mean([x[0] for x in D[(v,s)]]) for s in streams]
    lpd=[100*np.mean([x[2] for x in D[(v,s)]]) for s in streams]
    al=sum(np.mean([x[1] for x in D[(v,s)]]) for s in streams)
    print(f"{v:40s} acc " + " ".join(f"{a:5.1f}" for a in acc)+f" | {np.mean(acc):5.1f} al {al:7.1f}")
    print(f"{'':40s} lpd " + " ".join(f"{a:6.2f}" for a in lpd)+f" | {np.mean(lpd):6.3f}")
# base accuracy identical across variants/seeds?
for s in streams:
    b={round(x[3],6) for v in variants for x in D[(v,s)]}
    print(s, b)
print("---- table rows (percentage points per alarm) ----")
ORDER=[('EADD','EADD (fixed, history null, stride 10)'),('D3-LightGBM','D3-LightGBM (500/200, every 50)'),('D3','D3 (500/200, every 50)'),('BNDM','BNDM'),('CSDDM','CSDDM'),('IBDD','IBDD'),('OCDD','OCDD'),('SPLL','SPLL'),('UDetect','UDetect')]
M={}
for name,v in ORDER:
    lp=[100*np.mean([x[2] for x in D[(v,s)]]) for s in streams]
    al=sum(np.mean([x[1] for x in D[(v,s)]]) for s in streams)
    M[name]=lp+[np.mean(lp)]
    print(name, [f"{a:.4f}" for a in lp], f"mean {np.mean(lp):.4f}", f"alarms {al:.1f}", "per-stream alarms", [round(np.mean([x[1] for x in D[(v,s)]]),1) for s in streams])
cols=list(zip(*M.values()))
for j,c in enumerate(cols):
    r=[round(x,2) for x in c]; best=max(r); who=[n for n,x in zip(M,r) if x==best]
    print((streams+['Mean'])[j], best, who)
