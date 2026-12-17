"""@t4fhq 369 PM model, PRE-REGISTERED 2026-12-01, 2022-24, MES/MNQ 1m. Range 13:02-14:10. Manipulation 14:10-14:52: exactly one side of the range is swept and some 1m close returns inside. LONG if the low was swept.
Phase 9 from 14:52: CISD = first 1m close above the open of the last run of consecutive down candles that made the latest low (simplified: above the highest open of the latest run of down closes); must come by 15:40. Entry next open, stop = sweep low - 2 ticks,
exit A: opposite range side or 15:55; B: 2R or 15:55; C: 15:55. Also D: no confirmation, entry 14:52 open. Costs 1.8/3 ticks. Gate t>=3. Random control: random direction."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np
SC=P.DATA_DIR; a0,a1,a2=212,280,322
for inst,C in(("MES",1.8),("MNQ",3.0)):
    A=pickle.load(open(SC+rf"\bars1m_{inst}.pkl","rb")); R={k:[] for k in"ABCD"}; Y={}; nd=0
    for D in sorted(A):
        s=str(D)[:10]; a=A[D]
        if len(a["c"])<390 or not("2022-06-01"<=s<"2025-01-01"): continue
        nd+=1
        for side in(1,-1):
            o,h,l,c=(np.asarray(a[x],float)[:390] for x in("o","h","l","c"))
            if side<0: o,h,l,c=-o,-l,-h,-c
            H,L=h[a0:a1].max(),l[a0:a1].min(); m=slice(a1,a2)
            if not(l[m].min()<L and h[m].max()<=H and c[m][l[m].argmin():].max()>L): continue
            st=l[m].min()-2
            def out(k,tgt):
                e=o[k]; r=e-st
                if r<4 or(tgt and tgt<=e): return None
                for j in range(k,385):
                    if l[j]<=st: return -1-C/r
                    if tgt and h[j]>=tgt: return (tgt-e)/r-C/r
                return (c[384]-e)/r-C/r
            x=out(a2,None)
            if x is not None: R["D"].append(x)
            lvl=None; run=None; k=None
            for j in range(a2-10,371):
                if c[j]<o[j]: run=max(run,o[j]) if run is not None else o[j]
                elif run is not None: lvl,run=run,None
                if j>=a2 and lvl is not None and c[j]>lvl: k=j+1; break
            if k is None: continue
            e=o[k]
            for v,t in(("A",H),("B",e+2*(e-st)),("C",None)):
                x=out(k,t)
                if x is not None: R[v].append(x); Y.setdefault((v,s[:4]),[]).append(x)
    print(inst,"napok",nd)
    for v,x in R.items(): x=np.array(x); print(" ",v,"n",len(x),"R",round(x.mean(),3),"t",round(x.mean()/(x.std(ddof=1)/len(x)**.5),2),"nyero %",round(100*(x>0).mean()),{k[1]:round(float(np.mean(y)),2) for k,y in Y.items() if k[0]==v})
