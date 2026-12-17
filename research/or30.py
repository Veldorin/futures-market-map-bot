"""OR30 @thequantbuilder 2026-12-01. PRE-REGISTERED (video gives no exits): MES and MNQ, OR = 09:30-10:00, first 5m close beyond it before 12:00, entry next open, stop = other OR side.
Exits A: 15:55; B: 2R else 15:55; C: 4R else 15:55. Costs 1.8 / 3 ticks. One trade a day. Gate: mean > 0 and t >= 3 on 2022-24, else the holdout stays closed. Random control: same days/times/stops, random direction (500x)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np
SC=P.DATA_DIR; rng=np.random.default_rng(1)
for inst,C in(("MES",1.8),("MNQ",3.0)):
    A=pickle.load(open(SC+rf"\bars1m_{inst}.pkl","rb")); T={x:[] for x in"ABC"}; Z=[]; yr={}
    for D in sorted(A):
        s=str(D)[:10]; a=A[D]
        if not("2022-06-01"<=s<"2025-01-01") or len(a["c"])<390: continue
        o,h,l,c=(np.asarray(a[x],float) for x in("o","h","l","c")); H,L=h[:30].max(),l[:30].min()
        j=next((j for j in range(34,150,5) if c[j]>H or c[j]<L),None)
        if j is None: continue
        d0=1 if c[j]>H else -1; e=o[j+1]; r=d0*(e-(L if d0>0 else H))
        if r<8: continue
        def sim(d,tm):
            for k in range(j+1,385):
                if (l[k]<=e-r) if d>0 else (h[k]>=e+r): return -1-C/r
                if tm and ((h[k]>=e+tm*r) if d>0 else (l[k]<=e-tm*r)): return tm-C/r
            return d*(c[384]-e)/r-C/r
        for v,tm in(("A",0),("B",2),("C",4)): x=sim(d0,tm); T[v].append(x); yr.setdefault((v,s[:4]),[]).append(x)
        Z.append((sim(1,0),sim(-1,0)))
    Z=np.array(Z); rd=[np.mean(Z[np.arange(len(Z)),rng.integers(0,2,len(Z))]) for _ in range(500)]
    for v in T: x=np.array(T[v]); print(inst,v,"n",len(x),"R",round(x.mean(),3),"t",round(x.mean()/(x.std(ddof=1)/len(x)**.5),2),"sum",round(x.sum(),1),{k[1]:round(sum(y),1) for k,y in yr.items() if k[0]==v})
    print("  random irany A-hoz: atlag",round(np.mean(rd),3),"| az elo veletlenek hanyad resze rosszabb:",round(100*np.mean(np.array(rd)<np.mean(T["A"])),0),"%")
