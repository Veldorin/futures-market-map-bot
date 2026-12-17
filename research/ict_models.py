"""@franklin.trading entry models (2026-12-01), PRE-REGISTERED, MES+MNQ 1m RTH, 2022-24. Key level = previous RTH high / low. LONG (mirror SHORT): price trades below PDL (sweep) before 14:00; swing low = running low;
MSS = first 1m close above the max high of the 10 bars before the sweep bar, within 60 min of the sweep. FVG model: newest bullish 3-bar gap (low[i] > high[i-2]) between the swing low and the MSS bar; limit at its top (low[i]), valid 30 min.
OTE model: limit at 66% retracement of swing low -> highest high up to the MSS bar, valid 30 min. Stop = swing low - 1 tick. Target 2R, else 15:55. AMD model = 60-min range (09:30-10:30) instead of PDH/PDL, entry at the MSS close.
One trade per side and day. Costs 1.8/3 ticks, limit fills need a trade THROUGH the price (1 tick). Gate t>=3."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np
SC=P.DATA_DIR
def go(o,h,l,c,lv,start,model,cost):
    n=len(c); k=next((k for k in range(start,270) if l[k]<lv),None)
    if k is None or k<10: return None
    ref=h[k-10:k].max(); m=next((j for j in range(k,min(k+60,n)) if c[j]>ref),None)
    if m is None: return None
    lo=l[k:m+1].min(); p=k+int(l[k:m+1].argmin()); st=lo-1
    if model=="AMD":
        e=o[m+1] if m+1<n else None; f=m+1
        if e is None: return None
    else:
        if model=="FVG":
            z=[i for i in range(p+2,m+1) if l[i]>h[i-2]]
            if not z: return None
            lim=l[z[-1]]
        else: hi=h[p:m+1].max(); lim=round(hi-0.66*(hi-lo))
        f=next((j for j in range(m+1,min(m+31,n)) if l[j]<=lim-1),None)
        if f is None: return None
        e=min(lim,o[f])
    r=e-st
    if r<4: return None
    for j in range(f,385):
        if l[j]<=st: return -1-cost/r
        if h[j]>=e+2*r and j>f: return 2-cost/r
    return (c[384]-e)/r-cost/r
for inst,C in(("MES",1.8),("MNQ",3.0)):
    A=pickle.load(open(SC+rf"\bars1m_{inst}.pkl","rb")); prev=None; R={x:[] for x in("FVG","OTE","AMD")}; Y={}
    for D in sorted(A):
        a=A[D]
        if len(a["c"])<390: prev=None; continue
        o,h,l,c=(np.asarray(a[x],float)[:390] for x in("o","h","l","c")); s=str(D)[:10]
        if prev is not None and "2022-06-01"<=s<"2025-01-01":
            for side in(1,-1):
                q=(o,h,l,c) if side>0 else (-o,-l,-h,-c); PD=prev[1] if side>0 else -prev[0]
                for m in R:
                    lv,s0=(q[2][:60].min(),60) if m=="AMD" else (PD,0)
                    if m!="AMD" and q[0][0]<lv: continue
                    x=go(*q,lv,max(s0,10),m,C)
                    if x is not None: R[m].append(x); Y.setdefault((m,s[:4]),[]).append(x)
        prev=(h.max(),l.min())
    for m,v in R.items(): v=np.array(v); print(inst,m,"n",len(v),"R",round(v.mean(),3),"t",round(v.mean()/(v.std(ddof=1)/len(v)**.5),2),"nyero %",round(100*(v>0).mean()),{k[1]:round(float(np.mean(y)),2) for k,y in Y.items() if k[0]==m})
