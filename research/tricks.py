"""@strivon4 tricks, PRE-REGISTERED 2026-12-01, 2022-24, MES+MNQ 1m RTH, one trade/side/day, target 2R else 15:55, costs 1.8/3 ticks. LONG side (SHORT mirrored):
SWEEP: after 09:35, low < previous RTH low, and within 5 min a 1m close back above it -> buy next open, stop = sweep low - 2 ticks.
TRAP: 5m close below the OR15 low (09:45-11:00), then within 30 min a 1m close back above the OR low -> buy next open, stop = low since the break - 2 ticks.
ABSORB: new session low with bar volume >= 2x the mean of the previous 30 bars, delta <= -0.2 x volume (heavy selling) and the bar closes in the upper half; next 5 bars hold the low;
then 1m close above that bar's high -> buy next open, stop = that low - 2 ticks (10:00-14:30)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np
SC=P.DATA_DIR
def tr(o,h,l,c,k,st,C):
    if k+1>=380: return None
    e=o[k+1]; r=e-st
    if r<4: return None
    for j in range(k+1,385):
        if l[j]<=st: return -1-C/r
        if h[j]>=e+2*r: return 2-C/r
    return (c[384]-e)/r-C/r
def sig(m,o,h,l,c,v,dl,PL):
    if m=="SWEEP":
        for k in range(5,300):
            if l[k]<PL and (c[k-1]>PL or k==5):
                for j in range(k,min(k+6,384)):
                    if c[j]>PL: return j,l[k:j+1].min()-2
                return None
    if m=="TRAP":
        L=l[:15].min()
        for k in range(19,90,5):
            if c[k]<L:
                for j in range(k+1,min(k+31,384)):
                    if c[j]>L: return j,l[15:j+1].min()-2
                return None
    if m=="ABSORB":
        for k in range(30,300):
            if l[k]<l[:k].min() and v[k]>=2*v[k-30:k].mean() and dl[k]<=-.2*v[k] and c[k]>=(h[k]+l[k])/2 and l[k+1:k+6].min()>=l[k]:
                for j in range(k+6,min(k+36,384)):
                    if l[j]<l[k]: break
                    if c[j]>h[k]: return j,l[k]-2
    return None
for inst,C in(("MES",1.8),("MNQ",3.0)):
    A=pickle.load(open(SC+rf"\bars1m_{inst}.pkl","rb")); p=None; R={m:[] for m in("SWEEP","TRAP","ABSORB")}; Y={}
    for D in sorted(A):
        a=A[D]
        if len(a["c"])<390: p=None; continue
        o,h,l,c,v,dl=(np.asarray(a[x],float)[:390] for x in("o","h","l","c","v","d")); s=str(D)[:10]
        if p and "2022-06-01"<=s<"2025-01-01":
            for side in(1,-1):
                q=(o,h,l,c,v,dl) if side>0 else (-o,-l,-h,-c,v,-dl); PL=p[1] if side>0 else -p[0]
                for m in R:
                    if m=="SWEEP" and q[0][0]<PL: continue
                    g=sig(m,*q,PL); x=tr(*q[:4],*g,C) if g else None
                    if x is not None: R[m].append(x); Y.setdefault((m,s[:4]),[]).append(x)
        p=(h.max(),l.min())
    for m,v in R.items(): v=np.array(v); print(inst,m,"n",len(v),"R",round(v.mean(),3),"t",round(v.mean()/(v.std(ddof=1)/len(v)**.5),2),"nyero %",round(100*(v>0).mean()),{k[1]:round(float(np.mean(y)),2) for k,y in Y.items() if k[0]==m})
