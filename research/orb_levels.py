"""orb_levels.py - 2026-11-30: is it right that only the FIRST retest counts (bad delta -> no trade all day)? Could the OR high/low be
levels that stay usable and trigger whenever the delta is right? PRE-REGISTERED, MES, OR15, stop = other OR side, 4R, X4, entry <= 12:30 ET, CPI/NFP out,
1.8 ticks cost, 1m bars. V0 live (first rejection candle; bad delta -> day over). V0n: same but NO delta filter. V1: bad delta -> wait for the next
rejection candle. V2: V1 + re-entry after a closed trade, max 3/day. V3: both sides as levels (a side becomes active when a 5m close has been
beyond it), any rejection candle with good delta, one position at a time, max 3/day. V4: V3 + no 5m breakout needed. V5 fade: candle
trades through the edge and closes back INSIDE with delta inward; stop = OR width beyond the entry's outer side is too wide, so stop = candle extreme
1 tick beyond (min 8t), target = other OR side, exit 15:55, max 3/day.
GATE: the EXTRA trades (vs V0) must have mean > 0 with t >= 3 on 2022-24; only then is 2025-26 opened. NOTE 2022-24 only is printed."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle, math, numpy as np, pandas as pd
SC=P.DATA_DIR
A=pickle.load(open(SC+r"\bars1m_MES.pkl","rb")); END=384; C=1.8; CUT=180
nw=pd.read_csv(P.join(P.BOT_DIR, "news_calendar.csv"),encoding="utf-8-sig"); NEWS=set(nw[nw.event.isin(["CPI","NFP"])].date.astype(str)); print("CPI/NFP days 2022-24:",sum("2022-06"<=x<"2025" for x in NEWS))
def sim(h,l,c,i,d,e,st,tg,x4):
    r=abs(e-st)
    for j in range(i,END+1):
        if (l[j]<=st) if d>0 else (h[j]>=st): return -1-C/r,j
        if (h[j]>=tg) if d>0 else (l[j]<=tg): return abs(tg-e)/r-C/r,j
        if x4 and j==i+14 and d*(c[j]-e)<0: return d*(c[j]-e)/r-C/r,j
    return d*(c[END]-e)/r-C/r,END
def day(a,V):
    o,h,l,c,dl=(np.asarray(a[x],float) for x in("o","h","l","c","d")); H,L=h[:15].max(),l[:15].min(); out=[]
    br=[(j*5+5,1 if c[j*5+4]>H else -1) for j in range(3,76) if c[j*5+4]>H or c[j*5+4]<L]
    if V in("V0","V0n","V1","V2"):
        if not br: return out
        i,d=br[0]; e_,o_=(H,L) if d>0 else (L,H); touched=False; n=0
        while i<END:
            if (l[i]<=o_) if d>0 else (h[i]>=o_): return out
            t=(l[i]<=e_) if d>0 else (h[i]>=e_)
            if t and d*(c[i]-e_)>0:
                good=d*dl[i]>0 or V=="V0n"
                if not good and V=="V0": return out
                if good:
                    if i+1>CUT or i+1>=END: return out
                    en=o[i+1]
                    if abs(en-o_)<8 or d*(en-o_)<=0: return out
                    R,x=sim(h,l,c,i+1,d,en,o_,en+4*d*abs(en-o_),True); out.append((i+1,d,R)); n+=1
                    if V!="V2" or n>=3: return out
                    i=x
            i+=1
        return out
    i=15; n=0
    while i<min(CUT,END-1) and n<3:
        hit=None
        for d,e_,o_ in((1,H,L),(-1,L,H)):
            t=(l[i]<=e_<=h[i])
            if V=="V5":
                if t and -d*(c[i]-e_)>0 and -d*dl[i]>0: hit=(-d,o_,h[i]+1 if d>0 else l[i]-1)
            else:
                act=V=="V4" or any(k<=i and dd==d for k,dd in br)
                if act and t and d*(c[i]-e_)>0 and d*dl[i]>0: hit=(d,None,o_)
        if hit:
            d,tg,st=hit; en=o[i+1]; r=d*(en-st)
            if r>=8 and (tg is None or d*(tg-en)>0):
                R,x=sim(h,l,c,i+1,d,en,st,en+4*d*r if tg is None else tg,V!="V5"); out.append((i+1,d,R)); n+=1; i=x
        i+=1
    return out
rows=[]
for D in sorted(A):
    s=str(D)[:10]
    if not("2022-06-01"<=s<"2025-01-01") or len(A[D]["c"])<390 or s in NEWS: continue
    base={(i,d) for i,d,_ in day(A[D],"V0")}
    for V in("V0","V0n","V1","V2","V3","V4","V5"):
        for i,d,R in day(A[D],V): rows.append((V,s,i,d,R,(i,d) not in base))
X=pd.DataFrame(rows,columns="V s i d R extra".split()); t=lambda x:x.mean()/(x.std(ddof=1)/math.sqrt(len(x))) if len(x)>2 else float("nan")
for V,g in X.groupby("V"):
    e=g[g.extra]; print(f"{V:4s} n {len(g):4d} R {g.R.mean():+.3f} t {t(g.R):+.2f} sum {g.R.sum():+.1f} | EXTRA n {len(e):4d} R {e.R.mean():+.3f} t {t(e.R):+.2f} sum {e.R.sum():+.1f} | yrs {g.groupby(g.s.str[:4]).R.sum().round(1).to_dict()}")
