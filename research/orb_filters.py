"""@tradex_labs 2026-12-01: volatility/volume/momentum filters on OUR live ORB MES (retest + delta, 4R, X4, <=12:30, CPI/NFP out). PRE-REGISTERED, 2022-24 only, thresholds fixed = 1.0 x own 20-day average (no tuning):
F1 relative volume of the first 15 min >= 20d avg; F2 OR width >= 20d avg OR width (volatility expansion); F3 14-day ATR >= its own 60-day avg (regime); F4 momentum: breakout 5m candle range >= 20-candle avg 5m range of the day so far.. simplified: breakout close distance beyond OR edge >= 0.10 x OR width.
Gate: keep-filter needs kept mean - dropped mean with t >= 3 (Welch), and kept > all."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np,pandas as pd
SC=P.DATA_DIR; A=pickle.load(open(SC+r"\bars1m_MES.pkl","rb")); C=1.8; END=384
nw=pd.read_csv(P.join(P.BOT_DIR, "news_calendar.csv"),encoding="utf-8-sig"); NW=set(nw[nw.event.isin(["CPI","NFP"])].date.astype(str)); hv=[];hw=[];tr=[];atr=[];rows=[];pc=None
for D in sorted(A):
    a=A[D]
    if len(a["c"])<390: continue
    o,h,l,c,v,dl=(np.asarray(a[x],float) for x in("o","h","l","c","v","d")); s=str(D)[:10]; H,L=h[:15].max(),l[:15].min(); v15=v[:15].sum(); w=H-L
    rec=None; br=[(j*5+5,1 if c[j*5+4]>H else -1,c[j*5+4]) for j in range(3,76) if c[j*5+4]>H or c[j*5+4]<L]
    if br and len(hv)>=60 and "2022-06-01"<=s<"2025-01-01" and s not in NW:
        i,d,cl=br[0]; e_,o_=(H,L) if d>0 else (L,H)
        for k in range(i,END):
            if (l[k]<=o_) if d>0 else (h[k]>=o_): break
            if ((l[k]<=e_) if d>0 else (h[k]>=e_)) and d*(c[k]-e_)>0:
                if d*dl[k]>0 and k+1<=180:
                    en=o[k+1]; r=abs(en-o_)
                    if r>=8 and d*(en-o_)>0:
                        x=d*(c[END]-en)
                        for j in range(k+1,END+1):
                            if (l[j]<=o_) if d>0 else (h[j]>=o_): x=-r; break
                            if (h[j]>=en+4*r) if d>0 else (l[j]<=en-4*r): x=4*r; break
                            if j==k+15 and d*(c[j]-en)<0: x=d*(c[j]-en); break
                        rec=(x-C)/r
                break
        if rec is not None: rows.append(dict(s=s,R=rec,F1=v15>=np.mean(hv[-20:]),F2=w>=np.mean(hw[-20:]),F3=np.mean(atr[-14:])>=np.mean(atr[-60:]),F4=abs(cl-e_)>=0.10*w))
    hv.append(v15); hw.append(w); atr.append(h.max()-l.min())
X=pd.DataFrame(rows); X["F1+F2"]=X.F1&X.F2; X["F1+F3+F4"]=X.F1&X.F3&X.F4; m=lambda x:x.mean()/(x.std(ddof=1)/len(x)**.5)
print("mind n",len(X),round(X.R.mean(),3),"t",round(m(X.R),2))
for f in("F1","F2","F3","F4","F1+F2","F1+F3+F4"):
    a,b=X[X[f]].R,X[~X[f]].R; t=(a.mean()-b.mean())/(a.var()/len(a)+b.var()/len(b))**.5
    print(f"{f:9s} megtart n {len(a)} {a.mean():+.3f} (osszes {a.sum():+.1f}) | kidob n {len(b)} {b.mean():+.3f} ({b.sum():+.1f}) | kulonbseg t {t:+.2f} | evek",{y:round(g.R.mean(),2) for y,g in X[X[f]].groupby(X.s.str[:4])})
