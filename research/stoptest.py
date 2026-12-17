"""@thequantbuilder stop test on OUR strategies (2022-24): live exit vs NO STOP (R in units of the original risk) vs BE after +1R. Same entries. Williams MES/MNQ (stop = open, exit 15:55) and ORB MES (4R, X4)."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np
SC=P.DATA_DIR
import pandas as pd
nw=pd.read_csv(P.join(P.BOT_DIR, "news_calendar.csv"),encoding="utf-8-sig"); NW=set(nw[nw.event.isin(["CPI","NFP"])].date.astype(str))
def ex(h,l,c,j0,d,e,st,tm,x4,mode,C):
    r=abs(e-st); sp=st; mx=0
    for k in range(j0,385):
        if mode!="NOSTOP" and ((l[k]<=sp) if d>0 else (h[k]>=sp)): return d*(sp-e)/r-C/r
        if tm and ((h[k]>=e+d*tm*r) if d>0 else (l[k]<=e+d*tm*r)): return tm-C/r
        if x4 and k==j0+14 and d*(c[k]-e)<0: return d*(c[k]-e)/r-C/r
        if mode=="BE1" and d*((h[k] if d>0 else l[k])-e)>=r: sp=e
    return d*(c[384]-e)/r-C/r
for nm_,inst,C in(("ORB","MES",1.8),("Williams","MES",1.8),("Williams","MNQ",3.0)):
    A=pickle.load(open(SC+rf"\bars1m_{inst}.pkl","rb")); prev=None; R={m:[] for m in("LIVE","NOSTOP","BE1")}
    for D in sorted(A):
        a=A[D]
        if len(a["c"])<390: prev=None; continue
        o,h,l,c,dl=(np.asarray(a[x],float) for x in("o","h","l","c","d")); s=str(D)[:10]; en=None
        if "2022-06-01"<=s<"2025-01-01":
            if nm_=="ORB":
                H,L=h[:15].max(),l[:15].min(); br=[(j*5+5,1 if c[j*5+4]>H else -1) for j in range(3,76) if c[j*5+4]>H or c[j*5+4]<L]
                if br and s not in NW:
                    i,d=br[0]; e_,o_=(H,L) if d>0 else (L,H)
                    for k in range(i,384):
                        if (l[k]<=o_) if d>0 else (h[k]>=o_): break
                        if ((l[k]<=e_) if d>0 else (h[k]>=e_)) and d*(c[k]-e_)>0:
                            if d*dl[k]>0 and k<180 and d*(o[k+1]-o_)>=8: en=(k+1,d,o[k+1],o_,4,True)
                            break
            elif prev is not None:
                up,dn=o[0]+.5*prev,o[0]-.5*prev
                for k in range(1,271):
                    if h[k]>=up or l[k]<=dn:
                        d=1 if h[k]>=up else -1; e=(max(up,o[k])+1) if d>0 else (min(dn,o[k])-1)
                        if d*(e-o[0])>=4: en=(k+1,d,e,o[0],0,False)
                        break
        if en:
            for m in R: R[m].append(ex(h,l,c,en[0],en[1],en[2],en[3],en[4],en[5],m,C))
        prev=h.max()-l.min()
    for m,v in R.items():
        v=np.array(v); cs=np.cumsum(v); dd=(np.maximum.accumulate(np.r_[0,cs])[1:]-cs).max(); print(f"{nm_} {inst} {m:7s} n {len(v)} R {v.mean():+.3f} sum {v.sum():+.1f} nyero {100*(v>0).mean():.0f}% legrosszabb {v.min():+.2f}R max dd {dd:.1f}R")
