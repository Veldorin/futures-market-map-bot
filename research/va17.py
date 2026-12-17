"""17 VA sizing check (live: open inside yesterday's RTH value area -> 0.5x, outside -> 1x; 2x disabled). For every 17 trade of the validated runs
(2019-22, 2022-24, 2025-26) mark in/out. VA approximated from 1m bars (volume at the bar's typical price, 70 %), NOT the tick profile used live."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np,pandas as pd,glob
SC=P.DATA_DIR
B={pd.Timestamp(str(k)[:10]):v for k,v in pickle.load(open(SC+r"\bars1m_MES.pkl","rb")).items() if len(v["c"])>=390}; B.update({pd.Timestamp(str(k)):v for k,v in pickle.load(open("bars1m_MES_old.pkl","rb")).items()})
days=sorted(B); va={}; prev=None
for D in days:
    a=B[D]; h,l,c,v,o=(np.asarray(a[x],float)[:390] for x in "hlcvo")
    if prev is not None:
        lo_,hi_=prev; va[pd.Timestamp(D)]=(lo_<=o[0]<=hi_)
    tp=np.round((h+l+c)/3).astype(int); prof=pd.Series(v).groupby(tp).sum().sort_index(); p=prof.idxmax(); idx=list(prof.index); i=j=idx.index(p); tot=prof.iloc[i]
    while tot<.7*prof.sum():
        up=prof.iloc[j+1] if j+1<len(prof) else -1; dn=prof.iloc[i-1] if i>0 else -1
        if up>=dn: j+=1; tot+=up
        else: i-=1; tot+=dn
    prev=(prof.index[i],prof.index[j])
X=pd.concat([pd.read_pickle("indep_old_all.pkl")]+[pd.read_pickle(f) for f in sorted(glob.glob("vi[1-4].pkl"))+sorted(glob.glob("y[1-4].pkl"))]); X=X[X.s=="17"].copy(); X["date"]=pd.to_datetime(X.date)
X["inside"]=X.date.map(va); X=X.dropna(subset=["inside"]); X["inside"]=X.inside.astype(bool)
t=lambda v:v.mean()/(v.std(ddof=1)/len(v)**.5) if len(v)>2 else float("nan")
for era,lo,hi in (("2019-22","2019","2022-06-01"),("2022-24","2022-06-01","2025-01-01"),("2025-26","2025-01-01","2027")):
    Y=X[(X.date>=lo)&(X.date<hi)]; a=Y[Y.inside].R; b=Y[~Y.inside].R
    eq=Y.R.mean(); half=(np.where(Y.inside,.5,1)*Y.R).sum()/np.where(Y.inside,.5,1).sum()
    print(f"{era}: VA-n belul nyitas n {len(a)} R {a.mean():+.3f} (t {t(a):+.2f}) | kivul n {len(b)} R {b.mean():+.3f} (t {t(b):+.2f}) | kulonbseg kivul-belul {b.mean()-a.mean():+.3f}")
    print(f"     osszes R egyforma merettel {Y.R.sum():+.1f} | belul fel merettel {(np.where(Y.inside,.5,1)*Y.R).sum():+.1f} | belul 0 (nem kot) {b.sum():+.1f}")
