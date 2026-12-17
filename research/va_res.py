import _paths as P  # central, env-overridable paths (bot/paths.py)
import sys,pickle,numpy as np,pandas as pd,glob,warnings; warnings.filterwarnings("ignore"); sys.path.insert(0,P.BOT_DIR)
import market_map as mm
SC=P.DATA_DIR
B={pd.Timestamp(str(k)[:10]):v for k,v in pickle.load(open(SC+r"\bars1m_MES.pkl","rb")).items() if len(v["c"])>=390}; B.update({pd.Timestamp(str(k)):v for k,v in pickle.load(open("bars1m_MES_old.pkl","rb")).items()})
def va70(prof):
    prof=prof.sort_index(); p=prof.values.argmax(); i=j=p; tot=prof.values[p]; s=prof.values.sum(); a=prof.values
    while tot<.7*s:
        up=a[j+1] if j+1<len(a) else -1; dn=a[i-1] if i>0 else -1
        if up>=dn: j+=1; tot+=up
        else: i-=1; tot+=dn
    return prof.index[i],prof.index[j]
days=sorted(B); V={k:{} for k in ("tick","1m","5m","15m","30m")}; prev={}; cache={}
for D in days:
    a=B[D]; h,l,c,v,o=(np.asarray(a[x],float)[:390] for x in "hlcvo")
    for k,(lo,hi) in prev.items(): V[k][D]=lo<=o[0]<=hi
    prev={}
    for n,m in (("1m",1),("5m",5),("15m",15),("30m",30)):
        hh=h.reshape(-1,m).max(1); ll=l.reshape(-1,m).min(1); cc=c.reshape(-1,m)[:,-1]; vv=v.reshape(-1,m).sum(1); tp=np.round((hh+ll+cc)/3).astype(int)
        prev[n]=va70(pd.Series(vv).groupby(tp).sum())
    try:
        cn=mm.front_contract("MES",D); T=cache.setdefault(cn,mm.Ticks(cn)); w=T.window(mm.et(D,"09:30"),mm.et(D,"16:00")); prev["tick"]=va70(w.groupby("p").v.sum())
    except Exception as e: pass
X=pd.concat([pd.read_pickle("indep_old_all.pkl")]+[pd.read_pickle(f) for f in sorted(glob.glob("vi[1-4].pkl"))+sorted(glob.glob("y[1-4].pkl"))]); X=X[X.s=="17"].copy(); X["date"]=pd.to_datetime(X.date)
t=lambda v:v.mean()/(v.std(ddof=1)/len(v)**.5) if len(v)>2 else float("nan")
for k in V:
    X[k]=X.date.map(V[k])
Y=X.dropna(subset=list(V)); print("kotesek minden felbontassal",len(Y))
for k in V: print(k,"egyezes a tick-VA-val %",round(100*(Y[k].astype(bool)==Y["tick"].astype(bool)).mean(),1))
for era,lo,hi in (("2019-22","2019","2022-06-01"),("2022-24","2022-06-01","2025-01-01"),("2025-26","2025-01-01","2027")):
    Z=Y[(Y.date>=lo)&(Y.date<hi)]; line=f"{era} n {len(Z)}: "
    for k in V:
        ins=Z[k].astype(bool); line+=f"| {k}: belul {Z.R[ins].mean():+.3f} (n{ins.sum()}) kivul {Z.R[~ins].mean():+.3f} felezes hatasa {(np.where(ins,.5,1)*Z.R).sum()-Z.R.sum():+.1f}R "
    print(line)
