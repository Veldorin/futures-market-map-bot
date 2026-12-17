"""@hm.tradess ICT summary, PRE-REGISTERED 2026-12-02, 2022-06..2024, RTH 1m bars. A) SMT: day close-based 20-day high made by MNQ but not MES (bearish SMT) or MES not MNQ (bullish-side mirror for lows);
signal at close, trade the NEXT day MES 09:30-10:30 in the expected direction (bearish -> short). B) premium/discount: 09:30 open vs midpoint of the previous 20 days' range (high-low of daily RTH): above -> SHORT, below -> LONG, 09:30 open to 10:30 close.
Also B under A's daily direction filter. Cost 1.8 ticks per trade, result in MES points and t. Gate t>=3."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np,pandas as pd
SC=P.DATA_DIR
E=pickle.load(open(SC+r"\bars1m_MES.pkl","rb")); Q=pickle.load(open(SC+r"\bars1m_MNQ.pkl","rb"))
rows=[]
for D in sorted(E):
    if D not in Q or len(E[D]["c"])<390 or len(Q[D]["c"])<390: continue
    e={k:np.asarray(E[D][k],float) for k in"ohlc"}; q={k:np.asarray(Q[D][k],float) for k in"ohlc"}
    rows.append(dict(D=pd.Timestamp(D),eh=e["h"].max(),el=e["l"].min(),qh=q["h"].max(),ql=q["l"].min(),o=e["o"][0],c60=e["c"][59],cl=e["c"][389]))
X=pd.DataFrame(rows).set_index("D"); X=X[X.index>="2022-01-01"]
for a,b in(("eh","qh"),):pass
X["eNH"]=X.eh>=X.eh.shift(1).rolling(20).max(); X["qNH"]=X.qh>=X.qh.shift(1).rolling(20).max(); X["eNL"]=X.el<=X.el.shift(1).rolling(20).min(); X["qNL"]=X.ql<=X.ql.shift(1).rolling(20).min()
X["smt"]=np.where(X.qNH&~X.eNH,-1,np.where(X.eNH&~X.qNH,-1,np.where(X.qNL&~X.eNL,1,np.where(X.eNL&~X.qNL,1,0))))
X["smt_next"]=X.smt.shift(1).fillna(0); X["r1h"]=(X.c60-X.o)/0.25; X["rday"]=(X.cl-X.o)/0.25
mid=((X.eh.shift(1).rolling(20).max()+X.el.shift(1).rolling(20).min())/2); X["pd"]=np.where(X.o>mid,-1,1)
Y=X[(X.index>="2022-06-01")&(X.index<"2025-01-01")]; t=lambda v:v.mean()/(v.std(ddof=1)/len(v)**.5)
def rep(n,d,col):
    v=(d*Y[col]-1.8)[d!=0]; print(f"{n:42s} n {len(v):4d} atlag {v.mean():+.2f} tick t {t(v):+.2f} | evek",{y:round(g.mean(),1) for y,g in v.groupby(v.index.year)})
rep("A SMT -> kovetkezo nap 9:30-10:30",Y.smt_next,"r1h"); rep("A SMT -> kovetkezo nap egesz nap",Y.smt_next,"rday")
rep("B premium/discount 9:30-10:30",Y.pd,"r1h"); rep("B csak ha SMT iranyaval egyezik",np.where(Y.pd==Y.smt_next,Y.pd,0),"r1h")
rep("kontroll: mindig long 9:30-10:30",pd.Series(1,index=Y.index),"r1h")
