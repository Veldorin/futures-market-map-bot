"""regime.py - 2026-12-02 regime filter. Paper results of each strategy are known in real time (the bot runs them all on paper anyway).
Rule F(W): trade a strategy LIVE on day D only if its paper trades in the previous W calendar days have mean R > 0 (at least 5 trades), else paper.
W in 30/60/100/180 days. Measured on MES 2019-09..2024-12, all 7 strategies, era A (2019-22) and B (2022-24) separately; same harness as validated.
Also: lengths of 'good' runs = consecutive days where the trailing-60-day mean R > 0."""
import pandas as pd,numpy as np
X=pd.concat([pd.read_pickle("all_old_all.pkl"),pd.read_pickle("val_all.pkl")]); X["date"]=pd.to_datetime(X.date); X=X[X.date<"2025-01-01"].sort_values("date").reset_index(drop=True)
t=lambda v:v.mean()/(v.std(ddof=1)/len(v)**.5) if len(v)>2 else np.nan
print("JO SZAKASZOK HOSSZA (napok, amikor az elmult 60 nap atlaga > 0, egymas utan):")
for s,g in X.groupby("s"):
    days=pd.bdate_range(g.date.min(),g.date.max()); m=[]
    for D in days:
        w=g[(g.date<D)&(g.date>=D-pd.Timedelta(days=60))].R; m.append(w.mean()>0 if len(w)>=5 else np.nan)
    m=pd.Series(m,index=days).dropna(); runs=[]; cur=0
    for v in m:
        if v: cur+=1
        elif cur: runs.append(cur); cur=0
    if cur: runs.append(cur)
    print(f"  {s:9s} jo idoszakok szama {len(runs):3d}, atlag hossz {np.mean(runs):5.0f} munkanap, median {np.median(runs):4.0f}, leghosszabb {max(runs):4d}, a napok {100*m.mean():3.0f}%-a jo")
rows=[]
for W in (30,60,100,180):
    keep=[]
    for i,r in X.iterrows():
        w=X[(X.s==r.s)&(X.date<r.date)&(X.date>=r.date-pd.Timedelta(days=W))].R
        keep.append(len(w)>=5 and w.mean()>0)
    X[f"F{W}"]=keep
for era,lo,hi in (("2019-22","2019-09-01","2022-06-01"),("2022-24","2022-06-01","2025-01-01")):
    Y=X[(X.date>=lo)&(X.date<hi)]
    print(f"\n{era}: minden strategia egyutt (MES)")
    print(f"  szuro nelkul: n {len(Y)} R {Y.R.mean():+.3f} t {t(Y.R):+.2f}")
    for W in (30,60,100,180):
        a=Y[Y[f"F{W}"]].R; b=Y[~Y[f"F{W}"]].R
        print(f"  F{W}: elesben n {len(a)} R {a.mean():+.3f} t {t(a):+.2f} | kiszurt n {len(b)} R {b.mean():+.3f}")
    for s,g in Y.groupby("s"): print(f"    {s:9s} mind {g.R.mean():+.3f} | F60 elesben {g[g.F60].R.mean():+.3f} (n{g.F60.sum()}) | F100 {g[g.F100].R.mean():+.3f} (n{g.F100.sum()})")
X.to_pickle("regime.pkl")
