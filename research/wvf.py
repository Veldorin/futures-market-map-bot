"""@data.trader7 Williams VIX Fix + stochastic, PRE-REGISTERED 2026-12-01, 2022-24, MES/MNQ, RTH bars 5m and 15m (the video says 4h/daily; a day-only account cannot hold those), indicators run across RTH days, default settings:
WVF pd 22, BB 20 x2, lookback 50, 0.85; green = WVF >= upper band or >= 0.85 x highest(50). Stoch %K 14 (smooth 1), %D 3, oversold 20. Setup: a green bar within the last 10 bars, %K below 20 within the last 5 bars, then %K closes above %D.
LONG at the next open (09:45-15:00), stop = lowest low of the last 10 bars - 2 ticks, target 2R, else 15:55; one position. Variant DAILY-ish check: 'no stochastic' (green bar only). Control: same bars, random entry times. Gate t>=3. Costs 1.8/3 ticks."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np,pandas as pd
SC=P.DATA_DIR
for inst,C in(("MES",1.8),("MNQ",3.0)):
    A=pickle.load(open(SC+rf"\bars1m_{inst}.pkl","rb"))
    for tf in(5,15):
        B=[]
        for D in sorted(A):
            a=A[D]
            if len(a["c"])<390: continue
            o,h,l,c=(np.asarray(a[x],float)[:390].reshape(-1,tf) for x in("o","h","l","c"))
            for i in range(len(o)): B.append((str(D)[:10],i,o[i,0],h[i].max(),l[i].min(),c[i,-1]))
        X=pd.DataFrame(B,columns="s i o h l c".split()); hc=X.c.rolling(22).max(); w=(hc-X.l)/hc*100; g=(w>=w.rolling(20).mean()+2*w.rolling(20).std(ddof=0))|(w>=.85*w.rolling(50).max())
        k=100*(X.c-X.l.rolling(14).min())/(X.h.rolling(14).max()-X.l.rolling(14).min()); dd=k.rolling(3).mean(); sg=g.rolling(10).max().fillna(0)>0; os_=(k<20).rolling(5).max().fillna(0)>0; up=(k>dd)&(k.shift()<=dd.shift())
        S={"WVF+stoch":(sg&os_&up).to_numpy(),"csak WVF":(g&~g.shift(fill_value=False)).to_numpy()}; n=len(X); o,h,l,c=(X[x].to_numpy() for x in"ohlc"); idx=X.i.to_numpy(); s=X.s.to_numpy(); last=390//tf-1; ll=X.l.rolling(10).min().to_numpy()
        for nm,q in S.items():
            R=[];Y={}; j=100
            while j<n-1:
                if q[j] and "2022-06-01"<=s[j]<"2025-01-01" and 15//tf<=idx[j]+1 and (idx[j]+1)*tf<=330 and idx[j+1]==idx[j]+1:
                    e=o[j+1]; st=ll[j]-2; r=e-st
                    if r>=4:
                        x=None; m=j+1
                        while True:
                            if l[m]<=st: x=-1-C/r; break
                            if h[m]>=e+2*r: x=2-C/r; break
                            if idx[m]==last: x=(c[m]-e)/r-C/r; break
                            m+=1
                        R.append(x); Y.setdefault(s[j][:4],[]).append(x); j=m
                j+=1
            R=np.array(R); print(inst,f"{tf}m",nm,"n",len(R),"R",round(R.mean(),3),"t",round(R.mean()/(R.std(ddof=1)/len(R)**.5),2),"nyero %",round(100*(R>0).mean()),{y:round(float(np.mean(v)),2) for y,v in Y.items()})
