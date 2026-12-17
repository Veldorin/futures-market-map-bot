"""effect of entering the ORB one minute late (1m bars, live rule, CPI/NFP out, entry <= 12:30). late: entry = close of the minute after the signal minute (~+60-80 s); size/stop/target as live computed from the SIGNAL close; X4 clock from signal."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,math,numpy as np,pandas as pd
SC=P.DATA_DIR
A=pickle.load(open(SC+r"\bars1m_MES.pkl","rb")); END=384; C=1.8
nw=pd.read_csv(P.join(P.BOT_DIR, "news_calendar.csv"),encoding="utf-8-sig"); N=set(nw[nw.event.isin(["CPI","NFP"])].date.astype(str)); rows=[]
for D in sorted(A):
    s=str(D)[:10]; a=A[D]
    if not("2022-06-01"<=s<="2026-11-30") or len(a["c"])<390 or s in N: continue
    o,h,l,c,dl=(np.asarray(a[x],float) for x in("o","h","l","c","d")); H,L=h[:15].max(),l[:15].min()
    br=[(j*5+5,1 if c[j*5+4]>H else -1) for j in range(3,76) if c[j*5+4]>H or c[j*5+4]<L]
    if not br: continue
    i,d=br[0]; e_,o_=(H,L) if d>0 else (L,H); sig=None
    for k in range(i,END):
        if (l[k]<=o_) if d>0 else (h[k]>=o_): break
        if ((l[k]<=e_) if d>0 else (h[k]>=e_)) and d*(c[k]-e_)>0:
            if d*dl[k]>0: sig=k
            break
    if sig is None or sig+1>180: continue
    ref=c[sig]; r=d*(ref-o_)
    if r<8: continue
    for nm,lag in(("idoben",1),("1 perccel kesobb",2)):
        en=o[sig+lag]; tg=ref+4*d*r; x=None
        if lag==2 and ((l[sig+1]<=o_) if d>0 else (h[sig+1]>=o_)): x=0.0; rows.append((nm,s,x)); continue   # already stopped: no entry
        for j in range(sig+lag,END+1):
            if (l[j]<=o_) if d>0 else (h[j]>=o_): x=d*(o_-en); break
            if (h[j]>=tg) if d>0 else (l[j]<=tg): x=d*(tg-en); break
            if j==sig+15+(lag-1) and d*(c[j]-(en))<0: x=d*(c[j]-en); break
        else: x=d*(c[END]-en)
        rows.append((nm,s,(x-C)/r))
X=pd.DataFrame(rows,columns="v s R".split()); X["per"]=np.where(X.s<"2025","2022-24","2025-26"); t=lambda x:x.mean()/(x.std(ddof=1)/len(x)**.5)
print(X.groupby(["per","v"]).R.agg(["size","mean","sum",t]).round(3)); P=X.pivot_table(index="s",columns="v",values="R"); df=P["1 perccel kesobb"]-P["idoben"]
for p,q in(("2022-24",df[df.index<"2025"]),("2025-26",df[df.index>="2025"])): print(p,"kulonbseg/kotes",round(q.mean(),3),"t",round(t(q),2),"n",len(q))
