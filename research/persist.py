import pandas as pd,numpy as np,json
X=pd.concat([pd.read_pickle("all_old_all.pkl"),pd.read_pickle("val_all.pkl")]); X["date"]=pd.to_datetime(X.date); X=X[X.date<"2025-01-01"]
X["m"]=X.date.dt.to_period("M"); X["h"]=X.date.dt.year.astype(str)+np.where(X.date.dt.month<=6,"H1","H2")
S=["ORB","17","WILLIAMS","OD","PMR","SOM","TOM"]; months=pd.period_range("2019-09","2024-12",freq="M")
out={}
for s in S:
    g=X[X.s==s].groupby("m").R.agg(["sum","count"]).reindex(months,fill_value=0)
    roll=g["sum"].rolling(6).sum()/g["count"].rolling(6).sum().replace(0,np.nan); out[s]=[None if np.isnan(v) else round(float(v),3) for v in roll]
json.dump({"labels":[str(m) for m in months],"series":out},open("roll.json","w"))
print("felev perzisztencia: korrelacio(elozo felev atlag R, kovetkezo felev atlag R) es: ha elozo >0 -> kovetkezo atlag | ha elozo <=0 -> kovetkezo")
rows=[]
for s in S:
    h=X[X.s==s].groupby("h").R.agg(["mean","count"]); h=h[h["count"]>=15]; a=h["mean"].to_numpy()
    if len(a)<4: continue
    p,n=a[:-1],a[1:]; c=np.corrcoef(p,n)[0,1]; up=n[p>0]; dn=n[p<=0]
    rows.append((s,len(a),round(c,2),round(up.mean(),3) if len(up) else None,len(up),round(dn.mean(),3) if len(dn) else None,len(dn)))
    print(s,"felevek",len(a),"korr",round(c,2),"| elozo>0 utan",round(up.mean(),3) if len(up) else "-",f"(n{len(up)})","| elozo<=0 utan",round(dn.mean(),3) if len(dn) else "-",f"(n{len(dn)})","|",dict(zip(h.index,h["mean"].round(2))))
# pooled across strategies
P=[];N=[]
for s in S:
    h=X[X.s==s].groupby("h").R.agg(["mean","count"]); h=h[h["count"]>=15]["mean"].to_numpy(); P+=list(h[:-1]); N+=list(h[1:])
P,N=np.array(P),np.array(N); print("OSSZES strategia egyutt: korr",round(np.corrcoef(P,N)[0,1],2),"n par",len(P),"| elozo>0 utan",round(N[P>0].mean(),3),"| elozo<=0 utan",round(N[P<=0].mean(),3))
a,b=N[P>0],N[P<=0]; tt=(a.mean()-b.mean())/np.sqrt(a.var(ddof=1)/len(a)+b.var(ddof=1)/len(b)); print("n",len(a),len(b),"t",round(tt,2))
rng=np.random.default_rng(2); cc=np.corrcoef(P,N)[0,1]; c=[np.corrcoef(P,rng.permutation(N))[0,1] for _ in range(5000)]; print("perm p", np.mean(np.array(c)>=cc))