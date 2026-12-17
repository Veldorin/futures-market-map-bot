"""pairs (TikTok @julias.algos) PRE-REGISTERED 2026-12-01: MNQ vs MES, 1m RTH closes. beta = OLS of MNQ on MES 1m log returns over the previous 20 days. spread = cum(dNQ - beta*dES) from 09:30;
z = (spread - mean60)/sd60 (previous 60 minutes). Entry at the next open when |z|>=2 (10:30-14:30), fade it; exit z crosses 0, |z|>=4 (stop) or 15:55. One position, all entries. Cost: MES 1.8 t + MNQ 3 t per leg round trip.
Result in bp of the MNQ leg notional. Gate t>=3 on 2022-24."""
import _paths as P  # central, env-overridable paths (bot/paths.py)
import pickle,numpy as np
SC=P.DATA_DIR
E=pickle.load(open(SC+r"\bars1m_MES.pkl","rb")); Q=pickle.load(open(SC+r"\bars1m_MNQ.pkl","rb")); days=[d for d in sorted(E) if d in Q and len(E[d]["c"])>=390 and len(Q[d]["c"])>=390]; H=[]; G=[]; N=[]; Y={}; T={}
for d in days:
    e,q=np.asarray(E[d]["c"],float)[:390],np.asarray(Q[d]["c"],float)[:390]; de,dq=np.diff(np.log(e)),np.diff(np.log(q)); H.append((de,dq)); s=str(d)[:10]
    if len(H)<21 or not("2022-06-01"<=s<"2025-01-01"): continue
    a=np.concatenate([x for x,_ in H[-21:-1]]); b=np.concatenate([y for _,y in H[-21:-1]]); beta=np.dot(a,b)/np.dot(a,a); sp=np.concatenate([[0],np.cumsum(dq-beta*de)]); pos=0
    z=np.full(390,np.nan)
    for k in range(60,390): w=sp[k-60:k]; z[k]=(sp[k]-w.mean())/w.std() if w.std()>0 else 0
    k=60
    while k<300:
        if abs(z[k])>=2:
            p=-np.sign(z[k]); k0=k+1; j=k0
            while j<385 and not(p*z[j]>=0 or p*z[j]<=-4): j+=1
            j=min(j+1,385); g=p*(sp[j]-sp[k0])*1e4; c=(3.0/q[k0]+beta*1.8/e[k0])*1e4
            G.append(g); N.append(g-c); Y.setdefault(s[:4],[]).append(g-c); k=j
        k+=1
t=lambda x:np.mean(x)/(np.std(x,ddof=1)/len(x)**.5); print("n",len(G),"brutto bp",round(np.mean(G),3),"t",round(t(G),2),"netto bp",round(np.mean(N),3),"t",round(t(N),2),{y:round(float(np.mean(v)),2) for y,v in Y.items()})
