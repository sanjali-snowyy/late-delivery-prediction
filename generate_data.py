"""Synthetic (fictional) courier scan data: 300k shipments, ~1.5M scan rows."""
import numpy as np, pandas as pd
r=np.random.default_rng(42); N=300_000
H=["BHW","AND","THN","VAS","PNV","KLY","BOR","GHT","DAD","VIR","MLD","KUR"]
REG=dict(zip(H,["Central","Western","Thane","NaviMumbai","NaviMumbai","Thane","Western","Central","South","Western","Western","South"]))
RENAME={"BHW":"BWD-X","VAS":"VSH-N","DAD":"DDR-C","MLD":"MLW-1"}; CHANGE=pd.Timestamp("2025-09-01")
CAP=np.array([75,70,60,55,45,45,55,50,65,35,55,50])
XY=r.uniform(0,45,(12,2))
days=pd.date_range("2025-01-01","2026-06-30"); D=len(days)
cong=np.zeros((D,12))
for d in range(1,D): cong[d]=.8*cong[d-1]+r.normal(0,.25,12)
rain=np.where(days.month.isin([6,7,8,9]),r.gamma(1.5,8,D),r.gamma(.2,2,D))
day=np.sort(r.integers(0,D,N)); o=r.choice(12,N,p=CAP/CAP.sum()); d=(o+r.integers(1,12,N))%12
pickup=days.values[day]+(r.uniform(7,21,N)*3600).astype("timedelta64[s]")
dist=np.hypot(*(XY[o]-XY[d]).T)+r.uniform(2,8,N)
vtype=r.choice(["bike","van","truck"],N,p=[.3,.5,.2]); vid=r.integers(0,600,N); vage=(vid%11).astype(float)
dwell=r.lognormal(.7,.45,N)*np.exp(.45*cong[day,o])
transit=dist/18*r.lognormal(0,.25,N)*(1+.012*rain[day])*(1+.025*vage)
dest=r.lognormal(1.0,.4,N)*np.exp(.55*cong[day,d])*np.where(np.isin(d,[0,8]),1.45,1)
express=r.random(N)<.25
dep=pickup+((1+dwell)*3600).astype("timedelta64[s]")
deliv=dep+((transit+dest)*3600).astype("timedelta64[s]")
sla=np.where(express,8.5,11.5)+dist/18+r.normal(0,.7,N)
promise=pickup+(sla*3600).astype("timedelta64[s]")
sid=np.arange(N)
cust=r.zipf(1.3,N)%20000; pin=400000+d*40+r.integers(0,40,N)
wt=np.round(r.lognormal(.5,.8,N),2); wt[r.random(N)<.03]=np.nan
vage_obs=np.where(r.random(N)<.05,np.nan,vage)
ship=pd.DataFrame(dict(shipment_id=sid,customer_id=cust,segment=np.where(cust%10<6,"retail",np.where(cust%10<9,"smb","enterprise")),
 pincode=pin,service=np.where(express,"express","standard"),weight_kg=wt,distance_km=dist.round(2),
 vehicle_id=vid,vehicle_type=vtype,vehicle_age=vage_obs,promised_at_utc=promise-np.timedelta64(330,"m"),
 origin_hub=np.array(H)[o],dest_hub=np.array(H)[d]))
def names(idx,t):
    n=np.array(H)[idx].astype(object)
    for k,v in RENAME.items(): n[(n==k)&(t>=CHANGE.to_datetime64())]=v
    return n
ev=[("PICKUP",pickup,o),("ORIGIN_IN",pickup+np.timedelta64(1,"h"),o),("ORIGIN_OUT",dep,o),
    ("DEST_IN",dep+(transit*3600).astype("timedelta64[s]"),d),("DELIVERED",deliv,d)]
parts=[]
for e,t,h in ev:
    off=np.where(r.random(N)<.4,0,330)   # some scanners log UTC, others IST
    local=t-np.timedelta64(330,"m")+off.astype("timedelta64[m]")
    parts.append(pd.DataFrame(dict(shipment_id=sid,event=e,hub=names(h,t),scan_time_local=local,
      utc_offset_min=off,recorded_at=t+r.exponential(1800,N).astype("timedelta64[s]"))))
scans=pd.concat(parts).sample(frac=1,random_state=1)
scans=pd.concat([scans,scans.sample(frac=.004,random_state=2)])
ship["origin_hub"]=names(o,pickup); ship["dest_hub"]=names(d,pickup)
scans.to_pickle("scans.pkl"); ship.to_pickle("shipments.pkl")
pd.DataFrame(dict(hub=H,region=[REG[h] for h in H],daily_capacity=CAP*N/D/CAP.sum())).to_csv("hubs.csv",index=False)
print(len(scans),len(ship))
