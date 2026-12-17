import json,itertools,statistics as st,math
from pathlib import Path
w,p,s=[json.loads(Path(i+'.json').read_text()) for i in ('worlds','paired','summary')]
d={}
for x in w:
 r=x['r']; k=tuple(r[t] for t in ('seed','world','dose'))+(x['arm'],)
 assert k not in d;d[k]=x
 assert len(r['records'])==2 and all(abs(90+t['gain']-t['cost']-t['energy'])<1e-6 for t in r['records'])
 assert x['focal']==next(y for y in r['records'] if y['id']=='A-0')
 tick=round(min([r['seconds']]+[y['death'] for y in r['records'] if y['death'] is not None])/.05)
 assert abs(x['contact_rate']-r['contacts']/(2*tick))<1e-12
 assert 0<=x['damped']<=200 and (x['arm']=='pulse' or x['damped']==0)
seeds=range(272000,272012)
ix=list(itertools.product(seeds,(51307,51407),(5,12)))
assert len(w)==len(d)==96 and len(p)==len(ix)==48
for k,z in zip(ix,p,strict=True):
 a,b=[d[k+(u,)] for u in ('native','pulse')]
 ar,br=a['r'],b['r']
 assert all(ar[t]==br[t] for t in ('pulses','founders','scheduled_food_units'))
 assert all(a[t]==b[t] for t in ('before','trend','eligible'))
 assert (z['seed'],z['world'],z['dose'])==k and z['eligible']==a['eligible'] and z['trend']==a['trend'] and z['damped']==b['damped']
 assert abs(z['focal_energy']-b['focal']['energy']+a['focal']['energy'])<1e-9
 assert abs(z['pair_net']-br['gain']+br['cost']+ar['gain']-ar['cost'])<1e-9
 assert z['gain']==br['gain']-ar['gain'] and z['contacts']==br['contacts']-ar['contacts']
 assert z['both']==int(br['alive']==2)-int(ar['alive']==2) and z['contact_rate']==b['contact_rate']-a['contact_rate']
assert s['eligible']==sum(z['eligible'] for z in p) and s['pulse_received']==sum(z['damped']>0 for z in p)
for k,v in s['intervals'].items():
 z=[st.mean(a[k] for a in p if a['seed']==j) for j in seeds]
 m=st.mean(z);h=2.200985*st.stdev(z)/math.sqrt(12)
 assert all(abs(v[j]-z)<1e-10 for j,z in zip(('mean','low','high'),(m,m-h,m+h)))
e=s['intervals']
assert s['gate']==dict(focal_benefit=e['focal_energy']['low']>0 and e['focal_energy']['mean']>=2,pair_net_ni=e['pair_net']['low']>=-5,survival_ni=e['both']['low']>=-.05,contact_rate_ni=e['contact_rate']['high']<=.015)
print('96 episodes; 192 ledgers; 48 pairs; 6 intervals and 4 gates verified')
