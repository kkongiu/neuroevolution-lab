from pathlib import Path
from collections import Counter
import json,math,statistics as st,itertools,os
def read(n):return json.loads(Path(n+'.json').read_text())
s,p,w=map(read,['summary','predictions','worlds'])
spec={'fit':(range(271000,271008),(51131,51151)),'holdout':(range(271100,271108),(51203,51217))}
idx={}
for r in w:
 idx[tuple(r[k] for k in ('split','seed','world','dose','arm'))]=r
 assert len(r['records'])==2 and all(abs(90+t['cost']*-1+t['gain']-t['energy'])<1e-6 for t in r['records'])
 found={(v['founder'],v['t']) for v in r['windows']}
 assert len(found)==len(r['windows'])
 assert found=={(f['id'],t) for f in r['records'] for t in (20,50,80) if f['death'] is None or f['death']>t}
assert len(idx)==len(w)==128
assert set(idx)=={(part,s,w,d,a) for part,(ss,ww) in spec.items() for s,w,d,a in itertools.product(ss,ww,(5,12),('native','local'))}
fit=[v for r in w if r['split']=='fit' for v in r['windows']]
test=[v for r in w if r['split']=='holdout' for v in r['windows']]
def key(r):return r['arm'],r['t'],int(r['reserve']//20)
def bucket(r):return -1 if r['trend']<-3 else 1 if r['trend']>3 else 0
avg=(sum(v['y'] for v in fit)+1)/(len(fit)+2)
near=lambda a,b:abs(a-b)<1e-10
for v,pred in zip(test,p,strict=True):
 assert all(pred[k]==z for k,z in v.items())
 subset=[u for u in fit if key(u)==key(v)]
 extra=[u for u in subset if bucket(u)==bucket(v)]
 p0=(sum(u['y'] for u in subset)+8*avg)/(len(subset)+8)
 p1=(sum(u['y'] for u in extra)+8*p0)/(len(extra)+8)
 assert near(pred['p_reserve'],p0) and near(pred['p_trend'],p1) and near(pred['brier_gain'],(p0-v['y'])**2-(p1-v['y'])**2)
means=[st.mean(v['brier_gain'] for v in p if v['seed']==j) for j in spec['holdout'][0]]
m=st.mean(means);h=2.364624*st.stdev(means)/math.sqrt(8)
assert near(m,s['mean_brier_gain']) and near(m-h,s['interval95'][0]) and near(m+h,s['interval95'][1])
assert s['eligible_holdout_windows']==len(test) and s['fit_windows']==len(fit) and s['holdout_events']==sum(v['y'] for v in test)
for k,z in s['by_cell'].items():
 a,w,d=k.split('/'); sub=[v for v in p if (v['arm'],v['world'],v['dose'])==(a,int(w),int(d))]
 assert z['n']==len(sub) and z['events']==sum(v['y'] for v in sub) and near(z['gain'],st.mean(v['brier_gain'] for v in sub))
assert s['signal']==(m>=.01 and m-h>0)
for a in ('native','local'):
 sub=[v for v in p if v['arm']==a]
 print(a, st.mean(v['brier_gain'] for v in sub))
print('128 episodes; 256 ledgers; 384+384 windows; all probability outputs and cells checked')
