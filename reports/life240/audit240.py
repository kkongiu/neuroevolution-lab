import cmath,itertools,json,math,statistics as st
from collections import defaultdict
from pathlib import Path
src=Path(__file__).parent
rows,summary=[json.loads((src/(n+'.json')).read_text()) for n in ('worlds','summary')]
N=('speed_only','quantized','raw')
seeds=range(280000,280012)
ix={(r['seed'],r['world'],r['dose'],r['arm']):r for r in rows}
assert len(rows)==len(ix)==summary['episodes']==96
b=defaultdict(list)
for s,w,d in itertools.product(seeds,(53603,53641),(5,12)):
 a,c=(ix[s,w,d,k] for k in ('native','local'))
 assert (a['founders'],a['pulses'])==(c['founders'],c['pulses'])
 for r in (a,c):
  assert len(r['records'])==2 and sum(x['alive'] for x in r['records'])==r['alive']
  assert all(abs(x['energy']-90-x['gain']+x['cost'])<1e-6 for x in r['records'])
  u=r.pop('windows')
  assert {(x['id'],x['tick'],x['seconds']) for x in u}==set(itertools.product(('A-0','A-1'),(50,150,250,350),(4,12))) and len(u)==16
  r['window_summary']={}
  for k in (4,12):
   subset=[x for x in u if x['seconds']==k]
   for x in subset:
    assert x['complete'] and len(x['rates'])==5*k
    for name in N:
     v,theta=0j,0.
     for speed,yaw in x['rates']:
      if name!='raw':speed=round(speed*50)/50
      if name=='speed_only':yaw=0
      if name=='quantized':yaw=round(yaw/.15)*.15
      da=yaw/5
      v+=cmath.rect(speed/5,theta+da/2)
      theta+=da
     assert abs(abs(v-complex(*x['truth']))-x['error'][name])<1e-10
    b[k,s].append(x['error'])
   r['window_summary'][str(k)]={n:st.mean(x['error'][n] for x in subset) for n in N}
near=lambda a,b:abs(a-b)<1e-10
good=True
for k in (4,12):
 g=summary['outcomes'][str(k)]
 d=[st.mean(v['speed_only']-v['quantized'] for v in b[k,s]) for s in seeds]
 assert len(d)==len(g['by_seed']) and all(near(i,j) for i,j in zip(d,g['by_seed']))
 m=st.mean(d);h=2.200985*st.stdev(d)/math.sqrt(12)
 assert all(near(i,j) for i,j in zip((m,m-h,m+h),g['improvement']))
 u=[v for s in seeds for v in b[k,s]]
 assert len(u)==g['n']==768 and not summary['incomplete']
 p90=sorted(v['quantized'] for v in u)[math.ceil(.9*len(u))-1]
 assert near(p90,g['quantized_p90'])
 for name,field in [('speed_only','baseline'),('raw','raw_error')]:
  assert near(st.mean(x[name] for x in u),g[field])
 good &= m>=.2*g['baseline'] and m-h>0 and (k==4 or p90<=.30)
assert bool(good)==summary['gate'] and not summary['promotion']
(src/'worlds-compact.json').write_text(json.dumps(rows,allow_nan=False,separators=(',',':'))+'\n')
print('96 matched episodes, 1536 complete windows, 4608 independently reconstructed errors')
