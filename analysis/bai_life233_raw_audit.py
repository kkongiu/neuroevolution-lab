import json,itertools,statistics as st,math
from pathlib import Path
w,p,f,s=[json.loads(Path(i+'.json').read_text()) for i in ('worlds','predictions','fit','summary')]
spec={'fit':(range(273000,273008),(51503,51607)),'holdout':(range(273100,273108),(51713,51803))}
ix={(r['split'],r['seed'],r['world'],r['dose']):r for r in w}
assert len(ix)==len(w)==64 and set(ix)=={(part,a,b,d) for part,(aa,bb) in spec.items() for a,b,d in itertools.product(aa,bb,(5,12))}
key=lambda r:(r['t'],int(r['reserve']//30),r['at']>r['prev'])
event=lambda r:int(r['end']>r['at'])
prior=(sum(map(event,f))+1)/(len(f)+2)
for part,samples in [('fit',f),('holdout',p)]:
 assert len(samples)==192
 k=set()
 for r in samples:
  a=(part,r['seed'],r['world'],r['dose'])
  ident=a+(r['id'],r['t'])
  assert ident not in k;k.add(ident)
  x=next(x for x in ix[a]['records'] if x['id']==r['id'])
  assert r['prev']<=r['at']<=r['end']<=x['meals']
  assert (x['death'] is not None and x['death']<=r['t']+20+1e-7)==r['dead_before_end']
  if part=='fit':continue
  native=[a for a in f if key(a)==key(r)]
  rich=[a for a in native if a['sector']==r['sector']]
  p0=(sum(map(event,native))+8*prior)/(len(native)+8)
  p1=(sum(map(event,rich))+8*p0)/(len(rich)+8)
  assert r['y']==event(r) and abs(r['p0']-p0)<1e-12 and abs(r['p1']-p1)<1e-12
  assert abs(r['brier_gain']-((p0-r['y'])**2-(p1-r['y'])**2))<1e-12
for c,o in s['sectors'].items():
 z=[r for r in p if r['sector']==c]
 assert o['windows']==len(z) and o['events']==sum(r['y'] for r in z)
v=[st.mean(x['brier_gain'] for x in p if x['seed']==a) for a in spec['holdout'][0]]
m=st.mean(v);h=2.364624*st.stdev(v)/math.sqrt(8)
assert abs(m-s['mean_brier_gain'])<1e-12 and all(abs(x-y)<1e-12 for x,y in zip((m-h,m+h),s['interval95']))
assert s['signal']==(m>=.01 and m-h>0)
print('64 episodes; 384 windows; all counts, probabilities and interval checked.')
