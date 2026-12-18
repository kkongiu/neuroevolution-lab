import json,itertools,random,statistics as st,math
from collections import defaultdict
from pathlib import Path
w,p,f,s=[json.loads(Path(i+'.json').read_text()) for i in ('worlds','predictions','fit','summary')]
spec={'fit':(range(275000,275016),(52301,52433)),'holdout':(range(275100,275116),(52501,52609))}
ix={(r['split'],r['seed'],r['world'],r['dose']):r for r in w}
assert len(ix)==len(w)==128 and set(ix)=={(part,a,b,d) for part,(aa,bb) in spec.items() for a,b,d in itertools.product(aa,bb,(5,12))}
key=lambda r:(r['t'],int(r['reserve']//30),r['at']>r['prev'])
event=lambda r:int(r['end']>r['at'])
cut=st.median(r['amplitude'] for r in f)
assert cut==s['fit_median']
groups=defaultdict(list)
for r in f:groups[key(r)].append((r['amplitude']>cut,event(r)))
rng=random.Random(274234)
sham={}
for k,vs in sorted(groups.items()):
 flags=[a for a,y in vs];rng.shuffle(flags)
 sham[k]=list(zip(flags,(y for a,y in vs),strict=True))
prior=(sum(map(event,f))+1)/(len(f)+2)
for part,samples in [('fit',f),('holdout',p)]:
 assert len(samples)==s[part+"_windows"]
 seen=set()
 for r in samples:
  a=(part,r['seed'],r['world'],r['dose']); ident=a+(r['id'],r['t'])
  assert ident not in seen;seen.add(ident)
  x=next(x for x in ix[a]['records'] if x['id']==r['id'])
  assert 0<=r['amplitude']<=1 and r['prev']<=r['at']<=r['end']<=x['meals']
  assert (x['death'] is not None and x['death']<=r['t']+20+1e-7)==r['dead_before_end']
  if part=='fit':continue
  k=key(r);g=groups.get(k,[]);flag=r['amplitude']>cut
  a=[y for z,y in g if z==flag];b=[y for z,y in sham.get(k,[]) if z==flag]
  support=min(len(a),len(g)-len(a))>=3
  assert r['supported']==support and r['high']==flag and r['y']==event(r)
  p0=(sum(y for z,y in g)+8*prior)/(len(g)+8)
  p1=(sum(a)+8*p0)/(len(a)+8) if support else p0
  pp=(sum(b)+8*p0)/(len(b)+8) if support else p0
  assert abs(p0-r['p0'])<1e-12 and abs(p1-r['p1'])<1e-12 and abs(pp-r['placebo'])<1e-12
  for k,v in [('brier_gain',(p0-r['y'])**2-(p1-r['y'])**2),('over_shuffled',(pp-r['y'])**2-(p1-r['y'])**2)]:
   assert abs(r[k]-v)<1e-12
for t in (35,110,190):
 rows=[x for x in p if x['t']==t]
 assert s['anchor'][str(t)]==dict(eligible=len(rows),maximum=128,supported=sum(x['supported'] for x in rows),event=sum(x['y'] for x in rows),high=sum(x['high'] for x in rows))
late=[x for x in p if x['t'] in (110,190)]
seeds=sorted(set(x['seed'] for x in late))
assert s['late_windows']==len(late) and len(seeds)==s['late_seeds']==16
assert s['late_supported']==sum(x['supported'] for x in late)
for k,j in [('brier_gain','vs_baseline'),('over_shuffled','vs_shuffled')]:
 v=[st.mean(x[k] for x in late if x['seed']==a) for a in seeds]
 m=st.mean(v);h=2.200985*st.stdev(v)/math.sqrt(len(v))
 assert all(abs(s[j][q]-z)<1e-12 for q,z in zip(('mean','low','high'),(m,m-h,m+h)))
assert s['signal']==(len(late)>=128 and s['late_supported']>=.25*len(late) and s['vs_baseline']['mean']>=.01 and s['vs_baseline']['low']>0 and s['vs_shuffled']['low']>0)
print('128 episodes, 730 windows, 235 late; occupancy, probabilities, two intervals and gate verified.')
