import collections,itertools,json,math,statistics as st,sys,hashlib
from pathlib import Path
src,table=map(Path,sys.argv[1:]); raw=table.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='d23a179518b91cb18f0de84df4a9891e0b7f93112dbf5110e3a1dec46072bdaa'
d=json.loads(raw); C={tuple(z[:4]):z[4:] for z in d['cells']}
p=(d['fit_events']+1)/(d['fit_windows']+2)
W,H,S=[json.loads((src/(n+'.json')).read_text()) for n in ('worlds','predictions','summary')]
key=lambda z:(z['seed'],z['world'],z['dose'],z['arm'])
ix={key(w):w for w in W}; means=collections.defaultdict(lambda:collections.defaultdict(list)); groups=collections.defaultdict(list)
assert len(W)==len(ix)==144 and set(ix)==set(itertools.product(range(284100,284112),(54011,54037,54059),(3,9),('native','local')))
wh={(key(r),r['t'],r['founder']) for r in H};assert len(wh)==len(H)
for k,w in ix.items():
 other=ix[k[:3]+(('local' if k[-1]=='native' else 'native'),)]
 assert (w['pulses'],w['founders'])==(other['pulses'],other['founders'])
 assert w['meals']==sum(f['meals'] for f in w['records'])
 for f in w['records']:
  assert abs(90+f['gain']-f['cost']-f['energy'])<1e-6
  for t in (20,50,80):
   assert ((k,t,f['id']) in wh)==(f['death'] is None or t<f['death'])
for r in H:
 k=(r['arm'],r['t'],math.floor(r['reserve']/20),(r['trend']>3)-(r['trend']<-3))
 ns,ys,sh=C.get(k,((0,0),(0,0),(0,0))); b=int(r['contacts10']>0)
 base=(8*p+sum(ys))/(8+sum(ns)); ok=min(ns)>=3
 actual=(8*base+ys[b])/(8+ns[b]) if ok else base
 sham=(8*base+sh[b])/(8+ns[b]) if ok else base
 assert (r['baseline'],r['contact'],r['sham'],r['supported'])==(base,actual,sham,ok)
 assert 0<=r['contacts10']<=200 and r['y'] in (0,1)
 for n,v in [('baseline',base),('sham',sham)]:
  change=(v-r['y'])**2-(actual-r['y'])**2
  means[n][r['seed']].append(change)
  if n=='baseline':groups[(r['dose'],r['arm'])].append((change,ok))
for n,a in means.items():
 vals=[st.mean(a[k]) for k in sorted(a)];m=st.mean(vals);ci=2.200985*st.stdev(vals)/math.sqrt(len(vals))
 assert S['effects'][n]==dict(mean=m,low=m-ci,high=m+ci,by_seed=vals)
for (d,a),seq in groups.items():
 assert S['groups'][f'{d}/{a}']==dict(n=len(seq),support=sum(x[1] for x in seq),baseline_gain=st.mean(x[0] for x in seq))
assert S['holdout_windows']==len(H)==864 and S['events']==sum(r['y'] for r in H)==414
assert S['supported_holdout']==sum(r['supported'] for r in H)==582
assert S['contacts_holdout']==sum(r['contacts10']>0 for r in H)==238
assert S['fit_windows']==576 and S['episodes']==144
assert S['gate'] is (len(means['baseline'])==12 and len(H)>=288 and 582>=len(H)*.25 and S['effects']['baseline']['mean']>=.01 and min(e['low'] for e in S['effects'].values())>0 and all(g['baseline_gain']>=0 for g in S['groups'].values()))
assert not S['promotion']
print('LIFE244 audit: 144 ledgers, 864 windows, 2592 probabilities and all subgroup effects checked')
