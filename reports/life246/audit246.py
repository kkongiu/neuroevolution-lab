import json,itertools,statistics as st,math,sys,collections,hashlib
from pathlib import Path
src,table=map(Path,sys.argv[1:]); raw=table.read_bytes()
assert hashlib.sha256(raw).hexdigest()=='d23a179518b91cb18f0de84df4a9891e0b7f93112dbf5110e3a1dec46072bdaa'
d=json.loads(raw); C={tuple(z[:4]):z[4:] for z in d['cells']}
p=(d['fit_events']+1)/(d['fit_windows']+2)
W,H,S=[json.loads((src/(n+'.json')).read_text()) for n in ('worlds','predictions','summary')]
key=lambda z:(z['seed'],z['world'],z['dose'],z['arm'])
ix={key(w):w for w in W}; means=collections.defaultdict(lambda:collections.defaultdict(list))
assert len(W)==len(ix)==144 and set(ix)==set(itertools.product(range(286100,286112),(54217,54229,54251),(3,9),('native','local')))
wh={(key(r),r['t'],r['founder']) for r in H};assert len(wh)==len(H)
for k,w in ix.items():
 other=ix[k[:3]+(('local' if k[-1]=='native' else 'native'),)]
 assert (w['pulses'],w['founders'])==(other['pulses'],other['founders'])
 for f in w['records']:
  assert abs(90+f['gain']-f['cost']-f['energy'])<1e-6
  for t in (20,50,80):
   assert ((k,t,f['id']) in wh)==(f['death'] is None or t<f['death'])
for r in H:
 k=(r['arm'],r['t'],math.floor(r['reserve']/20),(r['trend']>3)-(r['trend']<-3))
 ns,ys,sh=C.get(k,((0,0),(0,0),(0,0))); b=int(r['true_contacts']>0);l=int(r['local_contacts']>0)
 base=(8*p+sum(ys))/(8+sum(ns));ok=min(ns)>=3
 assert 0<=r['true_contacts']<=200 and 0<=r['local_contacts']<=r['available']<=r['window_ticks']==50
 actual=(8*base+ys[b])/(8+ns[b]) if ok else base
 local_ok=ok and r['available']==50
 local=(8*base+ys[l])/(8+ns[l]) if local_ok else base
 sham=(8*base+sh[l])/(8+ns[l]) if local_ok else base
 assert (r['baseline'],r['observer'],r['local'],r['sham'],r['supported'])==(base,actual,local,sham,local_ok)
 for n,v in [('baseline',base),('observer',actual),('sham',sham)]:
  means[n][r['seed']].append((v-r['y'])**2-(local-r['y'])**2)
for n,a in means.items():
 vals=[st.mean(a[k]) for k in sorted(a)];m=st.mean(vals);ci=2.200985*st.stdev(vals)/math.sqrt(len(vals))
 assert S['effects'][n]==dict(mean=m,low=m-ci,high=m+ci,by_seed=vals)
t=sum(r['true_contacts']>0 for r in H)
l=sum(r['local_contacts']>0 and r['available']==50 for r in H)
both=sum(r['true_contacts']>0 and r['local_contacts']>0 and r['available']==50 for r in H)
assert (t,l,both)==(S['observer_positive'],S['local_positive'],S['both_positive'])==(230,226,226)
assert S['f1']==2*both/(t+l);assert S['windows']==S['full']==len(H)==864
assert S['events']==sum(r['y'] for r in H)==394
assert S['supported']==sum(r['supported'] for r in H)==588
e=S['effects'];assert S['gate'] is (len(H)>=432 and len(means['baseline'])==12 and S['full']>=len(H)*.95 and S['supported']>=len(H)*.25 and S['f1']>=.9 and e['baseline']['mean']>=.01 and min(e['baseline']['low'],e['sham']['low'])>0 and e['observer']['low']>=-.005)
assert not S['promotion']
print('LIFE246 audit: 144 ledgers, 864 windows, 3456 probabilities, exact gate')
