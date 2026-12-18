import collections,itertools,json,math,random,statistics as st,sys
from pathlib import Path
src=Path(sys.argv[1])
F,H,W,V,S=(json.loads((src/(x+'.json')).read_text()) for x in ('fit','predictions','worlds','weights','summary'))
key=lambda r:(r['seed'],r['world'],r['dose'],r['arm'])
ix={key(w):w for w in W}
assert len(ix)==len(W)==224
for split,rows,ss,ww in [('fit',F,range(285000,285016),(54101,54127)),('holdout',H,range(285100,285112),(54133,54163))]:
 keys=set(itertools.product(ss,ww,(3,9),('native','local')))
 assert keys=={key(w) for w in W if w['split']==split}
 lookup={(key(r),r['founder'],r['t']):r for r in rows};assert len(lookup)==len(rows)
 for k in keys:
  w=ix[k];other=ix[k[:3]+(('local' if k[-1]=='native' else 'native'),)]
  assert (w['pulses'],w['founders'])==(other['pulses'],other['founders'])
  for f in w['records']:
   assert abs(90-f['cost']+f['gain']-f['energy'])<1e-6
   for t in (20,50,80):
    r=lookup.pop((k,f['id'],t),None)
    assert bool(r)==(f['death'] is None or t<f['death'])
    if r:assert 0<=r['debit10']<=f['cost']+1e-6 and 0<=r['contacts10']<=200 and r['y'] in (0,1)
 assert not lookup
def clip(v):return min(4,max(-4,v))
def x(r):
 return (1,int(r['arm']=='local'),(r['t']-50)/30,clip((r['reserve']-50)/25),clip(r['trend']/10),clip((r['debit10']-8)/4))
def sigmoid(v):return 1/(1+math.exp(-max(-40,min(40,v))))
def p(w,xs):return sigmoid(sum(a*b for a,b in zip(w,xs,strict=True)))
C=collections.defaultdict(list);bits=[int(r['contacts10']>0) for r in F]
for j,r in enumerate(F):C[r['arm'],r['t'],r['dose'],math.floor(r['debit10']/2)].append(j)
R=random.Random(245009);sh=bits.copy()
for _,ls in sorted(C.items()):
 vals=[bits[i] for i in ls];R.shuffle(vals)
 for i,b in zip(ls,vals,strict=True):sh[i]=b
X=[x(r) for r in F];Y=[r['y'] for r in F]
for n,xx in [('baseline',X),('contact',[a+(b,) for a,b in zip(X,bits,strict=True)]),('sham',[a+(b,) for a,b in zip(X,sh,strict=True)])]:
 w=[0.]*len(xx[0])
 for _ in range(500):
  ds=[p(w,a)-b for a,b in zip(xx,Y,strict=True)]
  w=[v-.15*(sum(d*a[j] for d,a in zip(ds,xx,strict=True))/len(F)+(.02*v if j else 0)) for j,v in enumerate(w)]
 assert max(abs(a-b) for a,b in zip(w,V[n],strict=True))<1e-12
G=collections.defaultdict(lambda:collections.defaultdict(list))
for r in H:
 a=x(r);b=int(r['contacts10']>0)
 for n,w in V.items():assert abs(p(w,a if n=='baseline' else a+(b,))-r[n])<1e-12
 for n in ('baseline','sham'):G[n][r['seed']].append((r[n]-r['y'])**2-(r['contact']-r['y'])**2)
for n,g in G.items():
 vals=[st.mean(g[k]) for k in sorted(g)];m=st.mean(vals);d=2.200985*st.stdev(vals)/math.sqrt(len(vals))
 assert S['effects'][n]==dict(mean=m,low=m-d,high=m+d,by_seed=vals)
assert (len(F),len(H),sum(r['y'] for r in H))==(768,576,290)
assert S['episodes']==224 and S['fit_windows']==768 and S['holdout_windows']==576 and S['events']==290
assert S['gate'] is (len(G['baseline'])==12 and len(H)>=432 and min(290,len(H)-290)>=50 and S['effects']['baseline']['mean']>=.01 and min(v['low'] for v in S['effects'].values())>0)
assert not S['promotion']
print('LIFE245 audit: 224 ledgers, all coefficient vectors and 1728 held-out probabilities checked')
