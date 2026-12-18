"""LIFE247: simulated one-shot energy alert vs matched timing and no action."""
import argparse,itertools,json,math,random,statistics as st
from collections import Counter
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life246_local_risk_shadow as shadow
from neuroevolution import bai_life244_contact_transfer as frozen

BASE=shadow.prior.contacts.base
SEEDS=range(287100,287112)
WORLDS=(54311,54331,54361)
DOSES=(3,9)
ARMS=('native','local')
ANCHORS=(20,50,80)
FOCAL='A-0'
PULSE=2
SCALE=.8
THRESHOLD=.50
DT=BASE.sim.DT

def trial(key,cells,pop,action=None):
    hist={};energy={};snap=[];counts=Counter()
    cls=BASE.BASE_AGENT
    original_decide,original_move=cls.decide,cls.move_at
    def decide(a,food,obs,t,mode):
        if a.individual.individual_id==FOCAL:
            k=round(t/DT); val=float(a.w.body.energy)
            hist[k-1]=bool(a.w.body.prev_collision);energy[k]=val
            end=k; start=end-round(10/DT)
            if t in ANCHORS:
                samples=[hist.get(j) for j in range(start+3,end,4)]
                complete=all(x is not None for x in samples) and start in energy
                if complete:
                    r=dict(arm=key[-1],t=int(t),reserve=val,trend=val-energy[start],contacts10=sum(samples))
                    z=frozen.score(r,cells,pop)
                    snap.append(dict(t=int(t),risk=z['contact'],supported=z['supported'],reserve=val,trend=r['trend'],contacts10=r['contacts10']))
        return original_decide(a,food,obs,t,mode)
    def move(a,t,**kw):
        if action is not None and a.individual.individual_id==FOCAL and action<=t<action+PULSE:
            counts['seen']+=1
            q=BASE.sim.aq
            temp,sensors=q.c.thermal_sense(a.w,1.)
            _,urgency=q.c.protect(a.baseline,temp,sensors,'priority')
            if not a.w.body.prev_collision and urgency<=0:
                assert kw.get('forward_scale',1.)==1.
                kw=dict(kw,forward_scale=SCALE)
                counts['applied']+=1
            else: counts['blocked']+=1
        return original_move(a,t,**kw)
    with patch.object(cls,'decide',decide),patch.object(cls,'move_at',move):
        r=BASE.trial(*key,seconds=120)
    assert counts['seen']==counts['applied']+counts['blocked']<=round(PULSE/DT)
    available_joint=min([r['seconds'],*(p['death'] for p in r['records'] if p['death'] is not None)])
    assert available_joint>0
    return {'world':{k:v for k,v in r.items() if k!='trace'},'snap':snap,'time':action,'counts':dict(counts),
      'trigger':next((x['t'] for x in snap if x['supported'] and x['risk']>=THRESHOLD),None),
      'contact_rate':r['contacts']/(2*round(available_joint/DT))}

def interval(d):
    vals=[st.mean(p for seed,p in d if seed==s) for s in SEEDS]
    m=st.mean(vals);h=2.200985*st.stdev(vals)/math.sqrt(len(vals))
    return dict(mean=m,low=m-h,high=m+h,by_seed=vals)

def test(cells,pop):
    for arm in ARMS:
        key=(287999,WORLDS[0],DOSES[0],arm)
        control=trial(key,cells,pop); r,ws=shadow.trial(*key)
        assert control['world']=={k:v for k,v in r.items() if k!='trace'}
        official=[shadow.predict(x,cells,pop) for x in ws if x['founder']==FOCAL]
        assert len(official)==len(control['snap'])
        for a,b in zip(control['snap'],official,strict=True):
            assert (a['t'],a['risk'],a['reserve'],a['trend'],a['contacts10'],a['supported'])==(b['t'],b['local'],b['reserve'],b['trend'],b['local_contacts'],b['supported'])
        treatment=trial(key,cells,pop,20)
        assert [x for x in treatment['snap'] if x['t']<=20]==[x for x in control['snap'] if x['t']<=20]
        assert 0<=treatment['counts'].get('applied',0)<=40
    print('LIFE247 pre-action signal identity, original behavior and pulse bound passed')

def summarize(data):
    all_effects={}
    for m in ['native_control','timing_sham']:
        eff={k:[] for k in ('pair_net','meals','both','contact_rate')}
        for row in data:
            a,b=row[m],row['alert']; ar,br=a['world'],b['world']; s=ar['seed']
            assert ar['pulses']==br['pulses'] and ar['founders']==br['founders']
            values=(br['gain']-br['cost']-(ar['gain']-ar['cost']),br['meals']-ar['meals'],
                    int(br['alive']==2)-int(ar['alive']==2),b['contact_rate']-a['contact_rate'])
            for k,v in zip(eff,values,strict=True):eff[k].append((s,v))
        all_effects[m]={k:interval(v) for k,v in eff.items()}
    active=[r for r in data if r['alert']['counts'].get('applied',0)>0]
    sham_active=[r for r in data if r['timing_sham']['counts'].get('applied',0)>0]
    offered=sum(r['alert']['time'] is not None for r in data)
    gate=len(active)>=24 and len({r['alert']['world']['seed'] for r in active})>=10 and len(sham_active)>=24 and all(
        a['pair_net']['mean']>=1 and a['pair_net']['low']>0 and a['meals']['low']>=-.25 and
        a['both']['low']>=-.05 and a['contact_rate']['high']<=.015 for a in all_effects.values())
    counts={n:sum(r[n]['counts'].get('applied',0) for r in data) for n in ('alert','timing_sham')}
    return dict(groups=len(data),episodes=3*len(data),offered=offered,active=len(active),sham_active=len(sham_active),
        applied_ticks=counts,effects=all_effects,gate=gate,promotion=False)

def run(cells,pop,out):
    ledger=[];rng=random.Random(247009)
    for world,dose,arm in itertools.product(WORLDS,DOSES,ARMS):
        keys=[(s,world,dose,arm) for s in SEEDS]
        baseline=[trial(k,cells,pop) for k in keys]
        when=[x['trigger'] for x in baseline]
        shift=rng.randrange(1,len(keys)); shuffled=when[shift:]+when[:shift]
        assert Counter(when)==Counter(shuffled)
        for k,a,t,u in zip(keys,baseline,when,shuffled,strict=True):
            b=trial(k,cells,pop,t);c=trial(k,cells,pop,u)
            for x,stamp in [(b,t),(c,u)]:
                if stamp is None:assert x==a
                else: assert [p for p in x['snap'] if p['t']<=stamp]==[p for p in a['snap'] if p['t']<=stamp]
            ledger.append(dict(native_control=a,alert=b,timing_sham=c))
    assert len(ledger)==144
    s=summarize(ledger);out.mkdir(exist_ok=True,parents=True)
    for k,obj in [('worlds',ledger),('summary',s)]:
        (out/(k+'.json')).write_text(json.dumps(obj,allow_nan=False,separators=(',',':'))+'\n')
    print(json.dumps(s))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('frozen',type=Path);p.add_argument('sha')
    p.add_argument('--out',type=Path,default=Path('life247-output'))
    args=p.parse_args()
    cells,pop=frozen.load(args.frozen,args.sha)
    if args.mode=='test': test(cells,pop)
    else: run(cells,pop,args.out)
