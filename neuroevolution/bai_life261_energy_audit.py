"""LIFE261: passive per-founder common-time energy and food-access audit."""
import argparse,itertools,json,math,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life259_coarse_access as prior

SEEDS=range(301100,301112)
WORLDS=(55803,55831)
ARMS=('local','coarse')
HORIZON=720
WINDOW=60
INGEST_RADIUS=.55
ELIGIBLE_ENERGY=95.
T95=2.200985
TOL=prior.TOL

def snapshot(a):
    b=a.w.body
    return dict(energy=b.energy,gain=a.gain,cost=a.cost,meals=a.meals,alive=b.energy>0 and b.integrity>0)

def trial(seed,world,arm,seconds=HORIZON):
    samples=defaultdict(dict)
    exposure=defaultdict(Counter)
    move0,feed0=prior.BASE_AGENT.move_at,prior.sim.feed

    def move(a,t,**kwargs):
        q=t/WINDOW
        if abs(q-round(q))<1e-8:
            samples[a.individual.individual_id][int(round(t))]=snapshot(a)
        return move0(a,t,**kwargs)

    def feed(agents,food,t):
        before={a.individual.individual_id:a.meals for a in agents}
        eligible={}
        for a in agents:
            k=a.individual.individual_id;b=a.w.body
            alive=b.energy>0 and b.integrity>0
            hungry=alive and b.energy<ELIGIBLE_ENERGY
            present=hungry and bool(food)
            near=present and any(math.dist((b.x,b.y),p)<=INGEST_RADIUS+TOL for p in food)
            eligible[k]=(present,near)
        result=feed0(agents,food,t)
        ate={a.individual.individual_id:a.meals>before[a.individual.individual_id] for a in agents}
        someone_ate=any(ate.values())
        minute=int(t//WINDOW)
        for a in agents:
            k=a.individual.individual_id;present,near=eligible[k];c=exposure[k,minute]
            c['alive_ticks']+=1
            if present:c['eligible_food_ticks']+=1
            if present and not near:c['unreached_ticks']+=1
            if near:
                c['reachable_ticks']+=1
                if not ate[k]:
                    c['reachable_miss_ticks']+=1
                    if someone_ate:c['contested_miss_ticks']+=1
            if ate[k]:c['meal_ticks']+=1
        return result

    with patch.object(prior.BASE_AGENT,'move_at',move),patch.object(prior.sim,'feed',feed):
        raw=prior.trial(seed,world,3,arm,seconds=seconds)
    for r in raw['records']:
        k=r['id']
        if r['alive'] and abs(raw['seconds']-seconds)<=TOL:
            samples[k][seconds]={x:r[x] for x in ('energy','gain','cost','meals','alive')}
        assert 0 in samples[k]
    return raw,dict(samples),exposure

def safe_rate(n,d):return n/d if d else 0.

def founder_audit(identifier,local,coarse):
    lr,ls,le=local;cr,cs,ce=coarse
    lrec=next(x for x in lr['records'] if x['id']==identifier)
    crec=next(x for x in cr['records'] if x['id']==identifier)
    common=sorted(set(ls[identifier])&set(cs[identifier]))
    assert common and common[0]==0 and all(b-a==WINDOW for a,b in zip(common,common[1:]))
    end=common[-1]
    windows=[]
    totals={a:Counter() for a in ARMS}
    for start,stop in zip(common,common[1:]):
        row={}
        for arm,s,e in (('local',ls,le),('coarse',cs,ce)):
            first,last=s[identifier][start],s[identifier][stop]
            q=Counter()
            for minute in range(start//WINDOW,stop//WINDOW):q.update(e.get((identifier,minute),{}))
            cell=dict(gain=last['gain']-first['gain'],debit=last['cost']-first['cost'],
                      net=(last['gain']-first['gain'])-(last['cost']-first['cost']),
                      meals=last['meals']-first['meals'],**q)
            row[arm]=cell;totals[arm].update(cell)
        windows.append(dict(start=start,end=stop,local=row['local'],coarse=row['coarse']))
    def rates(c):
        return dict(unreached_rate=safe_rate(c['unreached_ticks'],c['eligible_food_ticks']),
                    reachable_miss_rate=safe_rate(c['reachable_miss_ticks'],c['reachable_ticks']),
                    contested_miss_rate=safe_rate(c['contested_miss_ticks'],c['reachable_ticks']))
    measures={}
    for arm in ARMS:measures[arm]=dict(totals[arm],**rates(totals[arm]))
    delta={k:measures['coarse'][k]-measures['local'][k] for k in
           ('gain','debit','net','meals','unreached_rate','reachable_miss_rate','contested_miss_rate')}
    return dict(id=identifier,common_end=end,windows=windows,measures=measures,delta=delta,
                endpoint=dict(local={k:lrec[k] for k in ('death','alive','energy','gain','cost','meals')},
                              coarse={k:crec[k] for k in ('death','alive','energy','gain','cost','meals')}))

def block(seed,world,seconds=HORIZON):
    rows={a:trial(seed,world,a,seconds) for a in ARMS}
    for a in ARMS:
        r=rows[a][0]
        assert r['founders']==rows['local'][0]['founders'] and r['pulses']==rows['local'][0]['pulses']
        assert r['scheduled_food_units']==rows['local'][0]['scheduled_food_units']
    ids=[x[0] for x in rows['local'][0]['founders']]
    return dict(seed=seed,world=world,founders=[founder_audit(k,rows['local'],rows['coarse']) for k in ids],
                endpoints={a:{k:rows[a][0][k] for k in ('alive','energy','gain','cost','meals','seconds','reason')} for a in ARMS})

def ci(xs):
    m=st.mean(xs);h=T95*st.stdev(xs)/math.sqrt(len(xs))
    return dict(mean=m,low=m-h,high=m+h,by_seed=xs)

def summarize(rows):
    by=defaultdict(list)
    for r in rows:
        for f in r['founders']:
            for k,v in f['delta'].items():by[r['seed'],k].append(v)
    effects={k:ci([st.mean(by[s,k]) for s in SEEDS]) for k in
             ('gain','debit','net','meals','unreached_rate','reachable_miss_rate','contested_miss_rate')}
    deaths={a:sum(not f['endpoint'][a]['alive'] for r in rows for f in r['founders']) for a in ARMS}
    common=[f['common_end'] for r in rows for f in r['founders']]
    access=effects['meals']['low']>0 and effects['gain']['low']>0 and effects['unreached_rate']['high']<0
    expenditure=effects['gain']['low']>0 and effects['debit']['low']>0 and effects['net']['low']<=0
    conversion=effects['meals']['low']>0 and effects['gain']['low']<=0
    labels=[k for k,v in [('access',access),('expenditure_offset',expenditure),('conversion_or_satiation',conversion)] if v]
    return dict(episodes=2*len(rows),groups=len(rows),founders=2*len(rows),common_minutes=sum(common)/WINDOW,
                common_end=dict(min=min(common),median=st.median(common),max=max(common)),effects=effects,
                deaths=deaths,diagnosis=labels or ['mixed_or_unresolved'],promotion=False)

def fixtures():
    seed,world=301999,WORLDS[0]
    for arm in ARMS:
        raw,samples,exposure=trial(seed,world,arm,40)
        assert raw==prior.trial(seed,world,3,arm,seconds=40)
        assert set(samples)=={'A-0','A-1'} and exposure
    r=block(seed,world,60)
    assert len(r['founders'])==2 and all(f['common_end']==60 and len(f['windows'])==1 for f in r['founders'])
    fake=[dict(seed=s,world=WORLDS[0],founders=[dict(common_end=60,delta={k:0. for k in
          ('gain','debit','net','meals','unreached_rate','reachable_miss_rate','contested_miss_rate')},
          endpoint={a:dict(alive=True) for a in ARMS})],endpoints={}) for s in SEEDS]
    fake+= [dict(seed=s,world=WORLDS[1],founders=[dict(common_end=60,delta={k:0. for k in
          ('gain','debit','net','meals','unreached_rate','reachable_miss_rate','contested_miss_rate')},
          endpoint={a:dict(alive=True) for a in ARMS})],endpoints={}) for s in SEEDS]
    assert summarize(fake)['diagnosis']==['mixed_or_unresolved']
    print('LIFE261 fixtures passed')

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('test','run'))
    p.add_argument('--out',type=Path,default=Path('life261-output'));args=p.parse_args()
    if args.mode=='test':return fixtures()
    rows=[block(s,w) for s,w in itertools.product(SEEDS,WORLDS)]
    assert len(rows)==24
    args.out.mkdir(parents=True,exist_ok=True)
    for n,obj in [('worlds',rows),('summary',summarize(rows))]:
        (args.out/(n+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print((args.out/'summary.json').read_text())

if __name__=='__main__':main()
