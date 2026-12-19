"""LIFE262: passive meal-credit, cap-loss and satiety-suppression ledger."""
import argparse,itertools,json,math,statistics as st
from collections import Counter,defaultdict
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life259_coarse_access as prior

SEEDS=range(302100,302112)
WORLDS=(56107,56131)
ARMS=('local','coarse')
HORIZON=720
WINDOW=60
NOMINAL=12.
T95=2.200985
TOL=prior.TOL

def state(a):
    b=a.w.body
    return dict(energy=b.energy,gain=a.gain,cost=a.cost,meals=a.meals,
                alive=b.energy>0 and b.integrity>0)

def meal_event(t,identifier,pre,post,genome):
    credited=post-pre
    cap_loss=NOMINAL-credited
    before=prior.sim.enc.dna.motivation(genome,pre)
    after=prior.sim.enc.dna.motivation(genome,post)
    assert -TOL<=credited<=NOMINAL+TOL and cap_loss>=-TOL
    return dict(t=t,id=identifier,pre_energy=pre,post_energy=post,nominal=NOMINAL,
                credited=credited,cap_loss=max(0.,cap_loss),partial=credited<NOMINAL-TOL,
                motivation_before=before,motivation_after=after,
                motivation_drop=before-after)

def trial(seed,world,arm,seconds=HORIZON):
    samples=defaultdict(dict)
    drive=defaultdict(Counter)
    events=defaultdict(list)
    move0,feed0=prior.BASE_AGENT.move_at,prior.sim.feed

    def move(a,t,**kwargs):
        k=a.individual.individual_id
        q=t/WINDOW
        if abs(q-round(q))<1e-8:samples[k][int(round(t))]=state(a)
        b=a.w.body;g=a.individual.genome
        raw=math.hypot(*a.baseline)
        eligible=g.satiety_enabled and not b.prev_collision
        factor=prior.sim.enc.dna.motivation(g,b.energy) if eligible else 1.
        c=drive[k,int(t//WINDOW)]
        c['ticks']+=1;c['eligible_ticks']+=int(eligible)
        c['baseline_drive']+=raw;c['effective_drive']+=raw*factor
        c['suppressed_drive']+=raw*(1.-factor)
        return move0(a,t,**kwargs)

    def feed(agents,food,t):
        before={a.individual.individual_id:(a.meals,a.w.body.energy) for a in agents}
        result=feed0(agents,food,t)
        for a in agents:
            k=a.individual.individual_id;old_meals,pre=before[k]
            if a.meals>old_meals:
                assert a.meals==old_meals+1
                events[k].append(meal_event(t,k,pre,a.w.body.energy,a.individual.genome))
        return result

    with patch.object(prior.BASE_AGENT,'move_at',move),patch.object(prior.sim,'feed',feed):
        raw=prior.trial(seed,world,3,arm,seconds=seconds)
    for r in raw['records']:
        k=r['id']
        if r['alive'] and abs(raw['seconds']-seconds)<=TOL:
            samples[k][seconds]={x:r[x] for x in ('energy','gain','cost','meals','alive')}
        assert 0 in samples[k]
        assert len(events[k])==r['meals']
        assert abs(sum(x['credited'] for x in events[k])-r['gain'])<=TOL
    return raw,dict(samples),drive,dict(events)

def founder(identifier,local,coarse):
    lr,ls,ld,le=local;cr,cs,cd,ce=coarse
    lrec=next(x for x in lr['records'] if x['id']==identifier)
    crec=next(x for x in cr['records'] if x['id']==identifier)
    common=sorted(set(ls[identifier])&set(cs[identifier]))
    assert common and common[0]==0 and all(b-a==WINDOW for a,b in zip(common,common[1:]))
    end=common[-1]
    measures={}
    for arm,s,d,e in (('local',ls,ld,le),('coarse',cs,cd,ce)):
        first,last=s[identifier][0],s[identifier][end]
        q=Counter()
        for minute in range(end//WINDOW):q.update(d.get((identifier,minute),{}))
        meals=[x for x in e.get(identifier,()) if 0<=x['t']<end]
        nominal=sum(x['nominal'] for x in meals)
        credited=sum(x['credited'] for x in meals)
        cap_loss=sum(x['cap_loss'] for x in meals)
        baseline=q['baseline_drive']
        measures[arm]=dict(
            meals=len(meals),nominal=nominal,credited=credited,cap_loss=cap_loss,
            partial_meals=sum(x['partial'] for x in meals),
            partial_fraction=sum(x['partial'] for x in meals)/len(meals) if meals else 0.,
            credited_per_meal=credited/len(meals) if meals else 0.,
            motivation_drop=sum(x['motivation_drop'] for x in meals),
            suppression_fraction=q['suppressed_drive']/baseline if baseline else 0.,
            baseline_drive=baseline,suppressed_drive=q['suppressed_drive'],
            movement_debit=last['cost']-first['cost'],net=credited-(last['cost']-first['cost']),
            events=meals)
        assert abs(nominal-credited-cap_loss)<=TOL
        assert len(meals)==last['meals']-first['meals']
    keys=('meals','credited','cap_loss','partial_meals','partial_fraction',
          'credited_per_meal','motivation_drop','suppression_fraction',
          'movement_debit','net')
    delta={k:measures['coarse'][k]-measures['local'][k] for k in keys}
    return dict(id=identifier,common_end=end,measures=measures,delta=delta,
                endpoint=dict(local={k:lrec[k] for k in ('death','alive','energy','gain','cost','meals')},
                              coarse={k:crec[k] for k in ('death','alive','energy','gain','cost','meals')}))

def block(seed,world,seconds=HORIZON):
    rows={a:trial(seed,world,a,seconds) for a in ARMS}
    for a in ARMS:
        assert rows[a][0]['founders']==rows['local'][0]['founders']
        assert rows[a][0]['pulses']==rows['local'][0]['pulses']
        assert rows[a][0]['scheduled_food_units']==rows['local'][0]['scheduled_food_units']
    ids=[x[0] for x in rows['local'][0]['founders']]
    return dict(seed=seed,world=world,founders=[founder(k,rows['local'],rows['coarse']) for k in ids],
                endpoints={a:{k:rows[a][0][k] for k in ('alive','energy','gain','cost','meals','seconds','reason')} for a in ARMS})

def ci(xs):
    mean=st.mean(xs);half=T95*st.stdev(xs)/math.sqrt(len(xs))
    return dict(mean=mean,low=mean-half,high=mean+half,by_seed=xs)

def summarize(rows):
    metrics=('meals','credited','cap_loss','partial_meals','partial_fraction',
             'credited_per_meal','motivation_drop','suppression_fraction',
             'movement_debit','net')
    by=defaultdict(list)
    for r in rows:
        for f in r['founders']:
            for k in metrics:by[r['seed'],k].append(f['delta'][k])
    effects={k:ci([st.mean(by[s,k]) for s in SEEDS]) for k in metrics}
    deaths={a:sum(not f['endpoint'][a]['alive'] for r in rows for f in r['founders']) for a in ARMS}
    common=[f['common_end'] for r in rows for f in r['founders']]
    cap=effects['meals']['low']>0 and effects['cap_loss']['low']>0 and effects['credited']['low']<=0
    satiety=effects['meals']['low']>0 and effects['suppression_fraction']['low']>0
    credited=effects['meals']['low']>0 and effects['credited']['low']>0 and not (cap or satiety)
    labels=[k for k,v in [('energy_cap_loss',cap),('satiety_feedback',satiety),
                           ('credited_but_variable',credited)] if v]
    return dict(episodes=2*len(rows),groups=len(rows),founders=2*len(rows),
                common_minutes=sum(common)/WINDOW,
                common_end=dict(min=min(common),median=st.median(common),max=max(common)),
                effects=effects,deaths=deaths,diagnosis=labels or ['mixed_or_unresolved'],promotion=False)

def fixtures():
    g=prior.sim.enc.dna.founder(1,'turn',True)
    from dataclasses import replace
    g=replace(g,satiety_enabled=True,satiety_threshold=50.,satiety_sensitivity=.06)
    full=meal_event(0.,'A',80.,92.,g);partial=meal_event(0.,'A',90.,100.,g)
    assert full['credited']==12 and full['cap_loss']==0 and not full['partial']
    assert partial['credited']==10 and partial['cap_loss']==2 and partial['partial']
    assert partial['motivation_drop']>0
    for arm in ARMS:
        raw,*_=trial(302999,WORLDS[0],arm,40)
        assert raw==prior.trial(302999,WORLDS[0],3,arm,seconds=40)
    r=block(302999,WORLDS[0],60)
    assert len(r['founders'])==2 and all(f['common_end']==60 for f in r['founders'])
    print('LIFE262 fixtures passed')

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('test','run'))
    p.add_argument('--out',type=Path,default=Path('life262-output'));args=p.parse_args()
    if args.mode=='test':return fixtures()
    rows=[block(s,w) for s,w in itertools.product(SEEDS,WORLDS)]
    assert len(rows)==24
    args.out.mkdir(parents=True,exist_ok=True)
    for name,obj in [('worlds',rows),('summary',summarize(rows))]:
        (args.out/(name+'.json')).write_text(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
    print((args.out/'summary.json').read_text())

if __name__=='__main__':main()
