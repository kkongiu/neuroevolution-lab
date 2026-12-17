"""Isolated LIFE226 test of concentrated vs distributed forward reduction."""
import argparse, hashlib, itertools, json, platform, statistics, time
from pathlib import Path
from unittest.mock import patch
from neuroevolution import bai_life222_feasibility as base

sim=base.sim
SEEDS=range(266000,266016)
ARMS=('native','distributed','pause')
WORLDS=base.WORLDS
DOSES=(5,12)
BLOCK=100
QUOTA=25
SECONDS=240

def sham_phase(seed,world,dose,founder,block):
    return int.from_bytes(hashlib.blake2s(
        f'L226/{seed}/{world}/{dose}/{founder}/{block}'.encode(),
        digest_size=1).digest(),'little')%2==0

def trial(seed,world,dose,arm,seconds=SECONDS):
    phase={}
    planned=slowed=veto=0
    cls=base.BASE_AGENT
    original=cls.move_at
    def move(a,t,**kw):
        nonlocal planned,slowed,veto
        tick=round(t/sim.DT)
        block,j=divmod(tick,BLOCK)
        fid=a.individual.individual_id
        key=(fid,block)
        if key not in phase:
            assert j==0
            phase[key]=sham_phase(seed,world,dose,fid,block)
        pause=j<QUOTA if phase[key] else j>=BLOCK-QUOTA
        reduction=(4 if pause else 0) if arm=='pause' else 1
        if reduction:
            planned+=reduction
            temp,sensors=sim.aq.c.thermal_sense(a.w,1.)
            _,urgency=sim.aq.c.protect(a.baseline,temp,sensors,'priority')
            if a.w.body.prev_collision or urgency>0:
                veto+=reduction
            else:
                assert kw.get('forward_scale',1.)==1.
                slowed+=reduction
                kw=dict(kw,forward_scale=1.-reduction/4)
        return original(a,t,**kw)
    if arm=='native':
        data=base.trial(seed,world,dose,arm,seconds)
    else:
        with patch.object(cls,'move_at',move):
            data=base.trial(seed,world,dose,'native',seconds)
    assert planned==slowed+veto
    assert planned<=BLOCK*len(phase)
    data['arm']=arm
    return dict(result=data,planned=planned,slowed=slowed,veto=veto)

def compare(v,seconds=SECONDS):
    n=v['native']['result']
    t=v['pause']['result']
    assert all(x['result']['founders']==n['founders'] and x['result']['pulses']==n['pulses'] for x in v.values())
    def alive_at(r):
        return r['alive']==2 and r['reason']=='horizon' and abs(r['seconds']-seconds)<=base.TOL
    pairs=[]
    for arm in ARMS[:2]:
        c=v[arm]['result']
        pairs.append(dict(seed=n['seed'],world=n['world'],dose=n['dose'],control=arm,
            net=(t['gain']-t['cost'])-(c['gain']-c['cost']),gain=t['gain']-c['gain'],
            both_alive=int(alive_at(t))-int(alive_at(c)),contacts=t['contacts']-c['contacts'],
            balanced=int(t['balanced'])-int(c['balanced']),
            exposure=(v['pause']['slowed']-v[arm]['slowed'])/(8*round(seconds/sim.DT))))
    return pairs

def stat(seq):
    m=statistics.mean(seq)
    h=2.13145*statistics.stdev(seq)/4
    return dict(mean=m,low=m-h,high=m+h)

def run(out):
    start=time.perf_counter()
    rows=[]; pairs=[]
    for s,w,d in itertools.product(SEEDS,WORLDS,DOSES):
        v={a:trial(s,w,d,a) for a in ARMS}
        pairs.extend(compare(v))
        rows.extend(v.values())
    assert len(rows)==192 and len(pairs)==128
    metrics=('net','gain','both_alive','contacts','balanced','exposure')
    results={a:{m:stat([statistics.mean(r[m] for r in pairs if r['control']==a and r['seed']==s)
                             for s in SEEDS]) for m in metrics} for a in ARMS[:2]}
    intervals=results['distributed']['exposure']
    summary=dict(stage=226,episodes=len(rows),python=platform.python_version(),runtime_s=time.perf_counter()-start,
        exposure={a:{k:sum(r[k] for r in rows if r['result']['arm']==a)
                    for k in ('planned','slowed','veto')} for a in ARMS},
        exposure_unit="quarter scale-step",paired=results,
        gate=dict(exposure_matched=-.03<=intervals['low'] and intervals['high']<=.03,
            intervention_exercised=all(sum(r["slowed"] for r in rows if r["result"]["arm"]==a)>0 for a in ARMS[1:]),
            net_over_both=all(x['net']['low']>0 for x in results.values()),
            intake_noninferior=all(x['gain']['low']>=-12 for x in results.values()),
            survival_noninferior=all(x['both_alive']['low']>=-.05 for x in results.values()),
            contacts_noninferior=all(x['contacts']['high']<=100 for x in results.values())),promotion=False)
    out.mkdir(parents=True,exist_ok=True)
    for name,value in [('summary.json',summary),('world-results.json',rows),('paired.json',pairs)]:
        (out/name).write_text(json.dumps(value,allow_nan=False,separators=(',',':')))
    print(json.dumps(summary,allow_nan=False))

def test():
    assert abs(BLOCK*sim.DT-5)<1e-12
    a=(266990,WORLDS[0],5)
    v={k:trial(*a,k,25) for k in ARMS}
    assert v['native']['result']==base.trial(*a,'native',25)
    for k in ARMS[1:]:
        assert v[k]['planned']==2*5*BLOCK
        assert v[k]['planned']==v[k]['slowed']+v[k]['veto']
    assert v['pause']==trial(*a,'pause',25)
    assert len(compare(v,25))==2
    print('LIFE226 fixtures passed')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('test','run'))
    p.add_argument('out',nargs='?',default='life226-output')
    a=p.parse_args()
    if a.mode=='test': test()
    else: run(Path(a.out))
