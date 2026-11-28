"""R26A: isolated sensory memory, no new learned weights."""
import argparse,gzip,json,math,random
from dataclasses import dataclass
from pathlib import Path
from types import MethodType
from neuroevolution import flyloop_r25b as p

SEEDS=tuple(range(35100,35112))+tuple(range(40100,40112))
ANGLES=(0,45,-45,70,-70)
SPEEDS=(0.,.6)
BLACKOUTS=(0,1,2)
ODORS=(True,False)
ARMS=('none','short','long','uncompensated')
DT=p.DT
HORIZON=75
START=3
DURATIONS=dict(none=0.,short=1.,long=2.,uncompensated=2.)

@dataclass
class Memory:
    duration:float
    compensate:bool=True
    bearing:float=0.
    size:float=0.
    age:float=0.
    confidence:float=0.
    seen:bool=False

    def update(self,retina,centers,width,elapsed,yaw):
        """No world object or true target pose enters this function."""
        total=sum(retina)
        if total>1e-9:
            self.seen=True;self.age=0.;self.confidence=1.
            self.bearing=sum(x*a for x,a in zip(retina,centers))/total
            self.size=total*width
            return tuple(retina)
        if not self.seen or self.duration<=0.:
            self.confidence=0.
            return (0.,)*len(centers)
        self.age+=elapsed
        if self.compensate:self.bearing=p.r.wrap(self.bearing-yaw)
        self.confidence=math.exp(-3*self.age/self.duration) if self.age<self.duration-1e-10 else 0.
        if not self.confidence:return (0.,)*len(centers)
        center=max(centers[0],min(centers[-1],self.bearing))
        half=self.size/2
        return tuple(self.confidence*max(0.,min(a+width/2,center+half)-max(a-width/2,center-half))/width for a in centers)

def episode(seed,angle,speed,blackout,odor_on,arm,horizon=HORIZON):
    w=p.r.WindowWorld(45100,0,'free')
    q=w.body;q.x=q.y=11.;q.heading=0.;q.speed=speed;q.turn=0.;q.energy=50.
    w.visited={(11,11)}
    source=(11+3*math.cos(math.radians(angle)),11+3*math.sin(math.radians(angle)))
    w.initial_food=(source,);w.food=[source]
    w.micro_integrate=MethodType(p.g.ground_integrate,w)
    eye=p.r.CompoundEye();brain=p.r1.Circuit(seed,'recurrent')
    mem=Memory(DURATIONS[arm],arm!='uncompensated')
    trace=[];cost=gain=distance=rotation=0.;misses=0;inside=False;meal=None
    yaw=0.;elapsed=0.;reacquired=None;aligned=None;pre_seen=False;at_reveal=False
    end=START+int(blackout/p.r1.DT+1e-8)
    hidden_steps=0;memory_steps=0;errors=[]
    for t in range(horizon):
        if not w.food or q.energy<=0 or q.integrity<=0:break
        hidden=START<=t<end
        if t==end:at_reveal=True
        prox,_=eye.observe(w,masked=True)
        _,odor=p.b.odor(w,eye,False)
        if not odor_on:odor=(0.,)*eye.sectors
        retina=(0.,)*eye.sectors if hidden else p.retina(w,eye,source)
        if t<START and sum(retina)>1e-9:pre_seen=True
        if t>=end and reacquired is None and sum(retina)>1e-9:reacquired=t*p.r1.DT
        virtual=mem.update(retina,eye.centers,eye.width,elapsed,yaw)
        if t>=end and aligned is None and abs(p.bearing(w,source))<=math.radians(20):aligned=t*p.r1.DT
        _,wo=p.b.weights('adaptive',1-q.energy/100.,.5)
        fused,alpha=p.fuse(odor,virtual,'soft')
        cue=tuple(wo*x for x in fused)
        obs=w.perceive()
        base,_,_=brain.forward((obs[0],*eye.pooled(prox),*obs[4:]))
        cmd=p.d.command(base,prox,cue,.6,eye,'affordance')
        yaw=elapsed=0.
        if hidden and mem.confidence>0:
            errors.append(abs(p.r.wrap(mem.bearing-p.bearing(w,source))))
        for _ in range(p.r12.SUBSTEPS):
            if not w.food or q.energy<=0 or q.integrity<=0:break
            x,y,h=q.x,q.y,q.heading
            st=w.micro_integrate(cmd)
            yaw+=q.turn*DT;elapsed+=DT
            tick=len(trace)+1;time=tick*DT
            dist=math.dist((q.x,q.y),source)
            distance+=math.dist((x,y),(q.x,q.y))
            rotation+=abs(p.r.wrap(q.heading-h))
            if dist<=1.:inside=True
            elif inside:misses+=1;inside=False
            cost+=st['metabolic_cost'];gain+=st['food_gain']
            if st['consumed'] is not None:meal=time
            hidden_steps+=int(hidden)
            memory_steps+=int(hidden and mem.confidence>0 and sum(virtual)>1e-9)
            trace.append(dict(tick=tick,position=(q.x,q.y),heading=q.heading,
                speed=q.speed,turn=q.turn,bearing=p.bearing(w,source),distance=dist,
                command=cmd,retina=retina,virtual=virtual,odor=odor,hidden=hidden,
                memory_bearing=mem.bearing,memory_size=mem.size,memory_age=mem.age,
                confidence=mem.confidence,visual_weight=alpha,energy=q.energy))
    assert abs(50-cost+gain-q.energy)<1e-7
    assert (meal is not None)==(not w.food)
    reveal=end*p.r1.DT
    return dict(seed=seed,angle=angle,speed=speed,blackout=blackout,odor=odor_on,arm=arm,
        source=source,steps=len(trace),meal=meal,restricted=meal if meal is not None else horizon*p.r1.DT,
        pre_seen=pre_seen,at_reveal=at_reveal,meal_before=meal is not None and meal<=START*p.r1.DT,
        meal_during=blackout>0 and meal is not None and START*p.r1.DT<meal<=reveal,
        reacquire_delay=None if reacquired is None else reacquired-reveal,
        alignment_delay=None if aligned is None else aligned-reveal,
        distance=distance,rotation=rotation,misses=misses,hidden_steps=hidden_steps,
        memory_steps=memory_steps,memory_error=mean(errors),trace=trace)

def mean(xs):
    xs=list(xs)
    return sum(xs)/len(xs) if xs else None

def aggregate(rows):
    risk=[x for x in rows if x['at_reveal'] and x['pre_seen']]
    return dict(n=len(rows),meal=mean(x['meal'] is not None for x in rows),
        restricted=mean(x['restricted'] for x in rows),
        meal_before=mean(x['meal_before'] for x in rows),
        meal_during=mean(x['meal_during'] for x in rows),
        at_risk=len(risk),reacquired=mean(x['reacquire_delay'] is not None for x in risk),
        reacquired_2s=mean(x['reacquire_delay'] is not None and x['reacquire_delay']<=2 for x in risk),
        reacquire_delay=mean(x['reacquire_delay'] for x in risk if x['reacquire_delay'] is not None),
        aligned_2s=mean(x['alignment_delay'] is not None and x['alignment_delay']<=2 for x in risk),
        distance=mean(x['distance'] for x in rows),rotation=mean(x['rotation'] for x in rows),
        near_miss=mean(x['misses']>0 for x in rows),
        memory_error=mean(x['memory_error'] for x in rows if x['memory_error'] is not None),
        memory_fraction=sum(x['memory_steps'] for x in rows)/max(1,sum(x['hidden_steps'] for x in rows)))

def shard(seed,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);rows=[]
    with (out/f'{seed}.jsonl.gz').open('wb') as f:
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,filename='') as z:
            for angle in ANGLES:
                for speed in SPEEDS:
                    for blackout in BLACKOUTS:
                        for odor in ODORS:
                            for arm in ARMS:
                                ep=episode(seed,angle,speed,blackout,odor,arm)
                                z.write((json.dumps(ep,sort_keys=True,separators=(',',':'))+'\n').encode())
                                rows.append({k:v for k,v in ep.items() if k!='trace'})
    (out/f'{seed}-summary.json').write_text(json.dumps(rows,sort_keys=True,separators=(',',':')))

def combine(directory):
    rows=[]
    for seed in SEEDS:
        paths=list(Path(directory).rglob(f'{seed}-summary.json'));assert len(paths)==1
        part=json.loads(paths[0].read_text())
        assert len(part)==240
        assert {(x['seed'],x['angle'],x['speed'],x['blackout'],x['odor'],x['arm']) for x in part}=={(seed,a,s,b,o,m) for a in ANGLES for s in SPEEDS for b in BLACKOUTS for o in ODORS for m in ARMS}
        rows.extend(part)
    summary={};contrasts={}
    for cohort,seeds in (('all',SEEDS),('old',SEEDS[:12]),('new',SEEDS[12:])):
        summary[cohort]={};contrasts[cohort]={}
        for blackout in BLACKOUTS:
            for odor in ODORS:
                key=f'{blackout}s_odor_{odor}'
                scope=[x for x in rows if x['seed'] in seeds and x['blackout']==blackout and x['odor']==odor]
                summary[cohort][key]={a:aggregate([x for x in scope if x['arm']==a]) for a in ARMS}
                contrasts[cohort][key]={}
                for arm in ARMS[1:]:
                    contrasts[cohort][key][arm]={}
                    for metric in ('meal','restricted'):
                        ds=[]
                        for seed in seeds:
                            def score(a):
                                return mean(float(x['meal'] is not None) if metric=='meal' else x[metric] for x in scope if x['seed']==seed and x['arm']==a)
                            ds.append(score(arm)-score('none'))
                        rng=random.Random(2601)
                        boot=sorted(mean(rng.choices(ds,k=len(ds))) for _ in range(2000))
                        contrasts[cohort][key][arm][metric]=dict(delta=mean(ds),interval=[boot[50],boot[1949]])
    return dict(summary=summary,contrasts=contrasts,diagnostic_only=True)

if __name__=='__main__':
    pcli=argparse.ArgumentParser();pcli.add_argument('--seed',type=int);pcli.add_argument('--out');pcli.add_argument('--combine');args=pcli.parse_args()
    if args.combine:print(json.dumps(combine(args.combine),indent=2))
    else:
        assert args.seed in SEEDS
        shard(args.seed,args.out)
