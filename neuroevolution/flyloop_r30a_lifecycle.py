"""R30A3: autonomous live offspring in a shared arena, no mutations."""
import argparse,json,math,random
from dataclasses import replace
from pathlib import Path
from neuroevolution import flyloop_r30a_encounter as enc
m=enc.mating
aq=enc.aq
DT=enc.DT
SEEDS=(35100,35101,42100,42101)
CONTEXTS=(48200,48201,48202,48203)
INTERVALS=(5,10)
MODES=enc.MODES
HORIZON=1200
MAX_POPULATION=24

class Agent(enc.Agent):
    def __init__(self,individual,env,index,position,heading,energy,genes,born):
        super().__init__(individual,env,index,position,heading,energy)
        self.genes=genes;self.born=born;self.ready_at=born
        self.partner=(0.,0.);self.initial_energy=energy
        self.parent_debit=0.;self.death=None
    def state(self,t):
        b=self.w.body
        return m.Organism(self.individual,self.genes,(b.x,b.y),b.energy,max(0.,t-self.born),
            max(0.,self.ready_at-t),b.integrity)
    def move_at(self,t):
        if not m.available(self.state(t)):self.motivation=0.
        return self.move()

def separate(agents,old):
    # Simultaneous conservative rollback: any overlapping pair reverts to
    # its previous positions. Repeat because rollback may create another overlap.
    hit=set()
    while True:
        pairs=[(a,b) for i,a in enumerate(agents) for b in agents[i+1:]
            if math.dist((a.w.body.x,a.w.body.y),(b.w.body.x,b.w.body.y))<.6-1e-10]
        if not pairs:break
        ids={a.individual.individual_id for pair in pairs for a in pair}
        if ids<=hit:raise AssertionError('pre-existing overlap')
        hit.update(ids)
        for a in agents:
            k=a.individual.individual_id
            if k in hit:
                b=a.w.body;b.x,b.y=old[k];b.speed=0.;b.prev_collision=1
    return hit

def placement(child,a,b,live):
    """Try local collision-free offsets; no birth if space unavailable."""
    x,y=child.position
    dx=b.position[0]-a.position[0];dy=b.position[1]-a.position[1]
    theta=math.atan2(dy,dx)+math.pi/2
    for r in (.7,1.,1.2):
        for i in range(8):
            angle=theta+i*math.pi/4
            p=(x+r*math.cos(angle),y+r*math.sin(angle))
            if any(math.dist(p,o.position)<.6-1e-10 for o in live):continue
            if not (.3<=p[0]<=21.7 and .3<=p[1]<=21.7):continue
            return p,angle
    return None

def feed(agents,food,t):
    fed=set();meals=0
    for p in list(food):
        candidates=[a for a in agents if a.individual.individual_id not in fed and
            a.state(t).alive and a.w.body.energy<95. and math.dist(a.state(t).position,p)<=.55]
        if not candidates:continue
        a=min(candidates,key=lambda a:(math.dist(a.state(t).position,p),a.individual.individual_id))
        gain=min(12.,100.-a.w.body.energy);a.w.body.energy+=gain;a.gain+=gain;a.meals+=1
        fed.add(a.individual.individual_id);food.remove(p);meals+=1
    return meals

def episode(seed,env,interval,mode,horizon=HORIZON,limit=MAX_POPULATION,birth_transform=None,founder_override=None,live_limit=None,physical_seconds=False,observer=None,predators=0,prey_count=2):
    assert prey_count>=2 and predators>=0
    assert live_limit is None or prey_count+predators<=live_limit
    if physical_seconds:
        ticks=round(horizon/DT)
        assert abs(ticks*DT-horizon)<1e-8
        horizon=math.ceil(ticks/4)
    else:ticks=horizon*4
    rng=random.Random(seed*17311+env*7919)
    angle=rng.uniform(-math.pi,math.pi)
    center=(11.+4*math.cos(angle),11.+4*math.sin(angle));axis=(-math.sin(angle),math.cos(angle))
    agents={}
    for i in range(prey_count):
        sign=(-1,1)[i%2]
        pos=tuple(x+sign*y for x,y in zip(center,axis))
        if i>=2:
            candidates=[(1.+x,1.+y) for x in range(21) for y in range(21)]
            pos=next(p for p in candidates if all(math.dist(p,a.state(0).position)>=.8 for a in agents.values()) and all(math.dist(p,(4.+j*2.,4.))>=.8 for j in range(predators)))
        g=replace(enc.dna.founder(seed,'turn',True),satiety_enabled=True,
            satiety_threshold=50.,satiety_sensitivity=.06)
        if i%2:g=replace(g,brake='constant')
        genes=m.ReproductiveGenes()
        if founder_override is not None and i==0:g,genes=founder_override
        individual=m.genetics.Individual(f'A-{i}',0,(),g)
        agents[individual.individual_id]=Agent(individual,env,0,pos,rng.uniform(-math.pi,math.pi),90.,
            genes,-30.)
    species={k:'prey' for k in agents}
    attacks=[];last_attack={}
    for i in range(predators):
        k=f'P-{i}'
        pos=(4.+i*2.,4.)
        g=replace(enc.dna.founder(seed,'turn',True),satiety_enabled=True,satiety_threshold=50.,satiety_sensitivity=.06)
        individual=m.genetics.Individual(k,0,(),g)
        agents[k]=Agent(individual,env,0,pos,rng.uniform(-math.pi,math.pi),90.,
            m.ReproductiveGenes(threshold=75.,cooldown=50.),-30.)
        species[k]='predator'
    initial=90.*len(agents)
    assert len(agents)==prey_count+predators
    # Preserve source geometry and deterministic source order. Adjust only pulse interval.
    w=next(iter(agents.values())).w
    base=enc.fields.plan(w,env,0,horizon*10//interval,4)
    plan=tuple((t*interval//10,p,q) for t,p,q in base if t*interval//10<ticks)
    food=[];cursor=0;births=[];deaths=[];trace=[];blocked_births=0;contacts=0
    end=0;reason='horizon';peak=len(agents);supplied=0;meals=0
    for tick in range(ticks):
        t=tick*DT;end=tick
        live=[a for _,a in sorted(agents.items()) if a.state(t).alive]
        if not live:reason='extinction';break
        while cursor<len(plan) and plan[cursor][0]==tick:
            food.append(plan[cursor][1]);cursor+=1;supplied+=1
        snapshot=tuple(a.state(t) for a in live)
        if tick%4==0:
            for a in live:
                k=a.individual.individual_id
                own=tuple(o for o in snapshot if species[o.id]==species[k])
                targets=food if species[k]=='prey' else [o.position for o in snapshot if species[o.id]=='prey']
                a.decide(targets,own,t,mode)
        if observer is not None and tick%20==0:
            observer(t,tuple(food),tuple((o.id,o.position,o.energy) for o in snapshot))
        old={a.individual.individual_id:a.state(t).position for a in live}
        steps=[a.move_at(t) for a in live]
        hit=separate(live,old);contacts+=len(hit)
        meals+=feed([a for a in live if species[a.individual.individual_id]=='prey'],food,t)
        for a in live:
            k=a.individual.individual_id
            if species[k]!='predator' or a.w.body.energy>=60 or not a.state(t).alive or t-last_attack.get(k,-100.)<2.:continue
            targets=[b for b in live if species[b.individual.individual_id]=='prey' and b.state(t).alive and math.dist(a.state(t).position,b.state(t).position)<=.8]
            if not targets:continue
            b=min(targets,key=lambda b:(math.dist(a.state(t).position,b.state(t).position),b.individual.individual_id))
            debit=min(6.,b.w.body.energy,(100-a.w.body.energy)/.75)
            a.w.body.energy+=.75*debit;a.gain+=.75*debit
            b.w.body.energy-=debit;b.gain-=debit
            last_attack[k]=t
            attacks.append(dict(time=t,predator=k,prey=b.individual.individual_id,debit=debit,loss=.25*debit))
        for a,st in zip(live,steps):
            k=a.individual.individual_id
            a.finish(old[k],st,k in hit)
            if not a.state(t+DT).alive:
                a.death=t+DT;deaths.append(dict(id=k,time=t+DT,energy=a.w.body.energy,
                    cause='injury' if a.w.body.integrity<=0 else 'starvation'))
        end=tick+1;t=end*DT
        current=[a.state(t) for _,a in sorted(agents.items()) if a.state(t).alive]
        by_id={o.id:o for o in current}
        for ka,kb in (pair for kind in ('prey','predator') for pair in m.choices([o for o in current if species[o.id]==kind])):
            a,b=by_id[ka],by_id[kb]
            if live_limit is None and len(agents)>=limit:reason='safety_cap';break
            if live_limit is not None and len(by_id)>=live_limit:blocked_births+=1;continue
            pa,pb,c,event=m.reproduce(a,b,seed=env*100000+seed,index=len(births))
            where=placement(c,a,b,list(by_id.values()))
            if where is None:blocked_births+=1;continue
            pos,heading=where
            if birth_transform is not None:
                c,event=birth_transform(a,b,c,event)
            for parent,after in ((a,pa),(b,pb)):
                obj=agents[parent.id]
                obj.parent_debit+=parent.energy-after.energy
                obj.w.body.energy=after.energy;obj.ready_at=t+after.refractory
                by_id[parent.id]=after
            child=Agent(c.individual,env,0,pos,heading,c.energy,c.genes,t)
            assert c.id not in agents
            agents[c.id]=child;by_id[c.id]=child.state(t);species[c.id]=species[ka]
            births.append(dict(time=t,child=c.id,generation=c.individual.generation,parents=[ka,kb],
                energy=c.energy,position=pos,event=event))
        peak=max(peak,len(by_id))
        if end%20==0 or reason=='safety_cap':
            trace.append(dict(time=t,alive=len(by_id),positions={k:o.position for k,o in by_id.items()},
                energy={k:o.energy for k,o in by_id.items()},births=len(births),deaths=len(deaths)))
        if reason=='safety_cap':break
    final_t=end*DT
    for a in agents.values():
        assert abs(a.initial_energy-a.cost+a.gain-a.parent_debit-a.w.body.energy)<1e-7
    assert supplied==len(food)+meals==len(food)+sum(a.meals for a in agents.values())
    cost=sum(a.cost for a in agents.values());gain=sum(a.gain for a in agents.values())
    total=sum(a.w.body.energy for a in agents.values())
    assert abs(initial-cost+gain-2*m.OVERHEAD*len(births)-total)<1e-6
    if birth_transform is None:
        assert all(not e['event']['mutations'] for e in births)
    records=[dict(id=a.individual.individual_id,genome=a.individual.genome.fingerprint,
        generation=a.individual.generation,parents=a.individual.parents,born=a.born,death=a.death,
        age=a.state(a.death if a.death is not None else final_t).age,alive=a.state(final_t).alive,energy=a.w.body.energy,
        meals=a.meals,cost=a.cost,gain=a.gain) for _,a in sorted(agents.items())]
    for e in births:
        assert all(e['time']-agents[p].born>=m.MATURITY-1e-9 for p in e['parents'])
    offspring=[r for r in records if r['generation']>0]
    mature=[r for r in offspring if (r['death'] if r['death'] is not None else final_t)-r['born']>=m.MATURITY]
    extra=dict(species=species,attacks=attacks) if predators else {}
    return dict(**extra,seed=seed,env=env,interval=interval,mode=mode,reason=reason,seconds=final_t,
        births=births,deaths=deaths,records=records,trace=trace,peak=peak,
        alive=sum(r['alive'] for r in records),offspring_fed=sum(r['meals']>0 for r in offspring),
        offspring_mature=len(mature),offspring_reproduced=len({p for e in births for p in e['parents'] if agents[p].individual.generation>0}),
        max_generation=max(r['generation'] for r in records),blocked_births=blocked_births,
        contacts=contacts,supplied=supplied,meals=meals,cost=cost,gain=gain,energy=total)

def run():
    rows=[episode(s,e,i,m0) for s in SEEDS for e in CONTEXTS for i in INTERVALS for m0 in MODES]
    summary={}
    for i in INTERVALS:
        for mode in MODES:
            rr=[r for r in rows if (r['interval'],r['mode'])==(i,mode)]
            n=len(rr)
            summary[f'{i}/{mode}']=dict(n=n,any_birth=sum(bool(r['births']) for r in rr)/n,
                births=sum(len(r['births']) for r in rr)/n,offspring_fed=sum(r['offspring_fed'] for r in rr),
                offspring_mature=sum(r['offspring_mature'] for r in rr),offspring_reproduced=sum(r['offspring_reproduced'] for r in rr),
                generation2_fraction=sum(r['max_generation']>=2 for r in rr)/n,
                max_generation=max(r['max_generation'] for r in rr),alive=sum(r['alive'] for r in rr)/n,
                extinction=sum(r['reason']=='extinction' for r in rr)/n,
                capped=sum(r['reason']=='safety_cap' for r in rr),peak=max(r['peak'] for r in rr))
    return dict(summary=summary,rows=rows)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    r=run();Path(a.out).write_text(m.genetics.canonical(r));print(json.dumps(r['summary'],indent=2))
