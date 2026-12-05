"""R30A3: autonomous live offspring in a shared arena, no mutations."""
import argparse,json,math,random
from neuroevolution import flyloop_r30b as mutation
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
    def move_at(self,t,**kwargs):
        if not m.available(self.state(t)):self.motivation=0.
        return self.move(**kwargs)

def swept_gap(p,q,u,v):
    """Minimum simultaneous separation on the two straight displacement segments."""
    a=(p[0]-u[0],p[1]-u[1]);b=(q[0]-v[0]-a[0],q[1]-v[1]-a[1])
    d=b[0]**2+b[1]**2
    t=max(0.,min(1.,-(a[0]*b[0]+a[1]*b[1])/d)) if d else 0.
    return math.hypot(a[0]+t*b[0],a[1]+t*b[1])

def focal_slide(live,old,k,species):
    """Conservative tangential response for one unambiguous ragno-ragno collision."""
    if k not in old:return set()
    by_id={a.individual.individual_id:a for a in live}
    new={i:(a.w.body.x,a.w.body.y) for i,a in by_id.items()}
    colliding=lambda i:[j for j in new if j!=i and math.dist(new[i],new[j])<.6-1e-10]
    partners=colliding(k)
    if len(partners)!=1:return set()
    j=partners[0]
    if species[j]!='predator' or colliding(j)!=[k]:return set()
    if any(by_id[i].w.body.prev_collision for i in (k,j)):return set()
    dx=old[j][0]-old[k][0];dy=old[j][1]-old[k][1]
    d=math.hypot(dx,dy)
    if d<.6-1e-10:return set()
    nx,ny=dx/d,dy/d
    normal=(new[j][0]-new[k][0])*nx+(new[j][1]-new[k][1])*ny
    amount=max(0.,(.600000001-normal)/2)
    cand={k:(new[k][0]-amount*nx,new[k][1]-amount*ny),j:(new[j][0]+amount*nx,new[j][1]+amount*ny)}
    if swept_gap(old[k],cand[k],old[j],cand[j])<.6-1e-10:return set()
    for i,p in cand.items():
        w=by_id[i].w;o=old[i]
        n=max(1,math.ceil(math.dist(o,p)/.01))
        if any(w.blocked(o[0]+(p[0]-o[0])*t/n,o[1]+(p[1]-o[1])*t/n) for t in range(1,n+1)):return set()
        for u in new:
            if u in cand:continue
            if min(swept_gap(o,p,old[u],new[u]),math.dist(p,old[u]))<.6-1e-10:return set()
    for i,p in cand.items():
        b=by_id[i].w.body
        proposed=math.dist(old[i],new[i])
        b.speed*=min(1.,math.dist(old[i],p)/proposed) if proposed>1e-12 else 0.
        b.x,b.y=p;b.prev_collision=1
    return set(cand)

def separate(agents,old,collision_pairs=None):
    # Simultaneous conservative rollback: any overlapping pair reverts to
    # its previous positions. Repeat because rollback may create another overlap.
    hit=set()
    while True:
        pairs=[(a,b) for i,a in enumerate(agents) for b in agents[i+1:]
            if math.dist((a.w.body.x,a.w.body.y),(b.w.body.x,b.w.body.y))<.6-1e-10]
        if not pairs:break
        if collision_pairs is not None:
            collision_pairs.update((a.individual.individual_id,b.individual.individual_id) for a,b in pairs)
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

def random_birth_position(rng,blocked,live,tries=80,center=None,radius=None):
    """Sample a free location independent of prey and food positions."""
    offsets=((0.,0.),)+tuple((.3*math.cos(i*math.pi/4),.3*math.sin(i*math.pi/4)) for i in range(8))
    for _ in range(tries):
        if center is None:
            p=(rng.uniform(.3,21.7),rng.uniform(.3,21.7))
        else:
            r=radius*math.sqrt(rng.random())
            theta=rng.uniform(-math.pi,math.pi)
            p=(center[0]+r*math.cos(theta),center[1]+r*math.sin(theta))
            if not all(.3<=v<=21.7 for v in p):continue
        if any(blocked(p[0]+x,p[1]+y) for x,y in offsets):continue
        if any(math.dist(p,o.position)<.6-1e-10 for o in live):continue
        return p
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

PREDATOR_CAP=85.
def predation_debit(predator_energy,prey_energy):
    return max(0.,min(6.*DT,prey_energy,(PREDATOR_CAP-predator_energy)/.75))

def food_pulse_sites(origin, sites, units, layout):
    if layout=='clustered':return (origin,)*units
    if layout!='distributed' or units!=5 or len(sites)!=4 or origin not in sites:
        raise ValueError('Distributed layout requires five units and four known sources')
    return (origin,origin)+tuple(p for p in sites if p!=origin)

def episode(seed,env,interval,mode,horizon=HORIZON,limit=MAX_POPULATION,birth_transform=None,founder_override=None,live_limit=None,physical_seconds=False,observer=None,predators=0,rare=False,prey_count=2,food_multiplier=1,checkpoint=None,predator_genome_transform=None,predator_energy_floor=False,predator_survival_floor=False,predator_mating_gate_only=False,predator_reproduction_cost=m.OVERHEAD,predator_reproduction_reserve=m.MIN_RESERVE,food_layout='clustered', initial_predator=None, hunt_observer=None, random_birth_species=(),predator_birth_radius=None,focal_spider_birth=None,mute_focal_partner_cues=False,focal_follow_s=150.,focal_forward_scale=1.,focal_basal_scale=1.,focal_motion_observer=None,focal_collision_observer=None,slide_focal_spider_contact=False):
    if physical_seconds:
        ticks=round(horizon/DT)
        assert abs(ticks*DT-horizon)<1e-8
        horizon=math.ceil(ticks/4)
    else:ticks=horizon*4
    if any(sp not in ('prey','predator') for sp in random_birth_species):
        raise ValueError('Unknown species for randomized births')
    if predator_birth_radius is not None and (not math.isfinite(predator_birth_radius) or predator_birth_radius<=0 or 'predator' not in random_birth_species):
        raise ValueError('A positive finite radius requires randomized predator births')
    if focal_spider_birth is not None and (not isinstance(focal_spider_birth,int) or focal_spider_birth<1 or focal_follow_s<m.MATURITY):
        raise ValueError('Invalid focal offspring or follow-up duration')
    if mute_focal_partner_cues and focal_spider_birth is None:
        raise ValueError('Need a focal offspring to disable partner cues')
    if not all(math.isfinite(x) and x>0 for x in (focal_forward_scale,focal_basal_scale)):
        raise ValueError('Invalid focal mechanics factors')
    focal=None
    focal_hunt={}
    focal_slide_ticks=0
    focal_cue_decisions=0
    first_prey_gain_s={}
    birth_rng={sp:random.Random((seed+1)*10000019+(env+1)*7919+salt)
               for sp,salt in (('prey',1723),('predator',7219)) if sp in random_birth_species}
    rng=random.Random(seed*17311+env*7919)
    angle=rng.uniform(-math.pi,math.pi)
    center=(11.+4*math.cos(angle),11.+4*math.sin(angle));axis=(-math.sin(angle),math.cos(angle))
    agents={}
    for i,sign in enumerate((-1,1)):
        pos=tuple(x+sign*y for x,y in zip(center,axis))
        g=replace(enc.dna.founder(seed,'turn',True),satiety_enabled=True,
            satiety_threshold=50.,satiety_sensitivity=.06)
        if i:g=replace(g,brake='constant')
        genes=m.ReproductiveGenes()
        if founder_override is not None and i==0:g,genes=founder_override
        individual=m.genetics.Individual(f'A-{i}',0,(),g)
        agents[individual.individual_id]=Agent(individual,env,0,pos,rng.uniform(-math.pi,math.pi),90.,
            genes,-30.)
    for i in range(2,prey_count):
        pos=(8.+(i-2)%5*2.,3.+(i-2)//5*2.)
        if any(math.dist(pos,a.state(0).position)<.6 for a in agents.values()):
            pos=next((x,y) for x in range(8,21,2) for y in range(3,21,2) if all(math.dist((x,y),a.state(0).position)>=.6 for a in agents.values()))
        g=replace(enc.dna.founder(seed,'turn',True),satiety_enabled=True,satiety_threshold=50.,satiety_sensitivity=.06)
        if i%2:g=replace(g,brake='constant')
        k=f'A-{i}'
        agents[k]=Agent(m.genetics.Individual(k,0,(),g),env,0,pos,rng.uniform(-math.pi,math.pi),90.,m.ReproductiveGenes(),-30.)
    species={k:'prey' for k in agents}
    for i in range(predators):
        pos=(3.,3.+i*2.)
        g=replace(enc.dna.founder(seed,'turn',True),satiety_enabled=True,satiety_threshold=50.,satiety_sensitivity=.06)
        if predator_genome_transform is not None:g=predator_genome_transform(g,i)
        k=f'P-{i}'
        agents[k]=Agent(m.genetics.Individual(k,0,(),g),env,0,pos,rng.uniform(-math.pi,math.pi),90.,m.ReproductiveGenes(threshold=75.,cooldown=50.),-30.)
        species[k]='predator'
    if initial_predator is not None:
        assert predators>0
        donor=initial_predator
        original=agents['P-0']
        a=Agent(replace(donor['individual'],individual_id='P-0'),env,0,
                donor.get('position',original.state(0).position),original.w.body.heading,
                donor['energy'],donor['genes'],-donor['age'])
        a.ready_at=donor['refractory']
        a.w.body.integrity=donor['integrity']
        a.brain=donor['brain']
        agents['P-0']=a
    initial=sum(a.initial_energy for a in agents.values())
    predation_loss=0.;attacks=0;transfers={k:0. for k in agents}
    population=[]
    # Preserve source geometry and deterministic source order. Adjust only pulse interval.
    w=next(iter(agents.values())).w
    base=enc.fields.plan(w,env,0,horizon*10//interval,4)
    plan=tuple((t*interval//10,p,q) for t,p,q in base if t*interval//10<ticks)
    if food_layout not in ('clustered','distributed') or (food_layout=='distributed' and food_multiplier!=5):
        raise ValueError('Invalid food layout or unit count')
    food_sites=tuple(dict.fromkeys(p for _,p,_ in base))
    if food_layout=='distributed' and len(food_sites)!=4:
        raise ValueError('Distributed layout needs four mapped food sources')
    food=[];cursor=0;births=[];deaths=[];trace=[];blocked_births=0;contacts=0
    end=0;reason='horizon';peak=len(agents);supplied=0;meals=0
    energy_topup={}
    topup_ticks=0
    threshold_bypass_births=0
    relaxed_budget_births=0
    predator_reproduction_births=0
    def topup(a,t):
        nonlocal topup_ticks
        if not (predator_energy_floor or predator_survival_floor):
            return
        k=a.individual.individual_id
        body=a.w.body
        if species[k]!='predator' or (body.energy<=0 and not predator_survival_floor) or body.integrity<=0 or t-a.born<m.MATURITY-1e-9:
            return
        floor=(m.MIN_RESERVE if predator_survival_floor else max(a.genes.threshold,m.MIN_RESERVE+a.genes.investment+m.OVERHEAD)+0.01)
        extra=max(0.,floor-body.energy)
        if extra:
            body.energy+=extra
            energy_topup[k]=energy_topup.get(k,0.)+extra
            topup_ticks+=1
    for tick in range(ticks):
        t=tick*DT;end=tick
        live=[a for _,a in sorted(agents.items()) if a.state(t).alive]
        if not live:reason='extinction';break
        focus=hunt_observer('start',t,live,species,transfers) if hunt_observer is not None else ()
        while cursor<len(plan) and plan[cursor][0]==tick:
            packet=food_pulse_sites(plan[cursor][1],food_sites,food_multiplier,food_layout)
            assert len(packet)==food_multiplier
            food.extend(packet);cursor+=1;supplied+=len(packet)
        if predator_energy_floor or predator_survival_floor:
            for a in live:topup(a,t)
        snapshot=tuple(a.state(t) for a in live)
        if tick%4==0:
            for a in live:
                k=a.individual.individual_id
                own=species[k]
                cues=food if own=='prey' else [o.position for o in snapshot if species[o.id]=='prey']
                is_focal=focal is not None and k==focal['id']
                cue_mode='off' if is_focal and mute_focal_partner_cues else mode
                a.decide(cues,tuple(o for o in snapshot if species[o.id]==own),t,cue_mode)
                if is_focal and a.motivation>0.:focal_cue_decisions+=1
        if observer is not None and tick%20==0:
            observer(t,tuple(food),tuple((o.id,o.position,o.energy) for o in snapshot))
        old={a.individual.individual_id:a.state(t).position for a in live}
        steps=[a.move_at(t,forward_scale=focal_forward_scale,basal_scale=focal_basal_scale)
               if focal is not None and a.individual.individual_id==focal['id'] else a.move_at(t) for a in live]
        slid=focal_slide(live,old,focal['id'],species) if slide_focal_spider_contact and focal is not None else set()
        if slid:focal_slide_ticks+=1
        watch=focal_collision_observer is not None and focal is not None and t+DT<=focal['born']+30+1e-8
        collision_pairs=set() if watch else None
        hit=separate(live,old,collision_pairs)|slid;contacts+=len(hit)
        if watch:
            k=focal['id']; target=agents[k]
            for agent,move in zip(live,steps):
                if agent is target:
                    others={y if x==k else x for x,y in collision_pairs if k in (x,y)}
                    focal_collision_observer(t+DT-focal['born'],target,live,species,old,bool(move['collision']),others)
                    break
        if focal_motion_observer is not None and focal is not None and t+DT<=focal['born']+30+1e-8:
            focal_motion_observer(t+DT-focal['born'],agents[focal['id']],live,species,old,hit)
        meals+=feed([a for a in live if species[a.individual.individual_id]=='prey'],food,t)
        if focus:
            near={a.individual.individual_id for a in live if a.individual.individual_id in focus and a.state(t).alive and
                  any(species[b.individual.individual_id]=='prey' and b.state(t).alive and
                      math.dist(a.state(t).position,b.state(t).position)<=.8 for b in live)}
        if focal is not None and t+DT<=focal['born']+30+1e-8:
            target=agents[focal['id']]
            st=target.state(t+DT)
            if st.alive:
                ds=[math.dist(st.position,b.state(t+DT).position) for b in live
                    if species[b.individual.individual_id]=='prey' and b.state(t+DT).alive]
                if ds:
                    d=min(ds)
                    focal_hunt['min_distance_30s']=min(d,focal_hunt.get('min_distance_30s',d))
                    if d<=.8 and 'first_contact' not in focal_hunt:
                        focal_hunt['first_contact']=dict(age=t+DT-focal['born'],energy=st.energy,distance=d)
        for a in live:
            k=a.individual.individual_id
            if species[k]!='predator' or not a.state(t).alive or a.w.body.energy>=PREDATOR_CAP:continue
            candidates=[b for b in live if species[b.individual.individual_id]=='prey' and b.state(t).alive and math.dist(a.state(t).position,b.state(t).position)<=.8]
            if not candidates:continue
            b=min(candidates,key=lambda b:(math.dist(a.state(t).position,b.state(t).position),b.individual.individual_id))
            q=b.individual.individual_id
            debit=predation_debit(a.w.body.energy,b.w.body.energy)
            a.w.body.energy+=.75*debit;b.w.body.energy-=debit
            transfers[k]+=.75*debit;transfers[q]-=debit
            if debit>0 and k not in first_prey_gain_s:
                first_prey_gain_s[k]=t+DT
                if focal is not None and k==focal['id']:
                    focal_hunt['first_gain']=dict(age=t+DT-focal['born'],energy_before=a.w.body.energy-.75*debit)
            predation_loss+=.25*debit;attacks+=1
        if focus:hunt_observer('contact',t,near,species,transfers)
        for a,st in zip(live,steps):
            k=a.individual.individual_id
            a.finish(old[k],st,k in hit)
            if focal is not None and k==focal['id'] and t+DT<=focal['born']+30+1e-8:
                focal_hunt.update(distance_30s=a.distance,cost_30s=a.cost,last_energy_30s=a.w.body.energy)
            if predator_energy_floor or predator_survival_floor:topup(a,t+DT)
            if not a.state(t+DT).alive:
                a.death=t+DT;deaths.append(dict(id=k,time=t+DT,energy=a.w.body.energy,
                    cause='injury' if a.w.body.integrity<=0 else 'energy_depletion'))
        end=tick+1;t=end*DT
        current=[a.state(t) for _,a in sorted(agents.items()) if a.state(t).alive]
        by_id={o.id:o for o in current}
        # Treatments alter only the contact decision and transaction; pre-contact cues are unchanged.
        def budget(sp):
            return dict(reserve=predator_reproduction_reserve,overhead=predator_reproduction_cost) if sp=='predator' else {}
        pairs=[pair for sp in ("prey","predator") for pair in m.choices(
            [o for o in current if species[o.id]==sp],
            use_gene_threshold=not (sp=="predator" and predator_mating_gate_only),**budget(sp))]

        for ka,kb in pairs:
            a,b=by_id[ka],by_id[kb]
            if live_limit is None and len(agents)>=limit:reason='safety_cap';break
            if live_limit is not None and len(by_id)>=live_limit:blocked_births+=1;continue
            gate=not (species[ka]=='predator' and predator_mating_gate_only)
            pa,pb,c,event=m.reproduce(a,b,seed=env*100000+seed,index=len(births),use_gene_threshold=gate,**budget(species[ka]))
            sp=species[ka]
            where=placement(c,a,b,list(by_id.values()))
            if sp in birth_rng:
                radius=predator_birth_radius if sp=='predator' else None
                center=tuple((u+v)/2 for u,v in zip(a.position,b.position)) if radius is not None else None
                loc=random_birth_position(birth_rng[sp],w.blocked,by_id.values(),center=center,radius=radius)
                direction=where[1] if where is not None else math.atan2(b.position[1]-a.position[1],b.position[0]-a.position[0])+math.pi/2
                where=None if loc is None else (loc,direction)
            if where is None:blocked_births+=1;continue
            if not gate and not (m.available(a) and m.available(b)):
                threshold_bypass_births+=1
            if species[ka]=='predator':
                predator_reproduction_births+=1
                if not m.compatible(a,b,use_gene_threshold=gate):relaxed_budget_births+=1
            pos,heading=where
            if birth_transform is not None:
                c,event=birth_transform(a,b,c,event)
            if rare:c,event=mutation.transform(a,b,c,event,salt=1)
            for parent,after in ((a,pa),(b,pb)):
                obj=agents[parent.id]
                obj.parent_debit+=parent.energy-after.energy
                obj.w.body.energy=after.energy;obj.ready_at=t+after.refractory
                by_id[parent.id]=after
            child=Agent(c.individual,env,0,pos,heading,c.energy,c.genes,t)
            assert c.id not in agents
            species[c.id]=species[ka];transfers[c.id]=0.
            agents[c.id]=child;by_id[c.id]=child.state(t)
            births.append(dict(time=t,child=c.id,generation=c.individual.generation,parents=[ka,kb],
                energy=c.energy,position=pos,event=event))
            if sp=='predator' and predator_reproduction_births==focal_spider_birth:
                focal=dict(id=c.id,born=t,position=pos,energy=c.energy,heading=heading,genome=c.individual.genome.fingerprint,
                           parents=[ka,kb],context=[(k,o.position,o.energy,o.age,o.integrity) for k,o in sorted(by_id.items())],food=list(food))
        peak=max(peak,len(by_id))
        if end%20==0 or reason=='safety_cap':
            population.append(dict(time=t,prey=sum(species[k]=="prey" for k in by_id),predator=sum(species[k]=="predator" for k in by_id)))
            trace.append(dict(time=t,alive=len(by_id),positions={k:o.position for k,o in by_id.items()},
                energy={k:o.energy for k,o in by_id.items()},births=len(births),deaths=len(deaths)))
        if checkpoint is not None and end%1200==0:
            checkpoint(dict(time=t,population=population[-1],births=len(births),deaths=len(deaths),loss=predation_loss))
        if reason=='safety_cap':break
        if focal is not None and t>=focal['born']+focal_follow_s-1e-8:
            reason='focal_followup';break
    final_t=end*DT
    for a in agents.values():
        residual=a.initial_energy-a.cost+a.gain-a.parent_debit+transfers[a.individual.individual_id]+energy_topup.get(a.individual.individual_id,0.)-a.w.body.energy
        assert abs(residual)<1e-7, dict(id=a.individual.individual_id,residual=residual,initial=a.initial_energy,cost=a.cost,gain=a.gain,parent_debit=a.parent_debit,transfer=transfers[a.individual.individual_id],energy=a.w.body.energy)
    assert supplied==len(food)+meals==len(food)+sum(a.meals for a in agents.values())
    cost=sum(a.cost for a in agents.values());gain=sum(a.gain for a in agents.values())
    total=sum(a.w.body.energy for a in agents.values())
    transaction_loss=2*(m.OVERHEAD*(len(births)-predator_reproduction_births)+predator_reproduction_cost*predator_reproduction_births)
    assert abs(initial-cost+gain+sum(energy_topup.values())-predation_loss-transaction_loss-total)<1e-6
    if birth_transform is None and not rare:
        assert all(not e['event']['mutations'] for e in births)
    records=[dict(id=a.individual.individual_id,genome=a.individual.genome.fingerprint,
        generation=a.individual.generation,parents=a.individual.parents,born=a.born,death=a.death,
        age=a.state(a.death if a.death is not None else final_t).age,alive=a.state(final_t).alive,energy=a.w.body.energy,
        meals=a.meals,cost=a.cost,gain=a.gain) for _,a in sorted(agents.items())]
    for e in births:
        assert all(e['time']-agents[p].born>=m.MATURITY-1e-9 for p in e['parents'])
    offspring=[r for r in records if r['generation']>0]
    mature=[r for r in offspring if (r['death'] if r['death'] is not None else final_t)-r['born']>=m.MATURITY]
    return dict(species=species,population=population,attacks=attacks,predation_loss=predation_loss,transfers=transfers,seed=seed,env=env,interval=interval,mode=mode,reason=reason,seconds=final_t,
        births=births,deaths=deaths,records=records,trace=trace,peak=peak,first_prey_gain_s=first_prey_gain_s,focal=focal,focal_cue_decisions=focal_cue_decisions,focal_hunt=focal_hunt,focal_slide_ticks=focal_slide_ticks,
        alive=sum(r['alive'] for r in records),offspring_fed=sum(r['meals']>0 for r in offspring),
        offspring_mature=len(mature),offspring_reproduced=len({p for e in births for p in e['parents'] if agents[p].individual.generation>0}),
        max_generation=max(r['generation'] for r in records),blocked_births=blocked_births,
        contacts=contacts,energy_topup=sum(energy_topup.values()),energy_topup_individuals=len(energy_topup),energy_topup_ticks=topup_ticks,threshold_bypass_births=threshold_bypass_births,relaxed_budget_births=relaxed_budget_births,food_layout=food_layout,scheduled_food_units=len(plan)*food_multiplier,supplied=supplied,meals=meals,cost=cost,gain=gain,energy=total)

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
