from neuroevolution import flyloop_r32d_reference as ref
from neuroevolution import flyloop_r30a_lifecycle as life
from neuroevolution import flyloop_r30b as mutation

def run():
    for seed in (35100,42101):
        for env in (48200,48301):
            for rare in (False,True):
                kw=dict(horizon=480,physical_seconds=True,live_limit=48)
                if rare:kw['birth_transform']=lambda a,b,c,e:mutation.transform(a,b,c,e,salt=1)
                a=ref.episode(seed,env,2,'pheromone',**kw)
                b=life.episode(seed,env,2,'pheromone',**kw)
                assert a==b,(seed,env,rare)
    for n,p in ((2,0),(10,1),(20,0),(20,2),(40,1)):
        r=life.episode(35100,48200,2,'pheromone',horizon=10,physical_seconds=True,live_limit=96,prey_count=n,predators=p)
        founders=[o for o in r['records'] if o['generation']==0]
        assert len(founders)==n+p
        assert sum(o['id'].startswith('A-') for o in founders)==n
        assert sum(o['id'].startswith('P-') for o in founders)==p
        assert r['seconds']==10 and r['supplied']==5,(n,p,r['supplied'])
        assert r['peak']>=n+p
    print('PASS: 8 exact legacy comparisons and 5 census/food checks',flush=True)
if __name__=='__main__':run()
