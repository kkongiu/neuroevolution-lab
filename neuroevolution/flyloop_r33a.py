"""Isolated physiology bench; no hunting controller or shared ecology yet."""
from dataclasses import replace
from neuroevolution import flyloop_r30a as m

def transfer(pred,prey):
    if not pred.alive or not prey.alive or pred.energy>=60:
        return pred,prey,0.
    import math
    if math.dist(pred.position,prey.position)>.8:return pred,prey,0.
    debit=min(6.,prey.energy,(100-pred.energy)/.75)
    return replace(pred,energy=pred.energy+.75*debit),replace(prey,energy=prey.energy-debit),.25*debit

def bench():
    bank=m.genetics.founders()
    genes=m.ReproductiveGenes(threshold=75.,cooldown=50.)
    a=m.Organism(bank[0],genes,(0.,0.),90.,40.)
    b=m.Organism(bank[1],genes,(.65,0.),90.,40.)
    assert not m.available(replace(a,energy=70.))
    assert m.available(replace(a,genes=m.ReproductiveGenes(),energy=70.))
    for seed in range(40):
        pa,pb,c,event=m.reproduce(a,b,seed,0)
        assert c.genes==genes and pa.refractory==50 and pb.refractory==50
        assert not m.available(m.advance_clock(pa,20))
        assert not m.available(c)
    p=replace(a,energy=50.)
    q=replace(b,energy=80.)
    pp,qq,loss=transfer(p,q)
    assert pp.energy==54.5 and qq.energy==74 and loss==1.5
    assert abs(p.energy+q.energy-pp.energy-qq.energy-loss)<1e-9
    assert transfer(a,q)==(a,q,0.)
    assert transfer(p,replace(q,position=(3.,0.)))[2]==0
    print('PASS: 40 reproductive transactions; hunger gate, contact gate, energy conservation')
if __name__=='__main__':bench()
