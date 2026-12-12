"""Independent BAI-LIFE56 diagnostic, not the original fly simulator or F65.
Paired two-action stochastic environments, causal online updates, no tuning on evaluation.
"""
import numpy as np
import json
from pathlib import Path
N,T=128,720
NAMES=['fast','medium','slow','competition','uniform','change_detector']
ALPHAS=np.array([.35,.10,.025])

def environment(kind, rng):
    p=np.empty((N,T,2)); start=rng.integers(0,2,N)
    t=np.arange(T)[None,:]
    if kind=='stable': sign=np.broadcast_to(start[:,None],(N,T))
    elif kind=='periodic': sign=(start[:,None]+t//120)%2
    elif kind=='irregular':
        sign=np.zeros((N,T),int); sign[:,0]=start
        for k in range(1,T): sign[:,k]=sign[:,k-1]^(rng.random(N)<.012)
    elif kind=='gradual':
        phase=rng.uniform(0,2*np.pi,(N,1)); a=.5+.3*np.sin(t*2*np.pi/240+phase); return np.stack([a,1-a],axis=-1)
    p[:,:,0]=np.where(sign==0,.8,.2); p[:,:,1]=1-p[:,:,0]; return p

def run(p,outcomes,explore,tie):
    all_reward=[]; all_regret=[]; n=np.arange(N)
    for name in NAMES:
        q=np.full((N,3,2),.5); scores=np.zeros((N,3)); detect=np.zeros(N); r=[]; regret=[]
        for k in range(T):
            if name in NAMES[:3]: pred=q[:,NAMES.index(name),:]
            elif name=='uniform': pred=q.mean(axis=1)
            elif name=='competition':
                w=np.exp(-8*(scores-scores.min(axis=1,keepdims=True))); w/=w.sum(axis=1,keepdims=True)
                pred=np.einsum('nm,nma->na',w,q)
            else: pred=np.where((detect>.5)[:,None],q[:,0,:],q[:,2,:])
            a=np.where(pred[:,0]==pred[:,1],tie[:,k],pred.argmax(axis=1)); a=np.where(explore[:,k]<.1,tie[:,k],a)
            y=outcomes[n,k,a]; r.append(y); regret.append(p[:,k,:].max(axis=1)-p[n,k,a])
            old=q[n,:,a]; err=y[:,None]-old
            # Only the selected action is observed. Scores computed BEFORE updating memories.
            scores=.93*scores+.07*err**2
            detect=np.maximum(0,.92*detect+err[:,2]**2-.18)
            q[n,:,a]=old+ALPHAS[None,:]*err
        all_reward.append(np.stack(r,axis=1).mean(axis=1)); all_regret.append(np.stack(regret,axis=1).mean(axis=1))
    return np.array(all_reward),np.array(all_regret)

def main():
    results={}; rng=np.random.default_rng(560012)
    for kind in ['stable','periodic','irregular','gradual']:
        p=environment(kind,rng); outcomes=rng.random(p.shape)<p; explore=rng.random((N,T)); tie=rng.integers(0,2,(N,T)); reward,regret=run(p,outcomes,explore,tie)
        stats={}
        for i,name in enumerate(NAMES):
            delta=reward[3]-reward[i]; boots=delta[rng.integers(0,N,(5000,N))].mean(axis=1)
            stats[name]={'reward':float(reward[i].mean()),'regret':float(regret[i].mean()),'competition_minus_strategy_pp':float(100*delta.mean()),'paired_bootstrap_95_pp':(100*np.quantile(boots,[.025,.975])).tolist()}
        results[kind]=stats
    result={'worlds_per_regime':N,'steps':T,'strategies':NAMES,'runs':N*4*len(NAMES),'decisions':N*4*len(NAMES)*T,'seed':560012,'results':results,'scope':'standalone proxy; no original fly physics or F65'}
    path=Path(__file__).with_name('life56_proxy_results.json'); path.write_text(json.dumps(result,indent=2)+'\n'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
