function life22(){
const arms=["single_fast","life20","symmetric_soft","ema_recognition","group_prior","ema_group"],seqs={stable:[0,0,0,0,0,0],recurring:[0,1,0,2,1,0],novel:[0,1,2,3,4,5],mixed:[0,1,0,2,3,1]},rows=[];
const rnd=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}};
const vectors=Array.from({length:128},(_,i)=>[1,...Array.from({length:7},(_,j)=>i&(1<<j)?1:-1)]),f=vectors.map(v=>{const x=[...v,...v.slice(1).flatMap((a,i)=>v.slice(i+2).map(b=>a*b))];return x.map(z=>z/Math.sqrt(x.length))}),D=f[0].length,clip=x=>Math.max(0,Math.min(1,x)),ipairs=[[1,2],[3,4],[1,3],[2,4],[1,4],[2,3]],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
const pred=(w,id)=>{let x=.5;for(let j=0;j<D;j++)x+=w[j]*f[id][j];return clip(x)},dist=(a,b)=>Math.sqrt(a.reduce((s,v,j)=>s+(v-b[j])**2,0));
for(let seed=9000;seed<9032;seed++)for(let fi=0;fi<2;fi++){
const family=["linear","interaction"][fi],order=[0,1,2,3,4,5],shuffle=rnd(seed*3299+fi*1951+43);
for(let i=5;i>0;i--){let j=Math.floor(shuffle()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
for(const [si,[sequence,rules]] of Object.entries(seqs).entries())for(const noise of ["standard","noisy"]){
const env=rnd(seed*17311+fi*7919+si*613+71),drng=rnd(seed*11321+fi*733+si*223+37),bounds=[0];
for(let j=0;j<5;j++)bounds.push(bounds[j]+100+Math.floor(drng()*131));bounds.push(1200);
if(bounds.slice(1).some((b,j)=>b-bounds[j]<50))throw Error("short block");
const high=noise==="standard"?.8:.65,prob=(rule,id)=>{let k=order[rule];return (fi===0?vectors[id][k+1]:vectors[id][ipairs[k][0]]*vectors[id][ipairs[k][1]])>0?high:1-high};
const episodes=Array.from({length:1200},(_,t)=>{const a=Math.floor(env()*128),b0=Math.floor(env()*127),b=b0>=a?b0+1:b0,block=bounds.findIndex((v,i)=>i>0&&t<v)-1,rule=rules[block],p=[prob(rule,a),prob(rule,b)];return{ids:[a,b],p,r:p.map(q=>Number(env()<q)),block,rule}});
for(const arm of arms){
const rng=rnd(seed*49999+fi*1237+si*829+29),evrng=rnd(seed*6197+fi*331+si*31+17),w=new Float64Array(D),ema=new Float64Array(D),bank=[],single=arm==="single_fast",useEMA=["ema_recognition","ema_group"].includes(arm),group=["group_prior","ema_group"].includes(arm);
let posterior=[1],expected=0,actual=0,early=0,earlyN=0,eligible=0,admitted=0,evicted=0,duplicates=0,mass=0,low=0,returnMass=0,fastBrier=0,emaBrier=0,archiveBrier=0,archiveN=0;
for(let t=0;t<1200;t++){
const ep=episodes[t],models=[w,...bank],K=models.length,mix=posterior.map((p,j)=>.98*p+.02*(group&&K>1?(j===0?.5:.5/(K-1)):1/K)),offset=t-bounds[ep.block],returning=rules.slice(0,ep.block).includes(ep.rule),dm=1-mix[0];
if(Math.abs(mix.reduce((s,x)=>s+x,0)-1)>1e-9)throw Error("posterior sum");
mass+=dm;low+=Number(dm<.1);
const pp=ep.ids.map(id=>models.map(m=>pred(m,id))),p=pp.map(v=>v.reduce((s,x,j)=>s+x*mix[j],0));
const explore=rng(),tie=rng();rng();rng();
const greedy=Math.abs(p[0]-p[1])<1e-12?Number(tie>=.5):Number(p[1]>p[0]),a=explore<.1?Number(tie>=.5):greedy,id=ep.ids[a],r=ep.r[a],e=pred(ema,id);
expected+=ep.p[a];actual+=r;fastBrier+=(r-pp[a][0])**2;emaBrier+=(r-e)**2;
if(K>1){archiveBrier+=(r-pp[a].slice(1).reduce((s,x,j)=>s+x*mix[j+1]/dm,0))**2;archiveN++}
if(returning&&offset<50){early+=ep.p[a];earlyN++;returnMass+=dm}
const u=mix.map((q,j)=>{const x=j===0&&useEMA?e:pp[a][j],v=j===0&&arm==="life20"?.5+.5*(x-.5):Math.max(.05,Math.min(.95,x));return q*(r?v:1-v)}),sum=u.reduce((s,v)=>s+v,0);posterior=u.map(v=>v/sum);
for(let j=0;j<D;j++){w[j]+=.8*(r-pp[a][0])*f[id][j];ema[j]+=.05*(w[j]-ema[j])}
if(single||(t+1)%47!==0)continue;
if(bank.some(m=>dist(m,ema)<=.25)){duplicates++;continue}
eligible++;if(bank.length===3&&evrng()>=3/eligible)continue;
if(bank.length===3){const j=Math.floor(evrng()*bank.length);bank.splice(j,1);posterior.splice(j+1,1);evicted++}
bank.push(ema.slice());admitted++;
const total=posterior.reduce((s,v)=>s+v,0);posterior=posterior.map(v=>.9*v/total);posterior.push(.1)
}
if(admitted-evicted!==bank.length||bank.length>3)throw Error("archive invariant");
rows.push({seed,family,sequence,noise,arm,expected:expected/1200,actual:actual/1200,returnEarly:earlyN?early/earlyN:null,mass:mass/1200,low:low/1200,returnMass:earlyN?returnMass/earlyN:null,fastBrier:fastBrier/1200,emaBrier:emaBrier/1200,archiveBrier:archiveN?archiveBrier/archiveN:null,eligible,admitted,evicted,duplicates})
}
}
}
if(rows.length!==3072)throw Error("row count");
const summary={};for(const sequence of Object.keys(seqs))for(const arm of arms){const q=rows.filter(r=>r.sequence===sequence&&r.arm===arm);summary[sequence+"/"+arm]=Object.fromEntries(["expected","actual","returnEarly","mass","low","returnMass","fastBrier","emaBrier","archiveBrier","admitted"].map(k=>[k,q[0][k]===null?null:avg(q,k)]))}
const contrasts={};for(const [sequence,key] of [["recurring","returnEarly"],["recurring","expected"],["stable","expected"],["novel","expected"],["mixed","expected"]])for(const [a,b] of [...arms.slice(2).flatMap(a=>["single_fast","life20","symmetric_soft"].filter(b=>a!==b).map(b=>[a,b])),["ema_group","ema_recognition"],["ema_group","group_prior"],["interaction","factorial"],["life20","single_fast"]]){
const differences=[];for(let seed=9000;seed<9032;seed++){const q=rows.filter(r=>r.seed===seed&&r.sequence===sequence),m=arm=>avg(q.filter(r=>r.arm===arm),key);differences.push(a==="interaction"?m("ema_group")-m("ema_recognition")-m("group_prior")+m("symmetric_soft"):m(a)-m(b))}
const mean=differences.reduce((s,v)=>s+v,0)/32,se=Math.sqrt(differences.reduce((s,v)=>s+(v-mean)**2,0)/31/32);contrasts[[sequence,key,a,b].join("/")]={mean,ci:[mean-2.04*se,mean+2.04*se],differences}
}
const gate={};for(const [seq,key,b,threshold] of [["novel","expected","life20",0],["novel","expected","single_fast",-.001],["recurring","returnEarly","life20",-.003],["stable","expected","life20",-.001],["mixed","expected","life20",-.001],["mixed","expected","single_fast",0]]){const k=[seq,key,"ema_group",b].join("/");gate[k]=contrasts[k].ci[0]>threshold}
return{rows,summary,contrasts,gate,promote:Object.values(gate).every(Boolean)}
}
console.log(JSON.stringify(life22()));
