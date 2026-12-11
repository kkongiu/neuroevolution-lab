function life24(){
const arms=["single_fast","life20","policy_fixed","policy_posterior","policy_ips","policy_dr"],seqs={stable:[0,0,0,0,0,0],recurring:[0,1,0,2,1,0],novel:[0,1,2,3,4,5],mixed:[0,1,0,2,3,1]},rows=[];
const rnd=seed=>{let s=seed>>>0||1;return()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return(s>>>0)/4294967296}};
const vectors=Array.from({length:128},(_,i)=>[1,...Array.from({length:7},(_,j)=>i&(1<<j)?1:-1)]),f=vectors.map(v=>{const x=[...v,...v.slice(1).flatMap((a,i)=>v.slice(i+2).map(b=>a*b))];return x.map(z=>z/Math.sqrt(x.length))}),D=f[0].length,clip=x=>Math.max(0,Math.min(1,x)),ipairs=[[1,2],[3,4],[1,3],[2,4],[1,4],[2,3]],avg=(a,k)=>a.reduce((s,r)=>s+r[k],0)/a.length;
const pred=(w,id)=>{let x=.5;for(let j=0;j<D;j++)x+=w[j]*f[id][j];return clip(x)},dist=(a,b)=>Math.sqrt(a.reduce((s,v,j)=>s+(v-b[j])**2,0));
for(let seed=9200;seed<9232;seed++)for(let fi=0;fi<2;fi++){
const family=["linear","interaction"][fi],order=[0,1,2,3,4,5],shuffle=rnd(seed*3299+fi*1951+43);
for(let i=5;i>0;i--){let j=Math.floor(shuffle()*(i+1));[order[i],order[j]]=[order[j],order[i]]}
for(const [si,[sequence,rules]] of Object.entries(seqs).entries())for(const noise of ["standard","noisy"]){
const env=rnd(seed*17311+fi*7919+si*613+71),drng=rnd(seed*11321+fi*733+si*223+37),bounds=[0];
for(let j=0;j<5;j++)bounds.push(bounds[j]+100+Math.floor(drng()*131));bounds.push(1200);
if(bounds.slice(1).some((b,j)=>b-bounds[j]<50))throw Error("short block");
const high=noise==="standard"?.8:.65,prob=(rule,id)=>{let k=order[rule];return (fi===0?vectors[id][k+1]:vectors[id][ipairs[k][0]]*vectors[id][ipairs[k][1]])>0?high:1-high};
const episodes=Array.from({length:1200},(_,t)=>{const a=Math.floor(env()*128),b0=Math.floor(env()*127),b=b0>=a?b0+1:b0,block=bounds.findIndex((v,i)=>i>0&&t<v)-1,rule=rules[block],p=[prob(rule,a),prob(rule,b)];return{ids:[a,b],p,r:p.map(q=>Number(env()<q)),block,rule}});
for(const arm of arms){
const rng=rnd(seed*49999+fi*1237+si*829+29),evrng=rnd(seed*6197+fi*331+si*31+17),w=new Float64Array(D),ema=new Float64Array(D),bank=[],single=arm==="single_fast",policy=arm.startsWith("policy_"),learn=["policy_ips","policy_dr"].includes(arm);
let posterior=[1],expected=0,actual=0,early=0,earlyN=0,eligible=0,admitted=0,evicted=0,duplicates=0,mass=0,low=0,returnMass=0,fastBrier=0,emaBrier=0,archiveBrier=0,archiveN=0,d=0,advantage=0,advN=0,disagreements=0,qSum=0,dSum=0,zSum=0,zN=0,trueAdv=0;
for(let t=0;t<1200;t++){
const ep=episodes[t],models=[w,...bank],K=models.length,mix=posterior.map(p=>.98*p+.02/K),offset=t-bounds[ep.block],returning=rules.slice(0,ep.block).includes(ep.rule),A=1-mix[0],q=K===1?0:arm==="policy_fixed"?.25:learn?Math.max(.05,Math.min(.95,.25+2*d)):A,dm=policy?q:A;
if(Math.abs(mix.reduce((s,x)=>s+x,0)-1)>1e-9)throw Error("posterior sum");
mass+=dm;low+=Number(dm<.1);
const pp=ep.ids.map(id=>models.map(m=>pred(m,id))),cp=pp.map(v=>v[0]),ap=pp.map(v=>K>1?v.slice(1).reduce((s,x,j)=>s+x*mix[j+1]/A,0):.5),p=cp.map((x,k)=>(1-dm)*x+dm*ap[k]);
const explore=rng(),tie=rng(),selector=rng();rng();
const choose=x=>Math.abs(x[0]-x[1])<1e-12?Number(tie>=.5):Number(x[1]>x[0]),c=choose(cp),m=K>1?choose(ap):c,greedy=choose(p),a=explore<.1?Number(tie>=.5):policy?(selector<q?m:c):greedy,id=ep.ids[a],r=ep.r[a],e=pred(ema,id);
if(policy&&K>1&&explore>=.1&&m!==c){disagreements++;qSum+=q;dSum+=d;trueAdv+=ep.p[m]-ep.p[c];if(learn){const h=cp.map((x,k)=>(x+ap[k])/2),z=arm==="policy_ips"?r*(a===m?1/q:-1/(1-q)):h[m]-h[c]+(a===m?(r-h[m])/q:-(r-h[c])/(1-q));d=.95*d+.05*z;zSum+=z;zN++;}}
expected+=ep.p[a];actual+=r;fastBrier+=(r-pp[a][0])**2;emaBrier+=(r-e)**2;
if(K>1){archiveBrier+=(r-ap[a])**2;archiveN++;const diff=(r-cp[a])**2-(r-ap[a])**2;advantage+=diff;advN++;}
if(returning&&offset<50){early+=ep.p[a];earlyN++;returnMass+=dm}
const u=mix.map((q,j)=>{const x=pp[a][j];const v=j===0?.5+.5*(x-.5):Math.max(.05,Math.min(.95,x));return q*(r?v:1-v)}),sum=u.reduce((s,v)=>s+v,0);posterior=u.map(v=>v/sum);
for(let j=0;j<D;j++){w[j]+=.8*(r-pp[a][0])*f[id][j];ema[j]+=.05*(w[j]-ema[j])}
if(single||(t+1)%47!==0)continue;
if(bank.some(m=>dist(m,ema)<=.25)){duplicates++;continue}
eligible++;if(bank.length===3&&evrng()>=3/eligible)continue;
if(bank.length===3){const j=Math.floor(evrng()*bank.length);bank.splice(j,1);posterior.splice(j+1,1);evicted++}
bank.push(ema.slice());admitted++;d=0;
const total=posterior.reduce((s,v)=>s+v,0);posterior=posterior.map(v=>.9*v/total);posterior.push(.1)
}
if(admitted-evicted!==bank.length||bank.length>3)throw Error("archive invariant");
rows.push({seed,family,sequence,noise,arm,expected:expected/1200,actual:actual/1200,returnEarly:earlyN?early/earlyN:null,mass:mass/1200,low:low/1200,returnMass:earlyN?returnMass/earlyN:null,fastBrier:fastBrier/1200,emaBrier:emaBrier/1200,archiveBrier:archiveN?archiveBrier/archiveN:null,advantage:advN?advantage/advN:null,disagreementRate:disagreements/1200,meanQ:disagreements?qSum/disagreements:null,meanD:disagreements?dSum/disagreements:null,meanZ:zN?zSum/zN:null,trueAdv:disagreements?trueAdv/disagreements:null,eligible,admitted,evicted,duplicates})
}
}
}
if(rows.length!==3072)throw Error("row count");
const summary={};for(const sequence of Object.keys(seqs))for(const arm of arms){const q=rows.filter(r=>r.sequence===sequence&&r.arm===arm);summary[sequence+"/"+arm]=Object.fromEntries(["expected","actual","returnEarly","mass","low","returnMass","fastBrier","emaBrier","archiveBrier","advantage","disagreementRate","meanQ","meanD","meanZ","trueAdv","admitted"].map(k=>[k,q[0][k]===null?null:avg(q,k)]))}
const contrasts={};for(const [sequence,key] of [["recurring","returnEarly"],["recurring","expected"],["stable","expected"],["novel","expected"],["mixed","expected"]])for(const [a,b] of arms.filter(a=>a!=="single_fast").flatMap(a=>["single_fast","life20","policy_fixed","policy_posterior"].filter(b=>a!==b).map(b=>[a,b]))){
const differences=[];for(let seed=9200;seed<9232;seed++){const q=rows.filter(r=>r.seed===seed&&r.sequence===sequence),m=arm=>avg(q.filter(r=>r.arm===arm),key);differences.push(m(a)-m(b))}
const mean=differences.reduce((s,v)=>s+v,0)/32,se=Math.sqrt(differences.reduce((s,v)=>s+(v-mean)**2,0)/31/32);contrasts[[sequence,key,a,b].join("/")]={mean,ci:[mean-2.04*se,mean+2.04*se],differences}
}
const gate={};for(const [seq,key,b,threshold] of [["novel","expected","single_fast",-.001],["novel","expected","life20",0],["recurring","returnEarly","life20",-.003],["stable","expected","life20",-.001],["mixed","expected","life20",-.001],["mixed","expected","policy_fixed",0],["mixed","expected","policy_posterior",0],["mixed","expected","single_fast",0]]){const k=[seq,key,"policy_dr",b].join("/");gate[k]=contrasts[k].ci[0]>threshold}
return{rows,summary,contrasts,gate,promote:Object.values(gate).every(Boolean)}
}
console.log(JSON.stringify(life24()));
