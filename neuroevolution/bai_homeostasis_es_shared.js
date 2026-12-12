"use strict";
// Shared experimental substrate, copied identically to independent branches.
const PINS=["f420cd677d9ff69bd3a11b022d1e62fed66a8c62","1978362ebf9f88f2399358158260ef3452d9e7db","aad7baead401c7f0c3702e76a6868cbff298db1b","c203e8af060bbc48fac94ba999f697e290f878ff","34a3888ea47fd6ead7ff58e6d7f58e2d90bc2ec8"];
const range=n=>Array.from({length:n},(_,i)=>i),avg=a=>a.reduce((s,v)=>s+v,0)/a.length,clamp=(x,l=0,h=1)=>Math.max(l,Math.min(h,x));
const check=(x,msg="invariant")=>{if(!x)throw Error(msg);};
const edit=(s,a,b)=>{check(s.split(a).length===2,"anchor "+a);return s.replace(a,b);};
const defaults={shape:0,cost:0,homeo:0,stock:0,mix:0,explore:.10,fast:.998,context:.995};
const bounds=[[0,1],[0,3],[0,3],[0,.4],[0,1],[.02,.25],[.985,.9995],[.97,.9995]],keys=Object.keys(defaults);
const encode=o=>keys.map((k,i)=>(o[k]-bounds[i][0])/(bounds[i][1]-bounds[i][0]));
const decode=g=>Object.fromEntries(keys.map((k,i)=>[k,bounds[i][0]+clamp(g[i])*(bounds[i][1]-bounds[i][0])]));
const fitness=r=>.45*r.survival+.25*r.aliveFraction+.25*r.gross+.05*clamp((r.net+.05)/.1);
function setup(src){
 check(src.length===5);const E=new Function(src[4]+"\n;return {setup,brain,ecology,policy,configs};")(),D=E.setup(...src.slice(0,4));
 let b=E.brain.toString();
 b=edit(b,"function brain(G,tie,mapper){","function brain(G,tie,mapper,opt,frozen=false){let prev=0;");
 b=edit(b,"choose(cue,o){","choose(cue,o,obs){");
 b=edit(b,"if(b)for(let a=0;a<K;a++){b.n[a]*=.995;b.s[a]*=.995;}","if(b&&!frozen)for(let a=0;a<K;a++){b.n[a]*=opt.context;b.s[a]*=opt.context;}");
 b=edit(b,"for(let a=0;a<K;a++){gn[a]*=.998;gs[a]*=.998;}","if(!frozen)for(let a=0;a<K;a++){gn[a]*=opt.fast;gs[a]*=opt.fast;}");
 b=edit(b,"const best=p.map((v,i)=>v===Math.max(...p)?i:-1).filter(i=>i>=0),a=o.explore<.10?Math.floor(o.pick*K):best[Math.floor(o.tie*best.length)];","const score=p.map((v,i)=>(1-opt.mix)*(v-opt.cost*Number(i!==0)*obs.motion*(1+opt.homeo*Math.max(0,1-obs.energy/20))-opt.stock*Number(i===0&&!obs.stock))+opt.mix*Number(prev?i===0:i!==0));const best=score.map((v,i)=>v===Math.max(...score)?i:-1).filter(i=>i>=0),a=o.explore<opt.explore?Math.floor(o.pick*K):best[Math.floor(o.tie*best.length)];");
 b=edit(b,"feedback(a,y){","feedback(a,actual,delta){let y=(1-opt.shape)*actual+opt.shape*clamp(.5+delta,.01,.99);");
 b=edit(b,"check(pending&&pending.a===a&&(y===0||y===1));","check(pending&&pending.a===a&&(actual===0||actual===1)&&Number.isFinite(y)&&y>=0&&y<=1);if(frozen){mapper.feedback(a,actual);prev=actual;pending=null;return;}");
 b=edit(b,"mapper.feedback(a,y);pending=null;","mapper.feedback(a,actual);prev=actual;pending=null;");
 const brain=new Function("check","clamp", "const ll=(p,y)=>y===0?Math.log(1-p):y===1?Math.log(p):y*Math.log(p)+(1-y)*Math.log(1-p),beta=(n,s)=>(s+1)/(n+2),sigmoid=x=>1/(1+Math.exp(-x));\n"+b+"\n;return brain;")(check,clamp);
 let e=E.ecology.toString();
 e=edit(e,"function ecology(D,seed,name,profile,H=2400){","function ecology(D,seed,name,profile,H=2400,opt=null,frozen=false){");
 e=edit(e,"A[i].B=policy(D,seed+i*313,name,G,tie,()=>A[i].pos);","A[i].B=opt?brain(G,tie,D.C.agent(D.S,seed+i*313,'vector',G),opt,frozen):policy(D,seed+i*313,name,G,tie,()=>A[i].pos);");
 e=edit(e,"q=a.B.choose(cue,o);","q=a.B.choose(cue,o,{energy:a.E,stock:stock[a.pos]>0,motion:c.motion??.06});");
 e=edit(e,"a.B.feedback(q.a,y);","a.B.feedback(q.a,y,.5*meal-(c.basal??.04)-(c.motion??.06)*move-(c.harm??.35)*hit);");
 const configs={...E.configs,novel:{...E.configs.stress,motion:.14,refillHi:.045,refillLo:.015}};
 const ecology=new Function("configs","range","check","near","avg","brain","policy",e+"\n;return ecology;")(configs,range,check,(a,b)=>Math.abs(a-b)<1e-8,avg,brain,E.policy);
 return {E,D,ecology};
}
function run(L,seed,name,profile,H,opt=null,frozen=false){const r=L.ecology(L.D,seed,name,profile,H,opt?{...defaults,...opt}:null,frozen);r.fitness=fitness(r);return r;}
function verify(L,pilot){let n=0;for(const old of pilot.rows.filter(r=>r.arm==="vector")){const r=run(L,old.seed,"vector",old.profile,2400,defaults);for(const k of Object.keys(old))if(typeof old[k]==="number")check(Math.abs(old[k]-r[k])<1e-8,"equivalence "+k+" "+old.seed+" "+old.profile);n++;}check(n===96);return n;}
const profiles=["shared","stress"],baseNames=["vector","instinct"];
const candidates={shape05:{shape:.5},shape1:{shape:1},cost1:{cost:1},cost2:{cost:2},homeo1:{shape:.5,cost:1,homeo:2},homeo2:{shape:.5,cost:2,homeo:2},combined2:{shape:.5,cost:2},stock15:{stock:.15},stock30:{stock:.30},stockHomeo:{shape:.5,cost:1,homeo:2,stock:.30},hybrid25:{shape:.5,cost:1,homeo:2,stock:.30,mix:.25},hybrid50:{shape:.5,cost:1,homeo:2,stock:.30,mix:.5},hybrid75:{shape:.5,cost:1,homeo:2,stock:.30,mix:.75},reflex:{shape:.5,cost:1,homeo:2,stock:.30,mix:1}};
const specs={119:[58700,["shape05","shape1"]],120:[58800,["cost1","cost2","homeo1","homeo2"]],121:[58900,["shape05","cost2","combined2"]],122:[59000,["stock15","stock30","homeo1","stockHomeo"]],123:[59100,["shape1","cost2","homeo1","stockHomeo","hybrid25","hybrid50","hybrid75","reflex"]]};
function summarize(rows,seeds,ps,arms){const N=seeds.length,metrics=["gross","survival","aliveFraction","net","fitness","post","moveRate","harmRate","cost","gain","overflow","steps","scheduled"];check(rows.length===N*ps.length*arms.length);
 const m=new Map(rows.map(r=>[r.seed+"/"+r.profile+"/"+r.arm,r]));check(m.size===rows.length);const means={};
 for(const p of ["pooled",...ps])means[p]=Object.fromEntries(arms.map(a=>[a,Object.fromEntries(metrics.map(k=>[k,avg(rows.filter(r=>r.arm===a&&(p==="pooled"||r.profile===p)).map(r=>r[k]))]))]));
 function contrast(a,b,k,pp=ps){const d=seeds.map(s=>avg(pp.map(p=>m.get(s+"/"+p+"/"+a)[k]-m.get(s+"/"+p+"/"+b)[k]))),v=avg(d),h=(N===32?2.040:2.131)*Math.sqrt(d.reduce((z,x)=>z+(x-v)**2,0)/(N-1)/N);return {mean:v,ci:[v-h,v+h],differences:d};}
 const comparisons={};for(const a of arms)for(const b of arms)if(a!==b)comparisons[a+" vs "+b]=Object.fromEntries(["gross","survival","aliveFraction","net","fitness"].map(k=>[k,contrast(a,b,k)]));
 return {seeds,profiles:ps,arms,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),scheduled:rows.reduce((s,r)=>s+r.scheduled,0),means,comparisons,rows};
}
function gates(out,candidate,spec){const g=spec.map(([name,control,metric,margin])=>({name,control,metric,margin,...out.comparisons[candidate+" vs "+control][metric]}));g.forEach(x=>x.pass=x.ci[0]>x.margin);g.push({name:"ledgers",pass:out.rows.every(r=>r.initialStock+r.supplied-r.consumed===r.finalStock&&r.peak<=8&&r.steps<=r.scheduled)});return g;}
function life(stage,src,pilot=null,selected=null){const L=setup(src);let seeds,ps,arms,params={...candidates},equivalence=0;
 if(stage===124){check(selected&&selected.name&&selected.params);seeds=range(32).map(i=>59200+i);ps=["mortality","shared","stress"];arms=["candidate","vector","random","unsplit","instinct"];params.candidate=selected.params;}
 else{const [lo,names]=specs[stage];seeds=range(16).map(i=>lo+i);ps=profiles;arms=[...baseNames,...names];if(stage===119)equivalence=verify(L,pilot);}
 const rows=[];for(const seed of seeds)for(const p of ps)for(const a of arms)rows.push(run(L,seed,a,p,2400,params[a]??null));
 const out={stage,equivalence,...summarize(rows,seeds,ps,arms)};
 if(stage===123){const names=specs[123][1],name=names.slice().sort((a,b)=>out.means.pooled[b].fitness-out.means.pooled[a].fitness||names.indexOf(a)-names.indexOf(b))[0];out.selected={name,params:params[name]};}
 if(stage===124){out.selected=selected;out.gates=gates(out,"candidate",[["survival_vector","vector","survival",0],["food_vector","vector","gross",0],["survival_instinct","instinct","survival",-.05],["food_instinct","instinct","gross",-.02],["net_instinct","instinct","net",-.005]]);out.passed=out.gates.every(g=>g.pass);}
 return out;
}
function normal(r){const u=Math.max(1e-15,r());return Math.sqrt(-2*Math.log(u))*Math.cos(2*Math.PI*r());}
function propose(center,r){const eps=range(15).map(()=>range(8).map(()=>normal(r)));return {eps,genomes:eps.flatMap(v=>[1,-1].map(s=>center.map((x,j)=>clamp(x+s*.15*v[j]))))};}
function update(center,eps,scores){check(scores.length===30);const ranks=range(30).sort((a,b)=>scores[a]-scores[b]||a-b),u=Array(30);for(let i=0;i<30;){let j=i+1;while(j<30&&scores[ranks[j]]===scores[ranks[i]])j++;for(let k=i;k<j;k++)u[ranks[k]]=(((i+j-1)/2)/29-.5);i=j;}
 return center.map((x,j)=>clamp(x+(.12/.15)/30*eps.reduce((s,v,i)=>s+(u[2*i]-u[2*i+1])*v[j],0)));
}
function esFixture(src,pilot){const L=setup(src),equivalence=verify(L,pilot),r=L.D.base.rng(59601),r2=L.D.base.rng(59601);let center=Array(8).fill(.2),c2=center.slice(),target=Array(8).fill(.65),score=g=>-g.reduce((s,x,i)=>s+(x-target[i])**2,0),initial=score(center),rows=[];for(let i=0;i<40;i++){const a=propose(center,r),b=propose(c2,r2);check(JSON.stringify(a)===JSON.stringify(b));center=update(center,a.eps,a.genomes.map(score));c2=update(c2,b.eps,b.genomes.map(score));check(JSON.stringify(center)===JSON.stringify(c2)&&center.every(x=>x>=0&&x<=1));rows.push({i,score:score(center)});}check(score(center)>initial);return {equivalence,fixture:{initial,final:score(center),center,rows},decisions:0};}
function train(src,state=null,count=10){
 const L=setup(src);let center=state?state.center.slice():encode(defaults),best=state?JSON.parse(JSON.stringify(state.best)):{es:null,random:null},start=state?state.next:0,rows=[],history=[],decisions=0,scheduled=0;check(start+count<=100);
 for(let gen=start;gen<start+count;gen++){
   const r=L.D.base.rng(59700+gen),rr=L.D.base.rng(61700+gen),p=propose(center,r),scores=[];
   for(const method of ["es","random"]){const genomes=method==="es"?p.genomes:range(30).map(()=>range(8).map(()=>rr()));
    for(let i=0;i<30;i++){const genome=genomes[i],opt=decode(genome),a=run(L,59300,method,"shared",600,opt),b=run(L,59301,method,"stress",600,opt),score=avg([a.fitness,b.fitness]);const row={gen,method,i,genome,score,components:[a,b].map(x=>({fitness:x.fitness,gross:x.gross,survival:x.survival,alive:x.aliveFraction,net:x.net,steps:x.steps,scheduled:x.scheduled}))};rows.push(row);decisions+=a.steps+b.steps;scheduled+=a.scheduled+b.scheduled;if(method==="es")scores.push(score);if(!best[method]||score>best[method].score)best[method]=row;}
   }center=update(center,p.eps,scores);history.push({gen,center:center.slice(),bestES:best.es.score,bestRandom:best.random.score,meanES:avg(scores)});
 }
 return {stage:"ES003",start,next:start+count,center,best,history,rows,trials:rows.length*2,decisions,scheduled};
}
function esValidate(stage,src,state){check(state.next===100);const L=setup(src),N=stage===5?32:16,lo=stage===5?59500:59400,ps=stage===5?["mortality","shared","stress","novel"]:profiles,seeds=range(N).map(i=>lo+i),arms=["es","randomSearch","vector","instinct","esFrozen"],rows=[];
 for(const seed of seeds)for(const p of ps)for(const a of arms){const opt=a==="es"||a==="esFrozen"?decode(state.best.es.genome):a==="randomSearch"?decode(state.best.random.genome):null;rows.push(run(L,seed,a,p,2400,opt,a==="esFrozen"));}
 const out={stage:"ES00"+stage,...summarize(rows,seeds,ps,arms),selected:{es:state.best.es,random:state.best.random}};
 if(stage===5){out.gates=gates(out,"es",[["survival_vector","vector","survival",0],["food_vector","vector","gross",0],["fitness_random","randomSearch","fitness",0],["survival_instinct","instinct","survival",-.05],["food_instinct","instinct","gross",-.02],["net_instinct","instinct","net",-.005]]);out.passed=out.gates.every(g=>g.pass);}return out;
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const src=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js"].map((p,i)=>{const s=fs.readFileSync(path.join(__dirname,p),"utf8");check(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex")===PINS[i]);return s;});const mode=process.argv[2],arg=process.argv[3],data=process.argv[4]?JSON.parse(fs.readFileSync(process.argv[4],"utf8")):null;let out;
 if(mode==="life")out=life(Number(arg),src,data,data?.selected);else if(mode==="fixture")out=esFixture(src,data);else if(mode==="train")out=train(src,data,Number(arg));else if(mode==="es")out=esValidate(Number(arg),src,data);else throw Error("mode");console.log(JSON.stringify(out));
}
