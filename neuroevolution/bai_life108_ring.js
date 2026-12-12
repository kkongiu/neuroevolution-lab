"use strict";
// LIFE108 conditional experiment authorized by all six LIFE107 gates.
const PIN77="f420cd677d9ff69bd3a11b022d1e62fed66a8c62",PIN96="1978362ebf9f88f2399358158260ef3452d9e7db",PIN102="aad7baead401c7f0c3702e76a6868cbff298db1b",PIN107="c203e8af060bbc48fac94ba999f697e290f878ff";
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length,range=n=>Array.from({length:n},(_,i)=>i);
const assert={equal(a,b){if(a!==b)throw Error("assert "+a+" != "+b);},ok(a){if(!a)throw Error("assert failed");}};
function edit(s,a,b){assert.equal(s.split(a).length,2);return s.replace(a,b);}
function evaluate(source,sensory,consequence,multi,authorization){
 assert.ok(authorization.stage===107&&authorization.passed&&authorization.gates.length===6&&authorization.gates.every(g=>g.pass));
 const C=new Function(multi+"\n;return {setup,agent};")(),S=C.setup(source,sensory,consequence),base=S.old.old.base;
 let s=S.run.toString();
 s=edit(s,"function run(seed,profile,arm,E,T,agent,cues){","function run(seed,profile,arm,E,T,agent,cues,world){");
 s=edit(s,"for(const raw of T){","for(const item of T){const raw=world.observe(item);");
 s=edit(s,"agent.assign(cues[time])","agent.assign(world.cue())");
 s=edit(s,"agent.feedback(a,y);","agent.feedback(a,y);world.advance(a,y);");
 const run=new Function(source.slice(0,source.indexOf("function run("))+"\n"+s+"\n;return run;")();
 const seeds=range(16).map(i=>57600+i),arms=["learnedVector","vector","random","unsplit"],rows=[];
 for(const seed of seeds){
   const r=base.rng(seed*2579+33),sense=base.rng(seed*7591+13),reward=base.rng(seed*9817+31),rich=new Set(base.shuffle(range(12),r).slice(0,6));
   const codebook=base.shuffle(range(64),r).slice(0,12).map(v=>range(6).map(i=>(v>>i)&1)),start=Math.floor(r()*12),tie=base.shuffle(range(28),r),G=[.5,.5,.5];
   const T=range(4000).map(t=>({t,j:t%16,u:true,post:t>=2000,afterShift:t>=2000&&t<2128,rareReturn:false,lateReturn:false,noise:range(6).map(()=>({drop:sense()<.15,flip:sense()<.12})),potential:range(12).map(()=>reward()),explore:reward(),pick:reward(),tie:reward()}));
   for(const name of arms){
     let pos=start,tick=0,item=null,dests=null,observed=null,moves=0,food=0,richVisits=0,seen=new Set([pos]),postFood=0;
     const world={
       observe(o){assert.equal(o.t,tick);assert.equal(item,null);item=o;dests=[pos,(pos+11)%12,(pos+1)%12];const probs=dests.map(p=>rich.has(p)!==o.post?.75:.25);observed=probs.map((p,a)=>Number(o.potential[dests[a]]<p));return {...o,id:0,probs,y:observed};},
       cue(){assert.ok(item!==null);return codebook[pos].map((v,i)=>item.noise[i].drop?-1:v^Number(item.noise[i].flip));},
       advance(a,y){assert.ok(item!==null&&a>=0&&a<3);assert.equal(y,observed[a]);const dst=dests[a];moves+=Number(dst!==pos);pos=dst;seen.add(pos);food+=y;postFood+=item.post?y:0;richVisits+=Number(rich.has(pos)!==item.post);tick++;item=null;dests=null;observed=null;},
       audit(){assert.equal(tick,4000);assert.equal(item,null);return {steps:tick,moves,food,postFood,richVisits,visited:seen.size};}
     };
     const A=C.agent(S,seed,name,G),out=run(seed,"ring","triple_selective",{global:G,tie,finalUseful:[],cap:8},T,A,null,world),audit=A.audit(),w=world.audit();
     assert.equal(out.all.food,w.food);assert.equal(out.post.food,w.postFood);assert.equal(audit.feedbackCount,w.steps);assert.ok(out.peak<=8&&audit.bank<=9);
     rows.push({seed,arm:name,gross:out.all.reward,post:out.post.reward,shift:out.shift.reward,brier:out.all.brier,bank:audit.bank,peak:out.peak,evictions:out.evictions,richRate:w.richVisits/w.steps,moveRate:w.moves/w.steps,visited:w.visited,steps:w.steps});
   }
 }
 assert.equal(rows.length,64);const metrics=["gross","post","shift","brier","bank","evictions","richRate","moveRate","visited"];
 const means=Object.fromEntries(arms.map(a=>[a,Object.fromEntries(metrics.map(m=>[m,avg(rows.filter(r=>r.arm===a).map(r=>r[m]))]))]));
 const contrasts={};for(const a of arms)for(const b of arms)if(a!==b){contrasts[a+" vs "+b]=Object.fromEntries(metrics.map(m=>{const d=seeds.map(seed=>rows.find(r=>r.seed===seed&&r.arm===a)[m]-rows.find(r=>r.seed===seed&&r.arm===b)[m]),v=avg(d),h=2.131*Math.sqrt(d.reduce((z,x)=>z+(x-v)**2,0)/15/16);return [m,{mean:v,ci:[v-h,v+h],differences:d}];}));}
 return {stage:108,exploratory:true,seeds,arms,means,contrasts,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),rows};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
 const read=(name,pin)=>{const s=fs.readFileSync(path.join(__dirname,name),"utf8");assert.equal(crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex"),pin);return s;};
 console.log(JSON.stringify(evaluate(read("bai_life77_robustness.js",PIN77),read("bai_life91_96_sensory.js",PIN96),read("bai_life98_102_consequence.js",PIN102),read("bai_life106_107_multi.js",PIN107),JSON.parse(fs.readFileSync(process.argv[2],"utf8")))));
}
