"use strict";
const A=require("node:assert/strict"),fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto");
const N=3072,CAP=5000,START=2700,profiles=["null","burst"],costs=[15,30,45],seeds=Array.from({length:64},(_,i)=>172000+i);
const src=fs.readFileSync(path.join(__dirname,"bai_life155_feasibility.js"),"utf8");
const h=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex");
A.equal(h(src),"48249bf9bc90001599b217a42db096fdcd6ad23e");
const end=src.indexOf("\nif(process.argv[2]");A.ok(end>0);
const {generate,mask,forward,run,ledger}=new Function("require","__dirname",src.slice(0,end)+"\nreturn {generate,mask,forward,run,ledger};")(require,__dirname);
function choose(loc,last,t,observed,cost){
 const estimate=i=> observed ? observed[i] : last[i]<0 ? 1 : 1-.75**(t-last[i]);
 let best=0;
 const score=i=>110*estimate(i)-cost*Number(i!==loc);
 for(let i=1;i<3;i++)if(score(i)>score(best)||(score(i)===score(best)&&last[i]<last[best]))best=i;
 return best;
}
function causal(tape,cost,visible,trace){
 let loc=0,energy=START,moves=0,food=0,offers=0,waste=0,overflow=0,steps=0;
 const stock=[1,1,1],last=[-1,-1,-1];
 for(let t=0;t<tape.length;t++){
  for(let i=0;i<3;i++){const x=stock[i]+tape[t].refill[i];offers+=tape[t].refill[i];waste+=Math.max(0,x-1);stock[i]=Math.min(1,x);}
  const a=choose(loc,last,t,visible?stock:null,cost);if(trace)trace.push(a);
  const m=Number(a!==loc),f=stock[a];moves+=m;food+=f;loc=a;stock[a]=0;last[a]=t;
  energy+=110*f-40-cost*m;overflow+=Math.max(0,energy-CAP);energy=Math.min(CAP,energy);steps++;
  if(energy<=0)break;
 }
 const live=Number(energy>0&&steps===tape.length),life=steps-Number(!live),residual=stock.reduce((a,b)=>a+b,0);
 A.equal(3+offers,food+waste+residual);A.equal(energy,START+110*food-40*steps-cost*moves-overflow);
 return {live,life,steps,energy,moves,food,offers,waste,overflow,residual};
}
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
function ci(x){A.equal(x.length,64);const mean=avg(x),hw=1.998340542520741*Math.sqrt(x.reduce((s,v)=>s+(v-mean)**2,0)/63/64);return {mean,lo:mean-hw,hi:mean+hw};}
function summary(rows){
 A.equal(rows.length,384);A.equal(new Set(rows.map(r=>[r.seed,r.profile,r.cost].join("/"))).size,384);
 const cells={};for(const profile of profiles)for(const cost of costs){
  const rr=rows.filter(r=>r.profile===profile&&r.cost===cost);A.equal(rr.length,64);
  const arm=k=>({survivors:rr.reduce((s,r)=>s+r[k].live,0),meanLife:avg(rr.map(r=>r[k].life))});
  cells[profile+"/"+cost]={visible:arm("visible"),hidden:arm("hidden"),timeRamp:arm("timeRamp"),oracle:arm("oracle"),
    survivalDiff:ci(rr.map(r=>r.visible.live-r.hidden.live)),lifetimeFractionDiff:ci(rr.map(r=>(r.visible.life-r.hidden.life)/N))};
 }
 const p=cells["burst/45"],gates=[p.visible.survivors>=32,p.survivalDiff.lo>0,p.lifetimeFractionDiff.lo>0];
 return {stage:156,worlds:rows.length,horizon:N,cells,gates,decision:gates.every(Boolean)?"visible_policy_useful_in_primary_cell":"visible_policy_did_not_clear_primary_gates",promotion:false};
}
if(process.argv[2]==="test"){
 A.equal(choose(0,[0,0,0],1,[0,1,0],45),1);
 A.equal(choose(0,[0,0,0],1,[0,0,0],45),0);
 A.equal(choose(0,[0,0,0],1,null,45),0);
 A.equal(choose(0,[0,-1,-1],1,null,45),1);
 const zero=()=>({refill:[0,0,0]});
 const a=Array.from({length:8},zero),b=a.map(x=>({...x,refill:[...x.refill]}));
 b[1].refill=[1,0,0];b[7].refill=[0,1,1];
 const t1=[],t2=[],t3=[],t4=[];
 causal(a,45,false,t1);causal(b,45,false,t2);
 A.deepEqual(t1.slice(0,2),t2.slice(0,2)); // hidden action at tick 1 precedes differing meal observation
 causal(a,45,true,t3);causal(b,45,true,t4);
 A.notEqual(t3[1],t4[1]); A.equal(t3[0],t4[0]);
 A.deepEqual(ci(Array(64).fill(0)),{mean:0,lo:0,hi:0});
 for(const p of profiles)for(const c of costs){
  const tape=generate(172900,p,96),oracle=forward(tape.map(mask),c);
  for(const s of [false,true])A.ok(causal(tape,c,s).life<=oracle.life);
 }
 console.log("LIFE156: causal boundary, scoring, ledgers and oracle bounds verified");
}else if(process.argv[2]==="run"&&process.argv[3]){
 const out=process.argv[3],rows=[];
 for(const seed of seeds)for(const profile of profiles){
  const t=generate(seed,profile),m=t.map(mask),maskSha256=crypto.createHash("sha256").update(Buffer.from(m)).digest("hex");
  for(const cost of costs){
   const f=forward(m,cost),oracle={life:f.life,live:Number(f.life===N),energy:f.maxEnergy};
   const visible=causal(t,cost,true),hidden=causal(t,cost,false);
   const v=run(seed,profile,"timeRamp",t,cost);ledger(v);
   const timeRamp={life:v.steps-Number(!v.live),live:v.live,steps:v.steps,energy:v.energy};
   for(const arm of [visible,hidden,timeRamp])A.ok(arm.life<=oracle.life&&(!arm.live||arm.energy<=oracle.energy));
   rows.push({seed,profile,cost,maskSha256,visible,hidden,timeRamp,oracle});
  }
 }
 fs.mkdirSync(out,{recursive:true});fs.writeFileSync(path.join(out,"worlds.json"),JSON.stringify(rows));fs.writeFileSync(path.join(out,"summary.json"),JSON.stringify(summary(rows)));
}else throw Error("test | run OUT");
