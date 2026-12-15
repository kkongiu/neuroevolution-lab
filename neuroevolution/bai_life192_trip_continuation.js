'use strict';
const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),A=require('node:assert/strict');
const src=fs.readFileSync(path.join(__dirname,'bai_life191_closed_loop_direct_trips.js'),'utf8');
A.equal(crypto.createHash('sha1').update('blob '+Buffer.byteLength(src)+'\0').update(src).digest('hex'),'214df27d30fa7456704f3f1fcbc6344ccbe857bc');
const {H,start,trip,h,modes,paired,banks,visible,select,observe,forecast}=new Function('require','__dirname','process',src+'\nreturn {H,start,trip,h,modes,paired,banks,visible,select,observe,forecast}')(require,__dirname,{argv:[]});
const policies=['local','pooled','sham','oldest'],families=['balanced','oldest'];
const marks=Array.from({length:12},(_,i)=>1400+64*i);
const seeds=Array.from({length:64},(_,i)=>232000+i);
const net=(a,b)=>40*(b.food-a.food)-(b.cost-a.cost);
const avg=x=>x.reduce((s,v)=>s+v,0)/x.length;
const digest=x=>crypto.createHash('sha256').update(JSON.stringify(x)).digest('hex');
function run(seed,mode,family,withForks=true){
 const M=banks(),phase=h(seed,177)%3,dir=(h(seed,178)%2)?1:2;
 let a=start(),i=0,block=0,within=0,evalI=0;const windows=[];
 while(a.e&&a.t<H){
  const o=visible(a);
  if(windows.length<marks.length && o.t>=marks[windows.length] && o.t+60<=H){
   const rec={t:o.t,site:o.site,e:o.e};
   if(withForks){
    const pre=digest([a,M.map(x=>[...x])]);
    const destinations=Object.fromEntries(policies.map(p=>[p,select(M,o,p,seed,i,null)]));
    const results={};
    for(const j of new Set(Object.values(destinations))){
     let b=trip(a,j,a.t+60,seed,mode);
     const first={ticks:b.t-a.t,net:net(a,b),alive:!!b.e};
     while(b.e&&b.t<a.t+60){
      const chosen=select(M,visible(b),'oldest',seed,i,null);
      b=trip(b,chosen,a.t+60,seed,mode);
     }
     A.equal(a.e+net(a,b)-(b.spill-a.spill),b.e);
     results[j]={first,net60:net(a,b),alive60:b.t===a.t+60&&b.e>0};
    }
    A.equal(digest([a,M.map(x=>[...x])]),pre);
    Object.assign(rec,{destinations,results});
   }
   windows.push(rec);
  }
  let j;
  if(o.t<1400||family==='balanced'){
   j=(phase+dir*block)%3;
   if(++within===4+h(seed,block,179)%2){block++;within=0;}
  }else{
   j=evalI%5===0?(phase+dir*Math.floor(evalI/5))%3:select(M,o,'oldest',seed,i,null);
   evalI++;
  }
  const f=forecast(M,o,j,h(seed,i++,94)%3);
  const b=trip(a,j,H,seed,mode);
  if(f.t<H&&a.e>2*f.d){A.equal(b.site,j);observe(M,f,b.food-a.food);}
  a=b;
 }
 return {seed,mode,family,alive:a.t===H&&a.e>0,terminal:digest([a,M.map(x=>[...x])]),windows};
}
function summary(rows){
 A.equal(rows.length,384);
 A.equal(new Set(rows.map(r=>[r.seed,r.mode,r.family].join('/'))).size,384);
 const groups={};
 for(const mode of modes)for(const family of families){
  const panel=rows.filter(r=>r.mode===mode&&r.family===family);
  A.equal(panel.length,64);
  const valid=panel.every(r=>r.windows.length===marks.length);
  const contrast=(p,k)=>valid?paired(panel.map(r=>avg(r.windows.map(w=>{
   const a=w.results[w.destinations.local],b=w.results[w.destinations[p]];
   return k==='first'?(a.first.net/a.first.ticks-b.first.net/b.first.ticks):(a.net60-b.net60)/60;
  })))):null;
  const w=panel.flatMap(r=>r.windows);
  groups[mode+'/'+family]={coverage:panel.filter(r=>r.windows.length===marks.length).length,alive:panel.filter(r=>r.alive).length,windows:w.length,
   disagreements:w.filter(x=>x.destinations.local!==x.destinations.oldest).length, deaths:w.filter(x=>Object.values(x.results).some(z=>!z.alive60)).length,
   contrasts:Object.fromEntries(policies.slice(1).map(p=>[p,{firstRate:contrast(p,'first'),rate60:contrast(p,'60')}]))};
 }
 const g=Object.values(groups);
 const interpretable=g.every(x=>x.coverage===64&&x.alive>=56&&x.deaths===0&&x.disagreements>=154);
 const classification={};
 for(const [k,x] of Object.entries(groups)){
  const {firstRate:f,rate60:c}=x.contrasts.oldest;
  classification[k]=!interpretable?'insufficient coverage or viability':f.hi<-.05?'immediate deficit':f.lo>=-.05&&f.hi<=.05&&c.hi<-.02?'post-trip deficit with first-trip equivalence':'unresolved';
 }
 return {stage:192,groups,gates:{commonStateAndLedger:true,interpretable},classification,promotion:false};
}
if(process.argv[2]==='test'){
 for(const m of modes)for(const f of families){
  const a=run(232900,m,f),b=run(232900,m,f,false);
  A.equal(a.terminal,b.terminal);A.equal(a.windows.length,12);
  for(const w of a.windows){A.equal(Object.keys(w.results).length,new Set(Object.values(w.destinations)).size);for(const v of Object.values(w.results))A.ok(v.first.ticks>0&&v.first.ticks<=21);}
  A.deepEqual(a,run(232900,m,f));
 }
 console.log('LIFE192: paired forks, deterministic replay, unchanged reference trajectory and energy ledger pass');
}else if(process.argv[2]==='run'){
 const rows=seeds.flatMap(s=>modes.flatMap(m=>families.map(f=>run(s,m,f))));
 const d=process.argv[3]||'life192-output';fs.mkdirSync(d,{recursive:true});
 fs.writeFileSync(d+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(d+'/summary.json',JSON.stringify(summary(rows),null,2));
}
