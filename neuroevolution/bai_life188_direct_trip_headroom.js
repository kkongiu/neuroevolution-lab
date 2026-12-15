'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const src=fs.readFileSync(path.join(__dirname,'bai_life185_closed_loop_choice.js'),'utf8');assert.equal(crypto.createHash('sha256').update(src).digest('hex'),'a2809355ffb157a7c8cdb78f0e83ce38e673c490bb998d7186db794140281d28');
const box={require,process:{argv:[]},module:{exports:{}}};vm.runInNewContext(src+'\nmodule.exports={h,delay,modes}',box);
const {h,delay,modes}=box.module.exports,P=[-6,0,9],H=2304;
const start=()=>({t:0,e:60,site:1,last:[-48,-48,-48],ready:[0,0,0],count:[0,0,0],food:0,steps:0,cost:0,spill:0});
function trip(a,j,end,seed,mode){
 const b={...a,last:[...a.last],ready:[...a.ready],count:[...a.count]};
 const tick=m=>{b.steps+=m;b.t++;const q=Math.min(b.e,1+m);b.cost+=q;b.e-=q;};
 const dist=Math.abs(P[a.site]-P[j]);
 for(let k=0;k<dist&&b.e&&b.t<end;k++)tick(1);
 if(b.e&&b.t<end){
  b.site=j;
  if(b.t>=b.ready[j]){
   b.last[j]=b.t;b.ready[j]=b.t+delay(seed,mode,j,b.t,++b.count[j]);b.food++;
   b.spill+=Math.max(0,b.e+40-160);b.e=Math.min(160,b.e+40);
  }
  for(let k=0;k<6&&b.e&&b.t<end;k++)tick(0);
 }
 assert.equal(60+40*b.food-b.cost-b.spill,b.e);
 return b;
}
function choose(a,arm,seed){
 const scores=P.map((p,j)=>{
  const d=Math.abs(p-P[a.site]),age=a.t+d-a.last[j];
  return arm==='oldest'?Math.min(age,22)-.6*d:40*Math.min(1,Math.max(0,(age-8)/12))/(6+d);
 });
 return [0,1,2].sort((j,k)=>scores[k]-scores[j]||h(seed,a.t,j,143)-h(seed,a.t,k,143))[0];
}
function inspect(a,end,seed,mode,arm){
 const val=b=>40*(b.food-a.food)-(b.cost-a.cost)-(b.e?0:10000);
 function best(b){if(!b.e||b.t>=end)return val(b);return Math.max(...P.map((_,j)=>best(trip(b,j,end,seed,mode))));}
 const first=P.map((_,j)=>best(trip(a,j,end,seed,mode))),ref=choose(a,arm,seed);
 let c=a;while(c.e&&c.t<end)c=trip(c,choose(c,arm,seed),end,seed,mode);
 return {t:a.t,e:a.e,site:a.site,firstGap:Math.max(...first)-first[ref],totalGap:Math.max(...first)-val(c),referenceFirst:ref};
}
function run(seed,mode,arm){
 let a=start(),windows=[],mark=1344;
 while(a.e&&a.t<H){if(a.t>=mark&&a.t+36<=H){windows.push(inspect(a,a.t+36,seed,mode,arm));mark+=40;}a=trip(a,choose(a,arm,seed),H,seed,mode);}
 return{seed,mode,arm,alive:a.t===H&&a.e>0,food:a.food,cost:a.cost,steps:a.steps,windows};
}
function aggregate(rows){
 const groups={};
 for(const m of modes)for(const arm of ['oldest','rate']){
  const r=rows.filter(z=>z.mode===m&&z.arm===arm);
  const w=r.flatMap(x=>x.windows),positive=w.filter(x=>x.firstGap>0).length;
  groups[m+'/'+arm]={worlds:r.length,alive:r.filter(x=>x.alive).length,coverage:r.filter(x=>x.windows.length>=16).length,windows:w.length,positive,
   firstMean:r.reduce((s,x)=>s+x.windows.reduce((b,v)=>b+v.firstGap,0)/Math.max(x.windows.length,1),0)/r.length};
 }
 return{stage:188,groups,gates:{conservation:true,coverage:Object.values(groups).every(g=>g.coverage>=56&&g.alive>=56),headroom:['stable','reversed'].every(m=>['oldest','rate'].every(a=>{const g=groups[m+'/'+a];return g.positive/g.windows>=.20&&g.firstMean>=2;}))},promotion:false};
}
if(process.argv[2]==='test'){
 const a=trip(start(),2,36,228900,'stable');
 assert.equal(a.site,2);assert.equal(a.t,15);assert.equal(a.cost,24);assert.equal(a.e,76);
 for(const m of modes)for(const c of ['oldest','rate']){const r=run(228900,m,c);assert(r.windows.length>0&&r.windows.every(w=>w.totalGap>=w.firstGap&&w.firstGap>=0));assert.deepEqual(r,run(228900,m,c));}
 console.log('LIFE188 asymmetric direct travel and oracle contracts pass');
}else if(process.argv[2]==='run'){
 const rows=[];for(let s=228000;s<228064;s++)for(const m of modes)for(const a of ['oldest','rate'])rows.push(run(s,m,a));
 const d=process.argv[3]||'life188-output';fs.mkdirSync(d,{recursive:true});fs.writeFileSync(d+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(d+'/summary.json',JSON.stringify(aggregate(rows),null,2));
}
