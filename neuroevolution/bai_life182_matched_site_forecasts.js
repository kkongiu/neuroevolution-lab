'use strict';
const fs=require('node:fs'),assert=require('node:assert/strict');
const S=[0,4,8], route=[1,2,1,0], H=768, pivot=384, modes=['stable','reversed','null'];
function hash(...xs){let h=2166136261;for(const x of xs){h=Math.imul(h^x,16777619)>>>0;h^=h>>>16;}return h>>>0;}
function delay(seed,mode,site,t,count){const i=(site+hash(seed,140)%3)%3;return (mode==='null'?14:[8,14,22][mode==='reversed'&&t>=pivot?2-i:i])+hash(seed,site,count)%5-2;}
const bin=a=>a<8?0:Math.min(6,1+Math.floor((a-8)/4));
const record=()=>Array.from({length:7},()=>[0,0]);
function predict(global,local,b){const g=global[b],l=local[b],p=(g[0]+1)/(g[1]+2);return [p,(l[0]+4*p)/(l[1]+4)];}
function sim(seed,mode){
 const g=record(),l=[record(),record(),record()], seen=[Array(7).fill(0),Array(7).fill(0),Array(7).fill(0)], last=[null,null,null], ready=[0,0,0], n=[0,0,0], obs=[];
 let idx=0,x=4,travel=0,e=60,next=0,ticks=0,steps=0,spill=0,food=0,short=0;
 for(let t=0;t<H&&e>0;t++){
  ticks++;const site=route[idx];
  if(t===next){
   assert.equal(x,S[site]); const age=last[site]===null?null:t-last[site];
   const b=age===null?null:bin(age);
   const comparison=b===null?null:predict(g,l[site],b), overlap=b!==null&&seen.every(s=>s[b]>0);
   const y=+(t>=ready[site]); // strictly after forecasts
   if(b!==null){
    assert(comparison.every(p=>p>=0&&p<=1));obs.push({t,site,age,b,overlap,y,pooled:comparison[0],local:comparison[1]});
    for(const a of [g,...l])for(const v of a){v[0]*=.98;v[1]*=.98;}for(const a of [g,l[site]]){a[b][0]+=y;a[b][1]++;}
    seen[site][b]++;
   }
   if(y){last[site]=t;food++;ready[site]=t+delay(seed,mode,site,t,++n[site]);spill+=Math.max(0,e+40-160);e=Math.min(160,e+40);}
   idx=(idx+1)%route.length;
   travel=next+1+hash(seed,906,t,site)%11;
   next=travel+Math.abs(S[route[idx]]-x);
  } else if(t>=travel){
   const dx=Math.sign(S[site]-x);assert(dx!==0);x+=dx;steps++;e--;
  }
  e--;short+=Math.max(0,-e);e=Math.max(0,e);assert(x>=0&&x<=8);
 }
 assert.equal(60+40*food-steps-ticks-spill+short,e);
 return {seed,mode,alive:e>0,e,food,steps,ticks,spill,short,obs};
}
function ci(a){if(a.length<2)return null;const m=a.reduce((s,x)=>s+x,0)/a.length,se=Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-1)/a.length),t=2.005;return {n:a.length,m,lo:m-t*se,hi:m+t*se};}
function stats(rows,mode,overlap){const rowMeans=[];let total=0;for(const r of rows.filter(x=>x.mode===mode)){const os=r.obs.filter(o=>o.t>=(mode==='reversed'?576:192)&&(!overlap||o.overlap));total+=os.length;if(os.length>=8)rowMeans.push(os.reduce((s,o)=>s+(o.pooled-o.y)**2-(o.local-o.y)**2,0)/os.length);}return {covered:rowMeans.length,visits:total,contrast:ci(rowMeans)};}
function run(dir){const rows=[];for(let seed=216000;seed<216064;seed++)for(const mode of modes)rows.push(sim(seed,mode));const groups=Object.fromEntries(modes.map(m=>[m,{alive:rows.filter(r=>r.mode===m&&r.alive).length,overlap:stats(rows,m,true),all:stats(rows,m,false)}]));const q=m=>groups[m].overlap.contrast?.lo??-Infinity;const gates={ledger:true,viable:modes.every(m=>groups[m].alive>=56),coverage:modes.every(m=>groups[m].overlap.covered>=56),stationary:q('stable')>.005,shiftedLate:q('reversed')>0,nullNI:q('null')>-.015};fs.mkdirSync(dir,{recursive:true});fs.writeFileSync(dir+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(dir+'/summary.json',JSON.stringify({stage:182,worlds:rows.length,horizon:H,groups,gates,promotion:false},null,2));}
if(process.argv[2]==='test'){
 const g=record(),l=record();assert.deepEqual(predict(g,l,1),[.5,.5]);
 g[1]=[1,2];l[1]=[2,2];assert(predict(g,l,1)[1]>.5);
 const r=sim(216900,'reversed');assert.deepEqual(r,sim(216900,'reversed'));
 assert(r.obs.length>5&&r.steps>20&&r.obs.every((o,i)=>!i||r.obs[i-1].t<o.t));assert.equal(r.obs.find(o=>o.overlap)?.overlap,true);
 console.log('LIFE182: pre-observation forecasts, shared route, age overlap and conservation');
}else if(process.argv[2]==='run')run(process.argv[3]||'life182-output');
