'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const src=fs.readFileSync(path.join(__dirname,'bai_life185_closed_loop_choice.js'),'utf8');
assert.equal(crypto.createHash('sha256').update(src).digest('hex'),'a2809355ffb157a7c8cdb78f0e83ce38e673c490bb998d7186db794140281d28');
const box={require,process:{argv:[]},module:{exports:{}}};
vm.runInNewContext(src+'\nmodule.exports={S,H,h,delay,modes,sim}',box);
const {S,H,h,delay,modes,sim}=box.module.exports;
function start(){return{t:0,e:60,last:[-48,-48,-48],ready:[0,0,0],count:[0,0,0],round:0,food:0,steps:0,spent:0,spill:0};}
function trip(seed,mode,a,j,end){
 const b={...a,last:[...a.last],ready:[...a.ready],count:[...a.count]};
 const d=Math.abs(S[j]),tick=q=>{const c=Math.min(b.e,1+q);b.e-=c;b.spent+=c;b.steps+=q;b.t++;};
 for(let i=0;i<d&&b.e&&b.t<end;i++)tick(1);
 if(b.e&&b.t<end){
  if(b.t>=b.ready[j]){b.food++;b.last[j]=b.t;b.ready[j]=b.t+delay(seed,mode,j,b.t,++b.count[j]);b.spill+=Math.max(0,b.e+40-160);b.e=Math.min(160,b.e+40);}
  for(let i=0;i<d&&b.e&&b.t<end;i++)tick(1);
  for(let i=0;i<6&&b.e&&b.t<end;i++)tick(0);
  b.round++;
 }
 assert.equal(60+40*b.food-b.spent-b.spill,b.e);
 return b;
}
function actions(seed,a){
 const scores=S.map((s,j)=>Math.min(Math.min(48,a.t+Math.abs(s)-a.last[j]),22)-Math.abs(s)*2*1.5*.20);
 const list=[0,1,2].sort((j,k)=>scores[k]-scores[j]||h(seed,a.round,j,18)-h(seed,a.round,k,18));
 const forced=h(seed,a.round,111)%5===0;
 return {forced,old:forced?h(seed,a.round,729)%3:list[0],near:list.filter(j=>scores[list[0]]-scores[j]<=.81)};
}
function evaluate(seed,mode,a,end){
 const v=b=>b.e?40*(b.food-a.food)-(b.spent-a.spent):-10000+40*(b.food-a.food)-(b.spent-a.spent);
 function run(b){if(!b.e||b.t>=end)return v(b);const s=actions(seed,b);return Math.max(...(s.forced?[s.old]:[0,1,2]).map(j=>run(trip(seed,mode,b,j,end))));}
 const opt=actions(seed,a);assert(!opt.forced);
 const first=S.map((_,j)=>run(trip(seed,mode,a,j,end)));
 let b=a;while(b.e&&b.t<end)b=trip(seed,mode,b,actions(seed,b).old,end);
 return {t:a.t,e:a.e,near:opt.near.length,firstOldGap:Math.max(...first)-first[opt.old],nearGap:Math.max(...opt.near.map(j=>first[j]))-first[opt.old],continuationGap:first[opt.old]-v(b)};
}
function world(seed,mode,score){
 let a=start(),windows=[];
 while(a.e&&a.t<H){const s=actions(seed,a);if(score&&!s.forced&&a.round%11===0&&a.t>=1344&&a.t+36<=H)windows.push(evaluate(seed,mode,a,a.t+36));a=trip(seed,mode,a,s.old,H);}
 return {seed,mode,windows,a};
}
function checks(){
 for(const m of modes){const w=world(226900,m,true),b=sim(226900,m,'oldest');for(const k of ['e','food','steps','spent','spill','round','t'])assert.equal(w.a[k],b[k],k);assert(w.windows.length>0&&w.windows.every(r=>r.firstOldGap>=r.nearGap&&r.nearGap>=0&&r.continuationGap>=0));}
}
function report(rows){
 const groups={};
 for(const m of modes){const rr=rows.filter(r=>r.mode===m),ws=rr.flatMap(r=>r.windows);const mean=k=>rr.reduce((s,r)=>s+(r.windows.reduce((u,w)=>u+w[k],0)/Math.max(1,r.windows.length)),0)/rr.length;
 groups[m]={seeds:rr.length,windows:ws.length,coverage:rr.filter(r=>r.windows.length>=8).length,nearChoices:ws.filter(w=>w.near>=2).length,openPositive:ws.filter(w=>w.firstOldGap>0).length,nearPositive:ws.filter(w=>w.nearGap>0).length,firstOldGap:mean('firstOldGap'),nearGap:mean('nearGap'),continuationGap:mean('continuationGap')};}
 return {stage:187,groups,gates:{accounting:true,coverage:modes.every(m=>groups[m].coverage>=56),openHeadroom:['stable','reversed'].every(m=>groups[m].openPositive/groups[m].windows>=.20&&groups[m].firstOldGap>=2),nearHeadroom:['stable','reversed'].every(m=>groups[m].nearPositive/groups[m].windows>=.10&&groups[m].nearGap>=1)},promotion:false};
}
if(process.argv[2]==='test'){checks();console.log('LIFE187 trajectory equivalence and ordered counterfactual values');}
else if(process.argv[2]==='run'){
 const rows=[];for(let s=226000;s<226064;s++)for(const m of modes)rows.push(world(s,m,true));
 const d=process.argv[3]||'life187-output';fs.mkdirSync(d,{recursive:true});fs.writeFileSync(d+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(d+'/summary.json',JSON.stringify(report(rows),null,2));
}
