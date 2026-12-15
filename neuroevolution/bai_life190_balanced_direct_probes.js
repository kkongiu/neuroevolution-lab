'use strict';
const fs=require('node:fs'),vm=require('node:vm'),path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const src=fs.readFileSync(path.join(__dirname,'bai_life188_direct_trip_headroom.js'),'utf8');
assert.equal(crypto.createHash('sha256').update(src).digest('hex'),'ba450bb59a981dc3d1702e34329541fe9c54be144721890451abaea47bcbbeb1');
const env={require,__dirname,process:{argv:[]},module:{exports:{}}};
vm.runInNewContext(src+'\nmodule.exports={P,H,start,trip,h,modes}',env);
const {P,H,start,trip,h,modes}=env.module.exports;
const cell=(map,key,t)=>{const a=map.get(key)||[0,0,t],d=2**((a[2]-t)/240);return [d*a[0],d*a[1],t];};
const brier=(p,y)=>(p-y)**2;
function run(seed,mode){
 const g=new Map(),l=new Map(),s=new Map(),late=[0,0,0],band=[0,0,0],loss=[0,0,0];let a=start(),i=0,n=0,block=0,within=0;
 const phase=h(seed,177)%3,dir=(h(seed,178)%2)?1:2;
 while(a.e&&a.t<H){
  const j=(phase+dir*block)%3;
  if(++within===4+h(seed,block,179)%2){block++;within=0;}
  const t=a.t+Math.abs(P[a.site]-P[j]), age=Math.min(8,Math.max(0,Math.floor((t-a.last[j])/4)));
  const k=j*9+age,q=(h(seed,i++,94)%3)*9+age;
  const cells=[cell(g,age,t),cell(l,k,t),cell(s,q,t)];
  const p=(cells[0][0]+1)/(cells[0][1]+2);
  const predictions=[p,...cells.slice(1).map(c=>(c[0]+4*p)/(c[1]+4))];
  const b=trip(a,j,H,seed,mode);
  // An arrival is observed only when enough energy remains at the destination before the probe.
  if(t<H&&a.e>2*(t-a.t)){
   assert.equal(b.site,j);
   const y=b.food-a.food;assert(y===0||y===1);assert(predictions.every(x=>x>=0&&x<=1));
   if(a.t>=1400){late[j]++;if(t-a.last[j]>=6&&t-a.last[j]<=24)band[j]++;n++;predictions.forEach((v,z)=>loss[z]+=brier(v,y));}
   [[g,age],[l,k],[s,q]].forEach(([m,key],z)=>m.set(key,[cells[z][0]+y,cells[z][1]+1,t]));
  }
  a=b;
 }
 return {seed,mode,alive:a.t===H&&a.e>0,food:a.food,cost:a.cost,late,band,n,loss:n?loss.map(x=>x/n):null};
}
function paired(xs){
 if(xs.length!==64)return null;
 const n=xs.length,mean=xs.reduce((a,b)=>a+b,0)/n,se=Math.sqrt(xs.reduce((a,b)=>a+(b-mean)**2,0)/(n*(n-1)));
 return {mean,lo:mean-1.99834*se,hi:mean+1.99834*se};
}
function aggregate(rows){
 const groups={},gates={fixture:true};
 for(const mode of modes){
  const r=rows.filter(x=>x.mode===mode),observed=r.filter(x=>x.n);
  groups[mode]={n:r.length,alive:r.filter(x=>x.alive).length,coverage:r.filter(x=>x.n>=50&&x.late.every(n=>n>=6)).length,
   exposure:r.filter(x=>x.band.every(n=>n>=6)).length,probes:r.reduce((a,b)=>a+b.n,0),pooledMinusLocal:paired(observed.map(x=>x.loss[0]-x.loss[1])),shamMinusLocal:paired(observed.map(x=>x.loss[2]-x.loss[1]))};
 }
 gates.coverage=Object.values(groups).every(x=>x.alive>=56&&x.coverage>=56);
 gates.exposure=Object.values(groups).every(x=>x.exposure>=56);
 for(const m of ['stable','reversed'])for(const k of ['pooledMinusLocal','shamMinusLocal'])gates[m+'/'+k]=(groups[m][k]?.lo??-Infinity)>.005;
 const z=groups.null.shamMinusLocal;gates.null=!!z&&z.lo>-.01&&z.hi<.01;
 return {stage:190,groups,gates,promotion:false};
}
if(process.argv[2]==='test'){
 assert.deepEqual(cell(new Map([[0,[4,8,0]]]),0,240),[2,4,240]);assert.equal(brier(.75,1),.0625);
 for(const m of modes){const r=run(230900,m);assert.deepEqual(r,run(230900,m));assert.equal(r.n,r.late.reduce((a,b)=>a+b));assert(r.band.every((n,i)=>n<=r.late[i]));}
 console.log('Decay, prediction score, accounting and replay fixtures passed');
}else if(process.argv[2]==='run'){
 const rows=[];for(let s=230000;s<230064;s++)for(const m of modes)rows.push(run(s,m));
 const d=process.argv[3]||'life190-output';fs.mkdirSync(d,{recursive:true});
 fs.writeFileSync(d+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(d+'/summary.json',JSON.stringify(aggregate(rows),null,2));
}
