'use strict';
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const pin='d859bd339c1e1163c78a088c64331784d5af86d28ffd37b38cb8648f24a56644';
function pinned(f){const s=fs.readFileSync(f,'utf8');assert.equal(crypto.createHash('sha256').update(s).digest('hex'),pin);const box={module:{exports:{}},require,process:{argv:[]}};const marker=' const g=record(),l=[record()';
 assert.equal(s.split(marker).length,2);
 const revised=s.replace(marker, ` const permutations=[[0,1,2],[0,2,1],[1,0,2],[1,2,0],[2,0,1],[2,1,0]];
 const route=[1,...Array.from({length:H},(_,j)=>permutations[hash(seed,433,j)%6]).flat()];
`+marker).replace('hash(seed,906,t,site)%11','hash(seed,906,t,site)%6');
 assert.notEqual(revised,s);vm.runInNewContext(revised+'\nmodule.exports={sim};',box);return box.module.exports.sim;}
const blank=()=>Array.from({length:769},()=>[0,0]);
function weighted(bank,age){let y=0,n=0;for(let off=-1;off<=1;off++){const w=off===0?1:.5, b=bank[age+off];if(b){y+=w*b[0];n+=w*b[1];}}return [y,n];}
function randomLabel(seed,k){const h=crypto.createHash('sha256').update(seed+':site-sham:'+k).digest().readUInt32LE(0);return Math.floor(h*3/4294967296);}
function replay(world,mode){
 const g=blank(), real=[blank(),blank(),blank()], sham=[blank(),blank(),blank()], seen=real.map(()=>new Set()), scored=[];let scale=1;
 for(const [k,o] of world.obs.entries()){
  const idx=randomLabel(world.seed,k),age=o.age;
  const [ys,ns]=weighted(g,age),p=(ys*scale+1)/(ns*scale+2);
  const local=b=>{const [y,n]=weighted(b,age);return (y*scale+4*p)/(n*scale+4);};
  const rp=local(real[o.site]),sp=local(sham[idx]);
  const comparable=age>=7&&age<=25&&seen.every(s=>[-1,0,1].some(d=>s.has(age+d)));
  assert([p,rp,sp].every(x=>x>=0&&x<=1));
  if(comparable&&o.t>=(mode==='reversed'?576:192))scored.push({t:o.t,age,site:o.site,sham:idx,y:o.y,pooled:p,real:rp,placebo:sp});
  scale*=.98;seen[o.site].add(age);
  for(const a of [g,real[o.site],sham[idx]]){a[age][0]+=o.y/scale;a[age][1]+=1/scale;}
 }
 return {seed:world.seed,mode,alive:world.alive,observations:world.obs.length,scored};
}
function ci(a){if(a.length<2)return null;const n=a.length,m=a.reduce((s,x)=>s+x,0)/n,se=Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(n-1)/n),t=2.005;return {n,m,lo:m-t*se,hi:m+t*se};}
const modeList=['stable','reversed','null'];
function stats(rows){
 const eligible=r=>r.scored.length>=8;
 const effects=(rs,k)=>new Map(rs.filter(eligible).map(r=>[r.seed,r.scored.reduce((s,o)=>s+(o[k]-o.y)**2-(o.real-o.y)**2,0)/r.scored.length]));
 const groups={}, per={};
 for(const mode of modeList){const rs=rows.filter(r=>r.mode===mode),sham=effects(rs,'placebo'),pooled=effects(rs,'pooled');per[mode]=sham;groups[mode]={alive:rs.filter(r=>r.alive).length,visits:rs.reduce((s,r)=>s+r.scored.length,0),covered:sham.size,vsSham:ci([...sham.values()]),vsPooled:ci([...pooled.values()])};}
 const excess=ci([...per.stable.entries()].filter(([s])=>per.null.has(s)).map(([s,d])=>d-per.null.get(s)));
 const l=m=>groups[m].vsSham?.lo??-Infinity;
 return {stage:183,worlds:rows.length,groups,excess,gates:{ledger:true,coverage:modeList.every(m=>groups[m].covered>=56),stable:l('stable')>.005,excess:(excess?.lo??-Infinity)>.005,shift:l('reversed')>0,nullEquivalence:l('null')>-.005&&(groups.null.vsSham?.hi??Infinity)<.005},promotion:false};
}
const sim=pinned(path.join(__dirname,'bai_life182_matched_site_forecasts.js'));
if(process.argv[2]==='test'){
 const w=sim(218900,'stable'),a=replay(w,'stable');
 assert.deepEqual(a,replay(w,'stable'));assert(a.scored.length>0);
 const change=structuredClone(w);const first=a.scored[0];const o=change.obs.find(o=>o.t===first.t);o.y=1-o.y;
 const f=replay(change,'stable').scored[0];for(const k of ['pooled','real','placebo'])assert.equal(f[k],first[k]);assert.notEqual(f.y,first.y);
 console.log('LIFE183: frozen generator, repeatable sham, no outcome leakage');
}else if(process.argv[2]==='run'){
 const rows=[];for(let s=218000;s<218064;s++)for(const m of modeList)rows.push(replay(sim(s,m),m));
 const dir=process.argv[3]||'life183-output';fs.mkdirSync(dir,{recursive:true});fs.writeFileSync(dir+'/world-ledgers.json',JSON.stringify(rows));fs.writeFileSync(dir+'/summary.json',JSON.stringify(stats(rows),null,2));
}
