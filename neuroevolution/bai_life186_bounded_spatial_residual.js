'use strict';
// Same ecology, separate preregistered decision rule. No modifications to LIFE185.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const s=fs.readFileSync(path.join(__dirname,'bai_life185_closed_loop_choice.js'),'utf8');
assert.equal(crypto.createHash('sha256').update(s).digest('hex'),'a2809355ffb157a7c8cdb78f0e83ce38e673c490bb998d7186db794140281d28');
const edits=[
 ["['local','pooled','sham','siteRate','oldest','cycle']","['local','pooled','sham','oldest','ungated']"],
 ['lateFood=0,round=0','lateFood=0,round=0,eligible=0,changed=0'],
 [`const j=forced?h(seed,round,729)%3:[0,1,2].sort((a,b)=>score[b]-score[a]||h(seed,round,a,18)-h(seed,round,b,18))[0];choices[j]++;`,`const items=[0,1,2], tie=(a,b)=>h(seed,round,a,18)-h(seed,round,b,18);
  const base=S.map((s,k)=>Math.min(age[k],22)-Math.abs(s)*2*1.5*.20);
  const oldest=items.slice().sort((a,b)=>base[b]-base[a]||tie(a,b))[0];
  const near=items.filter(k=>base[oldest]-base[k]<=.81);
  const shortlist=arm==='ungated'?items:near;
  const preferred=shortlist.sort((a,b)=>score[b]-score[a]||tie(a,b))[0];
  const j=forced?h(seed,round,729)%3:arm==='oldest'?oldest:preferred;
  if(!forced&&near.length>1)eligible++;
  if(!forced&&j!==oldest)changed++;
  if(!forced&&arm!=='ungated')assert(base[oldest]-base[j]<=.81);
  choices[j]++;`],
 ['lateFood,round,choices','lateFood,round,choices,eligible,changed'],
 ['groups[mode]={pairs,survivors:','groups[mode]={pairs,coverage:rs.filter(r=>r.arm===\'local\'&&r.eligible>=8&&r.changed>=4).length,survivors:'],
 ["gates.null=groups.null.pairs.sham.net.lo>-.025;","gates.null=['oldest','sham','pooled'].every(a=>groups.null.pairs[a].net.lo>-.025);\n gates.coverage=['stable','reversed'].every(m=>groups[m].coverage>=56);"],
 ['groups[m].pairs.pooled.steps.hi<=.05&&groups[m].pairs.sham.steps.hi<=.05','groups[m].pairs.oldest.steps.hi<=.02&&groups[m].pairs.sham.steps.hi<=.02'],
 ['stage:185','stage:186'],
 ['const r=sim(222900','const r=sim(224900'],['deepEqual(r,sim(222900','deepEqual(r,sim(224900'],
 ['let s=222000;s<222064','let s=224000;s<224064'],
 ['LIFE185 deterministic','LIFE186 deterministic'],
 ['life185-output','life186-output']
];
let code=s;
for(const [a,b] of edits){if(a===b)continue;assert.equal(code.split(a).length,2,a);code=code.replace(a,b);}
vm.runInNewContext(code,{require,__dirname,process,console});
