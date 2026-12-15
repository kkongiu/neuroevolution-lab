'use strict';
// Reuse the exact LIFE183 implementation; only the declared experimental changes below apply.
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const source=fs.readFileSync(path.join(__dirname,'bai_life183_sham_site_controls.js'),'utf8');
assert.equal(crypto.createHash('sha256').update(source).digest('hex'),'87b0ab3e2821b3515ba2e67011999056ab6a2a131ec01c0781efc45490e9f24d');
const changes=[
 ["const revised=s.replace(marker,", "const revised=s.replace('H=768, pivot=384','H=2304, pivot=1152').replace(marker,"],
 ['length:769','length:2305'],
 ["o.t>=(mode==='reversed'?576:192)",'o.t>=1344'],
 ['if(a.length<2)return null','if(a.length<56)return null'],
 ['t=2.005','t=2.01'],
 ['ledger:true,coverage:','ledger:true,viable:modeList.every(m=>groups[m].alive>=56),coverage:'],
 ['stage:183','stage:184'],
 ['218900','220900'],
 ['let s=218000;s<218064','let s=220000;s<220064'],
 ['LIFE183: frozen','LIFE184: frozen'],
 ['life183-output','life184-output']
];
let code=source;
for (const [from,to] of changes){assert.equal(code.split(from).length,2,from);code=code.replace(from,to);}
vm.runInNewContext(code,{require,__dirname,process,console,structuredClone});
