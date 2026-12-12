"use strict";
// ES010 protocol 9d0d4c46fd6a685a75815d29dc3539bc179dac59
const PIN="7d8fd6423c0b574ffdd6c55b8a22dbbb0dc0217b", LIFE="4718e9e937df7fad891c596de09b0af2e3353ed0", ES="3d233b036d8e3c51f75d3d9884a4948007f9a8bb", SUMMARY="900b72ca9426d8854b2c9c1b63ad1b679623eb7b";
const range=n=>Array.from({length:n},(_,i)=>i),avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
const check=(x,msg="invariant")=>{if(!x)throw Error(msg);};
function setup(src,shared,life,es,summary,condition,delay,informative){
 const A=new Function(life+"\n;return {build,patch,opts,ARMS};")(),B=new Function(es+"\n;return {build};")();
 const anchor=" const brain=new Function(",p=A.patch(shared,delay,informative);check(shared.split(anchor).length===2&&p.split(anchor).length===2);
 const physical=shared.split(anchor)[0]+anchor+p.split(anchor)[1];
 const X=A.build(src,shared,condition,delay,informative),Y=B.build(src,physical,condition);
 check(summary.selected.length===6&&summary.selected.every((r,i)=>r.replicate===i));
 const arms=[...A.ARMS,...summary.selected.flatMap((r,i)=>["es"+i,"random"+i])];
 return {A,X,Y,arms,run(seed,profile,name,H){if(A.ARMS.includes(name))return X.M.run(X.L,seed,name,profile,H,A.opts(name,delay));const m=/^(es|random)([0-5])$/.exec(name);check(m);return Y.M.run(Y.L,seed,name,profile,H,summary.selected[Number(m[2])][m[1]]);}};
}
function execute(src,shared,life,es,summary,condition,delay,informative){
 const S=setup(src,shared,life,es,summary,condition,delay,informative),seeds=range(32).map(i=>140000+i),profiles=["shared","stress"],rows=[];
 for(const seed of seeds)for(const profile of profiles)for(const name of S.arms)rows.push(S.run(seed,profile,name,2400));
 check(rows.length===1216&&rows.every(r=>r.initialStock+r.supplied-r.consumed===r.finalStock&&r.peak<=8&&r.steps<=r.scheduled));
 const metrics=["fitness","survival","gross","net"],means=Object.fromEntries(S.arms.map(a=>[a,Object.fromEntries(metrics.map(m=>[m,avg(rows.filter(r=>r.arm===a).map(r=>r[m]))]))]));
 return {stage:"ES010",condition,delay,informative,seeds,profiles,arms:S.arms,rows,means,trials:rows.length,decisions:rows.reduce((s,r)=>s+r.steps,0),ledgers:true};
}
function combine(results){
 check(results.length===6&&new Set(results.map(r=>r.condition+"/"+r.delay+"/"+r.informative)).size===6&&results.every(r=>r.trials===1216&&r.ledgers));
 const arms=results[0].arms, groups={hiddenPositive:results.filter(r=>r.condition==="hidden"&&r.informative),combinedPositive:results.filter(r=>r.condition==="combined"&&r.informative),hiddenNegative:results.filter(r=>r.condition==="hidden"&&!r.informative)};
 const metrics=["fitness","survival","gross","net"],all=[...arms,"esMean","randomMean"];
 const names=a=>a==="esMean"?range(6).map(i=>"es"+i):a==="randomMean"?range(6).map(i=>"random"+i):[a];
 const val=(rs,seed,a,m)=>avg(rs.flatMap(r=>r.rows.filter(x=>x.seed===seed&&names(a).includes(x.arm)).map(x=>x[m])));
 const means=Object.fromEntries(Object.entries(groups).map(([k,rs])=>[k,Object.fromEntries(all.map(a=>[a,Object.fromEntries(metrics.map(m=>[m,avg(rs[0].seeds.map(seed=>val(rs,seed,a,m)))]))]))]));
 function stat(differences){const mean=avg(differences),h=2.040*Math.sqrt(differences.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {mean,ci:[mean-h,mean+h],differences};}
 const h=groups.hiddenPositive,n=groups.hiddenNegative,contrasts={};for(const b of ["esMean","randomMean","adaptive","failure2"])contrasts["temporalOnly vs "+b]=stat(h[0].seeds.map(seed=>val(h,seed,"temporalOnly","fitness")-val(h,seed,b,"fitness")));
 contrasts["ES vs random"]=stat(h[0].seeds.map(seed=>val(h,seed,"esMean","fitness")-val(h,seed,"randomMean","fitness")));
 contrasts["negative temporal vs base"]=stat(n[0].seeds.map(seed=>val(n,seed,"temporalOnly","fitness")-val(n,seed,"baseOnly","fitness")));
 contrasts["temporal informative vs uninformative"]=stat(h[0].seeds.map(seed=>val(h,seed,"temporalOnly","fitness")-val(n,seed,"temporalOnly","fitness")));
 return {stage:"ES010",trials:results.reduce((s,r)=>s+r.trials,0),decisions:results.reduce((s,r)=>s+r.decisions,0),means,contrasts};
}
if(typeof require!=="undefined"&&require.main===module){
 const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex");
 if(process.argv[2]==="combine"){console.log(JSON.stringify(combine(process.argv.slice(3).map(p=>JSON.parse(fs.readFileSync(p,"utf8"))))));}
 else{const files=["bai_life77_robustness.js","bai_life91_96_sensory.js","bai_life98_102_consequence.js","bai_life106_107_multi.js","bai_life109_118_ecology_run.js","bai_homeostasis_es_shared.js","bai_es010_life130_reference.js","bai_es009_memory.js"],s=files.map(n=>fs.readFileSync(path.join(__dirname,n),"utf8")),sum=fs.readFileSync(path.join(__dirname,"../reports/es009_summary_2026-12-12.json"),"utf8"),pins=new Function(s[5]+"\n;return PINS;")();
 check(hash(s[5])===PIN&&hash(s[6])===LIFE&&hash(s[7])===ES&&hash(sum)===SUMMARY&&pins.every((p,i)=>p===hash(s[i])),"pin");console.log(JSON.stringify(execute(s.slice(0,5),s[5],s[6],s[7],JSON.parse(sum),process.argv[2],Number(process.argv[3]),process.argv[4]!=="negative")));}}
