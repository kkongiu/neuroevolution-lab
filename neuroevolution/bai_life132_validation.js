"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict");
const hash=s=>crypto.createHash("sha1").update("blob "+Buffer.byteLength(s)+"\0").update(s).digest("hex");
const seeds=Array.from({length:32},(_,i)=>143000+i),profiles=["shared","stress"],arms=["adaptive","uniformPolicy","temporalOnly","eventOnly","failure2","utility","utilityNoTemporal","delayed","delayedNoTemporal","matchedImmediate"];
function matched(scores,context,experts,policies,prob,a,r){
 for(let c=0;c<2;c++)for(const j of experts)scores[c][j]=Math.max(-4,Math.min(4,.995*scores[c][j]+(c===context?.08*.01*r*policies[j][a]/prob[a]:0)));
}
function setup(){
 let s=fs.readFileSync(path.join(__dirname,"bai_life132_credit.js"),"utf8");assert.equal(hash(s),"5ff7ddae8f26658ec78693c88b8bd9301752c2fe");
 const anchor="if(opt.creditLambda!==undefined){";
 assert.equal(s.split(anchor).length,2);
 s=s.replace(anchor,()=> "if(opt.matchedImmediate){("+matched.toString().replace(/\s*\n\s*/g,' ')+")(utility,qkey,activeExperts(mode),arb.policies,arb.prob,a,r);}else "+anchor);
 const end=s.indexOf("if(require.main===module)");assert.ok(end>0);
 return new Function("require","__dirname",s.slice(0,end)+"\n;return {harness,inputs};")(require,__dirname);
}
function evaluate(condition,delay,informative){
 const H=setup(),src=H.inputs(),h=H.harness(),{M,L}=h.build(src.slice(0,5),src[5],condition,delay,informative),rows=[];
 for(const seed of seeds)for(const profile of profiles)for(const arm of arms){
 const base=arm==="delayedNoTemporal"?"utilityNoTemporal":["delayed","matchedImmediate"].includes(arm)?"utility":arm;
 let opt=h.opts(base,delay);
 if(arm==="delayed"||arm==="delayedNoTemporal")opt={...opt,creditLambda:.99};
 if(arm==="matchedImmediate")opt={...opt,matchedImmediate:true};
 rows.push({...M.run(L,seed,base,profile,2400,opt),arm});
 }
 const out={stage:132,phase:"validation",condition,delay,informative,seeds,profiles,trials:rows.length,ledgers:true,rows};
 verify(out);return out;
}
function verify(r){
 assert.equal(r.stage,132);assert.equal(r.phase,"validation");assert.deepEqual(r.seeds,seeds);assert.deepEqual(r.profiles,profiles);
 assert.equal(r.trials,640);assert.equal(r.rows.length,640);assert.equal(r.ledgers,true);
 const keys=new Set();for(const x of r.rows){
 assert.ok(seeds.includes(x.seed)&&profiles.includes(x.profile)&&arms.includes(x.arm));
 const k=[x.seed,x.profile,x.arm].join("/");assert.ok(!keys.has(k));keys.add(k);
 assert.ok(x.initialStock+x.supplied-x.consumed===x.finalStock&&x.peak<=8&&x.steps<=x.scheduled);
 assert.ok(Number.isFinite(x.fitness)&&Number.isFinite(x.survival));
 }assert.equal(keys.size,640);
}
const avg=a=>a.reduce((s,v)=>s+v,0)/a.length;
function combine(rs){
 assert.equal(rs.length,6);rs.forEach(verify);
 const group=(c,i)=>[8,32].map(d=>{const x=rs.filter(r=>r.condition===c&&r.informative===i&&r.delay===d);assert.equal(x.length,1);return x[0];});
 const h=group("hidden",true),n=group("hidden",false),c=group("combined",true);
 const stats=(g,b,k,margin)=>{const ds=seeds.map(seed=>avg(g.flatMap(r=>profiles.map(p=>{const find=a=>r.rows.find(x=>x.seed===seed&&x.profile===p&&x.arm===a)[k];return find("delayed")-find(b);})))),mean=avg(ds),half=2.040*Math.sqrt(ds.reduce((s,v)=>s+(v-mean)**2,0)/31/32);return {comparator:b,metric:k,margin,mean,ci:[mean-half,mean+half],pass:mean-half>margin};};
 const gates=["utility","uniformPolicy","matchedImmediate","delayedNoTemporal","temporalOnly"].map(b=>stats(h,b,"fitness",0));
 gates.push(stats(n,"eventOnly","fitness",-.03),stats(h,"failure2","survival",-.05));
 const means=Object.fromEntries([["hiddenPositive",h],["hiddenNegative",n],["combinedPositive",c]].map(([k,g])=>[k,Object.fromEntries(arms.map(a=>[a,Object.fromEntries(["fitness","survival","gross"].map(m=>[m,avg(g.flatMap(r=>r.rows.filter(x=>x.arm===a).map(x=>x[m])))]))]))]));
 return {stage:132,phase:"validation",trials:3840,decisions:rs.flatMap(r=>r.rows).reduce((s,x)=>s+x.steps,0),gates,passed:gates.every(g=>g.pass),means};
}
function test(){
 const s=[[1,1,1],[1,1,1]];matched(s,0,[0],{0:[1,0]},[.5,.5],0,.4);assert.equal(s[0][0],.995+.08*.01*.4*2);assert.equal(s[1][0],.995);
 const H=setup(),src=H.inputs(),h=H.harness(),{M,L}=h.build(src.slice(0,5),src[5],"hidden",8,true);
 const opt=h.opts("utility",8);const a=M.run(L,144000,"utility","shared",128,{...opt,matchedImmediate:true});assert.ok(Number.isFinite(a.fitness));assert.deepEqual(a,M.run(L,144000,"utility","shared",128,{...opt,matchedImmediate:true}));
 console.log("validation harness smoke checks passed");
}
if(require.main===module){const [cmd,c,d,i]=process.argv.slice(2);if(cmd==="test")test();else if(cmd==="run")console.log(JSON.stringify(evaluate(c,Number(d),i==="positive")));else if(cmd==="combine")console.log(JSON.stringify(combine(process.argv.slice(3).map(p=>JSON.parse(fs.readFileSync(p,"utf8")))),null,2));else throw Error("test|run|combine");}
