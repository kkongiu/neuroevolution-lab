"use strict";
// Browser adapter, separate from the scientific simulator. No policy logic is reimplemented.
function makeLife148Engine(bundle) {
  const sources=bundle.sources, NativeFunction=Function;
  const fail=(m)=>{throw Error(m||"Assertion failed");};
  const A=(x,m)=>{if(!x)fail(m);};
  A.ok=A; A.equal=(a,b,m)=>{if(!Object.is(a,b))fail(m||("Not equal: "+a+" / "+b));};
  A.deepEqual=(a,b,m)=>{if(JSON.stringify(a)!==JSON.stringify(b))fail(m||"Not deeply equal");};
  A.strictEqual=A.equal; A.deepStrictEqual=A.deepEqual;
  const byteLength=s=>new TextEncoder().encode(s).length;
  const Buffer={byteLength};
  const fs={readFileSync(name,encoding){A.equal(encoding,"utf8");const f=sources[name.split("/").pop()];A.ok(f,"Missing source "+name);return f.code;}};
  const path={join:(...parts)=>parts.join("/")};
  // Every accepted digest is of an exact source string whose real digests were computed by Node at build time.
  const hashInputs=new Map();
  for(const f of Object.values(sources)){
    hashInputs.set(f.code,f.raw); hashInputs.set("blob "+byteLength(f.code)+"\0"+f.code,f.blob);
  }
  const crypto={createHash(algorithm){let input="";return {update(s){input+=s;return this;},digest(enc){A.equal(enc,"hex");const h=hashInputs.get(input);A.ok(h&&h[algorithm],"Unsupported digest input: "+algorithm);return h[algorithm];}};}};
  const req=name=>{const x={"node:fs":fs,"node:path":path,"node:assert/strict":A,"node:crypto":crypto}[name];A.ok(x,"Unsupported module: "+name);return x;};
  let frames=null;
  function trace(f){
    if(!frames)return;
    if(f.step===frames.length+1)frames.push(f);
    else {A.ok(f.step>0&&f.step<=frames.length,"Nonsequential trace");A.deepEqual(f,frames[f.step-1],"Prefix replay diverged");}
  }
  function InstrumentFunction(...args){
    let body=args.pop();
    const fixed=body.includes("const P=policy(),stock=[1,1,1]");
    const residual=body.includes("const stock=[1,1,1],Q=new Map(),R=")&&body.includes("let stress=.5,epsilonSum=0,energy=2700");
    if(fixed||residual){
      const marker="loc=a;";
      A.equal(body.split(marker).length,2,"Ambiguous instrumentation point");
      const prob=fixed?"q.slice()":"[0,1,2].map(i=>p[(i-loc+3)%3])";
      const values=fixed?"null":"[0,1,2].map(i=>v[(i-loc+3)%3])";
      const sensor=fixed?"Number(local)":"Number(stock[loc]+(a===loc?r:0)>0)";
      const epsilon=fixed?"null":"eps",stress=fixed?"null":"stress";
      body=body.replace(marker,()=>`__trace({arm,step:steps,from:loc,to:a,stockBefore:stock.map((x,i)=>x+(i===a?r:0)),stockAfter:stock.slice(),cue:cue.slice(),draw,prob:${prob},values:${values},local:${sensor},energy,net,food,moves,harvest:r,delta,epsilon:${epsilon},stress:${stress}});loc=a;`);
    }
    const fn=NativeFunction(...args,"Function","Buffer","__trace",body);
    return (...values)=>fn(...values,InstrumentFunction,Buffer,trace);
  }
  const source=sources["bai_life148_exploration.js"].code;
  const end=source.indexOf("\nfunction summarize(rows)");A.ok(end>0);
  const api=InstrumentFunction("require","__dirname",source.slice(0,end)+"\nreturn {run,W,ledger};")(req,"neuroevolution");
  const arms=["localFixed","costAdaptive","sharedResidual","residualLow","residualEnergy","residualStress"];
  function simulate({seed=163000,pattern="switch",cost=45,arm="residualLow",ticks=3072}={}){
    A.ok(Number.isSafeInteger(seed)&&seed>=0&&seed<=2147483647,"Invalid seed");
    A.ok(["stable","switch","null"].includes(pattern)&&[15,45].includes(cost)&&arms.includes(arm),"Invalid scenario");
    A.ok(Number.isInteger(ticks)&&ticks>=1&&ticks<=3072,"Invalid tick count");
    const tape=api.W.make(api.W.w,seed,ticks,pattern);
    frames=[];
    try {
      const row=api.run(seed,pattern,arm,tape,cost);api.ledger(row);
      A.equal(frames.length,row.steps,"Missing frames");
      let net=0,food=0,moves=0,energy=2700,loc=0,stock=[1,1,1];
      for(const f of frames){
        const t=tape[f.step-1];
        A.equal(f.from,loc);A.deepEqual(f.cue,t.cue);A.equal(f.draw,t.draw);
        A.deepEqual(f.stockBefore,stock.map((x,i)=>Math.min(1,x+t.refill[i])));
        A.equal(f.harvest,f.stockBefore[f.to]);A.deepEqual(f.stockAfter,f.stockBefore.map((x,i)=>x-(i===f.to?f.harvest:0)));
        A.ok(Math.abs(f.prob.reduce((s,v)=>s+v,0)-1)<1e-10);
        // Original residual draws are in relative action order; fixed draws are absolute.
        const order=f.epsilon===null?[0,1,2]:[loc,(loc+1)%3,(loc+2)%3];
        const chosen=f.draw<f.prob[order[0]]?order[0]:f.draw<f.prob[order[0]]+f.prob[order[1]]?order[1]:order[2];
        A.equal(f.to,chosen);
        const delta=110*f.harvest-40-cost*Number(f.to!==loc);
        net+=delta;food+=f.harvest;moves+=Number(f.to!==loc);energy=Math.min(5000,energy+delta);
        A.equal(f.delta,delta);A.equal(f.energy,energy);A.equal(f.net,net);A.equal(f.food,food);A.equal(f.moves,moves);
        stock=f.stockAfter;loc=f.to;
      }
      A.equal(row.energy,energy);A.equal(row.net,net);A.equal(row.food,food);A.equal(row.moves,moves);
      return {row,frames};
    } finally {frames=null;}
  }
  return {simulate,arms};
}
if(typeof module!=="undefined")module.exports=makeLife148Engine;
