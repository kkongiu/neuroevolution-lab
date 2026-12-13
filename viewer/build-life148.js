"use strict";
const fs=require("node:fs"),path=require("node:path"),crypto=require("node:crypto"),assert=require("node:assert/strict"),vm=require("node:vm");
const root=path.resolve(__dirname,".."),engineDir=path.join(root,"neuroevolution");
const files=["bai_life135_stock_bridge.js","bai_life138_cost.js","bai_life139_context.js","bai_life140_td.js","bai_life141_shift.js","bai_life143_partial.js","bai_life144_cost.js","bai_life146_homeostasis.js","bai_life147_shared.js","bai_life148_exploration.js"];
const hash=(algorithm,s)=>crypto.createHash(algorithm).update(s).digest("hex");
const hashes=s=>Object.fromEntries(["sha1","sha256"].map(a=>[a,hash(a,s)]));
const bundle={version:"0.1.0",stage:148,sources:Object.fromEntries(files.map(name=>{
 const code=fs.readFileSync(path.join(engineDir,name),"utf8");
 return [name,{code,raw:hashes(code),blob:hashes("blob "+Buffer.byteLength(code)+"\0"+code)}];
}))};
const s=bundle.sources["bai_life148_exploration.js"].code;
assert.equal(bundle.sources["bai_life148_exploration.js"].blob.sha1,"8bab156f3618e7be332c7732ba104a7122648a30");
const end=s.indexOf("\nfunction summarize(rows)");assert.ok(end>0);
const native=new Function("require","__dirname",s.slice(0,end)+"\nreturn {run,W,ledger};")(require,engineDir);
const adapter=fs.readFileSync(path.join(__dirname,"life148-engine.js"),"utf8");
const ctx=vm.createContext({TextEncoder,bundle});
const browser=vm.runInContext(adapter+"\nmakeLife148Engine(bundle)",ctx);
let cases=0,steps=0;
for(const seed of [164900,164901])for(const pattern of ["stable","switch","null"])for(const cost of [15,45])for(const arm of browser.arms){
 const ticks=3072,t=native.W.make(native.W.w,seed,ticks,pattern),expected=native.run(seed,pattern,arm,t,cost);
 const actual=browser.simulate({seed,pattern,cost,arm,ticks});
 assert.deepEqual(JSON.parse(JSON.stringify(actual.row)),expected);
 assert.equal(actual.frames.length,expected.steps);steps+=expected.steps;cases++;
}
console.log("Browser adapter versus original Node simulator: "+cases+" exact final-row matches; "+steps+" replay ticks checked.");
// Also compare the first preregistered seed without selecting a favorable trajectory.
for(const arm of browser.arms){
 const seed=163000,pattern="switch",cost=45,t=native.W.make(native.W.w,seed,3072,pattern);
 assert.deepEqual(JSON.parse(JSON.stringify(browser.simulate({seed,pattern,cost,arm}).row)),native.run(seed,pattern,arm,t,cost));
}
const out=path.resolve(process.argv[2]||path.join(root,"viewer-dist"));fs.mkdirSync(out,{recursive:true});
const template=fs.readFileSync(path.join(__dirname,"index.template.html"),"utf8");
const safeJSON=JSON.stringify(bundle).replace(/</g,"\\u003c");
const html=template.replace("/*__ENGINE__*/",()=>adapter).replace("/*__BUNDLE__*/",()=> "const BUNDLE="+safeJSON+";");
assert.ok(!html.includes("/*__ENGINE__*/")&&!html.includes("/*__BUNDLE__*/"));
const scripts=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)];
assert.equal(scripts.length,1);new vm.Script(scripts[0][1]);
fs.writeFileSync(path.join(out,"index.html"),html);
const manifest={name:"BioMatter Life Viewer",short_name:"BioMatter",id:"./",start_url:"./index.html",scope:"./",display:"standalone",background_color:"#0b1720",theme_color:"#0b1720",icons:[{src:"icon.svg",sizes:"any",type:"image/svg+xml",purpose:"any"}]};
fs.writeFileSync(path.join(out,"manifest.webmanifest"),JSON.stringify(manifest,null,2));
fs.writeFileSync(path.join(out,"icon.svg"),'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 192 192"><rect width="192" height="192" rx="40" fill="#0b1720"/><circle cx="96" cy="96" r="52" stroke="#62d7bd" stroke-width="9" fill="none"/><circle cx="96" cy="96" r="22" fill="#62d7bd"/><circle cx="112" cy="81" r="7" fill="#eaf7ff"/></svg>');
const cache="biomatter-"+hash("sha256",html).slice(0,16);
fs.writeFileSync(path.join(out,"sw.js"),`const CACHE=${JSON.stringify(cache)};self.addEventListener("install",e=>e.waitUntil(caches.open(CACHE).then(c=>c.addAll(["./index.html","./manifest.webmanifest","./icon.svg"])).then(()=>self.skipWaiting())));self.addEventListener("activate",e=>e.waitUntil(caches.keys().then(keys=>Promise.all(keys.filter(k=>k.startsWith("biomatter-")&&k!==CACHE).map(k=>caches.delete(k)))).then(()=>self.clients.claim())));self.addEventListener("fetch",e=>{if(e.request.method!=="GET"||!e.request.url.startsWith(self.registration.scope))return;e.respondWith(fetch(e.request).catch(()=>caches.match(e.request).then(r=>r||(e.request.mode==="navigate"?caches.match("./index.html"):Response.error()))))});`);
fs.writeFileSync(path.join(out,"README.txt"),"BioMatter Life Viewer 0.1.0 — LIFE148\nOpen index.html directly in a modern browser. No server, no account, no network required. For HTTPS hosting copy all files. The service worker enables offline use after first visit. The arena represents three discrete zones, not a physical 2D world.\n");
fs.writeFileSync(path.join(out,"build-report.json"),JSON.stringify({stage:148,version:bundle.version,sourceBlob:bundle.sources["bai_life148_exploration.js"].blob.sha1,exactMatches:cases+6,replayTicksChecked:steps,htmlSha256:hash("sha256",html),htmlBytes:Buffer.byteLength(html)},null,2));
console.log("Standalone viewer generated: "+Buffer.byteLength(html)+" bytes, "+(cases+6)+" exact matches.");
