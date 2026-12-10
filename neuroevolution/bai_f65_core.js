function coreFactory(){
 function rng(s){return ()=>{s^=s<<13;s^=s>>>17;s^=s<<5;return s>>>0}}
 const clip=(x,l,h)=>Math.max(l,Math.min(h,x));
 function graph(n,geo){
  const adj=Array.from({length:n},()=>[]);
  function add(i,j){if(i!==j&&!adj[i].includes(j))adj[i].push(j)}
  if(geo==="ring"){for(let i=0;i<n;i++)for(let d of [-3,-2,-1,1,2,3])add(i,(i+d+n)%n)}
  else if(geo==="3d"){let l=Math.round(Math.cbrt(n));if(l*l*l!==n)throw Error("cube");for(let i=0;i<n;i++){let x=i%l,y=Math.floor(i/l)%l,z=Math.floor(i/l/l);for(let [a,b,c] of [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])add(i,((z+c+l)%l*l+(y+b+l)%l)*l+(x+a+l)%l)}}
  else {let l=Math.round(Math.sqrt(n));if(l*l!==n)throw Error("square");for(let i=0;i<n;i++){let x=i%l,y=Math.floor(i/l);for(let [a,b] of [[1,0],[-1,0],[0,1],[0,-1],[1,1],[-1,-1]])add(i,(y+b+l)%l*l+(x+a+l)%l)}}
  return adj;
 }
 function make(n,geo,seed,opts={}){
  const r=rng(seed),adj=graph(n,geo),s=new Int8Array(n),e=new Int16Array(n).fill(opts.initialEnergy??24),edges=adj.map((a,i)=>a.map(j=>({j,w:opts.empty?0:(r()%2?1:-1),p:opts.empty?0:12,c:0})));
  const multi=opts.scales>=2?opts.scales:0,single=opts.scales===1;
  if(multi)for(let arr of edges)for(let a of arr){a.f=a.w;a.m=0;if(multi===3)a.l=0;}
  let t=0,input=0,cost=0,spill=0,transport=0,initial=e.reduce((a,b)=>a+b,0),births=0,deaths=0,signals=0,audits=0;
  function audit(){if(e.reduce((a,b)=>a+b,0)!==initial+input-cost-spill)throw Error("ledger");for(let i=0;i<n;i++){if(e[i]<0||e[i]>64||Math.abs(s[i])>1)throw Error("node bound");for(let a of edges[i])if(Math.abs(a.w)>4||a.p<0||a.p>32||Math.abs(a.c)>8||(a.p===0&&(a.w||a.c)))throw Error("edge bound");if(multi)for(let a of edges[i]){for(let k of multi===3?['f','m','l']:['f','m'])if(!Number.isFinite(a[k])||Math.abs(a[k])>4+1e-9||(!a.p&&a[k]!==0))throw Error('multiscale bound')}}audits++}
  function step({clamp=null,supply=4,mode="use",plastic=true,grow=true,freeze=false,diffuse=false,decayPeriod=1,novelPlastic=false,idleMaintenancePeriod=4,reserveActivation=false,meta=false,eta=.65,coupling=.08,slowCoupling=.012,fastDecay=.025,slowDecay=.001,trackUse=false,normCap=0}={}){
   // Local energy intake, capped storage. All costs paid before use.
   for(let i=0;i<n;i++){let q=typeof supply==="number"?supply:supply[i];input+=q;let v=e[i]+q;spill+=Math.max(0,v-64);e[i]=Math.min(64,v)}
   if(diffuse){
    // Conservative physical transport, independent of the plastic signal graph.
    // Each unordered neighbor pair is visited once, with rotating origin.
    for(let k=0;k<n;k++){let i=(k+t)%n;for(let j of adj[i])if(j>i){
      let d=e[i]-e[j],q=Math.min(2,Math.floor(Math.abs(d)/2));
      if(q){let a=d>0?i:j,b=d>0?j:i;e[a]-=q;e[b]+=q;transport+=q}
    }}
   }
   let old=s.slice();if(clamp)for(let i=0;i<n;i++)if(clamp[i]!==null)old[i]=clamp[i];
   let next=new Int8Array(n),uses=edges.map(a=>a.map(()=>0)),powered=edges.map(a=>a.map(()=>false));
   function pay(i,q){if(e[i]<q)return false;e[i]-=q;cost+=q;return true}
   // Directed edge maintained by receiver. A fixed neighbor order is rotated by time.
   for(let i=0;i<n;i++){
    let h=0,arr=edges[i],len=arr.length;
    let reserved=reserveActivation&&e[i]>0; if(reserved)e[i]--;
    for(let k=0;k<len;k++){let j=(k+t)%len,a=arr[j];if(!a.p)continue;if(t%(old[i]||old[a.j]?4:idleMaintenancePeriod)===0&&!pay(i,1))continue;powered[i][j]=true;if(old[a.j]&&a.w&&pay(i,1)){h+=a.w*old[a.j];uses[i][j]=a.w*old[a.j];signals++}}
    let z=clamp&&clamp[i]!==null?clamp[i]:Math.abs(h)>=2?Math.sign(h):0;
    if(reserved){if(z){cost++;next[i]=z}else e[i]++}else next[i]=z&&pay(i,1)?z:0;
   }
   if(!freeze)for(let i=0;i<n;i++)for(let k=0;k<edges[i].length;k++){
    let a=edges[i][k],v=old[a.j]*next[i],used=uses[i][k]!==0;
    if(trackUse)a.recentUse=.95*(a.recentUse??0)+.05*Number(used);
    if(a.p){
     let activity=mode==="exposure"?v!==0:mode==="use"?used:mode==="effective"?used&&next[i]!==0:false;
     if(mode!=="none")a.p=clip(a.p-Number(t%decayPeriod===0)+(activity?3:0),0,32);
     if(!a.p){a.w=a.c=0;if(multi){a.f=a.m=0;if(multi===3)a.l=0}deaths++;continue}
     if(single&&plastic){a.w=clip(a.w+eta*(powered[i][k]?v:0)-fastDecay*a.w,-4,4)}else if(multi&&plastic){
      let f=a.f,m=a.m,l=multi===3?a.l:0;
      let z=powered[i][k]?v:0, k1=coupling*(f-m),k2=multi===3?slowCoupling*(m-l):0;
      // Local historical magnitude changes coupling, not task importance.
      let rate=meta?eta/(1+.5*Math.abs(m)):eta;
      a.f=clip(f+rate*z-k1-fastDecay*f,-4,4);
      a.m=clip(m+k1-k2-slowDecay*m,-4,4);
      if(multi===3)a.l=clip(l+k2-slowDecay*.1*l,-4,4);
      a.w=clip(a.f,-4,4);
     }else if(plastic&&powered[i][k]&&v&&(!novelPlastic||next[i]!==s[i]||old[a.j]!==s[a.j])){a.c=clip(a.c+v,-8,8);if(Math.abs(a.c)>=3){a.w=clip(a.w+Math.sign(a.c),-4,4);a.c=0}}
     else if(a.c)a.c-=Math.sign(a.c);
    }else if(grow&&v&&r()%16===0&&pay(i,2)){a.w=v;a.p=8;a.c=0;if(multi){a.f=v;a.m=0;if(multi===3)a.l=0}births++}
   }
   if(!freeze&&plastic&&normCap>0)for(let arr of edges){let total=arr.reduce((s,a)=>s+(a.p?Math.abs(a.w):0),0);if(total>normCap)for(let a of arr)if(a.p){a.w*=normCap/total;if(multi)a.f=a.w}}
   s.set(next);t++;audit();return stats()
  }
  function stats(){let active=0,weight=0,persist=0;for(let a of edges)for(let z of a)if(z.p){active++;weight+=Math.abs(z.w);persist+=z.p}return {t,active,weight,persist,nonzero:s.reduce((a,b)=>a+Number(b!==0),0),energy:e.reduce((a,b)=>a+b,0),input,cost,spill,transport,births,deaths,signals,audits}}
  function recall(cue,steps=6){let v=Int8Array.from(cue);for(let t=0;t<steps;t++){let next=new Int8Array(n);for(let i=0;i<n;i++){let h=edges[i].reduce((a,b)=>a+(b.p?b.w*v[b.j]:0),0);next[i]=Math.abs(h)>=2?Math.sign(h):0}v=next}return v}
  function snapshot(){return {s:Array.from(s),e:Array.from(e),edges:edges.map(a=>a.map(z=>({...z}))),stats:stats()}}
  return {s,e,edges,step,stats,recall,snapshot,audit}
 }
 return {make,graph,rng};
}
module.exports=coreFactory;
