// Verbatim F65 engine; this file is only the FlyLoop encoding/readout adapter.
const makeController=(core, seed, plastic)=>{
  const brain=core.make(64,"2d",seed>>>0||1,{scales:1,initialEnergy:0});
  let calls=0,nonzero=0;
  const initial=brain.edges.map(row=>row.map(a=>a.w));
  const clip=x=>Math.max(-1,Math.min(1,x));
  function step(input){
    if(input.length!==8||input.some(x=>!Number.isFinite(x))) throw Error("invalid local observation");
    const clamp=Array(64).fill(null);
    input.forEach((v,i)=>{const x=clip(v);clamp[2*i]=Math.abs(x)>=.25?Math.sign(x):0;clamp[2*i+1]=Math.abs(x)>=.75?Math.sign(x):0;});
    for(let i=0;i<2;i++)brain.step({clamp,supply:12,mode:"none",plastic,grow:false,freeze:!plastic,normCap:12,reserveActivation:true});
    const read=start=>clip(2*Array.from(brain.s.slice(start,start+8)).reduce((a,b)=>a+b,0)/8);
    const motor=[read(24),read(40)];calls++;nonzero+=Number(motor.some(x=>x!==0));
    return motor;
  }
  function summary(){
    const stats=brain.stats();
    let maxChange=0;
    for(let i=0;i<64;i++)for(let j=0;j<brain.edges[i].length;j++)maxChange=Math.max(maxChange,Math.abs(initial[i][j]-brain.edges[i][j].w));
    if(!plastic&&maxChange!==0)throw Error("frozen weights changed");
    return {...stats,calls,motorNonzero:nonzero,maxChange};
  }
  return {step,summary};
};
module.exports=makeController;
if(require.main===module){
  const core=require("./bai_f65_core")(), agents=new Map();
  const rl=require("readline").createInterface({input:process.stdin,crlfDelay:Infinity});
  rl.on("line",line=>{
    try{
      const m=JSON.parse(line);
      let result;
      if(m.op==="init"){if(agents.has(m.id))throw Error("duplicate agent");agents.set(m.id,makeController(core,m.seed,m.plastic));result=true;}
      else if(m.op==="step"){result=agents.get(m.id).step(m.input);}
      else if(m.op==="summary"){result=Object.fromEntries(Array.from(agents,([id,a])=>[id,a.summary()]));}
      else throw Error("unknown op");
      process.stdout.write(JSON.stringify({ok:true,result})+"\n");
    }catch(e){process.stdout.write(JSON.stringify({ok:false,error:String(e)})+"\n");process.exitCode=1;}
  });
}
