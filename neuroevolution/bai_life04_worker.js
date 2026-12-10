// LIFE04 frozen F65 feature substrate, no learned synapses in core.
const core=require("./bai_f65_core")(), agents=new Map();
const rl=require("readline").createInterface({input:process.stdin,crlfDelay:Infinity});
rl.on("line",line=>{
  try{
    const m=JSON.parse(line);
    let result;
    if(m.op==="init"){
      if(agents.has(m.id))throw Error("duplicate agent");
      agents.set(m.id,core.make(64,"2d",m.seed>>>0||1,{scales:1,initialEnergy:0}));
      result=true;
    }else if(m.op==="step"){
      const b=agents.get(m.id), x=m.input;
      if(x.length!==8||x.some(v=>!Number.isFinite(v)))throw Error("invalid input");
      const clamp=Array(64).fill(null);
      x.forEach((v,i)=>{v=Math.max(-1,Math.min(1,v));clamp[2*i]=Math.abs(v)>=.25?Math.sign(v):0;clamp[2*i+1]=Math.abs(v)>=.75?Math.sign(v):0;});
      for(let i=0;i<2;i++)b.step({clamp,supply:12,mode:"none",plastic:false,grow:false,freeze:true,reserveActivation:true});
      result=[...b.s.slice(16,24),...b.s.slice(56,64)];
    }else if(m.op==="summary"){
      result=Object.fromEntries(Array.from(agents,([id,b])=>[id,b.stats()]));
    }else throw Error("unknown op");
    process.stdout.write(JSON.stringify({ok:true,result})+"\n");
  }catch(e){process.stdout.write(JSON.stringify({ok:false,error:String(e)})+"\n");process.exitCode=1;}
});
