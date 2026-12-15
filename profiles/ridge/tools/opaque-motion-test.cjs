// Scalar CPU reference for the incremental motion gate in opaque-resolve.cjs.
// u,v are selected history offsets, px,py are unrounded virtual-hit offsets.
// Depth residual is relative to the reference depth, not clip-space depth.
const assert=require('node:assert/strict')
const sat=x=>Math.min(1,Math.max(0,x))
function trust({u,v,px,py,depth=0,age=7,front=true,inside=true,material=true,
 regular=true,valid=true,sigmaError=1,accepted=true}){
 if(!accepted||!regular||age!==7||!material||depth>=.15)return 0
 if(!u&&!v)return 1
 if(!valid||!front||!inside||!(depth<.0375))return 0
 let error=Math.max(Math.abs(px-u),Math.abs(py-v)),speed=Math.max(Math.abs(u),Math.abs(v))
 return .75*sat(1.5-1.25*error)*sat(1.75-.25*speed)*sat(1.75-.25*sigmaError)
}
function weight(q,previous=false){
 const same=!q.u&&!q.v
 if(previous&&!same)return 0
 const f=trust(q)
 const cap=(!previous && same && q.depth<.0375 && q.sigmaError<2) ? .90625 : .875
 const fill=q.missing?cap*sat(7.5-8*q.native):0
 return f*Math.max(fill,.75*sat(2-.25*q.sigmaError)*sat(7.75-8*q.native))
}
module.exports={trust,weight}
if(require.main===module){
 const input={u:1,v:-2,px:1.2,py:-2.3,depth:.01,sigmaError:1,missing:true,native:.25}
 for(let key of ['front','inside','material','valid','regular','accepted'])assert.equal(weight({...input,[key]:false}),0)
 for(let q of [{px:3},{age:6},{depth:.0375},{u:7,px:7},{sigmaError:7}])assert.equal(weight({...input,...q}),0)
 assert.equal(weight({...input,u:0,v:0}),.90625)
 assert.equal(weight({...input,u:0,v:0,depth:.04}),.875)
 let count=0
 for(let v=-8;v<=8;v++)for(let u=-8;u<=8;u++){
   let last=1
   for(let i=0;i<257;i++){
     let w=weight({...input,u,v,px:u+i/128,py:v})
     assert(w<=last&&w>=0&&w<1)
     last=w;count++
   }
 }
 console.log('gate checks',count)
 // Translate a high contrast periodic stripe field. Use the same input
 // noise and native blend in both runs. Track signal in object space.
 for(let speed of [0,1,2,4,6,7]){
   function run(previous){
    const W=256,wrap=i=>(i%W+W)%W,level=i=>(wrap(i)%32<16 ? .25 : .75)
    let h=Array.from({length:W},(_,i)=>level(i)),sum=0,n=0,edge=0
    for(let t=1;t<=96;t++){
     let next=[]
     for(let i=0;i<W;i++){
      const x=wrap(i-t*speed),before=h[wrap(i-speed)],missing=(t+(x>>2)*4)%16>=4
      const sample=level(x)+(missing ? .18 : .04)*Math.sin(2*Math.PI*t/16+.7*x)
      const native=before*.25+sample*.75
      const w=weight({...input,u:-speed,v:0,px:-speed+.25,py:0,missing},previous)
      const z=native+w*(before-native)
      if(t>16){sum+=(z-before)**2;n++;edge+=+(Math.abs(z-level(x))>.25)}
      next.push(z)
     }
     h=next
    }
    assert.equal(edge,0)
    return Math.sqrt(sum/n)
   }
   const a=run(true),b=run(false)
   console.log('px/frame',speed,a.toFixed(5),b.toFixed(5),((b/a-1)*100).toFixed(2)+'%')
   if(speed<7)assert(b<a)
   else assert.equal(b,a)
 }
 // Measure the worst step response over all 16 starting phases. Include
 // a spatially supported step and a strong change outside the boost.
 for(const sigmaError of [1,3,8])for(const speed of [0,2]){
   let latency=[true,false].map(previous=>Math.max(...Array.from({length:16},(_,phase)=>{
     let h=0
     for(let frame=0;frame<32;frame++){
       let w=weight({...input,u:speed,v:0,px:speed,py:0,sigmaError,missing:(phase+frame)%16>=4},previous)
       const native=.75+.25*h
       h=native+w*(h-native)
       if(h>=.5)return frame+1
     }
     throw Error('unresponsive history')
   })))
   console.log('step to half, deviation/speed',sigmaError,speed,latency)
   if(speed===0&&sigmaError>=2)assert.equal(latency[0],latency[1])
   if(speed&&sigmaError>=7)assert.equal(latency[1],1)
 }
}
