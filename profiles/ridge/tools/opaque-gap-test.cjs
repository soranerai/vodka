// Scalar contract for the additional history weight on a reconstructed ray.
// Inputs correspond to the existing resolve after its geometry/history test.
const assert=require('node:assert/strict')
const sat=x=>Math.min(1,Math.max(0,x))
function gap({mask,ratio=2,same=true,age=7,regular=true,filled=true,accepted=true,weight,prev}){
 if(!accepted||!same||age!==7||!regular||!filled||ratio!==2||mask>>>26!==42)return prev
 return Math.max(prev,.875*sat(7.5-8*weight))
}
module.exports=gap
if(require.main===module){
 const input={mask:0xaa7fdffe,weight:.25,prev:0}
 for(let b=0;b<256;b++){
   const mask=(b<<24)|0x7fdffe
   assert.equal(gap({...input,mask}),b>=168 && b<=171 ? .875 : 0)
 }
 for(let guard of [{same:false},{accepted:false},{filled:false},{age:6},{regular:false},{ratio:1},{mask:-1},{mask:0x887fdffe}]){
   for(let prev of [0,.5,.75])assert.equal(gap({...input,...guard,prev}),prev)
 }
 let cases=0
 for(let j=0;j<=96;j++){
   let prev=j/128,last=1
   for(let i=0;i<=1024;i++){
     let w=gap({...input,prev,weight:i/1024})
     assert(w>=prev&&w<=last&&w<=.875)
     if(i/1024>=.9375)assert.equal(w,prev)
     last=w;cases++
   }
 }
 // F8 frame 3815. Recover the pre-stabilized candidate from the saved
 // output for each assumed old weight. Reject impossible negative radiance.
 for(let k of [0,.1,1]){
   const enc=x=>x/(1+k*x),dec=x=>x/(1-k*x),h=enc(1.8203125),out=enc(14.875)
   const z=[]
   for(let prev of [0,.25,.5,.75]){
     let raw=(out-prev*h)/(1-prev)
     if(k*raw>=1)continue
     let t=gap({...input,prev})
     z.push(+dec(h+(1-t)*(raw-h)).toFixed(3))
   }
   console.log('3815 sensitivity',k,z)
   assert(z.every(v=>v>1.82&&v<14.875))
 }
 // A real step on the same surface can lag until a new ray arrives.
 // Limit test to a constant candidate and measure that delay explicitly.
 let h=0
 for(let t=1;t<=13;t++){
   const w=gap({...input,mask:t<=12?input.mask:0x887fdffe})
   h=(1-w)+w*h
   if([1,4,8,12,13].includes(t))console.log('step',t,h.toFixed(4))
 }
 assert.equal(h,1)
 // Sweep the start of a lighting step across a 16-frame schedule. Assume
 // 4 fresh frames per tile and a nominal 25% native history coefficient.
 // This models temporal sensitivity, not the full GPU filter.
 for(const event of ['light','motion','surface']){
   const half=[]
   for(let phase=0;phase<16;phase++){
     let value=0
     for(let frame=0;frame<16;frame++){
       const fresh=(frame+phase)%16<4
       const hold=gap({...input,mask:fresh?0x887fdffe:input.mask,
         same:event!=='motion',accepted:event!=='surface'})
       const native=event==='surface'?1:.25*value+.75
       value=native+(value-native)*hold
       if(value>=.5){half.push(frame+1);break}
     }
   }
   assert.equal(half.length,16)
   if(event!=='light')assert(half.every(t=>t===1))
   console.log(event,'frames to 50%',Math.min(...half),Math.max(...half))
 }
 console.log('weight cases',cases)
}
