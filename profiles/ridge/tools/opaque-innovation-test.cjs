// CPU contract for the incremental opaque resolve. Inputs are in the
// title's compressed color space. Existing history rejection runs first.
const assert=require('node:assert/strict')
const sat=x=>Math.min(1,Math.max(0,x))
function weights(h,r,mu,sigma,gate={}){
  const {age=7,same=true,regular=true,live=true,filled=false,valid=true}=gate
  if(age!==7||!same||!regular||!live||filled||!valid)return [0,0]
  const den=Math.max(sigma,Math.max(h,r)/32,2**-20)
  const a=Math.abs(h-mu)/den,b=Math.abs(r-mu)/den
  return [.875*sat(2*(b-a)-1)*sat(2*b-2),.125*sat(2*(a-b)-.75)*sat(2*a-1)]
}
function correct(h,r,mu,sigma,old,gate){
 const [hold,recover]=weights(h,r,mu,sigma,gate)
 return old+hold*(h-old)+recover*(r-old)
}
module.exports={correct,weights}
if(require.main===module){
 for(const gate of [{age:6},{same:false},{regular:false},{live:false},{filled:true},{valid:false}]){
   assert.equal(correct(21,1,21,3,9,gate),9)
   assert.equal(correct(1,21,21,3,9,gate),9)
 }
 // Equal support at a real edge. Keep both sides and leave black unchanged.
 for(const [a,b] of [[0,0],[0,1],[1,0],[2,50],[100,1]]){
   assert.deepEqual(weights(a,b,(a+b)/2,Math.abs(a-b)/2),[0,0])
   assert.equal(correct(a,a,a,0,a),a)
 }
 // Coherent illumination change: no hold. An isolated bright or dark
 // sample must instead be pulled toward the matching history.
 for(const [h,r] of [[1,21],[21,1]]){
   assert.deepEqual(weights(h,r,r,2),[0,.125])
   assert.deepEqual(weights(h,r,h,2),[.875,0])
   let old=(h+r)/2
   assert(Math.abs(correct(h,r,r,2,old)-r)<Math.abs(old-r))
 }
 // Frozen native output and incoming history from F8. Vary the assumed
 // compression. Local moments are approximated from traced neighbors.
 const local=[21.8,22,1.5,21.8,1.078125,21.3,20.3,27.3,22.3]
 const avg=a=>a.reduce((s,v)=>s+v,0)/a.length
 for(let k of [0,.1,1]){
   const enc=x=>x/(1+k*x),dec=x=>x/(1-k*x),a=local.map(enc),m=avg(a)
   const z=dec(correct(enc(21.375),enc(local[4]),m,Math.sqrt(avg(a.map(x=>(x-m)**2))),enc(9.28125)))
   assert(z>18&&z<21.375)
   console.log('3614 estimated',k,z.toFixed(3))
 }
 let count=0
 for(let i=0;i<=64;i++)for(let j=0;j<=64;j++)for(let k=0;k<=32;k++){
   let [h,r]=weights(i,j,k*2,4)
   assert(h>=0&&r>=0&&h+r<=.875&&h*r===0)
   count++
 }
 console.log('convex mixes',count)
}
