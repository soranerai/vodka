// CPU sensitivity test of the resolve's confidence, clip and temporal blend.
// Controlled scalar inputs, not an emulation of reprojection or ray tracing.
const assert=require('node:assert/strict')
const sat=x=>Math.min(1,Math.max(0,x))
function extra(d,weight,age,same,regular) {
  if(age!==7||!same||!regular)return 0
  return .75*sat(2-.25*d)*sat(7.75-8*weight)
}
let prev=1
for(let i=0;i<=65536;i++){
  const d=i/4096,v=extra(d,.25,7,true,true)
  assert(v<=prev&&v>=0&&v<=.75)
  prev=v
  if(d>=8)assert.equal(v,0)
  assert.equal(extra(d,.98,7,true,true),0)
  for(const s of [[6,true,true],[7,false,true],[7,true,false]])
    assert.equal(extra(d,.25,...s),0)
}
function run(patched,period,sigma,shift=false){
  let h=1,out=[]
  for(let i=0;i<512;i++){
    const a=2*Math.PI*i/period
    const x=1+.2*Math.sin(a)+.03*Math.sin(5*a)
    const d=Math.abs(x-h)/sigma
    const c=sat(2-d)
    const clip=Math.max(x-sigma,Math.min(x+sigma,h))
    const bounded=clip+c*(h-clip)
    const weight=Math.max(.25,c*(i%4===0?.875:.98))
    const resolved=x+weight*(bounded-x)
    h=resolved+(h-resolved)*(patched?extra(d,weight,7,!shift,true):0)
    if(i>=256)out.push(h)
  }
  return out
}
function delta(a){return Math.sqrt(a.slice(1).reduce((s,v,i)=>s+(v-a[i])**2,0)/(a.length-1))}
for(let p of [4,8,16,32]){
  const changes=[]
  for(let sigma of [.04,.06,.08,.10,.12,.15,.18,.2,.24]){
    assert.deepEqual(run(true,p,sigma,true),run(false,p,sigma,true))
    const a=delta(run(false,p,sigma)),b=delta(run(true,p,sigma))
    changes.push(100*(b/a-1))
  }
  assert(changes.every(Number.isFinite))
  if(p===16)assert(changes.every(x=>x<0))
  if(changes.some(x=>x>0))console.warn('Regression at period',p,'max %',Math.max(...changes))
  console.log('period',p,'change %',changes.map(x=>+x.toFixed(1)).join(' '))
}
// A reprojected edge and a large lighting step must stay on the
// original path, including previously saturated history.
for (let w of [.25,.5,.875,.95,.98]) {
  for(let age=0;age<8;age++){
    assert.equal(extra(0,w,age,false,true),0)
    assert.equal(extra(8,w,age,true,true),0)
    assert.equal(extra(2,w,age,true,false),0)
    if(age<7)assert.equal(extra(1,w,age,true,true),0)
  }
}
console.log('65537 residual levels and guard cases passed')
module.exports=extra
