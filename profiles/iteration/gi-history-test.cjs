const fs=require('node:fs'),assert=require('node:assert/strict')
const text=fs.readFileSync(__dirname+'/34fb51b8a0312e82.compute.hlsl','utf8')
for(let token of ['int3 gap = abs(delta);','mad(float3(gap), saturate(1.0f - blendFactor), 0.5f)','max(advance, int3(gap > 1))','p + select(delta < 0, -advance, advance)'])assert(text.includes(token))
const f=Math.fround
function step(c,p,n){
 const b=f(1-f(1/n)),g=Math.abs(c-p)
 if(!b)return c
 const a=Math.max(Number(g>1),Math.trunc(f(g*f(1-b)+.5)))
 return p+(c<p?-a:a)
}
let checks=0,maxErr=0,maxSteps=0,stuck=0
for(let m of [63,31,31])for(let n=1;n<=16;n++)for(let p=0;p<=m;p++)for(let c=0;c<=m;c++){
 const q=step(c,p,n)
 assert.equal(q,m-step(m-c,m-p,n))
 assert(q<=Math.max(c,p)&&q>=Math.min(c,p))
 if(c===p||n===1)assert.equal(q,c)
 if(Math.abs(c-p)>1)assert(Math.abs(q-c)<Math.abs(p-c))
 let x=p,i=0
 while(x!==step(c,x,n)&&i++<=64)x=step(c,x,n)
 assert(Math.abs(c-x)<=(n>2?1:0))
 maxErr=Math.max(maxErr,Math.abs(c-x));maxSteps=Math.max(maxSteps,i)
 if(n>2&&Math.abs(c-p)===1){assert.equal(step(p,step(c,p,n),n),p);assert.equal(q,p);stuck++}
 checks++
}
for(let s=0;s<65536;s++){
 let a=[s&63,(s>>>6)&31,s>>>11].map(c=>step(c,c,15))
 assert.equal(a[0]|a[1]<<6|a[2]<<11,s)
}
console.log({checks,maxErr,maxSteps,adjacentStable:stuck,packedStable:65536})


// Matrix jitter is in NDC. Exercise the FP32 phase inversion including wraps.
const frac=x=>x-Math.floor(x)
const stride=[f(-0.24512233375),f(-0.430159709)]
const sample=n=>stride.map(t=>f(frac(f(f(n*t)+.5))-.5))
function shift(j){
 const phase=Math.round(frac(f(j[0]*4))/f(1+4*stride[0]))
 if(!(phase>=1&&phase<=50&&j.every((v,i)=>Math.abs(sample(phase)[i]-v)<1e-4)))return null
 return sample(phase-1).map((v,i)=>f(j[i]-v))
}
assert.equal(shift([0,0]),null)
assert.equal(shift([.25,.25]),null)
for(let n=1;n<=50;n++){
 const j=sample(n),old=sample(n-1)
 const d=shift(j)
 assert(d&&d.every((v,i)=>Math.abs(j[i]-v-old[i])<1e-6))
 assert.equal(shift([j[0],j[1]+.001]),null)
}
// GatherRed order is bottom-left, bottom-right, top-right, top-left.
function support(a,x,y){return a[0]*(1-x)*y+a[1]*x*y+a[2]*x*(1-y)+a[3]*(1-x)*(1-y)}
for(let i=0;i<16;i++){
 const a=Array.from({length:4},(_,j)=>(i>>j)&1)
 for(let x of [0,.25,.5,.75,1])for(let y of [0,.25,.5,.75,1]){
   const top=a[3]+x*(a[2]-a[3]),bottom=a[0]+x*(a[1]-a[0])
   assert.equal(support(a,x,y),top+y*(bottom-top))
 }
}
console.log({phases:50,footprints:400})
