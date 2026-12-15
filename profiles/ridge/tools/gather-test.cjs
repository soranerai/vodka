// Final Gather isolation: fixed geometry and atlas, vary only blue noise Z.
const f=Math.fround,assert=require('node:assert/strict')
function hash(h){
 for(let c of [1013904223,1289706101,1640531513]){
 h=(Math.imul(h&16777215,12616645)+c)>>>0
 h=(c===1640531513?h&16777215:h)^(h>>>12)}
 return h/16777216}
function pick(z,w){
 let b=new Uint32Array(new Float32Array([(z+.5)/256]).buffer)[0],sum=0,idx=-1,k=[]
 for(let i=0;i<w.length;i++){
 let u=hash(1000+i+b);sum=f(sum+w[i])
 if(u<f(w[i]/sum))idx=i
 k.push([i,u?f(32*w[i]/-Math.log2(u)):0])}
 assert(idx>=0)
 return [idx,k.sort((a,b)=>b[1]-a[1]).slice(0,4).map(t=>t[0])]}
function stable(w,c,z=0){
let b=new Uint32Array(new Float32Array([(z+.5)/256]).buffer)[0],pairs=[[0,-1],[0,-1],[0,-1],[0,-1]]
for(let i=0;i<w.length;i++){
let a=f(w[i]),slot=0
for(let j=1;j<3;j++)if(pairs[j][0]<pairs[slot][0])slot=j
let tail=[a,i]
if(a>pairs[slot][0]){tail=pairs[slot];pairs[slot]=[a,i]}
if(tail[0]>0){let s=f(pairs[3][0]+tail[0])
pairs[3]=[s,(pairs[3][1]<0||f(hash(1000+i+b)*s)<tail[0])?tail[1]:pairs[3][1]]}}
pairs=pairs.filter(t=>t[1]>=0)
function avg(comp){let sum=0,x=0
for(let [a,i] of pairs){sum+=a;x+=a*comp(c[i])}return x/sum}
let s=avg(x=>x>1?Math.sqrt(x):x)
return [avg(x=>x),s>1?s*s:s]}
function simulate(w,c,z){
let [id,ids]=pick(z,w),x=stable(w,c,z)
let a=ids.reduce((s,j)=>s+w[j]*Math.sqrt(c[j]),0)/ids.reduce((s,j)=>s+w[j],0)
return [c[id],a*a,...x]}
for(let [w,c] of [[[1,.25],[2,14]],[[1,.25,.5,.75,.625,.375],[2,14,2,2,2,2]]]){
let results=Array.from({length:256},(_,z)=>simulate(w,c,z))
console.log('fixed',w.length,results[0].map((_,k)=>{let l=results.map(a=>a[k]);return [Math.min(...l),Math.max(...l)]}))
if(w.length===2)assert(results.every(t=>Math.abs(t[2]-4.4)<1e-6))
if(w.length>4)assert(results.some(t=>t[2]>2))
if(w.length<5) assert(results.every(t=>t[2]===results[0][2]&&t[3]===results[0][3]))
}
const test=(name,fn)=>{
let err=[0,0],step=[0,0],last,avg=[0,0,0],worst=[0,0]
for(let i=0;i<512;i++){
let [w,c]=fn(i),t=simulate(w,c,i%256),ref=c.reduce((a,x,j)=>a+x*w[j],0)/w.reduce((a,b)=>a+b)
let row=[t[0],t[2],ref]
for(let j of [0,1]){err[j]+=Math.abs(row[j]-ref);worst[j]=Math.max(worst[j],Math.abs(row[j]-ref));if(last)step[j]+=Math.abs(row[j]-last[j])}
row.forEach((v,j)=>avg[j]+=v/512)
last=row}
if(name==='pan'||name==='geometry edge')assert(worst[1]<1e-5)
if(name==='multi'||name==='rare bright')assert(step[1]<step[0])
console.log(name,'error',err.map(x=>x/512),'step',step.map(x=>x/511),'means',avg,'maxerr',worst)}
test('pan',i=>{let u=i/511;return [[1-u+.0001,u+.0001],[2,14]]})
test('geometry edge',i=>[i<256?[1,1e-10]:[1e-10,1],[2,14]])
test('multi',i=>{let u=i/511;return [Array.from({length:6},(_,j)=>Math.exp(-2*(j-2-u)**2)),[2,14,2,2,14,2]]})
test('rare bright',i=>[[1,.25,.5,.75,.625,.375],[2,14,2,2,2,2]])
for(let x of [1,2,16,128]){assert.equal(stable([.25,1,.2,.3,.1],Array(5).fill(x))[0],x)}

for(let n=1;n<=4;n++){
 const w=[1,.5,.75,.125].slice(0,n),c=[2,10,6,30].slice(0,n)
 const ref=w.reduce((s,v,i)=>s+v*c[i],0)/w.reduce((a,b)=>a+b)
 for(let z=0;z<256;z++)assert(Math.abs(stable(w,c,z)[0]-ref)<1e-6)
}
assert.equal(stable([0,0,.25,0],[1,1,16,1])[0],16)
