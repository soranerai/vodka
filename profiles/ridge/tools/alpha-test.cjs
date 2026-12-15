const assert=require('node:assert/strict')
const f=Math.fround
function smooth(old,y,count=1,speed=0,accepted=true,contrast=false){
 if(!accepted||count>4||speed>=1||Math.min(old,y)<=1/1024)return y
 const ratio=Math.min(old,y)/Math.max(old,y)
 const cap=count===0 && y>old && ratio<.125 ? .984375 : contrast ? .8125 : .5
 const sat=x=>Math.min(1,Math.max(0,x))
 const w=cap*sat(contrast?15.75-16*ratio:3.75-4*ratio)*sat(2-2*speed*speed)
 return f(y+w*(old-y))
}
let seed=33404041;function rand(){seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed/4294967296}
let tests=0
for(let i=0;i<100000;i++){
 const a=f(rand()),b=f(rand()),v=smooth(a,b)
 assert(v>=Math.min(a,b)&&v<=Math.max(a,b));assert(Math.abs(v-b)<=.5*Math.abs(b-a)+1e-7)
 for(let p of [[a,b,0,1],[a,b,5],[a,b,16],[a,b,1,1],[a,b,1,0,false],[0,b],[a,0],[a,a],[a,f(a*.95)]]){assert.equal(smooth(...p),p[1]);tests++}
 for(let n of [0,1,4]){
  let z=smooth(a,b,n,rand(),true,true)
  assert(z>=Math.min(a,b)&&z<=Math.max(a,b))
  assert.equal(smooth(a,b,n,0,false,true),b)
 }
}
for(const n of [0,1,4]){
 let p=.1,i=0
 while(p<.9&&i<512){p=smooth(p,1,n,0,true,true);i++}
 assert(p>=.9 && i<=16)
 console.log('sustained bright transition, 90% at',i,'updates for coverage',n)
}
console.log('bypass cases',tests)
// Producer and material must agree on signs and units. A linear ramp is
// invariant under the two opposing offsets at any non-border pixel.
for(const [width,height] of [[1488,832],[1920,1080],[3840,2160]]){
 for(let i=0;i<10000;i++){
  const jx=rand()-.5,jy=rand()-.5,px=f(2*jx/width),py=f(-2*jy/height)
  const x=f(px*width*.5),y=f(-py*height*.5)
  const ramp=(a,b)=>.5+.2*(a-x)-.1*(b-y)
  const ax=Math.abs(px)*.5*width,ay=Math.abs(py)*.5*height
  const row=b=>ramp(0,b)*(1-ax)+ramp(Math.sign(px),b)*ax
  assert(Math.abs(row(0)*(1-ay)+row(-Math.sign(py))*ay-.5)<1e-6)
  const h=rand(),direct=rand(),estimate=rand(),weight=rand()
  const d=Math.min(.5,x*x+y*y),v=h*weight+direct*(1-weight)
  const value=v+(1-weight)*d*(estimate-direct)
  assert(Math.abs(value-(h*weight+(1-weight)*(direct*(1-d)+estimate*d)))<1e-6)
  assert(value>=0&&value<=1)
 }
}
console.log('projection and direct-return cases',30000)
for(let [x,z] of [[.06,.54],[.54,.06],[.095,.045],[.1,.105]]){
 let p=x,t=[]
 for(let i=0;i<10;i++){let q=smooth(p,z);assert(Math.abs(q-z)<=Math.abs(p-z)+1e-7);t.push(+q.toFixed(5));p=q}
 console.log(x,'->',z,t.join(' '));assert(Math.abs(p-z)<1e-6)
}
for(let [x,z] of [[.06,.54],[.095,.045]]){
 let p=x,t=[]
 for(let i=0;i<128;i++){p=smooth(p,i%2?x:z);if(i>=100)t.push(p)}
 console.log('alternating',x,z,'swing',Math.max(...t)-Math.min(...t))
}
