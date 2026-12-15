// Execute the SSA added by phase65.cjs on the CPU, compare with brute-force nine-angle sampling.
const fs=require('node:fs'),path=require('node:path'),assert=require('node:assert/strict')
const ll=fs.readFileSync(path.resolve(__dirname,'../../../target/ridge6/integration/phase65.cache.patched.ll'),'utf8')
const f=Math.fround
const reg={},sat=x=>Math.min(1,Math.max(0,x)),tasks=[]
function val(x){
 if(x==='true')return ()=>1
 if(x.startsWith('%'))return ()=>reg[x]
 let n=x.startsWith('0x')?Buffer.from(x.slice(2),'hex').readDoubleBE():+x
 assert(Number.isFinite(n),x)
 return ()=>n
}
let tex
for(const [,r,expr] of ll.matchAll(/^  (%ph\d+) = (.*)$/gm)){
 let args=expr.replace(/\)$/, '').split(', ').map(s=>s.split(' ').pop())
 const [a,b,c]=expr.startsWith('uitofp')?[]:args.slice(0,3).map(val)
 const binary={
  'add':()=>a()+b(),'and':()=>a()&b(),'or':()=>a()|b(),
  'icmp':expr.includes('ult')?()=>+((a()>>>0)<(b()>>>0)):expr.includes(' eq ')?()=>+(a()===b()):()=>+(a()!==b()),
  'fadd':()=>f(a()+b()),'fmul':()=>f(a()*b()),'fdiv':()=>f(a()/b()),
  'fcmp':expr.includes('olt')?()=>+(a()<b()):expr.includes('oge')?()=>+(a()>=b()):expr.includes('oeq')?()=>+(a()===b()):()=>+(a()>b()),
  'select':()=>a()?b():c(),
  'extractvalue':()=>a()[b()]
 }
 let op
 if(expr.includes('getDimensions'))op=()=>[8,8]
 else if(expr.includes('textureLoad')){
  let u=val(args[3]),v=val(args[4]),k=expr.includes('textureLoad.i32')?1:0
  op=()=>{assert(u()>=0&&u()<8&&v()>=0&&v()<8);return [tex[u()+8*v()][k]]}
 }else if(expr.startsWith('uitofp'))op=val(expr.split(' ')[2])
 else if(expr.includes('@dx.op.unary'))op=expr.includes('i32 6,')?()=>Math.abs(b()):()=>sat(b())
 else if(expr.includes('@dx.op.tertiary')){
   let d=val(args[3]);op=()=>f(b()*c()+d())
 }else op=binary[expr.split(' ')[0]]
 assert(op,expr)
 tasks.push(()=>{reg[r]=op()})
}
const output=[10659,10660,4170,4171].map(id=>ll.match(new RegExp('%'+id+' = fmul fast float (%ph\\d+),'))[1])
function ref(x,y,z,bias,active,orig,factor){
 const X=x>>1,Y=y>>1
 if(!active||X===0||Y===0||X===7||Y===7)return orig
 const center=tex[X+Y*8][1]
 const i=X+Y*8
 const matches=(j,t)=>Math.abs(1-Math.abs(z/tex[j][0]))<t
 const mask=j=>tex[j][1]&255
 if((x&y&1)&&factor===1&&tex[i][0]!==0&&!matches(i,.075)
    &&[i-8,i,i+1,i+8].every(j=>!(tex[j][1]&8192))
    &&matches(i-8,1/64)&&matches(i+8,1/64)&&mask(i-8)===mask(i+8)
    &&(!matches(i+1,.075)||mask(i+1)===mask(i-8)))
   return sat((mask(i-8)/255)**2+bias)
 let sum=0
 for(let j=1;j<=9;j++){
  const c=1.05*Math.cos(j*Math.PI/10),s=1.05*Math.sin(j*Math.PI/10)
  let flags=center,count=0,v=0
  for(let [dx,dy] of [[-c,s],[s,c],[c,-s],[-c,-s]]){
   const [d,b]=tex[((x+dx)>>1)+8*((y+dy)>>1)]
   flags|=b
   if(d!==0&&Math.abs(1-Math.abs(z/d))<.075){
    count++;v+=((b&255)/255)**2
   }
  }
  let m=count?v/count:(flags&8192)?0:((center&255)/255)**2
  sum+=flags&8192?m:sat(m+bias)
 }
 return sum/9
}
let seed=1234567
const next=()=>{seed=(Math.imul(seed,1664525)+1013904223)>>>0;return seed}
let worst=0,checked=0,edges=0
for(let round=0;round<4096;round++){
 tex=Array.from({length:64},()=>[[0,1,1.125,.9375,-1][next()%5],(next()>>>16)&(round%2?65535:255)])
 for(let p=0;p<4;p++){
  let refs=[]
  for(let k=0;k<2;k++){
   // The two emulated lanes are independent. Force different parities,
   // coordinates and visibility to detect accidental cross-lane reuse.
   const mix=round>=2048&&k===1
   let x=mix?(next()>>>28):2*((round>>1)%8)+(p&1)
   let y=mix?(next()>>>28):2*((round>>4)%8)+(p>>1)
   const z=mix?.9375:round%3?1:2,bias=f(((next()>>>20)-2048)/4096),active=+(round%13!==k),orig=mix?.875:.3125
   function set(i,v){reg['%'+(i+k)]=v}
   set(9443,x);set(9433,y);set(10295,x>>1);set(10311,y>>1);set(10471,-z);set(10089,active)
   set(10435,tex[(x>>1)+8*(y>>1)][1]);set(10643,bias);set(10657,orig)
   const factor=round%3===0?.5:1
   set(10076,factor);set(3581,factor)
   refs[k]=ref(x,y,z,bias,active,orig,factor)
   // Independent register set for the other material path.
   const u=15-y,v=x,z2=round%2?1:.9375
   set(194,u);set(190,v);set(3794,u>>1);set(3810,v>>1);set(3978,-z2)
   reg['%'+[3585,3587][k]]=active
   set(3938,tex[(u>>1)+8*(v>>1)][1]);set(4154,-bias);set(4168,.125)
   refs[2+k]=ref(u,v,z2,-bias,active,.125,factor)
   edges+=!active||u<2||v<2||u>=14||v>=14
   edges+=!active||x<2||y<2||x>=14||y>=14
  }
  for(let op of tasks)op()
  for(let k=0;k<4;k++){
    let err=Math.abs(refs[k]-reg[output[k]])
    assert(err<1e-6,[round,p,k,refs[k],reg[output[k]]].join(','))
    worst=Math.max(worst,err);checked++
  }
 }
}
// Force the depth hole and each veto on both lanes of both material paths.
let targeted=0
for(let mode=0;mode<10;mode++){
 tex=Array.from({length:64},()=>[1,255])
 tex[27]=[.5,0]
 if(mode===1)tex[19]=[1,254]
 if(mode===2)tex[35]=[1.02,255]
 if(mode===3)tex[28]=[1,128]
 if(mode===4)tex[28]=[.5,0]
 if(mode===5)tex[27]=[0,0]
 if(mode===6)tex[35]=[-1,255]
 if(mode===7)tex[19]=[1,8192+255]
 if(mode===8)tex[27]=[1,0]
 for(let k=0;k<2;k++){
  for(let id of [9443,9433,194,190])reg['%'+(id+k)]=7
  for(let id of [10295,10311,3794,3810])reg['%'+(id+k)]=3
  for(let id of [10471,3978])reg['%'+(id+k)]=-1
  for(let id of [10435,3938,10643,4154])reg['%'+(id+k)]=0
  for(let id of [10076,3581])reg['%'+(id+k)]=mode===9?.5:1
  reg['%'+(10089+k)]=reg['%'+(3585+2*k)]=1
 }
 for(let op of tasks)op()
 for(let result of output){
  const expected=ref(7,7,1,0,true,0,mode===9?.5:1)
  assert.equal(expected===1,[0,4,6].includes(mode))
  assert(Math.abs(reg[result]-expected)<1e-6,[mode,result,reg[result],expected])
  targeted++
 }
}
console.log({checked,edges,worst,ops:tasks.length,targeted})
