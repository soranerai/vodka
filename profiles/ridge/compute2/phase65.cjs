// Run node profiles/ridge/compute2/phase65.cjs <exact translated 65de DXIL>
// Output stays in target/ridge6/integration. No changes to the game or cache.
'use strict'
const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process'),crypto=require('node:crypto'),assert=require('node:assert/strict')
const dir=path.resolve(__dirname,'../../../target/ridge6/integration')
const dxc=process.env.DXC||'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
const dxil=process.env.DXIL_ASSEMBLER||path.resolve(dir,'../../ridge-tools/dxil.exe')
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex')
const src=process.argv[2]||path.join(__dirname,'65de113e23fa4fdd.phase-base.dxil')
assert.equal(hash(src),'cb17b7ded64f177c41d50b56fb64b2c6c1d2318fbb186408ea25d7f92084c955')
const dump=p=>cp.execFileSync(dxc,['-dumpbin',p],{encoding:'utf8',maxBuffer:8000000}).replaceAll('\r','')
let ll=dump(src)
const orig=ll
assert(ll.includes('%10659 = fmul fast float %10657, %10076'))
assert(ll.includes('%10660 = fmul fast float %10658, %10077'))
// Material flags & 0x490 select between the two independent half-res
// reconstruction blocks in this exact translation. Neither result dominates
// the other. Keep each block's original predicate, radiance and depth.
let total=0
function patch({depth,mask,X,Y,hx,hy,gate,active,center,bias,original,output,factor}){
const ops=[],cse=new Map()
function emit(expr){
 if(cse.has(expr))return cse.get(expr)
 const name='%ph'+(total+ops.length)
 ops.push('  '+name+' = '+expr)
 cse.set(expr,name)
 return name
}
const bin=(op,a,b)=>emit(op+' '+a+', '+b)
const add=(a,b)=>bin('fadd fast float',a,b),mul=(a,b)=>bin('fmul fast float',a,b)
const sel=(cond,a,b,type='float')=>a===b?a:emit('select i1 '+cond+', '+type+' '+a+', '+type+' '+b)
const bit=(a,b)=>bin('and i32',a,b)
const one='1.000000e+00',zero='0.000000e+00'
const fetch=(handle,x,y,type)=>{
 let v=emit('call %dx.types.ResRet.'+type+' @dx.op.textureLoad.'+type+'(i32 66, %dx.types.Handle '+handle+', i32 0, i32 '+x+', i32 '+y+', i32 undef, i32 undef, i32 undef, i32 undef)')
 return emit('extractvalue %dx.types.ResRet.'+type+' '+v+', 0')
}
const dims=emit('call %dx.types.Dimensions @dx.op.getDimensions(i32 72, %dx.types.Handle %'+depth+', i32 0)')
const max=[0,1].map(i=>bin('add i32',emit('extractvalue %dx.types.Dimensions '+dims+', '+i),-1))
// C center, U up, S parity side, T upper-left or down.
// The two groups of four angles have the same tap multisets within
// each pixel parity. The vertical angle has weight one. Verify this
// independently against direct trigonometric projection.
const patterns=[['TUUC','TSUC','UUCC'],['UUUC','UUCC','UUCS'],['SCCC','SSCC','UUCT'],['CCCC','CCCC','UUST']]
for(let p=0;p<4;p++){
 const x=64+(p&1),y=64+(p>>1)
 const names=new Map([['0,0','C'],['0,-1','U'],[p&1?'1,0':'-1,0','S'],[p&2?'0,1':'-1,-1','T']])
 const raw=[]
 for(let a=1;a<=9;a++){
  let c=1.05*Math.cos(a*Math.PI/10),s=1.05*Math.sin(a*Math.PI/10)
  raw.push([[-c,s],[s,c],[c,-s],[-c,-s]].map(([u,v])=>names.get([((x+u)>>1)-32,((y+v)>>1)-32].join(','))).sort().join(''))
 }
 assert.deepEqual(raw.sort(),[0,0,0,0,1,1,1,1,2].map(j=>patterns[p][j].split('').sort().join('')).sort())
}
function lane(k){
 const r=i=>'%'+(i+k)
 const x=r(hx),y=r(hy)
 const oddX=bin('icmp ne i32',bit(r(X),1),0),oddY=bin('icmp ne i32',bit(r(Y),1),0)
 const xm=bin('add i32',x,-1),ym=bin('add i32',y,-1)
 const xp=bin('add i32',x,1),yp=bin('add i32',y,1)
 // Keep guest output on the outermost half-resolution texels.
 let safe='%'+active[k]
 for(let [i,a] of [x,y].entries())safe=bin('and i1',safe,bin('icmp ult i32',bin('add i32',a,-1),bin('add i32',max[i],-1)))
 function tap(u,v,m){
  u=sel(safe,u,'0','i32');v=sel(safe,v,'0','i32')
  let z=fetch('%'+depth,u,v,'f32')
  m=m||fetch('%'+mask,u,v,'i32')
  let d=emit('call float @dx.op.unary.f32(i32 6, float '+z+')')
  let inv=bin('fdiv float',one,d)
  let delta=emit('call float @dx.op.tertiary.f32(i32 46, float '+r(gate)+', float '+inv+', float '+one+')')
  let err=emit('call float @dx.op.unary.f32(i32 6, float '+delta+')')
  let ok=bin('fcmp olt float',err,'0x3FB3333340000000')
  let q=mul(emit('uitofp i32 '+bit(m,255)+' to float'),'0x3F70101020000000')
  q=mul(q,q)
  return [sel(ok,q,zero),sel(ok,one,zero),bit(m,8192),q,err,d,m,ok]
 }
 const taps={C:tap(x,y,r(center)),U:tap(x,ym),S:tap(sel(oddX,xp,xm,'i32'),y),T:tap(sel(oddY,x,xm,'i32'),sel(oddY,yp,ym,'i32'))}
 const means=[0,1,2].map(group=>{
  function collect(j){
   const type=j===2?'i32':'float'
   return [0,1,2,3].map(i=>{
    let [a,b,c,d]=patterns.map(row=>taps[row[group][i]][j])
    return sel(oddY,sel(oddX,d,c,type),sel(oddX,b,a,type),type)
   }).reduce(j===2?(a,b)=>bin('or i32',a,b):add)
  }
  let sum=collect(0),count=collect(1)
  let flag=bin('icmp ne i32',bin('or i32',collect(2),taps.C[2]),0)
  let valid=bin('fcmp ogt float',count,zero)
  let q=sel(valid,bin('fdiv float',sum,sel(valid,count,one)),sel(flag,zero,taps.C[3]))
  let corrected=emit('call float @dx.op.unary.f32(i32 7, float '+add(q,r(bias))+')')
  return sel(flag,q,corrected)
 })
 let mean=bin('fdiv float',add(mul(add(means[0],means[1]),'4.000000e+00'),means[2]),'9.000000e+00')
 // Odd/odd has eight CCCC angles. When C fails the depth test, those
 // angles fall back to the rejected surface. Only trust UUST if opposite
 // neighbours bracket the receiver, agree exactly, and S cannot veto.
 const {C,U,S,T}=taps
 const eq=(a,b)=>bin('icmp eq i32',a,b)
 const same=(a,b)=>eq(bit(a[6],255),bit(b[6],255))
 const near=a=>bin('fcmp olt float',a[4],'1.562500e-02')
 const flags=[C,U,S,T].map(a=>a[2]).reduce((a,b)=>bin('or i32',a,b))
 const repair=[oddX,oddY,eq(flags,0),bin('fcmp ogt float',C[5],zero),
  bin('fcmp oge float',C[4],'0x3FB3333340000000'),near(U),near(T),
  same(U,T),sel(S[7],same(U,S),'true','i1'),bin('fcmp oeq float',r(factor),one)
 ].reduce((a,b)=>bin('and i1',a,b))
 return sel(safe,sel(repair,means[2],mean),r(original))
}
const lo=lane(0),hi=lane(1)
for(let i=0;i<2;i++){
 const before='  %'+(output+i)+' = fmul fast float %'+(original+i)+', %'+(factor+i)+'\n'
 assert(ll.includes(before))
 const after=before.replace('%'+(original+i),[lo,hi][i])
 ll=ll.replace(before,(i?'':ops.join('\n')+'\n')+after)
}
total+=ops.length
}
assert(ll.includes('%3978 = fsub float -0.000000e+00, %3976'))
assert(ll.includes('%10471 = fsub float -0.000000e+00, %10469'))
assert(!ll.includes('%dx.types.Dimensions'))
ll=ll.replace('%dx.types.Handle = type','%dx.types.Dimensions = type { i32, i32, i32, i32 }\n%dx.types.Handle = type')
 .replace('declare %dx.types.ResRet.f32 @dx.op.textureLoad.f32','declare %dx.types.Dimensions @dx.op.getDimensions(i32, %dx.types.Handle, i32) #1\n\ndeclare %dx.types.ResRet.f32 @dx.op.textureLoad.f32')

patch({depth:3894,mask:3915,X:194,Y:190,hx:3794,hy:3810,gate:3978,active:[3585,3587],center:3938,bias:4154,original:4168,output:4170,factor:3581})
patch({depth:10391,mask:10412,X:9443,Y:9433,hx:10295,hy:10311,gate:10471,active:[10089,10090],center:10435,bias:10643,original:10657,output:10659,factor:10076})
const base=path.join(dir,'phase65.cache')
fs.writeFileSync(base+'.patched.ll',ll)
for(let [a,b] of [['.patched.ll','.dxil'],['.dxil','.check']])cp.execFileSync(dxil,[base+a,base+b],{env:{...process.env,DXC:dxc},stdio:'inherit'})
const out=dump(base+'.dxil')
assert.equal(out.match(/call %dx.types.Dimensions @dx.op.getDimensions/g).length,2)
for(let marker of ['NumThreads=','WaveSize=','Resource Bindings:']){
 let part=s=>s.slice(s.indexOf(marker),s.indexOf('target datalayout'))
 assert.equal(part(out),part(orig))
}
console.log(total,hash(base+'.dxil'))
