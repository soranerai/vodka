// node profiles/ridge/compute2/shadow-e8.cjs
// Exact Ridge replacement only. Outputs stay under target/ridge6/integration.
'use strict'
const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process')
const assert=require('node:assert/strict'),crypto=require('node:crypto')
const root=path.resolve(__dirname,'../../..'),id='e8c962358d862e3f'
const out=path.join(root,'target/ridge6/integration',id+'.compute')
const dxc=process.env.DXC||'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
const dxil=process.env.DXIL_ASSEMBLER||path.join(root,'target/ridge-tools/dxil.exe')
const src=path.join(__dirname,id+'.shadow-base.dxil')
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex')
const dump=p=>cp.execFileSync(dxc,['-dumpbin',p],{encoding:'utf8',maxBuffer:8000000}).replaceAll('\r','')
assert.equal(hash(src),'2ea922be050109bebcfa847e97b0fd89feb65761a725f7abb9d65dee28183723')
let ll=dump(src),original=ll
// HLSL lines 2039, 2042, 2045, 2048. A near-parallel displacement
// can give a slightly negative |d|^2 - dot(d,L)^2 after FP32 rounding.
// Bound the repair by 8 FP32 epsilons of |d|^2. Keep ordered comparisons,
// so NaN and genuinely inconsistent inputs are not converted to zero.
const ids=[3757,3773,3789,3805]
for(let n of ids){
 const def=ll.split('\n').find(s=>s.startsWith('  %'+n+' = '))
 assert(def.includes('@dx.op.tertiary.f32(i32 46,')&&def.includes('float %'+(n-1)+')'))
 const old='  %'+(n+1)+' = call float @dx.op.unary.f32(i32 24, float %'+n+')'
 assert.equal(ll.split(old).length,2)
 const sym='%sh'+n
 ll=ll.replace(old,[
   '  '+sym+'lim = fmul float %'+(n-1)+', 0xBEB0000000000000',
   '  '+sym+'near = fcmp oge float %'+n+', '+sym+'lim',
   '  '+sym+'neg = fcmp olt float %'+n+', 0.000000e+00',
   '  '+sym+'fix = and i1 '+sym+'near, '+sym+'neg',
   '  '+sym+'r = select i1 '+sym+'fix, float 0.000000e+00, float %'+n,
   old.replace('float %'+n+')','float '+sym+'r)')
 ].join('\n'))
}
fs.writeFileSync(out+'.ll',ll)
for(const [a,b] of [['.ll','.dxil'],['.dxil','.check']])
 cp.execFileSync(dxil,[out+a,out+b],{env:{...process.env,DXC:dxc},stdio:'inherit'})
const rebuilt=dump(out+'.dxil')
const signature=s=>s.slice(s.indexOf('NumThreads='),s.indexOf('target datalayout'))
assert.equal(signature(rebuilt),signature(original))
const ops=s=>s.match(/call [^\n]*? @dx\.op\.\S+?\(i32 \d+/g)
assert.deepEqual(ops(rebuilt),ops(original))
assert.equal(rebuilt.split('0xBEB0000000000000').length,original.split('0xBEB0000000000000').length+4)
// Removing exactly the four guards must restore all IR, including metadata.
const ir=s=>s.slice(s.indexOf('target datalayout'))
const restored=ir(rebuilt).replace(/^  %sh\d+.*\n/gm,'').replace(/%sh(\d+)r/g,'%$1')
assert(ir(original)===restored,'Unexpected changes outside shadow distance guards')

const f=Math.fround,mad=(a,b,c)=>f(a*b+c)
const eps=-Buffer.from('BEB0000000000000','hex').readDoubleBE()
assert.equal(eps,2**-20)
function guard(r,len2){return r>=f(-eps*len2)&&r<0?0:r}
for(const v of [-Infinity,-1,-2*eps,-0,0,1e-10,1,Infinity,NaN])assert(Object.is(guard(v,1),v))
assert.equal(guard(-eps,1),0)
assert.equal(guard(-eps,0.5),-eps)
assert.equal(guard(-eps,NaN),-eps)
let negative=0,after=0
for(let i=0;i<10000;i++){
 const v=[100+i,52+i%13,33],norm=Math.hypot(...v)
 const [a,b,c]=v.map(x=>f(x/norm)),[x,y,z]=[a,b,c].map(x=>f(x*.1))
 const d=mad(-z,c,mad(-x,a,f(-y*b)))
 const len2=mad(z,z,mad(x,x,f(y*y))),r=mad(-d,d,len2)
 negative+=r<0
 after+=Number.isNaN(Math.sqrt(guard(r,len2)))
}
assert(negative>0)
assert.equal(after,0)
console.log({negative,after,path:out+'.dxil',sha256:hash(out+'.dxil')})
