// Regenerate inside the Ridge build tree, using the exact native DXIL from F8.
// node profiles/ridge/compute2/bent-rebuild.cjs [path-to-original.dxil]
'use strict'
const fs=require('node:fs'),path=require('node:path'),cp=require('node:child_process'),assert=require('node:assert/strict')
const root=path.resolve(__dirname,'../../..'),dir=path.join(root,'target/ridge6/integration')
const dxc=process.env.DXC||'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
const dxil=path.join(root,'target/ridge-tools/dxil.exe')
const src=process.argv[2]?path.resolve(process.argv[2]):path.join(__dirname,'117143a278e9a631.bent-base.dxil')
const sha=p=>require('node:crypto').createHash('sha256').update(fs.readFileSync(p)).digest('hex')
assert.equal(sha(src),'b2e3f5009ac5de6881dad781f18921779945dc84a8d493ef66af4e8d610f89e8')
process.chdir(dir)
const dump=p=>cp.execFileSync(dxc,['-dumpbin',p],{encoding:'utf8'}).replaceAll('\r','')
let ll=dump(src)
function edit(a,b){assert.equal(ll.split(a).length,2,a);ll=ll.replace(a,b)}
// Keep handedness, stochastic phase, camera, skip path and checkerboard reconstruction.
// Rotate both random bytes without carry. The first pair uses the original half-Z.
// On the second pair, sample the four inner taps on offset 2x2 depth grids.
edit('  %284 = and i32 %181, 255',`  br label %bentLoop
bentLoop:
  %iter = phi i32 [ 0, %124 ], [ %nextIter, %bentEnd ]
  %sx = phi float [ 0.000000e+00, %124 ], [ %nextX, %bentEnd ]
  %sy = phi float [ 0.000000e+00, %124 ], [ %nextY, %bentEnd ]
  %sz = phi float [ 0.000000e+00, %124 ], [ %nextZ, %bentEnd ]
  %odd = and i32 %iter, 1
  %half = shl i32 %odd, 7
  %late = icmp uge i32 %iter, 2
  %quarter = select i1 %late, i32 64, i32 0
  %delta = or i32 %half, %quarter
  %angle = add i32 %181, %delta
  %radius = add i32 %257, %delta
  %byte = and i32 %radius, 255
  %radiusF = uitofp i32 %byte to float
  %oddY = icmp eq i32 %odd, 1
  %284 = and i32 %angle, 255`)
edit('  %286 = fadd fast float 5.000000e-01, %258','  %286 = fadd fast float 5.000000e-01, %radiusF')
for(const n of [453,579,787,842]){
 const lines=ll.split('\n'),l=lines.find(s=>s.startsWith('  %'+n+' = call %dx.types.ResRet.f32 @dx.op.sampleLevel.f32'))
 assert(l)
 const [,x,y]=l.match(/Handle %452, float %(\d+), float %(\d+)/)
 const end=lines[lines.indexOf(l)+1]
 assert(end.startsWith('  %'+(n+1)+' = extractvalue '))
 const prefix='tap'+n,body=['  br i1 %late, label %'+prefix+'Fine, label %'+prefix+'Coarse',prefix+'Coarse:',l,
 '  %'+prefix+'Old = extractvalue %dx.types.ResRet.f32 %'+n+', 0','  br label %'+prefix+'Join',prefix+'Fine:']
 let nonce=0
 function emit(rhs){let key='%'+prefix+'v'+(++nonce);body.push('  '+key+' = '+rhs);return key}
 const op=(a,b,c)=>emit(a+' '+b+', '+c)
 const unary=(k,v)=>emit('call float @dx.op.unary.f32(i32 '+k+', float '+v+')')
 const binary=(k,a,b)=>emit('call float @dx.op.binary.f32(i32 '+k+', float '+a+', float '+b+')')
 // A gather at the block centre gives exactly four texels. Round(u*W/2)*2
 // centres odd-origin blocks. Floor(u*W/2)*2+1 centres even-origin blocks.
 function center(uv,size,inv,alt){
   let h=op('fmul float',op('fmul float','%'+uv,'%'+size),'5.000000e-01')
   let odd=unary(26,h)
   if(alt){let even=op('fadd float',unary(27,h),'5.000000e-01');odd=emit('select i1 %oddY, float '+odd+', float '+even)}
   let p=op('fmul float',op('fadd float',odd,odd),'%'+inv)
   return binary(36,binary(35,p,'%'+inv),op('fsub float','1.000000e+00','%'+inv))
 }
 const a=center(x,48,23,false),b=center(y,49,24,true)
 const g=emit('call %dx.types.ResRet.f32 @dx.op.textureGather.f32(i32 73, %dx.types.Handle %67, %dx.types.Handle %452, float '+a+', float '+b+', float undef, float undef, i32 0, i32 0, i32 0)')
 const d=[0,1,2,3].map(k=>unary(6,emit('extractvalue %dx.types.ResRet.f32 '+g+', '+k)))
 const z=binary(36,binary(36,d[0],d[1]),binary(36,d[2],d[3]))
 body.push('  br label %'+prefix+'Join',prefix+'Join:','  %'+(n+1)+' = phi float [ %'+prefix+'Old, %'+prefix+'Coarse ], [ '+z+', %'+prefix+'Fine ]')
 edit(l+'\n'+end,body.join('\n'))
}
edit('  %1148 = bitcast float %1147 to i32\n  br label %1150',`  %1148 = bitcast float %1147 to i32
  br label %bentEnd
bentEnd:
  %nextX = fadd float %sx, %1143
  %nextY = fadd float %sy, %1139
  %nextZ = fadd float %sz, %1147
  %nextIter = add i32 %iter, 1
  %again = icmp ult i32 %nextIter, 4
  br i1 %again, label %bentLoop, label %bentExit
bentExit:
  %meanX = fmul float %nextX, 2.500000e-01
  %meanY = fmul float %nextY, 2.500000e-01
  %meanZ = fmul float %nextZ, 2.500000e-01
  %wordX = bitcast float %meanX to i32
  %wordY = bitcast float %meanY to i32
  %wordZ = bitcast float %meanZ to i32
  br label %1150`)
for(const [v,k] of [[1140,'Y'],[1144,'X'],[1148,'Z']])edit('[ %'+v+', %124 ]','[ %word'+k+', %bentExit ]')
fs.writeFileSync('bent10.ll',ll)
for(let [a,b] of [['ll','dxil'],['dxil','check']])cp.execFileSync(dxil,['bent10.'+a,'bent10.'+b],{env:{...process.env,DXC:dxc},stdio:'inherit'})
const result=dump('bent10.dxil')
for(const [k,n] of [['sampleLevel.f32',8],['textureGather.f32',5],['textureStore.f32',3]])assert.equal(result.split('@dx.op.'+k+'(').length-2,n)
console.log(sha('bent10.dxil'))
