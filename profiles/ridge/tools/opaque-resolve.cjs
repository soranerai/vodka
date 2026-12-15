// Run from vodka-source with the SDK and target/ridge-tools/dxil.exe.
// Rebuild the three opaque resolve paths from their pinned pre-change blobs.
// The title supplies sparse radiance. Keep the existing missing-sample policy.
// Limit innovations only after native history selection, clipping and mixing.
const original={"cbv6":"11555f1cb0795c43d1ac1a7ea5c047137142987b","base":"01a651f707142127301eea1a17bcf77771b0e3c4","compact":"bd4e7419b4f1215d9c3a5085fdc36ac7eed0fb66"};
const hashes={
 base:'c630090c43cc0b401115023e01094ccdfe96d6ac5c4dad340d1c9d2d32a1d8e0',
 compact:'b71106ee579395a7d8a1cdba903c4a176dfc81db0fe4e93a1056c05042cc2da4',
 cbv6:'af058c1184c4e9d8e15bfb2bbad62fddf235cc7e41e1cdf0c644e4f6bcbff4ca'
}
const fs=require('fs'),cp=require('child_process'),assert=require('assert/strict')
const t='target/ridge-tools/opaque',dxc=process.env.DXC||'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
process.env.DXC=dxc
const dx='target/ridge-tools/dxil.exe',id='71883e40620a567a'
const staged=[]
function signature(blob,tag){
 const read=i=>blob.readUInt32LE(i)
 for(let i=0;i<read(28);i++){
  const off=read(32+4*i)
  if(blob.toString('ascii',off,off+4)===tag)return blob.subarray(off+8,off+8+read(off+4))
 }
 throw Error('Missing DXIL part '+tag)
}
for(let [name,input,x,y,u,v,age,c] of [
 ['base','compute2/'+id+'.base',95,97,2254,2256,2558,2607],
 ['compact','compute2/'+id,94,96,2242,2244,2542,2591],
 ['cbv6','cbv6/'+id,88,90,2224,2226,2519,2567]]){
 let src='profiles/ridge/'+input+'.dxil',f=t+'-'+name
 let blob=cp.execFileSync('git',['cat-file','blob',original[name]])
 assert.equal(require('crypto').createHash('sha256').update(blob).digest('hex'),hashes[name])
 fs.writeFileSync(f+'.before.dxil',blob)
 let ir=cp.execFileSync(dxc,['-dumpbin',f+'.before.dxil'],{encoding:'utf8'}).replaceAll('\r','')
 for(let pattern of ['%'+(age-1)+' = icmp eq i32 0, ','i32 %'+x+', i32 %'+y+', i32 undef, float','i32 %'+u+', i32 %'+v+', i32 undef','%'+age+' = call i32 @dx.op.tertiary.i32(i32 52, i32 3, i32 10,','%'+c+' = call float @dx.op.unary.f32(i32 7, float %'+(c-1)+')'])assert(ir.includes(pattern),pattern)
 // %c-1 is 2 minus the standardized residual, before saturate.
 // Fade the added history from 75% to zero between 4 and 8 deviations.
 // Avoid recursively slowing pixels where the title already uses ~98% history.
 const history={base:2515,compact:2499,cbv6:2480}[name],first=c+66
 const patch=[
 '%stable.x = icmp eq i32 %'+x+', %'+u,
 '%stable.y = icmp eq i32 %'+y+', %'+v,
 '%stable.xy = and i1 %stable.x, %stable.y',
 '%stable.mature = icmp eq i32 %'+age+', 7',

 '%stable.use = and i1 %stable.mature, %'+(age-1),
 '%stable.ramp = call float @dx.op.tertiary.f32(i32 46, float 2.500000e-01, float %'+(c-1)+', float 1.500000e+00)',
 '%stable.ok = call float @dx.op.unary.f32(i32 7, float %stable.ramp)',
 '%stable.limit = call float @dx.op.tertiary.f32(i32 46, float -8.000000e+00, float %'+(c+3)+', float 7.750000e+00)',
 '%stable.room = call float @dx.op.unary.f32(i32 7, float %stable.limit)',
 '%stable.mix = fmul fast float %stable.room, %stable.ok',
 '%stable.extra = fmul fast float %stable.mix, 7.500000e-01',
 '%stable.mid = bitcast i32 %'+(history+1)+' to float']
 assert(ir.includes('%'+history+' = phi float') && ir.includes('%'+(history+1)+' = phi i32'))
 assert(ir.includes('%'+(c+3)+' = call float @dx.op.binary.f32(i32 35, float 2.500000e-01'))
 // Compare the traced sample and reprojected history against the title's
 // weighted neighborhood in the resolve's compressed luminance space.
 // Reuse local moments. Never fetch across another surface or synthesize RGB.
 const [mu,sigma,valid,filled]={base:[1281,1341,1319,1349],compact:[1273,1332,1310,1340],cbv6:[1265,1324,1302,1332]}[name]
 const raw=first-2
 assert(ir.includes('%'+(c-8)+' = or i1') && ir.includes('%'+valid+' = fcmp olt float'))
 assert(ir.includes('%'+filled+' = and i1 %'+valid+',') && ir.includes('%'+raw+' = bitcast i32'))
 const emit=(key,expr)=>patch.push('%rob.'+key+' = '+expr)
 const sat=(key,z)=>emit(key,'call float @dx.op.unary.f32(i32 7, float %rob.'+z+')')
 const ramp=(key,z,bias)=>{
   emit(key+'0','call float @dx.op.tertiary.f32(i32 46, float 2.000000e+00, float %rob.'+z+', float '+bias+')')
   sat(key,key+'0')
 }
 emit('live','and i1 %stable.use, %'+(c-8))
 emit('sample','select i1 %'+filled+', i1 false, i1 %rob.live')
 emit('ok','and i1 %rob.sample, %'+valid)
 emit('scale','call float @dx.op.binary.f32(i32 35, float %'+history+', float %'+raw+')')
 emit('floor','fmul fast float %rob.scale, 3.125000e-02')
 emit('dev','call float @dx.op.binary.f32(i32 35, float %rob.floor, float %'+sigma+')')
 emit('den','call float @dx.op.binary.f32(i32 35, float %rob.dev, float 0x3EB0000000000000)')
 emit('inv','fdiv float 1.000000e+00, %rob.den')
 for(let [key,id] of [['h',history],['r',raw]]){
   emit(key+'d','fsub fast float %'+id+', %'+mu)
   emit(key+'abs','call float @dx.op.unary.f32(i32 6, float %rob.'+key+'d)')
   emit(key,'fmul fast float %rob.'+key+'abs, %rob.inv')
 }
 emit('diff','fsub fast float %rob.r, %rob.h')
 emit('rev','fsub fast float %rob.h, %rob.r')
 ramp('outlier','diff','-1.000000e+00')
 ramp('far','r','-2.000000e+00')
 ramp('better','rev','-7.500000e-01')
 ramp('stale','h','-1.000000e+00')
 emit('reject','fmul fast float %rob.outlier, %rob.far')
 emit('recover','fmul fast float %rob.better, %rob.stale')
 emit('hold','fmul fast float %rob.reject, 8.750000e-01')
 emit('gain','fmul fast float %rob.recover, 1.250000e-01')

 // The title has already selected a material-compatible history texel.
 // Measure its position against the continuous projection at virtual hit
 // distance before rounding. Do not apply a second camera transform.
 const [px,res,limit,depthJoin]={
   base:[2067,2381,2307,2520],compact:[2055,2366,2293,2504],cbv6:[2040,2347,2274,2485]
 }[name]
 const marker=ir.split('\n').find(l=>l.startsWith('  %'+depthJoin+' = phi i32 '))
 const labels=Array.from(marker.matchAll(/, %(\d+) \]/g),m=>m[1])
 assert.equal(labels.length,3)
 const depth=ir.split('\n').find(l=>l.startsWith('  %'+res+' = call float @dx.op.binary.f32(i32 36,'))
 assert(depth&&ir.includes('%'+limit+' = fmul fast float 0x3FC3333340000000'))
 ir=ir.replace(depth,depth+'\n  %mv.tight = fmul fast float %'+limit+', 2.500000e-01\n  %mv.close = fcmp olt float %'+res+', %mv.tight')
 ir=ir.replace(marker,marker+'\n  %mv.depth = phi i1 [ false, %'+labels[0]+' ], [ false, %'+labels[1]+' ], [ %mv.close, %'+labels[2]+' ]')
 const op=(key,s)=>patch.push('%mv.'+key+' = '+s)
 for(const [axis,coord,selected,proj] of [['x',x,u,px],['y',y,v,px+1]]){
   assert(ir.includes('%'+proj+' = call float @dx.op.tertiary.f32(i32 46,'))
   op(axis+'p','sitofp i32 %'+selected+' to float')
   op(axis+'d','fsub float %mv.'+axis+'p, %'+proj)
   op(axis+'e','call float @dx.op.unary.f32(i32 6, float %mv.'+axis+'d)')
   op(axis+'i','sub i32 %'+selected+', %'+coord)
   op(axis+'f','sitofp i32 %mv.'+axis+'i to float')
   op(axis+'s','call float @dx.op.unary.f32(i32 6, float %mv.'+axis+'f)')
 }
 op('e','call float @dx.op.binary.f32(i32 35, float %mv.xe, float %mv.ye)')
 op('s','call float @dx.op.binary.f32(i32 35, float %mv.xs, float %mv.ys)')
 op('error','call float @dx.op.tertiary.f32(i32 46, float -1.250000e+00, float %mv.e, float 1.500000e+00)')
 op('speed','call float @dx.op.tertiary.f32(i32 46, float -2.500000e-01, float %mv.s, float 1.750000e+00)')
 op('a','call float @dx.op.unary.f32(i32 7, float %mv.error)')
 op('b','call float @dx.op.unary.f32(i32 7, float %mv.speed)')
 op('front','fcmp ogt float %'+(px-17)+', 0.000000e+00')
 op('bounds','and i1 %mv.front, %'+(px+28))
 op('geom','and i1 %mv.depth, %mv.bounds')
 op('valid','and i1 %mv.geom, %'+valid)
 op('blend','fmul fast float %mv.a, %mv.b')
 op('max','fmul fast float %mv.blend, 7.500000e-01')
 // Avoid retaining large lighting steps or wrong reflected silhouettes.
 op('ramp','call float @dx.op.tertiary.f32(i32 46, float -2.500000e-01, float %rob.h, float 1.750000e+00)')
 op('support','call float @dx.op.unary.f32(i32 7, float %mv.ramp)')
 op('supported','fmul fast float %mv.max, %mv.support')
 op('trust','select i1 %mv.valid, float %mv.supported, float 0.000000e+00')
 op('factor','select i1 %stable.xy, float 1.000000e+00, float %mv.trust')
 // Static fills: strengthen only where local statistics support history.
 op('consistent','fcmp olt float %rob.h, 2.000000e+00')
 op('still','and i1 %stable.xy, %mv.depth')
 op('boost','and i1 %mv.still, %mv.consistent')
 op('cap','select i1 %mv.boost, float 9.062500e-01, float 8.750000e-01')

 // The cooperative LDS load is for a tile, not necessarily this lane's ray.
 // Fetch the center metadata at the same coordinates as the hit vector.
 // Only recognize the missing half-resolution family observed in F8
 // (A8..AB, excluding the two subpixel bits). Black RGB alone is ambiguous.
 const [handle,tx,ratio,join,skip]={
   base:[245,108,188,413,230],compact:[240,107,185,408,227],cbv6:[233,101,178,401,220]
 }[name]
 const lines=ir.split('\n')
 const def=lines.findIndex(l=>l.startsWith('  %'+handle+' = call %dx.types.Handle @dx.op.annotateHandle'))
 const merge=lines.findIndex(l=>l.startsWith('; <label>:'+join+' ')&&l.includes('preds = %'+(join-1)+', %'+skip))
 assert(def>0&&merge>def&&ir.includes('%'+ratio+' = fptoui float'))
 assert(ir.includes('i32 %'+tx+', i32 %'+(tx+1)+', i32 undef'))
 lines.splice(merge+1,0,'  %gap.phase = phi i1 [ %gap.inactive, %'+(join-1)+' ], [ false, %'+skip+' ]')
 lines.splice(def+1,0,
   '  %gap.read = call %dx.types.ResRet.f32 @dx.op.textureLoad.f32(i32 66, %dx.types.Handle %'+handle+', i32 0, i32 %'+tx+', i32 %'+(tx+1)+', i32 undef, i32 undef, i32 undef, i32 undef)',
   '  %gap.v = extractvalue %dx.types.ResRet.f32 %gap.read, 0',
   '  %gap.bits = bitcast float %gap.v to i32',
   '  %gap.tag = lshr i32 %gap.bits, 26',
   '  %gap.miss = icmp eq i32 %gap.tag, 42',
   '  %gap.half = icmp eq i32 %'+ratio+', 2',
   '  %gap.inactive = and i1 %gap.miss, %gap.half')
 ir=lines.join('\n')
 // Never compound two history boosts. Keep a response to actual lighting
 // changes and taper out when the underlying filter already trusts history.
 patch.push(
   '%gap.fill = and i1 %gap.phase, %'+filled,
   '%gap.use = and i1 %gap.fill, %stable.use',
   '%gap.fade = call float @dx.op.tertiary.f32(i32 46, float -8.000000e+00, float %'+(c+3)+', float 7.500000e+00)',
   '%gap.room = call float @dx.op.unary.f32(i32 7, float %gap.fade)',
   '%gap.hold = fmul fast float %gap.room, %mv.cap',
   '%gap.best = call float @dx.op.binary.f32(i32 35, float %gap.hold, float %stable.extra)',
   '%gap.extra = select i1 %gap.use, float %gap.best, float %stable.extra',
   '%gap.enabled = fcmp ogt float %gap.extra, 0.000000e+00',
   '%gap.active = and i1 %gap.enabled, %stable.use')
 for(let j=0;j<3;j++){
  const n=first+j,h=['%'+(history+2),'%stable.mid','%'+history][j]
  const line=ir.split('\n').find(l=>l.startsWith('  %'+n+' = call float @dx.op.tertiary.f32(i32 46,'))
  assert(line&&line.includes(', float %'+(c+3)+','))
  const extra=[
   '%stable.delta'+j+' = fsub fast float '+h+', %stable.src'+j,
   '%stable.out'+j+' = call float @dx.op.tertiary.f32(i32 46, float %stable.delta'+j+', float %gap.extra, float %stable.src'+j+')',
   '%rob.old'+j+' = select i1 %gap.active, float %stable.out'+j+', float %stable.src'+j,
   '%rob.back'+j+' = fsub fast float '+h+', %rob.old'+j,
   '%rob.forward'+j+' = fsub fast float %'+[first-9,first-5,raw][j]+', %rob.old'+j,
   '%rob.a'+j+' = call float @dx.op.tertiary.f32(i32 46, float %rob.back'+j+', float %rob.hold, float %rob.old'+j+')',
   '%rob.b'+j+' = call float @dx.op.tertiary.f32(i32 46, float %rob.forward'+j+', float %rob.gain, float %rob.a'+j+')',
   '%mv.candidate'+j+' = select i1 %rob.ok, float %rob.b'+j+', float %rob.old'+j,
   '%mv.delta'+j+' = fsub fast float %mv.candidate'+j+', %stable.src'+j,
   '%mv.moved'+j+' = call float @dx.op.tertiary.f32(i32 46, float %mv.delta'+j+', float %mv.factor, float %stable.src'+j+')',
   '%'+n+' = select i1 %stable.xy, float %mv.candidate'+j+', float %mv.moved'+j]
  ir=ir.replace(line,(j?'':'  '+patch.join('\n  ')+'\n')+line.replace('%'+n+' =','%stable.src'+j+' =')+'\n  '+extra.join('\n  '))
 }

 fs.writeFileSync(f+'.ll',ir)
 cp.execFileSync(dx,[f+'.ll',f+'.dxil'])
 cp.execFileSync(dx,[f+'.dxil',f+'.check'])
 const next=fs.readFileSync(f+'.dxil')
 assert(next.equals(fs.readFileSync(f+'.check')))
 for(const tag of ['SFI0','ISG1','OSG1','PSV0'])assert(signature(blob,tag).equals(signature(next,tag)),tag)
 staged.push({name,src,next})
}
// Check every interface before changing any of the three variants.
for(const {name,src,next} of staged){
 if(process.argv.includes('--apply'))fs.writeFileSync(src,next)
 assert(next.equals(fs.readFileSync(src)),src)
 console.log(name,'reproduced')
}
