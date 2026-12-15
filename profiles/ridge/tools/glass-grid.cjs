// Run from vodka-source. Build only. Pair with stable-grid alpha reconstruction.
const fs = require('node:fs')
const cp = require('node:child_process')
const assert = require('node:assert/strict')
const sha = path => require('node:crypto').createHash('sha256').update(fs.readFileSync(path)).digest('hex')
const dxc = process.env.DXC ||= 'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
const asm = process.env.DXIL_ASSEMBLER || 'target/ridge-tools/dxil.exe'
const base = 'target/ridge-tools/glass-grid'
const stock = base + '.original.dxil'
const out = base + '.dxil'
const source = process.argv[2] || 'profiles/ridge/bind/b37565055f2f7d3b.base.dxil'
const original = '89af1d4c2fcdc0eae966f39857f5170e9374d5825b9fad911033aafcbee3561e'
if (!fs.existsSync(stock)) {
  assert.equal(sha(source),original)
  fs.copyFileSync(source,stock,fs.constants.COPYFILE_EXCL)
}
assert.equal(sha(stock),original)
const dump = path => cp.execFileSync(dxc,['-dumpbin',path],{encoding:'utf8',maxBuffer:8<<20})
  .replace(/\r/g,'').replace(/^; shader hash: .*$/m,'')
const src = dump(stock)
const lines = src.split('\n')
const instruction = n => {
  const found = lines.filter(s => s.startsWith('  %'+n+' = '))
  assert.equal(found.length,1)
  return found[0]
}
assert(instruction(8062).endsWith('add i32 %100, 616'))
assert(instruction(1108).endsWith('add i32 %21, 28'))
const sample = instruction(8070)
assert(sample.includes('%8067, %dx.types.Handle %8069, float %8060, float %8061,'))
// Copy the existing t1+7 camera handle creation into the exact branch of
// the t0+154 read. The original is inside an unrelated conditional block.
const patch = Array.from({length:12},(_,i)=>instruction(1108+i)
  .replace(/%(110[89]|111\d)\b/g,'%gg$1')
  .replace('add i32 %gg1114, 192','add i32 %gg1114, 96'))
assert(patch[10].includes('1114, 96'))
// Reject unexpected projection offsets including NaN. Only this one sample
// is shifted. The input coordinates of depth, motion and GI stay unchanged.
patch.push(
  '  %ggx = extractvalue %dx.types.ResRet.f32 %gg1119, 0',
  '  %ggy = extractvalue %dx.types.ResRet.f32 %gg1119, 1',
  '  %ggax = call float @dx.op.unary.f32(i32 6, float %ggx)  ; FAbs(value)',
  '  %ggay = call float @dx.op.unary.f32(i32 6, float %ggy)  ; FAbs(value)',
  '  %ggokx = fcmp ole float %ggax, %8042',
  '  %ggoky = fcmp ole float %ggay, %8043',
  '  %ggok = and i1 %ggokx, %ggoky',
  '  %ggdx = select i1 %ggok, float %ggx, float 0.000000e+00',
  '  %ggdy = select i1 %ggok, float %ggy, float 0.000000e+00',
  sample)
// s5 may be a point sampler. Use texel centres and explicit interpolation.
for (const [i,c] of ['x','y'].entries()) {
  const inv='%'+(8042+i), uv='%'+(8060+i)
  const emit=(key,rhs)=>patch.push('  %gg'+key+c+' = '+rhs)
  emit('pos','fcmp '+(i?'olt':'ogt')+' float %ggd'+c+', 0.000000e+00')
  emit('dir','select i1 %ggpos'+c+', float 1.000000e+00, float -1.000000e+00')
  emit('step','call float @dx.op.tertiary.f32(i32 46, float %ggdir'+c+', float '+inv+', float '+uv+')  ; FMad(a,b,c)')
  emit('min','fmul float '+inv+', 5.000000e-01')
  emit('max','fsub float 1.000000e+00, %ggmin'+c)
  emit('lo','call float @dx.op.binary.f32(i32 35, float %ggstep'+c+', float %ggmin'+c+')  ; FMax(a,b)')
  emit('uv','call float @dx.op.binary.f32(i32 36, float %gglo'+c+', float %ggmax'+c+')  ; FMin(a,b)')
  emit('frac','fdiv float %gga'+c+', '+inv)
  emit('half','fmul float %ggfrac'+c+', 5.000000e-01')
  emit('w','select i1 %ggok, float %gghalf'+c+', float 0.000000e+00')
}
for(const p of ['x','y','xy']){
  let t=sample.replace('%8070 =','%ggtap'+p+' =')
  if(p.includes('x'))t=t.replace('%8060','%gguvx')
  if(p.includes('y'))t=t.replace('%8061','%gguvy')
  patch.push(t)
}
for(let i=0;i<3;i++){
  const line=instruction(8071+i)
  for(const p of ['c','x','y','xy'])patch.push(line.replace('%'+(8071+i)+' =','%gg'+p+i+' =').replace('%8070,',p==='c'?'%8070,':'%ggtap'+p+','))
  function mix(a,b,w,out){
    patch.push('  %ggdiff'+a+i+' = fsub float %gg'+b+i+', %gg'+a+i,
      '  %'+out+' = call float @dx.op.tertiary.f32(i32 46, float %ggdiff'+a+i+', float %ggw'+w+', float %gg'+a+i+')  ; FMad(a,b,c)')
  }
  mix('c','x','x','ggtop'+i)
  mix('y','xy','x','ggbottom'+i)
  mix('top','bottom','y',8071+i)
}
const originalRead=[sample,...[8071,8072,8073].map(instruction)].join('\n')
assert(src.includes(originalRead))
const changed = src.replace(originalRead,()=>patch.join('\n'))
fs.writeFileSync(base+'.ll',changed)
cp.execFileSync(asm,[base+'.ll',out])
cp.execFileSync(asm,[out,base+'.check'])
assert(dump(out)===changed,'roundtrip DXIL mismatch')
console.log(out,sha(out))
