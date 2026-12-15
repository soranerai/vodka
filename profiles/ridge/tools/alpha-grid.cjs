'use strict'
const assert = require('node:assert/strict')

// TemporalResolve1_Alpha: raster sample positions in the stable pixel grid.
// Render pixels are integers in LDS. Add the projection offsets *after*
// the FP16 coordinate unpack, or the fraction vanishes for large x and y.
function grid(src, compact = false) {
  const width = compact ? 50 : 52
  const first = compact ? 1599 : 1617
  const branch = compact ? 680 : 696
  const lines = src.split('\n')
  const at = id => lines.findIndex(l => l.startsWith('  %'+id+' = '))
  assert(!src.includes('%grid_'))
  assert(lines[at(first)].endsWith('add i32 %6, 80'))
  assert(lines[at(first + 11)].endsWith('add i32 %'+(first+7)+', 416'))
  assert(lines[at(branch)].includes('xor i1'))
  // Reuse the exact t1+20 descriptor addressing for each layout. Its
  // original lookup postdominates both weight loops. Keep numeric SSA
  // labels stable so other transforms can still locate their anchors.
  const lookup = lines.slice(at(first), at(first+11)).map(l =>
    l.replace(/%(\d+)/g,(m,i)=>+i>=first && +i<=first+10?'%grid_h'+(+i-first):m))
  assert.equal(lookup.length, 11)
  assert(lookup[10].includes('resource: ByteAddressBuffer'))
  // Camera projection[2].xy at bytes 96,100. Screen y points down.
  // Match glass-grid.cjs and ignore offsets outside half a render pixel.
  lookup.push(
    '  %grid_addr = add i32 %grid_h7, 96',
    '  %grid_proj = call %dx.types.ResRet.f32 @dx.op.rawBufferLoad.f32(i32 139, %dx.types.Handle %grid_h10, i32 %grid_addr, i32 undef, i8 3, i32 4)  ; RawBufferLoad(srv,index,elementOffset,mask,alignment)')
  for (const [i,c] of ['x','y'].entries()) {
    const emit = (key,rhs) => lookup.push('  %grid_'+key+c+' = '+rhs)
    emit('p','extractvalue %dx.types.ResRet.f32 %grid_proj, '+i)
    emit('size','fmul float %grid_p'+c+', %'+(width+i))
    emit('j','fmul float %grid_size'+c+', '+(i?'-':'')+'5.000000e-01')
    emit('abs','call float @dx.op.unary.f32(i32 6, float %grid_j'+c+')  ; FAbs(value)')
    emit('ok','fcmp ole float %grid_abs'+c+', 5.000000e-01')
  }
  lookup.push('  %grid_valid = and i1 %grid_okx, %grid_oky')
  for (const c of ['x','y'])
    lookup.push('  %grid_d'+c+' = select i1 %grid_valid, float %grid_j'+c+', float 0.000000e+00')
  for (const start of [723,1026]) {
    for (const [i,c] of ['x','y'].entries()) {
      const id = start + i*3 - (compact?16:0)
      const k = at(id)
      assert.equal(lines[k],'  %'+id+' = fsub float -0.000000e+00, %'+(id-1))
      lines[k] = lines[k].replace('-0.000000e+00','%grid_d'+c)
    }
  }
  lines.splice(at(branch),0,...lookup)
  return lines.join('\n')
}
module.exports = grid
