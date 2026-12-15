// Rebuild the two TemporalResolve1_Alpha containers into the build tree.
// Run from vodka-source after building profiles/ridge/tools/dxil.cpp.
// A local checkout with the original profile history is needed.
const fs = require('node:fs')
const cp = require('node:child_process')
const crypto = require('node:crypto')
const assert = require('node:assert/strict')
function stabilize(src, compact=false) {
  const offset=compact ? 24 : 0
  const n=i=>'%'+(i-offset)
  const u=compact?'%501':'%515', v=compact?'%500':'%514'
  assert(src.includes(n(2723)+' = fsub fast float '+n(2672)+', '+u))
  assert(src.includes(n(2725)+' = fsub fast float '+n(2671)+', '+v))
  const out=[]
  const emit=(name,s)=>{
    const op=s.match(/@dx[.]op[.]\w+[.]f32\(i32 (\d+),/)
    const notes={6:'FAbs(value)',7:'Saturate(value)',35:'FMax(a,b)',36:'FMin(a,b)',46:'FMad(a,b,c)'}
    out.push('  %r_'+name+' = '+s+(op?'  ; '+notes[op[1]]:''))
  }
  const history=j=>n(2673+j), raw=j=>n(2769+j), result=j=>'%r_reg'+j
  // d is the relative luminance change, cap the maximum history weight
  // and end the d where the original linear ramp reaches that cap.
  // d*(1-ramp) is concave in the ramp interval and can turn backwards.
  // Limit this residual to the endpoint (1-cap)*end until saturation.
  // Beyond end the original response is unchanged. The denominator floor
  // is below the smallest phase endpoint (3/32 * 1/32).
  function envelope(name,d,cap,end,weight) {
    const r=s=>'%r_'+name+s
    emit(name+'Den','call float @dx.op.binary.f32(i32 35, float '+d+', float 9.765625e-04)')
    emit(name+'Fresh','fsub float 1.000000e+00, '+cap)
    emit(name+'Bound','fmul float '+r('Fresh')+', '+end)
    emit(name+'Slope','fdiv float '+r('Bound')+', '+r('Den'))
    emit(name+'Min','fsub float 1.000000e+00, '+r('Slope'))
    emit(name+'Clamped','call float @dx.op.binary.f32(i32 36, float '+cap+', float '+r('Min')+')')
    emit(name,'call float @dx.op.binary.f32(i32 35, float '+weight+', float '+r('Clamped')+')')
  }
  emit('dx','fsub fast float '+n(2672)+', '+u)
  emit('dy','fsub fast float '+n(2671)+', '+v)
  // Only reached after the original history validation. Fade out over
  // subpixel reprojection jitter, in render pixels on both axes.
  emit('px','fmul fast float %r_dx, '+(compact?'%50':'%52'))
  emit('py','fmul fast float %r_dy, '+(compact?'%51':'%53'))
  emit('xx','fmul fast float %r_px, %r_px')
  emit('len2','call float @dx.op.tertiary.f32(i32 46, float %r_py, float %r_py, float %r_xx)')
  emit('still','fcmp olt float %r_len2, 1.000000e+00')
  emit('eligible','and i1 %ridgeSparse, %r_still')
  // The direct-return bypass is a raster sample, not the stable-grid
  // estimate. Register only its current-frame contribution. Keep the
  // original history term, discard tests and motion-vector UV intact.
  const estimate=compact?[1667,1662,1657]:[1685,1680,1675]
  emit('has_ray','and i1 '+n(2721)+', '+(compact?'%1579':'%1597'))
  emit('correct','and i1 %r_eligible, %r_has_ray')
  emit('jx2','fmul fast float %grid_dx, %grid_dx')
  emit('j2','call float @dx.op.tertiary.f32(i32 46, float %grid_dy, float %grid_dy, float %r_jx2)')
  emit('distance','call float @dx.op.binary.f32(i32 36, float %r_j2, float 5.000000e-01)')
  emit('fresh','fsub fast float 1.000000e+00, '+n(2768))
  emit('factor','fmul fast float %r_fresh, %r_distance')
  for(let j=0;j<3;j++){
    emit('shift'+j,'fsub fast float %'+estimate[j]+', '+n(2762+2*j))
    emit('mix'+j,'call float @dx.op.tertiary.f32(i32 46, float %r_shift'+j+', float %r_factor, float '+raw(j)+')')
    emit('reg'+j,'select i1 %r_correct, float %r_mix'+j+', float '+raw(j))
  }
  for(const [name,op] of [['min',36],['max',35]])
    emit(name,'call float @dx.op.binary.f32(i32 '+op+', float '+result(2)+', float '+history(2)+')')
  emit('lit','fcmp ogt float %r_min, 9.765625e-04')
  emit('valid','and i1 %r_eligible, %r_lit')
  emit('den','call float @dx.op.binary.f32(i32 35, float %r_max, float 9.765625e-04)')
  emit('ratio','fdiv fast float %r_min, %r_den')
  emit('ramp','call float @dx.op.tertiary.f32(i32 46, float -4.000000e+00, float %r_ratio, float 3.750000e+00)')
  // An isolated return cannot establish a variance bound. For populated
  // tiles require local contrast before increasing temporal support.
  const mean=compact?'%1657':'%1675', sigma=compact?'%1689':'%1707'
  assert(src.includes(sigma+' = call float @dx.op.unary.f32(i32 24,'))
  emit('floor','fmul fast float '+mean+', 6.250000e-02')
  emit('contrast','fcmp ogt float '+sigma+', %r_floor')
  emit('fine','call float @dx.op.tertiary.f32(i32 46, float -1.600000e+01, float %r_ratio, float 1.575000e+01)')
  emit('response','select i1 %r_contrast, float %r_fine, float %r_ramp')
  emit('sat','call float @dx.op.unary.f32(i32 7, float %r_response)')
  emit('support','select i1 %r_contrast, float 8.125000e-01, float 5.000000e-01')
  emit('bright','fcmp ogt float '+result(2)+', '+history(2))
  emit('extreme','fcmp olt float %r_ratio, 1.250000e-01')
  emit('flash','and i1 %r_extreme, %r_bright')
  emit('unsupported','and i1 %empty, %r_flash')
  emit('cap','select i1 %r_unsupported, float 9.843750e-01, float %r_support')
  emit('fade','call float @dx.op.tertiary.f32(i32 46, float -2.000000e+00, float %r_len2, float 2.000000e+00)')
  emit('motion','call float @dx.op.unary.f32(i32 7, float %r_fade)')
  emit('linear','fmul fast float %r_sat, %r_cap')
  emit('delta','fsub float 1.000000e+00, %r_ratio')
  emit('end','select i1 %r_contrast, float 7.812500e-02, float 3.125000e-01')
  envelope('amount','%r_delta','%r_cap','%r_end','%r_linear')
  emit('w','fmul fast float %r_amount, %r_motion')
  // A validated surface motion vector may still miss the reflected object.
  // Keep the selected UV. Limit the correction to 25% of the spatial
  // estimate beyond one sigma plus 1/8 relative luminance disagreement.
  assert(src.includes(n(2697)+' = call float @dx.op.unary.f32(i32 6, float '+n(2691)+')'))
  assert(src.includes(n(2691)+' = fsub fast float '+history(2)+', '+mean))
  emit('multi','icmp ugt i32 %coverage, 1')
  emit('bounded','and i1 %ridgeSparse, %r_multi')
  emit('available','and i1 %r_bounded, '+(compact?'%1579':'%1597'))
  emit('travel','call float @dx.op.tertiary.f32(i32 46, float %r_len2, float 1.600000e+01, float -2.500000e-01)')
  emit('move','call float @dx.op.unary.f32(i32 7, float %r_travel)')
  emit('level','call float @dx.op.binary.f32(i32 35, float '+history(2)+', float '+mean+')')
  emit('scale','call float @dx.op.binary.f32(i32 35, float %r_level, float 9.765625e-04)')
  emit('outside','fsub fast float '+n(2697)+', '+sigma)
  emit('relative','fdiv fast float %r_outside, %r_scale')
  emit('excess','call float @dx.op.tertiary.f32(i32 46, float %r_relative, float 2.000000e+00, float -2.500000e-01)')
  emit('disagree','call float @dx.op.unary.f32(i32 7, float %r_excess)')
  emit('limit','fmul fast float %r_move, 2.500000e-01')
  emit('refresh','fmul fast float %r_limit, %r_disagree')
  // Sparse rays can miss a thin line. A single dark sample must never
  // erase it. Require a full wave of valid locally flat estimates and
  // multiple large losses before releasing an obsolete bright return.
  // Bits 0..5 count losses, 6..11 flat lanes, 12..17 mismatches. Packing
  // the votes keeps the two decisions on a single Wave32 reduction.
  assert(src.includes('; WaveSize=32\n'))
  const decl='declare i32 @dx.op.waveReadLaneFirst.i32(i32, i32) #2'
  assert(src.includes(decl) && !src.includes('@dx.op.waveActiveOp.i32'))
  src=src.replace(decl,decl+'\n\n; Function Attrs: nounwind\ndeclare i32 @dx.op.waveActiveOp.i32(i32, i32, i8, i8) #2')
  emit('enough','icmp ugt i32 %coverage, 2')
  emit('positive','fcmp ogt float '+mean+', 9.765625e-04')
  emit('flat','fcmp ole float '+sigma+', %r_floor')
  emit('supported','and i1 %r_available, %r_enough')
  emit('local','and i1 %r_positive, %r_flat')
  emit('voter','and i1 %r_supported, %r_local')
  emit('threshold','fmul fast float '+mean+', 6.000000e+00')
  emit('lost','fcmp ogt float '+history(2)+', %r_threshold')
  emit('score','select i1 %r_lost, i32 65, i32 64')
  emit('flatVote','select i1 %r_voter, i32 %r_score, i32 0')
  emit('mismatch','fcmp ogt float %r_relative, 1.250000e-01')
  emit('changed','and i1 %r_supported, %r_mismatch')
  emit('changeVote','select i1 %r_changed, i32 4096, i32 0')
  emit('vote','or i32 %r_changeVote, %r_flatVote')
  emit('sum','call i32 @dx.op.waveActiveOp.i32(i32 119, i32 %r_vote, i8 0, i8 1)  ; WaveActiveOp(value,op,sop)')
  emit('total','and i32 %r_sum, 4095')
  emit('quiet','icmp ult i32 %r_sum, 65536')
  const consensus=32*64+16
  for(let count=0;count<=32;count++)for(let lost=0;lost<=count;lost++)
    assert.equal(count*64+lost>=consensus,count===32 && lost>=16)
  emit('consensus','icmp uge i32 %r_total, '+consensus)
  emit('lower','fmul fast float '+mean+', 4.000000e+00')
  emit('stale','fcmp ogt float '+history(2)+', %r_lower')
  emit('release','and i1 %r_consensus, %r_stale')
  emit('blend','select i1 %r_release, float 9.375000e-01, float %r_refresh')
  out.push(...require('./alpha-phase.cjs')(src,compact))
  // A fallback to the surface vector can look stationary even though the
  // reflected point moved. Require a valid finite-distance projection as
  // well as agreement with the UV actually used for temporal accumulation.
  const [depth,invalid,projX,projY,width,height,indirect]=compact?
    [599,1992,1669,1670,50,51,1695]:[615,2012,1687,1688,52,53,1713]
  assert(src.includes('%'+invalid+' = phi float'))
  assert(src.includes('%'+indirect+' = and i1 '+(compact?'%1579':'%1597')))
  emit('hit','fcmp ogt float %'+depth+', 0.000000e+00')
  emit('near','fcmp olt float %'+depth+', 1.000000e+04')
  emit('depthOK','and i1 %r_hit, %r_near')
  // Trace the selected history through all three UV joins. Validity of
  // the first projection alone doesn't say which candidate was chosen.
  function provenance(id,name,rows) {
    const anchor='  '+n(id)+' = phi float '+rows.map(([uv,p])=>'[ '+uv+', '+n(p)+' ]').join(', ')
    assert.equal(src.split(anchor+'\n').length,2)
    const phi='  %r_'+name+' = phi i1 '+rows.map(([,p,ok])=>'[ '+ok+', '+n(p)+' ]').join(', ')
    src=src.replace(anchor,phi+'\n'+anchor)
  }
  const y='%'+projY
  provenance(2358,'first',[[y,2063,true],[y,2356,true],[y,2355,true],[n(2082),2337,false]])
  provenance(2365,'second',[[y,2061,true],[n(2358),2357,'%r_first']])
  provenance(2671,'selected',[...[2669,2668,2667,2666].map(p=>[n(2365),p,'%r_second']),[n(2393),2648,false]])
  emit('validProjection','fcmp oeq float %'+invalid+', 0.000000e+00')
  emit('primary','and i1 %r_selected, %r_validProjection')
  emit('projected','and i1 %r_depthOK, %r_primary')
  emit('du','fsub float %'+projX+', '+n(2672))
  emit('dv','fsub float %'+projY+', '+n(2671))
  emit('errX','fmul float %r_du, %'+width)
  emit('errY','fmul float %r_dv, %'+height)
  emit('errXX','fmul float %r_errX, %r_errX')
  emit('err2','call float @dx.op.tertiary.f32(i32 46, float %r_errY, float %r_errY, float %r_errXX)')
  emit('agrees','fcmp olt float %r_err2, 1.562500e-02')
  emit('stillUV','fcmp olt float %r_len2, 1.562500e-02')
  emit('stationary','and i1 %r_agrees, %r_stillUV')
  emit('stable','and i1 %r_projected, %r_stationary')
  emit('between','icmp ne i32 %ph_age, 0')
  emit('phase','and i1 %ph_ok, %r_between')
  emit('indirect','and i1 %r_phase, %'+indirect)
  emit('trusted','and i1 %r_stable, %r_indirect')
  emit('edge','and i1 %r_contrast, %r_quiet')
  emit('protect','and i1 %r_trusted, %r_edge')
  emit('age','uitofp i32 %ph_age to float')
  emit('confidence','call float @dx.op.tertiary.f32(i32 46, float %r_age, float -3.125000e-02, float 1.000000e+00)')
  for(let j=0;j<3;j++){
    const old=result(j), hist=history(j)
    emit('d'+j,'fsub fast float '+hist+', '+old)
    emit('t'+j,'call float @dx.op.tertiary.f32(i32 46, float %r_d'+j+', float %r_w, float '+old+')')
    emit('val'+j,'select i1 %r_valid, float %r_t'+j+', float '+old)
    emit('diff'+j,'fsub fast float %'+estimate[j]+', %r_val'+j)
    emit('updated'+j,'call float @dx.op.tertiary.f32(i32 46, float %r_diff'+j+', float %r_blend, float %r_val'+j+')')
    emit('final'+j,'select i1 %r_available, float %r_updated'+j+', float %r_val'+j)
  }
  // One luminance weight for all channels, including the phase envelope.
  emit('offset','fsub float %r_final2, '+history(2))
  emit('change','call float @dx.op.unary.f32(i32 6, float %r_offset)')
  emit('upper','call float @dx.op.binary.f32(i32 35, float %r_final2, float '+history(2)+')')
  emit('norm','call float @dx.op.binary.f32(i32 35, float %r_upper, float 9.765625e-04)')
  emit('fraction','fdiv float %r_change, %r_norm')
  emit('pulse','call float @dx.op.tertiary.f32(i32 46, float %r_fraction, float 1.600000e+01, float -5.000000e-01)')
  emit('strength','call float @dx.op.unary.f32(i32 7, float %r_pulse)')
  emit('linearPhase','fmul float %r_strength, %r_confidence')
  envelope('retain','%r_fraction','%r_confidence','9.375000e-02','%r_linearPhase')
  // A sparse edge may receive fifteen weak interpolated updates between
  // direct samples. Limit cumulative decay only inside the trusted phase
  // path. Respect the original clip and require local luminance support.
  assert(src.includes(n(2761)+' = phi float [ '+history(2)+', '))
  emit('drop','fcmp olt float %r_offset, 0.000000e+00')
  emit('unclipped','fcmp oeq float '+n(2761)+', '+history(2))
  emit('inside','fcmp ole float %r_outside, 0.000000e+00')
  emit('supportedDrop','and i1 %r_drop, %r_inside')
  emit('safeDrop','and i1 %r_supportedDrop, %r_unclipped')
  // Fade to zero within 1/16 render pixel of combined projection error
  // and movement. A chroma jump can also mark an independently moving object.
  emit('drift','fadd float %r_len2, %r_err2')
  emit('stationaryRamp','call float @dx.op.tertiary.f32(i32 46, float %r_drift, float -2.560000e+02, float 1.000000e+00)')
  emit('rest','call float @dx.op.unary.f32(i32 7, float %r_stationaryRamp)')
  for(let j=0;j<2;j++){
    emit('chromaDiff'+j,'fsub float %r_final'+j+', '+history(j))
    emit('chromaAbs'+j,'call float @dx.op.unary.f32(i32 6, float %r_chromaDiff'+j+')')
  }
  emit('chromaPeak','call float @dx.op.binary.f32(i32 35, float %r_chromaAbs0, float %r_chromaAbs1)')
  emit('chromaLimit','fmul float '+history(2)+', 6.250000e-02')
  emit('similar','fcmp olt float %r_chromaPeak, %r_chromaLimit')
  emit('decay','and i1 %r_safeDrop, %r_similar')
  // Leave at least 3/8 of every update. Rejoin the unmodified envelope
  // at 1/8 relative loss. Never apply on direct samples or rejected history.
  emit('decayRamp','call float @dx.op.tertiary.f32(i32 46, float %r_fraction, float -5.000000e+00, float 6.250000e-01)')
  emit('slow','fmul float %r_decayRamp, %r_rest')
  emit('guard','call float @dx.op.binary.f32(i32 35, float %r_slow, float %r_retain)')
  emit('hold','select i1 %r_decay, float %r_guard, float %r_retain')
  // The reduced distance is zero for masked taps and 10000 for misses.
  // Test the four mask-qualified distances before the reduction instead.
  // Missing taps may accompany misses, but a real return always wins.
  const taps=compact?[567,572,578,591]:[583,588,594,607]
  taps.forEach((v,i)=>{
    assert(src.includes('%'+v+' = select i1 '))
    emit('miss'+i,'fcmp oeq float %'+v+', -1.000000e+00')
    emit('absent'+i,'fcmp ole float %'+v+', 0.000000e+00')
  })
  for(let i of [0,2]){
    emit('none'+i,'and i1 %r_absent'+i+', %r_absent'+(i+1))
    emit('any'+i,'or i1 %r_miss'+i+', %r_miss'+(i+1))
    emit('pair'+i,'and i1 %r_miss'+i+', %r_miss'+(i+1))
  }
  emit('splitPair','and i1 %r_any0, %r_any2')
  emit('samePair','or i1 %r_pair0, %r_pair2')
  emit('twoMiss','or i1 %r_splitPair, %r_samePair')
  emit('noReturn','and i1 %r_none0, %r_none2')
  emit('missOnly','and i1 %r_twoMiss, %r_noReturn')
  // Only soften a large positive excursion in a validated, lit history.
  // At least 3/8 of the new result survives even on the first frame.
  emit('missRise','fsub float %r_final2, '+history(2))
  emit('missScale','call float @dx.op.binary.f32(i32 35, float %r_final2, float 1.562500e-02)')
  emit('missRatio','fdiv float %r_missRise, %r_missScale')
  emit('missRamp','call float @dx.op.tertiary.f32(i32 46, float %r_missRatio, float 2.000000e+00, float -5.000000e-01)')
  emit('missSat','call float @dx.op.unary.f32(i32 7, float %r_missRamp)')
  emit('missFade','call float @dx.op.tertiary.f32(i32 46, float %r_len2, float -6.250000e-02, float 1.000000e+00)')
  emit('missMotion','call float @dx.op.unary.f32(i32 7, float %r_missFade)')
  emit('missGain','fmul float %r_missMotion, %r_missSat')
  emit('missCap','fmul float %r_missGain, 6.250000e-01')
  emit('missValid','and i1 %r_missOnly, %r_lit')
  emit('missWeight','select i1 %r_missValid, float %r_missCap, float 0.000000e+00')
  emit('weight','select i1 %r_protect, float %r_hold, float %r_missWeight')
  emit('useHeld','fcmp ogt float %r_weight, 0.000000e+00')
  for(let j=0;j<3;j++){
    emit('residual'+j,'fsub float '+history(j)+', %r_final'+j)
    emit('held'+j,'call float @dx.op.tertiary.f32(i32 46, float %r_residual'+j+', float %r_weight, float %r_final'+j+')')
    emit('resolved'+j,'select i1 %r_useHeld, float %r_held'+j+', float %r_final'+j)
    const phi='[ '+raw(j)+', '+n(2758)+' ]'
    assert.equal(src.split(phi).length,2)
    src=src.replace(phi,'[ %r_resolved'+j+', '+n(2758)+' ]')
  }
  const lines=src.split('\n'), ix=lines.findIndex(l=>l.startsWith('  '+n(2771)+' = call float @dx.op.tertiary.f32('))
  assert(ix>0 && !src.includes('%r_dx ='))
  lines.splice(ix+1,0,...out)
  return lines.join('\n')
}

const id = '34992f2b65a789a5'
const revision = 'e23e9091887f0658d587f5d033f932f675c1440a'
const dxc = process.env.DXC ||= 'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
const assemble = process.env.DXIL_ASSEMBLER || 'target/ridge-tools/dxil.exe'
const dir = 'target/ridge-tools'
const dump = f => cp.execFileSync(dxc, ['-dumpbin', f], {encoding:'utf8', maxBuffer:4<<20})
  .replace(/\r/g, '').replace(/^; shader hash: .*$/m, '')
const sha = data => crypto.createHash('sha256').update(data).digest('hex')
const profile = 'profiles/ridge/compute2/'
const row = fs.readFileSync(profile+'inputs.csv','utf8').split(/\r?\n/).find(s=>s.startsWith(id+',')).split(',')
for (const [index, suffix] of ['.base.dxil','.dxil'].entries()) {
  const file = profile+id+suffix
  const old = cp.execFileSync('git',['show',revision+':'+file])
  const temp = dir+'/alpha-'+index
  fs.writeFileSync(temp+'.old.dxil',old)
  const source = dump(temp+'.old.dxil')
  const count = /^  (%\d+) = (call i32 @dx.op.unaryBits.i32\(i32 31, i32 %\d+\)  ; Countbits\(value\))$/gm
  const matches = [...source.matchAll(count)]
  assert.equal(matches.length,1)
  const dest = matches[0][1]
  assert.deepEqual(source.split('\n').filter(l=>l.endsWith(', '+dest)).map(l=>l.split(' = ')[1]),
    ['icmp ugt i32 5, '+dest,'add i32 -5, '+dest])
  // This count selects both the LDS lattice and the spatial reconstruction
  // kernel. Never modify the availability mask, history tests or actual texels.
  const spatial = source.replace(count, [
    '  %coverage = $2',
    '  %empty = icmp eq i32 %coverage, 0',
    // Keep the longer search radius for empty tiles. Their accepted
    // history is eligible for stabilization even without a local return.
    '  %supported = call i32 @dx.op.binary.i32(i32 39, i32 %coverage, i32 5)  ; UMax(a,b)',
    '  $1 = select i1 %empty, i32 0, i32 %supported',
    '  %ridgeSparse = icmp ult i32 %coverage, 5'
  ].join('\n'))
  const changed = stabilize(require('./alpha-grid.cjs')(spatial,index === 1), index === 1)
  fs.writeFileSync(temp+'.ll',changed)
  cp.execFileSync(assemble,[temp+'.ll',temp+'.dxil'])
  cp.execFileSync(assemble,[temp+'.dxil',temp+'.check'])
  if(process.argv.includes('--generate')){
    assert.equal(dump(temp+'.dxil'),changed)
    console.log(file,sha(fs.readFileSync(temp+'.dxil')))
    continue
  }
  assert.equal(sha(fs.readFileSync(file)),row[index+1])
  for (const f of [file,temp+'.dxil']) {
    assert.ok(dump(f)===changed,'unexpected instruction or interface change in '+f)
  }
  assert.ok(fs.readFileSync(temp+'.dxil').equals(fs.readFileSync(file)))
  console.log(file, 'reproduced and verified')
}

// 4x4 trace samples per 8x8 output tile at half resolution.
// Count retained candidates within a tile, not the final radiance or FPS.
let changed=0, lost=0
for(let mask=0;mask<65536;mask++){
  let n=0
  for(let m=mask;m;m&=m-1)n++
  const effective = n===0 ? 0 : Math.max(5,n)
  if (effective===n) continue
  changed++
  assert.ok(n<=4 && effective===5)
  for(const phase of [0x0505,0x0a0a,0x5050,0xa0a0]){
    const before = mask & (n<5 ? phase : 65535)
    const after = mask & (effective<5 ? phase : 65535)
    if(mask&&!before)lost++
    assert.equal(after,mask)
  }
}
assert.equal(changed,2516)
assert.equal(lost,3172)
console.log({masks:65536, changed, missedNonemptyPhasesBefore:lost, missedNonemptyPhasesAfter:0})
