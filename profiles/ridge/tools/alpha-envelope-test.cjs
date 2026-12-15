// Run after alpha-resolve.cjs. Fixed eligibility predicates, unit history.
const fs = require('node:fs')
const assert = require('node:assert/strict')
const f = Math.fround
const sat = x => Math.min(1,Math.max(0,x))
const modes = [['contrast',1/64,16,13/16],['smooth',1/16,4,0.5],
  ...Array.from({length:15},(_,i)=>['phase'+(i+1),1/32,16,1-(i+1)/32])]
for (const layout of [0,1]) {
  const src = fs.readFileSync('target/ridge-tools/alpha-'+layout+'.ll','utf8')
  // Interpret the two generated FP32 envelopes in SSA order.
  function compile(prefix) {
    const body = []
    for (const line of src.split('\n').filter(l=>l.startsWith('  %r_'+prefix))) {
      const [lhs,rhs] = line.trim().replaceAll('%r_','').split(' = ')
      const op = rhs.startsWith('fsub')?'-':rhs.startsWith('fmul')?'*':rhs.startsWith('fdiv')?'/':null
      const [a,b] = op ? rhs.split('float ')[1].split(', ') : [...rhs.matchAll(/float ([^ ,)]+)/g)].slice(-2).map(m=>m[1])
      assert(op || rhs.includes('FMax') || rhs.includes('FMin'))
      const expr = op ? a+op+b : (rhs.includes('FMax')?'Math.max':'Math.min')+'('+a+','+b+')'
      body.push('const '+lhs+'=Math.fround('+expr+')')
    }
    assert.equal(body.length,7)
    return Function('delta','cap','end','linear','fraction','confidence','linearPhase',body.join('\n')+'\nreturn '+prefix)
  }
  const first=compile('amount'),second=compile('retain')
  let tested=0,inversions=0,large=0,maxErr=0,minRms=1
  for (const [mode,start,slope,cap] of modes) {
    const phase=mode.startsWith('phase'),end=start+1/slope
    let prev=0,last=0,oldEnergy=0,energy=0
    for (let i=1;i<=32768;i++) {
      const x=i/16384
      const d=phase?f(Math.abs(x-1)/Math.max(x,1)):f(1-f(Math.min(1,x)/Math.max(1,x)))
      const old=f(cap*sat(f((d-start)*slope)))
      const weight=(phase?second:first)(d,cap,end,old,d,cap,old)
      const y=f(x+(1-x)*weight),before=f(x+(1-x)*old)
      const residual=d>=end?d*(1-cap):Math.min(d*(1-old),end*(1-cap))
      const err=Math.abs((1-weight)*d-residual)
      maxErr=Math.max(maxErr,err)
      assert(err<1e-7 && weight>=old && weight<=cap && y>=prev-2e-7)
      if (d>=end) { assert.equal(weight,old); large++ }
      if (before<last-2e-7) inversions++
      prev=y;last=before;tested++;oldEnergy+=(before-1)**2;energy+=(y-1)**2
    }
    minRms=Math.min(minRms,Math.sqrt(energy/oldEnergy))
  }
  console.log({layout,tested,inversions,large,maxErr,minRms})
}
