// Scalar CPU regression at the last temporal blend. The native clip,
// contrast and phase eligibility are controlled inputs, not an F8 replay.
const fs=require('node:fs'),assert=require('node:assert/strict')
for(const layout of [0,1]){
 const src=fs.readFileSync('target/ridge-tools/alpha-'+layout+'.ll','utf8')
 const block=src.slice(src.indexOf('  %r_drop ='),src.indexOf('  %r_miss0 =')).trim()
 const code=block.split('\n').map(l=>{
   const [key,rhs]=l.trim().replaceAll('%','v').split('  ;')[0].split(' = ')
   const tokens=rhs.replace(/call float @dx.op.\w+\.f32\(i32 (\d+), /,'$1 ').replace(')','')
    .replace(/(?:float|i1) /g,'').replaceAll(',','').replace('fcmp ','').split(' ')
   const [op,a,b,c]=tokens
   const expression={'6':'Math.abs('+a+')','7':'Math.max(0,Math.min(1,'+a+'))','35':'Math.max('+a+','+b+')','46':a+'*'+b+'+'+c,select:a+'?'+b+':'+c}[op]
   const sign={olt:'<',ole:'<=',oeq:'===',and:'&',fadd:'+',fsub:'-',fmul:'*'}[op]
   assert(expression||sign)
   return 'const '+key+'=Math.fround('+(expression||a+sign+b)+')'
 })
 const weight=Function(...[2673,2674,2675,2761].map(n=>'v'+(n-24*layout)),
  'vr_offset','vr_outside','vr_len2','vr_err2','vr_final0','vr_final1','vr_fraction','vr_retain',
  code.join('\n')+'\nreturn vr_hold')
 const blend=(h,y,age,opt={})=>{
  const d=Math.abs(y-h)/Math.max(y,h,1/1024),cap=1-age/32
  const old=Math.max(cap*Math.max(0,Math.min(1,16*d-.5)),Math.min(cap,1-(1-cap)*.09375/Math.max(d,1/1024)))
  const w=weight(0,0,h,opt.clip??h,y-h,opt.outside??0,opt.mv**2||0,opt.err**2||0,opt.color??0,0,d,old)
  if(!age||opt.exit)return [y,y]
  return [y+(h-y)*old,y+(h-y)*w]
 }
 let checked=0
 for(let age=0;age<16;age++){
  let prev=0
  for(let i=1;i<=8192;i++){
   const y=i/4096,[a,b]=blend(1,y,age)
   assert(b>=prev-2e-7)
   if(y<=.875||y>=1||!age)assert(Math.abs(a-b)<1e-7)
   for(const opt of [{clip:.99},{outside:.01},{mv:1/16},{err:1/16},{color:.07},{exit:true}]){
    const [old,now]=blend(1,y,age,opt)
    assert(Math.abs(old-now)<1e-7)
    checked++
   }
   prev=b
  }
 }
 const run=mode=>[0,1].map(i=>{
  let h=1
  for(let age=1;age<=15;age++){
   const y=mode==='stable'?h*.97:mode==='slow'?h+.05*(.75-h):0
   h=blend(h,y,age)[i]
  }
  return h
 })
 console.log({layout,checked,stable:run('stable'),cut:run('cut'),slow:run('slow')})
}
