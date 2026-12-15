// CPU interpreter for the new block of both assembled Alpha shaders.
// Masked inputs are zero. The caller supplies the original history acceptance.
const assert=require('node:assert/strict'),fs=require('node:fs')
function compile(layout) {
 const src=fs.readFileSync('target/ridge-tools/alpha-'+layout+'.ll','utf8')
 const block=src.slice(src.indexOf('  %r_miss0 ='),src.indexOf('  %r_residual0 =')).trim()
 const code=block.split('\n').map(line=>{
   const [key,rhs]=line.trim().replaceAll('%','v').split('  ;')[0].split(' = ')
   const [op,a,b,c]=rhs.replace(/call float @dx.op.\w+\.f32\(i32 (\d+), /,'$1 ').replace(')','')
     .replace(/(?:float|i1) /g,'').replaceAll(',','').replace('fcmp ','').split(' ')
   const sign={oeq:'===',ole:'<=',ogt:'>',and:'&',or:'|',fsub:'-',fmul:'*',fdiv:'/'}[op]
   const expr={'7':'Math.max(0,Math.min(1,'+a+'))','35':'Math.max('+a+','+b+')','46':a+'*'+b+'+'+c,select:a+'?'+b+':'+c}[op]
   assert(expr||sign,line)
   return 'const '+key+'=Math.fround('+(expr||a+sign+b)+')'
 })
 const taps=layout?[567,572,578,591]:[583,588,594,607]
 const fn=new Function(...taps.map(t=>'v'+t),'v'+(layout?2651:2675),'vr_final2','vr_len2','vr_lit','vr_protect','vr_hold',
   code.join('\n')+'\nreturn vr_useHeld?vr_weight:0')
 return (taps,h,n,m,lit=true,protect=false,hold=0)=>fn(...taps,h,n,m*m,lit,protect,hold)
}
module.exports=compile
if(require.main===module) for(let layout of [0,1]){
 const weight=compile(layout)
 let checked=0
 for(let k=0;k<256;k++){
   let t=Array.from({length:4},(_,j)=>[-1,0,9,10000][(k>>(2*j))&3])
   const miss=t.every(z=>z<=0)&&t.filter(z=>z===-1).length>=2
   for(let m of [0,1,3,4,8])for(let lit of [false,true])for(let j=0;j<=256;j++){
     let n=j/32,h=1
     let w=weight(t,h,n,m,lit)
     let expected=miss&&lit?.625*Math.max(0,1-m*m/16)*Math.min(1,Math.max(0,2*(n-h)/Math.max(n,1/64)-.5)):0
     assert(Math.abs(w-expected)<1e-6)
     assert.equal(weight(t,h,n,m,lit,true,.5),.5)
     checked++
   }
 }
 const t=[-1,0,-1,0]
 let y=1,step=[]
 for(let i=0;i<5;i++){y=4+weight(t,y,4,0)*(y-4);step.push(y)}
 assert.equal(step[0],2.125);assert.equal(step[4],4)
 console.log({layout,checked,step})
}
