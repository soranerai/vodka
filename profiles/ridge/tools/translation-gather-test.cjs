// Run from target/ridge6/integration with the archived glass capture.
// Synthetic offsets over real t1+9 values. Does not infer per-pixel validity masks.
const fs=require('node:fs'),assert=require('node:assert/strict')
const {parse,read}=require(process.cwd()+'/ridge-f8-read.cjs')
const dir='../../../../vodka-070-ridge6/logs/',base=dir+'ridge-f8-36452-1797290557077-'
const rows=parse(...['index','packs'].map(k=>fs.readFileSync(base+k+'.txt','utf8'))).filter(t=>t.program.endsWith('89a5'))
const ir=fs.readFileSync('diff-live-alpha-test.ll','utf8')
for (let s of ['%1752 = fmul fast float %1742, %1735','%1778 = fmul fast float %1747, %1735','%1783 = fmul fast float %1777, %1742','%1788 = fmul fast float %1747, %1777','%1935 = fdiv float 1.000000e+00, %1931','%r_sum = call i32 @dx.op.waveActiveOp.i32(i32 119, i32 %r_vote, i8 0, i8 1)'])assert(ir.includes(s),s)
let votes=0
for(let active=0;active<=32;active++)for(let changes=0;changes<=active;changes++)
for(let flat=0;flat<=active;flat++)for(let lost=0;lost<=flat;lost++){
  let sum=0
  for(let i=0;i<active;i++)sum+=((i<changes?4096:0)|(i<flat?64+(i<lost?1:0):0))
  assert.equal(sum<65536,changes<16)
  assert.equal((sum&4095)>=2064,flat===32&&lost>=16)
  votes++
}
let pairs=0,partial=0,single=0,dark=0,frames=0,peak=0,empty=0
const center={pairs:0,partial:0,single:0,empty:0,peak:0}
for(let e of rows){
 const v=e.views.find(t=>t.place==='compute t1+9 srv'&&t.file)
 if(!v)continue
 assert.equal(v.fmt,42)
 const [X,Y,w,h]=v.box.split(',').map(Number),b=read(dir,v.file)
 const get=(x,y)=>b.readUInt32LE((y-Y)*v.file.pitch+4*(x-X))
 const green=q=>((q>>>9)&511)*2**((q>>>27)-24)
 frames++
 for(let y=Y;y<Y+h-1;y++)for(let x=X;x<X+w-1;x++){
   const q=[get(x,y+1),get(x+1,y+1),get(x+1,y),get(x,y)]
   const valid=q.filter(Boolean).length
   if(x>=724&&x<744&&y>=420&&y<450){
     center.pairs++
     center.partial+=+(valid>0&&valid<4)
     center.empty+=+(valid===0)
     if(valid===1){center.single++;center.peak=Math.max(center.peak,green(q.find(Boolean)))}
   }
   pairs++
   partial+=+(valid>0&&valid<4)
   empty+=+(valid===0)
   single+=+(valid===1)
   if(valid===1)peak=Math.max(peak,green(q.find(Boolean)))
   if(!q.some(Boolean))continue
   const u=(x%17+.5)/17,vv=(y%19+.5)/19
   const a=q.map(green)
   const w=[(1-u)*vv,u*vv,u*(1-vv),(1-u)*(1-vv)]
   const value=a.reduce((s,n,i)=>s+w[i]*n,0)
   const reference=(1-vv)*((1-u)*a[3]+u*a[2])+vv*((1-u)*a[0]+u*a[1])
   assert(Math.abs(reference-value)<1e-10*Math.max(1,value))
   if(q.some(z=>z!==0&&green(z)===0))dark++
 }
}
assert(pairs>0)
console.log({votes,frames,pairs,partial,empty,single,peak,dark,center})
