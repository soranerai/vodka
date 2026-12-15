// Run from the directory containing the DXC -dumpbin listings.
// Interpret the first two-component filter weight in Alpha, with LDS and
// offsets supplied at the slice boundary. No game, driver or GPU needed.
const fs = require('node:fs'), assert = require('node:assert/strict')
const f = Math.fround, h = Math.f16round
const bytes = new DataView(new ArrayBuffer(4))
function unpack(v) { bytes.setUint16(0,v); return bytes.getFloat16(0) }
function pack(x) { bytes.setFloat16(0,x); return bytes.getUint16(0) }
const op = {
  and:(a,b)=>a&b, or:(a,b)=>a|b, lshr:(a,b)=>a>>>b, shl:(a,b)=>a<<b,
  fadd:(a,b)=>f(a+b), fmul:(a,b)=>f(a*b), fdiv:(a,b)=>f(a/b),
  'tertiary.f32':(a,b,c)=>f(a*b+c), legacyF32ToF16:pack, legacyF16ToF32:unpack
}
function slice(label,start,end,x,y,k) {
  const text=fs.readFileSync('diff-'+label+'-alpha-test.ll','utf8')
  const s=new Map([...text.matchAll(/^  %(\d+) = ([^;\n]+)/gm)].map(m=>[+m[1],m[2].trim()]))
  assert.match(s.get(start),/^load i32, i32 addrspace\(3\)/)
  assert.match(s.get(k),/legacyF16ToF32\(i32 131, i32 17664\)/)
  assert.match(s.get(k+1),/legacyF16ToF32\(i32 131, i32 15360\)/)
  const code=[]
  for(let i=start+1;i<=end;i++){
    const line=s.get(i)
    const call=line.match(/^call (?:i32|float) @dx\.op\.([\w.]+)\(i32 (?:130|131|46), (.*)\)$/)
    const m=call||line.match(/^(\w+) (?:fast )?(?:float|i32) (.*)$/)
    assert(m && op[m[1]],line)
    const args=m[2].split(', ').map(a=>a.replace(/^(float|i32) /,'')).map(a=>{
      if(a.startsWith('%')){
        const j=Number(a.slice(1))
        assert((j>=start&&j<i)||[x,y,k,k+1].includes(j),line)
        return r=>r[j]
      }
      const n=Number(a);assert(Number.isFinite(n));return ()=>n
    })
    const run=op[m[1]]
    code.push(r=>{r[i]=run(args[0](r),args[1]?.(r),args[2]?.(r))})
  }
  const r=new Float64Array(end+1)
  r[k]=unpack(17664);r[k+1]=1
  return (a,b,u,v)=>{
    r[start]=pack(a)|(pack(b)<<16); r[x]=-u;r[y]=-v
    for(const inst of code)inst(r)
    return r[end]
  }
}
const orig=slice('orig',730,740,655,658,659)
const guard=slice('guard',730,767,655,658,659)
const live=slice('live',798,808,723,726,727)
// Independent round-to-nearest-even reference for each half operation.
// Also compare to a smooth, unquantized weight for the same half inputs.
function reference(a,b,u,v){
  const x=h(a-u),y=h(b-v)
  const d=h(h(x*x)+h(y*y))
  return h(f(1/h(f(d*5+1))))
}
let n=0, mismatch=0, changed=0, maxError=0
let peak=[0,0], rms=[0,0], last
for(let j=0;j<64;j++){
  const a=h((j%8)/8),b=h((j>>3)/8)
  for(let i=0;i<=1024;i++){
    const u=h(i/1024),v=h((i+1)/2048)
    const inputs=[a,b,u,v]
    const before=orig(...inputs), after=guard(...inputs), ref=reference(...inputs)
    assert.equal(before,live(...inputs))
    assert.equal(after,ref)
    mismatch+=+(before!==ref)
    changed+=+((before>=.5)!==(after>=.5))
    maxError=Math.max(maxError,Math.abs(before-ref))
    const smooth=1/(1+5*((a-u)**2+(b-v)**2))
    const err=[before-smooth,after-smooth]
    for(let k=0;k<2;k++){
      rms[k]+=err[k]**2
      if(i) peak[k]=Math.max(peak[k],Math.abs(err[k]-last[k]))
    }
    last=err;n++
  }
}
console.log({n,mismatch,changedAtSyntheticHalfThreshold:changed,maxError,rms:rms.map(x=>Math.sqrt(x/n)),peakStepError:peak})

// Real camera jitter, synthetic tap positions and contrast. Apply the same
// grid offsets to both functions so that only precision changes.
if (fs.existsSync('mat128.bin')) {
  const buf=fs.readFileSync('mat128.bin')
  assert.equal(buf.length%488,0)
  let worst=0, step=0, samples=0
  for(let j=0;j<256;j++){
    const cx=h((j%16)/16), cy=h((j>>4)/16)
    let prev
    for(let b=0;b<buf.length;b+=488){
      const dx=f(buf.readFloatLE(b+96)*744),dy=f(buf.readFloatLE(b+100)*-416)
      assert(Math.abs(dx)<=.5&&Math.abs(dy)<=.5)
      const u=f(cx-dx),v=f(cy-dy)
      function edge(weight){
        const w=[[0,0],[1,0],[0,1],[1,1]].map(([x,y])=>weight(x,y,u,v))
        return (w[1]+w[3])/(w[0]+w[1]+w[2]+w[3])
      }
      const delta=edge(guard)-edge(live)
      worst=Math.max(worst,Math.abs(delta))
      if(prev!==undefined)step=Math.max(step,Math.abs(delta-prev))
      prev=delta;samples++
    }
  }
  console.log({samples,frames:buf.length/488,worst,step})
}
