// Execute the emitted integer phase decoder for both shader layouts.
const fs = require('node:fs')
const assert = require('node:assert/strict')
const phase = require('./alpha-phase.cjs')
const masks = [0x0505, 0x5050, 0x0a0a, 0xa0a0]
for (const compact of [false, true]) {
  const src = fs.readFileSync('target/ridge-tools/alpha-'+Number(compact)+'.ll','utf8')
  const code = phase(src,compact)
  assert(src.includes(code.join('\n')))
  const registers = compact ? [153,60,61,523,525,558,562,557] : [159,62,63,537,539,574,578,573]
  const operations = {and:'&', or:'|', xor:'^', shl:'<<', sub:'-', icmp:'==='}
  const lines=code.map(line=>{
    const [out,right]=line.trim().replaceAll('%','v').split(' = ')
    const [op,...terms]=right.replace('icmp eq','icmp').replace(/i(?:32|1) /g,'').replaceAll(',','').split(' ')
    if(op==='select')return 'const '+out+'='+terms[0]+'?'+terms[1]+':'+terms[2]
    assert(Object.hasOwn(operations,op))
    return 'const '+out+'='+terms[0]+operations[op]+terms[1]
  })
  const decode=new Function(...registers.map(i=>'v'+i),lines.join('\n')+'\nreturn [vph_ok,vph_age]')
  const bindings=compact?[599,1992,1669,1670,2648,2647,50,51,1695]:[615,2012,1687,1688,2672,2671,52,53,1713]
  const block=src.slice(src.indexOf('  %r_hit ='),src.indexOf('  %r_age =')).trim()
  assert(block.includes('%r_protect ='))
  const guardCode=block.split('\n').map(line=>{
    const [out,right]=line.trim().split('  ;')[0].replaceAll('%','v').split(' = ')
    const [op,...terms]=right.replace('call float @dx.op.tertiary.f32(i32 46, ','mad ').replace(')','')
      .replace(/(?:float|i1|i32) /g,'').replaceAll(',','').split(' ')
    if(op==='mad')return 'const '+out+'='+terms[0]+'*'+terms[1]+'+'+terms[2]
    const cmp=op==='fcmp'||op==='icmp'
    const sign=cmp?({ogt:'>',olt:'<',oeq:'===',ne:'!=='})[terms.shift()]:({and:'&',fmul:'*',fsub:'-'})[op]
    assert(sign)
    return 'const '+out+'='+terms.join(sign)
  })
  const guard=new Function(...bindings.map(i=>'v'+i),'vr_len2','vph_ok','vph_age','vr_contrast','vr_quiet','vr_selected',
    guardCode.join('\n')+'\nreturn Boolean(vr_protect)')
  const inputs=[10,0,.5,.5,.5,.5,1488,832,true,0,true,7,true,true,true]
  assert(guard(...inputs))
  // Follow the emitted SSA joins even when both UV candidates coincide.
  function phi(name,pred,prior){
    const line=src.split('\n').find(l=>l.startsWith('  %r_'+name+' = phi i1 '))
    const arg=line.match(new RegExp('\\[ (\\S+), %'+(pred-(compact?24:0))+' \\]'))[1]
    return arg==='true'||(arg!=='false'&&prior)
  }
  for(const a of [2063,2356,2355,2337])for(const b of [2061,2357])
    for(const c of [2669,2668,2667,2666,2648])for(const invalid of [0,1]){
      const sample=inputs.slice()
      sample[14]=phi('selected',c,phi('second',b,phi('first',a,false)))
      sample[1]=invalid
      assert.equal(guard(...sample),!invalid&&c!==2648&&(b===2061||a!==2337))
    }
  for(const [index,value] of [[0,0],[0,10000],[0,NaN],[1,1],[2,.51],[3,.49],[8,false],[9,1/64],[10,false],[11,0],[12,false],[13,false]]){
    const other=inputs.slice()
    other[index]=value
    assert(!guard(...other))
  }
  for(let m=0;m<65536;m++)assert.equal(Boolean(decode(m,0,0,0,0,0,0,false)[0]),masks.includes(m))
  for(let now=0;now<16;now++)for(let x=0;x<8;x++)for(let y=0;y<8;y++){
    for(let hash=0;hash<4;hash++){
      const inputs=[masks[now>>2],x,y,now&1,now>>1&1,hash&1,hash>>1]
      const target=(((x&1)+2*(y&1))^hash)+2*(x&2)+4*(y&2)
      const [ok,age]=decode(...inputs,false)
      assert(ok && age===((now-target+16)%16))
      assert(!decode(...inputs,true)[0])
    }
  }
}
for(let changes=0;changes<=32;changes++)for(let flat=0;flat<=32;flat++)for(let lost=0;lost<=flat;lost++){
  const sum=4096*changes+64*flat+lost
  assert.equal((sum&4095)>=2064,flat===32&&lost>=16)
  assert.equal(sum<65536,changes<16)
}
console.log('Verified both phase decoders, all masks, full-resolution bypass and Wave32 vote packing')
