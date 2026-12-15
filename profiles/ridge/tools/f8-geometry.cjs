// node profiles/ridge/tools/f8-geometry.cjs <...-index.txt> [dx dy]
// Coordinates are offsets from render centre, in internal pixels.
// With no offsets, report the changed bounds over the complete saved band.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
function compare(a,b,x,y,w,h,pitch,point) {
  assert(a.length===b.length && pitch*h===a.length && w*4<=pitch)
  let left=w, top=h, right=-1, bottom=-1, count=0, sample
  for(let j=0;j<h;j++) for(let i=0;i<w;i++){
    const k=j*pitch+i*4
    if(a.readUInt32LE(k)===b.readUInt32LE(k)) continue
    count++
    left=Math.min(i,left); right=Math.max(i,right)
    top=Math.min(j,top); bottom=Math.max(j,bottom)
    if(point && i+x===point[0] && j+y===point[1]) sample=k
  }
  return {count,bounds:count?[x+left,y+top,x+right,y+bottom]:null,sample}
}

function scan(index,delta) {
  const dir=path.dirname(index), packs=new Map(), handles=new Map()
  assert(index.endsWith('-index.txt'))
  for(const row of fs.readFileSync(index.replace(/index.txt$/,'packs.txt'),'utf8').split(/\r?\n/)){
    const [key,name,off,len]=row.split(' ')
    if(!key.includes('ridge-')) continue
    assert(/^ridge-f8-\d+-\d+-pack-\d+\.bin$/.test(name))
    packs.set(key,{name,off:Number(off),len:Number(len)})
  }
  function load(v){
    const p=packs.get(v.name)
    if(!p) return null
    if(!handles.has(p.name)) handles.set(p.name,fs.openSync(path.join(dir,p.name),'r'))
    assert(p.len===v.h*v.pitch && p.len<=1024*1024)
    const b=Buffer.alloc(p.len)
    return fs.readSync(handles.get(p.name),b,0,b.length,p.off)===b.length?b:null
  }
  const ops=[]
  let e
  for(const line of fs.readFileSync(index,'utf8').split(/\r?\n/)){
    if(line.startsWith('exec ')){
      const m=line.match(/^exec (\d+) frame (\d+) submission (\d+) list-in-submission (\d+) list (\d+) pos (\d+) recorded-at-frame (\d+) program (\S+) what (.*) \| ridge-geometry (.*)$/)
      e=m?{id:+m[1],frame:+m[2],order:[+m[3],+m[4],+m[6]],list:+m[5],recorded:+m[7],shaders:m[8],draw:m[9],state:m[10],pairs:{},constants:[]}:null
      if(e) ops.push(e)
    }else if(e && line.includes(' constants place ')) e.constants.push(line.trim())
    else if(e && line.startsWith('  copy ')){
      const m=line.match(/^  copy (.*?) role (in|out) place (ridge-z|ridge-normal|ridge-motion) resource (\S+) host (\S+) format (\d+) footprint (\d+) size (\d+)x(\d+)x1 box (\d+),(\d+),(\d+),(\d+) pitch (\d+)/)
      if(!m) continue
      const [,src,role,label,resource,host,fmt,fp,W,H,x,y,w,h,pitch]=m
      ;(e.pairs[label]??={})[role]={name:src.replace(/^file /,''),resource,host,fmt,fp,W:+W,H:+H,x:+x,y:+y,w:+w,h:+h,pitch:+pitch}
    }
  }
  ops.sort((a,b)=>a.frame-b.frame || a.order[0]-b.order[0] || a.order[1]-b.order[1] || a.order[2]-b.order[2])
  const counts={draws:ops.length,pairs:0,missing:0,outside:0,changed:0,missingDraws:0}
  try {
    for(const {pairs,...op} of ops){
      if(!Object.keys(pairs).length) counts.missingDraws++
      for(const [label,pair] of Object.entries(pairs)){
        const v=pair.in,u=pair.out
        if(!v||!u||Object.keys(v).some(k=>k!=='name'&&v[k]!==u[k])){counts.missing++;continue}
        const point=delta&&[Math.floor(v.W/2)+delta[0],Math.floor(v.H/2)+delta[1]]
        if(point&&(point[0]<v.x||point[0]>=v.x+v.w||point[1]<v.y||point[1]>=v.y+v.h)){counts.outside++;continue}
        const a=load(v), b=load(u)
        if(!a||!b){counts.missing++;continue}
        counts.pairs++
        const {count,bounds,sample}=compare(a,b,v.x,v.y,v.w,v.h,v.pitch,point)
        if(!count || (point && sample===undefined))continue
        const value=buf=>label==='ridge-z'?buf.readFloatLE(sample):buf.readUInt32LE(sample).toString(16)
        counts.changed++
        console.log(JSON.stringify({...op,label,resource:v.resource,host:v.host,count,bounds,point,values:point&&[value(a),value(b)]}))
      }
    }
  } finally {for(const fd of handles.values())fs.closeSync(fd)}
  console.error(counts)
  if(!counts.pairs || counts.missing || counts.missingDraws)process.exitCode=2
}
if(process.argv[2]==='--test'){
  const a=Buffer.alloc(512),b=Buffer.from(a)
  b.writeFloatLE(.25,260);b.writeFloatLE(.5,128)
  assert.deepEqual(compare(a,b,20,30,3,2,256,[21,31]),{count:1,bounds:[21,31,21,31],sample:260})
  assert.equal(compare(a,b,20,30,3,2,256,[22,31]).sample,undefined)
  assert.equal(compare(b,b,20,30,3,2,256).count,0)
  assert.throws(()=>compare(a,b,0,0,3,2,8))
  console.log('Depth, coordinates, unchanged pixels, padded rows and invalid footprints OK')
}else{
  const args=process.argv.slice(3).map(Number)
  assert(!args.length||args.length===2&&args.every(Number.isInteger))
  scan(process.argv[2],args.length?args:null)
}
