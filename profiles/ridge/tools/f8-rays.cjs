// node profiles/ridge/tools/f8-rays.cjs path/to/ridge-f8-...-index.txt
// Only attribute changes on paired UAV copies of the actual 6338 input.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const index = process.argv[2]
function summary(read, x, y, w, h) {
    let active=0, gap=0, independent=0
    const parity = [0,0,0,0]
    for (let j=y;j<y+h;++j) for (let i=x;i<x+w;++i) {
        const tag = read(i,j) >>> 26
        if (tag === 34) { ++active; ++parity[(i&1)+2*(j&1)] }
        if (tag === 42) ++gap
        if (tag === 34 || tag === 42) ++independent
    }
    return {active,gap,parity,ratio:independent ? +(active/independent).toFixed(4) : null}
}
function same(a,b) { return a && b && a.host===b.host && a.resource===b.resource && a.fmt===b.fmt }
function diff(a,b) {
    if (!same(a,b) || !a.get || !b.get || a.box.join()!==b.box.join()) return null
    const [x,y,w,h]=a.box
    let changes=0
    for (let j=y;j<y+h;++j) for (let i=x;i<x+w;++i) changes+=+(a.get(i,j)!==b.get(i,j))
    return changes
}
if (index==='--test') {
    const a=summary((x,y)=>((x+y)%2 ? 42:34)<<26,1,1,8,8)
    assert.deepEqual(a,{active:32,gap:32,parity:[16,0,0,16],ratio:0.5})
    const p={resource:1,host:2,fmt:26,get:(x,y)=>x+y,box:[2,4,4,2]}
    assert.equal(diff(p,{...p,get:()=>7}),6)
    assert.equal(diff(p,{...p,host:3}),null)
    assert.equal(diff(p,{...p,get:null}),null)
    console.log('F8 ray masks, alias checks and paired writes passed')
    process.exit()
}
assert(index && /-index\.txt$/.test(index))
const dir=path.dirname(index), files=new Map(), frames=new Map()
for (const line of fs.readFileSync(index.replace(/index\.txt$/,'packs.txt'),'utf8').split(/\r?\n/)) {
    const [key,pack,...data]=line.split(' ')
    if (!key.endsWith('.prb')) continue
    const [offset,length,w,h,format,pitch,rows]=data.map(Number)
    // The local lighting probe also saves 3D arrays with a UINT format.
    // The ray mask and radiance in this comparison are plain 2D views.
    if (![26,42].includes(format) || rows!==h) continue
    assert(/^ridge-f8-\d+-\d+-pack-\d+\.bin$/.test(pack))
    assert(offset>=0 && w>0 && h===rows && pitch>=4*w && length===pitch*h && length<=32*1024*1024)
    files.set(key,{pack,offset,length,w,h,format,pitch})
}
function load(v) {
    if (!v || v.get) return v
    const f=files.get(v.key)
    if (!f || f.format!==v.fmt || f.w!==v.box[2] || f.h!==v.box[3]) return v
    const fd=fs.openSync(path.join(dir,f.pack),'r'), bytes=Buffer.alloc(f.length)
    try { assert.equal(fs.readSync(fd,bytes,0,f.length,f.offset),f.length) }
    finally { fs.closeSync(fd) }
    v.get=(i,j)=>bytes.readUInt32LE((j-v.box[1])*f.pitch+(i-v.box[0])*4)
    return v
}
let row
for (const line of fs.readFileSync(index,'utf8').split(/\r?\n/)) {
    if (line.startsWith('exec ')) {
        row=null
        const m=line.match(/^exec (\d+) frame (\d+) submission (\d+) list-in-submission (\d+) list \d+ pos (\d+) .*? program compute:([a-f0-9]+) what /)
        if (!m || !/ridge-ray-|ridge-specular-v1/.test(line)) continue
        const [,id,frame,submit,list,pos,hash]=m
        row={id:+id,frame:+frame,submit:+submit,list:+list,pos:+pos,hash,views:[]}
        if (!frames.has(row.frame)) frames.set(row.frame,[])
        frames.get(row.frame).push(row)
    }
    if (!row || !line.startsWith('  copy ')) continue
    const m=line.match(/^  copy (.*?) role (in|out) place (.*?) resource (\S+) host (\S+) format (26|42) footprint \d+ size \S+ box ([\d,]+)/)
    if (!m) continue
    const [,source,role,place,resource,host,fmt,box]=m
    row.views.push({role,place,resource,host,fmt:+fmt,box:box.split(',').map(Number),key:source.startsWith('file ')?source.slice(5):null})
}
const table=[], writers=new Map()
for (const [frame,rows] of frames) {
    rows.sort((a,b)=>a.submit-b.submit||a.list-b.list||a.pos-b.pos)
    const prep=rows.find(e=>e.hash==='63381c3250b287fa')
    const resolve=rows.find(e=>e.hash==='71883e40620a567a')
    if (!prep || !resolve) continue
    const mask=load(resolve.views.find(v=>v.place==='compute t1+6 srv'))
    const color=prep.views.find(v=>v.place==='compute t1+8 srv')
    if (!mask?.get || !color) continue
    const s=summary(mask.get,...mask.box)
    const r={frame,active:s.active,gaps:s.gap,fraction:s.ratio,parity:s.parity.join('/'),
        budgetChanges:null,paired:0,missing:0,changedPasses:0}
    for (const e of rows) {
        if (e===prep) break
        for (const out of e.views.filter(v=>v.role==='out')) {
            if (!same(out,color) && !(same(out,mask)&&e.hash==='03e3e26783a5799b')) continue
            const input=e.views.find(v=>v.role==='in'&&v.place===out.place&&same(v,out))
            const count=diff(load(input),load(out))
            if (same(out,mask)) {r.budgetChanges=count; continue}
            if (count===null) {++r.missing; continue}
            ++r.paired
            if (!count) continue
            ++r.changedPasses
            const key=[e.hash,out.place].join(' ')
            writers.set(key,(writers.get(key)||0)+count)
        }
    }
    table.push(r)
}
assert(table.length,'No complete opaque reflection masks in this capture')
console.table(table)
console.log('Changed packed pixels by observed pass, including repeated writes')
console.table([...writers].sort((a,b)=>b[1]-a[1]).map(([pass,changes])=>({pass,changes})))
if (!table.some(r=>r.paired)) console.log('No paired colour writes captured. No attribution possible.')
