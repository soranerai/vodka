// node profiles/ridge/tools/f8-mask.cjs <ridge-f8-...-index.txt>
// Track R8 across named shader writes in submission order, excluding row padding.
// A gap reports a difference, never attributes it to the last observed writer.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
const index = process.argv[2]
assert(index && /-index\.txt$/.test(index))
const folder = path.dirname(index)
const packs = new Map()
for (const line of fs.readFileSync(index.replace(/index\.txt$/, 'packs.txt'), 'utf8').split(/\r?\n/)) {
    const [file, pack, ...fields] = line.split(' ')
    if (!file.endsWith('.prb')) continue
    const [offset, length, w, h, format, pitch, rows] = fields.map(Number)
    if (![60,61,62].includes(format)) continue
    assert(/^ridge-f8-\d+-\d+-pack-\d+\.bin$/.test(pack))
    assert(length === pitch * rows && pitch >= w && h === rows && length <= 32*1024*1024)
    packs.set(file, {pack, offset, length, w, h, pitch})
}
function read(v) {
    const f = packs.get(v.file)
    if (!f || f.w !== v.w || f.h !== v.h) return
    const b = Buffer.alloc(f.length)
    const fd = fs.openSync(path.join(folder, f.pack), 'r')
    try { assert.equal(fs.readSync(fd, b, 0, f.length, f.offset), f.length) }
    finally { fs.closeSync(fd) }
    return {b, pitch:f.pitch}
}
function compare(a,b) {
    if (!a || !b || a.box !== b.box) return
    const l=read(a), r=read(b)
    if (!l || !r) return
    let changed=0, large=0
    for (let y=0;y<a.h;++y) for (let x=0;x<a.w;++x) {
        const d=Math.abs(l.b[y*l.pitch+x]-r.b[y*r.pitch+x])
        changed += +(d>0)
        large += +(d>100)
    }
    return [changed,large]
}
let event
const frames=new Map()
for (const line of fs.readFileSync(index,'utf8').split(/\r?\n/)) {
    if (line.startsWith('exec ')) {
        const m=line.match(/^exec (\d+) frame (\d+) submission (\d+) list-in-submission (\d+) list \d+ pos (\d+) .*? program (\S+)/)
        assert(m)
        const [,id,frame,sub,list,pos,program]=m
        event={id:+id,sub:+sub,list:+list,pos:+pos,program,views:[],constants:0}
        if(!frames.has(frame))frames.set(frame,[])
        frames.get(frame).push(event)
    } else if (line.startsWith('  constants ') && event) {
        event.constants++
    } else if (line.startsWith('  copy ') && event) {
        const m=line.match(/^  copy (.+?) role (in|out) place (.+?) resource (\S+) host (\S+) format (\d+) .*? box (\d+,\d+,(\d+),(\d+)) /)
        assert(m)
        const [,source,role,place,resource,host,fmt,box,w,h]=m
        if (![60,61,62].includes(+fmt) && !event.program.endsWith('34992f2b65a789a5')) continue
        event.views.push({file:source.startsWith('file ')?source.slice(5):'',role,place,key:resource+' '+host,box,w:+w,h:+h})
    }
}
const totals=new Map()
function add(name, pair) {
    if (!totals.has(name)) totals.set(name,{events:0,matched:0,changed:0,large:0})
    const t=totals.get(name)
    t.events++
    if (pair) {t.matched++; t.changed+=pair[0]; t.large+=pair[1]}
}
let consumers=0
for(const events of frames.values()) {
    events.sort((a,b)=>a.sub-b.sub||a.list-b.list||a.pos-b.pos)
    for (const [i,e] of events.entries()) {
        if (e.program.endsWith('34992f2b65a789a5') || e.program.endsWith('34fb51b8a0312e82')) {
            add(e.program+' constant ranges '+e.constants)
            for (const v of e.views) if (['compute t0+86 srv','compute t0+94 srv','compute t1+3 srv'].includes(v.place))
                add(v.place+' '+(v.file?'recorded':'unavailable'))
        }
        if(!e.program.endsWith('1cd9bc634417a981')) continue
        const src=e.views.find(v=>v.place==='pixel t0+95 srv')
        if(!src) continue
        consumers++
        let last,writer
        for(const op of events.slice(0,i)) {
            const out=op.views.find(v=>v.key===src.key && v.role==='out')
            if(!out) continue
            const input=op.views.find(v=>v.key===src.key && v.role==='in')
            if(last)add('gap '+writer+' to '+op.program,compare(last,input))
            add('write '+op.program,compare(input,out))
            last=out
            writer=op.program
        }
        add('gap '+(writer||'unknown')+' to lighting',compare(last,src))
    }
}
console.log({consumers})
console.table(Object.fromEntries(totals))
