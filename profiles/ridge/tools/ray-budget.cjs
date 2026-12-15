// Rebuild the exact Ridge 6 Wave32 opaque ray budget variant. Run in vodka-source.
// node profiles/ridge/tools/ray-budget.cjs --test works without the SDK or game data.
const fs = require('node:fs')
const cp = require('node:child_process')
const crypto = require('node:crypto')
const assert = require('node:assert/strict')
const id = '03e3e26783a5799b'
const prefix = 'profiles/ridge/compute2/' + id + '.budget'
const variants = [
    { stem: prefix, digest: '4e93e43d71049d3bc4f241d25ebc0d44bd90086d99636cc36fedcc8b7d9d4f27',
      half: 82, valid: 195, mask: 368, mode: 843,
      anchors: ['%82 = fcmp olt float %59, %81', '%195 = and i1 %194, %164',
        '%368 = select i1 %195, i32 %367, i32 %289', '%843 = phi i32 [ %727, %839 ], [ %838, %836 ]'] },
    { stem: prefix + '-11316', digest: '03cffd2e5dcaac0813ab0113bd681d16e19780de3211be7f0f29a9fd490f4926',
      half: 81, valid: 149, mask: 340, mode: 754,
      anchors: ['%81 = fcmp olt float %58, %80', '%148 = or i1 %147, %146',
        '%149 = xor i1 %148, true', '%340 = select i1 %148, i32 %264, i32 %339',
        '%754 = phi i32 [ %655, %751 ], [ %750, %748 ]'] },
]
const sha = b => crypto.createHash('sha256').update(b).digest('hex')

function eligible(tag, opaque, half, valid, mode) {
    return opaque && half && valid && tag === 34 && mode === 0
}
function active(mode, x, y, phase) {
    const a = (x + (phase >>> 2)) & 1, b = (y + (phase >>> 3)) & 1
    return [!(a || b), a === b, !!(a || b), true][mode]
}
function test() {
    let checks = 0
    for (let tag = 0; tag < 64; ++tag) for (let flags = 0; flags < 8; ++flags)
    for (let mode = 0; mode < 4; ++mode) for (let phase = 0; phase < 16; ++phase) {
        const promote = eligible(tag, flags & 1, flags & 2, flags & 4, mode)
        const word = ((tag << 26) | ((phase & 3) << 24) | 0x7fdffe)
        assert.equal(!!promote, (word & -67108864) === -2013265920 && flags === 7 && mode === 0)
        let before = 0, after = 0
        for (let y = 0; y < 8; ++y) for (let x = 0; x < 8; ++x) {
            const a = active(mode, x, y, phase)
            const b = active(promote ? 1 : mode, x, y, phase)
            assert(!a || b)
            if (!promote) assert.equal(a, b)
            before += +a
            after += +b
            ++checks
        }
        assert.equal(after, promote ? 32 : before)
        assert(after <= 64)
    }
    console.log('Ray budget cases passed:', checks)
}
function part(blob, name) {
    for (let n = 0; n < blob.readUInt32LE(28); ++n) {
        const i = blob.readUInt32LE(32 + 4*n)
        if (blob.toString('ascii', i, i+4) === name)
            return blob.subarray(i+8, i+8+blob.readUInt32LE(i+4))
    }
    throw Error('Missing ' + name)
}
function build(input) {
    const base = fs.readFileSync(input)
    const variant = variants.find(v => v.digest === sha(base))
    assert(variant, 'Unexpected ray budget translation')
    const { stem, half, valid, mask, mode, anchors } = variant
    const dxc = process.env.DXC || 'C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
    process.env.DXC = dxc
    const dx = 'target/ridge-tools/dxil.exe', tmp = 'target/ridge-tools/ray-budget'
    const dump = file => cp.execFileSync(dxc,['-dumpbin', file],{encoding:'utf8'}).replaceAll('\r','')
    const src = dump(input)
    const pivot = '  %' + (mode+1) + ' = icmp eq i32 3, %' + mode
    for (const text of ['%27 = icmp eq i32 %26, 0', ...anchors, pivot]) assert(src.includes(text), text)
    // Keep the original in-bounds check, forced casts, all other modes, the
    // same bin allocation and the same mask writer. Each lane still emits
    // at most one record. Ignore both subpixel bits when testing the class.
    const logic = [
        '%ridge.tag = and i32 %' + mask + ', -67108864',
        '%ridge.mirror = icmp eq i32 %ridge.tag, -2013265920',
        '%ridge.sparse = icmp eq i32 %' + mode + ', 0',
        '%ridge.opaque = and i1 %27, %' + half,
        '%ridge.active = and i1 %ridge.opaque, %' + valid,
        '%ridge.candidate = and i1 %ridge.mirror, %ridge.sparse',
        '%ridge.promote = and i1 %ridge.active, %ridge.candidate',
        '%ridge.budget = select i1 %ridge.promote, i32 1, i32 %' + mode,
    ]
    const offset = src.indexOf(pivot)
    const rest = src.slice(offset)
    const uses = new RegExp('%'+mode+'\\b', 'g')
    assert.equal(rest.match(uses).length, 4)
    const patched = src.slice(0,offset) + '  '+logic.join('\n  ')+'\n'+rest.replace(uses,'%ridge.budget')
    fs.writeFileSync(tmp+'.ll',patched)
    cp.execFileSync(dx,[tmp+'.ll',tmp+'.dxil'])
    cp.execFileSync(dx,[tmp+'.dxil',tmp+'.check'])
    const next = fs.readFileSync(tmp+'.dxil')
    assert(next.equals(fs.readFileSync(tmp+'.check')))
    for (const tag of ['SFI0','ISG1','OSG1','PSV0']) assert(part(base,tag).equals(part(next,tag)),tag)
    const result = dump(tmp+'.dxil')
    for (const op of ['atomicrmw ', 'call void @dx.op.textureStore', 'call void @dx.op.barrier'])
        assert.equal(result.split(op).length,src.split(op).length,op)
    assert(result.includes('-2013265920'))
    fs.writeFileSync(stem+'-base.dxil',base)
    fs.writeFileSync(stem+'.dxil',next)
    console.log(id,base.length,next.length,sha(next))
}
test()
if (!process.argv[2]) for (const v of variants) build(v.stem+'-base.dxil')
else if (process.argv[2] !== '--test') build(process.argv[2])
