// Smoke check the two optimized Windows executables without opening a device.
// Run with the gameplay executable first, then the diagnostics executable.
const fs = require('node:fs')
const path = require('node:path')
const assert = require('node:assert/strict')
assert.equal(process.argv.length, 4, 'expected vodka.exe and vodka-diagnostics.exe')

// Use runtime markers. Some switch names are also embedded in the cache
// manifest, even when the code that would read them is compiled out.
const probes = [
    'ridge-ray-budget-v1', 'Ridge NGX F8', 'Ridge specular motion frame=',
    'LARP_RECORD_POOL_MB', 'ridge_window seq=', 'LARP_RIDGE_REPLAY',
    'LARP_CPU_REPLAY', 'LARP_RIDGE_TRACE', 'LARP_RIDGE_REPORT',
]
const rendering = [
    'Ridge ray budget: opaque checker selected', 'GBuffer.SpecularMvec',
    'Texture2D<uint> rayMask', 'LARP_ITER_TEMPORAL', 'LARP_RIDGE_WAVE6',
]
const variants = [
    '03e3e26783a5799b.budget.dxil', '03e3e26783a5799b.budget-11316.dxil',
    '65de113e23fa4fdd.phase.dxil', '117143a278e9a631.bent.dxil',
    'ab5455fc6abb804f.depth.dxil', '71883e40620a567a.base.dxil',
    '34992f2b65a789a5.base.dxil',
]
function check(file, diagnostics) {
    const exe = fs.readFileSync(file)
    assert.equal(exe.toString('ascii', 0, 2), 'MZ', file)
    for (const tag of probes)
        assert.equal(exe.includes(tag), diagnostics, file + ' / ' + tag)
    for (const tag of rendering)
        assert(exe.includes(tag), file + ' / ' + tag)
    for (const variant of variants) {
        const shader = fs.readFileSync(path.join(__dirname, '..', 'compute2', variant))
        assert(exe.includes(shader), file + ' / ' + variant)
    }
    console.log(path.basename(file), exe.length, 'bytes, diagnostics', diagnostics)
}
check(process.argv[2], false)
check(process.argv[3], true)
