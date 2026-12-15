// CPU reference for the RR guide. Run with node, no GPU or game required.
const assert = require("node:assert/strict");
const near = .05, bias = .000005;
const depth = z => near/z-bias;
function guide({mv, d, g, hits, dist, rotation, tx}) {
    const glass = g > d + 1e-6 && g <= 1 && d >= 0;
    if (glass) {
        const valid = hits.filter(([z,m]) => z>0 && z<10000 && m!==0xffffffff);
        if(valid.length<3) return mv;
        dist = Math.min(...valid.map(([z])=>z));
    }
    if (!(dist>0 && dist<10000 && d>=0 && d<=1)) return mv;
    const front = near/((glass?g:d)+bias);
    const opaque = rotation+tx*(d+bias)/near;
    const prev = rotation+tx/(front+dist);
    const w = Math.max(0, Math.min(1,1-4*(Math.abs(mv-opaque)-.125)));
    return mv+(prev-opaque)*w;
}
const scene={mv:3,d:depth(10),g:depth(4),hits:[16,17,18,19].map(x=>[x,1]),rotation:1,tx:20,dist:30};
assert.equal(guide(scene),2);
assert.equal(guide({...scene,g:depth(11)}),1.5);
assert.equal(guide({...scene,mv:4}),4);
assert.equal(guide({...scene,mv:1,tx:0}),1);
assert.equal(guide({...scene,mv:0,tx:0,rotation:0}),0);
assert.equal(guide({...scene,hits:[[16,1],[17,1],[1,0xffffffff],[NaN,1]]}),3);
assert.equal(guide({...scene,hits:[[16,1],[17,1],[18,1],[1,0xffffffff]]}),2);
assert.equal(guide({...scene,g:0,dist:NaN}),3);
assert.equal(guide({...scene,g:0,dist:0}),3);
for (let i=-1000;i<=1000;i++) {
    const tx=i/10, mv=1+tx/10;
    const v=guide({...scene,mv,tx});
    assert(Math.abs(v-(1+tx/20))<1e-10);
}
console.log("RR specular guide: 9 edge cases and 2001 translations passed");
