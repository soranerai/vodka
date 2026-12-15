// Call inside %2758 after %2771. Scheduled age, not proof of history validity.
// %ph_ok and %ph_age. Mask index is 4*x+y in the half-resolution 4x4 tile.
module.exports=function phase(src,compact=false){
 const [mask,x,y,sx,sy,hx,hy,equal]=compact?[153,60,61,523,525,558,562,557]:[159,62,63,537,539,574,578,573]
 const assert=require('node:assert/strict')
 assert(src.includes('%coverage = call i32 @dx.op.unaryBits.i32(i32 31, i32 %'+mask+')'))
 assert(src.includes('add i32 %'+hx+', %'+sx)&&src.includes('add i32 %'+hy+', %'+sy))
 assert(src.includes('%'+equal+' = fcmp oeq float'))
 const out=[],emit=(k,v)=>out.push('  %ph_'+k+' = '+v)
 // Exactly one of four supported patterns. A partial/subset mask must not qualify.
 for(let [i,m] of [0x0505,0x5050,0x0a0a,0xa0a0].entries())emit('m'+i,'icmp eq i32 %'+mask+', '+m)
 emit('a','or i1 %ph_m0, %ph_m1')
 emit('b','or i1 %ph_m2, %ph_m3')
 emit('c','or i1 %ph_m1, %ph_m3')
 emit('regular','or i1 %ph_a, %ph_b')
 emit('half','xor i1 %'+equal+', true')
 emit('ok','and i1 %ph_regular, %ph_half')
 emit('coarseX','select i1 %ph_c, i32 4, i32 0')
 emit('coarseY','select i1 %ph_b, i32 8, i32 0')
 for(let [axis,p,h,seed] of [['X',x,hx,sx],['Y',y,hy,sy]]){
 emit('seed'+axis,'and i32 %'+seed+', 1')
 emit('local'+axis,'xor i32 %'+p+', %'+h)
 emit('fine'+axis,'and i32 %ph_local'+axis+', 1')
 emit('tile'+axis,'and i32 %'+p+', 2')
 emit('high'+axis,'shl i32 %ph_tile'+axis+', '+(axis==='X'?1:2))
 }
 emit('sy','shl i32 %ph_seedY, 1')
 emit('ly','shl i32 %ph_fineY, 1')
 emit('nowLo','or i32 %ph_seedX, %ph_sy')
 emit('nowHi','or i32 %ph_coarseX, %ph_coarseY')
 emit('now','or i32 %ph_nowLo, %ph_nowHi')
 emit('slotLo','or i32 %ph_fineX, %ph_ly')
 emit('slotHi','or i32 %ph_highX, %ph_highY')
 emit('slot','or i32 %ph_slotLo, %ph_slotHi')
 emit('delta','sub i32 %ph_now, %ph_slot')
 emit('age','and i32 %ph_delta, 15')
 return out
}
