const fs=require('fs'),cp=require('child_process'),crypto=require('crypto'),assert=require('assert')
const path=require('path')
const dxc='C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64/dxc.exe'
const dxil='../../ridge-tools/dxil.exe'
const dir=fs.existsSync(path.join(__dirname,'../../../target/ridge6/integration'))?path.resolve(__dirname,'../../../target/ridge6/integration'):__dirname
const src=process.argv[2]?path.resolve(process.argv[2]):path.join(dir,fs.readdirSync(dir).find(s=>s.includes('fixture_ab5455fc6abb804f')&&s.endsWith('_Cs.dxil')))
process.chdir(dir)
const hash=p=>crypto.createHash('sha256').update(fs.readFileSync(p)).digest('hex')
assert.equal(hash(src),'5f8d2ae4520879d405a28c2b9a8d68102ec294adb1aab03aebb471d7b019df9b')
const dump=p=>cp.execFileSync(dxc,['-dumpbin',p],{encoding:'utf8',maxBuffer:8000000}).replaceAll('\r','')
let ll=dump(src)
// Each branch reconstructs two emulated Wave64 lanes. Only replace forced black
// when all four depth tests failed. No ordinary sample is changed.
for(let [block,d,m,x,y,X,Y,z,empty,flag,act,target] of [[8529,8756,8777,190,194,8654,8670,8830,8994,8996,[8474,8476],8998],[19079,19302,19323,14091,14089,19204,19220,19368,19518,19520,[19029,19030],19522]]){
let lines=[],prev='%'+block
for(let i=0;i<2;i++){
 let n=0,key='ab'+block+'x'+i,emit=rhs=>{let s='%'+key+'v'+(++n);lines.push('  '+s+' = '+rhs);return s}
 let r=k=>'%'+(k+i),op=(s,a,b)=>emit(s+' '+a+', '+b),and=(a,b)=>op('and i1',a,b),all=(...v)=>v.reduce(and)
 let load=(k,u,v)=>{let ty='%dx.types.ResRet.'+k,src=emit('call '+ty+' @dx.op.textureLoad.'+k+'(i32 66, %dx.types.Handle %'+(k==='f32'?d:m)+', i32 0, i32 '+u+', i32 '+v+', i32 undef, i32 undef, i32 undef, i32 undef)');return emit('extractvalue '+ty+' '+src+', 0')}
 let depth=(u,v)=>emit('call float @dx.op.unary.f32(i32 6, float '+load('f32',u,v)+')')
 let a=all('%'+act[i],r(empty),r(flag))
 lines.push('  br i1 '+a+', label %'+key+'work, label %'+key+'end',key+'work:')
 let ox=(p,q)=>op('add i32',r(q),emit('select i1 '+emit('trunc i32 '+r(p)+' to i1')+', i32 1, i32 -1'))
 let u=ox(x,X),v=ox(y,Y),center=depth(r(X),r(Y))
 let farther=op('fcmp ogt float',r(z),op('fmul float',center,'1.125000e+00'))
 // OOB D3D texture loads return zero. The strict depth comparison
 // rejects zero taps. Reject the entire repair on any matching shadow.
 let good=[],safe=[]
 for(let [U,V] of [[u,r(Y)],[r(X),v],[u,v]]){
 let t=depth(U,V),word=load('i32',U,V),diff=emit('call float @dx.op.unary.f32(i32 6, float '+op('fsub float',t,r(z))+')')
 let match=op('fcmp olt float',op('fmul float',diff,'6.400000e+01'),t),lit=op('icmp eq i32',op('and i32',word,8447),255)
 good.push(emit('zext i1 '+match+' to i32'));safe.push(emit('select i1 '+match+', i1 '+lit+', i1 true'))
 }
 let ok=all(farther,op('fcmp ogt float',center,'0.000000e+00'),op('icmp uge i32',good.reduce((p,q)=>op('add i32',p,q)),2),...safe)
 let val=emit('select i1 '+ok+', float 1.000000e+00, float 0.000000e+00')
 lines.push('  br label %'+key+'end',key+'end:')
 let value=emit('phi float [ 0.000000e+00, '+prev+' ], [ '+val+', %'+key+'work ]')
 let pattern='  '+r(target)+' = select i1 '+r(flag)+', float 0.000000e+00,'
 assert(ll.includes(pattern));ll=ll.replace(pattern,pattern.replace('0.000000e+00',value));prev='%'+key+'end'
}
ll=ll.replaceAll(', %'+block+' ]',', '+prev+' ]').replace('  %'+target+' =',lines.join('\n')+'\n  %'+target+' =')
}
fs.writeFileSync('ab-depth.ll',ll)
for(let [a,b] of [['.ll','.dxil'],['.dxil','.check']])cp.execFileSync(dxil,['ab-depth'+a,'ab-depth'+b],{env:{...process.env,DXC:dxc},stdio:'inherit'})
assert.equal((dump("ab-depth.dxil").match(/call %dx.types.ResRet.f32 @dx.op.textureLoad.f32/g)||[]).length,(ll.match(/call %dx.types.ResRet.f32 @dx.op.textureLoad.f32/g)||[]).length)
let b=fs.readFileSync('ab-depth.dxil');console.log(b.length,crypto.createHash('sha256').update(b).digest('hex'))
