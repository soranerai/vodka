// From vodka-source run node profiles/ridge/tools/gi.cjs to verify, or
// pass --install-profile to refresh the checked-in profile from HLSL.
const fs=require('node:fs'), cp=require('node:child_process'), assert=require('node:assert/strict')
const {root,work,dxc,assembler,validator}=require('./context.cjs')
const {analyze,emit,manifest,dump}=require('../compute2/generate.cjs')
const {optimize}=require('./compute4.cjs')
const read=f=>fs.readFileSync(f,'utf8').replaceAll('\r','')
const sha=f=>require('node:crypto').createHash('sha256').update(fs.readFileSync(f)).digest('hex')
const files=[],csv=root+'compute2/inputs.csv'
let input=read(csv)
console.log(work)
for(const id of ['2dc364df5d3278b8','940c2635dc1312f4','34fb51b8a0312e82']){
    if(process.argv.includes('--history-only') && id!=='34fb51b8a0312e82')continue
    const base=root+'../iteration/'+id, f=work+id
    const raw=f+'.standard.dxil'
    cp.execFileSync(dxc,['-nologo','-T','cs_6_6','-E','main','-HV','2021','-O3','-Qstrip_reflect',base+'.compute.hlsl','-Fo',raw],{stdio:'inherit'})
    cp.execFileSync(validator,[raw,raw+'.check'])
    const ir=dump(raw), {rows,zero}=analyze(ir)
    emit(raw,id,'compute',rows,zero,ir)
    let line=manifest.at(-1), group='compute2', code=f+'.dxil'
    if(id==='2dc364df5d3278b8'){
        group='compute3'
        const fields=line.split(','),layout=fields[4].split(';')
        assert(layout.every(v=>v==='-'||v.endsWith(':r')))
        const {txt,saved}=optimize(dump(code),layout)
        console.log('Removed descriptor instructions',saved)
        files.push([raw,root+'compute/'+id+'.base.dxil'],[code,root+'compute/'+id+'.dxil'])
        fs.writeFileSync(f+'.final.ll',txt)
        code=f+'.final.dxil'
        cp.execFileSync(assembler,[f+'.final.ll',code])
        cp.execFileSync(validator,[code,code+'.check'])
        fields[4]=layout.join(';')
        line=fields.join(',')
    }else{
        const entry=input.split('\n').find(l=>l.startsWith(id+','))
        assert(entry.endsWith(',active'))
        input=input.replace(entry,[id,sha(raw),sha(code),'active'].join(','))
    }
    for(const dir of [group,'dispatch']){
        const existing=read(root+dir+'/manifest.csv').split('\n').find(l=>l.startsWith(id+','))
        assert.equal(line,existing)
    }
    files.push([raw,base+'.dxil'],[raw,root+group+'/'+id+'.base.dxil'],[code,root+group+'/'+id+'.dxil'])
    console.log(id,fs.statSync(raw).size,fs.statSync(code).size)
}
const refresh=process.argv.includes('--install-profile')
if(refresh){
    for(const [from,to] of files)fs.copyFileSync(from,to)
    fs.writeFileSync(csv,input)
}
for(const [from,to] of files)assert.equal(sha(from),sha(to),to)
assert.equal(input,read(csv))
