"""SM120 indexed PTX generated from the 24 submitted records vs an independent C11 oracle.
Only paired input addresses and signed result semantics are part of this adapter.
"""
import hashlib,ctypes as c,os,time,sys,shutil,subprocess,tempfile,json,contextlib
from pathlib import Path
import numpy as np
from scalar import context,require,I,U,P,D,SIZE,out,PTXAS_SHA,ROOT
from hashlib import sha256
PAD=256
WIDTH=1<<16
ROWS=64
N=WIDTH*ROWS
def digest(p):return sha256(p.read_bytes()).hexdigest()
def ops(op,d,x,y):
    require(op in ('add','sub','min','max','abs','neg','xor','and','or'),'operation')
    typ='b16' if op in ('xor','and','or') else 's16'
    args=f'%h_{x}'+('' if op in ('neg','abs') else f', %h_{y}')
    return f'{op}.{typ} %h_{d}, {args};'
def make(rec,mutate=False):
    key,form,cmp,pre,yes,no=rec
    require(form in ('selp','selp_inv','bra','bra_inv'),'form')
    require(cmp in ('lt.s16','le.s16','gt.s16','ge.s16','lt.u16','le.u16','gt.u16','ge.u16','eq.s16','ne.s16','eq.b16','ne.b16'),'comparison')
    inverse='!' if form.endswith('_inv')!=mutate else ''
    t=ops(yes,'t','pre','a')
    f=ops(no,'f','pre','b')
    tail=f'{t}\n    {f}\n    selp.s16 %h_sel, %h_t, %h_f, {inverse}%p_cmp;'
    if form.startswith('bra'):
        tail=f'@{inverse}%p_cmp bra L_TRUE;\n    '+ops(no,'sel','pre','b')+'\n    bra L_JOIN;\nL_TRUE:\n    '+ops(yes,'sel','pre','a')+'\nL_JOIN:'
    pred=f'setp.{cmp} %p_cmp, %h_pre, %h_b;'
    if key=='8':
        # For an additive inverse in the 16-bit ring, -a == b exactly when
        # the bottom 16 bits of a+b vanish. Keep the explicit reduction.
        require((pre,cmp)==('neg','eq.s16'),'unexpected record 8')
        pred='add.u32 %sum32, %top, %id;\n    and.b32 %low16, %sum32, 65535;\n    setp.eq.u32 %p_cmp, %low16, 0;'
    return f""".version 8.7
.target sm_120
.address_size 64
.visible .entry case_{int(key)}(.param .u64 p_out, .param .u32 p_base)
{{
    .reg .u64 %dst;
    .reg .u32 %ix, %w, %b, %id, %top, %base, %result;
    .reg .u32 %sum32, %low16;
    .reg .s16 %h_a, %h_b, %h_pre, %h_t, %h_f, %h_sel;
    .reg .pred %p_cmp;
    mov.u32 %b, %ctaid.x;
    mov.u32 %w, %tid.x;
    mad.lo.u32 %ix, %b, 256, %w;
    ld.param.u32 %base, [p_base];
    add.u32 %id, %ix, %base;
    shr.u32 %top, %id, 16;
    cvt.u16.u32 %h_a, %top;
    cvt.u16.u32 %h_b, %id;
    ld.param.u64 %dst, [p_out];
    mad.wide.u32 %dst, %ix, 4, %dst;
    {ops(pre,'pre','a','b')}
    {pred}
    {tail}
    cvt.s32.s16 %result, %h_sel;
    st.global.u32 [%dst], %result;
    ret;
}}
"""
def build(ptxas,folder,rec,mutate):
    source=folder/('mutant.ptx' if mutate else 'entry.ptx')
    binary=source.with_suffix('.cubin')
    source.write_bytes(make(rec,mutate).encode('ascii'))
    p=subprocess.run([str(ptxas),'--gpu-name=sm_120','-o',binary.name,source.name],cwd=folder,capture_output=True,timeout=25)
    require(p.returncode==0,(p.stdout+p.stderr).decode(errors='replace')[:700])
    return binary.read_bytes(),digest(source),digest(binary)
def run(folder,full):
    lib=c.CDLL(str(folder/'reference.dll'))
    compare=lib.compare_case
    compare.argtypes=[I,U,U,c.POINTER(U),c.POINTER(c.c_uint64)]
    compare.restype=I
    tool=Path(sys.executable).parent.parent/'Lib/site-packages/triton/backends/nvidia/bin/ptxas.exe'
    require(digest(tool)==PTXAS_SHA,'unexpected assembler')
    recs=[r.split() for r in (ROOT/'records.txt').read_text().splitlines()]
    require([int(r[0]) for r in recs]==list(range(24)),'record identity')
    segments=range(0,WIDTH,ROWS) if full else [0,16384,32704,32768,49152,65472]
    start=time.monotonic()
    with contextlib.ExitStack() as st:
        call,device=context(st)
        ptr=D()
        buf=np.empty(N+2*PAD,dtype='<u4')
        call('cuMemAlloc_v2',out(ptr),(SIZE,buf.nbytes))
        st.callback(call,'cuMemFree_v2',(D,ptr))
        dest,base=D(ptr.value+PAD*4),U()
        bufp=c.cast(buf.ctypes.data+PAD*4,c.POINTER(U))
        args=(P*2)(c.addressof(dest),c.addressof(base))
        report=dict(scope='Cartesian product' if full else 'sampled high-word strata',
                    device=device,ptxas=PTXAS_SHA,records_sha256=digest(ROOT/'records.txt'),
                    c_source_sha256=digest(ROOT/'case_oracle.c'),gcc=(folder/'version.txt').read_text(),
                    rows_per_chunk=ROWS,cases=[])
        for rec in recs:
            key=int(rec[0])
            row=dict(id=key,checked=0,errors=0,guard_failures=0,selected_true=0,differing_arms=0,mutant_disagreements=0)
            for mutate in [False,True]:
                payload,src,binary=build(tool,folder,rec,mutate)
                name='mutant' if mutate else 'indexed'
                row[name]=dict(ptx=src,cubin=binary)
                mod,fn=P(),P()
                image=c.create_string_buffer(payload)
                call('cuModuleLoadData',out(mod),(P,image))
                try:
                    call('cuModuleGetFunction',out(fn),(P,mod),(c.c_char_p,('case_'+str(key)).encode()))
                    for r in ([0,32768,65472] if mutate else segments):
                        base.value=WIDTH*r
                        # All correct results have top 16 bits 0x0000 or 0xffff.
                        # The noncanonical fill detects an omitted store even for a repeated row.
                        call('cuMemsetD32_v2',(D,ptr),(U,0x75a3aaff),(SIZE,N+2*PAD))
                        call('cuLaunchKernel',(P,fn),(U,N//256),(U,1),(U,1),(U,256),(U,1),(U,1),(U,0),(P,None),(c.POINTER(P),args),(P,None))
                        call('cuCtxSynchronize')
                        call('cuMemcpyDtoH_v2',(P,buf.ctypes.data),(D,ptr),(SIZE,buf.nbytes))
                        require(np.all(buf[:PAD]==0x75a3aaff) and np.all(buf[-PAD:]==0x75a3aaff),'guard overwritten')
                        sums=(c.c_uint64*6)()
                        require(compare(key,base.value,N,bufp,sums)==0,'oracle refusal')
                        if mutate:
                            if sums[0]!=sums[2]:
                                require(not full,('mutant mismatch',key,r,list(sums)))
                                row['mutant_failure']=True
                                print('unexpected mutant',key,r,list(sums),flush=True)
                            row['mutant_disagreements']+=sums[0]
                        else:
                            if sums[0]:
                                require(not full,('device mismatch',key,r,list(sums)))
                                print('first discrepancy',key,r,[hex(t) for t in sums[3:]],sums[0],flush=True)
                                row.setdefault('counterexamples',[]).append(list(sums))
                                row['errors']+=sums[0]
                            row['selected_true']+=sums[1]
                            row['differing_arms']+=sums[2]
                            row['checked']+=N
                finally:call('cuModuleUnload',(P,mod))
            require(row['checked']==len(segments)*N and row['mutant_disagreements']>0,('unwitnessed',key))
            row['selected_false']=row['checked']-row['selected_true']
            row['mutant_checked']=N*3
            report['cases'].append(row)
            print(key,row['checked'],row['selected_true'],row['mutant_disagreements'],round(time.monotonic()-start,1),flush=True)
            (folder/'partial.json').write_text(json.dumps(report,indent=2)+'\n')
        report['totals']={k:sum(x[k] for x in report['cases']) for k in ('checked','errors','guard_failures','mutant_checked','mutant_disagreements')}
        report['one_arm_only']=[x['id'] for x in report['cases'] if not min(x['selected_false'],x['selected_true'])]
        report['elapsed_s']=round(time.monotonic()-start,3)
        print(report['totals'],report['one_arm_only'],flush=True)
        bad=bool(report['totals']['errors'] or any(r.get('mutant_failure') for r in report['cases']))
        (ROOT/('failed.json' if bad else 'full.json' if full else 'sample.json')).write_text(json.dumps(report,indent=2)+'\n')
        require(not bad,'counterexample in diagnostic run')
def main():
    full='--full' in sys.argv
    gcc=shutil.which('gcc')
    require(gcc is not None,'GCC required')
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        d=Path(tmp)
        (d/'version.txt').write_text(subprocess.check_output([gcc,'--version'],text=True).splitlines()[0])
        subprocess.run([gcc,'-O3','-march=native','-std=c11','-Wall','-Wextra','-Werror','-shared',
                        str(ROOT/'case_oracle.c'),'-o',str(d/'reference.dll')],check=True,timeout=50)
        # Keep the reference DLL confined to this build and release it before cleanup.
        script='from indexed_corpus import run,Path;run(Path('+repr(tmp)+'),'+str(full)+')'
        subprocess.run([sys.executable,'-B','-O','-c',script],cwd=ROOT,check=True,timeout=5400)
if __name__=='__main__':main()
