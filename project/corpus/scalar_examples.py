"""Two transcribed scalar programs, their deliberately changed controls, and an independent diagnostic."""
import ctypes as c, subprocess,json,random,hashlib,tempfile,itertools
import numpy as np
from pathlib import Path
from contextlib import ExitStack
from scalar import context,ROOT,PTXAS_SHA,require,I,U,D,P,SIZE,out,sys
def source(key,stage):
    # Whitespace normalized from plaintext, the pass manager banner omitted.
    regs='.reg .s16 %h_a, %h_b, %h_pre, %h_t, %h_f, %h_sel;' if stage=='pre' else '.reg .s16 %h_a; .reg .s16 %h_b; .reg .s16 %h_pre; .reg .s16 %h_sel;'
    instructions={
    12:"""and.b16 %h_pre, %h_a, %h_b;
    setp.lt.s16 %p_cmp, %h_pre, %h_b;
    @%p_cmp bra L_TRUE;
    abs.s16 %h_sel, %h_pre;
    bra L_JOIN;
L_TRUE:
    neg.s16 %h_sel, %h_pre;
L_JOIN:""",
    13:"""max.s16 %h_pre, %h_a, %h_b;
    setp.le.s16 %p_cmp, %h_pre, %h_b;
    @!%p_cmp bra L_TRUE;
    and.b16 %h_sel, %h_pre, %h_b;
    bra L_JOIN;
L_TRUE:
    max.s16 %h_sel, %h_pre, %h_a;
L_JOIN:""",
    8:"""neg.s16 %h_pre, %h_a;
    setp.eq.s16 %p_cmp, %h_pre, %h_b;
    abs.s16 %h_t, %h_pre;
    sub.s16 %h_f, %h_pre, %h_b;
    selp.s16 %h_sel, %h_t, %h_f, %p_cmp;"""}[key]
    if stage=='mutant':instructions=instructions.replace('setp.lt.s16','setp.lt.u16').replace('setp.le.s16','setp.le.u16')
    if key==8 and stage=='fixed':
        instructions=instructions.replace('setp.eq.s16 %p_cmp, %h_pre, %h_b;',"""cvt.u32.u16 %a32, %h_a;
    cvt.u32.u16 %b32, %h_b;
    add.u32 %total, %a32, %b32;
    and.b32 %total, %total, 65535;
    setp.eq.u32 %p_cmp, %total, 0;""")
    if key==8:regs='.reg .s16 %h_a, %h_b, %h_pre, %h_t, %h_f, %h_sel;\n    .reg .u32 %a32, %b32, %total;'
    return f""".version {'8.5' if stage=='pre' else '8.7'}
.target sm_89
.address_size 64
.visible .entry corpus_s16_k{key}(.param .u64 p_out, .param .s16 p_a, .param .s16 p_b)
{{
    .reg .u64 %rd_out;
    .reg .u32 %r_res;
    {regs}
    .reg .pred %p_cmp;
    ld.param.u64 %rd_out, [p_out];
    ld.param.s16 %h_a, [p_a];
    ld.param.s16 %h_b, [p_b];
    {instructions}
    cvt.s32.s16 %r_res, %h_sel;
    st.global.u32 [%rd_out], %r_res;
    ret;
}}
"""
def signed(val):return ((val+32768)%65536)-32768
def expect(key,a,b,wrong):
    if key==12:
        p=signed(a&b)
        test=p<b if not wrong else p%65536<b%65536
        v=-p if test else abs(p)
    elif key==13:
        p=max(a,b)
        test=p<=b if not wrong else p%65536<=b%65536
        v=(p&b) if test else max(p,a)
    else:
        p=signed(-a)
        v=abs(p) if p==b else p-b
    return signed(v)&0xffffffff
def main():
    tool=Path(sys.executable).parent.parent/'Lib/site-packages/triton/backends/nvidia/bin/ptxas.exe'
    digest=lambda b:hashlib.sha256(b).hexdigest()
    require(digest(tool.read_bytes())==PTXAS_SHA,'assembler pin')
    edges=(-32768,-32767,-32610,-255,-2,-1,0,1,2,255,32766,32767)
    batch=list(itertools.product(edges,repeat=2))
    rand=random.Random(1613)
    batch.extend((rand.randrange(-32768,32768),rand.randrange(-32768,32768)) for _ in range(4096-len(batch)))
    with tempfile.TemporaryDirectory(dir=ROOT) as t,ExitStack() as st:
        tmp=Path(t)
        call,device=context(st)
        report=dict(device=device,ptxas=PTXAS_SHA,seed=1613,items=[])
        addr=D()
        arr=np.empty((len(batch),3),dtype='u4')
        call('cuMemAlloc_v2',out(addr),(SIZE,arr.nbytes))
        st.callback(call,'cuMemFree_v2',(D,addr))
        for key in (12,13,8):
            for stage in (('pre','post','mutant') if key!=8 else ('original','fixed')):
                for level in (0,3):
                    name=f'k{key}_{stage}'
                    code=source(key,stage).encode('ascii')
                    src=tmp/(name+'.ptx');src.write_bytes(code)
                    binary=src.with_suffix('.cubin')
                    p=subprocess.run([str(tool),'-arch=sm_120',f'-O{level}',src.name,'-o',binary.name],cwd=tmp,timeout=45,capture_output=True)
                    require(p.returncode==0,(p.stderr+p.stdout).decode(errors='replace')[:460])
                    mod,fn=P(),P()
                    image=c.create_string_buffer(binary.read_bytes())
                    call('cuModuleLoadData',out(mod),(P,image))
                    st.callback(call,'cuModuleUnload',(P,mod))
                    call('cuModuleGetFunction',out(fn),(P,mod),(c.c_char_p,f'corpus_s16_k{key}'.encode()))
                    ptr,va,vb=D(),c.c_int16(),c.c_int16()
                    args=(P*3)(c.addressof(ptr),c.addressof(va),c.addressof(vb))
                    arr[:,:]=[0x51a5feda,0x669a1357,0xabcd0001]
                    call('cuMemcpyHtoD_v2',(D,addr),(P,arr.ctypes.data),(SIZE,arr.nbytes))
                    for i,(a,b) in enumerate(batch):
                        ptr.value=addr.value+12*i+4
                        va.value,vb.value=a,b
                        call('cuLaunchKernel',(P,fn),(U,1),(U,1),(U,1),(U,1),(U,1),(U,1),(U,0),(P,None),(c.POINTER(P),args),(P,None))
                    call('cuCtxSynchronize')
                    call('cuMemcpyDtoH_v2',(P,arr.ctypes.data),(D,addr),(SIZE,arr.nbytes))
                    require(np.all(arr[:,0]==0x51a5feda) and np.all(arr[:,2]==0xabcd0001),'guard changed')
                    equal=[expect(key,a,b,stage=='mutant') for a,b in batch]
                    golden=[expect(key,a,b,False) for a,b in batch]
                    diff=np.flatnonzero(arr[:,1]!=np.asarray(equal,dtype='u4'))
                    vs=int(np.count_nonzero(arr[:,1]!=np.asarray(golden,dtype='u4')))
                    details=[dict(pair=batch[i],expected=equal[i],observed=int(arr[i,1])) for i in diff[:4]]
                    row=dict(name=name,level=level,checked=len(batch),mismatches=len(diff),examples=details,
                             differing_from_signed=vs,guards=True,ptx_sha256=digest(code),cubin_sha256=digest(binary.read_bytes()),
                             output_sha256=digest(arr[:,1].tobytes()))
                    if stage!='original':
                        require(len(diff)==0,row)
                        require((stage=='mutant')==(vs>0),row)
                    report['items'].append(row)
                    print(name,level,len(diff),vs,details,flush=True)
        (ROOT/'scalar_examples.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':main()
