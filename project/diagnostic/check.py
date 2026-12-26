"""Validate the case-8 reproducer without a GPU."""
import hashlib,json,struct,itertools
from replicate import R,sha,cases,reference,programs,PTXAS_SHA,require
def main():
    table=json.loads((R/'replay.json').read_bytes())
    src=dict(programs())
    baseline=json.loads((R/'scalar_examples.json').read_bytes())['items']
    for k in ['original','fixed']:
        matched=[x for x in baseline if x['name']=='k8_'+k]
        require(len(matched)==2 and all(sha(src[k])==x['ptx_sha256'] for x in matched),'prior source mismatch')
    require(table['ptxas']==PTXAS_SHA,'assembler pin')
    keys=set(itertools.product(src,[89,120],range(4)))
    pairs=cases()
    expected=sha(struct.pack('<%dI'%len(pairs),*[reference(a,b) for a,b in pairs]))
    require(table['cases']==len(set(pairs))==len(pairs)==1395,'case count')
    for x in table['results']:
        name,level,arch=x['variant'],x['level'],x['source_target']
        keys.remove((name,arch,level))
        code=src[name].replace(b'.target sm_89',f'.target sm_{arch}'.encode())
        require(x['guards'] is True and x['source']==sha(code) and x['assembled_target']==120,'program changed')
        require((x['outputs']==expected)==(x['wrong']==0),'output digest inconsistent')
        if name=='fixed':require(x['wrong']==0,'incorrect repair')
        if name=='original':
            require(x['wrong']==int(level>0),'observed discrepancy changed')
            if level:require(x['examples']==[[-32768,-32768,4294934528,0]],'unexpected witness')
        if name=='control':require(x['wrong']==1388,'ineffective mutation')
    require(not keys,'missing trial')
    print('Verified 24 rows, 1395 inputs each. Corrected source agrees in every row.')
if __name__=='__main__':main()
