"""Offline structural and arithmetic checks of the three AXIOM experiment logs."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def check(ok,why):
    if not ok:raise ValueError(why)
def get(name):return json.loads((ROOT/(name+'.json')).read_bytes())
def digest(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def clean(d,full):
    check(d['records_sha256']==digest('records.txt') and d['c_source_sha256']==digest('case_oracle.c'),'source pin')
    check([r['id'] for r in d['cases']]==list(range(24)),'expected 24 ordered unique records')
    for row in d['cases']:
        check(row['checked']==(2**32 if full else 6*64*65536),'domain count')
        check(row['selected_true']+row['selected_false']==row['checked'],'predicate count')
        check(row['errors']==row['guard_failures']==0,'wrong result')
        check(0<row['mutant_disagreements']<=row['mutant_checked']==3*64*65536,'dead control')
        check(0<row['differing_arms']<=row['checked'],'identical arms')
    for k in ['checked','errors','guard_failures','mutant_checked','mutant_disagreements']:
        check(sum(r[k] for r in d['cases'])==d['totals'][k],k)
def main():
    raw,sample,full,examples=[get(n) for n in ['baseline','sample','full','scalar_examples']]
    check(raw['totals']['errors']==1 and raw['cases'][8]['counterexamples'][0][3:]==[0x80008000,0xffff8000,0],'unreproduced discrepancy')
    clean(sample,False)
    clean(full,True)
    for a,b in zip(sample['cases'],full['cases']):
        for key in ('mutant','indexed','mutant_disagreements'):
            check(a[key]==b[key],(a['id'],key))
    check(full['cases'][2]['selected_true']==0,'min(a,b) cannot exceed b')
    check(full['cases'][8]['selected_true']==65536,'one inverse per input')
    check(full['cases'][0]['selected_true']==65536*65535//2,'signed pair count')
    check(full['cases'][9]['selected_false']==65536,'one doubled value for every b')
    check(full['one_arm_only']==[2],'unexpected unreachable outcome')
    check(len(examples['items'])==16,'scalar checks')
    cells={(r['name'],r['level']):r for r in examples['items']}
    for level in (0,3):
        for key in (12,13):
            a,b,c=[cells[(f'k{key}_{mode}',level)] for mode in ('pre','post','mutant')]
            check(a['output_sha256']==b['output_sha256']!=c['output_sha256'],'missing controlled difference')
            check(all(r['checked']==4096 and r['guards'] and not r['mismatches'] for r in [a,b,c]),'scalar error')
        check(cells['k8_fixed',level]['mismatches']==0,'fixed scalar mismatch')
    check(cells['k8_original',0]['mismatches']==0 and cells['k8_original',3]['mismatches']==1,'baseline')
    # Alternate derivation. For fixed a only b=-a mod 65536 can match.
    for a in range(-32768,32768):
        b=((-a+32768)%65536)-32768
        check((a+b)%65536==0 and (a+(b+1))%65536!=0,'ring identity')
    print('PASS',full['totals'],'scalar launches',sum(r['checked'] for r in cells.values()))
if __name__=='__main__':main()
