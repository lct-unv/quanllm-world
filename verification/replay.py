import json
from pathlib import Path
D=Path(__file__).parent/'outputs'
def read(f): return json.loads((D/f).read_bytes())
data=read('repairs.json')
assert sum(len(t['patches']) for t in data.values())==93
def replay(t,ok):
    costs=[p['seconds'] for p in t['patches']]
    result={'uniform':sum(c/(len(ok) if i in ok else len(ok)+1) for i,c in enumerate(costs))}
    for m,r in t['models'].items():
        assert sorted(r['order'])==list(range(len(costs)))
        s=r['seconds']
        for i in r['order']:
            s+=costs[i]
            if i in ok:break
        result[m]=s
    return result
def report(k,t,ok):
    r=replay(t,ok)
    print(k,ok,'seconds',r,'saving (%)',{m:round(100*(1-v/r['uniform']),2) for m,v in r.items() if m!='uniform'})
    return r
for k,t in data.items():
    ok=[i for i,p in enumerate(t['patches']) if not p['rejected'] and not p['broken'] and set(p['failures'])<=set(t['baseline'])]
    report(k,t,ok)
    if k.endswith('21379'):
        def passed(i,j):
            b=read(f'sympy21379_full3/baseline_{j}.json')
            p=read(f'sympy21379_full3/patch{i:02}_{j}.json')
            assert b['suite']==p['suite'] and b['tests']==p['tests']==10303 and b['broken']
            return not p['broken'] and set(p['failures'])<=set(b['failures'])
        counts={i:sum(passed(i,j) for j in (1,2,3)) for i in (7,22)}
        assert counts=={7:3,22:2}
        for cutoff in (2,3):report(k+' sensitivity '+str(cutoff),t,[i for i,v in counts.items() if v>=cutoff])
