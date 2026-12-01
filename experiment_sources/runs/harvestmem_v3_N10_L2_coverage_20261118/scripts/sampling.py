def original_indices(bank,i):
    stop=[]
    for ids in bank['full']:
        event=bank['records'][ids[0]]['event'];old=bank['recovery'][event]
        if not old:index=ids[i%len(ids)]
        elif i%2==0:index=ids[(i//2)%len(ids)]
        else:
            kind='hold' if (i//2)%2==0 else 'gentle';pool=bank['edge'][event][kind];index=pool[(i//4)%len(pool)]
        stop.append(index)
    return bank['continues']+stop

def coverage_schedule(bank):
    records=bank['records'];slot=8+[records[ids[0]]['event'] for ids in bank['full']].index(907)
    original=[original_indices(bank,i)[slot] for i in range(400)];updated=original.copy()
    protected=[j for j,r in enumerate(records) if r.get('event')==907 and ((r.get('teacher_file')=='907_7_64_gentle.npz' and r.get('teacher_offset')==0) or r.get('teacher_file')=='907_7_64_hold.npz') and r.get('source','').startswith('edge_')]
    assert len(protected)==3
    replacement=[]
    for kind in ('hold','gentle'):
        eligible=sorted({j for j in original if records[j].get('source')=='edge_'+kind and j not in protected})
        assert eligible
        for k,j in enumerate(eligible):
            positions=[i for i,x in enumerate(original) if x==j];n=25//len(eligible)+(k<25%len(eligible))
            assert 0<n<len(positions)
            replacement.extend(positions[int((v+.5)*len(positions)/n)] for v in range(n))
    assert len(set(replacement))==50
    pools=bank['new_recovery']
    for n,i in enumerate(sorted(replacement)):
        pool=pools[n%len(pools)];updated[i]=pool[(n//len(pools))%len(pool)]
    for i,j in enumerate(original):
        if not records[j].get('source') and records[j]['offset']==0:updated[i]=bank['slow_initial']
    assert sum(updated.count(j) for j in protected)==75
    assert all(updated.count(j)==original.count(j)==25 for j in protected)
    assert all(updated.count(j)>0 for j in set(original) if records[j].get('source','').startswith('edge_'))
    return updated

def indices_for(bank,arm,i):
    assert arm in ('control','coverage') and 0<=i<400
    indices=original_indices(bank,i)
    if arm=='coverage':
        if '_coverage_schedule' not in bank:bank['_coverage_schedule']=coverage_schedule(bank)
        slot=8+[bank['records'][ids[0]]['event'] for ids in bank['full']].index(907);indices[slot]=bank['_coverage_schedule'][i]
    return indices
