"""One stop slot per anchor; only907 differs between the two arms."""
def indices_for(bank,arm,i):
    assert arm in ('control','rebalanced') and 0<=i<400
    stop=[]
    for ids in bank['full']:
        event=bank['records'][ids[0]]['event'];old=bank['recovery'][event]
        if event==907 and arm=='rebalanced':
            if i%2==0:
                assert [bank['records'][j]['offset'] for j in ids]==[0,16,32,48]
                index=ids[[0,1,0,2,0,1,0,3][(i//2)%8]]
            else:
                n=i//2
                if n%2==0:index=old[((n//4)*2+(n%4)//2)%len(old)]
                else:
                    kind='hold' if n%4==1 else 'gentle';seed=(7,37)[(n//4)%2]
                    pool=bank['current907'][seed][kind];index=pool[(n//8)%len(pool)]
        elif not old:index=ids[i%len(ids)]
        elif i%2==0:index=ids[(i//2)%len(ids)]
        else:
            kind='hold' if (i//2)%2==0 else 'gentle'
            pool=bank['edge'][event][kind];index=pool[(i//4)%len(pool)]
        stop.append(index)
    return bank['continues']+stop
