import json
Q=json.load(open('ops/queue.json',encoding='utf-8'))['items']
ids=['q-086','q-171','q-220','q-228','q-239','q-287','q-320','q-404','q-437','q-466','q-470','q-536']
by={x['id']:x for x in Q}
for i in ids:
    x=by.get(i)
    if not x: print(i,'MISSING'); continue
    print(i,x['status'],'claimed_by=',x.get('claimed_by'),x.get('claimed_at'),'closed',x.get('closed_at'),str(x.get('closed_reason'))[:40])
