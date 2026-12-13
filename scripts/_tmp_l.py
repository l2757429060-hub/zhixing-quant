import json
from collections import defaultdict
rows=[]
for l in open('data/logs/journal.jsonl',encoding='utf-8',errors='replace'):
    s=l.strip()
    if not s.startswith('{'): continue
    try: rows.append(json.loads(s))
    except Exception: pass
la=[r for r in rows if r.get('action')=='launch']
g=defaultdict(list)
for r in la: g[r['target']].append(r)
multi={k:v for k,v in g.items() if len(v)>1}
print('launch events',len(la),'tasks launched >1',len(multi),'of',len(g))
import statistics
for k,v in sorted(multi.items())[:15]:
    print(k,len(v),[ (x['ts'][11:19],x['pid']) for x in v][:6])
print('---- reclaim / reconcile / reap counts per task top')
for act in ('reclaim','reconcile','repair','warn'):
    pass
# handoff pid map sanity
hp=0
import collections
pids=set()
for l in open('data/logs/handoff.jsonl',encoding='utf-8',errors='replace'):
    s=l.strip()
    if not s.startswith('{'): continue
    try: d=json.loads(s)
    except Exception: continue
    if d.get('event')=='start': pids.add(d.get('pid'))
print('handoff start pids',len(pids))
clp={r['pid'] for r in rows if r.get('action')=='claim'}
print('claim pids',len(clp),'overlap',len(clp & pids))
