import json,re
from collections import defaultdict,Counter
rows=[]
for l in open('data/logs/journal.jsonl',encoding='utf-8',errors='replace'):
    s=l.strip()
    if not s.startswith('{'): continue
    try: rows.append(json.loads(s))
    except Exception: pass
cl=[r for r in rows if r.get('action')=='claim']
g=defaultdict(list)
for r in cl: g[r['target']].append(r)
multi={k:v for k,v in g.items() if len(v)>1}
print('tasks with >1 claim event:',len(multi),'of',len(g))
# show distribution of distinct actors per task
act={k:len({x['actor'] for x in v}) for k,v in g.items()}
print(Counter(act.values()))
dups=sorted([(k,v) for k,v in g.items() if len({x['actor'] for x in v})>1], key=lambda kv: kv[0])
print('tasks claimed by >1 distinct actor:',len(dups))
for k,v in dups[:12]:
    print('==',k)
    for x in sorted(v,key=lambda y:y['ts']): print('   ',x['ts'],x['actor'],'pid',x['pid'],str(x['detail'])[:70])
