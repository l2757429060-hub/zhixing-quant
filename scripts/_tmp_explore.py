import json
from collections import Counter
bad=0; rows=[]
for i,l in enumerate(open('data/logs/journal.jsonl',encoding='utf-8',errors='replace'),1):
    s=l.strip()
    if not s: continue
    try: rows.append(json.loads(s))
    except Exception:
        bad+=1
        if bad<=3: print('BAD line',i,repr(s[:80]))
print('total',len(rows),'bad',bad)
print(Counter(r.get('action') for r in rows).most_common(40))
print('keys',sorted({k for r in rows[:200] for k in r}))
for r in rows[:3]: print(r)
for r in rows[-3:]: print(r)
