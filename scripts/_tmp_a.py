import json,re
from collections import Counter,defaultdict
rows=[]
for l in open('data/logs/journal.jsonl',encoding='utf-8',errors='replace'):
    s=l.strip()
    if not s.startswith('{'): continue
    try: rows.append(json.loads(s))
    except Exception: pass
cl=[r for r in rows if r.get('action')=='claim']
print(Counter(r['actor'] for r in cl).most_common(40))
print('--- actors containing tick w/o colon ---')
print([a for a in {r['actor'] for r in rows} if 'tick' in a and ':' not in a])
