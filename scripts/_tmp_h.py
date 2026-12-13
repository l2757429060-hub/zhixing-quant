import json
from collections import Counter
n=0; acts=Counter()
for l in open('data/logs/handoff.jsonl',encoding='utf-8',errors='replace'):
    s=l.strip()
    if not s.startswith('{'): continue
    try: d=json.loads(s)
    except Exception: continue
    n+=1
    if n<=3: print(json.dumps(d,ensure_ascii=False)[:600])
print('handoff rows',n)
