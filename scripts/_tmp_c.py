import json
rows=[json.loads(l) for l in open('data/logs/journal.jsonl',encoding='utf-8',errors='replace') if l.strip().startswith('{')]
cl=[r for r in rows if r.get('action')=='claim']
print(len(cl))
for r in cl[-8:]: print(r['ts'],r['actor'],r['target'],r['pid'],str(r['detail'])[:100])
