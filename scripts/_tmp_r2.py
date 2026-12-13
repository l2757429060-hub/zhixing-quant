import sys,json; sys.path.insert(0,'.')
from scripts.dual_write_audit import load_jsonl
from pathlib import Path
rows,_=load_jsonl(Path('data/logs/journal.jsonl'))
for r in rows:
    if r.get('ts','')[11:19] in ('01:57:33','01:58:15','01:56:27'):
        print(json.dumps(r,ensure_ascii=False)[:300])
