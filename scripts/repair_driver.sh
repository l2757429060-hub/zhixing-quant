#!/bin/bash
# 自愈修复驱动：循环重试直到无剩余，随后跑全量校验。日志: logs/repair_driver.log
cd "$(dirname "$0")/.."
PY=".venv/Scripts/python.exe"
for round in $(seq 1 15); do
  echo "=== driver round $round $(date '+%F %T') ===" >> logs/repair_driver.log
  "$PY" scripts/repair_kline_qfq.py --workers 2 --cooldown 420 --max-rounds 8 >> logs/repair_driver.log 2>&1
  remaining=$("$PY" - << 'PYEOF'
import json
ok = set(); seen = []
with open('logs/repair_kline_qfq.jsonl', encoding='utf-8') as fh:
    for line in fh:
        try: r = json.loads(line)
        except Exception: continue
        if r.get('status') == 'ok': ok.add(r.get('code'))
        elif r.get('status') in ('fetch_failed','waf_blocked','crash'): seen.append(r.get('code'))
pend = [c for c in dict.fromkeys(seen) if c not in ok]
print(len(pend))
PYEOF
)
  echo "=== remaining after round $round: $remaining ===" >> logs/repair_driver.log
  if [ "$remaining" = "0" ]; then break; fi
  sleep 600
done
"$PY" diagnostics/verify_repair.py >> logs/repair_driver.log 2>&1
echo "=== driver done $(date '+%F %T') ===" >> logs/repair_driver.log
