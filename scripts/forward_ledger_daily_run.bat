@echo off
setlocal
chcp 65001 >nul
cd /d D:\Projects\a-share-quant-selector
set LOG=data\logs\forward_ledger_daily.log
echo [%DATE% %TIME%] START >> %LOG%
.venv\Scripts\python.exe scripts\forward_preflight.py --data-dir data >> %LOG% 2>&1
set RC0=%ERRORLEVEL%
echo [%DATE% %TIME%] FORWARD_PREFLIGHT rc=%RC0% >> %LOG%
rem 22:30 落盘前先确保当日 selection 归档在位（q-395）：已有当日生产归档就跳过，缺了才生成一次，顺序必须在 record 之前。
rem 2026-12-07 缺口：17:30 的 AShare-DailyPipeline 上次 12-04 就返回 1，16:20 selections 最新仍是 12-04，没人排班。
.venv\Scripts\python.exe scripts\forward_archive_ensure.py --data-dir data --generate --generate-cmd "cmd /c daily_pipeline.bat" >> %LOG% 2>&1
set RCAR=%ERRORLEVEL%
echo [%DATE% %TIME%] FORWARD_ARCHIVE ensure_rc=%RCAR% >> %LOG%
rem 22:30 归档落盘后先钉基准价（300池∪当日consensus），否则首条快照 T+0 对账缺 129/132 票（q-634/b-519）
.venv\Scripts\python.exe scripts\forward_price_baseline_prep.py --require-archive >> %LOG% 2>&1
set RCB=%ERRORLEVEL%
echo [%DATE% %TIME%] FORWARD_BASELINE baseline_rc=%RCB% >> %LOG%
.venv\Scripts\python.exe scripts\forward_ledger_daily.py record --data-dir data >> %LOG% 2>&1
set RC1=%ERRORLEVEL%
.venv\Scripts\python.exe scripts\forward_ledger_daily.py verify --data-dir data >> %LOG% 2>&1
set RC2=%ERRORLEVEL%
.venv\Scripts\python.exe scripts\forward_ledger_daily.py score --data-dir data >> %LOG% 2>&1
set RC3=%ERRORLEVEL%
.venv\Scripts\python.exe scripts\oos_portfolio.py --picks-only >> %LOG% 2>&1
set RC4=%ERRORLEVEL%
.venv\Scripts\python.exe scripts\paper_ledger.py >> %LOG% 2>&1
set RC5=%ERRORLEVEL%
set RC=%RC1%
if not "%RCB%"=="0" set RC=1
if not "%RC2%"=="0" set RC=1
if not "%RC3%"=="0" set RC=1
if not "%RC4%"=="0" set RC=1
if not "%RC5%"=="0" set RC=1
rem 22:35 端到端审计接链：PASS 记账 / FAIL 写 alert 与 health / PENDING 只打印。
rem 审计 rc 不并入 RC——END 行始终是上面五段 rc，PENDING(3) 绝不阻断当日链。
.venv\Scripts\python.exe scripts\forward_e2e_audit.py --data-dir data --wire >> %LOG% 2>&1
set RC6=%ERRORLEVEL%
echo [%DATE% %TIME%] FORWARD_AUDIT audit_rc=%RC6% >> %LOG%
echo [%DATE% %TIME%] END record_rc=%RC1% verify_rc=%RC2% score_rc=%RC3% picks_rc=%RC4% paper_rc=%RC5% >> %LOG%
exit /b %RC%
