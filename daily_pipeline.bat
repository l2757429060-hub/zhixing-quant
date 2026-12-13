@echo off
chcp 65001 >nul
set PYTHONUTF8=1
cd /d D:\Projects\a-share-quant-selector
rem Rotate scheduled log when larger than 10MB (keep one .old generation)
if exist "logs\pipeline_scheduled.log" (
  for %%F in ("logs\pipeline_scheduled.log") do (
    if %%~zF GTR 10485760 move /y "logs\pipeline_scheduled.log" "logs\pipeline_scheduled.log.old" >nul
  )
)
.venv\Scripts\python.exe daily_pipeline.py >> logs\pipeline_scheduled.log 2>&1
