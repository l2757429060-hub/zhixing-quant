@echo off
chcp 65001 >nul
cd /d D:\Projects\a-share-quant-selector
if not exist D:\Tools\logs mkdir D:\Tools\logs
set PYTHONUTF8=1
.venv\Scripts\python.exe scripts\sync_compass_0amv.py >> D:\Tools\logs\compass_sync.log 2>&1
