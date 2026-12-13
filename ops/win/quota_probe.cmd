@echo off
rem AStock-Quota-Probe wrapper (pure ASCII on purpose: PS5.1 reads .cmd as ANSI)
cd /d D:\Projects\a-share-quant-selector
".venv\Scripts\python.exe" ops\quota_probe.py >> data\logs\quota_probe_cron.log 2>&1
exit /b %ERRORLEVEL%
