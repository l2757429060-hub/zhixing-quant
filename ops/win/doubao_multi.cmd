@echo off
rem ASTOCK multi-CLI wrapper: doubao-compatible argv in, any agent CLI out.
cd /d D:\Projects\a-share-quant-selector
".venv\Scripts\python.exe" "ops\cli_router.py" %*
exit /b %ERRORLEVEL%
