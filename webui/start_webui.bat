@echo off
chcp 65001 >nul
cd /d D:\Projects\a-share-quant-selector
start "" "D:\Projects\a-share-quant-selector\.venv\Scripts\pythonw.exe" "webui\gateway.py"
timeout /t 2 >nul
start "" http://127.0.0.1:8090
