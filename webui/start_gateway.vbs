' 开机静默启动量化网关（微信机器人依赖它）
Set ws = CreateObject("WScript.Shell")
ws.CurrentDirectory = "D:\Projects\a-share-quant-selector"
ws.Run """D:\Projects\a-share-quant-selector\.venv\Scripts\pythonw.exe"" ""webui\gateway.py""", 0, False
