"""ops/jobs —— 定时职责的 Python 实现，供计划任务与 tick 共用。

存在的理由：调度职责（夜间训练窗口、台账落盘等）此前只存在于 .ps1/.bat 里，
判断逻辑和 Windows 绑死，换到 WSL / Linux / CI 就得重写。这里把判断搬到 Python，
脚本只留 shim，参数与退出码不变。

注意：本目录被 `python -m ops.jobs.<name>` 引用。`ops/` 没有 `__init__.py`，
靠隐式命名空间包解析；不要因此把 `ops/` 塞进 sys.path —— 里面的 `queue.py`
会遮蔽标准库 `queue`（详见 ops/queue.py 顶部注释）。
"""
