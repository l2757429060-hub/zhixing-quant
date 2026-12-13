"""ops/proc.py — 子进程启动统一助手：进程启动时就不分配可见控制台。

背景（2026-12-07 现场事故）
==========================
常驻派工器由 ``pythonw.exe`` 启动，本身没有控制台。旧代码里任务启动这条主路径
``subprocess.Popen(cmd, ...)`` 既不带 ``creationflags`` 也不带 ``startupinfo``，
Windows 于是给每个子进程新分配一个控制台 —— 每派一路就弹一个 cmd 黑窗
（实测派工器 pid 5964 下挂了 10 个带可见窗口的 ``cmd.exe /c doubao.cmd``）。

本模块把「隐藏窗口」这件事集中到一处，仓库内所有拉起子进程的地方统一走这里：

* ``CREATE_NO_WINDOW``：子进程不分配新控制台。该标志只影响控制台分配，
  **不影响管道/重定向**——``stdout/stderr`` 接到文件或 ``PIPE``、``stdin`` 走
  ``PIPE``/``DEVNULL`` 都照常工作（tests/test_proc_spawn.py 用真实短进程实测
  回读 stdout、校验 rc 传递）。
* ``STARTUPINFO`` + ``STARTF_USESHOWWINDOW`` / ``SW_HIDE``：双保险，即便子进程
  自己建了控制台也不显示窗口。
* ``DETACHED_PROCESS``：仅常驻后台服务（看板/网关/守护拉起的派工器）显式 ``detach``。
  它切断对父控制台的继承，但**已经通过参数传入的句柄**（重定向到文件的
  stdout/stderr、``stdin=PIPE``/``DEVNULL``）仍然有效；凡是 ``stdin=PIPE`` 要
  回写提示词的派工路径，**不要**开 detach。

非 Windows 上退化为普通 ``Popen`` / ``run``，不加任何窗口标志。
"""

from __future__ import annotations

import os
import subprocess
from typing import Any, Sequence

# 标准库常量在非 Windows 构建上可能不存在，getattr 兜底成 0。
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0)
STARTF_USESHOWWINDOW = getattr(subprocess, "STARTF_USESHOWWINDOW", 0)
SW_HIDE = 0


def creation_flags(*, detach: bool = False) -> int:
    """Windows 下的 ``creationflags``；非 Windows 返回 0。

    :param detach: 常驻后台服务才开 ``DETACHED_PROCESS``；需要回写 stdin 管道的
        派工路径保持 ``False``。
    """
    if os.name != "nt":
        return 0
    flags = CREATE_NO_WINDOW
    if detach:
        flags |= DETACHED_PROCESS
    return flags


def hidden_startupinfo() -> "subprocess.STARTUPINFO | None":
    """双保险：STARTUPINFO 要求子进程窗口初始即隐藏；非 Windows 返回 ``None``。"""
    if os.name != "nt":
        return None
    si = subprocess.STARTUPINFO()
    si.dwFlags |= STARTF_USESHOWWINDOW
    si.wShowWindow = SW_HIDE
    return si


def windowless_kwargs(*, detach: bool = False) -> dict[str, Any]:
    """返回应并入 ``Popen`` / ``run`` kwargs 的隐藏窗口参数。

    Windows 才返回非空 dict；非 Windows 为空 dict（POSIX 上不要传
    ``creationflags`` / ``startupinfo``）。
    """
    if os.name != "nt":
        return {}
    return {
        "creationflags": creation_flags(detach=detach),
        "startupinfo": hidden_startupinfo(),
    }


def Popen(  # noqa: N802 —— 对齐 subprocess.Popen 的命名习惯
    cmd: str | Sequence[str], *, detach: bool = False, **kwargs: Any
) -> subprocess.Popen:
    """隐藏窗口版 :class:`subprocess.Popen`，其余参数原样透传。"""
    merged = windowless_kwargs(detach=detach)
    merged.update(kwargs)
    return subprocess.Popen(cmd, **merged)


def run(cmd: str | Sequence[str], *, detach: bool = False, **kwargs: Any) -> "subprocess.CompletedProcess":
    """隐藏窗口版 :func:`subprocess.run`，其余参数原样透传（capture_output / text /
    timeout / stdin / env / cwd 等行为不变）。"""
    merged = windowless_kwargs(detach=detach)
    merged.update(kwargs)
    return subprocess.run(cmd, **merged)
