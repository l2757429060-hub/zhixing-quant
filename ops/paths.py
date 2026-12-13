"""集中路径配置：默认值（``ops/paths.json``，入 git）+ 本地覆盖（``ops/paths.local.json``，不入 git）。

为什么要有这一层（§13.5 第 2 条）：
    克隆到任何目录都能跑，就不允许在代码里写死 ``D:\\Projects\\...``、``D:\\Tools\\...``
    这类仓库外绝对路径。仓库内路径由本文件位置推导；仓库外路径（微信桥、llama 脚本、
    doubao CLI、默认扫描目录）进配置，本机差异用 ``paths.local.json`` 覆盖。

``repo_root`` 不许写死绝对路径：由 ``Path(__file__).resolve().parents[1]`` 推导，
本仓库被克隆到哪个目录，``repo_root`` 就指向哪个目录。

读取顺序：``paths.json`` 填默认值 → ``paths.local.json`` 同名键覆盖默认值。
缺键时抛 ``KeyError`` 并给出明确提示，不静默返回空串/空路径。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

OPS_DIR = Path(__file__).resolve().parent
# 任务红线：repo_root 由本文件位置推导，不许写死绝对路径。
# ``ops/paths.py`` → parents[0]=ops，parents[1]=仓库根。
REPO_ROOT = Path(__file__).resolve().parents[1]

_DEFAULTS_FILE = OPS_DIR / "paths.json"
_LOCAL_FILE = OPS_DIR / "paths.local.json"

# 允许对外读取的键。``repo_root`` 由位置推导，不出现在配置文件里。
_KEYS = ("repo_root", "wechat_dir", "llama_script", "doubao_cli", "scan_roots")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} 不是合法 JSON：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path} 顶层必须是 JSON 对象")
    return data


def _config() -> dict[str, Any]:
    cfg: dict[str, Any] = dict(_load_json(_DEFAULTS_FILE))
    cfg.update(_load_json(_LOCAL_FILE))  # 本地覆盖优先
    return cfg


def get(key: str) -> Any:
    """取配置值。``repo_root`` 返回推导出来的仓库根（字符串）。

    未登记的键 / 配置里缺该键，都抛 ``KeyError``，不静默给空值。
    """
    if key not in _KEYS:
        raise KeyError(f"paths.get({key!r})：未登记的键；可选 {', '.join(_KEYS)}")
    if key == "repo_root":
        return str(REPO_ROOT)
    cfg = _config()
    if key not in cfg:
        raise KeyError(
            f"paths.get({key!r})：配置缺失。请在 ops/paths.local.json 增加该键覆盖，"
            f"或检查 ops/paths.json 默认值是否带了这个键。"
        )
    return cfg[key]


def get_path(key: str) -> Path:
    """取单值路径；相对路径按仓库根解析。列表型键（scan_roots）请用 ``get_scan_roots``。"""
    val = get(key)
    if isinstance(val, list):
        raise TypeError(f"paths.get_path({key!r}) 是列表，请用 get_scan_roots()")
    p = Path(str(val))
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


def get_scan_roots() -> list[Path]:
    """``scan_roots``：默认扫描目录列表，相对项按仓库根解析。"""
    roots = get("scan_roots")
    if not isinstance(roots, list):
        raise TypeError("scan_roots 必须是字符串数组")
    out: list[Path] = []
    for raw in roots:
        p = Path(str(raw))
        if not p.is_absolute():
            p = REPO_ROOT / p
        out.append(p)
    return out
