"""归档落盘的统一入口。

约定：
- 所有写入都是"临时文件 + os.replace"，中途失败不会留下半截文件；
- 目录布局由调用方给，本类不擅自改路径，保证既有归档目录和消费方不受影响；
- 新接入的归档（云端同步、看板索引）实现同一个 ArchiveSink 契约即可。
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def atomic_write_text(path: Path | str, text: str) -> Path:
    """原子写文本：同目录临时文件 → fsync → os.replace。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, target)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    return target


class FileArchive:
    """本地文件归档。root 之下按调用方给的相对路径落盘。"""

    name = "files"

    def __init__(self, root: Path | str = "data/reports"):
        self.root = Path(root)

    # ------------------------------------------------------------------
    def path(self, *parts: str | Path) -> Path:
        """root 之下的路径；传入绝对路径则原样返回。"""
        if len(parts) == 1:
            candidate = Path(parts[0])
            if candidate.is_absolute():
                return candidate
        return self.root.joinpath(*parts)

    def new_dir(self, name: str, *, exist_ok: bool = False) -> Path:
        """建一个归档子目录。默认不允许重名，避免覆盖历史快照。"""
        directory = self.path(name)
        directory.mkdir(parents=True, exist_ok=exist_ok)
        return directory

    def write_text(self, path: str | Path, text: str) -> Path:
        return atomic_write_text(self.path(path), text)

    def write_json(self, path: str | Path, payload: Any, *,
                   indent: int | None = None, default=str) -> Path:
        text = json.dumps(payload, ensure_ascii=False, indent=indent, default=default)
        return self.write_text(path, text)


__all__ = ["FileArchive", "atomic_write_text"]
