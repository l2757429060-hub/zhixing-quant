"""
数据接入归档系统

每次数据更新自动创建版本快照，选股/回测关联数据版本，支持审计与回滚。

目录结构:
  data/archive/
    ├── index.json              # 归档索引
    ├── 2026-05-14_173000.json   # 单次归档快照
    └── ...

用法:
    from utils.data_archive import DataArchive

    archive = DataArchive(data_dir="data")

    # 创建快照（在 init / update 完成后调用）
    archive_id = archive.snapshot(
        source="akshare",
        total_stocks=5123,
        updated=120,
        failed=3,
        reference_date="2026-05-14",
    )

    # 查询
    recent = archive.list_recent(10)
    current = archive.current()

    # 选股/回测关联数据版本
    archive.link_selection(archive_id, report_dir)

    # 回滚
    archive.rollback(archive_id)
"""
from __future__ import annotations
import json
import os
import tempfile
import time
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from datetime import datetime, timedelta
from typing import Optional

from utils.logger import get_logger
from utils.trading_calendar import shanghai_now

logger = get_logger(__name__)


def serialized(method):
    @wraps(method)
    def guarded(self, *args, **kwargs):
        with self._transaction_lock():
            return method(self, *args, **kwargs)
    return guarded


class DataArchive:
    """数据接入归档 — 每次数据更新创建版本快照"""

    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.archive_dir = self.data_dir / "archive"
        self.archive_dir.mkdir(parents=True, exist_ok=True)
        self.index_file = self.archive_dir / "index.json"

    # ── 快照 ──────────────────────────────────────

    @serialized
    def snapshot(self,
                 source: str = "unknown",
                 total_stocks: int = 0,
                 updated: int = 0,
                 failed: int = 0,
                 skipped: int = 0,
                 reference_date: str = "",
                 market_caps_loaded: int = 0,
                 extra: dict = None,
                 ) -> str:
        """
        创建数据版本快照。

        Returns:
            archive_id: "2026-05-14_173000"
        """
        now = shanghai_now()
        index = self._read_index()  # 损坏索引必须先报错，不能生成新快照覆盖审计链。
        base_archive_id = now.strftime("%Y-%m-%d_%H%M%S")
        archive_id = base_archive_id
        suffix = 1
        # 同一秒内可能有多个数据源完成更新。不能让后一个快照覆盖前一个，
        # 否则索引会指向同名但内容已被替换的归档，审计链随之失真。
        while (self.archive_dir / f"{archive_id}.json").exists():
            archive_id = f"{base_archive_id}_{suffix:02d}"
            suffix += 1

        snapshot_data = {
            "archive_id": archive_id,
            "created_at": now.isoformat(),
            "source": source,
            "reference_date": reference_date or now.strftime("%Y-%m-%d"),
            "stats": {
                "total_stocks": total_stocks,
                "updated": updated,
                "failed": failed,
                "skipped": skipped,
                "market_caps": market_caps_loaded,
            },
            "extra": extra or {},
        }

        # 写入独立快照文件
        snapshot_file = self.archive_dir / f"{archive_id}.json"
        self._atomic_json(snapshot_file, snapshot_data)

        # 更新索引
        index["archives"].insert(0, archive_id)
        index["current"] = archive_id
        # 关联选股的记录
        if "linked_selections" not in index:
            index["linked_selections"] = {}
        self._write_index(index)

        logger.info(f"数据归档: {archive_id} | 来源={source} | "
                    f"总数={total_stocks} 更新={updated} 失败={failed}")

        return archive_id

    # ── 查询 ──────────────────────────────────────

    def current(self) -> Optional[dict]:
        """当前活跃的数据版本"""
        index = self._read_index()
        current_id = index.get("current")
        if not current_id:
            return None
        return self.get(current_id)

    def get(self, archive_id: str) -> Optional[dict]:
        """获取指定归档详情"""
        f = self.archive_dir / f"{archive_id}.json"
        if not f.exists():
            return None
        with open(f, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def list_recent(self, n: int = 10) -> list[dict]:
        """最近 N 条归档"""
        index = self._read_index()
        result = []
        for aid in index.get("archives", [])[:n]:
            detail = self.get(aid)
            if detail:
                result.append(detail)
        return result

    def get_index(self) -> dict:
        """完整索引"""
        return self._read_index()

    # ── 关联 ──────────────────────────────────────

    @serialized
    def link_selection(self, archive_id: str, report_dir: str) -> bool:
        """将选股结果关联到数据版本。

        Returns: True=本次新挂上；False=之前已挂过（幂等，不重复写索引）。
        """
        index = self._read_index()
        if "linked_selections" not in index:
            index["linked_selections"] = {}
        if archive_id not in index["linked_selections"]:
            index["linked_selections"][archive_id] = []
        report_name = str(Path(report_dir).name) if "/" in str(report_dir) or "\\" in str(report_dir) else report_dir
        if report_name in index["linked_selections"][archive_id]:
            return False
        index["linked_selections"][archive_id].append(report_name)
        self._write_index(index)
        logger.info(f"关联选股 → 数据版本 {archive_id}: {report_name}")
        return True

    def get_selections_for(self, archive_id: str) -> list[str]:
        """查询某数据版本下的选股报告"""
        index = self._read_index()
        return index.get("linked_selections", {}).get(archive_id, [])

    # ── 回滚 ──────────────────────────────────────

    @serialized
    def rollback(self, target_id: str) -> bool:
        """切换到指定数据版本（仅更新 current 指针，不操作文件）"""
        detail = self.get(target_id)
        if not detail:
            logger.warning(f"回滚失败: 归档 {target_id} 不存在")
            return False
        index = self._read_index()
        old = index.get("current")
        index["current"] = target_id
        index.setdefault("rollback_history", []).append({
            "from": old,
            "to": target_id,
            "at": shanghai_now().isoformat(),
        })
        self._write_index(index)
        logger.info(f"数据回滚: {old} → {target_id}")
        return True

    def rollback_history(self) -> list[dict]:
        """回滚历史记录"""
        return self._read_index().get("rollback_history", [])

    # ── 审计摘要 ──────────────────────────────────

    def audit_summary(self, days: int = 30) -> dict:
        """最近 N 天数据更新审计摘要"""
        if days < 1:
            raise ValueError('days 必须至少为 1')
        today = shanghai_now().date()
        cutoff = (today - timedelta(days=days - 1)).isoformat()
        # 按更新发生的日期统计，不按行情参考日；同一天允许多次更新。
        archives = self.list_recent(len(self._read_index().get('archives', [])))
        recent = [a for a in archives
                  if cutoff <= a.get('created_at', a.get('reference_date', ''))[:10] <= today.isoformat()]

        return {
            "period": f"最近{days}天",
            "total_updates": len(recent),
            "total_stocks_updated": sum(
                a.get("stats", {}).get("updated", 0) for a in recent),
            "total_failures": sum(
                a.get("stats", {}).get("failed", 0) for a in recent),
            "current_version": self._read_index().get("current"),
            "archives": [a["archive_id"] for a in recent],
        }

    def format_audit(self, days: int = 30) -> str:
        """审计摘要 Markdown"""
        s = self.audit_summary(days)
        lines = [
            "## 数据接入审计",
            "",
            f"| 指标 | 值 |",
            f"|------|-----|",
            f"| 时间窗口 | {s['period']} |",
            f"| 更新次数 | {s['total_updates']} |",
            f"| 累计更新 | {s['total_stocks_updated']} 只 |",
            f"| 累计失败 | {s['total_failures']} 只 |",
            f"| 当前版本 | {s['current_version']} |",
        ]
        return "\n".join(lines)

    # ── 内部 ──────────────────────────────────────

    def _read_index(self) -> dict:
        if self.index_file.exists():
            try:
                with open(self.index_file, "r", encoding="utf-8") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError) as exc:
                raise RuntimeError(f'归档索引无法读取，停止写入: {self.index_file}') from exc
        return {"archives": [], "current": None}

    def _write_index(self, index: dict):
        self._atomic_json(self.index_file, index)

    @staticmethod
    def _atomic_json(path, payload):
        fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
        temp_file = Path(temporary)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            # 先完整落盘再替换，进程中断时保留上一个可读取的审计索引。
            os.replace(temp_file, path)
        finally:
            if temp_file.exists():
                temp_file.unlink()

    @contextmanager
    def _transaction_lock(self):
        # 内核文件锁随进程退出释放；锁文件保留，避免 unlink 导致锁住不同 inode。
        with open(self.archive_dir / 'index.lock', 'a+b') as stream:
            # Windows 允许锁定 EOF 之外的字节；不要在获取锁前初始化文件，
            # 否则新进程会向另一进程已锁定的首字节写入。
            deadline = time.monotonic() + 30
            while True:
                try:
                    stream.seek(0)
                    if os.name == 'nt':
                        import msvcrt
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('等待归档索引写锁超时')
                    time.sleep(.02)
            try:
                yield
            finally:
                stream.seek(0)
                if os.name == 'nt':
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
