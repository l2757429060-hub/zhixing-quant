"""Cross-agent continuation without depending on chat history.

The store is deliberately local and dependency-free. Agents write a small,
atomic JSON checkpoint; the next agent reads it and receives a bounded prompt.
No API keys, transcripts, or raw data are persisted here.
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
DEFAULT_DIR = Path(__file__).resolve().parents[1] / 'reports' / 'agent_handoffs'


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


@dataclass
class QuotaStatus:
    state: str = 'available'  # available | exhausted | unknown
    retry_after: str | None = None
    provider: str | None = None
    note: str | None = None


@dataclass
class Handoff:
    task_id: str
    objective: str
    phase: str = 'created'
    status: str = 'active'  # active | blocked_quota | complete | blocked
    completed: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)
    files_touched: list[str] = field(default_factory=list)
    verification: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    last_agent: str | None = None
    parent_agent_id: str | None = None
    quota: QuotaStatus = field(default_factory=QuotaStatus)
    updated_at: str = field(default_factory=utc_now)
    revision: int = 0


class HandoffStore:
    def __init__(self, root: Path | str = DEFAULT_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, task_id: str) -> Path:
        if not task_id or Path(task_id).name != task_id or task_id in {'.', '..'}:
            raise ValueError('invalid_task_id')
        return self.root / f'{task_id}.json'

    def create(self, objective: str, *, task_id: str | None = None,
               constraints: list[str] | None = None, agent_id: str | None = None) -> Handoff:
        if not objective.strip():
            raise ValueError('objective_required')
        item = Handoff(task_id=task_id or f'task-{uuid.uuid4().hex[:12]}',
                       objective=objective.strip(), constraints=constraints or [],
                       last_agent=agent_id)
        self._write(item)
        return item

    def load(self, task_id: str) -> Handoff:
        payload = json.loads(self._path(task_id).read_text(encoding='utf-8'))
        if payload.get('schema_version') != SCHEMA_VERSION:
            raise ValueError('unsupported_schema_version')
        payload.pop('schema_version', None)
        payload['quota'] = QuotaStatus(**payload.get('quota', {}))
        return Handoff(**payload)

    def update(self, task_id: str, *, agent_id: str | None = None, phase: str | None = None,
               status: str | None = None, completed: list[str] | None = None,
               pending: list[str] | None = None, files_touched: list[str] | None = None,
               verification: list[str] | None = None, decisions: list[str] | None = None,
               quota: QuotaStatus | None = None) -> Handoff:
        item = self.load(task_id)
        for name, value in [('phase', phase), ('status', status), ('completed', completed),
                            ('pending', pending), ('files_touched', files_touched),
                            ('verification', verification), ('decisions', decisions)]:
            if value is not None:
                setattr(item, name, value)
        if agent_id is not None:
            item.last_agent = agent_id
        if quota is not None:
            item.quota = quota
            if quota.state == 'exhausted':
                item.status = 'blocked_quota'
        item.revision += 1
        item.updated_at = utc_now()
        self._write(item)
        return item

    def mark_quota_exhausted(self, task_id: str, *, retry_after: str | None = None,
                             provider: str | None = None, note: str | None = None,
                             agent_id: str | None = None) -> Handoff:
        return self.update(task_id, agent_id=agent_id,
                           quota=QuotaStatus('exhausted', retry_after, provider, note))

    def continuation_prompt(self, task_id: str, *, next_agent: str = '接续智能体') -> str:
        item = self.load(task_id)
        if item.status == 'complete':
            return f'任务 {item.task_id} 已完成。先核验结果，不要重复修改。'
        def bullets(values: list[str]) -> list[str]:
            return [f'- {x}' for x in values] or ['- 暂无']

        lines = [
            f'你是{next_agent}，请从持久化检查点接续，不要假设拥有上一段对话。',
            f'任务ID: {item.task_id}', f'目标: {item.objective}',
            f'当前阶段: {item.phase}', f'上一智能体: {item.last_agent or "未知"}',
            '', '已完成:', *bullets(item.completed),
            '待处理:', *bullets(item.pending),
            '已触及文件:', *bullets(item.files_touched),
            '验证记录:', *bullets(item.verification),
            '关键决策:', *bullets(item.decisions),
            '约束:', *bullets(item.constraints),
            '', '接续规则:',
            '- 先读取当前工作树和本检查点，保留未提交改动。',
            '- 先复核待处理项与验证记录，再做最小范围修改。',
            '- 每完成一个阶段就更新检查点；遇到额度耗尽立即标记 blocked_quota。',
            '- 不重复已经完成的实验，不把历史结果当作新样本外证据。',
        ]
        if item.quota.state == 'exhausted':
            lines.insert(5, f'额度状态: 已耗尽；可重试时间: {item.quota.retry_after or "未知"}')
        return '\n'.join(lines)

    def _write(self, item: Handoff) -> None:
        target = self._path(item.task_id)
        payload = {'schema_version': SCHEMA_VERSION, **asdict(item)}
        payload['quota'] = asdict(item.quota)
        fd, temp_name = tempfile.mkstemp(prefix=f'.{item.task_id}.', suffix='.tmp', dir=self.root)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8', newline='\n') as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            Path(temp_name).replace(target)
        finally:
            Path(temp_name).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description='持久化跨智能体接续检查点')
    parser.add_argument('--root', type=Path, default=DEFAULT_DIR)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('create'); p.add_argument('objective'); p.add_argument('--task-id'); p.add_argument('--agent-id')
    p = sub.add_parser('prompt'); p.add_argument('task_id'); p.add_argument('--agent', default='接续智能体')
    p = sub.add_parser('quota-exhausted'); p.add_argument('task_id'); p.add_argument('--retry-after'); p.add_argument('--provider'); p.add_argument('--note')
    p = sub.add_parser('show'); p.add_argument('task_id')
    args = parser.parse_args(); store = HandoffStore(args.root)
    if args.command == 'create':
        print(json.dumps(asdict(store.create(args.objective, task_id=args.task_id, agent_id=args.agent_id)), ensure_ascii=False, indent=2))
    elif args.command == 'prompt':
        print(store.continuation_prompt(args.task_id, next_agent=args.agent))
    elif args.command == 'quota-exhausted':
        print(json.dumps(asdict(store.mark_quota_exhausted(args.task_id, retry_after=args.retry_after, provider=args.provider, note=args.note)), ensure_ascii=False, indent=2))
    else:
        print(json.dumps(asdict(store.load(args.task_id)), ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
