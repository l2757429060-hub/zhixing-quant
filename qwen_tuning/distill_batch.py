"""离线蒸馏批量生成：一次性向老师要 2000-5000 条样本落盘，替代在线逐轮请老师（q-014）。

与 ``self_train_loop.py`` 在线模式相对：在线每轮起老师服务、现采现训；本模块把老师
样本提前批量采好落盘，训练阶段只读本地产物。

边界（本轮只交付可运行脚本 + 离线单测，真跑待 02:00 夜间窗口）：
- 老师后端走 ``TeacherBackend`` 协议注入：离线单测注入假 teacher，不打真实模型、
  不起 GPU 作业；torch/transformers 在后端方法体内惰性 import，模块导入期不触碰；
- 失败条目单独写 ``failures.jsonl`` 不阻塞主循环；已落盘样本按 hash 登记，重启跳过
  已完成内容继续补齐（断点续跑）。

产物目录（默认 ``data/reports/qwen_tuning/distill_batch/``）：``samples.jsonl`` 合格
样本 / ``hashes.jsonl`` hash 登记 / ``failures.jsonl`` 失败隔离 / ``manifest.json`` 汇总。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Protocol

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "distill_batch"
SEEDS_PATH = PROJECT_ROOT / "qwen_tuning" / "seeds.jsonl"
DEFAULT_MODEL = r"D:\Models\Qwen3.5-4B"
DEFAULT_BASE_URL = "http://127.0.0.1:8081/v1"
DEFAULT_TEACHER_MODEL = "qwen4"

TARGET_MIN = 2000
TARGET_MAX = 5000
# 连续几条「老师调用异常」就认定老师已经不在（连接拒绝/进程被杀都归这类），提前收尾。
TEACHER_GONE_STREAK = 5
# 老师（llama-server b12977，35B Q3_K_XL，8G 显存 + 专家层在 CPU）不是稳定长跑选手：
# 2026-12-07 三次无声消失（44/9/19 分钟），日志停在半句、无 CUDA/OOM 行、无 WER 事件。
# 死前共同点：可用内存一路跌到 1.xGB、生成速度 7.6→3.3 t/s（开始换页）。
# 阈值取 1.0GB 而不是 2.0GB：模型一加载完可用内存就只剩 ~2.2GB（16.8GB 工作集 + 系统缓存），
# 2.0 会在健康态反复误触、把窗口变成每两分钟重启一次；留 1GB 只为在掉到底前收尾。
MIN_FREE_RAM_GB = 1.0
RAM_CHECK_EVERY = 3


def available_ram_gb() -> float | None:
    """可用物理内存（GB）。非 Windows 或读取失败返回 None：判断不了就不拦。"""
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemStatus()
        status.dwLength = ctypes.sizeof(_MemStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return status.ullAvailPhys / (1024.0 ** 3)
    except Exception:  # noqa: BLE001 - 拿不到内存数不该影响采样
        return None

_FALLBACK_IDEAS = [
    "20日反转", "60日动量", "换手率波动", "量价相关", "振幅收缩",
    "VWAP偏离", "成交额变化", "波动率反转", "高低点距离", "尾盘强度",
]


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _sha1_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def sample_hash(task: str, user: str, assistant: str) -> str:
    """样本内容指纹：规范化 payload 后 sha1，同内容跨次运行一致，用于去重与登记。"""
    basis = json.dumps({"task": task, "user": user, "assistant": assistant},
                       ensure_ascii=False, sort_keys=True)
    return _sha1_text(basis)


def _prompt_key(task: str, user: str) -> str:
    """提示级指纹：标注样本来源提示，便于复盘同一提示下的多条产出。"""
    return _sha1_text(f"{task}|{user}")


_HORIZON_ACTIONS = ("grounded", "derived_kept", "nulled_ungrounded", "null_value")


def horizon_grounded(value: Any, source_text: str) -> bool:
    """原文里能不能找到这个数字。

    与 ``research/distill_gap_quality_audit.py`` 的 ``str(hv) in user`` 同一个思路，
    但入库这一侧按数字边界匹配：审计里 ``str(3) in "13000"`` 会假阳性，
    入库要决定「保留还是置 null」，宁可严一点。
    """
    try:
        number = int(value)
    except (TypeError, ValueError):
        return False
    return re.search(rf"(?<!\d){number}(?!\d)", source_text) is not None


def normalize_announcement_horizon(obj: dict[str, Any], source_text: str) -> tuple[dict[str, Any], str]:
    """落盘前收敛 horizon：要么原文可查，要么显式标 derived=true。

    为什么不能只改提示词：2026-12-07 q-447 实测，505 条公告样本里 471 条（93.3%）
    horizon 是 30/25/45/75 这类按事件类型套的默认档，原文根本找不到数字。旧规范的
    「输出格式：整数」和「规则：没提到填 null」互相打架，老师只能编一个整数交差。
    提示词改完之后，老师仍可能沿用旧习惯，所以在入库处用确定性规则兜底：

    - 原文能找到这个数字 → 保留（grounded）；
    - 找不到但老师自报 derived=true → 保留并留痕（derived_kept），下游可过滤；
    - 找不到且没标 derived → 置 null（nulled_ungrounded）：默认档不许冒充抽取结果。
    """
    if "horizon_days" not in obj:
        return obj, "absent"
    value = obj.get("horizon_days")
    derived = obj.get("horizon_derived") is True
    if value is None:
        return obj, "null_value"
    if horizon_grounded(value, source_text):
        return obj, "grounded"
    if derived:
        return obj, "derived_kept"
    normalized = dict(obj)
    normalized["horizon_days"] = None
    normalized["horizon_derived"] = False
    return normalized, "nulled_ungrounded"


def _default_ideas() -> list[str]:
    """因子想法：优先 overnight.optimize.base_ideas，缺失则用内置兜底。"""
    try:
        from overnight.optimize import base_ideas  # type: ignore
        ideas = base_ideas()
        if ideas:
            return [str(x) for x in ideas]
    except Exception:  # noqa: BLE001
        pass
    return list(_FALLBACK_IDEAS)


def build_prompt_pool(task_ids: list[str], seeds_path: Path = SEEDS_PATH) -> list[tuple[str, str]]:
    """构造 (task, user) 提示池：种子 user 提示 + 因子想法轮转。"""
    pool: list[tuple[str, str]] = []
    for row in _read_jsonl(seeds_path):
        task, user = str(row.get("task") or ""), str(row.get("user") or "").strip()
        if task in task_ids and user:
            pool.append((task, user))
    if "factor_expr" in task_ids:
        pool += [("factor_expr", f"研究想法：{idea}") for idea in _default_ideas()]
    if not pool:
        raise ValueError("提示池为空：种子无匹配任务，且因子想法不可用")
    return pool


class TeacherBackend(Protocol):
    """老师后端接口：给定 system/user，返回模型原始文本（不做解析）。"""

    def respond(self, *, task: str, user: str, system_prompt: str,
                temperature: float, max_tokens: int) -> str: ...


class DirectModelTeacher:
    """直连本地权重的老师后端（02:00 夜间窗口真跑用，单测不构造）。

    生产加载（本机到 HF 被墙，必须 ``use_kernels=False`` 否则 ValueError）：
    ``AutoModelForImageTextToText`` + ``trust_remote_code=True`` + 4bit +
    ``device_map={"": 0}``。torch/transformers 在 ``_load`` 内惰性 import。
    """

    def __init__(self, model_path: str = DEFAULT_MODEL,
                 device_map: dict[str, str] | None = None) -> None:
        self.model_path = model_path
        self.device_map = device_map or {"": 0}
        self._model: Any = None
        self._tokenizer: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        import torch  # noqa: F401 - 惰性导入，模块导入期不触碰
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, trust_remote_code=True)
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_path, trust_remote_code=True, load_in_4bit=True,
            device_map=self.device_map, use_kernels=False)
        self._model.eval()

    def respond(self, *, task: str, user: str, system_prompt: str,
                temperature: float, max_tokens: int) -> str:
        self._load()
        messages = [{"role": "system", "content": system_prompt},
                    {"role": "user", "content": user}]
        inputs = self._tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt").to(self._model.device)
        outputs = self._model.generate(
            inputs, max_new_tokens=max_tokens, do_sample=True,
            temperature=temperature, top_p=0.9)
        return self._tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)


class HttpTeacher:
    """走 llama.cpp 的 OpenAI 兼容接口请老师（Qwen4-35B-A3B GGUF）。

    为什么不是 DirectModelTeacher：本机只有 8GB 显存，35B 靠 GGUF + Vulkan partial
    offload（专家层留内存）跑在 8081；HF 直连权重加载装不下。因此批量蒸馏应当复用
    夜间窗口同一个 llama-server，而不是再加载一份权重（同盘并发会抢句柄）。
    """

    def __init__(self, base_url: str = DEFAULT_BASE_URL, model: str = DEFAULT_TEACHER_MODEL,
                 timeout: float = 180.0, session: Any = None) -> None:
        self.base_url = base_url.rstrip("/")
        self.model, self.timeout, self._session = model, timeout, session

    def respond(self, *, task: str, user: str, system_prompt: str,
                temperature: float, max_tokens: int) -> str:
        import requests

        session = self._session or requests
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt},
                         {"role": "user", "content": user}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
        }
        resp = session.post(f"{self.base_url}/chat/completions", json=payload,
                            timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


def teacher_online(base_url: str = DEFAULT_BASE_URL, timeout: float = 3.0,
                   session: Any = None) -> bool:
    """8081 上是否真有 llama-server 在听：批量开跑前先探，避免整批空转。"""
    import requests

    session = session or requests
    try:
        resp = session.get(f"{base_url.rstrip('/')}/models", timeout=timeout)
    except Exception:  # noqa: BLE001
        return False
    return resp.status_code == 200


class BatchDistiller:
    """批量蒸馏引擎：采到 target 条合格样本落盘，失败隔离、断点续跑。"""

    def __init__(
        self, target: int, output_dir: str | Path, teacher: TeacherBackend, *,
        task_ids: list[str] | None = None, temperature: float = 0.7,
        max_tokens: int = 500, max_tries: int | None = None,
        model_tag: str = "local-model", time_budget_s: float | None = None,
        stop_at: datetime | None = None, clock: Callable[[], float] | None = None,
        repair_retries: int = 1, min_free_ram_gb: float = 0.0,
    ) -> None:
        if not TARGET_MIN <= target <= TARGET_MAX:
            raise ValueError(f"target 必须在 {TARGET_MIN}..{TARGET_MAX} 之间，收到 {target}")
        from qwen_tuning.tasks import TASKS

        self.target = int(target)
        self.dir = Path(output_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.teacher, self.temperature, self.max_tokens = teacher, temperature, max_tokens
        self.model_tag = model_tag
        # 有界会话：批量蒸馏是跨夜长作业，必须能在样本之间按时间预算停下（可续跑），
        # 而不是一次跑到 target 才返回——否则窗口一结束就会和别的 GPU 作业抢资源。
        self.time_budget_s = time_budget_s
        self.stop_at = stop_at
        self._clock = clock or time.monotonic
        self._attempt_seconds: list[float] = []
        self.task_ids = list(task_ids) if task_ids else list(TASKS)
        unknown = [t for t in self.task_ids if t not in TASKS]
        if unknown:
            raise KeyError(f"未知任务: {unknown}")
        self.pool = build_prompt_pool(self.task_ids)
        self.max_tries = int(max_tries) if max_tries else max(self.target * 5, 100)

        self.samples_path = self.dir / "samples.jsonl"
        self.hashes_path = self.dir / "hashes.jsonl"
        self.failures_path = self.dir / "failures.jsonl"
        self.manifest_path = self.dir / "manifest.json"

        self._done_hashes: set[str] = set()
        self._seen_assistant: set[tuple[str, str]] = set()
        self._by_task: dict[str, int] = {}
        self._failed = self._duplicates = 0
        self._error_streak = 0
        self._ram_avail_at_stop: float | None = None
        # 0 = 关闭这道路闸。库默认关：单测在共享机上跑，真实可用内存本来就是漂的，
        # 不关的话「跑到 target」的用例会被「当前这台机器剩多少内存」决定；
        # 生产只在 main() 里按 MIN_FREE_RAM_GB 打开。
        self.min_free_ram_gb = float(min_free_ram_gb or 0.0)
        # 修复重试：校验被拒时把拒绝原因喂回老师重写一次，而不是直接丢掉这次 GPU 时间。
        # 724 条里 27 条死在字段类型/白名单上（horizon_days 写成"30天"、direction 写 0、
        # 自造 ts_z 字段），这类错误看到明确原因后第二次基本能改对。
        self.repair_retries = max(int(repair_retries), 0)
        self._repair_attempts = 0
        self._repair_ok = 0
        # horizon 归因计数：本会话每条公告样本落盘时各走哪条路（grounded/derived/null）。
        # 写在 manifest 里，下一批采样就能看到「默认档被当成事实」的比例有没有真的降下去，
        # 不用再等一份人工体检报告。
        self._horizon_counts: dict[str, int] = {key: 0 for key in _HORIZON_ACTIONS}
        self._resumed_from = self._load_existing()

    def _load_existing(self) -> int:
        """读回已落盘样本：登记内容 hash 与助手内容指纹，续跑不重复入库。"""
        for row in _read_jsonl(self.samples_path):
            h = row.get("hash")
            if isinstance(h, str) and h:
                self._done_hashes.add(h)
            task = str(row.get("task") or "")
            messages = row.get("messages") or []
            assistant = messages[-1].get("content", "") if messages else ""
            if task and assistant:
                self._seen_assistant.add((task, _sha1_text(str(assistant))))
            if task:
                self._by_task[task] = self._by_task.get(task, 0) + 1
        for rec in _read_jsonl(self.hashes_path):
            h = rec.get("hash")
            if isinstance(h, str) and h:
                self._done_hashes.add(h)
        return len(self._done_hashes)

    def _append_line(self, path: Path, record: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _save_sample(self, task: str, user: str, assistant: str) -> str:
        from qwen_tuning.tasks import TASKS

        h = sample_hash(task, user, assistant)
        row = {
            "task": task,
            "messages": [
                {"role": "system", "content": TASKS[task].system_prompt},
                {"role": "user", "content": user},
                {"role": "assistant", "content": assistant},
            ],
            "source": "teacher_distill", "hash": h, "generated_at": now_iso(),
        }
        self._append_line(self.samples_path, row)
        self._append_line(self.hashes_path, {
            "hash": h, "task": task, "prompt_hash": _prompt_key(task, user),
            "user_hash": _sha1_text(user), "assistant_hash": _sha1_text(assistant),
            "at": now_iso(), "source": "teacher_distill", "model_tag": self.model_tag,
        })
        self._done_hashes.add(h)
        self._seen_assistant.add((task, _sha1_text(assistant)))
        self._by_task[task] = self._by_task.get(task, 0) + 1
        return h

    def _horizon_audit(self) -> dict[str, Any]:
        """本会话 horizon 归因汇总：落盘的非空值里，可回溯占多少、标注推断占多少。

        ``silent_rate``（不可回溯且没标 derived 的比例）是这条规范真正的验收口径：
        normalize 之后它应当恒为 0——默认档要么被置 null，要么自带 derived=true 标签。
        ``grounded_rate`` 只反映「非空值里多少能从原文查回来」，它不需要接近 100%：
        老师按事件类型估档是允许的，前提是别把推断伪装成抽取。
        """
        counts = self._horizon_counts
        non_null = counts.get("grounded", 0) + counts.get("derived_kept", 0)
        # 不变式：入库前 normalize 已把「不可回溯且没标 derived」的值置 null，
        # 所以库里不可能存在这类值；这条字段是给下游和复核看的保证，不是估出来的比例。
        unlabeled = 0
        return {
            "samples": sum(counts.values()),
            "non_null": non_null,
            "grounded": counts.get("grounded", 0),
            "derived_kept": counts.get("derived_kept", 0),
            "nulled_ungrounded": counts.get("nulled_ungrounded", 0),
            "null_value": counts.get("null_value", 0),
            "grounded_rate": round(counts.get("grounded", 0) / non_null, 3) if non_null else None,
            "unlabeled_ungrounded": unlabeled,
            "unlabeled_ungrounded_rate": round(unlabeled / non_null, 3) if non_null else None,
            "policy": "horizon 只许原文可查或显式 derived=true；无依据默认档落盘时置 null",
        }

    def _note_progress(self, *, task: str, attempt: int, seconds: float) -> None:
        """每落一条样本打一行进度。

        为什么非要有这一行：整窗的 ``manifest.json`` 只在收尾时写一次，窗口跑着的
        几个小时里，从文件侧只能看到 ``samples.jsonl`` 的 mtime 在动。2026-12-07
        06:35 起的那个窗口跑到 07:14 仍被上游判成「蒸馏停滞 20h」，就是因为日志里
        从「老师就绪」之后再没有第二行——分不清「老师在慢慢出样本」和「进程早死了」。
        flush=True 保证经过 Tee-Object / 管道时不被 stdout 缓冲吞掉。
        """
        print(
            f"[{now_iso()}] progress {len(self._done_hashes)}/{self.target}"
            f" task={task} attempt={attempt} this={seconds:.1f}s"
            f" dup={self._duplicates} fail={self._failed}",
            flush=True,
        )

    def _record_failure(self, task: str, user: str, kind: str, error: str, attempt: int,
                        raw: str = "") -> None:
        record: dict[str, Any] = {
            "at": now_iso(), "attempt": attempt, "task": task,
            "user": user[:300], "kind": kind, "error": error[:300],
        }
        # 校验失败时留老师原文片段：否则只知道「不合格」，不知道该改 prompt 还是改校验。
        if raw:
            record["raw_head"] = raw[:400]
        self._append_line(self.failures_path, record)
        if kind == "duplicate":
            self._duplicates += 1
        else:
            self._failed += 1

    def _deadline(self, started: float) -> float | None:
        """把「时长预算」与「截止时刻」折算成同一个单调时钟上的截止点。"""
        limits: list[float] = []
        if self.time_budget_s is not None:
            limits.append(started + float(self.time_budget_s))
        if self.stop_at is not None:
            remaining = (self.stop_at - datetime.now().astimezone()).total_seconds()
            limits.append(started + remaining)
        return min(limits) if limits else None

    def _try_repair(self, task: str, user: str, raw: str, errors: list[str]) -> tuple[Any, str, list[str]]:
        """把拒绝原因喂回老师重写（最多 repair_retries 轮）。

        返回 (obj, raw, errors)：obj 为 None 表示仍不通过，调用方按 errors 记失败。
        只给"同一 prompt 第二次机会"，不放宽校验规则——放宽会把错答案混进训练集，
        重试不会；manifest 里 repair_attempts/repair_ok 用来量化这一改动的收益。
        """
        from qwen_tuning.tasks import TASKS, parse_json_object, validate_output

        for _ in range(self.repair_retries):
            self._repair_attempts += 1
            hint = (
                f"{user}\n\n[上一次输出被拒，必须修正]\n"
                f"上一次输出：{raw.strip()[:300]}\n"
                f"拒绝原因：{'; '.join(errors)}\n"
                "请只输出修正后的一个 JSON 对象，字段类型严格按输出格式，不要解释、不要代码块。"
            )
            try:
                raw2 = self.teacher.respond(
                    task=task, user=hint, system_prompt=TASKS[task].system_prompt,
                    temperature=self.temperature, max_tokens=self.max_tokens)
                obj2 = parse_json_object(raw2)
            except Exception as exc:  # noqa: BLE001 - 重试也炸就当这条失败，不影响后续
                return None, raw, [f"修复重试异常: {type(exc).__name__}: {exc}"]
            errors2 = validate_output(task, obj2)
            if not errors2:
                self._repair_ok += 1
                return obj2, raw2, []
            raw, errors = raw2, errors2
        return None, raw, errors

    def run(self) -> dict[str, Any]:
        from qwen_tuning.tasks import TASKS, parse_json_object, validate_output

        started_at, attempt = now_iso(), 0
        started = self._clock()
        deadline = self._deadline(started)
        stop_reason = "target"
        # 起点按已落盘条数偏移：内存压力下每轮只能采 3~9 条就退出，若每次都从 pool[0]
        # 开始，几小时的窗口就只在提示池头部打转（2026-12-07 23:45 实测 39 条里 kb_qa 38、
        # announcement_extract 1，全是池头那几条）。偏移后每轮接着上一轮的位置采，
        # 短轮次也能把整池铺开；round-robin 本身不变，只是起点不再固定为 0。
        pool_len = len(self.pool)
        pool_start = (len(self._done_hashes) % pool_len) if pool_len else 0
        while len(self._done_hashes) < self.target and attempt < self.max_tries:
            if deadline is not None and self._clock() >= deadline:
                stop_reason = "budget"
                break
            task, user = self.pool[(pool_start + attempt) % pool_len] if pool_len else ("", "")
            attempt += 1
            tick = self._clock()
            try:
                raw = self.teacher.respond(
                    task=task, user=user, system_prompt=TASKS[task].system_prompt,
                    temperature=self.temperature, max_tokens=self.max_tokens)
                obj = parse_json_object(raw)
                errors = validate_output(task, obj)
                if errors and self.repair_retries > 0:
                    obj, raw, errors = self._try_repair(task, user, raw, errors)
                if errors or obj is None:
                    self._record_failure(task, user, "invalid", "; ".join(errors), attempt,
                                         raw=raw)
                    continue
                if task == "announcement_extract":
                    # 提示词改了老师也不一定照做：入库处再兜一层，保证 horizon 要么原文可查、
                    # 要么明确标成推断（否则置 null）。这一步在 dedup/hash 之前，
                    # 落盘内容就是最终训练内容，不会出现「校验通过但标签是编的」。
                    obj, horizon_action = normalize_announcement_horizon(obj, user)
                    self._horizon_counts[horizon_action] = (
                        self._horizon_counts.get(horizon_action, 0) + 1)
                assistant = json.dumps(obj, ensure_ascii=False, sort_keys=True)
                if (task, _sha1_text(assistant)) in self._seen_assistant:
                    self._record_failure(task, user, "duplicate", "助手内容已登记", attempt)
                    continue
                self._save_sample(task, user, assistant)
                self._error_streak = 0
                self._note_progress(task=task, attempt=attempt, seconds=self._clock() - tick)
                # 每 N 条看一眼可用内存：老师的工作集是单调上涨的，等它自己报错就已经
                # 在掉速/换页里白跑几分钟了。提前收尾让窗口换一个干净的老师。
                if attempt % RAM_CHECK_EVERY == 0 and self.min_free_ram_gb > 0:
                    ram = available_ram_gb()
                    if ram is not None and ram < self.min_free_ram_gb:
                        self._ram_avail_at_stop = round(ram, 2)
                        stop_reason = "memory_pressure"
                        break
            except Exception as exc:  # noqa: BLE001 - 单条失败隔离，不阻塞后续
                self._error_streak += 1
                self._record_failure(task, user, "error",
                                     f"{type(exc).__name__}: {exc}", attempt)
            finally:
                self._attempt_seconds.append(max(self._clock() - tick, 0.0))
            if self._error_streak >= TEACHER_GONE_STREAK:
                # 老师死了就不会自己活过来：继续跑只会在 failures.jsonl 里
                # 刷出一堆 ConnectionError，还把「本窗新增」的 valid_rate 拖成噪声。
                # 2026-12-07 07:19 老师进程消失后，会话就这么空转了 15 分钟、写了 400+ 条连接拒绝。
                stop_reason = "teacher_gone"
                break

        if len(self._done_hashes) < self.target and attempt >= self.max_tries:
            stop_reason = "max_tries"
        elapsed = max(self._clock() - started, 0.0)
        done = len(self._done_hashes)
        # 本次会话的新增条数：per_sample_s / valid_rate 必须按本次算。
        # 用累计 done 去除本次 elapsed 会把续跑那一晚的吞吐报低一倍（实测 320 累计时算出 2.8s/条，
        # 真实是 7.6s），valid_rate 更会算出 >1 的荒唐值。
        done_session = max(done - self._resumed_from, 0)
        summary = {
            "target": self.target, "done": done, "done_session": done_session,
            "resumed_from": self._resumed_from,
            "failed": self._failed, "duplicates": self._duplicates,
            "by_task": dict(sorted(self._by_task.items())),
            "tries": attempt, "max_tries": self.max_tries,
            "output_dir": str(self.dir), "backend": self.model_tag,
            "started_at": started_at, "finished_at": now_iso(),
            "completed": done >= self.target,
            "stop_reason": stop_reason if done < self.target else "target",
            "elapsed_s": round(elapsed, 1),
            "per_sample_s": round(elapsed / done_session, 1) if done_session else None,
            "valid_rate": round(done_session / attempt, 3) if attempt else None,
            "repair_retries": self.repair_retries,
            "repair_attempts": self._repair_attempts,
            "repair_ok": self._repair_ok,
            "horizon_audit": self._horizon_audit(),
            "attempt_p50_s": round(sorted(self._attempt_seconds)[len(self._attempt_seconds) // 2], 1)
            if self._attempt_seconds else None,
            "time_budget_s": self.time_budget_s,
            "stop_at": self.stop_at.isoformat(timespec="seconds") if self.stop_at else None,
            "ram_avail_gb_at_stop": self._ram_avail_at_stop,
        }
        self._write_manifest(summary)
        return summary

    def _write_manifest(self, summary: dict[str, Any]) -> None:
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        tmp.replace(self.manifest_path)


def _parse_until(text: str) -> datetime:
    """把 ``HH:MM`` 折成最近的将来时刻：已过就顺延到明天，避免写出已过期的截止点。"""
    try:
        hh, mm = (int(x) for x in text.strip().split(":"))
        target = datetime.now().astimezone().replace(hour=hh, minute=mm, second=0, microsecond=0)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"--until 需要 HH:MM，收到 {text!r}") from exc
    if target <= datetime.now().astimezone():
        target += timedelta(days=1)
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="离线蒸馏批量生成教师样本（q-014）")
    parser.add_argument("--target", type=int, default=3000,
                        help=f"合格样本目标数，{TARGET_MIN}..{TARGET_MAX}")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--backend", choices=["local", "http"], default="local",
                        help="local=直连 HF 权重（4B）；http=复用 8081 上的 35B 老师")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL, help="http 后端的 OpenAI 兼容地址")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="local 后端的本地权重路径")
    parser.add_argument("--task", default=",".join(
        ["factor_expr", "kb_qa", "announcement_extract", "ai_review"]))
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=500)
    parser.add_argument("--max-tries", type=int, default=None)
    parser.add_argument("--repair-retries", type=int, default=1,
                        help="校验被拒时把错误原因喂回老师重写的次数（0=关闭）")
    parser.add_argument("--budget-seconds", type=float, default=None,
                        help="有界会话：最多跑这么多秒，在样本之间停下（可续跑）")
    parser.add_argument("--until", default=None,
                        help="有界会话：跑到该时刻（HH:MM，已过则顺延到明天）")
    args = parser.parse_args(argv)

    stop_at = None
    if args.until:
        try:
            stop_at = _parse_until(args.until)
        except ValueError as exc:
            print(str(exc), flush=True)
            return 2

    task_ids = [t.strip() for t in args.task.split(",") if t.strip()]
    if args.backend == "http":
        if not teacher_online(args.base_url):
            print(f"老师不在线：{args.base_url}（先起 llama-server 再跑批量）", flush=True)
            return 2
        teacher: TeacherBackend = HttpTeacher(base_url=args.base_url)
        model_tag = DEFAULT_TEACHER_MODEL
    else:
        teacher = DirectModelTeacher(model_path=args.model)
        model_tag = Path(args.model).name
    distiller = BatchDistiller(
        target=args.target, output_dir=args.output_dir, teacher=teacher,
        task_ids=task_ids, temperature=args.temperature, max_tokens=args.max_tokens,
        max_tries=args.max_tries, model_tag=model_tag,
        time_budget_s=args.budget_seconds, stop_at=stop_at,
        repair_retries=args.repair_retries, min_free_ram_gb=MIN_FREE_RAM_GB)
    summary = distiller.run()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["completed"]:
        return 0
    # 老师中途消失与「开跑前就不在线」同一个出口：窗口脚本据此重启老师续跑。
    # 只回报 1（未达 target）会让中途夭折和「正常跑到预算」无法区分，重启逻辑就永远不触发。
    if summary.get("stop_reason") == "teacher_gone":
        return 2
    # 内存见底只说明这个老师该换了（不是任务失败），窗口换一个新的接着跑。
    # 用 5 而不是 3：窗口脚本里 3 已经是「训练窗口/别的 GPU 作业占用，拒绝起跑」。
    if summary.get("stop_reason") == "memory_pressure":
        return 5
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
