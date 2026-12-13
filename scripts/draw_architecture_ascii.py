"""生成字符版架构图，并写回 docs/系统架构.md 的 ARCH 区块。

为什么要字符画：GitHub 渲染 Markdown 里的图片依赖 camo/raw 链接，私有仓库或
移动端经常加载失败；纯文本 + 等宽字体则不受任何权限、网络影响。

对齐问题：中文是双宽字符，手工空格排版必然错位。这里用一个按显示宽度
（East Asian Width）推进光标的画布，盒子、竖线、拐角都按列坐标绘制，
因此换字体、换渲染器都不会跑版。

用法（项目根目录）::

    .\\venv\\Scripts\\python.exe scripts\\draw_architecture_ascii.py        # 打印
    .\\venv\\Scripts\\python.exe scripts\\draw_architecture_ascii.py --write  # 写回 md
"""
from __future__ import annotations

import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "系统架构.md"
BEGIN = "<!-- ARCH:BEGIN -->"
END = "<!-- ARCH:END -->"

W = 76


def cw(ch: str) -> int:
    return 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1


def width(text: str) -> int:
    return sum(cw(c) for c in text)


class Canvas:
    def __init__(self, w: int, h: int):
        self.w, self.h = w, h
        self.grid = [[" "] * w for _ in range(h)]
        self.cont = [[False] * w for _ in range(h)]

    def put(self, x: int, y: int, ch: str) -> None:
        if 0 <= y < self.h and 0 <= x < self.w:
            self.grid[y][x] = ch
            if cw(ch) == 2 and x + 1 < self.w:
                self.cont[y][x + 1] = True

    def text(self, x: int, y: int, s: str) -> int:
        for ch in s:
            self.put(x, y, ch)
            x += cw(ch)
        return x

    def hline(self, x1: int, x2: int, y: int, ch: str = "─") -> None:
        for x in range(x1, x2 + 1):
            self.put(x, y, ch)

    def box(self, x: int, y: int, w: int, h: int, lines: list[str]) -> None:
        assert h == len(lines) + 2, f"box height mismatch: {lines}"
        self.put(x, y, "┌")
        self.hline(x + 1, x + w - 2, y)
        self.put(x + w - 1, y, "┐")
        for i, line in enumerate(lines):
            row = y + 1 + i
            self.put(x, row, "│")
            self.put(x + w - 1, row, "│")
            if width(line) > w - 2:
                raise ValueError(f"内容超宽({width(line)}>{w - 2}): {line}")
            self.text(x + 1, row, line)
        self.put(x, y + h - 1, "└")
        self.hline(x + 1, x + w - 2, y + h - 1)
        self.put(x + w - 1, y + h - 1, "┘")

    def section(self, y: int, label: str) -> None:
        head = f"── {label} "
        self.text(0, y, head)
        self.hline(width(head), self.w - 1, y)

    def render(self) -> str:
        out = []
        for y in range(self.h):
            row = []
            for x in range(self.w):
                if self.cont[y][x]:
                    continue
                row.append(self.grid[y][x])
            line = "".join(row).rstrip()
            out.append(line)
        while out and not out[-1]:
            out.pop()
        return "\n".join(out)


def build() -> str:
    cv = Canvas(W, 74)

    cv.text(0, 0, "A 股量化选股系统 · 架构图（字符版）")
    cv.text(0, 1, "核对 2026-12-04 ｜ ①→②→③ 是执行顺序，④ 供数据，⑤ 是产物，⑥ 是日志")

    # ── ① 入口层 ──────────────────────────────────────────────
    cv.section(3, "① 入口层")
    cv.box(0, 4, 24, 4, [" main.py / Selector", " CLI：init / run"])
    cv.box(26, 4, 24, 4, [" daily_pipeline.py", " 更新→选股→模拟→通知"])
    cv.box(52, 4, 24, 4, [" webui/gateway.py", " 对话入口 :8090"])

    for x in (11, 37, 63):
        cv.put(x, 8, "│")
    cv.put(11, 9, "└")
    cv.hline(12, 62, 9)
    cv.put(37, 9, "┬")
    cv.put(63, 9, "┘")
    cv.put(37, 10, "▼")

    # ── ② 编排与门禁 ──────────────────────────────────────────
    cv.section(11, "② 编排与门禁")
    cv.box(15, 12, 46, 3, [" run_selection() 建上下文 · 串 8 个 Stage"])
    cv.put(37, 15, "▼")
    cv.box(5, 16, 66, 4, [
        " prepare_selection 门禁链",
        " 更新日线 → 数据质量门禁 → 原版 0AMV → B1 fail-closed",
    ])
    cv.put(37, 20, "▼")

    # ── ③ 流水线 ──────────────────────────────────────────────
    cv.section(21, "③ 流水线（八阶段）")
    row1 = [
        ("① DataLoad", " 装载日线"),
        ("② Indicator", " 指标+归档"),
        ("③ Strategy", " 六策略扫描"),
        ("④ Pattern", " B1 案例相似"),
    ]
    row2 = [
        ("⑤ Signal", " 信号矩阵"),
        ("⑥ AIReview", " AI 复核可选"),
        ("⑦ Score", " 协同评分"),
        ("⑧ Output", " 报告+门禁"),
    ]
    xs = (0, 19, 38, 57)
    for x, (title, note) in zip(xs, row1):
        cv.box(x, 22, 17, 4, [f" {title}", note])
    for x in (17, 36, 55):
        cv.put(x, 23, "▶")

    cv.put(65, 26, "│")
    cv.put(65, 27, "┘")
    cv.hline(9, 64, 27)
    cv.put(8, 27, "┌")
    cv.put(8, 28, "│")
    cv.put(8, 29, "▼")

    for x, (title, note) in zip(xs, row2):
        cv.box(x, 30, 17, 4, [f" {title}", note])
    for x in (17, 36, 55):
        cv.put(x, 31, "▶")

    for y, line in ((34, " ↑ ④ 数据层向 ②③ 供数据；① prepare 阶段负责把日线落成 CSV"),
                    (35, " ↑ ⑧ Output 会再按 0AMV 复核一次 B1，混合运行只过滤 B1 结果")):
        cv.text(0, y, line)

    # ── ④ 数据层 ──────────────────────────────────────────────
    cv.section(37, "④ 数据层")
    cv.box(0, 38, 24, 4, [" DataContext", " 多源数据门面"])
    cv.box(26, 38, 24, 4, [" TdxFetcher / Akshare", " 增量抓取 + 失败回退"])
    cv.box(52, 38, 24, 4, [" CSVManager", " data/前缀/代码.csv"])
    cv.box(0, 42, 36, 4, [" SharedIndicators", " 共享指标计算 · 归档复用"])
    cv.box(37, 42, 39, 4, [" 0AMV：collect / extract", " prepare 判区间，Output 复核 B1"])

    cv.text(0, 47, " ↑ 抓取器写 CSV（唯一落盘格式），DataContext 读 CSV + 实时源对外供数")

    # ── ⑤ 产物与旁路 ──────────────────────────────────────────
    cv.section(49, "⑤ 产物与旁路")
    cv.box(0, 50, 18, 4, [" 选股报告", " JSON + MD"])
    cv.box(19, 50, 18, 4, [" 归档", " selections/"])
    cv.box(38, 50, 18, 4, [" 前向观察", " forward_ledger"])
    cv.box(57, 50, 18, 4, [" 通知", " 钉钉 / 微信"])
    cv.box(0, 54, 18, 4, [" SimAccount", " daily 驱动"])
    cv.box(19, 54, 18, 4, [" 回测", " BacktestEngine"])
    cv.box(38, 54, 18, 4, [" 0AMV 回测", " 原版引擎包装"])
    cv.box(57, 54, 18, 4, [" 跨智能体", " agent_handoff"])

    cv.text(0, 59, " ↑ 报告/归档/观察由 ⑧ Output 触发；通知与模拟账户由 daily_pipeline 旁路触发")

    # ── ⑥ 可观测性 ────────────────────────────────────────────
    cv.section(61, "⑥ 可观测性（全链路埋点）")
    cv.box(0, 62, 76, 4, [
        " utils/logger.py ──▶ app.log + events.jsonl ──▶ utils/run_report.py",
        " 三通道 + run_id 贯穿主进程与子进程；文本 60 天、事件 90 天按天滚动",
    ])

    body = cv.render()
    footer = (
        "\n"
        "注：prepare_selection 失败会直接阻断整个选股；Pipeline 内部某阶段异常只记入\n"
        "errors 并继续跑后续阶段，因此“流水线跑完”不等于每一阶段都成功。\n"
        "联调时 SELECTION_SKIP_GUARDS=1 可跳过数据质量与 0AMV 双重门禁（会打 WARNING 事件）。"
    )
    return body + footer


def write_back(text: str) -> None:
    md = DOC.read_text(encoding="utf-8")
    block = f"{BEGIN}\n```text\n{text}\n```\n{END}"
    if BEGIN in md and END in md:
        head, rest = md.split(BEGIN, 1)
        _, tail = rest.split(END, 1)
        md = head + block + tail
    else:
        raise SystemExit("docs/系统架构.md 缺少 ARCH 标记，先手动插入")
    DOC.write_text(md, encoding="utf-8", newline="\n")
    print(f"written: {DOC}")


if __name__ == "__main__":
    text = build()
    if "--write" in sys.argv:
        write_back(text)
    else:
        print(text)
