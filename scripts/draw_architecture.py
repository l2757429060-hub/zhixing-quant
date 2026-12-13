"""生成系统架构图（docs/system-architecture.png）。

纯 matplotlib 绘制，不依赖 graphviz / mermaid-cli，中文用微软雅黑。
内容与 docs/系统架构.md 对齐，核对日期 2026-12-04 的代码调用关系：
入口 → 编排与门禁 → 八阶段流水线 → 数据层 → 产物与旁路 → 可观测性。

用法（项目根目录）::

    .\\venv\\Scripts\\python.exe scripts\\draw_architecture.py

"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT_PNG = ROOT / "docs" / "system-architecture.png"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

W, H = 100.0, 70.0
INK = "#1F2328"
MUTED = "#6B7280"
LINE = "#4B5563"

# ── 配色：一层一类 ────────────────────────────────────────────
C_ENTRY = ("#EAF1FD", "#3D7BE0")
C_GATE = ("#FFF3E2", "#D98324")
C_PIPE = ("#E8F6EC", "#2F9E44")
C_DATA = ("#EFEAFB", "#6B4CBE")
C_OUT = ("#F2F3F5", "#6E7681")
C_OBS = ("#E5F6F8", "#0E8A9C")


def box(x0, x1, y0, y1, title, sub="", fc="#FFFFFF", ec="#888888",
        tfs=9.6, sfs=7.4, dashed=False, bold=False):
    w, h = x1 - x0, y1 - y0
    ax.add_patch(FancyBboxPatch(
        (x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.45",
        linewidth=1.1, edgecolor=ec, facecolor=fc,
        linestyle="--" if dashed else "-", zorder=2,
    ))
    if sub:
        ax.text((x0 + x1) / 2, y0 + h * 0.66, title, ha="center", va="center",
                fontsize=tfs, color=INK, zorder=3,
                fontweight="bold" if bold else "normal")
        ax.text((x0 + x1) / 2, y0 + h * 0.26, sub, ha="center", va="center",
                fontsize=sfs, color=MUTED, zorder=3)
    else:
        ax.text((x0 + x1) / 2, (y0 + y1) / 2, title, ha="center", va="center",
                fontsize=tfs, color=INK, zorder=3,
                fontweight="bold" if bold else "normal")


def band(y0, y1, label):
    ax.add_patch(Rectangle((6.0, y0), 91.0, y1 - y0, facecolor="#F7F8FA",
                           edgecolor="#E3E6EA", linewidth=0.8, zorder=0))
    ax.text(4.2, (y0 + y1) / 2, label, rotation=90, ha="center", va="center",
            fontsize=8.8, color="#4B5563", zorder=3, fontweight="bold")


def arrow(x0, y0, x1, y1, dashed=False, color=LINE, lw=1.2, rad=0.0, head=11):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>", color=color, lw=lw, shrinkA=0, shrinkB=0,
            mutation_scale=head,
            linestyle="--" if dashed else "-",
            connectionstyle=f"arc3,rad={rad}" if rad else "arc3,rad=0",
        ),
        zorder=1,
    )


fig, ax = plt.subplots(figsize=(16.0, 11.2), dpi=180)
fig.patch.set_facecolor("white")
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")

ax.text(3.4, 68.6, "A 股量化选股系统 · 架构图", fontsize=21, color=INK,
        fontweight="bold", va="center")
ax.text(3.4, 66.4,
        "核对日期 2026-12-04　｜　按当前代码调用关系绘制：实线 = 调用 / 数据流，虚线 = 可选、辅助或旁路",
        fontsize=9.2, color=MUTED, va="center")

# ── 六个层带 ──────────────────────────────────────────────────
band(55.2, 64.2, "① 入口层")
band(45.6, 54.4, "② 编排与门禁")
band(35.2, 44.6, "③ 流水线")
band(21.6, 34.2, "④ 数据层")
band(9.2, 20.8, "⑤ 产物与旁路")
band(0.9, 8.4, "⑥ 可观测性")

# ① 入口层
box(7.0, 31.5, 56.6, 62.4, "main.py / Selector", "CLI：init / run --max-stocks",
    *C_ENTRY)
box(34.5, 59.0, 56.6, 62.4, "daily_pipeline.py", "盘后编排：更新→选股→模拟→通知",
    *C_ENTRY)
box(62.0, 96.0, 56.6, 62.4, "webui/gateway.py", "浏览器 / 对话入口（127.0.0.1:8090）",
    *C_ENTRY)

# ② 编排与门禁
box(7.0, 27.0, 46.6, 51.8, "run_selection()", "建 Pipeline 上下文、串 Stage",
    *C_GATE)
box(30.0, 70.0, 46.6, 51.8, "prepare_selection 门禁链",
    "更新日线 → DataQualityChecker → 原版 0AMV → B1 fail-closed", *C_GATE)
box(73.0, 96.0, 46.6, 51.8, "SELECTION_SKIP_GUARDS=1",
    "仅样本联调：跳过双重门禁", *C_GATE, dashed=True, tfs=8.6, sfs=7.2)

# ③ 八阶段
stages = [
    ("1 DataLoad", "装载日线 + 名称/市值"),
    ("2 Indicator", "指标计算、归档复用"),
    ("3 Strategy", "六策略并行扫描"),
    ("4 Pattern", "B1 案例相似度"),
    ("5 Signal", "信号矩阵 / 归档降级"),
    ("6 AIReview", "AI 复核（可选）"),
    ("7 Score", "协同评分、否决/加权"),
    ("8 Output", "报告、归档、门禁复核"),
]
n = len(stages)
x_start, x_end, gap = 7.0, 96.0, 1.5
bw = (x_end - x_start - gap * (n - 1)) / n
for i, (title, sub) in enumerate(stages):
    x0 = x_start + i * (bw + gap)
    box(x0, x0 + bw, 36.4, 42.0, title, sub, *C_PIPE, tfs=8.8, sfs=6.6)
    if i:
        arrow(x0 - gap + 0.25, 39.2, x0 - 0.3, 39.2)

# ④ 数据层
box(7.0, 32.0, 29.0, 32.8, "DataContext", "多源数据门面：行情/信号/研报/新闻/财务/公告",
    *C_DATA, tfs=9.2, sfs=6.6)
box(35.0, 59.0, 29.0, 32.8, "TdxFetcher / AkshareFetcher", "增量抓取、失败回退",
    *C_DATA, tfs=9.0, sfs=6.8)
box(62.0, 88.0, 29.0, 32.8, "SharedIndicators", "共享指标计算与归档复用",
    *C_DATA, tfs=9.2, sfs=7.0)
box(7.0, 39.0, 23.4, 27.2, "CSVManager → data/<前缀>/<代码>.csv",
    "本地日线存储（落盘唯一格式）", *C_DATA, tfs=8.4, sfs=6.8)
box(42.0, 66.0, 23.4, 27.2, "0AMV：collect / extract",
    "OriginalAmvTiming：prepare 判区间、Output 复核 B1", *C_DATA, tfs=8.4, sfs=6.4)
box(69.0, 88.0, 23.4, 27.2, "B1 案例库", "pattern_library 历史图形库",
    *C_DATA, tfs=8.8, sfs=6.8)

# ⑤ 产物与旁路
box(7.0, 26.0, 15.4, 19.6, "通知：钉钉 / 微信", "可配置，失败只告警",
    *C_OUT, tfs=9.0, sfs=6.8)
box(29.0, 49.0, 15.4, 19.6, "forward_ledger", "B1 前向观察记录（每日追加）",
    *C_OUT, tfs=9.0, sfs=6.6)
box(52.0, 73.0, 15.4, 19.6, "归档 selections/", "按时间戳目录 + manifest",
    *C_OUT, tfs=9.0, sfs=6.8)
box(76.0, 96.0, 15.4, 19.6, "选股报告 JSON / Markdown", "最终产物",
    *C_OUT, tfs=8.6, sfs=7.0)
box(7.0, 33.0, 10.6, 14.2, "SimBroker → SimAccount", "独立模拟账户（daily_pipeline 驱动）",
    *C_OUT, tfs=8.8, sfs=6.4)
box(36.0, 70.0, 10.6, 14.2, "BacktestEngine / OriginalAmvEngine",
    "T 日信号 → 次日开盘验证 → 结构离场", *C_OUT, tfs=8.6, sfs=6.6)
box(73.0, 96.0, 10.6, 14.2, "agent_handoff", "跨智能体检查点（辅助）",
    *C_OUT, tfs=8.8, sfs=6.8, dashed=True)

# ⑥ 可观测性
box(7.0, 32.0, 2.2, 6.8, "utils/logger.py", "三通道 + run_id + event/timed", *C_OBS,
    tfs=9.0, sfs=6.6)
box(35.0, 63.0, 2.2, 6.8, "logs/app.log · logs/events.jsonl",
    "文本 60 天／事件 JSONL 90 天，按天滚动", *C_OBS, tfs=8.6, sfs=6.6)
box(66.0, 96.0, 2.2, 6.8, "utils/run_report.py", "按 run_id 汇总阶段耗时、模型、门禁、错误",
    *C_OBS, tfs=9.0, sfs=6.6)
arrow(32.3, 4.5, 34.7, 4.5)
arrow(63.3, 4.5, 65.7, 4.5)

# ── 主链路箭头 ────────────────────────────────────────────────
arrow(12.0, 56.6, 12.0, 52.0)   # CLI
arrow(21.0, 56.6, 18.5, 52.0)   # daily
arrow(30.0, 56.6, 23.0, 52.0)   # webui
arrow(27.3, 49.2, 29.7, 49.2)   # run_selection → prepare
arrow(33.0, 46.6, 12.5, 42.4, rad=-0.06)  # prepare → DataLoad

arrow(19.0, 32.8, 23.0, 36.4, dashed=True)   # DataContext → 流水线
arrow(45.0, 29.0, 34.0, 27.4, dashed=True)   # 抓取 → CSV（写入）
arrow(15.0, 27.2, 13.0, 29.0, dashed=True)   # CSV → DataContext（读取）
arrow(91.0, 36.1, 91.0, 19.9)                # Output → 报告（右侧走廊）
arrow(76.2, 17.5, 73.3, 17.5)                # 报告 → 归档
arrow(52.2, 17.5, 49.3, 17.5)                # 归档 → ledger

# 右侧事件总线：全链路汇入事件流
ax.plot([98.3, 98.3], [41.5, 6.0], color="#0E8A9C", lw=1.1, ls="--", zorder=1)
arrow(98.3, 8.6, 98.3, 6.0, color="#0E8A9C", lw=1.1, dashed=True, head=10)
ax.text(99.3, 24.0, "全链路事件汇入", rotation=90, ha="center", va="center",
        fontsize=7.2, color="#0E8A9C")

# ── 页脚说明 ──────────────────────────────────────────────────
ax.text(3.4, -0.6,
        "阶段异常记入 errors 后继续执行，因此“流水线结束”不等于每阶段成功；"
        "prepare_selection 失败则整个 run_selection 直接阻断。",
        fontsize=7.6, color=MUTED, va="center")

fig.savefig(OUT_PNG, bbox_inches="tight", pad_inches=0.28, facecolor="white")
print(f"written: {OUT_PNG}")
