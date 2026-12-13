"""
参考文献加载器 — 将Z哥战法资料注入AI分析。

数据来源:
  reference_text.txt     — 8篇反心理特征
  reference_full.txt     — 反心理+筹码分布+活跃市值 (完整)
  reference_secondary.txt — 买方知识圈+特邀课程 (宏观/行业)

用法:
  from ai_selector.reference_loader import load_references, inject_into_prompt
  enriched = inject_into_prompt(base_system_prompt)
"""
from pathlib import Path
from typing import Optional

REF_DIR = Path(__file__).parent / "references"

# 缓存
_cache = {}


def _read(path: Path, max_chars: int = 0) -> str:
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8")
    if max_chars and len(text) > max_chars:
        text = text[:max_chars]
        # 截断到最后一个完整句
        cut = max(text.rfind("。"), text.rfind("\n\n"), text.rfind("."))
        if cut > max_chars // 2:
            text = text[:cut + 1]
    return text


def load_anti_psychology() -> str:
    """8篇反心理特征 — 交易纪律核心。"""
    if "anti" not in _cache:
        _cache["anti"] = _read(REF_DIR / "reference_text.txt", 2500)
    return _cache["anti"]


def load_macro() -> str:
    """最新买方知识圈 — 宏观背景。取文件末尾（最新内容）。"""
    if "macro" not in _cache:
        text = _read(REF_DIR / "reference_secondary.txt", 5000)
        if len(text) > 3000:
            text = text[-3000:]  # 取最新的
        _cache["macro"] = text
    return _cache["macro"]


def load_full() -> str:
    """完整参考（反心理+筹码分布+活跃市值）。"""
    if "full" not in _cache:
        _cache["full"] = _read(REF_DIR / "reference_full.txt", 6000)
    return _cache["full"]


def load_references() -> dict:
    """加载所有参考文献。"""
    return {
        "anti_psychology": load_anti_psychology(),
        "macro": load_macro(),
        "full": load_full(),
    }


def inject_into_prompt(base_prompt: str) -> str:
    """将参考文献注入 system prompt。

    策略：核心战法框架用硬编码（确保一致性），
    参考文献作为「补充知识」追加。
    """
    refs = load_references()
    parts = [base_prompt]

    if refs["anti_psychology"]:
        parts.append(
            "\n\n# 【参考文献】Z哥交易反心理特征（8篇合辑）\n"
            "以下是Z哥2017年发表的8篇反心理特征文章，是交易纪律的最高准则。\n"
            + refs["anti_psychology"]
        )

    if refs["macro"]:
        parts.append(
            "\n\n# 【参考文献】近期买方知识圈宏观背景\n"
            "以下是最新的宏观市场分析，用于判断当前市场环境和行业轮动方向。\n"
            + refs["macro"]
        )

    return "\n".join(parts)
