"""老师工具能力 + 通达信 MCP 的实测取证脚本。

用法::

    python -m qwen_tuning.tool_probe --teacher http://127.0.0.1:8081/v1 --mcp

做三件事：
1. 探测老师端点是否原生支持 tools，打印落到哪一级（native / xml / json）；
2. 若老师在线，真实跑一次 ``research``（默认想法：找出一个换手率类的新因子），
   记录调用到的工具与参数；
3. ``--mcp`` 时启动通达信 MCP 子进程，列出 tools 数量，并实调一次
   sh600519 的行情，截取返回前 200 字。

结果写入 ``data/reports/qwen_tuning/self_train/tool_probe_<时间>.json``。
老师此刻没启动（/health 不通）时如实记录，不伪造调用结果。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from qwen_tuning.agent_tools import ToolBox, _tdx_installed  # noqa: E402
from qwen_tuning.mcp_client import MCPClient, MCPError  # noqa: E402
from qwen_tuning.tool_loop import probe, research  # noqa: E402

REPORT_DIR = PROJECT_ROOT / "data" / "reports" / "qwen_tuning" / "self_train"


def _health(base_url: str) -> bool:
    import requests

    root = base_url[:-3] if base_url.endswith("/v1") else base_url
    try:
        resp = requests.get(f"{root}/health", timeout=3)
        return resp.status_code == 200
    except requests.RequestException:
        return False


def _probe_teacher(base_url: str, model: str) -> dict[str, Any]:
    from utils.llm_client import LLMClient

    client = LLMClient(
        provider="local", base_url=base_url, model=model, timeout=60,
    )
    info = probe(client)
    return {"reachable": True, **info}


def _run_research(base_url: str, model: str, idea: str) -> dict[str, Any]:
    from utils.llm_client import LLMClient
    from qwen_tuning.tasks import TASKS

    client = LLMClient(
        provider="local", base_url=base_url, model=model, timeout=120,
    )
    box = ToolBox()
    try:
        result = research(
            client,
            TASKS["factor_expr"].system_prompt,
            idea,
            box,
            max_steps=3,
            temperature=0.7,
            max_tokens=500,
        )
        return {
            "observations": result["observations"],
            "steps": result["steps"],
            "mode": result["mode"],
            "degraded": result["degraded"],
            "error": result["error"],
            "finish_reason": result.get("finish_reason"),
            "final_content_head": (result["final_content"] or "")[:300],
        }
    finally:
        box.close()


def _probe_mcp() -> dict[str, Any]:
    info: dict[str, Any] = {
        "installed": _tdx_installed(), "connected": False, "tool_count": 0,
        "tools": [], "quote": None, "error": None,
    }
    qwen_py = PROJECT_ROOT / ".venv-qwen" / "Scripts" / "python.exe"
    command = [str(qwen_py if qwen_py.exists() else "python"), "-m", "mcpServer"]
    client: MCPClient | None = None
    try:
        client = MCPClient(command, timeout=30)
        client.connect()
        info["connected"] = True
        tools = client.tools_list()
        info["tool_count"] = len(tools)
        info["tools"] = [str(t.get("name", "")) for t in tools]
        box = ToolBox(mcp_client=client)
        info["quote"] = box.execute("tdx_quote", {"code": "sh600519"})
    except MCPError as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"[:300]
    except Exception as exc:  # noqa: BLE001 - 取证脚本本身不炸
        info["error"] = f"{type(exc).__name__}: {exc}"[:300]
    finally:
        if client is not None:
            client.close()
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="老师工具能力 + 通达信 MCP 实测")
    ap.add_argument("--teacher", default="http://127.0.0.1:8081/v1")
    ap.add_argument("--model", default="qwen4")
    ap.add_argument("--idea", default="找出一个换手率类的新因子")
    ap.add_argument("--mcp", action="store_true", help="是否探测通达信 MCP")
    args = ap.parse_args(argv)

    report: dict[str, Any] = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "teacher": {"reachable": False, "note": "未探测"},
        "research": {"skipped": True},
        "mcp": {"skipped": True},
    }

    if _health(args.teacher):
        print(f"[teacher] {args.teacher} 在线，探测原生 tools 支持…")
        try:
            report["teacher"] = _probe_teacher(args.teacher, args.model)
            print(f"[teacher] mode={report['teacher'].get('mode')} "
                  f"native_tools={report['teacher'].get('native_tools')}")
        except Exception as exc:  # noqa: BLE001
            report["teacher"] = {"reachable": True, "error": f"{type(exc).__name__}: {exc}"[:300]}
            print(f"[teacher] 探测异常: {exc}")

        print("[research] 真实跑一轮带工具的研究…")
        try:
            report["research"] = _run_research(args.teacher, args.model, args.idea)
            obs = report["research"].get("observations") or []
            print(f"[research] mode={report['research'].get('mode')} "
                  f"steps={report['research'].get('steps')} 工具调用={len(obs)}")
            for item in obs:
                print(f"  - {item.get('tool')} args={json.dumps(item.get('args'), ensure_ascii=False)} "
                      f"ok={item.get('ok')}")
        except Exception as exc:  # noqa: BLE001
            report["research"] = {"skipped": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
            print(f"[research] 异常: {exc}")
    else:
        report["teacher"] = {"reachable": False, "note": "此刻老师未启动（/health 不通），跳过老师探测与 research"}
        print("[teacher] 此刻老师未启动（/health 不通），跳过老师探测与 research")

    if args.mcp:
        print("[mcp] 启动通达信 MCP 子进程…")
        report["mcp"] = _probe_mcp()
        print(f"[mcp] connected={report['mcp'].get('connected')} "
              f"tools={report['mcp'].get('tool_count')} error={report['mcp'].get('error')}")
        quote = report["mcp"].get("quote")
        if quote is not None:
            print(f"[mcp] sh600519 行情: {json.dumps(quote, ensure_ascii=False)[:200]}")
    else:
        print("[mcp] 未启用（去掉 --mcp 可跳过）")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = REPORT_DIR / f"tool_probe_{stamp}.json"
    out_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[report] 已写入 {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
