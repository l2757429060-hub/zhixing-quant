"""资料库命令行：建索引、查看统计、向本地模型提问。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from knowledge_base.qa import KnowledgeBase  # noqa: E402
from utils.llm_client import LLMClient, LLMError  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m knowledge_base", description="本地资料库问答")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="检索资料并让本地模型回答")
    ask.add_argument("question")
    ask.add_argument("--top", type=int, default=3)
    ask.add_argument("--provider", default=None)
    ask.add_argument("--base-url", default=None)
    ask.add_argument("--no-cache", action="store_true")
    ask.add_argument("--json", action="store_true", dest="as_json")

    index = sub.add_parser("index", help="查看切块与来源统计")
    index.add_argument("--json", action="store_true", dest="as_json")

    args = parser.parse_args(argv)
    kb = KnowledgeBase()

    if args.command == "index":
        stats = kb.stats()
        if args.as_json:
            print(json.dumps(stats, ensure_ascii=False, indent=2))
        else:
            print(f"切块 {stats['chunks']}，来源 {stats['documents']}")
            for source, count in stats["sources"].items():
                print(f"  {source}: {count}")
        return 0

    try:
        client = LLMClient(provider=args.provider, base_url=args.base_url)
        result = kb.ask(
            args.question,
            client=client,
            top_k=args.top,
            use_cache=not args.no_cache,
        )
    except (LLMError, ValueError) as exc:
        print(f"[失败] {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        return 0
    print(result.answer)
    if result.sources:
        print("\n来源：")
        for source in result.sources[:5]:
            print(f"  - {source}")
    print(f"\n[{result.model}{' 缓存' if result.cached else ''}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
