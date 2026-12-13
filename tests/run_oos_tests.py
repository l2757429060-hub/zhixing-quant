"""在没有 pytest 的机器上直接跑 tests/test_oos_eval.py。

用法::

    python tests/run_oos_tests.py

这里不做任何断言逻辑，只是把测试函数按顺序调用一遍，让评测机
（通常只有裸 Python）也能完成回归验证。
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SPEC = importlib.util.spec_from_file_location(
    "test_oos_eval", ROOT / "tests" / "test_oos_eval.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def main() -> int:
    tests = [
        (name, getattr(MODULE, name))
        for name in dir(MODULE)
        if name.startswith("test_") and callable(getattr(MODULE, name))
    ]
    tests.sort()

    passed = 0
    failed = 0
    for name, func in tests:
        try:
            parameters = func.__code__.co_varnames[: func.__code__.co_argcount]
            if parameters:
                with tempfile.TemporaryDirectory() as tmp:
                    func(Path(tmp))
            else:
                func()
            print(f"  [PASS] {name}")
            passed += 1
        except Exception:
            print(f"  [FAIL] {name}")
            traceback.print_exc()
            failed += 1

    print(f"\n{passed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
