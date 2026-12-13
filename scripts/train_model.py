# -*- coding: utf-8 -*-
"""一键跑完模型 v1：训练（walk-forward 岭回归）+ 双方案回测 + 落盘报告/系数/指标。

用法（仓库根目录）：
    .venv\\Scripts\\python.exe scripts\\train_model.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from model import cli, config  # noqa: E402


def main() -> None:
    bundle = cli.run_all(ROOT)
    reports_dir = ROOT / "reports"
    cli.write_report(bundle, reports_dir / config.REPORT_NAME)
    cli.dump_artifacts(bundle, reports_dir)
    print(f"[done] report -> {reports_dir / config.REPORT_NAME}")
    print(f"[done] coefficients -> {reports_dir / config.COEF_CSV}")
    print(f"[done] metrics -> {reports_dir / config.METRICS_JSON}")


if __name__ == "__main__":
    main()
