"""q-615：价格源可用性矩阵探测脚本的单测。

钉住三件事（探针最容易骗自己的地方）：
1. 字段口径：收盘价在第几列、行情日期在第几列——列错一位，价格就变成"开盘价"，
   而且数字看起来仍然像价格，不会报错；
2. 失败降级：端点挂掉（今天 akshare 就是这样）必须被记录成 0% 失败，
   而不是抛异常把整个矩阵打个缺口，也不是拿旧值冒充成功；
3. 矩阵渲染：三源齐全、成功率/延迟/批次/字段口径都在表里，dry-run 离线可跑。
"""
from __future__ import annotations

import json

import pytest

from scripts import price_source_probe as psp

TENCENT_FIX = (
    'v_sh600519="1~贵州茅台~600519~1532.88~1513.00~1518.00~43230~24019~19211~'
    '1532.00~4~1531.00~2~1530.90~1~1530.11~1~1530.10~2~1532.88~1~1532.90~2~'
    '1532.94~3~1532.95~44~1532.98~11~~20261207161442~19.88~1.31~1532.88~'
    '1507.50~1532.88/43230/6585975168~43230~658598~0.35~23.32~~1532.88~'
    '1507.50~1.68~19162.25~19162.25";'
)
SINA_FIX = (
    'var hq_str_sh600519="贵州茅台,1518.000,1513.000,1532.880,1532.880,1507.500,'
    '1532.000,1532.880,4323007,6585975168.000,400,1532.000,200,1531.000,100,'
    '1530.900,100,1530.110,200,1530.100,129,1532.880,200,1532.900,300,1532.940,'
    '4400,1532.950,1100,1532.980,2026-12-07,15:34:58,00,D|2600|3985488.00";'
)


def test_parse_tencent_close_is_field_3_and_has_no_date():
    rec = psp.parse_tencent(TENCENT_FIX)["600519"]
    assert rec["price"] == 1532.88          # ~ 分隔 0 基第 4 列
    assert rec["prev_close"] == 1513.00
    assert rec["stamp"] == "20261207161442"
    assert rec["date"] == ""                # 腾讯不单列行情日期


def test_parse_sina_close_is_field_3_and_date_is_field_30():
    rec = psp.parse_sina(SINA_FIX)["600519"]
    assert rec["price"] == 1532.88          # 逗号分隔 0 基第 4 列
    assert rec["prev_close"] == 1513.00
    assert rec["date"] == "2026-12-07"      # 0 基第 31 列：行情日期确实带
    assert rec["time"] == "15:34:58"


def test_probe_degrades_on_endpoint_failure_without_raising():
    failing = psp.FakeOpener(
        {}, fail={"qt.gtimg.cn": "RemoteDisconnected"}, delay=0.001)
    res = psp.probe_tencent(3, ["600519"], get=failing)
    assert res.success_rate == 0.0
    assert res.latency_ms is None
    assert all("RemoteDisconnected" in a.error for a in res.attempts)
    # 失败被渲染成 0%，而不是把报告打整个缺口
    text = psp.render_matrix([res], {"generated_at": "t"})
    assert "0%（0/3）" in text and "不可用" in text


def test_matrix_lists_three_sources_with_field_ledger():
    payload = psp.run(dry_run=True)
    text = payload["matrix"]
    for name in ("腾讯 qt.gtimg.cn", "新浪 hq.sinajs.cn", "akshare stock_zh_a_spot_em"):
        assert name in text
    assert "收盘价列位" in text and "行情日期" in text
    assert "RemoteDisconnected" in text     # 失败原因原样入表
    assert payload["meta"]["dry_run"] is True
    assert {r["name"] for r in payload["results"]} == {
        "腾讯 qt.gtimg.cn", "新浪 hq.sinajs.cn", "akshare stock_zh_a_spot_em"}


def test_dry_run_cli_is_offline(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("dry-run 不应联网")

    monkeypatch.setattr(psp, "http_get", boom)
    assert psp.main(["--dry-run"]) == 0


def test_ladder_uses_real_universe_so_shortfall_means_endpoint_truncation():
    universe = [f"{600000 + i:06d}" for i in range(200)]
    seen = []

    def fake_fetch(sample):
        seen.append(len(sample))
        return len(sample)

    rows = psp.ladder(fake_fetch, [6, 30, 100], universe=universe)
    assert [r["requested"] for r in rows] == [6, 30, 100]
    assert all(r["returned"] == r["requested"] for r in rows)
    assert seen == [6, 30, 100]
