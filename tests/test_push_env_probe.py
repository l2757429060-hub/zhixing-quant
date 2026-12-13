"""push_env_probe 单测（q-591）：三处来源解析 + 归因 + 「只读」硬约束。

为什么单独钉这些：这台机器「git 必走 127.0.0.1:7890」的唯一来源是
`~/.gitconfig` 里的 `http.https://github.com.proxy`，而同机放着一个
`WinINET ProxyServer=127.0.0.1:7890 但 ProxyEnable=0` 的诱饵——解析器要是把
WinINET 也当成「生效」，归因就会指错人，后面的人照着改注册表什么也修不好。
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load():
    spec = importlib.util.spec_from_file_location("push_env_probe_under_test",
                                                  ROOT / "ops" / "push_env_probe.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GITCONFIG_TEXT = (
    "file:C:/Users/user/.gitconfig\thttp.https://github.com.proxy=http://127.0.0.1:7890\n"
    "file:C:/Users/user/.gitconfig\tcredential.helper=store\n"
    "file:D:/Projects/a-share-quant-selector/.git/config\tcore.bare=false\n"
)


def test_parse_git_config_keeps_url_scoped_proxy_only():
    m = _load()
    entries = m.parse_git_config(GITCONFIG_TEXT)
    assert len(entries) == 1, entries
    e = entries[0]
    assert e["key"] == "http.https://github.com.proxy"
    assert e["value"] == "http://127.0.0.1:7890"
    assert e["url"] == "github.com"
    assert e["scope"] == "global"


def test_parse_git_config_accepts_show_scope_columns():
    m = _load()
    text = "global\tfile:C:/Users/user/.gitconfig\thttp.proxy=http://127.0.0.1:7890\n"
    entries = m.parse_git_config(text)
    assert entries and entries[0]["key"] == "http.proxy" and entries[0]["url"] == ""


def test_git_proxy_for_host_url_scoped_beats_global():
    m = _load()
    entries = [
        {"key": "http.proxy", "value": "http://10.0.0.1:8080", "url": "", "scope": "global", "origin": ""},
        {"key": "http.https://github.com.proxy", "value": "http://127.0.0.1:7890",
         "url": "github.com", "scope": "global", "origin": ""},
        {"key": "http.https://gitlab.com.proxy", "value": "http://127.0.0.1:7891",
         "url": "gitlab.com", "scope": "global", "origin": ""},
    ]
    hit = m.git_proxy_for_host(entries, "github.com")
    assert hit["value"] == "http://127.0.0.1:7890"
    # 空值也是「命中」：git 的口径里空值 = 显式禁用，不能被当成「没配」
    empty = [{"key": "http.https://github.com.proxy", "value": "", "url": "github.com",
              "scope": "global", "origin": ""}]
    assert m.git_proxy_for_host(empty, "github.com")["value"] == ""


def test_parse_env_and_registry_proxies_mask_credentials():
    m = _load()
    env = m.parse_env_proxies({"HTTPS_PROXY": "http://u:secret@127.0.0.1:7890",
                               "no_proxy": "127.0.0.1,localhost", "PATH": "x"})
    assert set(env) == {"https_proxy", "no_proxy"}
    assert "secret" not in env["https_proxy"] and "***" in env["https_proxy"]
    reg = ("HKEY_CURRENT_USER\\Environment\n"
           "    HTTPS_PROXY    REG_SZ    http://127.0.0.1:7890\n"
           "    Path    REG_EXPAND_SZ    C:\\x\n")
    assert m.parse_reg_env(reg) == {"https_proxy": "http://127.0.0.1:7890"}


def test_parse_wininet_proxy_enable_is_int():
    m = _load()
    text = ("HKEY_CURRENT_USER\\...\\Internet Settings\n"
            "    ProxyEnable    REG_DWORD    0x0\n"
            "    ProxyServer    REG_SZ    127.0.0.1:7890\n"
            "    AutoConfigURL    REG_SZ    \n")
    got = m.parse_wininet(text)
    assert got["ProxyEnable"] == 0
    assert got["ProxyServer"] == "127.0.0.1:7890"
    on = m.parse_wininet("    ProxyEnable    REG_DWORD    0x1\n")
    assert on["ProxyEnable"] == 1


def test_attribute_gitconfig_is_primary_and_python_stays_direct():
    m = _load()
    entries = m.parse_git_config(GITCONFIG_TEXT)
    win = m.parse_wininet("    ProxyEnable    REG_DWORD    0x0\n"
                          "    ProxyServer    REG_SZ    127.0.0.1:7890\n")
    v = m.attribute(entries, {}, win)
    assert v["primary"] == "gitconfig:http.https://github.com.proxy"
    assert v["git_channel"] == "proxy:http://127.0.0.1:7890"
    assert v["python_channel"] == "direct"
    assert v["wininet_enabled"] is False


def test_attribute_env_only_case():
    m = _load()
    v = m.attribute([], {"https_proxy": "http://127.0.0.1:7890"}, {})
    assert v["primary"] == "env:HTTPS_PROXY"
    assert v["git_channel"] == "proxy:http://127.0.0.1:7890"
    assert v["python_channel"] == "env-proxy:http://127.0.0.1:7890"


def test_attribute_wininet_enabled_still_not_git():
    """诱饵场景：系统代理开着、但 git 与 requests 都不读 WinINET。"""
    m = _load()
    win = m.parse_wininet("    ProxyEnable    REG_DWORD    0x1\n"
                          "    ProxyServer    REG_SZ    127.0.0.1:7890\n")
    v = m.attribute([], {}, win)
    assert v["primary"] == "wininet"
    assert v["git_channel"] == "direct"
    assert v["python_channel"] == "direct"
    assert v["wininet_enabled"] is True


def test_net_probe_is_read_only_no_push():
    m = _load()
    cmds = m.net_probe_commands()
    assert len(cmds) == 2
    flat = " ".join(" ".join(c) for c in cmds)
    assert "ls-remote" in flat
    for bad in ("push", "fetch", "setx", "--global", "config set"):
        assert bad not in flat, f"对照实验只能读，出现禁止动作：{bad}"
    assert cmds[1][1] == "-c" and "proxy=" in cmds[1][2]


def test_journal_direct_count_only_counts_success(tmp_path: Path):
    m = _load()
    journal = tmp_path / "journal.jsonl"
    journal.write_text("\n".join([
        json.dumps({"action": "push", "detail": "直连推送成功 local a → remote b（tree 一致）"},
                   ensure_ascii=False),
        json.dumps({"action": "push", "detail": "直连推送未验证 local a → remote ?"},
                   ensure_ascii=False),
        json.dumps({"action": "gitlock", "detail": "直连推送成功 但这不是 push"},
                   ensure_ascii=False),
    ]), encoding="utf-8")
    got = m.journal_direct_count(journal)
    assert got["count"] == 1 and got["attempts"] == 2 and got["found"] is True


def test_render_flags_primary_and_net_section():
    m = _load()
    report = {
        "env": {"process": {}, "persist_hkcu": {}, "persist_hklm": {}},
        "git": {"entries": m.parse_git_config(GITCONFIG_TEXT), "effective": None},
        "wininet": {"hkcu": {}, "hklm": {}},
        "verdict": m.attribute(m.parse_git_config(GITCONFIG_TEXT), {}, {}),
        "journal": {"count": 3, "attempts": 4, "last": "直连推送成功", "found": True},
        "net": {"cases": [{"case": "default", "status": "fail", "detail": "over proxy 127.0.0.1"},
                          {"case": "proxy-cleared", "status": "ok", "detail": "refs/heads/main"}]},
    }
    text = m.render(report)
    assert "主责来源：**gitconfig:http.https://github.com.proxy**" in text
    assert "只读对照实验" in text and "proxy-cleared：ok" in text
    assert "直连推送成功` 3 条" in text


def test_main_json_with_injected_collector(capsys):
    m = _load()

    def fake_collect(with_net: bool = False):
        return {"env": {"process": {}, "persist_hkcu": {}, "persist_hklm": {}},
                "git": {"entries": [], "effective": None},
                "wininet": {"hkcu": {}, "hklm": {}},
                "verdict": m.attribute([], {}, {}),
                "journal": {"count": 0, "attempts": 0, "last": "", "found": False}}

    rc = m.main(["--json"], collector=fake_collect)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verdict"]["primary"] == "none"
