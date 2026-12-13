"""分段并发下载大模型权重，支持断点续传。

仅用于 Qwen3.5-4B 这类 ModelScope 直链，不引入额外下载器。
"""

from __future__ import annotations

import argparse
import threading
import time
from pathlib import Path

import requests

CHUNK_INDEX = ".chunks.json"


def _remote_size(url: str, session: requests.Session) -> int:
    resp = session.get(
        url, headers={"Range": "bytes=0-0"}, stream=True, timeout=30
    )
    resp.raise_for_status()
    content_range = resp.headers.get("Content-Range", "")
    total = content_range.rsplit("/", 1)[-1]
    if not total.isdigit():
        raise RuntimeError(f"无法读取远端大小: {content_range!r}")
    return int(total)


def _download_range(
    url: str,
    target: Path,
    start: int,
    end: int,
    session: requests.Session,
) -> None:
    existing = target.stat().st_size if target.exists() else 0
    if existing >= end - start + 1:
        return
    headers = {"Range": f"bytes={start + existing}-{end}"}
    with session.get(url, headers=headers, stream=True, timeout=(15, 120)) as resp:
        resp.raise_for_status()
        with target.open("ab") as handle:
            for chunk in resp.iter_content(1024 * 256):
                if chunk:
                    handle.write(chunk)


def download(url: str, dest: Path, parts: int = 8) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    total = _remote_size(url, session)
    chunk = total // parts
    tasks: list[tuple[Path, int, int]] = []
    for index in range(parts):
        start = index * chunk
        end = total - 1 if index == parts - 1 else (index + 1) * chunk - 1
        part_path = dest.with_suffix(dest.suffix + f".part{index}")
        tasks.append((part_path, start, end))

    lock = threading.Lock()
    done = [0]
    failed: list[str] = []

    def worker(part_path: Path, start: int, end: int) -> None:
        try:
            _download_range(url, part_path, start, end, requests.Session())
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{part_path.name}: {exc}")

    threads = [threading.Thread(target=worker, args=task) for task in tasks]
    for thread in threads:
        thread.start()
    while any(thread.is_alive() for thread in threads):
        time.sleep(5)
        now = sum(p.stat().st_size for p, _, _ in tasks if p.exists())
        print(f"{dest.name}: {now / 1024 ** 3:.2f}/{total / 1024 ** 3:.2f} GiB", flush=True)
    for thread in threads:
        thread.join()
    if failed:
        raise RuntimeError("; ".join(failed))

    with dest.open("wb") as out:
        for part_path, _, _ in tasks:
            with part_path.open("rb") as src:
                while block := src.read(1024 * 1024):
                    out.write(block)
    for part_path, _, _ in tasks:
        part_path.unlink()
    if dest.stat().st_size != total:
        raise RuntimeError(f"size mismatch: {dest.stat().st_size} != {total}")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--files", nargs="+", required=True)
    parser.add_argument("--parts", type=int, default=8)
    args = parser.parse_args()

    for name in args.files:
        download(f"{args.base}/{name}", Path(args.out_dir) / name, args.parts)


if __name__ == "__main__":
    main()
