"""Probe framing of the reassembled 6315/5409 streams from the Compass capture.

Read-only: verifies the [len]-chained block framing, tries raw-deflate at block
starts, and hexdumps context around anchor-date matches inside decompressed blobs.
"""
import struct
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_compass_pcap import analyze, dump, SIGNATURE, ANCHOR_DATES

CAPTURE = Path(r'D:/a-share-quant-selector-main/reports/compass_network/capture_fd5f82f1a0a74305acb0a16f73e0b54f/download.pcapng')


def get_streams(results):
    """Re-extract reassembled streams by rerunning the reader (flows keyed by remote)."""
    import dpkt
    from collections import defaultdict
    flows = defaultdict(lambda: {'c2s': [], 's2c': []})
    with open(CAPTURE, 'rb') as handle:
        reader = dpkt.pcapng.Reader(handle)
        for ts, buf in reader:
            nibble = buf[0] >> 4 if buf else 0
            ip = dpkt.ip.IP(buf) if nibble == 4 else (dpkt.ip6.IP6(buf) if nibble == 6 else None)
            if ip is None or not isinstance(ip.data, dpkt.tcp.TCP):
                continue
            tcp = ip.data
            src = '.'.join(str(b) for b in ip.src)
            dst = '.'.join(str(b) for b in ip.dst)
            to_server = (dst, tcp.dport) in {('36.248.12.10', 6315), ('36.248.12.20', 5409)}
            if not to_server:
                continue
            key = (dst, tcp.dport, tcp.sport)
            if tcp.data:
                flows[key][('c2s' if to_server else 's2c')].append((tcp.seq, bytes(tcp.data)))
    out = {}
    for key, directions in flows.items():
        out[key] = {d: b''.join(data for _, data in sorted(segs)) for d, segs in directions.items()}
    return out


def try_inflate(data, offset, raw=False):
    try:
        obj = zlib.decompressobj(wbits=-15 if raw else 47)
        out = obj.decompress(data[offset:offset + 262144])
        return out
    except zlib.error:
        return b''


def walk_blocks(stream, starts):
    """Follow [type u16][u32 len] chain from given offsets."""
    chain = []
    pos = starts
    while pos + 6 <= len(stream) and len(chain) < 24:
        w0, length = struct.unpack_from('<HI', stream, pos)
        chain.append((pos, hex(w0), length))
        if length <= 0 or pos + length > len(stream):
            break
        pos += length
    return chain


def main():
    streams = get_streams(analyze.__wrapped__ if hasattr(analyze, '__wrapped__') else None) if False else None
    # Direct extraction (simplest correct path):
    import dpkt
    from collections import defaultdict
    per_flow = defaultdict(lambda: {'c2s': [], 's2c': []})
    with open(CAPTURE, 'rb') as handle:
        for ts, buf in dpkt.pcapng.Reader(handle):
            nibble = buf[0] >> 4 if buf else 0
            ip = dpkt.ip.IP(buf) if nibble == 4 else None
            if ip is None or not isinstance(ip.data, dpkt.tcp.TCP):
                continue
            tcp = ip.data
            dst = '.'.join(str(b) for b in ip.dst)
            src = '.'.join(str(b) for b in ip.src)
            if (dst, tcp.dport) in {('36.248.12.10', 6315), ('36.248.12.20', 5409)}:
                flow, direction = (dst, tcp.dport, tcp.sport), 'c2s'
            elif (src, tcp.sport) in {('36.248.12.10', 6315), ('36.248.12.20', 5409)}:
                flow, direction = (src, tcp.sport, tcp.dport), 's2c'
            else:
                continue
            if tcp.data:
                per_flow[flow][direction].append((tcp.seq, bytes(tcp.data)))

    merged = {flow: {d: b''.join(x for _, x in sorted(segs)) for d, segs in dirs.items()}
              for flow, dirs in per_flow.items()}

    six315 = [k for k in merged if k[1] == 6315]
    for flow in sorted(six315, key=lambda k: merged[k]['s2c'] and merged[k]['c2s']):
        s2c = merged[flow]['s2c']
        print(f'=== {flow[0]}:{flow[1]} local:{flow[2]} s2c={len(s2c)}B')
        print('block@0     :', dump(s2c[:48]))
        print('window 5490 :', dump(s2c[5490:5490 + 72]))
        # follow chain from second block start candidates
        for start in (5510,):
            print('chain from', start, walk_blocks(s2c, start)[:8])
        # raw deflate probes at a few candidate offsets
        for off in (5510, 5510 + 36, 13474, 26948):
            out = try_inflate(s2c, off, raw=True)
            if len(out) > 256:
                print(f'raw-deflate@{off}: {len(out)}B head={dump(out[:64])}')
        out = try_inflate(s2c, 36)
        if out:
            print('zlib@36 head:', dump(out[:64]))
            print('zlib@36 tail:', dump(out[-64:]))

    # biggest 5409 blob: context around anchor dates
    five409 = [k for k in merged if k[1] == 5409]
    for flow in five409:
        s2c = merged[flow]['s2c']
        for magic in (b'\x78\x9c', b'\x78\x01'):
            idx = s2c.find(magic, 689734 - 8 if flow[2] == 60833 else 0)
        # simply decompress the biggest blob of wave 2
        best = (0, b'')
        idx = s2c.find(b'\x78\x9c')
        while idx >= 0:
            out = try_inflate(s2c, idx)
            if len(out) > len(best[1]):
                best = (idx, out)
            idx = s2c.find(b'\x78\x9c', idx + 1)
        blob = best[1]
        print(f'=== 5409 flow local:{flow[2]} biggest zlib@{best[0]} decompressed={len(blob)}B')
        print('head:', dump(blob[:80]))
        for date in ANCHOR_DATES:
            pos = blob.find(struct.pack('<I', date))
            if pos >= 0:
                print(f'anchor {date} @ {pos}:', dump(blob[max(0, pos - 24):pos + 56]))
        if SIGNATURE in blob:
            print('SIGNATURE FOUND at', blob.find(SIGNATURE))
        # look for SH/SZ stock code strings
        for probe in (b'600519', b'000001', b'BJHQ', b'SHKQ', b'SZKQ'):
            cnt = blob.count(probe)
            if cnt:
                print(f'probe {probe!r}: {cnt} occurrences')


if __name__ == '__main__':
    main()
