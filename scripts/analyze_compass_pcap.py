"""Read-only analyzer for the Compass download capture (pktmon pcapng).

Enumerates TCP flows to the pre-filtered Compass endpoints, classifies payload
(TLS vs plaintext/binary), searches for the Z_SK0AMV page signature, and dumps
hex/ascii samples per flow direction. Never modifies the capture.
"""
import argparse
import json
import struct
import zlib
from collections import defaultdict
from pathlib import Path

import dpkt

TARGETS = {
    ('36.248.12.10', 6315), ('36.248.12.17', 6351),
    ('36.248.12.20', 5409), ('36.248.12.16', 6325),
}
SIGNATURE = b'Z_SK0AMV'
# UI anchor dates/values transcribed from Compass screenshots (extract_compass_amv.py).
ANCHOR_DATES = (20260630, 20260708, 20260731, 20260904)
ANCHOR_VALUES = (261055.6, 246761.6, 198441.5, 182063.3)


def extract_compressed(data):
    """Locate zlib streams (78 01/9c/da) and return (offset, compressed_len, blob)."""
    blobs = []
    for magic in (b'\x78\x9c', b'\x78\x01', b'\x78\xda'):
        index = data.find(magic)
        while index >= 0:
            try:
                obj = zlib.decompressobj()
                out = obj.decompress(data[index:])
                if len(out) >= 16:
                    blobs.append((index, obj.unused_data and (len(data) - index - len(obj.unused_data)) or (len(data) - index), out))
            except zlib.error:
                pass
            index = data.find(magic, index + 1)
    return blobs


def blob_hits(blob):
    hits = {'signature': SIGNATURE in blob}
    for date in ANCHOR_DATES:
        packed = struct.pack('<I', date)
        if packed in blob:
            hits[f'date_{date}_u32le'] = True
    for value in ANCHOR_VALUES:
        if struct.pack('<d', value) in blob:
            hits[f'value_{value}_f64le'] = True
        if struct.pack('<f', value) in blob:
            hits[f'value_{value}_f32le'] = True
    return hits


def classify(payload):
    if not payload:
        return 'empty'
    if len(payload) >= 5 and payload[0] == 0x16 and payload[1] == 0x03:
        return 'tls_handshake'
    if len(payload) >= 3 and payload[0] in (0x14, 0x15, 0x17) and payload[1] == 0x03 and payload[2] in (0x00, 0x01, 0x02, 0x03, 0x04):
        return 'tls_record'
    printable = sum(32 <= b < 127 or b in (9, 10, 13) for b in payload)
    if printable / len(payload) > 0.85:
        return 'ascii'
    return 'binary'


def reassemble(segments):
    """Order segments by sequence number, drop duplicates, join payload."""
    if not segments:
        return b''
    base = min(seq for seq, _ in segments if seq is not None)
    seen, chunks = set(), []
    for seq, data in sorted(segments, key=lambda s: s[0]):
        if seq in seen:
            continue
        seen.add(seq)
        chunks.append(data)
    return b''.join(chunks)


def analyze(pcap_path):
    flows = defaultdict(lambda: {'c2s': [], 's2c': [], 'syn_ts': None,
                                 'first_ts': None, 'last_ts': None,
                                 'c2s_bytes': 0, 's2c_bytes': 0})
    with open(pcap_path, 'rb') as handle:
        reader = (dpkt.pcapng.Reader if pcap_path.suffix == '.pcapng' else dpkt.pcap.Reader)(handle)
        for ts, buf in reader:
            try:
                # pktmon etl2pcap labels LINKTYPE_ETHERNET but emits raw IPv4/IPv6;
                # auto-detect the internet-layer version instead of trusting the IDB.
                nibble = buf[0] >> 4 if buf else 0
                if nibble == 4:
                    ip = dpkt.ip.IP(buf)
                elif nibble == 6:
                    ip = dpkt.ip6.IP6(buf)
                else:
                    ip = dpkt.ethernet.Ethernet(buf)
            except (dpkt.UnpackError, IndexError):
                continue
            tcp = ip.data
            if not isinstance(tcp, dpkt.tcp.TCP):
                continue
            src, dst = socket_str(ip.src), socket_str(ip.dst)
            sport, dport = tcp.sport, tcp.dport
            if (dst, dport) not in TARGETS and (src, sport) not in TARGETS:
                continue
            to_server = (dst, dport) in TARGETS
            key = ((src, sport), (dst, dport)) if to_server else ((dst, dport), (src, sport))
            flow = flows[key]
            payload = bytes(tcp.data)
            flow['first_ts'] = flow['first_ts'] or ts
            flow['last_ts'] = ts
            if tcp.flags & dpkt.tcp.TH_SYN and not tcp.flags & dpkt.tcp.TH_ACK:
                flow['syn_ts'] = flow['syn_ts'] or ts
            if to_server:
                flow['c2s_bytes'] += len(payload)
                if payload:
                    flow['c2s'].append((tcp.seq, payload))
            else:
                flow['s2c_bytes'] += len(payload)
                if payload:
                    flow['s2c'].append((tcp.seq, payload))

    results = []
    for key, flow in sorted(flows.items(), key=lambda kv: kv[1]['first_ts'] or 0):
        (local, lport), (remote, rport) = key
        c2s = reassemble(flow['c2s'])
        s2c = reassemble(flow['s2c'])
        compressed = {
            direction: [(off, clen, blob_hits(blob)) for off, clen, blob in extract_compressed(stream)]
            for direction, stream in (('c2s', c2s), ('s2c', s2c))
        }
        first_blob = ''
        s2c_blobs = extract_compressed(s2c)
        if s2c_blobs:
            biggest = max(s2c_blobs, key=lambda b: b[2].__len__())
            first_blob = dump(biggest[2][:96])
        results.append({
            'local': f'{local}:{lport}', 'remote': f'{remote}:{rport}',
            'syn_time': fmt_ts(flow['syn_ts']), 'first_payload': fmt_ts(flow['first_ts']),
            'last_payload': fmt_ts(flow['last_ts']),
            'c2s_bytes': flow['c2s_bytes'], 's2c_bytes': flow['s2c_bytes'],
            'c2s_class': classify(c2s), 's2c_class': classify(s2c),
            'signature_Z_SK0AMV': {'c2s': SIGNATURE in c2s, 's2c': SIGNATURE in s2c},
            'zlib_blobs_c2s': len(compressed['c2s']), 'zlib_blobs_s2c': len(compressed['s2c']),
            'zlob_blob_hits': compressed,
            'largest_s2c_decompressed_head': first_blob,
            'sample_c2s_head': dump(c2s[:96]), 'sample_s2c_head': dump(s2c[:96]),
            'sample_c2s_mid': dump(c2s[len(c2s)//2:len(c2s)//2 + 64]) if len(c2s) > 192 else '',
            'sample_s2c_mid': dump(s2c[len(s2c)//2:len(s2c)//2 + 64]) if len(s2c) > 192 else '',
        })
    return results


def socket_str(raw):
    return '.'.join(str(b) for b in raw)


def fmt_ts(ts):
    if ts is None:
        return None
    import datetime
    return datetime.datetime.utcfromtimestamp(ts).isoformat(timespec='seconds')


def dump(data):
    if not data:
        return ''
    hex_part = data.hex(' ')
    ascii_part = ''.join(chr(b) if 32 <= b < 127 else '.' for b in data)
    return f'{hex_part} | {ascii_part}'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    results = analyze(args.capture)
    report = {
        'capture': str(args.capture.resolve()),
        'flows': results,
        'signature_hits': sum(1 for r in results if r['signature_Z_SK0AMV']['s2c'] or r['signature_Z_SK0AMV']['c2s']),
        'note': 'Read-only analysis; raw capture stays local.',
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    for r in results:
        print(f"{r['remote']:<22} c2s={r['c2s_bytes']:>9}B {r['c2s_class']:<13} "
              f"s2c={r['s2c_bytes']:>10}B {r['s2c_class']:<13} sig={r['signature_Z_SK0AMV']}")
    print(f"flows={len(results)} signature_hits={report['signature_hits']}")


if __name__ == '__main__':
    main()
