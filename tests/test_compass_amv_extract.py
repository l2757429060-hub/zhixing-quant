import pytest
from scripts.extract_compass_amv import KEY, RECORD, read_page, extract, verify_anchors


def page(rows):
    return KEY + b''.join(RECORD.pack(*r) for r in rows) + bytes((250-len(rows))*28) + bytes(16)


ROW = (20260904, 182063.3, 184859.9, 176961.9, 178158.1, 1., 2.)


def test_page_values_and_padding():
    rows, offsets, _ = extract(page([ROW]))
    assert offsets == [0]
    assert rows[0][4] == pytest.approx(178158.1, abs=.02)


def test_invalid_ohlc_rejected():
    with pytest.raises(ValueError, match='OHLC'):
        read_page(page([(20260904, 10, 9, 8, 10, 1, 2)]), 0)


def test_duplicate_dates_rejected():
    with pytest.raises(ValueError, match='Duplicate'):
        read_page(page([ROW, ROW]), 0)


def test_truncated_rejected():
    with pytest.raises(ValueError, match='truncated'):
        read_page(KEY, 0)


def test_noncontiguous_chain_rejected():
    with pytest.raises(ValueError, match='contiguous'):
        extract(page([ROW]) + bytes(8) + page([ROW]))


def test_anchor_requires_all_dates():
    with pytest.raises(ValueError, match='anchor mismatch'):
        verify_anchors([ROW])
