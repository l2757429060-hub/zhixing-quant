from scripts.b1_config_validation import sample_codes, frame_digest
import pandas as pd


def test_sampling_is_order_independent_and_stratified():
    codes = [prefix + f'{i:04d}' for prefix in ('00', '30', '60', '68', '92') for i in range(5)]
    chosen = sample_codes(codes, per_board=2)
    assert chosen == sample_codes(list(reversed(codes)), per_board=2)
    assert len(chosen) == len(set(chosen)) == 8
    assert all(sum(c.startswith(p) for c in chosen) == 2 for p in ('00', '30', '60', '68'))


def test_digest_detects_price_change():
    frame = pd.DataFrame({'close': [10., 11.]})
    original = frame_digest(frame)
    frame.loc[1, 'close'] = 11.01
    assert frame_digest(frame) != original
