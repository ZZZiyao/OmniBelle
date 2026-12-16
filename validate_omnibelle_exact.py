#!/usr/bin/env python3
"""Check OmniBelle normalization preserved the exact-cut TOP event sample."""

import json
from pathlib import Path

import h5py
import numpy as np


BASE = Path('/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact')
EXACT = BASE / 'dataset'
OMNI = BASE / 'omnibelle_preprocessed'
CHUNK = 8192


def check_split(split):
    with h5py.File(EXACT / split / f'{split}.h5', 'r') as exact, \
            h5py.File(OMNI / split / f'{split}.h5', 'r') as omni:
        count = len(exact['pid'])
        assert len(omni['pid']) == count, f'{split}: event count differs'
        assert json.loads(exact.attrs['source_files']) == json.loads(omni.attrs['source_files']), \
            f'{split}: source-file order differs'
        assert tuple(omni.attrs['time_window_ns']) == (5.0, 70.0)
        assert tuple(omni.attrs['hit_count_window']) == (17, 41)
        assert omni['data'].shape == (count, 41, 5)
        assert omni['global'].shape == (count, 8)
        for start in range(0, count, CHUNK):
            stop = min(start + CHUNK, count)
            for name in ('pid', 'truth_pdg', 'source_file', 'source_row', 'evt', 'run', 'llk', 'mask'):
                if not np.array_equal(exact[name][start:stop], omni[name][start:stop]):
                    raise AssertionError(f'{split}: {name} differs at rows {start}:{stop}')
            hit_counts = omni['mask'][start:stop].sum(axis=1)
            if not np.all((hit_counts >= 17) & (hit_counts <= 41)):
                raise AssertionError(f'{split}: hit count outside 17..41')
            a = exact['data'][start:stop]
            b = omni['data'][start:stop]
            if not np.array_equal(a[:, :, :2], b[:, :, :2]):
                raise AssertionError(f'{split}: scaled row/col differ at rows {start}:{stop}')
            if not np.allclose(a[:, :, 2] * 70.0, b[:, :, 2] * 60.0, atol=1e-5):
                raise AssertionError(f'{split}: physical hit times differ at rows {start}:{stop}')
        print(f'{split}: {count:,} events and all checked fields match')


def main():
    stats = json.loads((OMNI / 'global_standardization.json').read_text())
    if len(stats['fit_files']) != 160:
        raise AssertionError('Normalization was not fitted on 160 training ROOT files')
    for split in ('train', 'val', 'test'):
        check_split(split)


if __name__ == '__main__':
    main()
