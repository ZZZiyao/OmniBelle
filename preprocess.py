#!/usr/bin/env python3
"""TOP ntuples -> one HDF5 file. Dependencies: numpy, awkward, uproot, h5py.

Edit HIT_FIELDS/GLOBAL_FIELDS to select and order inputs. By default hits are
restricted to 0..60 ns; optional time and hit-count cuts can be supplied.
Selected hits are sorted by time, then truncated to --max-part. Pion=0, kaon=1.
Globals and the three pulse features use saved training mean/std.
Likelihoods share pooled parameters; pulse features each have their own pair.
Pulse width is clipped to [0, 4] before fitting/applying standardization.
Pulse height/integral use raw values; padding stays zero.
track_cth, sin_track_phi, cos_track_phi, n_hits_div100 and the separate
raw llk dataset are not standardized.
Run training first: parameters are created in ./global_standardization.json
(or loaded when already present), then reused automatically.
--refit-global-stats explicitly replaces them; use only with training data.
Example: python preprocess.py 'train/*.root' -o train.h5 --max-part 128
For a file-number split, use --source-manifest and --split with the desired
time, hit-count, and signed-PDG selection options.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import awkward as ak
import h5py
import numpy as np
import uproot

HIT_FIELDS = ['dgtPixelRow', 'dgtPixelCol', 'dgtTime', 'dgtPulseHeight',
              'dgtModuleID']
              #'dgtTimeError', 'dgtPulseWidth', 'dgtIntegral']
GLOBAL_FIELDS = ['track_p', 'track_cth', 'sin_track_phi', 'cos_track_phi',
                 #'track_pValue', 'eHit_moduleID', 'numPhot', 'numBkg','n_hits_div100',
                 'eHit_x', 'eHit_y', 'eHit_z',
                 #'eHit_pt', 'eHit_eta', 'eHit_phi', 
                 'eHit_time']
LLK_FIELDS = ['ll_e', 'll_mu', 'll_pi', 'll_K', 'll_p', 'll_d']
STANDARD_HITS = ['dgtPulseHeight', 'dgtPulseWidth', 'dgtIntegral']
UNSTANDARDIZED_GLOBALS = ['track_cth', 'sin_track_phi', 'cos_track_phi', 'n_hits_div100']
HIT_PREPROCESSING = {k: 'clip(0,4)' if k == 'dgtPulseWidth' else 'raw' for k in STANDARD_HITS}

# Feature definitions are independent of their output positions.
HITS = {
    'dgtPixelRow': lambda x: x / 8, 'dgtPixelCol': lambda x: x / 16,
    'dgtPixelID': lambda x: x, 'dgtModuleID': lambda x: x,
    'dgtTime': lambda x: x / 60, 'dgtTimeError': lambda x: np.tanh(x),
    'dgtPulseHeight': lambda x: x, 'dgtIntegral': lambda x: x,
    'dgtPulseWidth': lambda x: np.clip(x, 0, 4),
}

HIT_DESCRIPTIONS = {
    'dgtPixelRow': 'row / 8',
    'dgtPixelCol': 'column / 16',
    'dgtPixelID': 'pixel ID unchanged',
    'dgtModuleID': 'moduleID unchanged (1..16); padding 0',
    'dgtTime': 'select 0 <= time <= 60 ns, then time / 60',
    'dgtTimeError': 'tanh(error)',
    'dgtPulseHeight': '(raw height - mean) / scale',
    'dgtPulseWidth': '(clip(raw width, 0, 4) - mean) / scale',
    'dgtIntegral': '(raw integral - mean) / scale',
}


def array(x):
    return ak.to_numpy(x).astype(np.float64)


def log_p(a):
    p = array(a.track_p)
    if np.any(p <= 0):
        raise ValueError('log(track_p) requires positive momentum')
    return np.log(p)


def pt(a):
    return np.hypot(array(a.extHit.eHit_px), array(a.extHit.eHit_py))


def eta(a):
    transverse = pt(a)
    if np.any(transverse <= 0):
        raise ValueError('eHit_eta requires positive eHit_pt')
    return np.arcsinh(array(a.extHit.eHit_pz) / transverse)


# Each global definition specifies its ROOT dependency and raw value.
GLOBALS = {name: ([name], lambda a, n, key=name: array(a[key]))
           for name in ['track_p', 'track_cth', 'track_phi', 'track_pValue', 'numPhot', 'numBkg']}
GLOBALS.update({name: (['extHit'], lambda a, n, key=name: array(a.extHit[key]))
                for name in ['eHit_x', 'eHit_y', 'eHit_z', 'eHit_moduleID', 'eHit_time']})
GLOBALS.update({name: (['logL'], lambda a, n, key=name: array(a.logL[key])) for name in LLK_FIELDS})
GLOBALS.update({
    'log_track_p': (['track_p'], lambda a, n: log_p(a)),
    'sin_track_phi': (['track_phi'], lambda a, n: np.sin(array(a.track_phi))),
    'cos_track_phi': (['track_phi'], lambda a, n: np.cos(array(a.track_phi))),
    'eHit_pt': (['extHit'], lambda a, n: pt(a)),
    'eHit_eta': (['extHit'], lambda a, n: eta(a)),
    'eHit_phi': (['extHit'], lambda a, n: np.arctan2(array(a.extHit.eHit_py), array(a.extHit.eHit_px))),
    'n_hits_div100': ([], lambda a, n: n / 100),
})


def parameter_key(name, args):
    return ('shared_log_likelihood' if name in LLK_FIELDS else
            'log_track_p' if name == 'track_p' and args.log_track_p else name)


def raw_global(name, a, n, args):
    return log_p(a) if name == 'track_p' and args.log_track_p else GLOBALS[name][1](a, n)


def batches(path, args):
    branches = ['PDG', 'evt', 'run', 'logL', 'dgtTime'] + HIT_FIELDS
    for name in GLOBAL_FIELDS:
        branches += GLOBALS[name][0]
    hit_names = list(dict.fromkeys(['dgtTime'] + HIT_FIELDS))
    with uproot.open(path) as root:
        expected_pdg = None
        if args.match_pdg_to_filename:
            match = re.search(r'-(pion|kaon)-\d+\.root$', path.name)
            if match is None:
                raise ValueError(f'{path}: cannot determine species from ROOT filename')
            expected_pdg = 211 if match.group(1) == 'pion' else 321
        offset = 0
        for a in root[args.tree].iterate(list(dict.fromkeys(branches)), step_size=args.chunk_size):
            rows = np.arange(offset, offset + len(a), dtype=np.int64)
            offset += len(a)
            keep = (ak.to_numpy(a.PDG) == expected_pdg if expected_pdg is not None else
                    np.isin(ak.to_numpy(abs(a.PDG)), [211, 321]))
            a, rows = a[keep], rows[keep]
            if not len(a):
                continue
            counts = ak.num(a.dgtTime)
            if any(not ak.all(ak.num(a[k]) == counts) for k in hit_names):
                raise ValueError(f'{path}: inconsistent hit-array lengths')
            keep = np.isfinite(a.dgtTime) & (a.dgtTime >= args.time_min) & (a.dgtTime <= args.time_max)
            window_counts = ak.to_numpy(ak.sum(keep, axis=1))
            event_keep = np.ones(len(a), dtype=bool)
            if args.min_hits is not None:
                event_keep &= window_counts >= args.min_hits
            if args.max_hits is not None:
                event_keep &= window_counts <= args.max_hits
            a, rows, keep = a[event_keep], rows[event_keep], keep[event_keep]
            if not len(a):
                continue
            order = ak.argsort(a.dgtTime[keep], stable=True)
            if args.max_part is not None:
                order = order[:, :args.max_part]
            for name in hit_names:
                a = ak.with_field(a, a[name][keep][order], name)
            yield a, rows, ak.to_numpy(ak.num(a.dgtTime))


def update_moments(moments, key, values):
    x = np.asarray(values, dtype=np.float64).ravel()
    if not np.isfinite(x).all():
        raise ValueError(f'Nonfinite feature: {key}')
    if not x.size:
        return
    count, mean, m2 = moments.get(key, (0, 0., 0.))
    size, batch_mean = len(x), float(x.mean())
    delta, total = batch_mean - mean, count + size
    moments[key] = (total, mean + delta * size / total,
                    m2 + float(np.sum((x - batch_mean) ** 2)) + delta ** 2 * count * size / total)


def scan(paths, args):
    stats = None
    if args.global_stats.exists() and not args.refit_global_stats:
        stats = json.loads(args.global_stats.read_text())
        for name in GLOBAL_FIELDS:
            if name not in UNSTANDARDIZED_GLOBALS:
                p = stats['parameters'][parameter_key(name, args)]
                if not np.isfinite([p['mean'], p['scale']]).all() or p['scale'] <= 0:
                    raise ValueError(f'Invalid global parameters for {name}')
        for name in set(HIT_FIELDS) & set(STANDARD_HITS):
            if stats.get('hit_preprocessing', {}).get(name) != HIT_PREPROCESSING[name]:
                raise ValueError(f'{args.global_stats}: {name} preprocessing changed. Refit on TRAINING files with --refit-global-stats.')
            p = stats.get('hit_parameters', {}).get(name)
            if p is None:
                raise ValueError(f'{args.global_stats}: missing {name} statistics. Refit on TRAINING files with --refit-global-stats.')
            if not np.isfinite([p['mean'], p['scale']]).all() or p['scale'] <= 0:
                raise ValueError(f'Invalid hit parameters for {name}')
        print(f'Reusing standardization parameters: {args.global_stats}')
    moments, hit_moments, maximum, total = {}, {}, 0, 0
    for path in paths:
        selected = 0
        for a, _, n in batches(path, args):
            selected += len(a)
            maximum = max(maximum, int(n.max(initial=0)))
            if stats is None:
                for key in dict.fromkeys(parameter_key(k, args) for k in GLOBAL_FIELDS if k not in UNSTANDARDIZED_GLOBALS):
                    name = next(k for k in GLOBAL_FIELDS if parameter_key(k, args) == key)
                    values = (np.column_stack([array(a.logL[k]) for k in LLK_FIELDS])
                              if key == 'shared_log_likelihood' else raw_global(name, a, n, args))
                    update_moments(moments, key, values)
                for name in STANDARD_HITS:
                    if name in HIT_FIELDS:
                        update_moments(hit_moments, name, HITS[name](array(ak.flatten(a[name]))))
        total += selected
        print(f'{path.name}: selected {selected} entries')
    if not total or not maximum:
        raise ValueError('No selected entries with photon hits')
    if stats is None:
        def parameters(moments):
            params = {}
            for key, (count, mean, m2) in moments.items():
                std = float(np.sqrt(max(0., m2 / count)))
                params[key] = dict(mean=mean, std=std, scale=std if std > 0 else 1., count=int(count))
            return params
        stats = dict(format='top-global-standardization-v1', ddof=0, parameters=parameters(moments),
                     hit_parameters=parameters(hit_moments),
                     hit_preprocessing={k: HIT_PREPROCESSING[k] for k in HIT_FIELDS if k in STANDARD_HITS},
                     feature_keys={k: parameter_key(k, args) for k in GLOBAL_FIELDS if k not in UNSTANDARDIZED_GLOBALS},
                     unstandardized={k: 'retained hit count / 100' if k == 'n_hits_div100' else 'unchanged'
                                     for k in GLOBAL_FIELDS if k in UNSTANDARDIZED_GLOBALS},
                     likelihood_pool=LLK_FIELDS, fit_files=[str(p) for p in paths])
        args.global_stats.parent.mkdir(parents=True, exist_ok=True)
        with args.global_stats.open('w' if args.refit_global_stats else 'x') as f:
            json.dump(stats, f, indent=2, allow_nan=False)
            f.write('\n')
        print(f'Saved standardization parameters: {args.global_stats}')
    return args.max_part or maximum, stats


def convert(paths, args, maximum, stats):
    with h5py.File(args.output, 'x') as f:
        transforms = {k: HIT_DESCRIPTIONS[k] for k in HIT_FIELDS}
        if 'dgtTime' in transforms:
            transforms['dgtTime'] = f'select {args.time_min} <= time <= {args.time_max} ns, then time / 60'
        metadata = dict(point_features=HIT_FIELDS, transforms=transforms, global_features=[
            'log_track_p' if k == 'track_p' and args.log_track_p else k for k in GLOBAL_FIELDS],
            global_standardization=stats, hit_standardization={k: stats['hit_parameters'][k] for k in HIT_FIELDS if k in STANDARD_HITS},
            global_parameter_keys=[parameter_key(k, args) for k in GLOBAL_FIELDS],
            class_labels={'pion': 0, 'kaon': 1}, source_files=[str(p) for p in paths])
        f.attrs.update({k: json.dumps(v) for k, v in metadata.items()})
        f.attrs.update(global_standardization_file=str(args.global_stats.resolve()), max_hits=maximum,
                       log_track_p=args.log_track_p, time_window_ns=[args.time_min, args.time_max], shuffled=False,
                       hit_count_window=[args.min_hits if args.min_hits is not None else -1,
                                         args.max_hits if args.max_hits is not None else -1],
                       max_part=args.max_part if args.max_part is not None else -1,
                       pid_idx=HIT_FIELDS.index('dgtModuleID') if 'dgtModuleID' in HIT_FIELDS else -1,
                       llk_global_indices=[GLOBAL_FIELDS.index(k) if k in GLOBAL_FIELDS else -1 for k in LLK_FIELDS],
                       truth_selection=('signed PDG matches pion/kaon ROOT filename' if args.match_pdg_to_filename
                                        else 'abs(PDG) in [211, 321]'),
                       n_hits_definition='event cut uses hit count after time window, before max-part truncation')
        if 'dgtModuleID' in HIT_FIELDS:
            f.attrs['module_embedding_num_embeddings'] = 17
        for file_index, path in enumerate(paths):
            for a, rows, n in batches(path, args):
                columns = []
                for name in HIT_FIELDS:
                    x = array(ak.flatten(a[name]))
                    if not np.isfinite(x).all() or (name == 'dgtModuleID' and np.any((x < 1) | (x > 16))):
                        raise ValueError(f'Invalid hit feature: {name}')
                    x = HITS[name](x)
                    if name in STANDARD_HITS:
                        p = stats['hit_parameters'][name]
                        x = (x - p['mean']) / p['scale']
                    columns.append(x)
                mask = np.arange(maximum)[None, :] < n[:, None]
                cloud = np.zeros((len(a), maximum, len(HIT_FIELDS)), dtype=np.float32)
                cloud[mask] = np.column_stack(columns)
                globals_ = []
                for name in GLOBAL_FIELDS:
                    x = raw_global(name, a, n, args)
                    if name not in UNSTANDARDIZED_GLOBALS:
                        p = stats['parameters'][parameter_key(name, args)]
                        x = (x - p['mean']) / p['scale']
                    globals_.append(x)
                global_data = np.column_stack(globals_).astype('f4') if globals_ else np.empty((len(a), 0), 'f4')
                if not np.isfinite(cloud).all() or not np.isfinite(global_data).all():
                    raise ValueError('Nonfinite transformed input')
                data = dict(data=cloud, global_=global_data, mask=mask,
                            llk=np.column_stack([array(a.logL[k]) for k in LLK_FIELDS]).astype('f4'),
                            pid=ak.to_numpy(abs(a.PDG) == 321).astype('i8'), truth_pdg=ak.to_numpy(a.PDG).astype('i8'),
                            source_row=rows, source_file=np.full(len(a), file_index, dtype='i8'),
                            evt=ak.to_numpy(a.evt).astype('i8'), run=ak.to_numpy(a.run).astype('i8'))
                data['global'] = data.pop('global_')
                for name, values in data.items():
                    if name not in f:
                        tail = values.shape[1:]
                        f.create_dataset(name, shape=(0, *tail), maxshape=(None, *[s or None for s in tail]),
                                         dtype=values.dtype, chunks=True, compression='gzip', compression_opts=4, shuffle=True)
                    ds = f[name]
                    start = len(ds)
                    ds.resize(start + len(a), axis=0)
                    ds[start:] = values
        f['llk'].attrs.update(columns=json.dumps(LLK_FIELDS), source='topML/logL; stored reconstruction log-likelihoods, unchanged')
        counts = dict(zip(*np.unique(f['pid'][:], return_counts=True)))
        print(f"{args.output}: data={f['data'].shape}, global={f['global'].shape}")
        print('Class counts:', {int(k): int(v) for k, v in counts.items()})


def plot_features(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with h5py.File(path) as f:
        hit_names, global_names = (json.loads(f.attrs[k]) for k in ['point_features', 'global_features'])
        hits = np.concatenate([f['data'][s:s+1000][f['mask'][s:s+1000]] for s in range(0, len(f['pid']), 1000)])
        panels = [('point_features', hit_names, hits),
                  ('global_features', global_names + ['pid'], np.column_stack([f['global'][:], f['pid'][:]])),
                  ('llk', LLK_FIELDS, f['llk'][:])]
        for suffix, names, values in panels:
            cols = 3 if suffix == 'llk' else 4
            rows = int(np.ceil(len(names) / cols))
            fig, axes = plt.subplots(rows, cols, figsize=(4*cols, 3.5*rows), squeeze=False, layout='constrained')
            for j, ax in enumerate(axes.flat):
                if j >= len(names):
                    ax.set_visible(False)
                    continue
                name, x = names[j], values[:, j]
                bins = np.arange(.5, 17.5) if name == 'dgtModuleID' else [-.5, .5, 1.5] if name == 'pid' else 60
                ax.hist(x[np.isfinite(x)], bins=bins, color='#2979b0')
                ax.set(title=name, xlabel='Saved value', ylabel='Hits / bin' if suffix == 'point_features' else 'Entries / bin', yscale='log')
                if name == 'pid':
                    ax.set_xticks([0, 1], ['0: pion', '1: kaon'])
            fig.suptitle(f'{path.name}: {suffix}' + (' (padding excluded)' if suffix == 'point_features' else ''))
            fig.savefig(path.with_name(path.stem + '_' + suffix + '.png'), dpi=150)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('inputs', nargs='*', help='ROOT paths, directories or quoted globs')
    parser.add_argument('-o', '--output', type=Path, required=True)
    parser.add_argument('--tree', default='topML')
    parser.add_argument('--chunk-size', type=int, default=1000)
    parser.add_argument('--max-part', type=int, help='Keep earliest N hits and pad to N')
    parser.add_argument('--time-min', type=float, default=0.)
    parser.add_argument('--time-max', type=float, default=60.)
    parser.add_argument('--min-hits', type=int, help='Minimum hits after the time window, before truncation')
    parser.add_argument('--max-hits', type=int, help='Maximum hits after the time window, before truncation')
    parser.add_argument('--match-pdg-to-filename', action='store_true',
                        help='Keep only signed PDG=211 for pion files or 321 for kaon files')
    parser.add_argument('--source-manifest', type=Path,
                        help='file_manifest.json from preprocess_top_part_exact.py')
    parser.add_argument('--split', choices=('train', 'val', 'test'),
                        help='Select a file-number split from --source-manifest')
    parser.add_argument('--global-stats', type=Path, default=Path('global_standardization.json'))
    parser.add_argument('--refit-global-stats', action='store_true')
    parser.add_argument('--log-track-p', action='store_true')
    parser.add_argument('--plot', action='store_true')
    args = parser.parse_args()
    if args.chunk_size < 1 or (args.max_part is not None and args.max_part < 1):
        parser.error('chunk-size and max-part must be positive')
    if not np.isfinite([args.time_min, args.time_max]).all() or args.time_min > args.time_max:
        parser.error('time-min and time-max must be finite and ordered')
    if ((args.min_hits is not None and args.min_hits < 0) or
            (args.max_hits is not None and args.max_hits < 0) or
            (args.min_hits is not None and args.max_hits is not None and args.min_hits > args.max_hits)):
        parser.error('min-hits and max-hits must be nonnegative and ordered')
    if bool(args.source_manifest) != bool(args.split):
        parser.error('--source-manifest and --split must be supplied together')
    if args.source_manifest and args.inputs:
        parser.error('Use either --source-manifest or positional ROOT inputs')
    if not HIT_FIELDS:
        parser.error('Select at least one HIT_FIELDS entry')
    for fields, definitions in [(HIT_FIELDS, HITS), (GLOBAL_FIELDS, GLOBALS)]:
        if len(set(fields)) != len(fields) or set(fields) - set(definitions):
            parser.error(f'Duplicate or unsupported features: {fields}; supported: {list(definitions)}')
    if args.source_manifest:
        records = json.loads(args.source_manifest.read_text())
        selected = [r for r in records if r['split'] == args.split]
        expected = 160 if args.split == 'train' else 20
        if len(selected) != expected:
            parser.error(f'{args.split}: expected {expected} ROOT files in manifest, found {len(selected)}')
        paths = [Path(r['path']).resolve() for r in selected]
        if len(set(paths)) != len(paths):
            parser.error('Duplicate ROOT path in source manifest')
    else:
        paths = []
        for pattern in args.inputs:
            matches = sorted(glob.glob(pattern))
            if not matches:
                parser.error(f'No input matches {pattern}')
            for match in map(Path, matches):
                paths.extend(sorted(match.glob('*.root')) if match.is_dir() else [match])
        paths = list(dict.fromkeys(p.resolve() for p in paths))
    if not paths or args.output.exists():
        parser.error('No ROOT inputs, or output already exists')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    maximum, stats = scan(paths, args)
    convert(paths, args, maximum, stats)
    if args.plot:
        plot_features(args.output)


if __name__ == '__main__':
    main()
