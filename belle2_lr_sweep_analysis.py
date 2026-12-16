"""Shared, event-aligned metrics for the exact-cut Belle II LR sweep."""

from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path('/pscratch/sd/x/xziyao/belle2_top_part_5_70_exact')
TEST = DATA_ROOT / 'omnibelle_preprocessed/test/test.h5'
PREDICTIONS = DATA_ROOT / 'lr_sweep_a_lite_evaluation'
OUTPUT = ROOT / 'lr_sweep_plots'
CONFIGS = ROOT / 'lr_sweep_configs'
DATASET = 'omnibelle_preprocessed'


def configurations(config_dir=CONFIGS):
    paths = sorted(Path(config_dir).glob('belle2_exact_a_*.yaml'))
    tags = [path.stem for path in paths if '_scratch_' in path.stem or '_finetune_' in path.stem]
    if not tags or len(set(tags)) != len(tags):
        raise ValueError(f'Expected distinct LR sweep configurations in {config_dir}; found {len(tags)}')
    return tags


def load_test(path=TEST):
    with h5py.File(path) as source:
        labels = source['pid'][:].astype(np.int64).reshape(-1)
        pdg = source['truth_pdg'][:].astype(np.int64).reshape(-1)
        llk = source['llk'][:]
    if labels.ndim != 1 or not np.isin(labels, (0, 1)).all():
        raise ValueError('Test labels must use pion=0 and kaon=1')
    if not np.array_equal(pdg, np.where(labels == 0, 211, 321)):
        raise ValueError('Test labels disagree with truth PDG')
    if llk.shape != (len(labels), 6):
        raise ValueError(f'Expected six TOP likelihood columns, got {llk.shape}')
    # llk columns: e, mu, pi, K, p, d. Larger score means more pion-like.
    top_score = llk[:, 2] - llk[:, 3]
    if not np.isfinite(top_score).all():
        raise ValueError('TOP likelihood has nonfinite test scores')
    return labels, top_score


def load_probabilities(tag, labels, root=PREDICTIONS):
    folder = Path(root) / tag
    paths = sorted(folder.glob(f'outputs_{tag}_{DATASET}_*.h5'))
    if len(paths) != 4:
        raise FileNotFoundError(f'Expected four rank HDF5 outputs in {folder}, found {len(paths)}')
    probabilities = np.full((len(labels), 2), np.nan, dtype=np.float32)
    seen = np.zeros(len(labels), dtype=bool)
    for path in paths:
        with h5py.File(path) as source:
            pred = source['prediction'][:]
            file_id = source['file_id'][:].astype(np.int64).reshape(-1)
            row_id = source['row_id'][:].astype(np.int64).reshape(-1)
            output_labels = source['pid'][:].astype(np.int64).reshape(-1)
        n = len(row_id)
        if pred.shape != (n, 2) or len(file_id) != n or len(output_labels) != n:
            raise ValueError(f'Invalid prediction shape in {path}')
        if np.any(file_id != 0) or np.any((row_id < 0) | (row_id >= len(labels))):
            raise ValueError(f'Invalid source coordinates in {path}')
        if len(np.unique(row_id)) != n or seen[row_id].any():
            raise ValueError(f'Duplicate test rows in {path}')
        if not np.array_equal(labels[row_id], output_labels):
            raise ValueError(f'Prediction labels disagree with test HDF5 in {path}')
        if not np.isfinite(pred).all() or np.any((pred < 0) | (pred > 1)):
            raise ValueError(f'Nonfinite or out-of-range probabilities in {path}')
        if not np.allclose(pred.sum(axis=1), 1, atol=1e-4):
            raise ValueError(f'Probabilities do not sum to one in {path}')
        probabilities[row_id] = pred
        seen[row_id] = True
    if not seen.all():
        raise ValueError(f'{tag}: missing {np.count_nonzero(~seen)} test predictions')
    return probabilities


def roc(labels, score, positive=0):
    score = np.asarray(score).reshape(-1)
    if len(score) != len(labels) or not np.isfinite(score).all():
        raise ValueError('ROC needs one finite score per test event')
    truth = labels == positive
    n_positive = int(truth.sum())
    n_negative = len(labels) - n_positive
    if not n_positive or not n_negative:
        raise ValueError('Both classes are required for ROC')
    order = np.argsort(-score, kind='stable')
    sorted_score = score[order]
    sorted_truth = truth[order]
    last = np.r_[np.flatnonzero(np.diff(sorted_score)), len(score) - 1]
    tp = np.cumsum(sorted_truth, dtype=np.int64)[last]
    fp = 1 + last - tp
    tpr = np.r_[0.0, tp / n_positive]
    fpr = np.r_[0.0, fp / n_negative]
    return fpr, tpr


def working_point(efficiency, misid, target=0.9):
    # Match OmniLearned's Belle II comparison: first (lowest mis-ID) point
    # at a repeated efficiency, followed by linear interpolation to 90%.
    unique, first = np.unique(efficiency, return_index=True)
    if not unique[0] <= target <= unique[-1]:
        raise ValueError('Target efficiency is outside the ROC range')
    return float(np.interp(target, unique, misid[first]))


def measure(labels, pion_score):
    k_misid, pi_eff = roc(labels, pion_score, positive=0)
    pi_misid, k_eff = roc(labels, -np.asarray(pion_score), positive=1)
    kaon_misid = working_point(pi_eff, k_misid)
    pion_misid = working_point(k_eff, pi_misid)
    at = int(np.searchsorted(pi_eff, 0.9, side='left'))
    return {
        'kaon_misid_at_90pct_pion_efficiency': kaon_misid,
        'kaon_rejection_at_90pct_pion_efficiency': 1.0 - kaon_misid,
        'pion_misid_at_90pct_kaon_efficiency': pion_misid,
        'pion_rejection_at_90pct_kaon_efficiency': None if pion_misid == 0 else 1.0 / pion_misid,
        'auc_pion_positive': float(np.trapezoid(pi_eff, k_misid)),
        'empirical_pion_efficiency': float(pi_eff[at]),
        'empirical_kaon_misid': float(k_misid[at]),
        'unique_pion_scores': int(np.unique(pion_score).size),
    }, (pi_eff, 1.0 - k_misid)
