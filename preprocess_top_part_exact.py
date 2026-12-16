#!/usr/bin/env python3
"""Build the fixed 3-60-20 TOP comparison sample from original ROOT files.

The input files are read only. The output is a new directory with train/val/test
HDF5 files, training-only normalization, and an audit of source files and cuts.
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import awkward as ak
import h5py
import numpy as np
import uproot


FILE_RE = re.compile(r"ntuple-fix-3-60-20-(pion|kaon)-(\d+)\.root$")
SPECIES = {"pion": (211, 0), "kaon": (321, 1)}
SPLITS = ("train", "val", "test")
HIT_FIELDS = ("dgtPixelRow", "dgtPixelCol", "dgtTime")
GLOBAL_FIELDS = ("track_p", "eHit_x", "eHit_z")
LLK_FIELDS = ("ll_e", "ll_mu", "ll_pi", "ll_K", "ll_p", "ll_d")
BRANCHES = ("PDG", "evt", "run", "dgtPixelRow", "dgtPixelCol", "dgtTime",
            "track_p", "extHit", "logL")
MAX_HITS = 41


def discover(source_root):
    found = {}
    for source_split in SPLITS:
        directory = source_root / "root" / source_split
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        for path in directory.glob("ntuple-fix-3-60-20-*.root"):
            match = FILE_RE.fullmatch(path.name)
            if match is None:
                continue
            species, index = match.group(1), int(match.group(2))
            key = (species, index)
            if key in found:
                raise ValueError(f"Duplicate ROOT input for {key}: {found[key]['path']} and {path}")
            target_split = "train" if index < 80 else "val" if index < 90 else "test"
            found[key] = {"species": species, "index": index, "source_split": source_split,
                          "split": target_split, "path": str(path.resolve())}
    expected = {(species, index) for species in SPECIES for index in range(100)}
    if set(found) != expected:
        raise ValueError(f"ROOT coverage differs from 100 files per species: "
                         f"missing={sorted(expected - set(found))}, unexpected={sorted(set(found) - expected)}")
    return sorted(found.values(), key=lambda item: (SPLITS.index(item["split"]),
                                                    item["species"], item["index"]))


def selected_batches(record, chunk_size):
    """Yield selected events, retaining physical units until writing output."""
    path = record["path"]
    expected_pdg, pid = SPECIES[record["species"]]
    with uproot.open(path) as root:
        tree = root["topML"]
        offset = 0
        for batch in tree.iterate(BRANCHES, step_size=chunk_size, library="ak"):
            source_row = np.arange(offset, offset + len(batch), dtype=np.int64)
            offset += len(batch)
            truth = ak.to_numpy(batch.PDG) == expected_pdg
            n_truth = int(truth.sum())
            if not n_truth:
                yield {"seen": len(batch), "truth": 0, "selected": 0}
                continue
            batch, source_row = batch[truth], source_row[truth]
            original_counts = ak.num(batch.dgtTime)
            for field in HIT_FIELDS[:2]:
                if not bool(ak.all(ak.num(batch[field]) == original_counts)):
                    raise ValueError(f"{path}: {field} and dgtTime lengths differ")
            hit_keep = np.isfinite(batch.dgtTime) & (batch.dgtTime >= 5.0) & (batch.dgtTime <= 70.0)
            hit_counts = ak.to_numpy(ak.sum(hit_keep, axis=1))
            event_keep = (hit_counts >= 17) & (hit_counts <= MAX_HITS)
            n_selected = int(event_keep.sum())
            if not n_selected:
                yield {"seen": len(truth), "truth": n_truth, "selected": 0}
                continue
            batch, source_row = batch[event_keep], source_row[event_keep]
            hit_keep, hit_counts = hit_keep[event_keep], hit_counts[event_keep]
            order = ak.argsort(batch.dgtTime[hit_keep], axis=1, stable=True)
            mask = np.arange(MAX_HITS)[None, :] < hit_counts[:, None]
            hit_columns = []
            for field in HIT_FIELDS:
                values = batch[field][hit_keep][order]
                padded = ak.fill_none(ak.pad_none(values, MAX_HITS, clip=True), 0)
                hit_columns.append(ak.to_numpy(padded).astype(np.float32))
            hits = np.stack(hit_columns, axis=-1)
            if not np.isfinite(hits[mask]).all():
                raise ValueError(f"{path}: non-finite selected hit input")
            # Fixed dimensionless scales used by the existing OmniBelle pipeline.
            hits[:, :, 0] /= 8.0
            hits[:, :, 1] /= 16.0
            hits[:, :, 2] /= 70.0
            globals_raw = np.column_stack((ak.to_numpy(batch.track_p),
                                           ak.to_numpy(batch.extHit.eHit_x),
                                           ak.to_numpy(batch.extHit.eHit_z))).astype(np.float64)
            if not np.isfinite(globals_raw).all():
                raise ValueError(f"{path}: non-finite selected global input")
            llk = np.column_stack([ak.to_numpy(batch.logL[field]) for field in LLK_FIELDS])
            yield {"seen": len(truth), "truth": n_truth, "selected": n_selected,
                   "data": hits, "mask": mask, "global_raw": globals_raw,
                   "llk": llk.astype(np.float32),
                   "pid": np.full(n_selected, pid, dtype=np.int8),
                   "truth_pdg": np.full(n_selected, expected_pdg, dtype=np.int32),
                   "source_row": source_row,
                   "evt": ak.to_numpy(batch.evt).astype(np.int64),
                   "run": ak.to_numpy(batch.run).astype(np.int64)}


class Moments:
    def __init__(self, width):
        self.count = 0
        self.mean = np.zeros(width, dtype=np.float64)
        self.m2 = np.zeros(width, dtype=np.float64)

    def add(self, values):
        if not len(values):
            return
        count = len(values)
        mean = values.mean(axis=0)
        delta = mean - self.mean
        total = self.count + count
        self.m2 += np.square(values - mean).sum(axis=0) + delta * delta * self.count * count / total
        self.mean += delta * count / total
        self.count = total

    def result(self):
        if not self.count:
            raise ValueError("Empty training sample")
        std = np.sqrt(np.maximum(0.0, self.m2 / self.count))
        return {name: {"mean": float(mean), "std": float(scale),
                       "scale": float(scale if scale > 0 else 1.0), "count": self.count}
                for name, mean, scale in zip(GLOBAL_FIELDS, self.mean, std)}


def fit_training(records, chunk_size):
    moments = Moments(len(GLOBAL_FIELDS))
    for record in records:
        if record["split"] != "train":
            continue
        for batch in selected_batches(record, chunk_size):
            if batch["selected"]:
                moments.add(batch["global_raw"])
    return moments.result()


def create_datasets(output):
    schema = {"data": ((MAX_HITS, len(HIT_FIELDS)), "f4"),
              "mask": ((MAX_HITS,), "?"), "global": ((len(GLOBAL_FIELDS),), "f4"),
              "global_raw": ((len(GLOBAL_FIELDS),), "f4"),
              "llk": ((len(LLK_FIELDS),), "f4"), "pid": ((), "i1"),
              "truth_pdg": ((), "i4"), "source_file": ((), "i2"),
              "source_row": ((), "i8"), "evt": ((), "i8"), "run": ((), "i8")}
    for name, (tail, dtype) in schema.items():
        output.create_dataset(name, shape=(0, *tail), maxshape=(None, *tail),
                              chunks=(512, *tail), dtype=dtype, compression="gzip",
                              compression_opts=1, shuffle=True)


def append(output, batch, file_id, stats):
    values = {name: batch[name] for name in ("data", "mask", "llk", "pid", "truth_pdg",
                                             "source_row", "evt", "run")}
    raw = batch["global_raw"].astype(np.float32)
    means = np.array([stats[name]["mean"] for name in GLOBAL_FIELDS])
    scales = np.array([stats[name]["scale"] for name in GLOBAL_FIELDS])
    values["global_raw"] = raw
    values["global"] = ((batch["global_raw"] - means) / scales).astype(np.float32)
    values["source_file"] = np.full(batch["selected"], file_id, dtype=np.int16)
    start = len(output["pid"])
    for name, array in values.items():
        dataset = output[name]
        dataset.resize(start + len(array), axis=0)
        dataset[start:] = array


def baseline(test_path):
    with h5py.File(test_path, "r") as data:
        pid = data["pid"][:]
        llk = data["llk"][:]
    score = llk[:, 2].astype(np.float64) - llk[:, 3].astype(np.float64)
    finite = np.isfinite(score)
    score, pion = score[finite], pid[finite] == 0
    order = np.argsort(-score, kind="stable")
    sorted_score, sorted_pion = score[order], pion[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_score) != 0), len(score) - 1]
    pion_pass = np.cumsum(sorted_pion)[ends]
    kaon_pass = ends + 1 - pion_pass
    point = int(np.flatnonzero(pion_pass / pion.sum() >= 0.9)[0])
    return {"total_test_events": int(len(pid)), "finite_likelihood_events": int(finite.sum()),
            "pion_efficiency": float(pion_pass[point] / pion.sum()),
            "kaon_misid_at_90pct_pion_efficiency": float(kaon_pass[point] / (~pion).sum()),
            "score": "ll_pi - ll_K"}


def build(source_root, output, chunk_size):
    if output.exists():
        raise FileExistsError(f"Refusing to replace existing output: {output}")
    records = discover(source_root)
    print(f"Found {len(records)} distinct source ROOT files", flush=True)
    stats = fit_training(records, chunk_size)
    print(f"Fitted global statistics on training files only: {stats}", flush=True)
    output.mkdir(parents=True)
    (output / "file_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    (output / "normalization.json").write_text(json.dumps({
        "fit_split": "train", "fit_file_numbers": [0, 79],
        "fixed_hit_scaling": {"dgtPixelRow": "raw row / 8",
                              "dgtPixelCol": "raw col / 16", "dgtTime": "raw ns / 70"},
        "global_parameters": stats}, indent=2) + "\n")
    counts = Counter()
    for split in SPLITS:
        split_records = [record for record in records if record["split"] == split]
        path = output / split / f"{split}.h5"
        path.parent.mkdir()
        with h5py.File(path, "x") as target:
            create_datasets(target)
            target.attrs.update({
                "point_features": json.dumps(HIT_FIELDS),
                "global_features": json.dumps(GLOBAL_FIELDS),
                "class_labels": json.dumps({"pion": 0, "kaon": 1}),
                "source_files": json.dumps([record["path"] for record in split_records]),
                "normalization": json.dumps(stats),
                "time_window_ns": np.array([5.0, 70.0]),
                "hit_count_window": np.array([17, 41]),
                "max_hits": MAX_HITS, "max_part": MAX_HITS,
                "truth_selection": "signed PDG equals source species: pion=211, kaon=321",
                "selection": "5 <= dgtTime <= 70 ns; 17 <= retained hits <= 41; stable time sort",
                "split": "per species by ROOT file index: train 0-79, val 80-89, test 90-99",
                "shuffled": False,
            })
            for file_id, record in enumerate(split_records):
                for batch in selected_batches(record, chunk_size):
                    for stage in ("seen", "truth", "selected"):
                        counts[(split, record["species"], stage)] += batch[stage]
                    if batch["selected"]:
                        append(target, batch, file_id, stats)
                print(f"{split} {record['species']} {record['index']:02d}: "
                      f"{counts[(split, record['species'], 'selected')]:,} cumulative selected", flush=True)
            target["llk"].attrs["columns"] = json.dumps(LLK_FIELDS)
        print(f"Completed {path}", flush=True)
    summary = {split: {species: {stage: counts[(split, species, stage)]
                                for stage in ("seen", "truth", "selected")}
                       for species in SPECIES} for split in SPLITS}
    summary["top_likelihood_test"] = baseline(output / "test" / "test.h5")
    (output / "selection_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path,
                        default=Path("/global/cfs/cdirs/m5392/belle2"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=2048)
    args = parser.parse_args()
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive")
    build(args.source_root, args.output, args.chunk_size)


if __name__ == "__main__":
    main()
