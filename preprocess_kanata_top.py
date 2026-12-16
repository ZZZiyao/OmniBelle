#!/usr/bin/env python3
"""Build a provenance-preserving Belle II TOP 5--60 ns comparison dataset.

The supplied OmniBelle HDF5 files have already lost hits above 60 ns.  This
script never attempts to infer them.  It reads in bounded chunks and refuses
to replace an existing output dataset.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np


HITS = ["dgtPixelRow", "dgtPixelCol", "dgtTime", "dgtPulseHeight", "dgtModuleID"]
GLOBALS = ["track_p", "track_cth", "sin_track_phi", "cos_track_phi",
           "eHit_x", "eHit_y", "eHit_z", "eHit_time"]
UNSTANDARDIZED_GLOBALS = {"track_cth", "sin_track_phi", "cos_track_phi"}
SPLITS = ("train", "val", "test")
FILE_RE = re.compile(r"ntuple-fix-3-60-20-(pion|kaon)-(\d+)\.root$")
HIT_LIMIT = 41


class Moments:
    def __init__(self):
        self.count = 0
        self.mean = 0.0
        self.m2 = 0.0

    def add(self, values):
        x = np.asarray(values, dtype=np.float64).ravel()
        if not np.isfinite(x).all():
            raise ValueError("Non-finite value while fitting training statistics")
        if not x.size:
            return
        size = x.size
        mean = float(x.mean())
        delta = mean - self.mean
        total = self.count + size
        self.m2 += float(np.square(x - mean).sum()) + delta * delta * self.count * size / total
        self.mean += delta * size / total
        self.count = total

    def result(self):
        if not self.count:
            raise ValueError("Cannot fit normalization on an empty training sample")
        std = float(np.sqrt(max(0.0, self.m2 / self.count)))
        return {"count": int(self.count), "mean": self.mean,
                "std": std, "scale": std if std > 0 else 1.0}


def decode_attr(value):
    return json.loads(value.decode() if isinstance(value, bytes) else value)


def inspect_sources(source_root):
    records = []
    old_stats = None
    seen = set()
    for old_split in SPLITS:
        path = source_root / old_split / f"{old_split}.h5"
        with h5py.File(path, "r") as f:
            required = {"data", "mask", "global", "pid", "truth_pdg", "source_file",
                        "source_row", "llk", "evt", "run"}
            if required - set(f):
                raise ValueError(f"{path}: missing datasets {sorted(required - set(f))}")
            if decode_attr(f.attrs["point_features"]) != HITS or decode_attr(f.attrs["global_features"]) != GLOBALS:
                raise ValueError(f"{path}: unexpected feature order")
            if tuple(f.attrs["time_window_ns"]) != (0.0, 60.0) or int(f.attrs["max_part"]) != 300:
                raise ValueError(f"{path}: expected already-cut 0--60 ns, max_part=300 data")
            if bool(f.attrs["log_track_p"]):
                raise ValueError(f"{path}: unexpected log momentum transform")
            if f["data"].shape[1:] != (300, 5) or f["global"].shape[1:] != (8,):
                raise ValueError(f"{path}: unexpected array dimensions")
            stats = decode_attr(f.attrs["global_standardization"])
            pulse = decode_attr(f.attrs["hit_standardization"])["dgtPulseHeight"]
            selected = {"global": {k: stats["parameters"][k] for k in GLOBALS if k not in UNSTANDARDIZED_GLOBALS},
                        "pulse": pulse}
            if old_stats is None:
                old_stats = selected
            elif selected != old_stats:
                raise ValueError("Input HDF5 files use different normalization parameters")
            names = decode_attr(f.attrs["source_files"])
            source_ids = f["source_file"][:]
            if len(source_ids) != len(f["data"]) or np.any(np.diff(source_ids) < 0):
                raise ValueError(f"{path}: source_file is not sorted or aligned")
            for fid, name in enumerate(names):
                match = FILE_RE.search(Path(name).name)
                if not match:
                    continue
                species, number = match.group(1), int(match.group(2))
                if not 0 <= number <= 99:
                    raise ValueError(f"Unexpected ROOT index in {name}")
                key = (species, number)
                if key in seen:
                    raise ValueError(f"Duplicate target ROOT file: {key}")
                seen.add(key)
                start = int(np.searchsorted(source_ids, fid, side="left"))
                stop = int(np.searchsorted(source_ids, fid, side="right"))
                if start == stop:
                    raise ValueError(f"No entries for {name}")
                split = "train" if number < 80 else "val" if number < 90 else "test"
                records.append({"input": path, "old_split": old_split, "old_fid": fid,
                                "start": start, "stop": stop, "source": name,
                                "species": species, "number": number, "split": split,
                                "pdg": 211 if species == "pion" else 321,
                                "pid": 0 if species == "pion" else 1})
    expected = {(species, number) for species in ("pion", "kaon") for number in range(100)}
    if seen != expected:
        raise ValueError(f"Target ROOT coverage is incomplete: {sorted(expected - seen)}")
    records.sort(key=lambda r: (r["split"], r["species"], r["number"]))
    return records, old_stats


def selected_chunks(record, chunk_size, old_stats):
    """Yield selected raw-physical arrays for one original ROOT file."""
    with h5py.File(record["input"], "r") as f:
        for start in range(record["start"], record["stop"], chunk_size):
            stop = min(start + chunk_size, record["stop"])
            pdg = f["truth_pdg"][start:stop]
            truth = pdg == record["pdg"]
            if not truth.any():
                continue
            x = f["data"][start:stop][truth]
            original_mask = f["mask"][start:stop][truth]
            g = f["global"][start:stop][truth].astype(np.float64)
            rows = f["source_row"][start:stop][truth]
            llk = f["llk"][start:stop][truth]
            evt = f["evt"][start:stop][truth]
            run = f["run"][start:stop][truth]
            if not np.isfinite(x[original_mask]).all() or not np.isfinite(g).all():
                raise ValueError(f"Non-finite source feature in {record['source']}")
            time_ns = x[:, :, 2].astype(np.float64) * 60.0
            keep_hit = original_mask & (time_ns >= 5.0) & (time_ns <= 60.0)
            counts = keep_hit.sum(axis=1)
            keep_event = (counts >= 17) & (counts <= HIT_LIMIT)
            if np.any(keep_event & (original_mask.sum(axis=1) == 300)):
                raise ValueError(
                    f"{record['source']}: a 300-hit-truncated source event would enter the selected sample"
                )
            if not keep_event.any():
                continue
            x, g, rows, llk, evt, run = (a[keep_event] for a in (x, g, rows, llk, evt, run))
            keep_hit, counts, time_ns = keep_hit[keep_event], counts[keep_event], time_ns[keep_event]
            order = np.argsort(np.where(keep_hit, time_ns, np.inf), axis=1, kind="stable")[:, :HIT_LIMIT]
            hits = np.take_along_axis(x, order[:, :, None], axis=1).astype(np.float64)
            mask = np.arange(HIT_LIMIT)[None, :] < counts[:, None]
            hits[~mask] = 0.0
            if not np.all(np.diff(hits[:, :, 2], axis=1)[mask[:, 1:]] >= -1e-6):
                raise ValueError("Hit sorting failed")
            # The first three columns retain their fixed, dimensionless 1/8, 1/16,
            # and 1/60 scalings. Pulse height and selected globals are restored
            # to physical ROOT values before fitting new training-only moments.
            pulse = old_stats["pulse"]
            hits[:, :, 3][mask] = hits[:, :, 3][mask] * pulse["scale"] + pulse["mean"]
            for j, name in enumerate(GLOBALS):
                if name not in UNSTANDARDIZED_GLOBALS:
                    p = old_stats["global"][name]
                    g[:, j] = g[:, j] * p["scale"] + p["mean"]
            yield hits, mask, g, rows, llk, evt, run


def fit_training(records, chunk_size, old_stats):
    moments = {"dgtPulseHeight": Moments(), **{name: Moments() for name in GLOBALS if name not in UNSTANDARDIZED_GLOBALS}}
    counts = Counter()
    for record in records:
        if record["split"] != "train":
            continue
        for hits, mask, g, *_ in selected_chunks(record, chunk_size, old_stats):
            moments["dgtPulseHeight"].add(hits[:, :, 3][mask])
            for j, name in enumerate(GLOBALS):
                if name in moments:
                    moments[name].add(g[:, j])
            counts[record["species"]] += len(g)
    return {name: m.result() for name, m in moments.items()}, counts


def create_datasets(f):
    schemas = {"data": ((HIT_LIMIT, 5), "f4"), "mask": ((HIT_LIMIT,), "?"),
               "global": ((8,), "f4"), "llk": ((6,), "f4"),
               "pid": ((), "i8"), "truth_pdg": ((), "i8"),
               "source_file": ((), "i8"), "source_row": ((), "i8"),
               "evt": ((), "i8"), "run": ((), "i8")}
    for name, (tail, dtype) in schemas.items():
        f.create_dataset(name, shape=(0, *tail), maxshape=(None, *tail), dtype=dtype,
                         chunks=(256, *tail), compression="gzip", compression_opts=1, shuffle=True)


def append(f, values):
    count = len(values["pid"])
    for name, array in values.items():
        ds = f[name]
        start = len(ds)
        ds.resize(start + count, axis=0)
        ds[start:start + count] = array


def build(source_root, output, chunk_size):
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    records, old_stats = inspect_sources(source_root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to write to nonempty output directory {output}")
    stats, fitted = fit_training(records, chunk_size, old_stats)
    output.mkdir(parents=True, exist_ok=True)
    normalization = {
        "format": "belle2-kanata-5-60-v1", "fit_split": "train", "fit_file_numbers": [0, 79],
        "point_features": HITS, "global_features": GLOBALS,
        "fixed_hit_scaling": {"dgtPixelRow": "raw row / 8", "dgtPixelCol": "raw col / 16", "dgtTime": "raw ns / 60"},
        "fitted": stats, "old_standardization_inverted": True,
        "note": "5--60 ns approximation: source HDF5 already discarded 60--70 ns hits",
    }
    with (output / "normalization.json").open("x") as stream:
        json.dump(normalization, stream, indent=2, allow_nan=False)
        stream.write("\n")
    counts = Counter()
    groups = defaultdict(list)
    for record in records:
        groups[record["split"]].append(record)
    for split in SPLITS:
        path = output / split / f"{split}.h5"
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, "x") as f:
            create_datasets(f)
            source_names = [r["source"] for r in groups[split]]
            f.attrs.update({
                "point_features": json.dumps(HITS), "global_features": json.dumps(GLOBALS),
                "class_labels": json.dumps({"pion": 0, "kaon": 1}),
                "source_files": json.dumps(source_names),
                "normalization": json.dumps(normalization),
                "time_window_ns": np.array([5.0, 60.0]),
                "requested_time_window_ns": np.array([5.0, 70.0]),
                "max_hits": HIT_LIMIT, "max_part": HIT_LIMIT, "shuffled": False,
                "selection": "fixed 3-60-20 files; signed PDG match; 5<=time<=60 ns; 17<=hits<=41; stable time sort",
                "limitation": "60--70 ns hits were irreversibly discarded by source HDF5 preprocessing",
            })
            for fid, record in enumerate(groups[split]):
                for hits, mask, g, rows, llk, evt, run in selected_chunks(record, chunk_size, old_stats):
                    p = stats["dgtPulseHeight"]
                    hits[:, :, 3][mask] = (hits[:, :, 3][mask] - p["mean"]) / p["scale"]
                    for j, name in enumerate(GLOBALS):
                        if name in stats:
                            p = stats[name]
                            g[:, j] = (g[:, j] - p["mean"]) / p["scale"]
                    if not np.isfinite(hits[mask]).all() or not np.isfinite(g).all():
                        raise ValueError("Non-finite transformed feature")
                    count = len(g)
                    append(f, {"data": hits.astype(np.float32), "mask": mask,
                               "global": g.astype(np.float32), "llk": llk,
                               "pid": np.full(count, record["pid"], np.int64),
                               "truth_pdg": np.full(count, record["pdg"], np.int64),
                               "source_file": np.full(count, fid, np.int64),
                               "source_row": rows, "evt": evt, "run": run})
                    counts[(split, record["species"])] += count
            f["llk"].attrs["columns"] = json.dumps(["ll_e", "ll_mu", "ll_pi", "ll_K", "ll_p", "ll_d"])
            print(f"{path}: pion={counts[(split, 'pion')]:,} kaon={counts[(split, 'kaon')]:,}", flush=True)
    if (counts[("train", "pion")], counts[("train", "kaon")]) != (fitted["pion"], fitted["kaon"]):
        raise ValueError("Training counts changed between statistics and output passes")
    with (output / "selection_summary.json").open("x") as stream:
        json.dump({split: {species: counts[(split, species)] for species in ("pion", "kaon")}
                   for split in SPLITS}, stream, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=Path("/global/cfs/cdirs/m5392/belle2"))
    parser.add_argument("--output", type=Path, required=True, help="New dataset directory containing train/val/test")
    parser.add_argument("--chunk-size", type=int, default=2048)
    args = parser.parse_args()
    build(args.source_root, args.output, args.chunk_size)


if __name__ == "__main__":
    main()
