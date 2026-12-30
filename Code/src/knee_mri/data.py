"""Read-only fastMRI data, patient-level splits, and retrospective measurements."""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np

from .operators import SIDE, center_crop, file_hash, ifft2c, training_strip


DEFAULT_SEED = 20261119
DRAW_SEED = 13
FRACTIONS = (.25, .5, .75)
SPLIT_SHA256 = "047f31cd6974a58232b917bebc3c5074c28adf30158655d851a38dc6a2ce9972"


@dataclass(frozen=True)
class Volume:
    filename: str
    patient_group: str
    split: str
    acquisition: str
    n_slices: int


@dataclass(frozen=True)
class Slice:
    measured: np.ndarray
    mask: np.ndarray
    support: np.ndarray
    reference: np.ndarray
    scale: float
    reference_max: float
    index: int
    volume: Volume
    acs_lines: int

    @property
    def effective_acceleration(self):
        return float(self.support.sum() / self.mask.sum())


def _digest(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def list_volumes(data_dir, seed=DEFAULT_SEED):
    """Hash patient IDs, then assign 60%/20%/20% of patient groups deterministically."""
    metadata = []
    for path in sorted(Path(data_dir).glob("*.h5")):
        with h5py.File(path, "r") as f:
            group = _digest(str(f.attrs["patient_id"]))[:20]
            metadata.append((path.name, group, str(f.attrs["acquisition"]), len(f["kspace"])))
    if not metadata:
        raise FileNotFoundError(f"No .h5 volumes in {data_dir}")
    groups = sorted({row[1] for row in metadata}, key=lambda g: _digest(f"{seed}|split|{g}"))
    n_train = round(0.60 * len(groups))
    n_dev = round(0.20 * len(groups))
    split = dict.fromkeys(groups[:n_train], "train")
    split.update(dict.fromkeys(groups[n_train:n_train + n_dev], "development"))
    split.update(dict.fromkeys(groups[n_train + n_dev:], "test"))
    return [Volume(name, group, split[group], acq, count) for name, group, acq, count in metadata]


def verified_volumes(data):
    """Reject extra, missing or renamed volumes before assigning any training examples."""
    volumes = list_volumes(data)
    if _digest(json.dumps([asdict(v) for v in volumes])) != SPLIT_SHA256:
        raise ValueError("Expected the original 199 singlecoil_val volumes with unmodified filenames")
    return volumes


def volumes_for(data, split):
    if split not in ("development", "test"):
        raise ValueError("Select development or test for scoring")
    return [v for v in verified_volumes(data) if v.split == split]


def evaluation_cases(volumes):
    """Use the same three slice positions in evaluation and dataset verification."""
    return [(v, i, int((v.n_slices - 1) * f)) for v in volumes for i, f in enumerate(FRACTIONS, 1)]


def encoding_bounds(xml, width):
    """Map the ISMRMRD phase-encoding counter range onto stored k-space columns."""
    header = ET.fromstring(xml)
    encoding = header.find("{*}encoding")
    size = int(encoding.findtext("{*}encodedSpace/{*}matrixSize/{*}y"))
    limits = encoding.find("{*}encodingLimits/{*}kspace_encoding_step_1")
    minimum, maximum, center = (int(limits.findtext("{*}" + key)) for key in ("minimum", "maximum", "center"))
    start = size // 2 - center + minimum
    stop = size // 2 - center + maximum + 1
    if size != width or not (0 <= start < stop <= width):
        raise ValueError(f"Unsupported phase encoding: grid {size}, stored {width}, support [{start}, {stop})")
    return start, stop


def cartesian_mask(width, bounds, acceleration, seed, center_fraction=0.08):
    """Exact-count uniform random Cartesian lines plus contiguous ACS on the effective support."""
    if not np.isfinite(acceleration) or acceleration < 1:
        raise ValueError("Acceleration must be finite and at least 1")
    if not (0 < center_fraction <= 1):
        raise ValueError("Center fraction must be in (0, 1]")
    start, stop = bounds
    if not (0 <= start < stop <= width):
        raise ValueError("Invalid encoding bounds")
    count = stop - start
    num_keep = max(1, round(count / acceleration))
    num_acs = max(1, round(count * center_fraction))
    if num_acs > num_keep:
        raise ValueError("Requested acceleration leaves too few lines for the ACS")
    support = np.zeros(width, dtype=bool)
    support[start:stop] = True
    acs_start = width // 2 - num_acs // 2
    if acs_start < start or acs_start + num_acs > stop:
        raise ValueError("ACS would extend outside the acquired encoding support")
    mask = np.zeros(width, dtype=bool)
    mask[acs_start:acs_start + num_acs] = True
    candidates = np.flatnonzero(support & ~mask)
    rng = np.random.default_rng(seed)
    mask[rng.choice(candidates, size=num_keep - num_acs, replace=False)] = True
    return mask, support, num_acs


def load_slice(data_dir, volume, index, acceleration=4, seed=DEFAULT_SEED):
    """Expose normalized observed data to solvers and separate raw ESC fields to scoring.

    A fixed evaluation seed shares one mask per volume. Training uses per-slice seeds.
    The volume ESC peak sets the PSNR and SSIM ranges, including the training SSIM loss.
    """
    if not 0 <= index < volume.n_slices:
        raise IndexError(index)
    with h5py.File(Path(data_dir) / volume.filename, "r") as f:
        kspace = np.asarray(f["kspace"][index], dtype=np.complex64)
        reference = f["reconstruction_esc"][index]
        reference_max = float(f.attrs["max"])
        bounds = encoding_bounds(f["ismrmrd_header"][()], kspace.shape[-1])
    key = f"{seed}|mask|{volume.filename}|{acceleration:g}"
    mask_seed = int(_digest(key)[:16], 16)
    mask, support, acs = cartesian_mask(kspace.shape[-1], bounds, acceleration, mask_seed)
    kspace[:, ~mask] = 0
    scale = float(np.quantile(np.abs(ifft2c(kspace)), 0.99))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"No finite positive observed scale in {volume.filename} slice {index}")
    return Slice(kspace / np.float32(scale), mask, support, reference, scale, reference_max, index, volume, acs)


def training_draws(volumes, count=1200):
    """Sample distinct training slices and independent mask seeds in a fixed order."""
    pool = [(v, i) for v in volumes if v.split == "train" for i in range(v.n_slices)]
    if not 0 < count <= len(pool):
        raise ValueError(f"Requested {count} slices from a pool of {len(pool)}")
    rng = np.random.default_rng(DRAW_SEED)
    return [(*pool[pos], int(rng.integers(2**31))) for pos in rng.permutation(len(pool))[:count]]


def draw_digest(draws):
    return _digest(json.dumps([(v.filename, i, seed) for v, i, seed in draws]))


def training_pair(data, volume, index, seed):
    """Preserve all encoded columns. Only the middle 320 rows are needed for supervision."""
    if volume.split != "train":
        raise ValueError("Training pairs require the train split")
    sample = load_slice(data, volume, index, 4, seed)
    zf = training_strip(ifft2c(sample.measured))
    with h5py.File(Path(data) / volume.filename, "r") as f:
        full = ifft2c(np.asarray(f["kspace"][index], dtype=np.complex64))
    target = training_strip(full) / sample.scale
    std = float(np.abs(center_crop(zf, (SIDE, SIDE))).std())
    if not std > 0 or not np.allclose(np.abs(center_crop(target, (SIDE, SIDE))),
                                      sample.reference / sample.scale, atol=1e-5):
        raise ValueError("Unexpected ESC reference or observed signal")
    array = (np.stack((zf.real, zf.imag, target.real, target.imag)) / std).astype("<f2")
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite training data")
    return array, dict(width=zf.shape[1], missing=np.flatnonzero(sample.support & ~sample.mask).tolist(),
                       peak=sample.reference_max / sample.scale / std)


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8", newline="\n")
    tmp.replace(path)


def prepare(data, cache, count=1200):
    """Write normalized float16 pairs in one variable-width, local binary file."""
    draws = training_draws(verified_volumes(data), count)
    draw_hash = draw_digest(draws)
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "pairs.bin"
    meta = cache / "index.json"
    if meta.exists():
        if check_cache(cache)["draws"] != draw_hash:
            raise ValueError("Training samples changed. Choose a new cache directory.")
        print("Reusing verified training cache")
        return
    records = []
    with path.with_suffix(".tmp").open("wb") as stream:
        for n, draw in enumerate(draws, 1):
            array, record = training_pair(data, *draw)
            records.append(dict(offset=stream.tell(), **record))
            stream.write(array.tobytes())
            if n % 200 == 0 or n == count:
                print(f"Cached {n}/{count} training slices", flush=True)
    path.with_suffix(".tmp").replace(path)
    write_json(meta, dict(draws=draw_hash, cohort=SPLIT_SHA256, side=SIDE,
                          sha256=file_hash(path), records=records))


def check_cache(cache):
    meta = json.loads((cache / "index.json").read_text(encoding="utf-8"))
    if (meta["cohort"] != SPLIT_SHA256 or meta["side"] != SIDE or not meta["records"]
            or file_hash(cache / "pairs.bin") != meta["sha256"]):
        raise ValueError("Changed or incompatible training cache")
    return meta


def read_pair(stream, row):
    width = row["width"]
    stream.seek(row["offset"])
    array = np.frombuffer(stream.read(8 * SIDE * width), dtype="<f2").reshape(4, SIDE, width)
    missing = np.zeros(width, dtype=bool)
    missing[row["missing"]] = True
    return array.astype(np.float32), missing, row["peak"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Complete singlecoil_val directory")
    parser.add_argument("--cache", type=Path, required=True, help="Local training cache directory")
    parser.add_argument("--samples", type=int, default=1200, help="Use a smaller cache for smoke tests")
    args = parser.parse_args()
    prepare(args.data, args.cache, args.samples)


if __name__ == "__main__":
    main()
