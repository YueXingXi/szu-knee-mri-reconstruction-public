"""Verify the synthetic example or an authorized local copy of the study dataset."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import code_dir
from .data import (DEFAULT_SEED, DRAW_SEED, FRACTIONS, SPLIT_SHA256,
                   draw_digest, evaluation_cases, training_draws, verified_volumes)
from .operators import file_hash


def counts(volumes):
    return dict(patients=len({v.patient_group for v in volumes}), volumes=len(volumes),
                available_slices=sum(v.n_slices for v in volumes),
                pd_volumes=sum(v.acquisition == "CORPD_FBK" for v in volumes),
                pd_fs_volumes=sum(v.acquisition == "CORPDFS_FBK" for v in volumes))


def collection_hash(files):
    """Commit to all input bytes in filename order without publishing per-scan hashes."""
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(bytes.fromhex(file_hash(path)))
    return digest.hexdigest()


def inventory(data):
    volumes = verified_volumes(data)
    files = [data / v.filename for v in volumes]
    dev = [v for v in volumes if v.split == "development"]
    tuning = set(sorted({v.patient_group for v in dev})[:8])
    test = [v for v in volumes if v.split == "test"]
    draws = training_draws(volumes)
    cases = evaluation_cases(test)
    return dict(
        dataset="NYU fastMRI Knee Singlecoil Validation",
        source="https://fastmri.med.nyu.edu/",
        total=counts(volumes), bytes=sum(p.stat().st_size for p in files),
        train=counts([v for v in volumes if v.split == "train"]),
        development_tuning=counts([v for v in dev if v.patient_group in tuning]),
        development_check=counts([v for v in dev if v.patient_group not in tuning]),
        internal_test=counts(test),
        split_seed=DEFAULT_SEED, draw_seed=DRAW_SEED,
        training_slices=len(draws), evaluation_slices=len(cases),
        evaluation_fractions=list(FRACTIONS),
        split_sha256=SPLIT_SHA256, training_selection_sha256=draw_digest(draws),
        collection_sha256=collection_hash(files),
    )


def verify_example(path):
    from .phantom import simulate

    _, expected = simulate()
    with np.load(path, allow_pickle=False) as arrays:
        if set(arrays.files) != set(expected):
            raise ValueError("Expected exactly measured, mask and support")
        for key, ref in expected.items():
            value = arrays[key]
            if value.shape != ref.shape or value.dtype != ref.dtype:
                raise ValueError(f"Unexpected shape or type for {key}")
            if key == "measured":
                np.testing.assert_allclose(value, ref, rtol=1e-5, atol=2e-5)
            elif not np.array_equal(value, ref):
                raise ValueError(f"Unexpected {key}")
    print(f"Synthetic example verified: {expected['measured'].shape}, "
          f"{expected['mask'].sum()} of {expected['support'].sum()} columns sampled")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--example", type=Path, help="Synthetic phantom NPZ, no MRI data needed")
    mode.add_argument("--data", type=Path, help="Directory containing all 199 original H5 files")
    parser.add_argument("--manifest", type=Path, default=code_dir() / "data/manifest.json")
    args = parser.parse_args()
    if args.example:
        verify_example(args.example)
        return
    reference = json.loads(args.manifest.read_text(encoding="utf-8"))
    print("Checking patient split, training draws and all H5 file contents...", flush=True)
    actual = inventory(args.data)
    if actual != reference:
        changed = sorted(k for k in actual.keys() | reference.keys() if actual.get(k) != reference.get(k))
        parser.error("Mismatch with study manifest: " + ", ".join(changed))
    print("Verified:", actual["total"])
    print(f"Training slices: {actual['training_slices']}, evaluation slices: {actual['evaluation_slices']}")


if __name__ == "__main__":
    main()
