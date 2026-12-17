"""Verify archived inputs used when rendering reports from saved predictions."""

from hashlib import sha256

from src.data import ROOT


def verify_inputs(hashes, root=ROOT):
    """Training checkpoints are optional for reports. Check every file present."""
    for name, expected in hashes.items():
        path = root / name
        if path.suffix == ".pt" and not path.exists():
            continue
        if sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")
