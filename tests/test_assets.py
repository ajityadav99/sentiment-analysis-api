import hashlib

import pytest

from src.assets import fetch


def test_corrupted_download_is_rejected_and_removed(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"tampered")
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        fetch({"model.bin": (source.as_uri(), hashlib.sha256(b"original").hexdigest())}, tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


def test_good_download_is_kept(tmp_path):
    source = tmp_path / "source.bin"
    source.write_bytes(b"original")
    fetch({"model.bin": (source.as_uri(), hashlib.sha256(b"original").hexdigest())}, tmp_path / "out")
    assert (tmp_path / "out" / "model.bin").read_bytes() == b"original"
