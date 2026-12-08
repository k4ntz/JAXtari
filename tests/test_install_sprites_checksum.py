"""Checksum verification of downloaded sprite packs (no network)."""

from __future__ import annotations

import hashlib
import io
import zipfile

import pytest

from jaxtari import install_sprites as inst
from jaxtari.paths import VERSION_FILENAME


def _fake_pack() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("sprites/pong/player.npy", b"not-a-real-sprite")
    return buf.getvalue()


@pytest.fixture
def fake_install(tmp_path, monkeypatch):
    """Point the installer at tmp_path and serve a fake alternative pack."""
    pack = _fake_pack()
    monkeypatch.setattr(inst, "STORAGE_DIR", tmp_path)
    monkeypatch.setattr(inst, "OWNERSHIP_MARKER_FILE", tmp_path / inst.OWNERSHIP_MARKER_NAME)
    monkeypatch.setattr(inst, "ALT_SPRITES_MARKER_FILE", tmp_path / inst.ALT_SPRITES_MARKER_NAME)
    monkeypatch.setattr(inst, "_download_archive", lambda url: pack)
    return tmp_path, pack


def test_matching_checksum_installs(fake_install, monkeypatch):
    storage, pack = fake_install
    monkeypatch.setattr(inst, "ALT_SPRITES_SHA256", hashlib.sha256(pack).hexdigest())

    inst.download_and_extract(accepted_ownership=False)

    assert (storage / "sprites" / "pong" / "player.npy").is_file()
    assert (storage / "sprites" / VERSION_FILENAME).is_file()


def test_mismatching_checksum_installs_nothing(fake_install, monkeypatch, capsys):
    storage, _ = fake_install
    monkeypatch.setattr(inst, "ALT_SPRITES_SHA256", "0" * 64)

    with pytest.raises(SystemExit):
        inst.download_and_extract(accepted_ownership=False)

    assert not (storage / "sprites").exists()
    assert "Checksum mismatch" in capsys.readouterr().out


def test_verify_raises_on_mismatch():
    with pytest.raises(inst.SpritePackChecksumError):
        inst._verify_sha256(b"abc", "0" * 64, "https://example.invalid/pack.zip")
    inst._verify_sha256(b"abc", hashlib.sha256(b"abc").hexdigest(), "https://example.invalid/pack.zip")


def test_custom_url_skips_check_unless_checksum_given(fake_install, monkeypatch):
    default_url, default_sha = "https://default.invalid/p.zip", "a" * 64
    env = "JAXTARI_SPRITES_SHA256"
    monkeypatch.delenv(env, raising=False)

    # Default URL: pinned checksum. Custom URL without a checksum: no verification.
    assert inst._expected_sha256(default_url, default_url, default_sha, env) == default_sha
    assert inst._expected_sha256("https://custom.invalid/p.zip", default_url, default_sha, env) is None

    # Custom URL with a checksum from the environment: verified against it.
    monkeypatch.setenv(env, "B" * 64)
    assert inst._expected_sha256("https://custom.invalid/p.zip", default_url, default_sha, env) == "b" * 64

    # With verification skipped, a custom pack installs.
    storage, _ = fake_install
    monkeypatch.setattr(inst, "ALT_SPRITES_SHA256", None)
    inst.download_and_extract(accepted_ownership=False)
    assert (storage / "sprites" / "pong" / "player.npy").is_file()


def test_pinned_defaults_are_sha256_hex():
    for sha in (inst.DEFAULT_SPRITES_SHA256, inst.DEFAULT_ALT_SPRITES_SHA256):
        assert len(sha) == 64 and int(sha, 16) >= 0
