import hashlib
import io
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

import requests

from jaxtari.paths import (
    ALT_SPRITES_MARKER_NAME,
    OWNERSHIP_MARKER_NAME,
    REQUIRED_SPRITE_VERSION,
    canonical_storage_dir,
    clear_declined_update,
    env_flag,
    write_sprite_version,
)

# 1. Configuration
# Published packs are immutable: a new pack version gets a new file and a new
# checksum here; old files stay online for older releases.
DEFAULT_SPRITES_URL = "https://drive.google.com/uc?export=download&id=1UzAEfAKOa_3OaRXVoTrCFPpnbh5Zni28"
DEFAULT_SPRITES_SHA256 = "fb6568250f74167ff59642bac9a25ac93cd84375459fdbaeb3b798278be1bb16"
DEFAULT_ALT_SPRITES_URL = "https://drive.google.com/uc?export=download&id=1mx1JRwmT25fcXWlgZBFECkocksICMgY1"
DEFAULT_ALT_SPRITES_SHA256 = "20d1a49b006b319adb51750d840e2423caee5dd416409aad16abacbf01ef5382"

SPRITES_URL = os.environ.get("JAXTARI_SPRITES_URL", DEFAULT_SPRITES_URL)
ALT_SPRITES_URL = os.environ.get("JAXTARI_ALT_SPRITES_URL", DEFAULT_ALT_SPRITES_URL)


def _expected_sha256(url: str, default_url: str, default_sha256: str, env_name: str) -> str | None:
    """Checksum to verify ``url`` against, or ``None`` to skip verification.

    The pinned checksum applies to the default URL. A custom URL is only
    verified when a checksum is given via ``env_name``.
    """
    override = os.environ.get(env_name, "").strip().lower()
    if override:
        return override
    if url == default_url:
        return default_sha256
    return None


SPRITES_SHA256 = _expected_sha256(
    SPRITES_URL, DEFAULT_SPRITES_URL, DEFAULT_SPRITES_SHA256, "JAXTARI_SPRITES_SHA256"
)
ALT_SPRITES_SHA256 = _expected_sha256(
    ALT_SPRITES_URL, DEFAULT_ALT_SPRITES_URL, DEFAULT_ALT_SPRITES_SHA256, "JAXTARI_ALT_SPRITES_SHA256"
)
STATES_URL = os.environ.get(
    "JAXTARI_STATES_URL",
    os.environ.get(
        "JAXTARI_STATES_URL",
        "https://drive.google.com/uc?export=download&id=1GRFPXwVJcUhSRTvwWsIUoOMSygmCSrdM",
    ),
)

# Always install into the canonical jaxtari appdir.
STORAGE_DIR = canonical_storage_dir()
OWNERSHIP_MARKER_FILE = STORAGE_DIR / OWNERSHIP_MARKER_NAME
ALT_SPRITES_MARKER_FILE = STORAGE_DIR / ALT_SPRITES_MARKER_NAME

LICENSE_TEXT = """
OWNERSHIP CONFIRMATION
------------------------------------------
I declare to legally own a license to the original Atari 2600 ROMs.
I agree to not distribute these extracted game assets (sprites/states) and wish to proceed.
"""
FALLBACK_NOTICE_TEXT = """
NOTE
------------------------------------------
If you do not have ownership of the original Atari 2600 ROMs, Jaxtari can still be used with replacement/custom sprites.
In that case, the installer will download the alternative sprites package.
You can also use your own sprites by placing them in the ~/.local/share/jaxtari/sprites directory
(legacy path ~/.local/share/jaxatari/sprites is still detected if present).
"""


def _download_archive(url: str) -> bytes:
    response = requests.get(url, stream=True)
    response.raise_for_status()
    return response.content


class SpritePackChecksumError(RuntimeError):
    """The downloaded sprite pack does not match its pinned checksum."""


def _verify_sha256(data: bytes, expected: str | None, url: str) -> None:
    """Raise ``SpritePackChecksumError`` if ``data`` doesn't hash to ``expected``."""
    if expected is None:
        print("No checksum given for this custom sprite URL; skipping verification.")
        return
    actual = hashlib.sha256(data).hexdigest()
    if actual != expected:
        raise SpritePackChecksumError(
            f"Checksum mismatch for the sprite pack from {url}\n"
            f"  expected sha256: {expected}\n"
            f"  got sha256:      {actual}\n"
            "Nothing was installed. The file changed upstream, or the download "
            "returned an error page (e.g. Google Drive's download quota). Retry "
            "later; if it keeps failing, please open an issue at "
            "https://github.com/k4ntz/JAXtari/issues."
        )


def _extract_named_dir(archive_bytes: bytes, folder_name: str, dest_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
        archive.extractall(tmp_path)

        sources = [p for p in tmp_path.rglob(folder_name) if p.is_dir()]
        if not sources:
            raise RuntimeError(f"Invalid archive: missing '{folder_name}/' directory.")

        sources.sort(key=lambda p: len(p.parts))
        target_dir = dest_dir / folder_name
        for src in sources:
            shutil.copytree(src, target_dir, dirs_exist_ok=True)


def _extract_first_existing_dir(
    archive_bytes: bytes,
    folder_names: tuple[str, ...],
    dest_dir: Path,
    target_folder_name: str,
) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
        archive.extractall(tmp_path)

        for folder_name in folder_names:
            sources = [p for p in tmp_path.rglob(folder_name) if p.is_dir()]
            if not sources:
                continue

            sources.sort(key=lambda p: len(p.parts))
            target_dir = dest_dir / target_folder_name
            for src in sources:
                shutil.copytree(src, target_dir, dirs_exist_ok=True)
            return

        expected = ", ".join(f"'{name}/'" for name in folder_names)
        raise RuntimeError(f"Invalid archive: missing one of {expected} directories.")


def download_and_extract(*, accepted_ownership: bool | None = None) -> None:
    """Download and install sprite (and optional state) archives.

    Args:
        accepted_ownership: When ``None``, prompt (unless auto-confirm env is set).
            When ``True``/``False``, skip the ownership prompt and install the
            corresponding pack. Used for opt-in version refreshes.
    """
    auto_accept = env_flag("JAXTARI_CONFIRM_OWNERSHIP") or env_flag(
        "JAXTARI_CONFIRM_OWNERSHIP"
    )

    if accepted_ownership is None:
        if auto_accept:
            print("Auto-confirming ownership confirmation via environment variable.")
            accepted_ownership = True
        else:
            print(FALLBACK_NOTICE_TEXT)
            print(LICENSE_TEXT)
            response = input("Do you confirm ownership ? [y/N]: ").strip().lower()
            if response not in ("y", "yes"):
                accepted_ownership = False
                if not ALT_SPRITES_URL:
                    print("Declined. Installation aborted.")
                    print(
                        "Set JAXTARI_ALT_SPRITES_URL / JAXTARI_ALT_SPRITES_URL "
                        "to install alternate sprites instead."
                    )
                    sys.exit(1)
                print("Ownership declined. Installing alternate sprites instead.")
            else:
                accepted_ownership = True

    sprites_url = SPRITES_URL if accepted_ownership else ALT_SPRITES_URL
    print(f"Downloading sprites from {sprites_url}...")
    try:
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)

        sprites_archive = _download_archive(sprites_url)
        _verify_sha256(
            sprites_archive,
            SPRITES_SHA256 if accepted_ownership else ALT_SPRITES_SHA256,
            sprites_url,
        )
        print("Extracting sprites...")
        if accepted_ownership:
            _extract_named_dir(sprites_archive, "sprites", STORAGE_DIR)
        else:
            # Alternate archives may use either "sprites/" or "custom_sprites/".
            # In both cases, install to the canonical destination: STORAGE_DIR/sprites.
            _extract_first_existing_dir(
                sprites_archive,
                ("sprites", "custom_sprites"),
                STORAGE_DIR,
                "sprites",
            )

        # Stamp the package-required version even if the zip omitted .version.
        write_sprite_version(STORAGE_DIR, REQUIRED_SPRITE_VERSION)
        clear_declined_update(STORAGE_DIR)

        if accepted_ownership:
            try:
                print(f"Downloading states from {STATES_URL}...")
                states_archive = _download_archive(STATES_URL)
                print("Extracting states...")
                _extract_named_dir(states_archive, "states", STORAGE_DIR)
            except Exception as states_exc:
                print(f"⚠️ States were not installed: {states_exc}")
                print("Continuing with sprites only for backward compatibility.")

        if accepted_ownership:
            OWNERSHIP_MARKER_FILE.touch()
            if ALT_SPRITES_MARKER_FILE.exists():
                ALT_SPRITES_MARKER_FILE.unlink()
        else:
            ALT_SPRITES_MARKER_FILE.touch()
            if OWNERSHIP_MARKER_FILE.exists():
                OWNERSHIP_MARKER_FILE.unlink()

        print(
            f"✅ Success! Assets installed to: {STORAGE_DIR} "
            f"(sprite pack version {REQUIRED_SPRITE_VERSION})"
        )

    except Exception as e:
        print(f"❌ Error downloading/installing assets: {e}")
        sys.exit(1)


if __name__ == "__main__":
    download_and_extract()
