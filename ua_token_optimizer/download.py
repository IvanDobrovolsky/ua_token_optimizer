"""Download every input pinned in config.DOWNLOADS that is not in data/ yet; needs no token."""

import hashlib
import io
import logging
import shutil
import tarfile
from pathlib import Path

import httpx

from ua_token_optimizer import config, log

logger = logging.getLogger(__name__)


def unpack(archive: bytes, folder: Path) -> None:
    """Extract a .tar.gz archive into folder without the archive's top folder."""
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            parts = Path(member.name).parts[1:]
            if parts:
                member.name = str(Path(*parts))
                tar.extract(member, folder, filter="data")


def download(name: str, pin: config.Download) -> None:
    """Fetch one pinned input into data/<pin.folder>, checking its SHA-256 when the pin has one."""
    folder = config.DATA / pin.folder
    if folder.exists():
        logger.info("%s: in %s", name, folder)
        return
    body = httpx.get(pin.url, follow_redirects=True, timeout=600).raise_for_status().content
    if pin.sha256 and hashlib.sha256(body).hexdigest() != pin.sha256:
        raise ValueError(f"{name}: {pin.url} does not match its pinned SHA-256")
    partial = folder.with_name(folder.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    if pin.url.endswith(".tar.gz"):
        unpack(body, partial)
    else:
        (partial / pin.url.rsplit("/", 1)[1]).write_bytes(body)
    partial.rename(folder)
    logger.info("%s: %.1f MB into %s", name, len(body) / 1e6, folder)


def main() -> None:
    """Download the corpora every CPU step reads."""
    log.setup()
    for name, pin in config.DOWNLOADS.items():
        download(name, pin)


if __name__ == "__main__":
    main()
