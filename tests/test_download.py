import hashlib
import io
import tarfile

import pytest

from ua_token_optimizer import config, download


def archive(files: dict[str, str]) -> bytes:
    """Return a .tar.gz of the files under one top folder, as GitHub serves a commit."""
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, text in files.items():
            body = text.encode()
            info = tarfile.TarInfo(f"corpus-0123abc/{name}")
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return out.getvalue()


class Response:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self):
        return self


def test_unpack_drops_the_top_folder(tmp_path):
    download.unpack(archive({"data/good/a.txt": "текст", "README.md": "readme"}), tmp_path)
    assert (tmp_path / "data" / "good" / "a.txt").read_text() == "текст"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["README.md", "data"]


def test_download_checks_the_pinned_hash(tmp_path, monkeypatch):
    body = archive({"x.txt": "x"})
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(download.httpx, "get", lambda *args, **kwargs: Response(body))
    wrong = config.Download(url="https://example.org/a.tar.gz", sha256="0" * 64, folder="a")
    with pytest.raises(ValueError, match="SHA-256"):
        download.download("a", wrong)
    assert not (tmp_path / "a").exists()
    right = config.Download(url="https://example.org/a.tar.gz", sha256=hashlib.sha256(body).hexdigest(), folder="a")
    download.download("a", right)
    assert (tmp_path / "a" / "x.txt").read_text() == "x"
