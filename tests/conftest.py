"""Shared test setup: no network, the repo's log lines captured, and data tests skipped without the pinned downloads."""

import logging
import socket

import pytest

import ua_token_optimizer.log
from ua_token_optimizer import config


def refuse_connection(*args, **kwargs):
    raise AssertionError("a test tried to open a network connection")


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Block socket.connect and socket.create_connection in every test."""
    monkeypatch.setattr(socket.socket, "connect", refuse_connection)
    monkeypatch.setattr(socket, "create_connection", refuse_connection)


@pytest.fixture(autouse=True)
def logs(caplog):
    """Capture the repo's INFO log lines in every test; return a function giving the lines logged since its last call."""
    for name in ua_token_optimizer.log.OURS:
        caplog.set_level(logging.INFO, logger=name)

    def read():
        lines = list(caplog.messages)
        caplog.clear()
        return lines

    return read


def pinned_data_present():
    """Return whether every download of make data is in data/."""
    return all((config.DATA / pin.folder).exists() for pin in config.DOWNLOADS.values())


needs_data = pytest.mark.skipif(not pinned_data_present(), reason="pinned data not present")
