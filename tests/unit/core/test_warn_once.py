"""Warnings said once per operation (``apex.core.warn_once``)."""

import logging

import pytest

from apex.core.warn_once import once_per_operation, warn_once


def test_a_warning_is_said_once_per_operation(caplog: pytest.LogCaptureFixture) -> None:
    """Once in a scope and its nested ones, again in the next one, always outside."""
    logger = logging.getLogger("apex.test_warn_once")

    @once_per_operation()
    def fit() -> None:
        warn_once(logger, "a 100 % assumption")

    with caplog.at_level(logging.WARNING):
        with once_per_operation():
            fit()
            fit()
            warn_once(logger, "another")
        assert len(caplog.records) == 2
        fit()
        assert len(caplog.records) == 3
        warn_once(logger, "another")
        warn_once(logger, "another")
    assert len(caplog.records) == 5
    assert caplog.records[0].getMessage() == "a 100 % assumption"
