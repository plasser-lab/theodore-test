#!/usr/bin/env python3

import pytest
from theodore import error_handler, lib_pytest

def test_rpa_error():
    job = lib_pytest.pytest_job(__file__)
    with pytest.raises(error_handler.MsgError, match='Repeated IRoot'):
        job.run_standard()
