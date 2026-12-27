"""
Lets pytest run the script-style tests in this folder.

Each test file also runs on its own (python tests/test_x.py). Two of its conventions mean
nothing to pytest without this file:

  tmp, saved_root   main() passes these to the tests by hand. Without the fixtures, 30 tests
                    in four files stopped with "fixture 'tmp' not found".
  FAILURES          some files record a failed check in this list and report it at the end of
                    main(). Under pytest nothing read the list, so those tests passed whatever
                    the checks found.
"""

import pytest


@pytest.fixture
def tmp(tmp_path):
    return str(tmp_path)


@pytest.fixture
def saved_root():
    from generation import cli

    root = cli.ROOT
    yield root
    cli.ROOT = root


@pytest.fixture(autouse=True)
def _recorded_failures_fail_the_test(request):
    failures = getattr(request.module, "FAILURES", None)
    before = len(failures) if isinstance(failures, list) else 0
    yield
    if isinstance(failures, list) and len(failures) > before:
        pytest.fail("; ".join(str(f) for f in failures[before:]), pytrace=False)
