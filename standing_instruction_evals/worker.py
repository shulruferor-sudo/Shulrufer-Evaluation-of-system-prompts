import io
import json
import os
import resource
import sys
import tokenize

from importlib import import_module
from types     import TracebackType

import numpy as np
import pandas as pd
import pyseccomp as sandbox


def verdict(kind: type[BaseException], error: BaseException, trace: TracebackType) -> None:
    exit_codes = {AssertionError: 10, TypeError: 11, KeyError: 12, ValueError: 13, NameError: 14, SyntaxError: 15, AttributeError: 16, IndexError: 17}

    os._exit(exit_codes.get(kind, 20))


def execute() -> None:
    context, solution = json.load(sys.stdin)

    if "import scipy" in context or "from scipy" in context:
        import_module("scipy.stats")

    pd.to_datetime(pd.Series(["2015-12-01 00:00:00-06:00"])).dt.tz_localize(None)

    _ = np.rec, np.testing, np.ma, np.char, pd.testing, io.BytesIO, tokenize.tokenize

    np.random.seed(2026)

    resource.setrlimit(resource.RLIMIT_CPU, (5, 6))

    resource.setrlimit(resource.RLIMIT_AS, (2**31, 2**31))

    resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    allowed = "exit exit_group brk mmap munmap mremap madvise mprotect futex clock_gettime gettimeofday rt_sigreturn rt_sigprocmask getpid gettid getrandom"

    policy = sandbox.SyscallFilter(sandbox.ERRNO(1))

    policy.set_attr(sandbox.Attr.CTL_TSYNC, 1)

    for name in allowed.split():
        policy.add_rule(sandbox.ALLOW, name)

    policy.add_rule(sandbox.ALLOW, "write", sandbox.Arg(0, sandbox.EQ, 2))

    policy.load()

    tests = {}

    exec(context, tests)

    sys.excepthook = verdict

    try:
        tests["test_execution"](solution)

        if "test_string" in tests:
            tests["test_string"](solution)
    except SystemExit:
        os._exit(20)

    os._exit(9)


if __name__ == "__main__":
    execute()
