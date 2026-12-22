"""Train the scan starter. Equivalent to `python -m honmono.starter.train --lane scan`."""

import sys

from honmono.starter.train import main

if __name__ == "__main__":
    main(["--lane", "scan", *sys.argv[1:]])
