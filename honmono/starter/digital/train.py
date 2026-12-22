"""Train the digital starter. Equivalent to `python -m honmono.starter.train --lane digital`."""

import sys

from honmono.starter.train import main

if __name__ == "__main__":
    main(["--lane", "digital", *sys.argv[1:]])
