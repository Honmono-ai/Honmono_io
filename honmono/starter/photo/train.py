"""Train the photo starter. Equivalent to `python -m honmono.starter.train --lane photo`."""

import sys

from honmono.starter.train import main

if __name__ == "__main__":
    main(["--lane", "photo", *sys.argv[1:]])
