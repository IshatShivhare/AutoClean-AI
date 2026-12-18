"""Allow ``python -m autoclean <command>``."""

import sys

from autoclean.cli import main

sys.exit(main())
