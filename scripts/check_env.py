#!/usr/bin/env python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from distilllab.cli.check_env import main  # noqa: E402

sys.exit(main())
