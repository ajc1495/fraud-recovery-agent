"""Lets `python -m fraud_recovery ...` run the command-line interface."""

import sys

from fraud_recovery.cli import main

sys.exit(main())
