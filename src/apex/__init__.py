"""APEX: Agentic Platform for Ensemble eXploration."""

import os
from importlib.metadata import version

from apex.core import machine

# Before anything of APEX imports NumPy, which reads its environment once (core.machine).
machine.apply(os.environ)

__version__ = version("apex")
