"""NSGA-III public entry point."""

from .nsga import NSGAConfig, NSGAResult, run_nsga3

run = run_nsga3

__all__ = ["NSGAConfig", "NSGAResult", "run", "run_nsga3"]
