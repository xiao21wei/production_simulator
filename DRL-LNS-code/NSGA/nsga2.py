"""NSGA-II public entry point."""

from .nsga import NSGAConfig, NSGAResult, run_nsga2

run = run_nsga2

__all__ = ["NSGAConfig", "NSGAResult", "run", "run_nsga2"]
