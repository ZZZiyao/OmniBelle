#!/usr/bin/env python3
"""Use the OmniBelle-local resume trainer with OmniLearned's normal CLI."""

from omnilearned import cli

from belle2_lr100_train import run


cli.run_training = run

if __name__ == "__main__":
    cli.app()
