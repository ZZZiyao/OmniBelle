#!/usr/bin/env python3
"""Reuse OmniLearned's evaluator on validation events only."""

from omnilearned import cli, evaluate

from belle2_xy_interaction import make_model

make_loader = evaluate.make_loader


def make_validation_loader(config, split, rank, size):
    if split != "test":
        raise ValueError(f"Unexpected evaluator split {split}")
    return make_loader(config, "val", rank, size)


if __name__ == "__main__":
    evaluate.make_loader = make_validation_loader
    evaluate.make_model = make_model
    cli.app()
