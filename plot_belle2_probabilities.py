#!/usr/bin/env python3
"""Plot class probabilities for every exact-cut Belle II LR sweep model."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from belle2_lr_sweep_analysis import (
    CONFIGS, OUTPUT, PREDICTIONS, TEST, configurations, load_probabilities,
    load_test, measure,
)


BINS = np.linspace(0, 1, 101)
COLORS = {0: '#2563eb', 1: '#ea580c'}


def histogram(ax, probabilities, labels, column):
    for truth, name in ((0, 'True pion'), (1, 'True kaon')):
        values = probabilities[labels == truth, column]
        counts, edges = np.histogram(values, bins=BINS)
        ax.stairs(counts / len(values), edges, color=COLORS[truth], lw=1.7,
                  label=f'{name} (n={len(values):,})')
    ax.axvline(0.5, color='0.4', ls='--', lw=0.9)
    ax.set(xlabel=f"Model P({'pion' if column == 0 else 'kaon'})",
           ylabel='Fraction of true class / 0.01 bin', xlim=(0, 1))
    ax.grid(alpha=0.2)
    ax.legend(fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', type=Path, default=TEST)
    parser.add_argument('--predictions', type=Path, default=PREDICTIONS)
    parser.add_argument('--configs', type=Path, default=CONFIGS)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--only', help='Render one configuration (useful for checking one completed evaluation)')
    args = parser.parse_args()
    tags = configurations(args.configs)
    if args.only:
        if args.only not in tags:
            parser.error(f'Unknown LR sweep configuration: {args.only}')
        tags = [args.only]
    labels, _ = load_test(args.test)
    args.output.mkdir(parents=True, exist_ok=True)
    results = {}
    for tag in tags:
        prob = load_probabilities(tag, labels, args.predictions)
        metric, _ = measure(labels, prob[:, 0])
        predicted = prob.argmax(axis=1)
        pion = labels == 0
        kaon = ~pion
        results[tag] = {
            'argmax_accuracy': float((predicted == labels).mean()),
            'pion_called_kaon_at_0p5': float((predicted[pion] == 1).mean()),
            'kaon_called_pion_at_0p5': float((predicted[kaon] == 0).mean()),
            'exact_probability_ties': int((prob[:, 0] == prob[:, 1]).sum()),
            'unique_pion_probabilities': int(np.unique(prob[:, 0]).size),
            'kaon_misid_at_90pct_pion_efficiency': metric['kaon_misid_at_90pct_pion_efficiency'],
            'auc_pion_positive': metric['auc_pion_positive'],
        }
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
        for column, ax in enumerate(axes):
            histogram(ax, prob, labels, column)
        fig.suptitle(f'{tag}\nK mis-ID at 90% pion efficiency: '
                     f"{100 * metric['kaon_misid_at_90pct_pion_efficiency']:.2f}%"
                     f"  ·  AUC: {metric['auc_pion_positive']:.4f}")
        fig.tight_layout()
        for extension in ('png', 'pdf'):
            fig.savefig(args.output / f'probability_{tag}.{extension}', dpi=200)
        plt.close(fig)
    (args.output / 'probability_metrics.json').write_text(json.dumps(results, indent=2) + '\n')
    fields = ['config', 'argmax_accuracy', 'pion_called_kaon_at_0p5',
              'kaon_called_pion_at_0p5', 'exact_probability_ties',
              'unique_pion_probabilities', 'kaon_misid_at_90pct_pion_efficiency',
              'auc_pion_positive']
    with (args.output / 'probability_metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for tag, metric in results.items():
            writer.writerow({'config': tag, **metric})
    print(f'Created {len(tags)} probability distributions in {args.output}')


if __name__ == '__main__':
    main()
