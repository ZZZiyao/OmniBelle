#!/usr/bin/env python3
"""Plot one exact-cut Belle II ROC per LR configuration and export metrics."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from belle2_lr_sweep_analysis import (
    CONFIGS, OUTPUT, PREDICTIONS, TEST, configurations, load_probabilities,
    load_test, measure,
)


def short_label(tag):
    tail = tag.removeprefix('belle2_exact_a_')
    return tail.replace('finetune_', 'FT ').replace('scratch_', 'scratch ')


def save(fig, output, stem):
    for extension in ('png', 'pdf'):
        fig.savefig(output / f'{stem}.{extension}', dpi=200)
    plt.close(fig)


def draw(ax, curve, label, color, metric=None, style='-'):
    x, y = curve  # pion efficiency, 1 - K mis-ID
    suffix = '' if metric is None else f'  (K mis-ID {100 * metric:.1f}%)'
    ax.plot(x, y, color=color, ls=style, lw=1.7, label=label + suffix)


def decorate(ax, title):
    ax.plot([0, 1], [1, 0], color='0.75', ls=':', lw=0.8)
    ax.axvline(0.9, color='0.6', ls='--', lw=0.8)
    ax.set(xlabel='Pion efficiency', ylabel='Kaon rejection (1 − K mis-ID)',
           title=title, xlim=(0, 1), ylim=(0, 1))
    ax.grid(alpha=0.2)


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
    labels, top_score = load_test(args.test)
    top_metric, top_curve = measure(labels, top_score)
    model_metrics, curves = {}, {}
    args.output.mkdir(parents=True, exist_ok=True)

    for tag in tags:
        probabilities = load_probabilities(tag, labels, args.predictions)
        metric, curve = measure(labels, probabilities[:, 0])
        model_metrics[tag], curves[tag] = metric, curve
        fig, ax = plt.subplots(figsize=(7.2, 6.2))
        draw(ax, top_curve, 'TOP likelihood', '#333333',
             top_metric['kaon_misid_at_90pct_pion_efficiency'], '--')
        draw(ax, curve, short_label(tag), '#2563eb',
             metric['kaon_misid_at_90pct_pion_efficiency'])
        ax.scatter([0.9], [metric['kaon_rejection_at_90pct_pion_efficiency']],
                   color='#2563eb', s=32, zorder=3)
        decorate(ax, f'Belle II TOP · 5–70 ns, 17–41 hits · {short_label(tag)}')
        ax.legend(loc='lower left', fontsize=8)
        fig.tight_layout()
        save(fig, args.output, f'roc_{tag}')

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.3), sharex=True, sharey=True)
    groups = [('Scratch', [t for t in tags if '_scratch_' in t]),
              ('Fine-tune', [t for t in tags if '_finetune_' in t])]
    for ax, (title, group) in zip(axes, groups, strict=True):
        draw(ax, top_curve, 'TOP likelihood', '#333333',
             top_metric['kaon_misid_at_90pct_pion_efficiency'], '--')
        for i, tag in enumerate(group):
            color = plt.get_cmap('tab10')(i % 10)
            draw(ax, curves[tag], short_label(tag), color,
                 model_metrics[tag]['kaon_misid_at_90pct_pion_efficiency'])
        decorate(ax, title)
        ax.legend(loc='lower left', fontsize=7)
    fig.suptitle(f'Belle II exact-cut LR sweep · same {len(labels):,} test events')
    fig.tight_layout()
    save(fig, args.output, 'roc_all')

    report = {
        'test_file': str(args.test),
        'test_events': len(labels),
        'pions': int((labels == 0).sum()),
        'kaons': int((labels == 1).sum()),
        'score_definition': 'P(pion) for models; logL_pi - logL_K for TOP',
        'working_point': 'linear interpolation at 90% efficiency, first point for tied efficiency',
        'TOP': top_metric,
        'models': model_metrics,
    }
    (args.output / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    fields = ['config', 'kaon_misid_at_90pct_pion_efficiency',
              'kaon_rejection_at_90pct_pion_efficiency',
              'pion_misid_at_90pct_kaon_efficiency',
              'pion_rejection_at_90pct_kaon_efficiency',
              'auc_pion_positive', 'empirical_pion_efficiency',
              'empirical_kaon_misid', 'unique_pion_scores']
    with (args.output / 'metrics.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, metric in [('TOP', top_metric), *model_metrics.items()]:
            writer.writerow({'config': name, **metric})
    print(f"TOP: K mis-ID at 90% pion efficiency = {100 * top_metric['kaon_misid_at_90pct_pion_efficiency']:.2f}%")
    for tag, metric in model_metrics.items():
        print(f"{short_label(tag)}: K mis-ID = {100 * metric['kaon_misid_at_90pct_pion_efficiency']:.2f}%, "
              f"pion rejection = {metric['pion_rejection_at_90pct_kaon_efficiency']}, "
              f"AUC = {metric['auc_pion_positive']:.5f}")
    print(f'Figures and metrics: {args.output}')


if __name__ == '__main__':
    main()
