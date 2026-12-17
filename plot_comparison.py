"""Plot test accuracy against global rounds, in the style of the paper's Figures 3 and 4.

Examples (run from the code folder):
  python plot_comparison.py                                  # noniid, MTGC vs HFedAvg
  python plot_comparison.py --rule mix2
  python plot_comparison.py --rule noniid --methods MTGC HFL Z Y
  python plot_comparison.py --logdir logs/seed0 logs/seed1 logs/seed2   # mean +- std
  python plot_comparison.py --paths MTGC=a.txt HFedAvg=b.txt --title "My test"

Log names it looks for, in this order, inside each --logdir:
  training_log_<PREFIX>_<dataset>_<rule>_N<cells>.txt   (new names, rule included)
  training_log_<PREFIX>_<dataset>_N<cells>.txt          (original names, no rule)
"""
import argparse
import os
import re

import matplotlib
matplotlib.use('Agg')  # works on a server without a screen
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

# Log prefix -> (legend label, color)
METHODS = {
    'MTGC': ('MTGC', 'tab:blue'),
    'HFL': ('HFedAvg', 'tab:red'),
    'Z': ('Local Correction', 'tab:green'),
    'Y': ('Group Correction', 'tab:orange'),
    'fedprox': ('FedProx', 'tab:purple'),
    'fedyn': ('FedDyn', 'tab:brown'),
}
RULE_TITLES = {
    'noniid': 'group non-i.i.d. & client non-i.i.d.',
    'mix2': 'group non-i.i.d. & client i.i.d.',
    'Dirichlet': 'group i.i.d. & client non-i.i.d.',
    'iid': 'i.i.d.',
}
FALLBACK_COLORS = ['tab:cyan', 'tab:pink', 'tab:olive', 'tab:gray']


def read_log(path):
    """Return the accuracies (%) stored in one training log."""
    with open(path) as f:
        values = re.findall(r'Round\s+\d+, testing accuracy ([0-9.]+)', f.read())
    return np.array([float(v) for v in values]) * 100


def find_log(logdir, prefix, dataset, rule, cells):
    new = os.path.join(logdir, 'training_log_%s_%s_%s_N%d.txt' % (prefix, dataset, rule, cells))
    old = os.path.join(logdir, 'training_log_%s_%s_N%d.txt' % (prefix, dataset, cells))
    if os.path.exists(new):
        return new
    if os.path.exists(old):
        print('Note: using %s, whose name has no rule. Make sure it was run with --rule %s.'
              % (old, rule))
        return old
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument('--rule', default='noniid', help='data rule: noniid, mix2, Dirichlet, iid')
    ap.add_argument('--dataset', default='CIFAR10')
    ap.add_argument('--cells', type=int, default=10, help='number of groups N')
    ap.add_argument('--methods', nargs='+', default=['MTGC', 'HFL'],
                    help='log prefixes: ' + ', '.join(METHODS))
    ap.add_argument('--logdir', nargs='+', default=['training_log'],
                    help='one folder per seed; several folders give mean +- std')
    ap.add_argument('--paths', nargs='+', default=None,
                    help='explicit logs as LABEL=file1[,file2,...] (overrides --methods/--logdir)')
    ap.add_argument('--title', default=None)
    ap.add_argument('--output', default=None, help='output name without extension')
    ap.add_argument('--last', type=int, default=10, help='rounds averaged for the final accuracy')
    args = ap.parse_args()

    # Build {label: (color, [log files])}
    runs = {}
    if args.paths:
        for i, item in enumerate(args.paths):
            label, files = item.split('=', 1)
            color = FALLBACK_COLORS[i % len(FALLBACK_COLORS)]
            for key, (lab, col) in METHODS.items():
                if lab == label:
                    color = col
            runs[label] = (color, files.split(','))
    else:
        for prefix in args.methods:
            label, color = METHODS.get(prefix, (prefix, FALLBACK_COLORS[0]))
            files = [find_log(d, prefix, args.dataset, args.rule, args.cells) for d in args.logdir]
            runs[label] = (color, [f for f in files if f])

    plt.figure(figsize=(6, 4.5))
    for label, (color, paths) in runs.items():
        curves = [read_log(p) for p in paths if os.path.exists(p)]
        curves = [c for c in curves if len(c) > 0]
        if not curves:
            print('%s: no results found, skipped' % label)
            continue

        n = min(len(c) for c in curves)  # compare seeds over the same rounds
        data = np.stack([c[:n] for c in curves])
        mean, std = data.mean(axis=0), data.std(axis=0)
        rounds = np.arange(1, n + 1)

        plt.plot(rounds, mean, color=color, linewidth=1.8, marker='o', markersize=3, label=label)
        if len(curves) > 1:
            plt.fill_between(rounds, mean - std, mean + std, color=color, alpha=0.25)

        last = min(args.last, n)
        print('%s: %d rounds, %d seed(s) | best accuracy: %.2f%% | mean of last %d rounds: %.2f%%'
              % (label, n, len(curves), mean.max(), last, mean[-last:].mean()))

    if not plt.gca().lines:
        raise SystemExit('Nothing to plot. Check --rule, --dataset, --cells and --logdir.')

    title = args.title or '%s (%s)' % (args.dataset, RULE_TITLES.get(args.rule, args.rule))
    output = args.output or 'comparison_%s_%s' % (args.dataset, args.rule)
    plt.title(title)
    plt.gca().xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    plt.xlabel('Global Rounds')
    plt.ylabel('Testing Accuracy (%)')
    plt.grid(True, linestyle=':')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(output + '.png', dpi=300)
    plt.savefig(output + '.pdf')
    print('Saved %s.png and %s.pdf' % (output, output))


if __name__ == '__main__':
    main()
