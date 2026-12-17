"""Run HFedAvg / MTGC / Local Correction / Group Correction with partial client participation.

Examples (every command uses CIFAR-10, noniid 0.1, E=30, H=20, T=100 unless you change it):
  # reference: everybody participates
  python run_partial.py --method mtgc   --n_part 10
  # experiment 2: 5 of 10 clients in every group
  python run_partial.py --method mtgc   --n_part 5
  # experiment 3: uneven, 5 groups with 2 clients and 5 groups with 8 (5 on average)
  python run_partial.py --method mtgc   --n_part 2,2,2,2,2,8,8,8,8,8 --shuffle_groups
  # experiment 4: heavy absence, 2 of 10 in every group
  python run_partial.py --method hfedavg --n_part 2
Use the same --seed, --n_part (and --shuffle_groups) for every method you want to compare:
they then see exactly the same absent clients, the same data split and the same initial model.
"""
import argparse
import os

import numpy as np
import torch

from utils_general import *          # device, DatasetObject, client_model ...
from utils_partial import METHODS, parse_counts, make_schedule, train_partial

MODEL_FOR = {'CIFAR10': 'cifar10', 'fashion_mnist': 'fashion_mnist', 'CIFAR100': 'Resnet18',
             'emnist': 'emnist', 'mnist': 'mnist'}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', required=True, choices=sorted(METHODS))
    ap.add_argument('--n_part', default=None,
                    help="clients per group in each group round: '5' (all groups) or one value per group "
                         "'2,2,2,2,2,8,8,8,8,8'. Default: all clients.")
    ap.add_argument('--shuffle_groups', action='store_true',
                    help='shuffle which group gets which count (uses --seed)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--tag', default=None, help='name of the participation setting (default: automatic)')
    ap.add_argument('--dataset', default='CIFAR10')
    ap.add_argument('--num_cells', type=int, default=10)
    ap.add_argument('--num_client_per', type=int, default=10)
    ap.add_argument('--com_amount', type=int, default=100)
    ap.add_argument('--E', type=int, default=10)
    ap.add_argument('--epoch', type=int, default=5)
    ap.add_argument('--rule', default='noniid')
    ap.add_argument('--rule_arg', type=float, default=0.1)
    ap.add_argument('--lr', type=float, default=0.1)
    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    num_cells = args.num_cells
    per_cell = args.num_client_per
    n_client = num_cells * per_cell
    weight_decay = 1e-3
    batch_size = 50
    lr_decay_per_round = 1
    print_per = 5
    model_name = MODEL_FOR[args.dataset]

    # --- participation setting
    counts = parse_counts(args.n_part if args.n_part is not None else per_cell, num_cells, per_cell)
    if args.shuffle_groups:
        counts = [int(c) for c in np.random.RandomState(args.seed + 777).permutation(counts)]
    tag = args.tag or ('full' if all(c == per_cell for c in counts) else 'k' + '-'.join(str(c) for c in counts))
    print('Method: %s | clients per group: %s | average: %.1f of %d | tag: %s'
          % (args.method, counts, np.mean(counts), per_cell, tag))
    print('Client updates per global round: %d (full participation: %d)'
          % (args.E * sum(counts), args.E * n_client))

    # --- data and initial model (same files as the authors' scripts)
    data_obj = DatasetObject(dataset=args.dataset, n_client=n_client, num_cells=num_cells, rule=args.rule,
                             unbalanced_sgm=0, rule_arg=args.rule_arg)
    model_func = lambda: client_model(model_name)
    init_model = model_func()
    init_path = 'Output/%s/%s_init_mdl.pt' % (data_obj.name, model_name)
    if not os.path.exists(init_path):
        print("New directory!")
        os.makedirs('Output/%s/' % data_obj.name, exist_ok=True)
        torch.save(init_model.state_dict(), init_path)
    else:
        init_model.load_state_dict(torch.load(init_path))

    # H = number of local mini-batch steps (same formula as the authors')
    n_data_per_client = np.mean([len(y) for y in data_obj.clnt_y])
    n_iter_per_epoch = np.ceil(n_data_per_client / batch_size)
    n_minibatch = int(args.epoch * n_iter_per_epoch)
    print('H (local steps) = %d' % n_minibatch)

    schedule = make_schedule(counts, n_client, num_cells, args.com_amount, args.E, args.seed)

    os.makedirs('training_log', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    name = 'partial_%s_%s_%s_%s_s%d' % (args.method, args.dataset, args.rule, tag, args.seed)
    perf, updates = train_partial(data_obj, args.method, schedule, args.lr, batch_size, args.epoch, n_minibatch,
                                  args.com_amount, args.E, print_per, weight_decay, model_func, init_model,
                                  'training_log/%s.txt' % name, lr_decay_per_round)

    torch.save({'perf': perf, 'client_updates': updates, 'counts': counts, 'tag': tag,
                'args': vars(args)}, 'results/%s.pt' % name)
    print('Saved training_log/%s.txt and results/%s.pt' % (name, name))
