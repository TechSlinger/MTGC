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

Second mode (FedSteer-style weak/powerful participation, see utils_partial.py), --part_mode prob:
  # A: clients only. In every group 5 clients are weak (p=0.2) and 5 powerful (p=0.8) at each group round
  python run_partial.py --method mtgc --part_mode prob --rule_arg 0.1
  # C: A plus weak/powerful GROUPS (an absent group skips the whole global round)
  python run_partial.py --method mtgc --part_mode prob --group_level --rule_arg 0.1
  # plain average instead of inverse-probability weights
  python run_partial.py --method mtgc --part_mode prob --agg mean
Use the same --seed, --n_part (and --shuffle_groups) for every method you want to compare:
they then see exactly the same absent clients, the same data split and the same initial model.
"""
import argparse
import os

import numpy as np
import torch

from utils_general import *          # device, DatasetObject, client_model ...
from utils_partial import (METHODS, parse_counts, make_schedule, train_partial, make_probs,
                           make_group_probs, make_schedule_prob)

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
    ap.add_argument('--part_mode', default='count', choices=['count', 'prob'],
                    help="count: fixed number of clients per group (--n_part). "
                         "prob: weak/powerful clients with a participation probability (FedSteer-style)")
    ap.add_argument('--agg', default=None, choices=['mean', 'ipw'],
                    help="prob mode only: plain average ('mean') or inverse-probability weights ('ipw', default)")
    ap.add_argument('--client_p_weak', type=float, default=0.2)
    ap.add_argument('--client_p_strong', type=float, default=0.8)
    ap.add_argument('--client_frac_weak', type=float, default=0.5, help='fraction of weak clients in every group')
    ap.add_argument('--group_level', action='store_true', help='prob mode: groups can be absent too (option C)')
    ap.add_argument('--group_p_weak', type=float, default=0.2)
    ap.add_argument('--group_p_strong', type=float, default=0.8)
    ap.add_argument('--group_frac_weak', type=float, default=0.5, help='fraction of weak groups')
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
    group_sched = client_p = group_q = None
    prob_mode = args.part_mode == 'prob'
    if prob_mode:
        if args.n_part is not None or args.shuffle_groups:
            raise SystemExit('--n_part and --shuffle_groups belong to --part_mode count')
        agg = args.agg or 'ipw'
        client_p = make_probs(num_cells, per_cell, args.client_p_weak, args.client_p_strong,
                              args.client_frac_weak, args.seed)
        group_q = make_group_probs(num_cells, args.group_p_weak, args.group_p_strong,
                                   args.group_frac_weak, args.seed) if args.group_level else None
        counts = None
        tag = args.tag or ('C' if args.group_level else 'A')
        tag += '-c%g-%g' % (args.client_p_weak, args.client_p_strong)
        if args.group_level:
            tag += '-g%g-%g' % (args.group_p_weak, args.group_p_strong)
        print('Method: %s | aggregation: %s | tag: %s' % (args.method, agg, tag))
        print('Clients: %d weak (p=%g) and %d powerful (p=%g) per group -> %.1f present per group round on average'
              % (round(args.client_frac_weak * per_cell), args.client_p_weak,
                 per_cell - round(args.client_frac_weak * per_cell), args.client_p_strong,
                 client_p.reshape(num_cells, per_cell).sum(1).mean()))
        if args.group_level:
            print('Groups: weak groups %s (p=%g), the other groups are powerful (p=%g) -> %.1f groups per global round'
                  % ([int(g) for g in np.nonzero(group_q == args.group_p_weak)[0]], args.group_p_weak,
                     args.group_p_strong, group_q.sum()))
    else:
        if args.agg == 'ipw':
            raise SystemExit("--agg ipw needs --part_mode prob")
        agg = 'mean'
        counts = parse_counts(args.n_part if args.n_part is not None else per_cell, num_cells, per_cell)
        if args.shuffle_groups:
            counts = [int(c) for c in np.random.RandomState(args.seed + 777).permutation(counts)]
        if args.tag:
            tag = args.tag
        elif all(c == per_cell for c in counts):
            tag = 'full'
        elif len(set(counts)) == 1:
            tag = 'k%d' % counts[0]                                  # e.g. k5 = 5 clients in every group
        else:
            tag = 'k' + '-'.join(str(c) for c in counts)             # e.g. k2-3-4-5-6-4-5-6-7-8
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

    if prob_mode:
        schedule, group_sched = make_schedule_prob(client_p, group_q, num_cells, args.com_amount, args.E,
                                                   args.seed, args.group_level)
        n_upd = sum(len(schedule[t][j][e]) for t in range(args.com_amount) for j in range(num_cells)
                    for e in range(args.E) if group_sched[t][j])
        n_grp = sum(int(g.sum()) for g in group_sched)
        print('Planned: %d client updates over %d rounds (full participation: %d), %d group-rounds present of %d'
              % (n_upd, args.com_amount, args.com_amount * args.E * n_client, n_grp, args.com_amount * num_cells))
    else:
        schedule = make_schedule(counts, n_client, num_cells, args.com_amount, args.E, args.seed)

    os.makedirs('training_log', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    if prob_mode:   # alpha and aggregation in the name: several values will be tried
        name = 'partial_%s_%s_%s%g_%s_%s_s%d' % (args.method, args.dataset, args.rule, args.rule_arg, tag, agg,
                                                 args.seed)
    else:
        name = 'partial_%s_%s_%s_%s_s%d' % (args.method, args.dataset, args.rule, tag, args.seed)
    perf, updates = train_partial(data_obj, args.method, schedule, args.lr, batch_size, args.epoch, n_minibatch,
                                  args.com_amount, args.E, print_per, weight_decay, model_func, init_model,
                                  'training_log/%s.txt' % name, lr_decay_per_round,
                                  group_sched=group_sched, client_p=client_p, group_q=group_q, agg=agg)

    torch.save({'perf': perf, 'client_updates': updates, 'counts': counts, 'tag': tag,
                'client_p': client_p, 'group_q': group_q, 'agg': agg, 'args': vars(args)}, 'results/%s.pt' % name)
    print('Saved training_log/%s.txt and results/%s.pt' % (name, name))
