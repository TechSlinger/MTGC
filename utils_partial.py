"""Hierarchical federated learning with PARTIAL client participation.

This is an extension of the authors' code (it is NOT in the paper). Their files stay unchanged.

What changes compared with utils_methods.py
-------------------------------------------
* In every group round e, group j trains only the clients listed in schedule[t][j][e]
  (n_j clients drawn at random, without replacement, from the group's clients).
* Group model   = plain average of the PARTICIPATING clients' models.
* Global model  = plain average of the N group models (every group counts the same).
* z (client)    : updated only for the participating clients. Absent clients keep their value
                  until it is reset to 0 at the start of the next global round (as in the authors' code).
* y (group)     : same formula as the authors', with the group model of the last group round.
With every client participating, this gives the same result as the authors' train_FedAvg /
train_MTGC / train_MTGC_Z / train_MTGC_Y (checked on a toy problem, see test_partial_logic.py).

The selection schedule is built BEFORE training from (seed, counts) only, so all methods that use
the same seed and counts see exactly the same absent clients.
"""
import numpy as np

# method -> (use_z, use_y)
METHODS = {
    'hfedavg': (False, False),   # HFedAvg
    'mtgc':    (True,  True),    # MTGC
    'local':   (True,  False),   # Local Correction (z only)
    'group':   (False, True),    # Group Correction (y only)
}


def parse_counts(spec, num_cells, per_cell):
    """'5' -> 5 clients in every group; '2,2,2,2,2,8,8,8,8,8' -> one count per group."""
    vals = [int(v) for v in str(spec).split(',')]
    if len(vals) == 1:
        vals = vals * num_cells
    if len(vals) != num_cells:
        raise ValueError('--n_part needs 1 value or %d values, got %d' % (num_cells, len(vals)))
    if any(v < 1 or v > per_cell for v in vals):
        raise ValueError('every count must be between 1 and %d' % per_cell)
    return vals


def make_schedule(counts, n_clnt, num_cells, com_amount, E, seed):
    """schedule[t][j][e] = sorted array of the clients of group j that train in group round e."""
    per_cell = n_clnt // num_cells
    rng = np.random.RandomState(seed + 2024)   # its own generator: nothing else can change it
    schedule = []
    for t in range(com_amount):
        round_sched = []
        for j in range(num_cells):
            base = j * per_cell
            round_sched.append([np.sort(base + rng.choice(per_cell, size=counts[j], replace=False))
                                for _ in range(E)])
        schedule.append(round_sched)
    return schedule


def hfl_partial(n_clnt, num_cells, n_par, com_amount, E, schedule, init_par, local_train, evaluate,
                use_z, use_y, n_minibatch, learning_rate, log=None, trace=None):
    """Pure NumPy training loop (no PyTorch inside, so it can be tested on its own).

    local_train(t, j, e, clnt, group_par, corr) -> new client parameters (flat float32 vector)
    evaluate(global_par) -> (loss, accuracy)
    """
    global_par = np.array(init_par, dtype='float32')
    Y = np.zeros((num_cells, n_par), dtype='float32')
    perf = np.zeros((com_amount, 2))
    updates = 0

    for t in range(com_amount):
        Z = np.zeros((n_clnt, n_par), dtype='float32')          # reset every global round
        group_pars = np.zeros((num_cells, n_par), dtype='float32')
        for j in range(num_cells):
            group_par = global_par.copy()
            for e in range(E):
                chosen = schedule[t][j][e]
                new_pars = []
                for clnt in chosen:
                    corr = np.zeros(n_par, dtype='float32')     # y + z, as in the authors' code
                    if use_z:
                        corr += Z[clnt]
                    if use_y:
                        corr += Y[j]
                    new_pars.append(local_train(t, j, e, int(clnt), group_par, corr))
                    updates += 1
                new_pars = np.stack(new_pars)
                new_group = new_pars.mean(axis=0)
                if use_z:
                    for clnt, par in zip(chosen, new_pars):
                        Z[clnt] = Z[clnt] + 1 / n_minibatch / learning_rate * (par - new_group)
                group_par = new_group
            group_pars[j] = group_par

        new_global = group_pars.mean(axis=0)
        if use_y:
            Y = Y + 1 / n_minibatch / learning_rate / E * (group_pars - new_global)
        global_par = new_global

        if trace is not None:
            trace(t, Z, Y, group_pars, global_par)
        loss, acc = evaluate(global_par)
        perf[t] = [loss, acc]
        if log is not None:
            log(t, loss, acc, updates)
    return perf, updates


def train_partial(data_obj, method, schedule, learning_rate, batch_size, epoch, n_minibatch,
                  com_amount, E, print_per, weight_decay, model_func, init_model, log_name,
                  lr_decay_per_round=1):
    """PyTorch wrapper around hfl_partial, using the authors' local training functions."""
    import torch
    import utils_general as ug

    use_z, use_y = METHODS[method]
    n_clnt = data_obj.n_client
    num_cells = data_obj.num_cells
    clnt_x, clnt_y = data_obj.clnt_x, data_obj.clnt_y

    n_par = len(ug.get_mdl_params([model_func()])[0])
    init_par = ug.get_mdl_params([init_model], n_par)[0]

    def local_train(t, j, e, clnt, group_par, corr):
        print('---- Global round {}, Cell {}, Group round {}, Training client {}'.format(t, j, e, clnt))
        clnt_model = ug.set_client_from_params(model_func().to(ug.device), group_par)
        for p in clnt_model.parameters():
            p.requires_grad = True
        lr_t = learning_rate * (lr_decay_per_round ** t)
        if method == 'hfedavg':
            clnt_model = ug.train_model(clnt_model, clnt_x[clnt], clnt_y[clnt], lr_t, batch_size, epoch,
                                        print_per, weight_decay, data_obj.dataset)
        else:
            diff = torch.tensor(corr, dtype=torch.float32, device=ug.device)   # y + z (or only one)
            clnt_model = ug.train_MTGC_mdl(clnt_model, model_func, diff, clnt_x[clnt], clnt_y[clnt], lr_t,
                                           batch_size, n_minibatch, print_per, weight_decay, data_obj.dataset)
        return ug.get_mdl_params([clnt_model], n_par)[0]

    def evaluate(global_par):
        model = ug.set_client_from_params(model_func().to(ug.device), global_par)
        return ug.get_acc_loss(data_obj.tst_x, data_obj.tst_y, model, data_obj.dataset)

    with open(log_name, 'w') as f:
        f.write('Starting {}: {}\n'.format(method, log_name))

    def log(t, loss, acc, updates):
        print('**** Communication all %3d, Test Accuracy: %.4f, Loss: %.4f' % (t + 1, acc, loss))
        with open(log_name, 'a') as f:
            f.write('Round {:3d}, testing accuracy {:.4f}, loss {:.4f}, client_updates {:d}\n'
                    .format(t, acc, loss, updates))

    return hfl_partial(n_clnt, num_cells, n_par, com_amount, E, schedule, init_par, local_train, evaluate,
                       use_z, use_y, n_minibatch, learning_rate, log=log)
