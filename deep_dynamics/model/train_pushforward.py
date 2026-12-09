"""Original train.py + the pushforward trick as implemented by Brandstetter et al. (MP-PDE solvers, ICLR 2022,
official code experiments/train.py + train_helper.py). Nothing else is changed: same model (sigmoid guard,
PyTorch default init), same MSE loss, same optimizer and learning rate from the config, same data split,
same batches and batch order, same validation (one-step), same checkpointing.

The authors' rule (their defaults):
  * max_unrolling = epoch if epoch <= unrolling else unrolling      (epoch counted from 0, unrolling = 1)
  * every batch draws  r = random.choice([0, ..., max_unrolling])
      -> epoch 0: always r = 0 (plain one-step training); afterwards r = 0 or 1 with equal probability
  * r > 0: the model is run r steps WITHOUT gradient, each feeding its own prediction back in as the newest
    state; the loss (and gradient) is only on the last step.

Here the last step always predicts the label of the window that train.py would have used, so targets and
batches are identical to train.py; the r self-fed steps start r windows earlier. A sample whose previous
r windows are not consecutive (start of a recording / padding) uses r = 0. The self-fed steps always start
from zero GRU memory.

Checkpointing (differs from train.py): the checkpoint epoch_N.pth is saved when the SELF-FED validation loss improves
(validation windows predicted after r = 0, 1, 3, 7, ... up to `unrolling` self-fed steps, MSE averaged over these r;
with --unrolling 0 this is the one-step val loss). The one-step val loss is still printed and logged. The latest epoch
is always saved as last_epoch.pth. Runs from before this change selected checkpoints on the one-step val loss.

Noise injection (optional; --noise_sigma VX VY W in raw units, or --noise_frac F = F x the std of each state's
true one-step change (label - newest history row) over the training windows; data only, no model): noise is added to the states vx, vy, yaw rate of the history rows of each training input (after any
self-fed steps); the target stays the true next state. --noise_type random_walk (default, as Sanchez-Gonzalez et al.
2020): a random walk along the history from the oldest row to the newest, with per-row steps of std sigma / sqrt(H),
so the newest row has std sigma; iid: independent noise of std sigma on every row. Padding windows get no noise.
Use with --unrolling 0 for pure noise training. Validation is never noisy.
--val_unrolling R sets the largest r of the self-fed validation (default: = --unrolling), so a noise run can be
selected with the same self-fed validation as a pushforward run.

Rollout loss (optional, --rollout_loss): everything above is kept (same schedule for r, same random draw of r per
batch, same batches and final targets, same self-fed validation and checkpointing), but the r self-fed steps are run
WITH gradient and the loss is the mean of the one-step MSE over ALL r + 1 steps of the series (windows g-r, ..., g with
their own labels), instead of the last step only. Samples whose previous r windows are not consecutive use r = 0.

Usage (from deep_dynamics/model), e.g.:
  python3 train_pushforward.py ../cfgs/model/deep_dynamics.yaml ../data/DYN-PP-ETHZ_5.npz dd_ethz_pfauthor_s2 \
      --reset_hidden --seed 2 --log_wandb
"""
import os
import pickle
import random

import numpy as np
import torch
import wandb
import yaml

from deep_dynamics.model.models import string_to_model, string_to_dataset

if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")


def self_fed_inputs(model, dataset, g, r, follows, mean, scale):
    """Inputs for windows g after r self-fed steps (no gradient). Returns (inputs, norm_inputs, used) where
    used[i] says whether sample i got the self-fed history (else its original window is kept)."""
    X, H = dataset.X_data, dataset.X_data.shape[1]
    inputs, norm_inputs = X[g].clone(), dataset.X_norm[g].clone()
    start = g - r
    ok = start >= 0
    for j in range(r):                                   # windows start..g must follow each other
        ok &= follows[torch.clamp(start + j, min=0)]
    if r == 0 or not ok.any():
        return inputs, norm_inputs, ok & (r > 0)
    s = start[ok]
    preds = []
    with torch.no_grad():
        for j in range(r + 1):
            W = X[s + j].clone()
            for m in range(1, min(j, H) + 1):            # newest rows of window s+j = own earlier predictions
                W[:, H - m, :3] = preds[j - m]
            if j == r:
                break
            h = model.init_hidden(len(W)) if model.is_rnn else None
            out = model(W, (W - mean) / scale, h)[0] if model.is_rnn else model(W, (W - mean) / scale)[0]
            preds.append(out)
    inputs[ok] = W
    norm_inputs[ok] = (W - mean) / scale
    return inputs, norm_inputs, ok


def rollout_series_loss(model, dataset, g, r, follows, mean, scale, weights):
    """--rollout_loss: per sample, the mean MSE over all r + 1 steps of the self-fed series ending at window g, with
    gradient through every step (own predictions fed back as in self_fed_inputs). Samples without r consecutive previous
    windows use r = 0 (their own window only). Returns the batch mean and the number of self-fed samples."""
    X, Y, H = dataset.X_data, dataset.y_data, dataset.X_data.shape[1]
    start = g - r
    ok = start >= 0
    for j in range(r):
        ok &= follows[torch.clamp(start + j, min=0)]
    if r == 0:
        ok = torch.zeros_like(ok)
    per_sample = torch.zeros(len(g), device=device)

    def step(W):
        W = W.to(device)
        h = model.init_hidden(len(W)) if model.is_rnn else None
        return model(W, (W - mean) / scale, h)[0] if model.is_rnn else model(W, (W - mean) / scale)[0]

    if (~ok).any():                                      # plain one-step for these samples
        gi = g[~ok]
        per_sample[~ok] = model.weighted_mse_loss(step(X[gi].clone()), Y[gi].to(device), weights).mean(1)
    if ok.any():
        s, preds, acc = start[ok], [], 0.0
        for j in range(r + 1):
            W = X[s + j].clone().to(device)
            if j:
                W = W.clone()
                for m in range(1, min(j, H) + 1):        # newest rows = own earlier predictions (with gradient)
                    W[:, H - m, :3] = preds[j - m]
            out = step(W)
            preds.append(out)
            acc = acc + model.weighted_mse_loss(out, Y[s + j].to(device), weights).mean(1)
        per_sample[ok] = acc / (r + 1)
    return per_sample.mean(), int(ok.sum())


def validation_rs(unrolling):
    """Numbers of self-fed steps used for the self-fed validation loss: 0, 1, 3, 7, ... (2^j - 1, log-spaced like the
    error-vs-step plots) up to and including `unrolling`. unrolling = 0 gives [0], i.e. the one-step val loss."""
    rs = [0] + [2 ** j - 1 for j in range(1, 12) if 2 ** j - 1 <= unrolling]
    if unrolling not in rs:
        rs.append(unrolling)
    return rs


def self_fed_val_loss(model, dataset, val_indices, rs, follows, mean, scale, batch_size=512):
    """MSE on the validation windows after r self-fed steps, for each r in rs (no gradient). For r > 0 only samples
    whose previous r windows are consecutive are counted (the others have no such history)."""
    out = {}
    with torch.no_grad():
        for r in rs:
            se, n = 0.0, 0
            for b in range(0, len(val_indices), batch_size):
                g = val_indices[b:b + batch_size]
                inputs, norm_inputs, used = self_fed_inputs(model, dataset, g, r, follows, mean, scale)
                keep = used if r > 0 else torch.ones(len(g), dtype=torch.bool)
                if not keep.any():
                    continue
                inputs, norm_inputs, labels = inputs[keep].to(device), norm_inputs[keep].to(device), dataset.y_data[g][keep].to(device)
                if model.is_rnn:
                    pred = model(inputs, norm_inputs, model.init_hidden(len(inputs)))[0]
                else:
                    pred = model(inputs, norm_inputs)[0]
                se += float(((pred - labels) ** 2).mean(1).sum())
                n += len(inputs)
            out[r] = se / max(n, 1)
    return out


def train(model, dataset, train_indices, train_index_loader, val_data_loader, experiment_name, log_wandb, output_dir,
          project_name=None, reset_hidden=False, unrolling=1, val_indices=None, noise_sigma=None, val_unrolling=None,
          noise_type="random_walk", noise_frac=None, rollout_loss=False):
    print("Starting experiment: {}".format(experiment_name))
    if log_wandb:
        if model.is_rnn:
            architecture = "RNN"
            gru_layers = model.param_dict["MODEL"]["LAYERS"][0]["LAYERS"]
            hidden_layer_size = model.param_dict["MODEL"]["LAYERS"][1]["OUT_FEATURES"]
            hidden_layers = len(model.param_dict["MODEL"]["LAYERS"]) - 2
        else:
            architecture = "FFNN"
            gru_layers = 0
            hidden_layer_size = model.param_dict["MODEL"]["LAYERS"][0]["OUT_FEATURES"]
            hidden_layers = len(model.param_dict["MODEL"]["LAYERS"]) - 1
        wandb.init(project=project_name, name=experiment_name, config={
            "learning_rate": model.param_dict["MODEL"]["OPTIMIZATION"]["LR"],
            "hidden_layers": hidden_layers,
            "hidden_layer_size": hidden_layer_size,
            "batch_size": model.param_dict["MODEL"]["OPTIMIZATION"]["BATCH_SIZE"],
            "timestamps": model.param_dict["MODEL"]["HORIZON"],
            "architecture": architecture,
            "gru_layers": gru_layers,
            "reset_hidden": reset_hidden,
            "pushforward": "Brandstetter et al. schedule", "unrolling": unrolling,
            "noise_sigma": noise_sigma, "noise_frac": noise_frac, "noise_type": noise_type,
            "val_unrolling": val_unrolling, "rollout_loss": rollout_loss})
        wandb.watch(model, log='all')

    # window i+1 is exactly one time step after window i (same recording, no padding)
    X, Y = dataset.X_data, dataset.y_data
    nonzero = X.reshape(len(X), -1).abs().sum(1) > 0
    follows = torch.zeros(len(X), dtype=torch.bool)
    follows[:-1] = nonzero[:-1] & nonzero[1:] & torch.isclose(X[1:, -1, :3], Y[:-1], atol=1e-5).all(1)
    mean = torch.tensor(dataset.scaler.mean_).float().to(device)
    scale = torch.tensor(dataset.scaler.scale_).float().to(device)
    train_indices = torch.as_tensor(train_indices).long()
    val_indices = torch.as_tensor(val_indices).long()
    val_rs = validation_rs(unrolling if val_unrolling is None else val_unrolling)
    H = X.shape[1]
    if noise_frac is not None:   # sigma = fraction of the std of the true one-step change of each state (training windows)
        tr = train_indices[nonzero[train_indices]]
        noise_sigma = [float(v) * noise_frac for v in (Y[tr] - X[tr, -1, :3]).std(0)]
    sigma = None if noise_sigma is None else torch.tensor(noise_sigma).float()
    if sigma is not None:
        print("noise injection ({}): sigma at the newest row (vx, vy, yaw rate) = {}".format(
            noise_type, [round(v, 6) for v in noise_sigma]))
        if log_wandb:
            wandb.config.update({"noise_sigma_used": noise_sigma})
    if rollout_loss:
        assert sigma is None, "--rollout_loss is not combined with noise"
        print("rollout loss: gradient through all self-fed steps, loss = mean over all r + 1 steps")
    print("self-fed validation at r =", val_rs, "self-fed steps; checkpoints selected on its mean")

    valid_loss_min = torch.inf
    model.train()
    model.to(device)
    weights = torch.tensor([1.0, 1.0, 1.0]).to(device)
    for i in range(model.epochs):
        max_unrolling = i if i <= unrolling else unrolling          # authors' schedule (epoch counted from 0)
        choices = list(range(max_unrolling + 1))
        train_steps = 0
        train_loss_accum = 0.0
        n_pf_batches, n_pf_samples, n_samples = 0, 0, 0
        grad_norms = []
        if model.is_rnn:
            h = model.init_hidden(model.batch_size)
        for (local,) in train_index_loader:
            g = train_indices[local]
            r = random.choice(choices)
            if rollout_loss:
                model.zero_grad()
                loss, n_used = rollout_series_loss(model, dataset, g, r, follows, mean, scale, weights)
                n_pf_batches += int(r > 0)
                n_pf_samples += n_used
                n_samples += len(g)
                train_loss_accum += loss.item()
                train_steps += 1
                loss.backward()
                grad_norms.append(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters()
                                                 if p.grad is not None)).item())
                model.optimizer.step()
                continue
            inputs, norm_inputs, used = self_fed_inputs(model, dataset, g, r, follows, mean, scale)
            labels = Y[g]
            if sigma is not None:                        # noise on the history states; padding windows untouched
                real = inputs.reshape(len(inputs), -1).abs().sum(1) > 0
                if noise_type == "random_walk":         # cumulative from oldest to newest row; newest std = sigma
                    eps = torch.cumsum(torch.randn_like(inputs[real, :, :3]), dim=1) * sigma / np.sqrt(H)
                else:
                    eps = torch.randn_like(inputs[real, :, :3]) * sigma
                inputs[real, :, :3] += eps
                norm_inputs = (inputs - mean.cpu()) / scale.cpu()
            inputs, labels, norm_inputs = inputs.to(device), labels.to(device), norm_inputs.to(device)
            n_pf_batches += int(r > 0)
            n_pf_samples += int(used.sum())
            n_samples += len(g)
            if model.is_rnn:
                if reset_hidden:
                    h = model.init_hidden(inputs.shape[0])
                else:
                    h = h.data
            model.zero_grad()
            if model.is_rnn:
                output, h, _ = model(inputs, norm_inputs, h)
            else:
                output, _, _ = model(inputs, norm_inputs)
            loss = model.weighted_mse_loss(output, labels, weights).mean()
            train_loss_accum += loss.item()
            train_steps += 1
            loss.backward()
            # global gradient norm, measured only (gradients are not modified)
            grad_norms.append(torch.sqrt(sum((p.grad.detach() ** 2).sum() for p in model.parameters()
                                             if p.grad is not None)).item())
            model.optimizer.step()
        model.eval()
        val_steps = 0
        val_loss_accum = 0.0
        for inp, lab, norm_inp in val_data_loader:
            if model.is_rnn:
                val_h = model.init_hidden(inp.shape[0])
            inp, lab, norm_inp = inp.to(device), lab.to(device), norm_inp.to(device)
            if model.is_rnn:
                val_h = val_h.data
                out, val_h, _ = model(inp, norm_inp, val_h)
            else:
                out, _, _ = model(inp, norm_inp)
            val_loss = model.weighted_mse_loss(out, lab, weights).mean()
            val_loss_accum += val_loss.item()
            val_steps += 1
        mean_train_loss = train_loss_accum / train_steps
        mean_val_loss = val_loss_accum / val_steps
        # Fix 1: self-fed validation loss. Validation windows are predicted after r self-fed steps (same procedure
        # as training, target = the validation window's own label) for r in val_rs, and the MSE is averaged over
        # these r. Checkpoints are selected on this, not on the one-step val loss (which is still logged).
        pf_val_by_r = self_fed_val_loss(model, dataset, val_indices, val_rs, follows, mean, scale)
        pf_val_loss = float(np.mean(list(pf_val_by_r.values())))
        if log_wandb:
            wandb.log({"train_loss": mean_train_loss})
            wandb.log({"val_loss": mean_val_loss})
            wandb.log({"pf_val_loss": pf_val_loss, **{"pf_val_loss_r%d" % r: v for r, v in pf_val_by_r.items()}})
            wandb.log({"grad_norm_max": float(np.max(grad_norms)), "grad_norm_median": float(np.median(grad_norms)),
                       "grad_norm_min": float(np.min(grad_norms))})
        if pf_val_loss < valid_loss_min:
            torch.save(model.state_dict(), "%s/epoch_%s.pth" % (output_dir, i + 1))
            print('Self-fed validation loss decreased ({:.6f} --> {:.6f}).  Saving model ...'.format(valid_loss_min, pf_val_loss))
            valid_loss_min = pf_val_loss
            if log_wandb:
                wandb.log({"best_pf_val_loss": pf_val_loss})
        # Fix 2: always keep the latest epoch too (overwritten every epoch; the name does not match epoch_*.pth, so
        # the evaluation scripts still pick the selected checkpoint)
        torch.save(model.state_dict(), "%s/last_epoch.pth" % output_dir)
        print("Epoch: {}/{}...".format(i + 1, model.epochs),
              "Loss: {:.6f}...".format(mean_train_loss),
              "Val Loss: {:.6f}".format(mean_val_loss),
              "| self-fed val {:.6f} ({})".format(pf_val_loss, " ".join("r{}:{:.3g}".format(r, v) for r, v in pf_val_by_r.items())),
              "| grad norm median {:.3g} max {:.3g}".format(np.median(grad_norms), np.max(grad_norms)),
              "| pushforward batches {}/{}, samples self-fed {}/{}".format(n_pf_batches, train_steps, n_pf_samples, n_samples))
        if np.isnan(mean_val_loss):
            break
        model.train()
    wandb.finish()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train a deep dynamics model with the pushforward trick (Brandstetter et al.).")
    parser.add_argument("model_cfg", type=str, help="Config file for model")
    parser.add_argument("dataset", type=str, help="Dataset file")
    parser.add_argument("experiment_name", type=str, help="Name for experiment")
    parser.add_argument("--log_wandb", action='store_true', default=False, help="Log experiment in wandb")
    parser.add_argument("--reset_hidden", action='store_true', default=False, help="Reset GRU hidden state to zero for every training batch (as train.py)")
    parser.add_argument("--seed", type=int, default=None, help="Seed for weight initialization, batch order and the pushforward draws (the train/val split always uses seed 0)")
    parser.add_argument("--unrolling", type=int, default=1, help="Maximum number of self-fed steps (authors' default 1)")
    parser.add_argument("--epochs", type=int, default=None, help="Override NUM_EPOCHS (for short tests only)")
    parser.add_argument("--noise_sigma", type=float, nargs=3, default=None, metavar=("VX", "VY", "W"),
                        help="Gaussian noise std (raw units) added to the history states of every training input")
    parser.add_argument("--noise_frac", type=float, default=None,
                        help="Noise std at the newest row = this multiple of the std of each state's true one-step change (training windows)")
    parser.add_argument("--noise_type", type=str, default="random_walk", choices=["random_walk", "iid"])
    parser.add_argument("--val_unrolling", type=int, default=None,
                        help="Largest number of self-fed steps in the validation used for checkpointing (default = --unrolling)")
    parser.add_argument("--rollout_loss", action="store_true", default=False,
                        help="Gradient through the self-fed steps and loss on all r + 1 steps (else: last step only)")
    parser.add_argument("--lr", type=float, default=None, help="Override the config learning rate (constant, no decay)")
    args = parser.parse_args()
    argdict: dict = vars(args)
    if argdict["seed"] is not None:
        random.seed(argdict["seed"])
        np.random.seed(argdict["seed"])
        torch.manual_seed(argdict["seed"])
    with open(argdict["model_cfg"], 'rb') as f:
        param_dict = yaml.load(f, Loader=yaml.SafeLoader)
    if argdict["epochs"] is not None:
        param_dict["MODEL"]["OPTIMIZATION"]["NUM_EPOCHS"] = argdict["epochs"]
    if argdict["lr"] is not None:
        param_dict["MODEL"]["OPTIMIZATION"]["LR"] = argdict["lr"]
    print("learning rate:", param_dict["MODEL"]["OPTIMIZATION"]["LR"])
    model =string_to_model[param_dict["MODEL"]["NAME"]](param_dict)
    data_npy = np.load(argdict["dataset"])
    dataset = string_to_dataset[param_dict["MODEL"]["NAME"]](data_npy["features"], data_npy["labels"])
    cfg_name = os.path.basename(os.path.normpath(argdict["model_cfg"])).split('.')[0]
    os.makedirs("../output/%s" % cfg_name, exist_ok=True)
    output_dir = "../output/%s/%s" % (cfg_name, argdict["experiment_name"])
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    else:
        print("Experiment already exists. Choose a different name")
        exit(0)
    train_dataset, val_dataset = dataset.split(0.8)  # calls torch.manual_seed(0) internally
    shuffle_gen = None
    if argdict["seed"] is not None:
        shuffle_gen = torch.Generator()
        shuffle_gen.manual_seed(argdict["seed"])
    # same sampler as train.py (same length, batch size, drop_last, generator) -> identical batches;
    # it yields positions in the training split, mapped to window indices inside train()
    train_index_loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.arange(len(train_dataset))),
                                                     batch_size=model.batch_size, shuffle=True, drop_last=True, generator=shuffle_gen)
    val_data_loader = torch.utils.data.DataLoader(val_dataset, batch_size=model.batch_size, shuffle=False)
    with open(os.path.join(output_dir, "scaler.pkl"), "wb") as f:
        pickle.dump(dataset.scaler, f)
    train(model, dataset, train_dataset.indices, train_index_loader, val_data_loader, argdict["experiment_name"],
          argdict["log_wandb"], output_dir, reset_hidden=argdict["reset_hidden"], unrolling=argdict["unrolling"],
          val_indices=val_dataset.indices, noise_sigma=argdict["noise_sigma"], val_unrolling=argdict["val_unrolling"],
          noise_type=argdict["noise_type"], noise_frac=argdict["noise_frac"], rollout_loss=argdict["rollout_loss"])
