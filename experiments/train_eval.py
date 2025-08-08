from __future__ import division

import time
import os
import shutil

import numpy as np
import torch
import torch.nn.functional as F
from torch import tensor
from torch.utils.tensorboard import SummaryWriter
import utils as ut
import psgd
from tqdm import tqdm

from sklearn.metrics import f1_score, precision_score, recall_score

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

path_runs = "runs"

def run(
    dataset, 
    model,
    split,
    str_optimizer, 
    str_preconditioner, 
    runs, 
    epochs, 
    lr, 
    weight_decay, 
    early_stopping,  
    logger, 
    momentum,
    eps,
    update_freq,
    gamma,
    alpha,
    hyperparam
    ):
    if logger is not None:
        if hyperparam:
            logger += f"-{hyperparam}{eval(hyperparam)}"
        path_logger = os.path.join(path_runs, logger)
        print(f"path logger: {path_logger}")

        ut.empty_dir(path_logger)
        logger = SummaryWriter(log_dir=os.path.join(path_runs, logger)) if logger is not None else None

    val_losses, accs, val_f1s, test_f1s, durations = [], [], [], [], []
    torch.manual_seed(42)
    for i_run in range(runs):
        data = dataset[0]
        data = data.to(device)

        model.to(device).reset_parameters()
        if str_preconditioner == 'KFAC':

            preconditioner = psgd.KFAC(
                model, 
                eps, 
                sua=False, 
                pi=False, 
                update_freq=update_freq,
                alpha=alpha if alpha is not None else 1.,
                constraint_norm=False
            )
        else: 
            preconditioner = None

        if str_optimizer == 'Adam':
            optimizer = torch.optim.Adam(
                model.parameters(), 
                lr=lr, 
                weight_decay=weight_decay
            )
        elif str_optimizer == 'SGD':
            optimizer = torch.optim.SGD(
                model.parameters(), 
                lr=lr, 
                momentum=momentum,
            )

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_start = time.perf_counter()

        best_val_loss = float('inf')
        test_acc = 0
        test_f1 = 0
        val_f1 = 0
        val_loss_history = []

        for epoch in tqdm(range(1, epochs + 1)):
            lam = (float(epoch)/float(epochs))**gamma if gamma is not None else 0.
            train(model, optimizer, data, preconditioner, lam)
            eval_info = evaluate(model, data)
            eval_info['epoch'] = int(epoch)
            eval_info['run'] = int(i_run+1)
            eval_info['time'] = time.perf_counter() - t_start
            eval_info['eps'] = eps
            eval_info['update-freq'] = update_freq

            if gamma is not None:
                eval_info['gamma'] = gamma
            
            if alpha is not None:
                eval_info['alpha'] = alpha

            if logger is not None:
                for k, v in eval_info.items():
                    logger.add_scalar(k, v, global_step=epoch)
                
                    
            if eval_info['val loss'] < best_val_loss:
                best_val_loss = eval_info['val loss']
                test_acc = eval_info['test acc']
                test_f1 = eval_info['test f1']
                val_f1 = eval_info['val f1']

            val_loss_history.append(eval_info['val loss'])
            if early_stopping > 0 and epoch > epochs // 2:
                tmp = tensor(val_loss_history[-(early_stopping + 1):-1])
                if eval_info['val loss'] > tmp.mean().item():
                    break
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        t_end = time.perf_counter()

        val_losses.append(best_val_loss)
        accs.append(test_acc)
        test_f1s.append(test_f1)
        val_f1s.append(val_f1)
        durations.append(t_end - t_start)
    
    if logger is not None:
        logger.close()
    loss, acc, v_f1, t_f1, duration = tensor(val_losses), tensor(accs), tensor(val_f1s), tensor(test_f1s), tensor(durations)
    print(
        '\033[94mVal Loss:\033[0m {:.4f}, '
        '\033[92mVal F1:\033[0m {:.2f} ± {:.2f}, '
        '\033[93mTest Accuracy:\033[0m {:.2f} ± {:.2f}, '
        '\033[91mTest F1:\033[0m {:.2f} ± {:.2f}, '
        '\033[95mDuration:\033[0m {:.3f} sec'.format(
            loss.mean().item(),
            100 * v_f1.mean().item(),
            100 * v_f1.std().item(),
            100 * acc.mean().item(),
            100 * acc.std().item(),
            100 * t_f1.mean().item(),
            100 * t_f1.std().item(),
            duration.mean().item())
    )
    save_results('GBN',
                 dataset.name,
                 split,
                 loss.mean().item(),
                 v_f1.mean().item(),
                 v_f1.std().item(),
                 acc.mean().item(),
                 acc.std().item(),
                 t_f1.mean().item(),
                 t_f1.std().item(),
                 duration.mean().item())

    print(f"accuracies: {acc.tolist()}")
    ut.log_run_results_to_file(
        output_path='results.md',
        dataset_name=dataset.name if hasattr(dataset, 'name') else 'unknown',
        split_type=split,  # e.g., 'public' or 'complete'
        val_losses=val_losses,
        accs=accs,
        durations=durations,
        str_optimizer=str_optimizer,
        str_preconditioner=str_preconditioner,
        lr=lr,
        weight_decay=weight_decay,
        epochs=epochs,
        runs=runs,
        early_stopping=early_stopping,
        momentum=momentum,
        eps=eps,
        update_freq=update_freq,
        gamma=gamma,
        alpha=alpha,
        hyperparam=hyperparam
    )



def train(model, optimizer, data, preconditioner=None, lam=0.):
    model.train()
    optimizer.zero_grad()
    out = model(data)
    label = out.max(1)[1]
    label[data.train_mask] = data.y[data.train_mask]
    label.requires_grad = False
    
    loss = F.nll_loss(out[data.train_mask], label[data.train_mask])
    loss += lam * F.nll_loss(out[~data.train_mask], label[~data.train_mask])
    
    loss.backward(retain_graph=True)
    if preconditioner:
        preconditioner.step(lam=lam)
    optimizer.step()

def evaluate(model, data):
    model.eval()

    with torch.no_grad():
        logits = model(data)

    outs = {}
    for key in ['train', 'val', 'test']:
        mask = data['{}_mask'.format(key)]
        y_true = data.y[mask].cpu().numpy()
        y_pred = logits[mask].max(1)[1].cpu().numpy()

        loss = F.nll_loss(logits[mask], data.y[mask]).item()
        acc = (y_pred == y_true).sum() / len(y_true)

        # Compute metrics (use `average='macro'` for multi-class classification)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        recall = recall_score(y_true, y_pred, average='macro', zero_division=0)

        outs[f'{key} loss'] = loss
        outs[f'{key} acc'] = acc
        outs[f'{key} f1'] = f1
        outs[f'{key} precision'] = precision
        outs[f'{key} recall'] = recall

    return outs


import os
import pandas as pd


def save_results(method, dataset, split, val_loss, val_f1, val_f1_std, test_accuracy, test_accuracy_std, test_f1, test_f1_std,
                 duration, md_file='run_results.md', csv_file='run_results.csv'):
    """
    Save node classification results to Markdown and CSV files, appending for multiple runs.

    Args:
        dataset (str): Dataset name (e.g., 'Cora').
        split (str): Split type (e.g., 'Public').
        val_loss (float): Validation loss.
        val_f1 (float): Validation F1-score mean.
        val_f1_std (float): Validation F1-score standard deviation.
        test_accuracy (float): Test accuracy mean.
        test_accuracy_std (float): Test accuracy standard deviation.
        test_f1 (float): Test F1-score mean.
        test_f1_std (float): Test F1-score standard deviation.
        duration (float): Duration in seconds.
        md_file (str): Path to Markdown file.
        csv_file (str): Path to CSV file.
    """
    # Print results in the specified format
    print(
        '\033[94mVal Loss:\033[0m {:.4f}, '
        '\033[92mVal F1:\033[0m {:.2f} ± {:.2f}, '
        '\033[93mTest Accuracy:\033[0m {:.2f} ± {:.2f}, '
        '\033[91mTest F1:\033[0m {:.2f} ± {:.2f}, '
        '\033[95mDuration:\033[0m {:.3f} sec'.format(
            val_loss,
            100 * val_f1,
            100 * val_f1_std,
            100 * test_accuracy,
            100 * test_accuracy_std,
            100 * test_f1,
            100 * test_f1_std,
            duration
        )
    )

    # Prepare data for saving
    data = {
        'Method': [method],
        'Dataset': [dataset],
        'Split': [split],
        'Val Loss': [val_loss],
        'Val F1 (%)': [100 * val_f1],
        'Val F1 Std (%)': [100 * val_f1_std],
        'Test Accuracy (%)': [100 * test_accuracy],
        'Test Accuracy Std (%)': [100 * test_accuracy_std],
        'Test F1 (%)': [100 * test_f1],
        'Test F1 Std (%)': [100 * test_f1_std],
        'Duration (sec)': [duration]
    }
    df = pd.DataFrame(data)

    # Append to CSV file
    if os.path.exists(csv_file):
        existing_df = pd.read_csv(csv_file)
        df = pd.concat([existing_df, df], ignore_index=True)
    df.to_csv(csv_file, index=False)

    # Append to Markdown file
    md_row = f"| {dataset} | {split} | {val_loss:.4f} | {100 * val_f1:.2f} ± {100 * val_f1_std:.2f} | {100 * test_accuracy:.2f} ± {100 * test_accuracy_std:.2f} | {100 * test_f1:.2f} ± {100 * test_f1_std:.2f} | {duration:.3f} |\n"
    if not os.path.exists(md_file):
        md_content = """# GBM Node Classification Results

| Method  | Dataset | Split | Val Loss | Val F1 (%) | Test Accuracy (%) | Test F1 (%) | Duration (sec) |
|---------|---------|-------|----------|------------|-------------------|-------------|---------------|
"""
        with open(md_file, 'w') as f:
            f.write(md_content)
    with open(md_file, 'a') as f:
        f.write(md_row)

