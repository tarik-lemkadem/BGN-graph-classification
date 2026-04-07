"""
Training & Evaluation for Graph Classification
================================================
Provides:
  - train_epoch()   — one epoch of mini-batch training
  - evaluate()      — accuracy + loss on a DataLoader
  - run_fold()      — full training loop for one CV fold
  - run_cv()        — 10-fold cross-validation runner

The interface mirrors the node-classification train_eval.py from the
experiments/ folder but is adapted for batched graph-level classification.
"""

import os
import time
import json
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

GREEN = "\033[92m"
RED   = "\033[91m"
RESET = "\033[0m"

if 'cuda' in device.type:
    print(f"{GREEN}[train] Using GPU: {torch.cuda.get_device_name(0)}{RESET}")
else:
    print(f"{RED}[train] Using CPU{RESET}")


# ─────────────────────────────────────────────────────────────────────────────
# Single epoch
# ─────────────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer):
    """
    One pass over the training DataLoader.

    Returns:
        avg_loss : float   (cross-entropy)
        accuracy : float   (0–1)
    """
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        logits = model(batch)                                # [B, C]
        loss   = F.cross_entropy(logits, batch.y.view(-1))  # scalar
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * batch.num_graphs
        preds       = logits.argmax(dim=-1)
        correct    += (preds == batch.y.view(-1)).sum().item()
        total      += batch.num_graphs

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def evaluate(model, loader):
    """
    Evaluate model on a DataLoader (no gradient computation).

    Returns:
        avg_loss : float
        accuracy : float
    """
    model.eval()
    total_loss = 0.0
    correct    = 0
    total      = 0

    for batch in loader:
        batch  = batch.to(device)
        logits = model(batch)
        loss   = F.cross_entropy(logits, batch.y.view(-1))

        total_loss += loss.item() * batch.num_graphs
        preds       = logits.argmax(dim=-1)
        correct    += (preds == batch.y.view(-1)).sum().item()
        total      += batch.num_graphs

    return total_loss / total, correct / total


# ─────────────────────────────────────────────────────────────────────────────
# Full training loop for one fold
# ─────────────────────────────────────────────────────────────────────────────

def run_fold(
    model,
    train_loader,
    val_loader,
    test_loader,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 50,
    lr_schedule: bool = True,
    logger: SummaryWriter = None,
    fold_idx: int = 0,
    verbose: bool = True,
):
    """
    Train for one cross-validation fold.

    Args:
        model        : nn.Module (already on CPU; will be moved to device).
        train_loader : DataLoader for training graphs.
        val_loader   : DataLoader for validation graphs.
        test_loader  : DataLoader for test graphs.
        epochs       : Maximum number of epochs.
        lr           : Initial learning rate.
        weight_decay : L2 regularisation for the optimizer.
        patience     : Early-stopping patience (epochs without val improvement).
        lr_schedule  : If True, use ReduceLROnPlateau.
        logger       : Optional TensorBoard SummaryWriter.
        fold_idx     : Fold number (used for TensorBoard tag namespacing).
        verbose      : Print epoch progress.

    Returns:
        best_val_acc : float   (best validation accuracy seen during training)
        test_acc     : float   (test accuracy at best validation epoch)
        test_loss    : float   (test loss at best validation epoch)
    """
    model = model.to(device)
    model.reset_parameters()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-5
        )
        if lr_schedule else None
    )

    best_val_acc   = 0.0
    best_val_loss  = float('inf')
    test_acc_best  = 0.0
    test_loss_best = float('inf')
    no_improve     = 0

    tag = f"fold{fold_idx + 1}"

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()

        train_loss, train_acc = train_epoch(model, train_loader, optimizer)
        val_loss,   val_acc   = evaluate(model, val_loader)

        elapsed = time.perf_counter() - t0

        if scheduler is not None:
            scheduler.step(val_loss)

        # Track best model by validation loss
        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_val_acc  = val_acc
            # Evaluate on test set at this point
            test_loss_best, test_acc_best = evaluate(model, test_loader)
            no_improve = 0
        else:
            no_improve += 1

        # TensorBoard logging
        if logger is not None:
            logger.add_scalar(f'{tag}/train_loss', train_loss, epoch)
            logger.add_scalar(f'{tag}/train_acc',  train_acc,  epoch)
            logger.add_scalar(f'{tag}/val_loss',   val_loss,   epoch)
            logger.add_scalar(f'{tag}/val_acc',    val_acc,    epoch)

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(
                f"  Epoch {epoch:>3d}/{epochs} | "
                f"Train {train_acc:.4f} (loss {train_loss:.4f}) | "
                f"Val {val_acc:.4f} (loss {val_loss:.4f}) | "
                f"Best Val {best_val_acc:.4f} | "
                f"{elapsed:.2f}s"
            )

        # Early stopping
        if patience > 0 and no_improve >= patience:
            if verbose:
                print(f"  Early stopping at epoch {epoch} "
                      f"(no improvement for {patience} epochs).")
            break

    return best_val_acc, test_acc_best, test_loss_best


# ─────────────────────────────────────────────────────────────────────────────
# Cross-validation runner
# ─────────────────────────────────────────────────────────────────────────────

def run_cv(
    dataset,
    model_factory,          # callable(fold_idx) -> nn.Module
    folds: int = 10,
    batch_size: int = 32,
    epochs: int = 200,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 50,
    lr_schedule: bool = True,
    seed: int = 42,
    log_dir: str = None,
    results_file: str = None,
    verbose: bool = True,
):
    """
    Run k-fold cross-validation and report mean ± std accuracy.

    Args:
        dataset       : Graph-level dataset (TUDataset).
        model_factory : Callable that returns a fresh nn.Module for each fold.
        folds         : Number of CV folds.
        batch_size    : DataLoader batch size.
        epochs        : Max epochs per fold.
        lr            : Learning rate.
        weight_decay  : L2 regularisation.
        patience      : Early-stopping patience.
        lr_schedule   : Use ReduceLROnPlateau.
        seed          : Random seed for CV splits.
        log_dir       : Directory for TensorBoard logs (None → disabled).
        results_file  : JSON file to save per-fold results.
        verbose       : Print progress.

    Returns:
        results : dict with keys
            'test_accs', 'val_accs',
            'mean_test', 'std_test',
            'mean_val',  'std_val'
    """
    from graph_datasets import get_dataloaders  # local import

    val_accs  = []
    test_accs = []

    for fold_idx in range(folds):
        print(f"\n{'─' * 60}")
        print(f"  Fold {fold_idx + 1} / {folds}")
        print(f"{'─' * 60}")

        train_loader, val_loader, test_loader = get_dataloaders(
            dataset,
            fold_idx=fold_idx,
            folds=folds,
            batch_size=batch_size,
            seed=seed,
        )

        model = model_factory(fold_idx)

        # Optional TensorBoard logger
        writer = None
        if log_dir is not None:
            os.makedirs(log_dir, exist_ok=True)
            writer = SummaryWriter(log_dir=os.path.join(log_dir, f'fold{fold_idx + 1}'))

        best_val_acc, test_acc, _ = run_fold(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            epochs=epochs,
            lr=lr,
            weight_decay=weight_decay,
            patience=patience,
            lr_schedule=lr_schedule,
            logger=writer,
            fold_idx=fold_idx,
            verbose=verbose,
        )

        if writer is not None:
            writer.close()

        val_accs.append(best_val_acc)
        test_accs.append(test_acc)

        print(f"\n  Fold {fold_idx + 1} done — "
              f"Val: {best_val_acc * 100:.2f}%  "
              f"Test: {test_acc * 100:.2f}%")

    mean_val  = float(np.mean(val_accs))
    std_val   = float(np.std(val_accs))
    mean_test = float(np.mean(test_accs))
    std_test  = float(np.std(test_accs))

    print(f"\n{'=' * 60}")
    print(f"  Cross-validation results ({folds} folds)")
    print(f"{'=' * 60}")
    print(f"  Val  accuracy : {mean_val * 100:.2f} ± {std_val * 100:.2f} %")
    print(f"  Test accuracy : {mean_test * 100:.2f} ± {std_test * 100:.2f} %")
    print(f"{'=' * 60}\n")

    results = {
        'val_accs':  val_accs,
        'test_accs': test_accs,
        'mean_val':  mean_val,
        'std_val':   std_val,
        'mean_test': mean_test,
        'std_test':  std_test,
    }

    if results_file is not None:
        os.makedirs(os.path.dirname(results_file) or '.', exist_ok=True)
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to: {results_file}")

    return results
