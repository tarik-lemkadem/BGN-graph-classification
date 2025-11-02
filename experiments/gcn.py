import argparse
import numpy as np
import time

from datasets import get_dataset
from train_eval import run
from rbm import get_model

if __name__ == '__main__':



    print("=" * 60)
    print("Starting experiment")
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--split', type=str, default='public')
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=0.0005)
    parser.add_argument('--early_stopping', type=int, default=0)
    parser.add_argument('--hidden', type=int, default=16)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--normalize_features', type=bool, default=True)
    parser.add_argument('--logger', type=str, default=None)
    parser.add_argument('--optimizer', type=str, default='Adam')
    parser.add_argument('--preconditioner', type=str, default=None)
    parser.add_argument('--momentum', type=float, default=0.9)
    parser.add_argument('--eps', type=float, default=0.01)
    parser.add_argument('--update_freq', type=int, default=50)
    parser.add_argument('--gamma', type=float, default=None)
    parser.add_argument('--alpha', type=float, default=None)
    parser.add_argument('--hyperparam', type=str, default=None)
    parser.add_argument('--model', type=str, default='RBMNet', choices=['RBMNet', 'RBMConvNet', 'HybridRBMNet'])
    parser.add_argument('--k', type=int, default=1)
    parser.add_argument('--residual', type=float, default=None)
    parser.add_argument('--loss', type=str, default='cross_entropy')
    parser.add_argument('--loss_type', type=str, default='cd')
    parser.add_argument('--lambda_rbm', type=float, default=0.1)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--forward_sampling', type=str, default='gumbel_softmax')
    parser.add_argument('--backward_sampling', type=str, default='sigmoid')

    args = parser.parse_args()


    def generate_logger():
        return f"{args.logger}_{args.model if args.model is not None else 'default'}_{args.dataset}_split-{args.split}_k-{args.k}_residual-{args.residual}_alpha-{args.alpha}"



    print(f"   Dataset: {args.dataset}")
    print(f"   Model: {args.model}")
    print(f"   Split: {args.split}")
    print("=" * 60)

    # Load dataset with timing
    print("\nLoading dataset...", end='', flush=True)
    start_time = time.time()
    dataset = get_dataset(name=args.dataset,
                          normalize_features=args.normalize_features,
                          split=args.split)
    load_time = time.time() - start_time
    print(f" Done ({load_time:.2f}s)")

    # Print dataset info
    print(f"   Nodes: {dataset[0].x.shape[0]}")
    print(f"   Features: {dataset.num_features}")
    print(f"   Classes: {dataset.num_classes}")
    print(f"   Edges: {dataset[0].edge_index.shape[1]}")

    # Load model with timing
    print(f"\nInitializing model...", end='', flush=True)
    start_time = time.time()
    model = get_model(args.model,
                      dataset,
                      k=args.k,
                      alpha=args.alpha,
                      residual=args.residual,
                      num_layers=args.num_layers,
                      forward_sampling=args.forward_sampling,
                      backward_sampling=args.backward_sampling) if args.model is not None else Net(dataset)
    init_time = time.time() - start_time
    print(f" Done ({init_time:.2f}s)")

    # Print model info
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Total parameters: {total_params:,}")
    print(f"   Trainable parameters: {trainable_params:,}")

    # Create log dictionary
    print("\nPreparing experiment configuration...", end='', flush=True)
    start_time = time.time()
    log_dict = {
        'model': args.model,
        'dataset': args.dataset,
        'split': args.split,
        'optimizer': args.optimizer,
        'epochs': args.epochs,
        'runs': args.runs,
        'lr': args.lr,
        'k': args.k,
        'residual': args.residual,
        'forward_sampling': args.forward_sampling,
        'backward_sampling': args.backward_sampling,
        'num_layers': args.num_layers,
        'lambda_rbm': args.lambda_rbm,
        'loss_type': args.loss_type,
        'md_file': 'benchmark_results.md',
        'csv_file': 'benchmark_results.csv'
    }

    # Create kwargs for run function
    kwargs = {
        'dataset': dataset,
        'model': model,
        'split': args.split,
        'str_optimizer': args.optimizer,
        'str_preconditioner': args.preconditioner,
        'runs': args.runs,
        'epochs': args.epochs,
        'lr': args.lr,
        'loss': args.loss,
        'loss_type': args.loss_type,
        'lambda_rbm': args.lambda_rbm,
        'weight_decay': args.weight_decay,
        'early_stopping': args.early_stopping,
        'logger': generate_logger(),
        'momentum': args.momentum,
        'eps': args.eps,
        'update_freq': args.update_freq,
        'gamma': args.gamma,
        'alpha': args.alpha,
        'log_dict': log_dict,
        'hyperparam': args.hyperparam
    }
    config_time = time.time() - start_time
    print(f" Done ({config_time:.2f}s)")

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60 + "\n")

    # Track total experiment time
    experiment_start = time.time()

    # Run experiments
    if args.hyperparam == 'eps':
        param_values = np.logspace(-3, 0, 10, endpoint=True)
        print(f"Hyperparameter search: {args.hyperparam} ({len(param_values)} values)")
        for i, param in enumerate(param_values, 1):
            step_start = time.time()
            print(f"\n[{i}/{len(param_values)}] {args.hyperparam}: {param:.6f}")
            kwargs[args.hyperparam] = param
            run(**kwargs)
            step_time = time.time() - step_start
            print(f"Step {i} completed in {step_time:.2f}s")

    elif args.hyperparam == 'update_freq':
        param_values = [4, 8, 16, 32, 64, 128]
        print(f"Hyperparameter search: {args.hyperparam} ({len(param_values)} values)")
        for i, param in enumerate(param_values, 1):
            step_start = time.time()
            print(f"\n[{i}/{len(param_values)}] {args.hyperparam}: {param}")
            kwargs[args.hyperparam] = param
            run(**kwargs)
            step_time = time.time() - step_start
            print(f"Step {i} completed in {step_time:.2f}s")

    elif args.hyperparam == 'gamma':
        param_values = np.linspace(1., 10., 10, endpoint=True)
        print(f"Hyperparameter search: {args.hyperparam} ({len(param_values)} values)")
        for i, param in enumerate(param_values, 1):
            step_start = time.time()
            print(f"\n[{i}/{len(param_values)}] {args.hyperparam}: {param:.2f}")
            kwargs[args.hyperparam] = param
            run(**kwargs)
            step_time = time.time() - step_start
            print(f"Step {i} completed in {step_time:.2f}s")
    else:
        run(**kwargs)

    total_experiment_time = time.time() - experiment_start

    print("\n" + "=" * 60)
    print("Experiment completed!")
    print(f"Total experiment time: {total_experiment_time:.2f}s")
    print("=" * 60)