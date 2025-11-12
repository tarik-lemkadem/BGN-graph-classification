import os.path as osp
import numpy as np

import torch
import torch_geometric.transforms as T
from torch_geometric.transforms import RandomNodeSplit
from torch_geometric.datasets import Planetoid, Amazon, Coauthor, Reddit, WikiCS, PPI
from ogb.nodeproppred import PygNodePropPredDataset
import torch_geometric.data.storage
from torch_geometric.data.data import DataTensorAttr

torch.serialization.add_safe_globals([DataTensorAttr])
torch.serialization.safe_globals([torch_geometric.data.data.DataEdgeAttr])


def get_dataset(name, root_dir='../data', normalize_features=True, transform=None, split='public'):
    """
    Load a node classification dataset with optional transforms and split handling.

    Supported:
    - Planetoid: Cora, Citeseer, Pubmed
    - Amazon: Photo, Computers
    - Coauthor: CS, Physics
    - WikiCS
    - Reddit
    - OGBN: ogbn-arxiv, ogbn-products, etc.

    Note: PPI is a graph-level classification dataset and returns a dict structure.
    """
    name_lower = name.lower()
    full_path = osp.join(root_dir, name_lower)

    # Compose transforms
    final_transform = []
    if normalize_features:
        final_transform.append(T.NormalizeFeatures())
    if transform:
        final_transform.append(transform)
    final_transform = T.Compose(final_transform) if final_transform else None

    # Compose transforms
    final_transform = []
    if normalize_features:
        final_transform.append(T.NormalizeFeatures())
    if transform:
        final_transform.append(transform)
    final_transform = T.Compose(final_transform) if final_transform else None

    # Planetoid datasets
    if name_lower in ['cora', 'citeseer', 'pubmed']:
        if split == 'fixed':
            dataset = get_planetoid_custom_split(name_lower, random_seed=42)
        elif split.startswith('custom'):
            if split == 'custom-60-20-20':
                dataset = get_planetoid_dataset_custom(name_lower, split='complete', split_ratios=(0.6, 0.2, 0.2))
            elif split == 'custom-50-25-25':
                dataset = get_planetoid_dataset_custom(name_lower, split='complete', split_ratios=(0.5, 0.25, 0.25))
            elif split == 'custom-70-15-15':
                dataset = get_planetoid_dataset_custom(name_lower, split='complete', split_ratios=(0.7, 0.15, 0.15))
            elif split == 'custom-80-10-10':
                dataset = get_planetoid_dataset_custom(name_lower, split='complete', split_ratios=(0.8, 0.1, 0.1))
            elif split == 'custom-90-5-5':
                dataset = get_planetoid_dataset_custom(name_lower, split='complete', split_ratios=(0.9, 0.05, 0.05))
            else:
                raise ValueError(f"Unsupported custom split: {split}")
        elif split == 'complete':
            dataset = Planetoid(full_path, name_lower.capitalize())
            dataset[0].train_mask.fill_(False)
            dataset[0].train_mask[:dataset[0].num_nodes - 1000] = 1
            dataset[0].val_mask.fill_(False)
            dataset[0].val_mask[dataset[0].num_nodes - 1000:dataset[0].num_nodes - 500] = 1
            dataset[0].test_mask.fill_(False)
            dataset[0].test_mask[dataset[0].num_nodes - 500:] = 1
        elif split == 'public':
            dataset = get_planetoid_dataset(name_lower, transform=final_transform, split='public')
        elif split == 'geom-gcn':
            dataset = Planetoid(full_path, name_lower.capitalize(), transform=final_transform, split='geom-gcn')
            data = dataset[0]
            # Geom-GCN uses a different split with multiple masks
            if len(data.train_mask.shape) > 1:
                data.train_mask = data.train_mask[:, 0].bool()
                data.val_mask = data.val_mask[:, 0].bool()
                data.test_mask = data.test_mask[:, 0].bool()
                dataset.data = data
        elif split == 'random':
            dataset = Planetoid(full_path, name_lower.capitalize(), transform=final_transform, split='public')
            data = dataset[0]
            transform_split = RandomNodeSplit(num_train_per_class=20, num_val=500, num_test=1000, split='train_rest')
            data = transform_split(data)
            dataset.data = data
        else:
            dataset = Planetoid(full_path, name_lower.capitalize(), transform=final_transform, split=split)

    # Amazon datasets
    elif name_lower in ['photo', 'computers']:
        dataset = Amazon(full_path, name=name_lower.capitalize(), transform=final_transform)
        # Add train/val/test masks if not present
        data = dataset[0]
        if not hasattr(data, 'train_mask') or data.train_mask is None:
            transform_split = RandomNodeSplit(split='train_rest', num_val=0.1, num_test=0.2)
            data = transform_split(data)
            dataset.data = data

    # Coauthor datasets
    elif name_lower in ['cs', 'physics']:
        dataset = Coauthor(full_path, name=name_lower.upper(), transform=final_transform)
        # Add train/val/test masks if not present
        data = dataset[0]
        if not hasattr(data, 'train_mask') or data.train_mask is None:
            transform_split = RandomNodeSplit(split='train_rest', num_val=0.1, num_test=0.2)
            data = transform_split(data)
            dataset.data = data

    # Reddit dataset
    elif name_lower == 'reddit':
        dataset = Reddit(full_path, transform=final_transform)
        # Reddit already has train/val/test masks

    # WikiCS dataset
    elif name_lower == 'wikics':
        dataset = WikiCS(full_path, transform=final_transform)
        # WikiCS has multiple train masks, use the first one
        data = dataset[0]
        if len(data.train_mask.shape) > 1:
            data.train_mask = data.train_mask[:, 0].bool()
            dataset.data = data

    # PPI dataset
    elif name_lower == 'ppi':
        # PPI is a graph-level dataset, return the split datasets directly
        print("\n" + "=" * 60)
        print("WARNING: PPI is a graph-level classification dataset!")
        print("It returns a dict with 'train', 'val', 'test' splits.")
        print("Each split contains multiple graphs (not a single graph with node masks).")
        print("This dataset is NOT compatible with node-level GNN training code.")
        print("=" * 60 + "\n")

        dataset = {
            'train': PPI(full_path, split='train', transform=final_transform),
            'val': PPI(full_path, split='val', transform=final_transform),
            'test': PPI(full_path, split='test', transform=final_transform)
        }

        print(f"\n{'=' * 50}")
        print(f"Dataset: {name.upper()} (Graph-level classification)")
        print(f"{'=' * 50}")
        print(f"Train graphs: {len(dataset['train'])}")
        print(f"Val graphs: {len(dataset['val'])}")
        print(f"Test graphs: {len(dataset['test'])}")
        print(f"Number of features: {dataset['train'].num_features}")
        print(f"Number of classes: {dataset['train'].num_classes}")
        print(f"Note: PPI is a multi-graph dataset. Use dataset['train'], dataset['val'], dataset['test']")
        print(f"{'=' * 50}\n")
        return dataset

    # OGB Node Property Prediction datasets
    elif name_lower.startswith('ogbn-'):
        import os
        import shutil

        # Patch torch.load to force weights_only=False temporarily
        original_torch_load = torch.load

        def patched_torch_load(*args, **kwargs):
            kwargs['weights_only'] = False
            return original_torch_load(*args, **kwargs)

        torch.load = patched_torch_load

        # Patch pickle to allow PyG classes like DataEdgeAttr
        try:
            from torch_geometric.data.data import DataEdgeAttr
            torch.serialization.add_safe_globals([DataEdgeAttr])
        except Exception as e:
            print("Warning: DataEdgeAttr not registered:", e)

        try:
            dataset = PygNodePropPredDataset(name=name_lower, root=full_path, transform=final_transform)
        except Exception as e:
            if "BadZipFile" in str(e) or "not a zip file" in str(e):
                print(f"\n{'=' * 60}")
                print("ERROR: Corrupted download detected!")
                print(f"{'=' * 60}")
                print(f"The dataset file for {name_lower} is corrupted.")
                print(f"\nTo fix this, please delete the corrupted files and re-run:")
                print(f"  rm -rf {full_path}")
                print(f"\nOr manually delete the directory: {full_path}")
                print(f"{'=' * 60}\n")

                # Try to clean up automatically
                try:
                    if os.path.exists(full_path):
                        print(f"Attempting to remove corrupted files...")
                        shutil.rmtree(full_path)
                        print(f"Removed: {full_path}")
                        print(f"\nPlease re-run your script to download the dataset again.")
                except Exception as cleanup_error:
                    print(f"Could not automatically clean up: {cleanup_error}")
                    print(f"Please manually delete: {full_path}")
                raise
            else:
                raise
        finally:
            torch.load = original_torch_load

        # Build train/val/test masks manually
        split_idx = dataset.get_idx_split()
        data = dataset[0]
        data.y = data.y.view(-1)  # flatten in case shape is (N,1)

        # Create masks as tensors
        train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        train_mask[split_idx["train"]] = True
        val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        val_mask[split_idx["valid"]] = True
        test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        test_mask[split_idx["test"]] = True

        # Assign masks to data object
        data.train_mask = train_mask
        data.val_mask = val_mask
        data.test_mask = test_mask

        # Update the dataset's data
        dataset.data.train_mask = train_mask
        dataset.data.val_mask = val_mask
        dataset.data.test_mask = test_mask

    else:
        raise ValueError(f"Dataset '{name}' is not supported.")

    # Print dataset info for standard datasets
    print_dataset_split_info(dataset, name)
    return dataset


def get_planetoid_dataset_custom(name, normalize_features=False, transform=None, split="public",
                                 split_ratios=(0.8, 0.1, 0.1)):
    path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data', name)
    if split == 'complete':
        dataset = Planetoid(path, name.capitalize())

        # Validate split ratios
        train_ratio, val_ratio, test_ratio = split_ratios
        if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
            raise ValueError(f"Split ratios must sum to 1.0, got {sum(split_ratios)}")

        num_nodes = dataset[0].num_nodes

        # Create random permutation of node indices
        indices = np.random.permutation(num_nodes)

        # Calculate split sizes
        train_size = int(train_ratio * num_nodes)
        val_size = int(val_ratio * num_nodes)

        # Get indices for each split
        train_indices = indices[:train_size]
        val_indices = indices[train_size:train_size + val_size]
        test_indices = indices[train_size + val_size:]

        # Reset all masks
        dataset[0].train_mask.fill_(False)
        dataset[0].val_mask.fill_(False)
        dataset[0].test_mask.fill_(False)

        # Set masks based on random indices
        dataset[0].train_mask[train_indices] = True
        dataset[0].val_mask[val_indices] = True
        dataset[0].test_mask[test_indices] = True

    else:
        dataset = Planetoid(path, name.capitalize(), split=split)

    if transform is not None and normalize_features:
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform
    return dataset


def get_planetoid_dataset(name, normalize_features=False, transform=None, split="public"):
    path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data', name)
    if split == 'complete':
        dataset = Planetoid(path, name.capitalize())
        dataset[0].train_mask.fill_(False)
        dataset[0].train_mask[:dataset[0].num_nodes - 1000] = 1
        dataset[0].val_mask.fill_(False)
        dataset[0].val_mask[dataset[0].num_nodes - 1000:dataset[0].num_nodes - 500] = 1
        dataset[0].test_mask.fill_(False)
        dataset[0].test_mask[dataset[0].num_nodes - 500:] = 1
    else:
        dataset = Planetoid(path, name.capitalize(), split=split)

    if transform is not None and normalize_features:
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform
    return dataset


def get_planetoid_custom_split(dataset_name, normalize_features=False, transform=None,
                               train_ratio=0.48, val_ratio=0.32, test_ratio=0.20,
                               random_seed=42):
    """
    Get Planetoid dataset (Cora, CiteSeer, or PubMed) with custom split ratios.
    """
    valid_datasets = ['cora', 'citeseer', 'pubmed']
    if dataset_name.lower() not in valid_datasets:
        raise ValueError(f"Dataset must be one of {valid_datasets}, got {dataset_name}")

    path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data', dataset_name)
    dataset = Planetoid(path, dataset_name.capitalize())

    # Set random seed for reproducibility
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    data = dataset[0]
    num_nodes = data.num_nodes

    # Calculate exact number of nodes for each split
    train_size = int(num_nodes * train_ratio)
    val_size = int(num_nodes * val_ratio)
    test_size = num_nodes - train_size - val_size

    # Create random permutation of node indices
    indices = torch.randperm(num_nodes)

    # Split indices
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size + val_size]
    test_indices = indices[train_size + val_size:]

    # Reset all masks
    data.train_mask.fill_(False)
    data.val_mask.fill_(False)
    data.test_mask.fill_(False)

    # Set new masks
    data.train_mask[train_indices] = True
    data.val_mask[val_indices] = True
    data.test_mask[test_indices] = True

    # Apply transforms
    if transform is not None and normalize_features:
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform

    return dataset


def get_planetoid_stratified_split(dataset_name, normalize_features=False, transform=None,
                                   train_ratio=0.48, val_ratio=0.32, test_ratio=0.20,
                                   random_seed=42):
    """
    Get Planetoid dataset with stratified split (maintains class distribution).
    """
    from sklearn.model_selection import train_test_split

    valid_datasets = ['cora', 'citeseer', 'pubmed']
    if dataset_name.lower() not in valid_datasets:
        raise ValueError(f"Dataset must be one of {valid_datasets}, got {dataset_name}")

    path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data', dataset_name)
    dataset = Planetoid(path, dataset_name.capitalize())

    data = dataset[0]
    num_nodes = data.num_nodes

    # Get node indices and labels
    node_indices = torch.arange(num_nodes)
    labels = data.y.numpy()

    # First split: separate train from (val + test)
    train_indices, temp_indices, _, temp_labels = train_test_split(
        node_indices, labels,
        test_size=1 - train_ratio,
        random_state=random_seed,
        stratify=labels
    )

    # Second split: separate val from test
    val_ratio_adjusted = val_ratio / (val_ratio + test_ratio)
    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=1 - val_ratio_adjusted,
        random_state=random_seed,
        stratify=temp_labels
    )

    # Reset all masks
    data.train_mask.fill_(False)
    data.val_mask.fill_(False)
    data.test_mask.fill_(False)

    # Set new masks
    data.train_mask[train_indices] = True
    data.val_mask[val_indices] = True
    data.test_mask[test_indices] = True

    # Apply transforms
    if transform is not None and normalize_features:
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform

    return dataset


def print_class_distribution(dataset, dataset_name="Dataset"):
    """
    Print the class distribution for each split.
    """
    data = dataset[0]
    labels = data.y

    print(f"\nClass Distribution for {dataset_name}:")
    print(f"{'Class':<8} {'Train':<8} {'Val':<8} {'Test':<8} {'Total':<8}")
    print("-" * 48)

    num_classes = labels.max().item() + 1
    for class_id in range(num_classes):
        class_mask = (labels == class_id)
        train_count = (data.train_mask & class_mask).sum().item()
        val_count = (data.val_mask & class_mask).sum().item()
        test_count = (data.test_mask & class_mask).sum().item()
        total_count = class_mask.sum().item()

        print(f"{class_id:<8} {train_count:<8} {val_count:<8} {test_count:<8} {total_count:<8}")


def print_dataset_split_info(dataset, dataset_name="Dataset"):
    """Print detailed information about dataset splits including counts and percentages."""
    data = dataset[0]
    total_nodes = data.num_nodes

    train_count = data.train_mask.sum().item()
    val_count = data.val_mask.sum().item()
    test_count = data.test_mask.sum().item()

    train_pct = (train_count / total_nodes) * 100
    val_pct = (val_count / total_nodes) * 100
    test_pct = (test_count / total_nodes) * 100

    print(f"\n{'=' * 50}")
    print(f"Dataset: {dataset_name}")
    print(f"{'=' * 50}")
    print(f"Total nodes: {total_nodes:,}")
    print(f"Number of features: {data.num_features if hasattr(data, 'num_features') else data.x.shape[1]}")
    print(f"Number of edges: {data.edge_index.shape[1]:,}")
    if hasattr(dataset, 'num_classes'):
        print(f"Number of classes: {dataset.num_classes}")
    elif hasattr(data, 'y'):
        print(f"Number of classes: {data.y.max().item() + 1}")
    print(f"\nSplit Information:")
    print(f"{'Split':<12} {'Count':<8} {'Percentage':<12}")
    print(f"{'-' * 32}")
    print(f"{'Training':<12} {train_count:<8} {train_pct:<12.2f}%")
    print(f"{'Validation':<12} {val_count:<8} {val_pct:<12.2f}%")
    print(f"{'Test':<12} {test_count:<8} {test_pct:<12.2f}%")
    print(f"{'=' * 50}\n")


if __name__ == '__main__':
    # Test Planetoid datasets
    planetoid_names = ['Cora', 'CiteSeer', 'PubMed']
    for name in planetoid_names:
        print(f"\n{'#' * 60}")
        print(f"Testing {name}")
        print(f"{'#' * 60}")
        dataset = get_dataset(name, split='public')

    # Test Amazon datasets
    amazon_names = ['Photo', 'Computers']
    for name in amazon_names:
        print(f"\n{'#' * 60}")
        print(f"Testing {name}")
        print(f"{'#' * 60}")
        dataset = get_dataset(name)

    # Test Coauthor datasets
    coauthor_names = ['CS', 'Physics']
    for name in coauthor_names:
        print(f"\n{'#' * 60}")
        print(f"Testing {name}")
        print(f"{'#' * 60}")
        dataset = get_dataset(name)

    # Test WikiCS
    print(f"\n{'#' * 60}")
    print(f"Testing WikiCS")
    print(f"{'#' * 60}")
    dataset = get_dataset('WikiCS')

    # Test Reddit
    print(f"\n{'#' * 60}")
    print(f"Testing Reddit")
    print(f"{'#' * 60}")
    dataset = get_dataset('Reddit')