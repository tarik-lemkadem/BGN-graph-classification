import os.path as osp
import numpy as np
import torch
import torch_geometric
import torch_geometric.transforms as T

from torch_geometric.transforms import RandomNodeSplit

from torch_geometric.datasets import Planetoid, Amazon, Coauthor, Reddit, WikiCS, PPI
from ogb.nodeproppred import PygNodePropPredDataset

import torch
import torch_geometric.data.data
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
    """
    name = name.lower()
    full_path = osp.join(root_dir, name)

    # Compose transforms
    final_transform = []
    if normalize_features:
        final_transform.append(T.NormalizeFeatures())
    if transform:
        final_transform.append(transform)
    final_transform = T.Compose(final_transform) if final_transform else None

    # Planetoid
    if name in ['cora', 'citeseer', 'pubmed']:
        if split == 'fixed':
            dataset =  get_planetoid_custom_split(name, random_seed=42)
        elif split.startswith('custom'):
            if split == 'custom-60-20-20':
                dataset = get_planetoid_dataset_custom(name, split='complete', split_ratios=(0.6, 0.2, 0.2))
            elif split == 'custom-50-25-25':
                dataset = get_planetoid_dataset_custom(name, split='complete', split_ratios=(0.5, 0.25, 0.25))
            elif split == 'custom-70-15-15':
                dataset = get_planetoid_dataset_custom(name, split='complete', split_ratios=(0.7, 0.15, 0.15))
            elif split == 'custom-80-10-10':
                dataset = get_planetoid_dataset_custom(name, split='complete', split_ratios=(0.8, 0.1, 0.1))
            elif split == 'custom-90-5-5':
                dataset = get_planetoid_dataset_custom(name, split='complete', split_ratios=(0.9, 0.05, 0.05))
            else:
                raise ValueError(f"Unsupported custom split: {split}")

        elif split == 'complete':
            dataset = Planetoid(full_path, name)
            dataset[0].train_mask.fill_(False)
            dataset[0].train_mask[:dataset[0].num_nodes - 1000] = 1
            dataset[0].val_mask.fill_(False)
            dataset[0].val_mask[dataset[0].num_nodes - 1000:dataset[0].num_nodes - 500] = 1
            dataset[0].test_mask.fill_(False)
            dataset[0].test_mask[dataset[0].num_nodes - 500:] = 1
        elif split == 'public':
            dataset = get_planetoid_dataset(name, transform=final_transform, split='public')
        elif split == 'geom-gcn':
            dataset = get_planetoid_dataset(name, transform=final_transform, split='geom-gcn')
        elif split == 'random':
            dataset = get_planetoid_dataset(name, transform=final_transform, split='random')
        else:
            dataset = Planetoid(full_path, name.capitalize(), transform=final_transform, split=split)
            if split == 'geom-gcn':
                data = dataset[0]
                # Geom-GCN uses a different split
                data.train_mask = data.train_mask[:, 0].bool()
                data.val_mask = data.val_mask[:, 0].bool()
                data.test_mask = data.test_mask[:, 0].bool()

                dataset.data = data
            if split in ('random', 'public'):
                data = dataset[0]
                transform = RandomNodeSplit(num_train_per_class=20,  # 20 nodes per class for training
                                            num_val=500,  # 500 nodes for validation
                                            num_test=1000,
                                            split='train_rest')  # 1000 nodes for testing
                data = transform(data)
                dataset.data = data
                # transform = RandomNodeSplit(split='train_rest', num_val=0.1, num_test=0.2)
                # dataset.transform = transform
                # dataset = transform(dataset)


    # Amazon
    elif name in ['photo', 'computers']:
        dataset = Amazon(full_path, name=name.capitalize(), transform=final_transform)

    # Coauthor
    elif name in ['cs', 'physics']:
        dataset = Coauthor(full_path, name=name.upper(), transform=final_transform)

    # Reddit
    elif name == 'reddit':
        dataset = Reddit(full_path, transform=final_transform)

    # WikiCS
    elif name == 'wikics':
        dataset = WikiCS(full_path, transform=final_transform)

    elif name == 'ppi':
        # Load PPI dataset with train, val, test splits
        dataset = {
            'train': PPI(full_path, split='train', transform=final_transform),
            'val': PPI(full_path, split='val', transform=final_transform),
            'test': PPI(full_path, split='test', transform=final_transform)
        }


    # OGB Node Property Prediction datasets
    elif name.startswith('ogbn-'):
        import torch
        import builtins
        import pickle

        # 1. Patch torch.load to force weights_only=False temporarily
        original_torch_load = torch.load

        def patched_torch_load(*args, **kwargs):
            kwargs['weights_only'] = False
            return original_torch_load(*args, **kwargs)

        torch.load = patched_torch_load  # 🩹 override globally for OGB loading

        # 2. Patch pickle to allow PyG classes like DataEdgeAttr
        try:
            from torch_geometric.data.data import DataEdgeAttr
            torch.serialization.add_safe_globals([DataEdgeAttr])
        except Exception as e:
            print("Warning: DataEdgeAttr not registered:", e)

        try:
            dataset = PygNodePropPredDataset(name=name, root=full_path, transform=final_transform)
        finally:
            torch.load = original_torch_load  # ✅ Always restore torch.load

        # 3. Build train/val/test masks manually
        split_idx = dataset.get_idx_split()
        data = dataset[0]
        data.y = data.y.view(-1)  # flatten in case shape is (N,1)
        data.train_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.train_mask[split_idx["train"]] = True
        data.val_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.val_mask[split_idx["valid"]] = True
        data.test_mask = torch.zeros(data.num_nodes, dtype=torch.bool)
        data.test_mask[split_idx["test"]] = True



    else:
        raise ValueError(f"Dataset '{name}' is not supported.")

    # Common return for standard datasets
    print_dataset_split_info(dataset, name)
    return dataset #, dataset[0]


def get_planetoid_dataset_custom(name, normalize_features=False, transform=None, split="public", split_ratios=(0.8, 0.1, 0.1)):
    path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data', name)
    if split == 'complete':
        dataset = Planetoid(path, name)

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
        # test_size will be the remaining nodes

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
        dataset = Planetoid(path, name, split=split)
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
        dataset = Planetoid(path, name)
        dataset[0].train_mask.fill_(False)
        dataset[0].train_mask[:dataset[0].num_nodes - 1000] = 1
        dataset[0].val_mask.fill_(False)
        dataset[0].val_mask[dataset[0].num_nodes - 1000:dataset[0].num_nodes - 500] = 1
        dataset[0].test_mask.fill_(False)
        dataset[0].test_mask[dataset[0].num_nodes - 500:] = 1
    else:
        dataset = Planetoid(path, name, split=split)
    if transform is not None and normalize_features:
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform
    return dataset




# Example usage with your function
def get_planetoid_dataset_with_info(name, normalize_features=False, transform=None, split="public", print_info=True):
    """
    Extended version of your function that optionally prints split information.
    """
    import os.path as osp
    from torch_geometric.datasets import Planetoid
    import torch_geometric.transforms as T

    path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data', name)

    if split == 'complete':
        dataset = Planetoid(path, name)
        dataset[0].train_mask.fill_(False)
        dataset[0].train_mask[:dataset[0].num_nodes - 1000] = 1
        dataset[0].val_mask.fill_(False)
        dataset[0].val_mask[dataset[0].num_nodes - 1000:dataset[0].num_nodes - 500] = 1
        dataset[0].test_mask.fill_(False)
        dataset[0].test_mask[dataset[0].num_nodes - 500:] = 1
    else:
        dataset = Planetoid(path, name, split=split)

    if transform is not None and normalize_features:
        dataset.transform = T.Compose([T.NormalizeFeatures(), transform])
    elif normalize_features:
        dataset.transform = T.NormalizeFeatures()
    elif transform is not None:
        dataset.transform = transform

    if print_info:
        split_type = "Complete" if split == 'complete' else split.capitalize()
        print_dataset_split_info(dataset, f"{name} ({split_type} split)")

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

    for class_id in range(data.num_classes):
        class_mask = (labels == class_id)
        train_count = (data.train_mask & class_mask).sum().item()
        val_count = (data.val_mask & class_mask).sum().item()
        test_count = (data.test_mask & class_mask).sum().item()
        total_count = class_mask.sum().item()

        print(f"{class_id:<8} {train_count:<8} {val_count:<8} {test_count:<8} {total_count:<8}")


def get_planetoid_custom_split(dataset_name, normalize_features=False, transform=None,
                               train_ratio=0.48, val_ratio=0.32, test_ratio=0.20,
                               random_seed=42):
    """
    Get Planetoid dataset (Cora, CiteSeer, or PubMed) with custom split ratios.

    Args:
        dataset_name: Name of the dataset ('Cora', 'CiteSeer', or 'PubMed')
        normalize_features: Whether to normalize node features
        transform: Additional transforms to apply
        train_ratio: Proportion of nodes for training (default: 0.48)
        val_ratio: Proportion of nodes for validation (default: 0.32)
        test_ratio: Proportion of nodes for testing (default: 0.20)
        random_seed: Random seed for reproducible splits

    Returns:
        dataset: Planetoid dataset with custom split masks
    """
    # Validate dataset name
    valid_datasets = ['cora', 'citeseer', 'pubmed']
    if dataset_name not in valid_datasets:
        raise ValueError(f"Dataset must be one of {valid_datasets}, got {dataset_name}")

    # Load the dataset
    path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data', dataset_name)
    dataset = Planetoid(path, dataset_name)

    # Set random seed for reproducibility
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    data = dataset[0]
    num_nodes = data.num_nodes

    # Calculate exact number of nodes for each split
    train_size = int(num_nodes * train_ratio)
    val_size = int(num_nodes * val_ratio)
    test_size = num_nodes - train_size - val_size  # Remaining nodes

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
    Get Planetoid dataset (Cora, CiteSeer, or PubMed) with stratified split (maintains class distribution).

    Args:
        dataset_name: Name of the dataset ('Cora', 'CiteSeer', or 'PubMed')
        normalize_features: Whether to normalize node features
        transform: Additional transforms to apply
        train_ratio: Proportion of nodes for training (default: 0.48)
        val_ratio: Proportion of nodes for validation (default: 0.32)
        test_ratio: Proportion of nodes for testing (default: 0.20)
        random_seed: Random seed for reproducible splits

    Returns:
        dataset: Planetoid dataset with stratified split masks
    """
    from sklearn.model_selection import train_test_split

    # Validate dataset name
    valid_datasets = ['cora', 'citeSeer', 'pubmed']
    if dataset_name not in valid_datasets:
        raise ValueError(f"Dataset must be one of {valid_datasets}, got {dataset_name}")

    # Load the dataset
    path = osp.join(osp.dirname(osp.realpath(__file__)), '..', 'data', dataset_name)
    dataset = Planetoid(path, dataset_name)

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

    for class_id in range(data.num_classes):
        class_mask = (labels == class_id)
        train_count = (data.train_mask & class_mask).sum().item()
        val_count = (data.val_mask & class_mask).sum().item()
        test_count = (data.test_mask & class_mask).sum().item()
        total_count = class_mask.sum().item()

        print(f"{class_id:<8} {train_count:<8} {val_count:<8} {test_count:<8} {total_count:<8}")



# Convenience function matching your original signature
def get_planetoid_dataset_custom_split(name, normalize_features=False, transform=None,
                                       train_ratio=0.48, val_ratio=0.32, test_ratio=0.20,
                                       stratified=False, random_seed=42):
    """
    Get Planetoid dataset with custom split ratios.
    Supports Cora, CiteSeer, and PubMed datasets.

    Args:
        name: Dataset name ('Cora', 'CiteSeer', or 'PubMed')
        normalize_features: Whether to normalize node features
        transform: Additional transforms to apply
        train_ratio: Proportion of nodes for training (default: 0.48)
        val_ratio: Proportion of nodes for validation (default: 0.32)
        test_ratio: Proportion of nodes for testing (default: 0.20)
        stratified: Whether to use stratified split (maintains class distribution)
        random_seed: Random seed for reproducible splits

    Returns:
        dataset: Planetoid dataset with custom split masks
    """
    # Validate ratios
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}")

    if stratified:
        return get_planetoid_stratified_split(
            name,
            normalize_features=normalize_features,
            transform=transform,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed
        )
    else:
        return get_planetoid_custom_split(
            name,
            normalize_features=normalize_features,
            transform=transform,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            test_ratio=test_ratio,
            random_seed=random_seed
        )


# Convenience functions for each dataset
def get_cora_custom_split(**kwargs):
    """Get Cora dataset with custom split ratios."""
    return get_planetoid_custom_split('Cora', **kwargs)


def get_citeseer_custom_split(**kwargs):
    """Get CiteSeer dataset with custom split ratios."""
    return get_planetoid_custom_split('CiteSeer', **kwargs)


def get_pubmed_custom_split(**kwargs):
    """Get PubMed dataset with custom split ratios."""
    return get_planetoid_custom_split('PubMed', **kwargs)


# You'll also need the print_dataset_split_info function from the previous artifact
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
    print(f"\nSplit Information:")
    print(f"{'Split':<12} {'Count':<8} {'Percentage':<12}")
    print(f"{'-' * 32}")
    print(f"{'Training':<12} {train_count:<8} {train_pct:<12.2f}%")
    print(f"{'Validation':<12} {val_count:<8} {val_pct:<12.2f}%")
    print(f"{'Test':<12} {test_count:<8} {test_pct:<12.2f}%")
    print(f"{'=' * 50}\n")

if __name__ == '__main__':
    lst_names = ['Cora', 'CiteSeer', 'PubMed']
    for name in lst_names:
        dataset = get_planetoid_dataset(name)
        print(f"dataset: {name}")
        print(f"num_nodes: {dataset[0]['x'].shape[0]}")
        print(f"num_edges: {dataset[0]['edge_index'].shape[1]}")
        print(f"num_classes: {dataset.num_classes}")
        print(f"num_features: {dataset.num_node_features}")