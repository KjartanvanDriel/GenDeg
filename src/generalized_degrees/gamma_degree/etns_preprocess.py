import numpy as np
import torch
from torch.utils.data import TensorDataset


def prepare_data(
    n_alpha_beta, tau, num_classes, dataset="tgbl-flight", use_date_in_context=False
):
    """
    Prepare data for training by extracting features and creating context.

    Args:
        n_alpha_beta (torch.Tensor): Input data tensor
        tau (int): Time window size
        num_classes (int): Number of classes

    Returns:
        tuple: (X, context) where X is the feature tensor and context is the context tensor
    """

    time_dim = int(use_date_in_context)

    node_class = n_alpha_beta[:, time_dim]
    node_class_one_hot = torch.nn.functional.one_hot(
        node_class.long(), num_classes=num_classes
    )

    n_in = n_alpha_beta[
        :, time_dim + 1 : (2**tau - 1) * num_classes + time_dim + 1
    ].clone()
    n_out = n_alpha_beta[:, (2**tau - 1) * num_classes + time_dim + 1 :].clone()

    n_in_context = n_in[:, : (2 ** (tau - 1) - 1) * num_classes].clone()
    n_out_context = n_out[:, : (2 ** (tau - 1) - 1) * num_classes].clone()

    # if the n_in_context and n_out_context are all 0, we set we set an indicator to 1
    # nonzero_context = (n_in_context.sum(dim=1) > 0) | (n_out_context.sum(dim=1) > 0)

    n_in_X = n_in[:, (2 ** (tau - 1) - 1) * num_classes :].clone()
    n_out_X = n_out[:, (2 ** (tau - 1) - 1) * num_classes :].clone()

    context = torch.concat(
        [
            (
                n_alpha_beta[:, :time_dim].clone()
                if time_dim > 0
                else n_alpha_beta.new_zeros((n_alpha_beta.size(0), 0))
            ),
            node_class_one_hot,
            torch.log(n_in_context + 1) / 8,
            torch.log(n_out_context + 1) / 8,
            # nonzero_context.float().unsqueeze(1),
        ],
        dim=1,
    )

    n_in_X[:, :num_classes] = torch.log(n_in_X[:, :num_classes] + 1)
    n_out_X[:, :num_classes] = torch.log(n_out_X[:, :num_classes] + 1)

    n_in_X[:, num_classes:] = n_in_X[:, num_classes:] / (n_in_context[:, :] + 1)
    n_out_X[:, num_classes:] = n_out_X[:, num_classes:] / (n_out_context[:, :] + 1)

    X = torch.concat([n_in_X, n_out_X], dim=1)

    return X, context


def create_train_test_datasets(alpha, context, train_fraction=0.8, device=None):
    """
    Create train and test datasets by splitting the data.

    Args:
        alpha (torch.Tensor): Feature tensor
        context (torch.Tensor): Context tensor
        train_fraction (float): Fraction of data to use for training

    Returns:
        tuple: (train_dataset, test_dataset) as TensorDataset objects
    """
    n_samples = len(alpha)
    n_train = int(n_samples * train_fraction)

    # Create random permutation of indices
    indices = np.random.permutation(n_samples)
    train_indices = indices[:n_train]
    test_indices = indices[n_train:]

    train_dataset = TensorDataset(
        alpha[train_indices].clone().detach().float(),
        context[train_indices].clone().detach().float(),
    )

    test_dataset = TensorDataset(
        alpha[test_indices].clone().detach().float(),
        context[test_indices].clone().detach().float(),
    )

    return train_dataset, test_dataset
