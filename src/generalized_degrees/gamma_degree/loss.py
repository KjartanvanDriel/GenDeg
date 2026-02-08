import torch


def stable_log_exp(x):
    """
    Compute stable log-exp operation: log(exp(x) + 1) - x

    Args:
        x (torch.Tensor): Input tensor

    Returns:
        torch.Tensor: Result of stable log-exp operation
    """
    return torch.log(torch.exp(x) + 1) - x


def quantizer_scaling_function(x, c, model, num_classes, use_date_in_context=False):
    """
    Compute scaling function for quantization.

    Args:
        x (torch.Tensor): Input tensor
        c (torch.Tensor): Context tensor
        model: Model object with logit_head containing permutation info
        num_classes (int): Number of classes

    Returns:
        torch.Tensor: Scaling tensor
    """
    # Access permutation info from logit_head (precomputed for contiguous access)
    logit_head = model.logit_head
    n_masked = logit_head.n_masked
    n_unmasked = logit_head.n_unmasked
    perm = logit_head.perm
    inv_perm = logit_head.inv_perm

    if n_unmasked > 0:
        # Reorder x to get masked and unmasked parts contiguously
        x_reordered = x[:, perm]
        x_unmasked = x_reordered[:, n_masked:]

        # Compute scaling for masked values (from context)
        scaling_masked = torch.exp(
            -(c[:, int(use_date_in_context) + num_classes:] * 8)
        )

        # Compute scaling for unmasked values (from x)
        scaling_unmasked = stable_log_exp(x_unmasked)

        # Concat and restore original order
        dequantizer_scaling = torch.cat([scaling_masked, scaling_unmasked], dim=1)[:, inv_perm]
    else:
        # All values are masked
        dequantizer_scaling = torch.exp(
            -(c[:, int(use_date_in_context) + num_classes:] * 8)
        )

    return dequantizer_scaling


def compute_loss(
    x_data, c_data, model, dequantizer, num_classes, use_date_in_context=False
):
    """
    Compute the loss for training the model with dequantizer.

    Args:
        x_data (torch.Tensor): Input data
        c_data (torch.Tensor): Context data
        model: Main model
        dequantizer: Dequantizer model
        num_classes (int): Number of classes

    Returns:
        torch.Tensor: Computed loss
    """
    c_dequantizer = torch.cat([c_data, x_data], dim=-1)

    x_dequantized, log_prob_dequantizer = dequantizer.sample(
        x_data.shape[0], c_dequantizer, return_log_prob=True
    )

    dequantizer_scaling = quantizer_scaling_function(
        x_data, c_data, model, num_classes, use_date_in_context
    )
    x_dequantized = x_dequantized * dequantizer_scaling

    data_loss = (
        -model.log_prob(x_data + x_dequantized, context=c_data) + log_prob_dequantizer
    )

    return +data_loss
