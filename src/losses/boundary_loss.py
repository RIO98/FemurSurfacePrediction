import torch
import torch.nn.functional as F


def compute_3d_gradient(sdf):
    """
    Compute the gradient of the 3D SDF with respect to its spatial dimensions.
    Assumes sdf is a 5D tensor with shape (batch_size, 1, depth, height, width).
    """

    # Assuming sdf is a 5D tensor with shape (batch_size, 1, depth, height, width)
    D_dz = sdf[:, :, 1:, :, :] - sdf[:, :, :-1, :, :]
    D_dy = sdf[:, :, :, 1:, :] - sdf[:, :, :, :-1, :]
    D_dx = sdf[:, :, :, :, 1:] - sdf[:, :, :, :, :-1]

    gradient = torch.sqrt(D_dx ** 2 + D_dy ** 2 + D_dz ** 2)
    return gradient


def boundary_loss_3d(pred_sdf, true_sdf):
    """
    Compute the boundary loss for 3D SDF predictions using edge detection.

    :param pred_sdf: Predicted SDF, a torch.Tensor of shape (batch_size, 1, depth, height, width)
    :param true_sdf: Ground truth SDF, a torch.Tensor of the same shape as pred_sdf
    :return: The boundary loss as a scalar tensor.
    """
    # Calculate the gradient of the true SDF to find edges/boundaries
    true_sdf_gradient = compute_3d_gradient(true_sdf)

    # Use the gradient magnitude as weights for the loss
    # Regions closer to the boundary (higher gradient magnitude) will have higher weights
    weights = torch.exp(-true_sdf_gradient)

    # Compute the weighted absolute error
    abs_error = torch.abs(pred_sdf - true_sdf)
    weighted_error = weights * abs_error

    # Average the weighted error over all voxels
    loss = weighted_error.mean()

    return loss
