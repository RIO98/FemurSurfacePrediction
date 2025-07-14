import torch


def curvature_loss(pred, target, k=5):
    assert pred.size() == target.size(), "Input tensors must have the same size"
    assert pred.device == target.device, "Input tensors must be on the same device"

    # Move tensors to the device of the input tensors
    device = pred.device

    # Compute pairwise distances
    dist_pred = torch.cdist(pred, pred)
    dist_target = torch.cdist(target, target)

    # Get top-k nearest neighbors (excluding self)
    _, indices_pred = dist_pred.topk(k + 1, largest=False)
    _, indices_target = dist_target.topk(k + 1, largest=False)
    indices_pred, indices_target = indices_pred[:, 1:], indices_target[:, 1:]

    def compute_curvatures(points, indices):
        curvatures = []
        for i in range(points.size(0)):
            # Get the coordinates of the k-nearest neighbors
            neighbors = points[indices[i]]

            # Center the neighbors around the current point
            neighbors_centered = neighbors - points[i]

            # Solve the least squares problem to fit a quadratic surface
            A = torch.cat((neighbors_centered ** 2, neighbors_centered, torch.ones(k, 1, device=device)), dim=1)
            _, _, V = torch.svd(A)
            coeffs = V[:, -1]

            # Compute the principal curvatures from the quadratic surface coefficients
            a, b, c, d, e, f = coeffs
            denom = torch.sqrt((1 + d ** 2 + e ** 2))
            kappa1 = 2 * (a * e ** 2 + c * d ** 2 - 2 * b * d * e + a * c) / denom ** 3
            kappa2 = 2 * (a + c) / denom
            curvatures.append((kappa1 + kappa2) / 2)
        return torch.stack(curvatures)

    # Compute the mean curvatures for the predicted and ground truth sets
    curvatures_pred = compute_curvatures(pred, indices_pred)
    curvatures_target = compute_curvatures(target, indices_target)

    # Return the MSE between the mean curvatures
    return torch.mean((curvatures_pred - curvatures_target) ** 2)


if __name__ == '__main__':
    # Example usage
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # Choose device based on availability
    pred_points = torch.randn(1024, 3).to(device)  # Simulated prediction points
    target_points = torch.randn(1024, 3).to(device)  # Simulated ground truth points

    loss = curvature_loss(pred_points, target_points)
    print(loss)
