import logging
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def feature_cosine_similarity_map(
    features: torch.Tensor | np.ndarray,
    related_loc: tuple[int, int] | None = None,
    save_path: str | None = None,
    use_first_if_batch: bool = True,
    verbose: bool = True,
) -> np.ndarray:
    """
    visualize the cosine similarity map between all the features and chosen feature

    Args:
        features (torch.Tensor | np.ndarray): the features from the compution
        related_loc (tuple[int, int] | None, optional): the location of the chosen featrure. Defaults to the center patch.
        save_path (str | None, optional): the path to save the similarity map. Defaults to not to save.
        use_first_if_batch (bool, optional): if input a batch of features, use the first sample. Defaults to True.
        verbose (bool, optional): if to print some inner information. Defaults to True.

    Returns:
        np.ndarray: the cosine similarity matrix
    """

    # convert numpy array to torch
    if isinstance(features, np.ndarray):
        features = torch.from_numpy(features)

    # ensure features Tensor and on cpu
    assert (type(features) == torch.Tensor), f"Expected class torch.Tensor, got class {type(features)}"
    assert (features.device.type == "cpu"), f"Excepted features on the cpu, but got {features.device}"

    # just use the first sample if get a batch
    if use_first_if_batch and len(features.shape) == 4:
        features = features[0]
        logging.warning("Get a batch of 3D features, using first sample from batch")

    # ensure the dimension
    assert len(features.shape) == 3, f"Expected 3D tensor, got shape {features.shape}"

    # get the shape of feature
    hidden_dim, height_patches, width_patches = features.shape
    if verbose:
        print(f"Hidden dim: {hidden_dim}, Height patches: {height_patches}, Width patches: {width_patches}")

    # find central patch
    if related_loc:
        related_h = related_loc[0]
        related_w = related_loc[1]
    else:
        related_h = height_patches // 2
        related_w = width_patches // 2
    assert (0 < related_h < height_patches and 0 < related_w < width_patches), f"Chonsen location ({related_h}, {related_w}) is not in the shape of ({height_patches, width_patches})"
    if verbose:
        print(f"Chosen patch position: ({related_h}, {related_w})")

    # get central patch features, [hidden_dim]
    chonsen_features = features[:, related_h, related_w]

    # flat and normalize features, [1, hidden_dim] and [H*W, hidden_dim]
    features_flat = features.reshape(hidden_dim, -1)
    chosen_features_norm = F.normalize(chonsen_features.unsqueeze(0), p=2, dim=1)
    features_flat_norm = F.normalize(features_flat.T, p=2, dim=1)

    # Compute cosine similarity, [H, W]
    cosine_sim = torch.mm(chosen_features_norm, features_flat_norm.T)
    cosine_sim = cosine_sim.reshape(height_patches, width_patches)
    cosine_sim_np = cosine_sim.numpy()

    # plot heatmap of cosine similarity
    plt.figure(figsize=(6, 6))
    im = plt.imshow(cosine_sim_np, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    plt.title(f"Cosine Similarity to Central Patch\n(Position: {related_h}, {related_w})", fontsize=12)
    plt.xlabel("Width Patches")
    plt.ylabel("Height Patches")

    # Mark central patch
    rect = Rectangle((related_w - 0.5, related_h - 0.5), 1, 1, linewidth=2, edgecolor="red", facecolor="none")
    plt.gca().add_patch(rect)

    # Add colorbar and grid
    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.set_label("Cosine Similarity", rotation=270, labelpad=15)
    plt.grid(True, alpha=0.3, linewidth=0.5)

    # display if have display
    if matplotlib.get_backend().lower() not in ["agg", "pdf", "svg"]:
        plt.show()

    # save the figure
    if save_path is not None:
        plt.savefig(save_path)

    return cosine_sim_np
