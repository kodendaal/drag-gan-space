# #### Credits to:
# - Pan et al. (Drag Your GAN paper: https://vcai.mpi-inf.mpg.de/projects/DragGAN/data/paper.pdf)
# - Karras et al. (StyleGAN2 model: https://github.com/NVlabs/stylegan2)
# - Kim Seonghyeon (StyleGAN2 PyTorch implementation: https://github.com/rosinality/stylegan2-pytorch)
# - Zeqiang Lai (DragGAN implementation: https://github.com/Zeqiang-Lai/DragGAN)

# Pseudo Code (Drag Your GAN)
# 1. Generate latent code z
# 2. Map z to intermediate latent code(s) w (in space W+ (more discriminative))
# 3. Generate feature maps of sixth layer
# 4. Define handle and target points via drag & drop
# 5. Iteratively optimize latent code w with motion supervision and point tracking
# 6. Show edited image

##### Install StyleGAN2 model (prerequisite)
# !git clone https://github.com/rosinality/stylegan2-pytorch.git stylegan2
# %cd stylegan2
# !mkdir outputs
# !pip install ninja huggingface_hub > /dev/null
# !pip install legacy > /dev/null

#### Define custom StyleGAN2 generator (Step 1-3)
# import os
# import shutil
# shutil.rmtree('./stylegan2')
# # os.chdir('..')
# # os.getcwd()
# # os.removedirs('./stylegan2')

import os
# os.chdir("/teamspace/studios/this_studio/DragGAN-Space/DragGANSpace_ko")

import itertools
import glob
import joblib  # For loading/saving PCA model
import numpy as np
import pandas as pd

import torch
from huggingface_hub import hf_hub_download
from sklearn.decomposition import PCA
from matplotlib import pyplot as plt
from torch.nn.functional import l1_loss, normalize, interpolate
from torch.profiler import profile, record_function, ProfilerActivity

import time
import uuid
import imageio
from PIL import Image
import io
import numpy as np
from skimage.metrics import mean_squared_error, structural_similarity
from skimage.io import imread


import tensorboard
from torch.utils.tensorboard import SummaryWriter
from tensorboard.backend.event_processing import event_accumulator

# import local files:
from generate import Generator  # Your existing generator import

# Detect device (CPU or GPU)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)


class CustomGenerator(Generator):
    def __init__(self, size, latent, n_mlp, channel_multiplier=2):
        super().__init__(size, latent, n_mlp, channel_multiplier=channel_multiplier)
        self.wlayers = None
        self.pca_components = None
        self.pca_mean = None
        self.n_components = 512
        self.device = device


    def load_pca(self, pca_path='./pca_models/pca_w_plus.pth', num_components=512):
        """Load PCA components from a saved file."""
        if not os.path.exists(pca_path):
            raise FileNotFoundError(f"PCA file {pca_path} not found.")

        # Load checkpoint with device handling
        if device.type == 'cuda':
            pca_data = torch.load(pca_path)
        else:
            pca_data = torch.load(pca_path, map_location=torch.device('cpu'), weights_only=True)

        pca_full = pca_data['components'].to(self.device)
        self.pca_components = pca_full[:,:num_components]
        self.pca_mean = pca_data['mean'].to(self.device)
        self.wlayers = pca_data['Wlayers']

        # Load full explained variance and explained variance ratio
        full_explained_variance = pca_data['explained_variance']
        full_explained_variance_ratio = pca_data['explained_variance_ratio']

        self.explained_variance = full_explained_variance[:num_components]
        self.explained_variance_ratio = full_explained_variance_ratio[:num_components]
        self.total_explained_variance_ratio = self.explained_variance_ratio.sum()


    def latent_to_pca(self, latent):
        """Convert W+ latent to PCA space ensuring gradient preservation"""
        latent = latent.to(self.device)
        
        # incase the sklearn PCA is used (numpy)
        if isinstance(latent, np.ndarray):
            latent = torch.from_numpy(latent).float().to(self.device)

        latent_flat = latent.reshape(latent.shape[0], -1)
        return torch.matmul(latent_flat - self.pca_mean, self.pca_components)

    def pca_to_latent(self, latent_reduced):
        """Ensure gradient-preserving inverse PCA transformation"""
        latent_reduced = latent_reduced.to(self.device)

        # incase the sklearn PCA is used (numpy)
        if isinstance(latent_reduced, np.ndarray):
            latent_reduced = torch.from_numpy(latent_reduced).float().to(self.device)
        
        latent_full = torch.matmul(latent_reduced, self.pca_components.T) + self.pca_mean #.to(self.device)
        return latent_full.reshape(1, self.wlayers, 512)

    def prepare(self,styles, inject_index=None, truncation=1, truncation_latent=None, input_is_latent=False, noise=None, randomize_noise=True):
        """
        Prepare latent vectors and noise for generation from input styles.

        Args:
            styles (List[Tensor]): Input style vectors (typically z or w).
            inject_index (int, optional): Determines where to inject new latent codes 
                (in case of style mixing). Defaults to using all layers.
            truncation (float, optional): Truncation trick factor. Controls style variation.
            truncation_latent (Tensor, optional): Latent vector for truncation trick.
            input_is_latent (bool, optional): Whether the input is already in W+ space.
            noise (List[Tensor], optional): Predefined noise tensors for each layer. 
                Defaults to None, meaning noise will be generated.
            randomize_noise (bool, optional): Whether to randomize noise. Defaults to True.

        Returns:
            tuple: Latent vectors (W+) and noise for each layer.
        """
        # Convert styles (z) to latent code (w) if necessary
        if not input_is_latent:
            styles = [self.style(s) for s in styles]

        # Define the inject index (default is all layers if not provided)
        if inject_index is None:
            inject_index = self.n_latent

        # Create W+ by repeating the latent code for the required number of layers
        if not input_is_latent:
            latent = styles[0].unsqueeze(1).repeat(1, inject_index, 1)
        else:
            latent = styles

        # Apply truncation trick if needed (truncation < 1 means reduced style variation) - NOT APPLIED
        if truncation < 1 and truncation_latent is not None:
            latent = truncation_latent + truncation * (latent - truncation_latent)

        # Noise handling: either randomize or use predefined noise
        if noise is None:
            if randomize_noise:
                noise = [None] * self.num_layers  # Placeholder for random noise generation
            else:
                noise = [
                    getattr(self.noises, f"noise_{i}") for i in range(self.num_layers)
                ]

        return latent, noise

    def generate(self, latent, noise, return_features=True, pca_reduce=False, W_layer=12):
        """
        Generate images from latent vectors with optional feature map return.

        Args:
            latent (Tensor): Input latent vectors (W+ space) of shape [batch_size, layers, latent_dim].
            noise (list): List of noise tensors, one for each layer, or None for random noise.
            return_features (bool, optional): Whether to return intermediate feature maps. Defaults to True.

        Returns:
            Union[Tensor, Tuple[Tensor, Tensor]]: 
                - Generated image (Tensor) if return_features=False.
                - Tuple of (generated_image, feature_maps) if return_features=True.
        """
        # Ensure latent is on the correct device
        latent = latent.to(self.device)

        # Optional PCA reduction for layers 1-12
        if pca_reduce and self.pca_components is not None:
            # Split latent into trainable and fixed parts
            latent_trainable = latent[:, :W_layer, :]
            latent_fixed = latent[:, W_layer:, :]

            # Apply PCA reduction and reconstruction
            latent_reduced = self.latent_to_pca(latent_trainable)
            latent_trainable = self.pca_to_latent(latent_reduced)

            # Recombine latent vectors
            latent = torch.cat([latent_trainable, latent_fixed], dim=1)

        # Initial processing (input convolution)s
        out = self.input(latent)
        out = self.conv1(out, latent[:, 0], noise=noise[0])
        skip = self.to_rgb1(out, latent[:, 1])

        # Store intermediate feature maps
        feature_maps = None
        i = 1

        for conv1, conv2, noise1, noise2, to_rgb in zip(
            self.convs[::2], self.convs[1::2],
            noise[1::2], noise[2::2], self.to_rgbs
        ):
            out = conv1(out, latent[:, i], noise=noise1)
            out = conv2(out, latent[:, i + 1], noise=noise2)
            skip = to_rgb(out, latent[:, i + 2], skip)

            # Store feature maps at 256x256 resolution
            if return_features and out.shape[-1] == 256:
                feature_maps = out.clone()
            i += 2

        # final image
        image = skip

        # resize feature maps to match the image size (if requested)
        if return_features and feature_maps is not None:
            feature_maps = interpolate(
                feature_maps,
                size=image.shape[-2:], # match output size
                mode='bilinear',
                align_corners=False
            )
            return image, feature_maps
        return image


# change the size to match the .pt checkpoints (most are 512 or 1024)
def get_stylegan2_generator(size=512, channel_multiplier=2, latent=512, n_mlp=8, ckpt_file_name="stylegan2-ffhq-config-f.pt"):
    g_ema = CustomGenerator(size, latent, n_mlp, channel_multiplier=channel_multiplier)
    # hf_hub_download(repo_id="aaronb/StyleGAN2", filename=ckpt_file_name, local_dir="./stylegan_models/")

    # Load checkpoint with device handling
    if device.type == 'cuda':
        checkpoint = torch.load(f"./stylegan_models/{ckpt_file_name}")
    else:
        checkpoint = torch.load(f"./stylegan_models/{ckpt_file_name}", map_location=torch.device('cpu'), weights_only=True)

    # checkpoint = torch.load(f"./{ckpt_file_name}")
    g_ema.load_state_dict(checkpoint["g_ema"], strict=False)
    g_ema.requires_grad_(False)
    g_ema.eval()
    return g_ema


def to_image(tensor):
    tensor = tensor.squeeze(0).permute(1, 2, 0)
    arr = tensor.detach().cpu().numpy()
    arr = (arr - arr.min()) / (arr.max() - arr.min())
    arr = arr * 255
    return arr.astype('uint8')


def add_points_to_image(image, points, type="handle", size=5, color_handle=[255, 0, 0], color_target=[0, 0, 255]):
    # Set color based on point type
    if type == "handle":
        color_value = color_handle  # Red for handle points
    else:
        color_value = color_target  # Blue for target points

    h, w = image.shape[:2]
    for x, y in points:
        # Ensure the points are within image bounds
        # if 0 <= x < w and 0 <= y < h:
        image[max(0, y - size):min(y + size, h - 1),
                max(0, x - size):min(x + size, w - 1), :] = color_value


def create_fit_save_pca(g_ema, W_layers=12, n_samples=1000, pca_file='./pca_models/pca_w_plus.pth'):
    w_vectors = []
    for _ in range(n_samples):
        z = torch.randn(1, 512).to(device)
        latent, _ = g_ema.prepare(styles=[z])
        w_vectors.append(latent[:, :W_layers, :].detach())

    # Stack into a tensor and reshape to [N, 12*512]
    w_vectors = torch.cat(w_vectors, dim=0)
    print(w_vectors.shape)
    w_vectors_flattened = w_vectors.view(n_samples, -1)
    print(w_vectors_flattened.shape)
    w_plus_mean = torch.mean(w_vectors_flattened, dim=0)
    w_plus_centered = w_vectors_flattened - w_plus_mean

    # Perform PCA using torch.pca_lowrank
    U, S, V = torch.pca_lowrank(w_plus_centered, q=512)

    # Calculate explained variance and explained variance ratio
    explained_variance = S**2 / (n_samples - 1)
    explained_variance_ratio = explained_variance / explained_variance.sum()


    # import matplotlib.pyplot as plt
    # import numpy as np

    # # Sample data for explained variance (replace with actual data if available)
    # cumulative_variance = np.cumsum(explained_variance_ratio)

    # # Identify cumulative explained variance at specific points: 64, 128, 256, and 512
    # points = [64, 128, 256, 512]
    # cumulative_at_points = {point: cumulative_variance[point - 1] for point in points}
    # print(cumulative_at_points)

    # # Define the number of components
    # components = np.arange(1, len(explained_variance_ratio) + 1)

    # # Create figure and axis
    # fig, ax1 = plt.subplots(figsize=(8, 4))

    # # Plotting individual explained variance as bars
    # ax1.bar(components, explained_variance_ratio*100, color='gray', label='Individual', width=1.0)
    # ax1.set_xlabel('Number of Components')
    # ax1.set_ylabel('Individual (%)', color='black')
    # # ax1.set_ylim(0, 10)
    # ax1.set_xlim(-5, 512)
    # # ax1.set_xticks(components)

    # # Set x-axis ticks to specific intervals and add key points (64, 128, 256, 512)
    # tick_points = [8, 16, 32, 64, 128, 256, 512]  # Adding more spread out points
    # ax1.set_xticks(tick_points)
    # ax1.set_xticklabels(tick_points, rotation=90, fontsize=10)

    # # Creating a second y-axis for cumulative variance
    # ax2 = ax1.twinx()
    # ax2.plot(components, cumulative_variance*100, color='darkred', linestyle='--', alpha=0.65, linewidth=1.5, label='Cumulative')
    # ax2.set_ylabel('Cumulative (%)', color='darkred')

    # # Highlighting specific cumulative variance points
    # highlight_points = [8, 16, 32, 64, 128, 256, 512]
    # highlight_values = [cumulative_variance[point - 1]*100 for point in highlight_points]
    # ax2.scatter(highlight_points, highlight_values, color='darkred', s=50, zorder=5)
    # for point, value in zip(highlight_points, highlight_values):
    #     ax2.annotate(f"{value:.1f}%", (point, value), textcoords="offset points", xytext=(5,5), ha='center', color='darkred')

    # # Show plot
    # plt.show()


    # Save the PCA components (V) for use later
    torch.save({'components': V[:, :512], 
                'mean': w_plus_mean, 
                'Wlayers': W_layers,
                'explained_variance': explained_variance,
                'explained_variance_ratio': explained_variance_ratio
                }, pca_file)
    print(f"PCA saved to {pca_file}")


def manipulate_latent_with_pca(generator, pca_file=None, layer_component_strengths=None, W_layers_u=12, z_samples=1, latent=None):
    """
    Manipulate latent vectors in PCA space across multiple layers and components.

    """
    
    # Load PCA components into the generator if not already loaded
    if generator.pca_components is None and pca_file is not None:
        generator.load_pca(pca_file)

    # Ensure PCA components are available
    if generator.pca_components is None:
        raise ValueError("PCA components not loaded. Please provide a valid pca_file or load PCA components first.")
    
    # If no latent vector is provided, generate random ones
    if latent is None:
        z = torch.randn(z_samples, 512).to(generator.device)
        latent, _ = generator.prepare([z])  # Map to W+ space using `prepare` method

    # Slice the required W+ layers for manipulation
    w_plus = latent[:, :W_layers_u, :].detach()

    # Convert the latent vector to PCA space
    w_plus_pca = generator.latent_to_pca(w_plus)

    # Apply manipulations based on specified components and strengths for each layer
    for layer, manipulations in layer_component_strengths.items():
        for component_idx, strength in manipulations:
            w_plus_pca[:, component_idx] += strength  # Apply strength to the given component

    # Convert back from PCA space to W+ space
    manipulated_w_plus = generator.pca_to_latent(w_plus_pca)

    # Recombine with the remaining latent layers (if any)
    if W_layers_u < latent.shape[1]:
        manipulated_w_plus = torch.cat([manipulated_w_plus, latent[:, W_layers_u:, :]], dim=1)

    # Generate new images using the manipulated latent vectors
    noise = [None] * generator.num_layers  # You can handle noise as needed
    manipulated_images, F = generator.generate(manipulated_w_plus, noise)

    return manipulated_images, latent


def get_neighbors(pos_x, pos_y, distance, max_x=512, max_y=512):
    """
    Compute all surrounding pixels whose distance is less than the
    given distance value (r1 and r2 in the paper), ensuring they fall within the image bounds.
    """
    points = []
    for i in range(max(0, pos_x - (distance - 1)), min(max_x, pos_x + distance)):
        for j in range(max(0, pos_y - (distance - 1)), min(max_y, pos_y + distance)):
            points.append(torch.tensor([i, j]).float().to(device))
    return points


def bilinear_interpolate_torch(im, x, y):
    """
    bilinear interpolation for non-integer location y,x (or F(q_i + d_i))
    im : B, C, H, W
    x : 1, numPOints -- pixel location X float
    y : 1, numPoints -- pixel location y float
    """
    device = im.device

    # Calculate the four surrounding integer points
    x0 = torch.floor(x).long().to(device)
    x1 = x0 + 1
    y0 = torch.floor(y).long().to(device)
    y1 = y0 + 1

    # Compute interpolation weights
    wa = ((x1.float() - x) * (y1.float() - y)).to(device)
    wb = ((x1.float() - x) * (y - y0.float())).to(device)
    wc = ((x - x0.float()) * (y1.float() - y)).to(device)
    wd = ((x - x0.float()) * (y - y0.float())).to(device)

    # Ensure the coordinates are within bounds (only 1 if x1 == im.shape[3])
    x1 = x1 - torch.floor(x1 / im.shape[3]).int().to(device)
    y1 = y1 - torch.floor(y1 / im.shape[2]).int().to(device)

    # Get the pixel values at the four surrounding points
    Ia = im[:, :, y0, x0]
    Ib = im[:, :, y1, x0]
    Ic = im[:, :, y0, x1]
    Id = im[:, :, y1, x1]

    return Ia * wa + Ib * wb + Ic * wc + Id * wd

def motion_supervision_loss(F2, handle_points, target_points, r1, d):
    """
    Calculate the motion supervision loss based on the movement from handle points to target points.

    Args:
        F2 (Tensor): The feature map generated from the current latent code.
        handle_points (list): List of current handle points.
        target_points (list): List of corresponding target points.
        r1 (int): Radius to define the neighborhood for computing loss.
        d (float): Distance threshold for determining if a point has reached its target.

    Returns:
        tuple: Total loss and a boolean indicating if all points have reached their targets.
    """
    loss = 0
    # loss = torch.tensor(0.0, device='cuda', requires_grad=True)
    reached_all_target_points = True

    # Convert handle_points and target_points to tensors
    ht = torch.stack(handle_points).float().to(device)
    tt = torch.stack(target_points).float().to(device)

    # Calculate direction vectors for all handle points at once
    dv = normalize((tt - ht), p=2.0, dim=1)

    # Check if all target points have been reached in a batched manner
    # dist = (tt - ht).abs().sum(dim=1)
    dist = torch.cdist(tt,ht)
    # print(tt, ht, dist, d)
    reached_all_target_points = torch.all(dist <= d)

    # # Get all neighbors for each handle point
    n_points = [get_neighbors(int(pi[0]), int(pi[1]), r1) for pi in handle_points]
    # n_points = [get_neighbors(x, y, r1) for x, y in zip(ht[:, 0], ht[:, 1])]

    # Vectorize the neighbor features extraction and loss calculation
    for i, (pi, di, neigh) in enumerate(zip(ht, dv, n_points)):
        # Extract the features for neighbors        
        n_coords = torch.stack(neigh, dim=0).squeeze(1).clone().detach().to(device=device, dtype=torch.float32)
        n_coords_x = n_coords[:, 0]
        n_coords_y = n_coords[:, 1]

        # Get features at the current neighbors
        f1 = F2[:, :, n_coords_y.long(), n_coords_x.long()].detach()

        # Compute the interpolated feature at the moved neighbor positions
        moved_coords_x = n_coords_x + di[0]
        moved_coords_y = n_coords_y + di[1]
        f2 = bilinear_interpolate_torch(F2, moved_coords_x, moved_coords_y)

        # Calculate L1 loss for all neighbors
        loss += l1_loss(f2, f1)

    return loss, reached_all_target_points, dist


def update_handle_point(F3, fi, pi, r2):
    """
    Updates a single handle point based on the feature map F3.
    
    Args:
        F3 (Tensor): The updated feature map.
        fi (Tensor): The original feature point.
        pi (list or Tensor): The current handle point.
        r2 (int): The radius to search for neighboring points.
    
    Returns:
        tuple: The updated handle point (minx, miny).
    """
    min_l1_distance = float('inf')
    minx = miny = float('inf')

    # Get neighbors for the handle point
    for qi in get_neighbors(int(pi[0]), int(pi[1]), r2):
        f3 = F3[:, :, qi[1].int(), qi[0].int()]  # Fetch the feature value at neighbor pixel
        l1_distance = l1_loss(f3, fi)  # Calculate L1 distance

        if l1_distance < min_l1_distance:
            min_l1_distance = l1_distance
            minx, miny = int(qi[0]), int(qi[1])

    return minx, miny


def debug_gradients(latent_pca, loss):
    """Utility function to debug gradient flow"""
    print(f"Loss value: {loss.item()}")
    print(f"Requires grad: {latent_pca.requires_grad}")
    if latent_pca.grad is not None:
        print(f"Gradient norm: {latent_pca.grad.norm().item()}")
    else:
        print("No gradients computed yet")


def validate_pca_optimization(latent_pca, iter_num):
    """Validate PCA optimization state"""
    assert latent_pca.requires_grad, "PCA latents must require gradients"
    assert not torch.isnan(latent_pca).any(), f"NaN values in PCA latents at iteration {iter_num}"
    if latent_pca.grad is not None:
        assert not torch.isnan(latent_pca.grad).any(), f"NaN gradients at iteration {iter_num}"


# Optimize latent code w with motion supervision and point tracking
def drag_gan(stylegan2_generator, latent, noise, F, handle_points, target_points, writer=None, mask=None, max_iters=30, debug=False, pca_reduce=False, W_layers=12, lr=2e-3):
    """
    Optimize the latent code using motion supervision and point tracking.
    """
    # Parameters (TUNE?)
    # r1, r2, lam, d = 3, 12, 20, 10
    r1, r2, lam, d = 6, 24, 20, 10
    
    F0 = F.detach().clone()  # Clone the original feature map
    P0 = [F0[:, :, hp[1].int(), hp[0].int()] for hp in handle_points]  # Save original feature points

    # Split latent into trainable and untrainable parts
    latent_trainable = latent[:, :W_layers, :].detach().clone().requires_grad_(True)
    latent_untrainable = latent[:, W_layers:, :].detach().clone().requires_grad_(False)

    if pca_reduce:
        # Convert to PCA space (no gradient calculation during this step)
        with torch.no_grad():
            # latent_pca = stylegan2_generator.latent_to_pca(latent_trainable).requires_grad_(True)
            latent_pca_init = stylegan2_generator.latent_to_pca(latent_trainable)
            latent_pca = latent_pca_init.clone().detach().requires_grad_(True)
        assert latent_pca.requires_grad, "PCA latents must require gradients"

        # Initialize optimizer
        optimizer = torch.optim.AdamW([latent_pca], lr=lr) # learning rate: needs to be appropriately tuned
    else:
        # initialize optimizer with learnable latent and learning rate (2e-3)
        optimizer = torch.optim.AdamW([latent_trainable], lr=lr) # adam or adamW

    reached_all_target_points = False
    total_start_time = time.time()
    for iter in range(max_iters):
        if reached_all_target_points:
            break
        
        iter_start_time = time.time()  # Start timer
        optimizer.zero_grad()

        if pca_reduce:
            # Convert PCA latent back to W+ space and combine trainable and untrainable parts of the latent code
            latent_trainable_current = stylegan2_generator.pca_to_latent(latent_pca).to(device)
            latent_current = torch.cat([latent_trainable_current, latent_untrainable], dim=1)
        else:
            # concat trainable (gets updated each iteration) and untrainable latent
            latent_current = torch.cat([latent_trainable, latent_untrainable], dim=1)

        # generate image and feature maps with latent and noise
        sample2, F2 = stylegan2_generator.generate(latent_current, noise)

        # Call refactored motion supervision loss function
        loss, reached_all_target_points, pt_dist = motion_supervision_loss(F2, handle_points, target_points, r1, d)

        # # Additional loss based on the mask (optional - NOT REALLY USED)
        # if mask is not None:
        #     loss += ((F2 - F0) * (1 - mask)).abs().mean() * lam
        
        # Optimization step
        loss.backward()
        # if debug: # Debug gradient flow
        # debug_gradients(latent_pca, loss) # Debug prints to verify gradient flow
        #     validate_pca_optimization(latent_pca, iter) # Validate optimization state
        optimizer.step()

        # tensorboard writing
        if writer is not None:
            # Record optimization time
            optimization_time = time.time() - iter_start_time
            writer.add_scalar('Optimization Time', optimization_time, iter)

            # Log the loss to TensorBoard
            writer.add_scalar('Loss', loss.item(), iter)
            
            # Calculate average gradient magnitude
            grad_magnitude = latent_pca.grad.norm().item() if latent_pca.grad is not None else 0
            writer.add_scalar('Gradient Magnitude', grad_magnitude, iter)

            # Record L2 point distances
            writer.add_scalar('Point Distance', pt_dist.item(), iter)

            # Log images to TensorBoard
            with torch.no_grad():
                sample_image = to_image(sample2)
                # writer.add_image(f'Image_iter_{iter}', sample_image, iter, dataformats='HWC')
                writer.add_image("iteration_images", sample_image, global_step=iter, dataformats='HWC')
        # Point Tracking
        point_tracking_start_time = time.time()
        with torch.no_grad():
            sample3, F3 = stylegan2_generator.generate(latent_current, noise)

            # Update handle points based on L1 distance
            for i in range(len(handle_points)):
                fi = P0[i]
                pi = handle_points[i]
                minx, miny = update_handle_point(F3, fi, pi, r2)  # Use helper function
                handle_points[i][0] = minx
                handle_points[i][1] = miny

        
        total_elapsed_time = time.time() - total_start_time
        
        if writer is not None:
            # Record point tracking time
            point_tracking_time = time.time() - point_tracking_start_time
            writer.add_scalar('Point Tracking Time', point_tracking_time, iter)

            # Record total time elapsed
            writer.add_scalar('Total Time Elapsed', total_elapsed_time, iter)

        # Print iteration details and yield current results
        end_time = time.time()
        elapsed_time = end_time - iter_start_time

        print(f"Iteration {iter}: Loss {loss.item():.4f}: Pt Dist {pt_dist.item():.4f}: iter time {elapsed_time:.2f}: total time {total_elapsed_time:.2f}")
        yield sample2, handle_points



# Initialize generator and load PCA
def initialize_generator(W_layers=12, n_samples=1000, n_components=100, pca_path='pca_w_plus.pth', chkpt_file="./stylegan_models/stylegan2-ffhq-config-f.pt"):
    """
    Initialize the StyleGAN2 generator and load PCA.
    If the PCA file does not exist, generate it.

    Args:
        pca_path (str): Path to the PCA file.
    
    Returns:
        g_ema (CustomGenerator): The initialized StyleGAN2 generator.
    """
    g_ema = get_stylegan2_generator(ckpt_file_name=chkpt_file).to(device)

    # Check if PCA file exists, otherwise generate it
    if not os.path.exists(pca_path):
        print(f"PCA file not found at {pca_path}. Generating PCA...")
        create_fit_save_pca(g_ema, W_layers=W_layers, n_samples=n_samples, pca_file=pca_path)
    print(pca_path)
    g_ema.load_pca(pca_path, n_components)
    print("Generator and PCA loaded.")
    return g_ema


def generate_latent_and_image(g_ema, handle_points, target_points, pca_reduce=True, W_layers=12, latent_include=None):
    """
    Generate latent vectors and the initial image with handle and target points.

    Args:
        g_ema (CustomGenerator): The initialized StyleGAN2 generator.
        handle_points (list): List of handle points.
        target_points (list): List of target points.

    Returns:
        latent (Tensor): The latent vectors (W+ space).
        noise (Tensor): The noise tensors.
        F (Tensor): The feature map from the initial image.
        handle_points_tensor (list): Handle points as tensors.
        target_points_tensor (list): Target points as tensors.
    """
    # Generate latent and noise
    if latent_include is None:
        latent, noise = g_ema.prepare(styles=[torch.randn(1, 512).to(device)])
        # Generate image and feature map (full W+ latent space)
        sample, F = g_ema.generate(latent, noise, pca_reduce=pca_reduce, W_layer=W_layers) # <- reconstruction of latent space
    else:
        latent, noise, sample, F = latent_include

    # Convert points to tensors
    handle_points_tensor = [torch.tensor(p).float().to(device) for p in handle_points]
    target_points_tensor = [torch.tensor(p).float().to(device) for p in target_points]

    # # Visualize initial image with points
    # image = to_image(sample)
    # add_points_to_image(image, handle_points)
    # add_points_to_image(image, target_points, type="target")
    # plt.imshow(image)
    # plt.title("Initial Image with Handle and Target Points")
    # plt.show()

    return latent, noise, F, handle_points_tensor, target_points_tensor



def run_draggan_optimization(g_ema, latent, noise, F, handle_points_tensor, target_points_tensor, target_points, max_iters=15, pca_reduce=True, W_layer=12, writer=None, lr=2e-3):
    """
    Run the DragGAN optimization process.

    Args:
        g_ema (CustomGenerator): The initialized StyleGAN2 generator.
        latent (Tensor): Latent vectors (W+ space).
        noise (Tensor): Noise tensors.
        F (Tensor): Feature map from the initial image.
        handle_points_tensor (list): List of handle points as tensors.
        target_points_tensor (list): List of target points as tensors.
        max_iters (int): Maximum number of optimization iterations.

    Returns:
        optimization_history (list): List of images during optimization.
        final_image (ndarray): The final optimized image.
    """

    optimization_history = []
    for sample2, new_handle_points_tensor in drag_gan(g_ema, latent, noise, F,
                                                      handle_points_tensor,
                                                      target_points_tensor,
                                                      max_iters=max_iters,
                                                      pca_reduce=pca_reduce,
                                                      W_layers=W_layer,
                                                      writer=writer,
                                                      lr=lr
                                                      ):
                                                      
        image = to_image(sample2)
        new_handle_points = [p.cpu().numpy().astype('int') for p in new_handle_points_tensor]

        # Update image with new handle points and target points
        add_points_to_image(image, new_handle_points)
        add_points_to_image(image, target_points, type="target")

        optimization_history.append(image)  # Save each step for the video
        plt.imshow(image)
        plt.title("Image During Optimization")
        plt.show()

    final_image = image
    return optimization_history, final_image


def save_results(optimization_history, final_image, output_dir="./outputs", label="pca"):
    """
    Save the final image and the optimization history as a video.

    Args:
        optimization_history (list): List of images during optimization.
        final_image (ndarray): The final optimized image.
        output_dir (str): Directory to save the images and video.
    """
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Generate unique file names
    file_id = uuid.uuid4()
    image_name = os.path.join(output_dir, "image_" + label + f"_{file_id}.png")
    video_name = os.path.join(output_dir, "video_" + label + f"_{file_id}.mp4")

    # Save the final image
    imageio.imsave(image_name, final_image)
    print(f"Final image saved at: {image_name}")

    # Save the optimization history as a video
    imageio.mimsave(video_name, optimization_history, fps=5)  # Adjust FPS as needed
    print(f"Optimization video saved at: {video_name}")


def search_and_save_latents(g_ema, num_searches=20, w_layers=12, save_path='./sample', 
                            eval_function=None, layer_component_strengths=None):
    """
    This function searches for latent vectors that generate 'nice' images and saves them.
    """
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    best_latents = []
    scores = []

    for i in range(num_searches):
        print(i)
        # Generate a random latent
        latent, noise = g_ema.prepare(styles=[torch.randn(1, 512).to(device)])
        sample, F = g_ema.generate(latent, noise, pca_reduce=False, W_layer=w_layers) # <- reconstruction of latent space

        best_latents.append([latent.cpu().detach(), noise, sample, F])

        # Optionally, save the best images for reference
        image = to_image(sample)
        plt.imsave(f"{save_path}/image_{i}.png", image)

    # Save the best latents for future use
    torch.save(best_latents, f"{save_path}/best_latents.pt")
    print(f"Saved top {len(best_latents)} latent vectors to {save_path}/best_latents.pt")

    return best_latents


def main1():
    # Apply different strengths and components
    layer_component_strengths = {
        0: [(0, -10.0), (1, -2.0)],  # Manipulate layer 0 along PCA components 0 and 1
        1: [(2, 1.0)]               # Manipulate layer 1 along PCA component 2
    }

    num_latents = 2
    w_layers = 12

    if w_layers == 6:
        set_pca_path='./pca_models/pca_w_plus_6l_cpu.pth'
    elif w_layers == 12:
        set_pca_path='./pca_models/pca_w_plus_12l_cpu.pth'
    else:
        raise ValueError('set appropriate number of layers')

    chkpt_path = "afhqdog.pt" # set stylegan generator size=512x512
    # chkpt_path = "afhqwild.pt" # set stylegan generator size=512x512
    # chkpt_path = "stylegan2-ffhq-config-f.pt" # set stylegan generator size=1024x1024

    # initialize generator
    g_ema = initialize_generator(pca_path=set_pca_path, chkpt_file=chkpt_path)
    latent, noise = g_ema.prepare(styles=[torch.randn(1, 512).to(device)])

    # Generate images using the specified manipulations
    manipulated_images, latent = manipulate_latent_with_pca(
        generator=g_ema,
        pca_file='./pca_models/pca_w_plus.pth',  # Path to your PCA file
        layer_component_strengths=layer_component_strengths,
        z_samples=num_latents,      # Generate 5 random latent vectors
        W_layers_u=w_layers,         # Manipulate 12 layers
        latent=latent
    )

    # save latent and reuse latent or set random seed?

    # Visualize the manipulated images
    for i, img in enumerate(manipulated_images):
        image = to_image(img)
        plt.imshow(image)
        plt.title("Image pca")
        plt.show()


def main2(latent_=None):
    
    # Define parameter ranges
    # num_w_layers = [12, 6]
    # num_pca_components = [512, 256, 128, 64]
    # num_lr = [2e-3, 5e-2, 1e-1]

    # hyper parameter search ranges
    # num_w_layers = [12, 6, 3]
    # num_pca_components = [512, 256, 128, 64]
    # num_lr = [2e-3, 5e-2, 1e-1]

    num_w_layers = [3]
    num_pca_components = [32]
    num_lr = [5e-2]


    # fixed constants
    pca_samples = 1000
    max_iters = 50
    mode = 'PCA'

    # Create combinations of parameters
    param_combinations = itertools.product(num_w_layers, num_pca_components, num_lr)
    
    i = 1
    for w_layers, pca_components, lr in param_combinations:
        # Set up a unique log directory for each combination
        if mode == 'PCA':
            log_dir = f"./tensorboard_logs/{mode}_w_layers_{w_layers}_pca_{pca_components}_lr_{lr}"
        else:
            log_dir = f"./tensorboard_logs/{mode}_lr_{lr}"
        os.makedirs(log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=log_dir)


        set_pca_path =f'./pca_models/pca_w_plus_{w_layers}l_cpu_afhq_ft.pth'
        # chkpt_path = "afhqdog.pt" # set stylegan generator size=512x512
        chkpt_path = "network-saved-000144.pt"
        # chkpt_path = "afhqwild.pt" # set stylegan generator size=512x512
        # chkpt_path = "stylegan2-ffhq-config-f.pt" # set stylegan generator size=1024x1024

        print('Test:',i, ', w_layers',w_layers,', pca',pca_components,', lr',lr)

        # initialize generator
        g_ema = initialize_generator(W_layers=w_layers, n_samples=pca_samples, n_components=pca_components, pca_path=set_pca_path, chkpt_file=chkpt_path)
        print(g_ema.total_explained_variance_ratio)
        writer.add_scalar('total explained variance', g_ema.total_explained_variance_ratio, i)

        # manually set target points
        handle_points = [(290, 400)]  # Example handle point: x, y: red
        target_points = [(200, 400)]  # Example target point x, y: blue

        if latent_ is None:
            # generate latent vector and image
            latent, noise, F, handle_points_tensor, target_points_tensor = generate_latent_and_image(
                g_ema, handle_points, target_points, pca_reduce=False, W_layers=w_layers, 
            )
        else:
            # generate latent vector and image
            latent, noise, F, handle_points_tensor, target_points_tensor = generate_latent_and_image(
                g_ema, handle_points, target_points, pca_reduce=False, W_layers=w_layers, latent_include=latent_
            )

        if mode == 'PCA':
            # run dragGAN optimization with PCA
            optimization_history, final_image = run_draggan_optimization(
                g_ema, latent, noise, F, handle_points_tensor, target_points_tensor, target_points, max_iters=max_iters, pca_reduce=True, W_layer=w_layers, writer=writer, lr=lr,
            )

        
            # save final image and video
            save_results(optimization_history, final_image, label=f"pca_w_layers_{w_layers}_pca_{pca_components}_lr_{lr}")

        else:
            # run dragGAN optimization regular
            optimization_history, final_image = run_draggan_optimization(
                g_ema, latent, noise, F, handle_points_tensor, target_points_tensor, target_points, max_iters=max_iters, pca_reduce=False, W_layer=w_layers, writer=None, lr=lr,
            )

            # save final image and video
            save_results(optimization_history, final_image, label="reg_lr_{lr}")

        writer.close()
        i += 1


def main3():

    w_layers = 6

    if w_layers == 6:
        set_pca_path='./pca_models/pca_w_plus_6l_cpu_afhq_dog.pth'
    elif w_layers == 12:
        set_pca_path='./pca_models/pca_w_plus_12l_cpu_afhq_dog.pth'
    else:
        raise ValueError('set appropriate number of layers')

    pca_samples = 10000
    pca_components = 256

    # chkpt_path = "afhqdog.pt" # set stylegan generator size=512x512
    chkpt_path = "network-saved-000144.pt"
    # chkpt_path = "afhqwild.pt" # set stylegan generator size=512x512
    # chkpt_path = "stylegan2-ffhq-config-f.pt" # set stylegan generator size=1024x1024

    # initialize generator
    g_ema = initialize_generator(W_layers=w_layers, n_samples=pca_samples, n_components=pca_components, pca_path=set_pca_path, chkpt_file=chkpt_path)

    # Assuming g_ema is your initialized generator
    best_latents = search_and_save_latents(g_ema, num_searches=30, w_layers=w_layers, 
                                        eval_function=None,
                                        layer_component_strengths=None)
    
    return best_latents

def extract_data_from_event_files(logdir):
    """
    Extracts all scalar data from TensorBoard event files in a specified directory.

    Parameters:
    logdir (str): Path to the directory containing the event files.

    Returns:
    dict of pd.DataFrame: A dictionary where each key is a tag (metric name),
                          and each value is a DataFrame with columns ['step', 'value'].
    """
    # Locate all event files in the directory
    event_files = glob.glob(f"{logdir}/**/events.*", recursive=True)
    
    # Initialize an empty list to store DataFrames from each file
    all_dataframes = []

    for file in event_files:
        test_tag = file.split("\\")[1]  # Extract the overarching tag

        # Load the event file using TensorBoard's EventAccumulator
        event_acc = event_accumulator.EventAccumulator(file)
        event_acc.Reload()

        # Extract scalar metrics
        for tag in event_acc.Tags()['scalars']:
            events = event_acc.Scalars(tag)
            
            # Extract steps and values
            steps = [e.step for e in events]
            values = [e.value for e in events]

            # Create a DataFrame for this tag and add an overarching tag column
            tag_df = pd.DataFrame({'tag': tag, 'test_tag': test_tag, 'step': steps, 'value': values})
            all_dataframes.append(tag_df)

    # Concatenate all DataFrames in the list into a single DataFrame
    full_dataframe = pd.concat(all_dataframes, ignore_index=True)

    return full_dataframe


def extract_images_from_event_files(logdir):
    """
    Extracts all image data from TensorBoard event files in a specified directory.

    Parameters:
    logdir (str): Path to the directory containing the event files.

    Returns:
    dict: A dictionary where each key is a tag (metric name),
          and each value is a list of tuples with (step, image_array).
    """
    # Locate all event files in the directory
    event_files = glob.glob(f"{logdir}/**/events.*", recursive=True)
    image_data = {}

    for file in event_files:
        test_tag = file.split("\\")[1]  # Extract the overarching tag

        # Load the event file using TensorBoard's EventAccumulator
        event_acc = event_accumulator.EventAccumulator(file)
        event_acc.Reload()

        # Extract image metrics
        for tag in event_acc.Tags().get('images', []):
            events = event_acc.Images(tag)

            # Process each image event
            for event in events:
                step = event.step
                image_string = event.encoded_image_string
                # img = io.decode_image(image_string).numpy()
                # Decode the image using Pillow
                image = Image.open(io.BytesIO(image_string))
                img_array = np.array(image)

                # Append the image and metadata
                if tag not in image_data:
                    image_data[test_tag] = []
                image_data[test_tag].append((step, img_array))
    return image_data


def plot_images(image_data, start_image=None, grid_size=(4, 4), figsize=(6, 10)):
    """
    Plot images in a grid format.

    Parameters:
    image_data (dict): Dictionary with image data as lists of (step, image_array).
    grid_size (tuple): Number of rows and columns in the grid.
    figsize (tuple): Figure size for the plot.
    """
    all_images = []
    all_tags = []
    metrics_images = []
    points = [(200, 400), (290, 400)]  # Example target point x, y: blue
    color_target=([0, 0, 255], [255, 0, 0])
    size=5

    top_labels = ["0.002", "0.05", "0.1"]
    left_labels = ["Regular", "64", "128", "256", "512"]
    # top_labels = ["Baseline"]


    image_data_sorted = sorted(image_data, key = lambda x: int(x.split('_')[-3]))

    # Collect the final image for each tag
    # for tag, images in image_data.items():

    for tag in image_data_sorted:
        images = image_data[tag]
        if 'seed_999_wlayers_3' in tag: 
            if 'pca_32' in tag:
                continue
            final_image = images[-1][1]  # Take the last logged image

            metric = compare_images(start_image, final_image, tag)

            h, w = final_image.shape[:2]
            i = 0
            for x, y in points:
                final_image[max(0, y - size):min(y + size, h - 1),
                        max(0, x - size):min(x + size, w - 1), :] = color_target[i]
                i += 1

            all_images.append(final_image)
            all_tags.append(tag)
            metrics_images.append(metric)

    fig, axes = plt.subplots(grid_size[0], grid_size[1], figsize=figsize)
    axes = axes.flatten()
    for ax, img, tag, met in zip(axes, all_images, all_tags, metrics_images):
        ax.imshow(img / 255.0)  # Normalize to [0, 1] for display
        ax.axis('off')
        # ax.set_title([met['MSE'].round(2), met['SSIM'].round(2)], fontsize=6)
    # Hide unused subplots
    for ax in axes[len(all_images):]:
        ax.axis('off')
    # plt.tight_layout()

    # Add top labels (for columns)
    if top_labels:
        for col, label in enumerate(top_labels):
            fig.text(
                0.15 + (col * (1 / grid_size[1])),  # X position
                1.0125,  # Y position (above the grid)
                # 0.5 + (col * (1 / grid_size[1])),  # X position
                # 1.0125,  # Y position (above the grid)
                label,
                ha='center',
                va='center',
                fontsize=12,
                # weight='bold'
            )

    # Add left labels (for rows)
    if left_labels:
        for row, label in enumerate(left_labels):
            fig.text(
                -0.017,  # X position (left of the grid)
                0.925 - (row * (1 / grid_size[0])),  # Y position
                # 0.36,  # X position (left of the grid)
                # 0.85 - (row * (1 / grid_size[0])),  # Y position
                label,
                ha='center',
                va='center',
                fontsize=12,
                # weight='bold',
                rotation='vertical'
            )

    plt.subplots_adjust(wspace=0.1, hspace=0.1)  # Reduce whitespace between images
    plt.tight_layout(pad=0)  # Further tighten layout with minimal padding
    plt.show()

    return metrics_images



import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.colors import to_rgba

def adjust_color_intensity(base_color, intensity):
    """
    Adjust the intensity of a base color by blending with white.
    Args:
        base_color (str): Base color name (e.g., 'green', 'red').
        intensity (float): Intensity factor (0 to 1, where 1 is darkest and 0 is lightest).
    Returns:
        str: Adjusted color in RGBA format.
    """
    base_rgba = np.array(to_rgba(base_color))
    white = np.array([1, 1, 1, 1])  # White color
    return tuple(intensity * base_rgba + (1 - intensity) * white)


def plot_tags_with_std(dataframe, smoothing_alpha=0.99):
    # Define PCA base colors
    pca_colors = {
        64: 'green',
        128: 'blue',
        256: 'red',
        512: 'purple'
    }
    
    # Define learning rate intensity levels
    learning_rate_intensity = {
        0.002: 1.0,  # Lighter shade
        0.05: 0.7,   # Medium shade
        0.1: 0.4     # Darker shade
    }
    
    # Plot each tag with all group tags overlaid
    tags = dataframe['tag'].unique()
    for tag in tags:
        print(tag)
        # Filter data for the current tag
        tag_data = dataframe[dataframe['tag'] == tag]
        group_tags = tag_data['group_tag'].unique()

        plt.figure(figsize=(8, 6))

        for group_tag in group_tags:
            if ('wlayers_12' not in group_tag):
                continue 
            # Determine the color based on rules
            color = None
            if 'reg' in group_tag:  # Rule 1: Black for 'reg'
                color = 'black'
                for lr, intensity in learning_rate_intensity.items():
                    if f'lr_{lr}' in group_tag:
                        color = adjust_color_intensity(color, intensity)
                        break
            elif 'pca' in group_tag:  # Rule 2: Combine PCA and learning rate
                for pca, base_color in pca_colors.items():
                    if f'pca_{pca}' in group_tag:
                        # Find the learning rate for this tag
                        for lr, intensity in learning_rate_intensity.items():
                            if f'lr_{lr}' in group_tag:
                                color = adjust_color_intensity(base_color, intensity)
                                break
                        break

            # Skip if no color assigned (does not match any rule)
            if color is None:
                continue

            # Filter data for the current group tag
            group_tag_data = tag_data[tag_data['group_tag'] == group_tag].copy()

            # Apply smoothing for mean values
            group_tag_data['smoothed_mean'] = group_tag_data['mean_value'].ewm(alpha=(1 - smoothing_alpha)).mean()
            group_tag_data['smoothed_std'] = group_tag_data['std_value'].ewm(alpha=(1 - smoothing_alpha)).mean()
            
            # Plot smoothed values
            plt.plot(group_tag_data['step'], group_tag_data['smoothed_mean'], label=f'{group_tag}', color=color, linewidth=2)

            # Add standard deviation as a shaded area
            plt.fill_between(
                group_tag_data['step'],
                group_tag_data['smoothed_mean'] - group_tag_data['smoothed_std'],
                group_tag_data['smoothed_mean'] + group_tag_data['smoothed_std'],
                color=color, alpha=0.1
            )

        # Customize plot labels and limits
        plt.xlabel('Steps')
        plt.ylabel('Value')
        # Set specific y-limits for certain tags
        if tag == 'Optimization Time':
            plt.ylim([0.045, 0.050])
        elif tag == 'pca_to_latent Time':
            plt.ylim([0.0003, 0.00055])
        elif tag == 'Point Tracking Time':
            plt.ylim([0.43, 0.48])
        elif tag == 'backprop Time':
            plt.ylim([0.009, 0.011])
        elif tag == 'step Time':
            plt.ylim([0.01, 0.012])
        elif tag == 'Loss':
            plt.ylim([0.015, 0.05])
        elif tag == 'Gradient Magnitude':
            plt.ylim([0, 0.8])

        # plt.legend(fontsize=8, loc='best')
        plt.legend(fontsize=10, loc='upper left', bbox_to_anchor=(1.05, 1))
        plt.tight_layout()
        plt.show()


def plot_tags_combined(dataframe, selected_tests=None, smoothing_alpha=0.1):
    # Filter by selected tests if provided
    if selected_tests is not None:
        dataframe = dataframe[dataframe['test_tag'].isin(selected_tests)]
    
    # Define PCA base colors
    pca_colors = {
        64: 'green',
        128: 'blue',
        256: 'red',
        512: 'purple'
    }
    
    # Define learning rate intensity levels
    learning_rate_intensity = {
        0.002: 1.0,  # Lighter shade
        0.05: 0.7,   # Medium shade
        0.1: 0.4     # Darker shade
    }
    
    # Plot each tag with all test tags overlaid
    tags = dataframe['tag'].unique()
    for tag in tags:
        print(tag)
        # Filter data for the current tag
        tag_data = dataframe[dataframe['tag'] == tag]
        test_tags = tag_data['test_tag'].unique()

        plt.figure(figsize=(6, 6))
        for test_tag in test_tags:
            if ('seed_42' not in test_tag) or ('wlayers_3' not in test_tag):
                continue):
                continue 

            # Determine the color based on rules
            color = None
            if 'reg' in test_tag:  # Rule 1: Black for 'reg'
                color = 'black'
                for lr, intensity in learning_rate_intensity.items():
                    if f'lr_{lr}' in test_tag:
                        color = adjust_color_intensity(color, intensity)
                        break
            elif 'pca' in test_tag:  # Rule 2: Combine PCA and learning rate
                for pca, base_color in pca_colors.items():
                    if f'pca_{pca}' in test_tag:
                        # Find the learning rate for this tag
                        for lr, intensity in learning_rate_intensity.items():
                            if f'lr_{lr}' in test_tag:
                                color = adjust_color_intensity(base_color, intensity)
                                break
                        break

            # Skip if no color assigned (does not match any rule)
            if color is None:
                continue

            # Filter data for the current test tag
            test_tag_data = tag_data[tag_data['test_tag'] == test_tag].copy()

            # Apply smoothing
            test_tag_data['smoothed_value'] = test_tag_data['value'].ewm(alpha=(1 - smoothing_alpha)).mean()
            
            # Plot smoothed and raw values
            plt.plot(test_tag_data['step'], test_tag_data['smoothed_value'], label=f'Smoothed {test_tag}', color=color, linewidth=2)
            # plt.plot(test_tag_data['step'], test_tag_data['value'], linestyle='dashed', alpha=0.15, color=color, label=f'Raw {test_tag}')
        
        # plt.xlabel('Steps')
        # plt.ylabel('Value')
        # plt.title(f'Steps vs Value for {tag}')
        # # plt.legend(fontsize=8, loc='best')
        # plt.tight_layout()

        plt.xlabel('Steps')
        plt.ylabel('Value')
        # plt.title(f'Steps vs Value for {tag}')
        # plt.legend()
        if tag == 'Optimization Time':
            plt.ylim([0.046, 0.048])
        elif (tag == 'pca_to_latent Time'):
            plt.ylim([0.0003, 0.00055])
        elif (tag == 'Point Tracking Time'):
            plt.ylim([0.43, 0.48])
        elif tag == 'backprop Time':
            plt.ylim([0.009,0.011])
        elif tag == 'step Time':
            plt.ylim([0.01, 0.012])
        elif tag == 'Loss':
            plt.ylim([0.015,0.05])
        elif tag == 'Gradient Magnitude':
            plt.ylim([0,0.8])


        # Move legend outside the box
        plt.legend(fontsize=6, loc='upper left', bbox_to_anchor=(1.05, 1))
        plt.tight_layout()
        plt.subplots_adjust(right=0.8)  # Adjust space for the legend
        plt.show()




def compare_images(image1, image2, tag):
    """
    Compare two images using MSE and SSIM metrics.

    Parameters:
        image1_path (str): Path to the first image.
        image2_path (str): Path to the second image.

    Returns:
        dict: A dictionary containing MSE and SSIM values.
    """
    # Load the images
    if image1 is None:
        return []

    # Check if dimensions match
    if image1.shape != image2.shape:
        raise ValueError("Images must have the same dimensions for comparison.")

    # Compute MSE
    mse_value = mean_squared_error(image1, image2)

    # Compute SSIM
    ssim_value, _ = structural_similarity(image1, image2, channel_axis=2, full=True)

    return {
        "tag": tag,
        "MSE": mse_value,
        "SSIM": ssim_value
    }


import matplotlib.pyplot as plt
import numpy as np

def plot_grid(dataframe, tags, layers, metrics, smoothing_alpha=0.99):
    # Create a figure with subplots: rows = layers, cols = metrics
    fig, axes = plt.subplots(len(layers), len(metrics), figsize=(15, 10), sharex=True, sharey=False)
    fig.subplots_adjust(hspace=0.2, wspace=0.2)

    # Define colors and other formatting details
    pca_colors = {
        64: 'green',
        128: 'blue',
        256: 'red',
        512: 'purple'
    }
    learning_rate_intensity = {
        0.002: 1.0,
        0.05: 0.6,
        0.1: 0.2
    }

    # Add column names as top labels
    for col_idx, metric in enumerate(metrics):
        axes[0, col_idx].set_title(metric, fontsize=12)  # Top titles

    for row_idx, layer in enumerate(layers):
        for col_idx, metric in enumerate(metrics):
            ax = axes[row_idx, col_idx]

            # Filter data for the current layer and metric
            data = dataframe[(dataframe['group_tag'].str.contains(layer)) & (dataframe['tag'] == metric)]

            # Loop through unique group tags and plot
            for group_tag in data['group_tag'].unique():
                if 'pca_32' in group_tag:
                    continue

                group_data = data[data['group_tag'] == group_tag].copy()

                # Smooth the data
                group_data['smoothed_mean'] = group_data['mean_value'].ewm(alpha=(1 - smoothing_alpha)).mean()
                group_data['smoothed_std'] = group_data['std_value'].ewm(alpha=(1 - smoothing_alpha)).mean()
                
                # Assign colors based on rules
                color = 'black'

                print(group_tag)
                # Determine the color based on rules
                color = None
                if 'reg' in group_tag:  # Rule 1: Black for 'reg'
                    color = 'black'
                    for lr, intensity in learning_rate_intensity.items():
                        if f'lr_{lr}' in group_tag:
                            color = adjust_color_intensity(color, intensity)
                            break
                elif 'PCA' in group_tag:  # Rule 2: Combine PCA and learning rate
                    for pca, base_color in pca_colors.items():
                        if f'pca_{pca}' in group_tag:
                            # Find the learning rate for this tag
                            for lr, intensity in learning_rate_intensity.items():
                                if f'lr_{lr}' in group_tag:
                                    color = adjust_color_intensity(base_color, intensity)
                                    break
                            

                # Plot smoothed mean
                print(color)
                ax.plot(group_data['step'].iloc[1:], group_data['smoothed_mean'].iloc[1:], label=group_tag, color=color, linewidth=2)
                
                # Plot standard deviation as shaded area
                ax.fill_between(
                    group_data['step'].iloc[1:],
                    group_data['smoothed_mean'].iloc[1:] - group_data['smoothed_std'].iloc[1:],
                    group_data['smoothed_mean'].iloc[1:] + group_data['smoothed_std'].iloc[1:],
                    color=color, alpha=0.05
                )
            
            # Customize subplot
            if col_idx == 0:  # Add layer titles on the left of each row
                ax.set_ylabel(f"Layer {layer[7:]}", fontsize=12)
            # ax.set_title(f"{metric} ({layer})", fontsize=10)
            ax.set_xlabel("Steps")
            # ax.set_ylabel("Value")
            if row_idx == 0 and col_idx == len(metrics) - 1:
                ax.legend(fontsize=10, loc='best', bbox_to_anchor=(1.05, 1))

            if metric == 'Optimization Time':
                ax.set_ylim([0.045, 0.050])
            elif (metric == 'Point Tracking Time'):
                ax.set_ylim([0.42, 0.49])
            elif metric == 'Loss':
                ax.set_ylim([0.015,0.05])
            elif metric == 'Gradient Magnitude':
                ax.set_ylim([0, 0.7])

    # Adjust layout and show plot
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":

    # os.chdir("/teamspace/studios/this_studio/DragGAN-Space/DragGANSpace_ko")
    
    # pca manipulations - GANSpace
    # main1()

    # generator manipulations - dragGAN
    # best_latents = torch.load('./sample/best_latents_dogs.pt', weights_only=False)
    # main2(best_latents[2])     

    # find reference generated images via multiple sampling
    # best_latents = main3()

    # fav_dog_2 = best_latents[2]
    # fav_dog_2 = to_image(fav_dog_2[2])

    logdir = 'tensorboard_logs_pret'
    dataframes = extract_data_from_event_files(logdir)

    # # # data extraction
    # # tests_retain = [
    # #     'w_layers_3_pca_256_lr_0.1', 
    # #     'w_layers_6_pca_256_lr_0.1',
    # #     'w_layers_12_pca_256_lr_0.1',
    # #     ]
    # plot_tags_combined(dataframes, selected_tests=None, smoothing_alpha=0.99)

    # Compute mean and standard deviation
    # Extract a common identifier for grouping without the seed
    df = dataframes.copy()
    df['group_tag'] = df['test_tag'].str.replace(r'_seed_\d+', '', regex=True)

    stats_df = df.groupby(['tag', 'step', 'group_tag']).agg(
        mean_value=('value', 'mean'),
        std_value=('value', 'std')
    ).reset_index()

    stats_df = stats_df.sort_values(by=['tag', 'group_tag']).reset_index(drop=True)
    # plot_tags_with_std(dataframe=stats_df, smoothing_alpha=0.99)

    # Example usage
    layers = ['layers_3', 'layers_6', 'layers_12']
    metrics = ['Optimization Time', 'Point Tracking Time', 'Gradient Magnitude', 'Loss']
    plot_grid(dataframe=stats_df, tags=dataframes['tag'].unique(), layers=layers, metrics=metrics)

    # # Image extraction
    # image_data = extract_images_from_event_files(logdir)

    # if image_data:
    #     metrics = plot_images(image_data, fav_dog_2, grid_size=(5, 3))  # Adjust grid size as needed
    #     print(metrics)
    # else:
    #     print("No images found in the event files.")

