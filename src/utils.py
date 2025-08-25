"""
Extended utility functions for GMRF-MCVAE training and evaluation
"""

import math
import os
import shutil
import sys
import time
import torch
import torch.distributions as dist
import torch.nn.functional as F
import random
import torch.nn as nn

from torch.distributions.multivariate_normal import MultivariateNormal
from torch.distributions.exponential import Exponential

"""New imports"""

import numpy as np
import torch
from pathlib import Path
import matplotlib.pyplot as plt
from torchvision.utils import save_image, make_grid
import json
from datetime import datetime
import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid
from torch.utils.tensorboard import SummaryWriter

def create_log_dir(project_path, epochs, beta, latent_dim, n_layers, hidden_dim, diagonal_transf, l1=False, biked=False):
    # Generate a unique directory name
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    dataset = 'biked' if biked else 'polymnist'
    log_and_model_dir = f'{project_path}/runs/gmrf/{dataset}/ep_{epochs}_beta_{beta}_lt_{latent_dim}_n_{n_layers}_hd_{hidden_dim}_tf_{diagonal_transf}_{timestamp}'
    if l1:
        log_and_model_dir+='_l1'
    os.makedirs(log_and_model_dir, exist_ok=True)
    return log_and_model_dir
    
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Classes
class Constants(object):
    eta = 1e-6
    log2 = math.log(2)
    log2pi = math.log(2 * math.pi)
    logceilc = 88  # largest cuda v s.t. exp(v) < inf
    logfloorc = -104  # smallest cuda v s.t. exp(v) > 0
    relu_shift = 1
    exp_shift = 0
    exp_factor = 1


# https://stackoverflow.com/questions/14906764/how-to-redirect-stdout-to-both-file-and-console-with-scripting
class Logger(object):
    def __init__(self, filename, mode="a"):
        self.terminal = sys.stdout
        self.log = open(filename, mode)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        # this flush method is needed for python 3 compatibility.
        # this handles the flush command by doing nothing.
        # you might want to specify some extra behavior here.
        pass


class Timer:
    def __init__(self, name):
        self.name = name

    def __enter__(self):
        self.begin = time.time()
        return self

    def __exit__(self, *args):
        self.end = time.time()
        self.elapsed = self.end - self.begin
        self.elapsedH = time.gmtime(self.elapsed)
        print('====> [{}] Time: {:7.3f}s or {}'
              .format(self.name,
                      self.elapsed,
                      time.strftime("%H:%M:%S", self.elapsedH)))

        
def initialize_weights(m, method='xavier'):
    """
    Initialize model weights.

    Arguments:
    - m: torch module (typically a layer)
    - method: str, type of initialization ('xavier', 'kaiming', 'orthogonal', 'zero', 'uniform')
    """
    if isinstance(m, nn.Linear):

        # Xavier (Glorot) Initialization
        if method == 'xavier':
            init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)

        # Kaiming (He) Initialization
        elif method == 'kaiming':
            init.kaiming_uniform_(m.weight, nonlinearity='relu')
            m.bias.data.fill_(0.01)

        # Orthogonal Initialization
        elif method == 'orthogonal':
            init.orthogonal_(m.weight)
            m.bias.data.fill_(0.01)

        # Zero Initialization
        elif method == 'zero':
            m.weight.data.fill_(0)
            m.bias.data.fill_(0)

        # Uniform Random Initialization
        elif method == 'uniform':
            m.weight.data.uniform_(-1, 1)
            m.bias.data.fill_(0.01)

        else:
            raise ValueError(f"Unknown initialization method {method}")

# Functions
def save_vars(vs, filepath):
    """
    Saves variables to the given filepath in a safe manner.
    """
    if os.path.exists(filepath):
        shutil.copyfile(filepath, '{}.old'.format(filepath))
    torch.save(vs, filepath)


def save_model(model, filepath):
    """
    To load a saved model, simply use
    `model.load_state_dict(torch.load('path-to-saved-model'))`.
    """
    save_vars(model.state_dict(), filepath)
    if hasattr(model, 'vaes'):
        for vae in model.vaes:
            fdir, fext = os.path.splitext(filepath)
            save_vars(vae.state_dict(), fdir + '_' + vae.modelName + fext)

def save_model_light(model, filepath):
    """
    To load a saved model, simply use
    `model.load_state_dict(torch.load('path-to-saved-model'))`.
    """
    save_vars(model.state_dict(), filepath)


def is_multidata(dataB):
    return isinstance(dataB, list) or isinstance(dataB, tuple)


def unpack_data(dataB, device='cuda'):
    # dataB :: (Tensor, Idx) | [(Tensor, Idx)]
    """ Unpacks the data batch object in an appropriate manner to extract data """
    if is_multidata(dataB):
        if torch.is_tensor(dataB[0]):
            if torch.is_tensor(dataB[1]):
                return dataB[0].to(device)  # mnist, svhn, cubI
            elif is_multidata(dataB[1]):
                return dataB[0].to(device), dataB[1][0].to(device)  # cubISft
            else:
                raise RuntimeError('Invalid data format {} -- check your dataloader!'.format(type(dataB[1])))

        elif is_multidata(dataB[0]):
            return [d.to(device) for d in list(zip(*dataB))[0]]  # mnist-svhn, cubIS
        else:
            raise RuntimeError('Invalid data format {} -- check your dataloader!'.format(type(dataB[0])))
    elif torch.is_tensor(dataB):
        return dataB.to(device)
    else:
        raise RuntimeError('Invalid data format {} -- check your dataloader!'.format(type(dataB)))

def unpack_data_polymnist(data, device='cuda'):
    data_nolabel = data[0]
    n_idxs = len(data_nolabel)
    return [data_nolabel[idx].to(device) for idx in range(n_idxs)], data[1].to(device)

def unpack_data_epures(data, device='cuda'):
    n_idxs = len(data)
    return [data[idx].to(device) for idx in range(n_idxs)],

# def unpack_data_biked(data, device = 'cuda'):
#     component_names = ['crank', 'frame', 'handle', 'saddle', 'wheel']
#     return [data[c].to(device) for c in component_names]
def unpack_data_biked(data, device = 'cuda'):
    # component_names = ['m0', 'm1', 'm2', 'm3', 'm4']
    return [d[0].to(device) for d in data]

def unpack_data(data, device = 'cuda'):
    # component_names = ['m0', 'm1', 'm2', 'm3', 'm4']
    return [d[0].to(device) for d in data]
    
def get_10_polyMNIST_samples(svhnmnist, num_testing_images, device):
    samples = []
    for i in range(10):
        while True:
            imgs, target = svhnmnist.__getitem__(random.randint(0, num_testing_images - 1))
            img_1, img_2, img_3, img_4, img_5 = imgs
            if target == i:
                img_1 = img_1.to(device)
                img_2 = img_2.to(device)
                img_3 = img_3.to(device)
                img_4 = img_4.to(device)
                img_5 = img_5.to(device)
                samples.append((img_1, img_2, img_3, img_4, img_5, target))
                break
    outputs = []
    for mod in range(5):
        outputs_mod = [samples[digit][mod] for digit in range(10)]
        outputs.append(torch.stack(outputs_mod, dim=0))
    return outputs


def get_mean(d, K=100):
    """
    Extract the `mean` parameter for given distribution.
    If attribute not available, estimate from samples.
    """
    try:
        mean = d.mean
    except NotImplementedError:
        samples = d.rsample(torch.Size([K]))
        mean = samples.mean(0)
    return mean


def log_mean_exp(value, dim=0, keepdim=False):
    return torch.logsumexp(value, dim, keepdim=keepdim) - math.log(value.size(dim))


def kl_divergence(d1, d2, K=100):
    """Computes closed-form KL if available, else computes a MC estimate."""
    if (type(d1), type(d2)) in torch.distributions.kl._KL_REGISTRY:
        return torch.distributions.kl_divergence(d1, d2)
    else:
        samples = d1.rsample(torch.Size([K]))
        return (d1.log_prob(samples) - d2.log_prob(samples)).mean(0)


def pdist(sample_1, sample_2, eps=1e-5):
    """Compute the matrix of all squared pairwise distances. Code
    adapted from the torch-two-sample library (added batching).
    You can find the original implementation of this function here:
    https://github.com/josipd/torch-two-sample/blob/master/torch_two_sample/util.py

    Arguments
    ---------
    sample_1 : torch.Tensor or Variable
        The first sample, should be of shape ``(batch_size, n_1, d)``.
    sample_2 : torch.Tensor or Variable
        The second sample, should be of shape ``(batch_size, n_2, d)``.
    norm : float
        The l_p norm to be used.
    batched : bool
        whether data is batched

    Returns
    -------
    torch.Tensor or Variable
        Matrix of shape (batch_size, n_1, n_2). The [i, j]-th entry is equal to
        ``|| sample_1[i, :] - sample_2[j, :] ||_p``."""
    if len(sample_1.shape) == 2:
        sample_1, sample_2 = sample_1.unsqueeze(0), sample_2.unsqueeze(0)
    B, n_1, n_2 = sample_1.size(0), sample_1.size(1), sample_2.size(1)
    norms_1 = torch.sum(sample_1 ** 2, dim=-1, keepdim=True)
    norms_2 = torch.sum(sample_2 ** 2, dim=-1, keepdim=True)
    norms = (norms_1.expand(B, n_1, n_2)
             + norms_2.transpose(1, 2).expand(B, n_1, n_2))
    distances_squared = norms - 2 * sample_1.matmul(sample_2.transpose(1, 2))
    return torch.sqrt(eps + torch.abs(distances_squared)).squeeze()  # batch x K x latent


def NN_lookup(emb_h, emb, data):
    indices = pdist(emb.to(emb_h.device), emb_h).argmin(dim=0)
    # indices = torch.tensor(cosine_similarity(emb, emb_h.cpu().numpy()).argmax(0)).to(emb_h.device).squeeze()
    return data[indices]


class FakeCategorical(dist.Distribution):
    support = dist.constraints.real
    has_rsample = True

    def __init__(self, locs):
        self.logits = locs
        self._batch_shape = self.logits.shape

    @property
    def mean(self):
        return self.logits

    def sample(self, sample_shape=torch.Size()):
        with torch.no_grad():
            return self.rsample(sample_shape)

    def rsample(self, sample_shape=torch.Size()):
        return self.logits.expand([*sample_shape, *self.logits.shape]).contiguous()

    def log_prob(self, value):
        # value of shape (K, B, D)
        lpx_z = -F.cross_entropy(input=self.logits.view(-1, self.logits.size(-1)),
                                 target=value.expand(self.logits.size()[:-1]).long().view(-1),
                                 reduction='none',
                                 ignore_index=0)

        return lpx_z.view(*self.logits.shape[:-1])
        # it is inevitable to have the word embedding dimension summed up in
        # cross-entropy loss ($\sum -gt_i \log(p_i)$ with most gt_i = 0, We adopt the
        # operationally equivalence here, which is summing up the sentence dimension
        # in objective.

class NonLinearLatent_Classifier(nn.Module):
    """ Generate latent parameters for SVHN image data. """

    def __init__(self, in_n):
        super(NonLinearLatent_Classifier, self).__init__()
        self.mlp = nn.Sequential(nn.Linear(in_n, 64), nn.ReLU(inplace=True),
                                 nn.Linear(64, 10))

    def forward(self, x):
        return self.mlp(x)
    
    
def assemble_covariance_matrix(mu_list, chol_list, off_diag_coeffs, modalities_dim):
    # Total dimension of the assembled matrix.
    full_dim = sum(modalities_dim)

    # Initialize a matrix with zeros, of shape (batch_size, full_dim, full_dim).
    full_matrix = torch.zeros((mu_list[0].shape[0], full_dim, full_dim))

    # ------------------------------
    # 1. Fill in the diagonal blocks
    # ------------------------------

    start_idx = 0
    for i, dim in enumerate(modalities_dim):
        # For each modality, place its Cholesky diagonal block in the main matrix.
        full_matrix[:, start_idx:start_idx+dim, start_idx:start_idx+dim] = chol_list[i]

        # Move the starting index by the dimension of the current modality to position for the next modality.
        start_idx += dim

    # ----------------------------------------------
    # 2. Calculate the offsets for each modality block
    # This will be helpful in placing off-diagonal blocks
    # ----------------------------------------------

    offsets = [0]  # Starting from the beginning of the matrix.
    for dim in modalities_dim[:-1]:
        offsets.append(offsets[-1] + dim)

    # ----------------------------------------------
    # 3. Extract and place off-diagonal blocks
    # ----------------------------------------------

    start_idx = 0  # Reset starting index for off-diagonal coeffs extraction.
    for i, offset in enumerate(offsets[:-1]):
        # Compute how many elements are needed to fill the lines below the ith block.
        # For visualization, consider the matrix representation with blocks shown as 'x' and unfilled spaces as '-'
        # e.g., for 3 modalities:
        # [x x - - - - - - -]
        # [x x - - - - - - -]
        # [- - x x x - - - -]
        # [- - x x x - - - -]
        # [- - x x x - - - -]
        # [- - - - - x x x x]
        # [- - - - - x x x x]
        # [- - - - - x x x x]
        # [- - - - - x x x x]
        #
        # When on the first block (2x2), we need elements for the next two blocks below it (2x3 and 2x4 respectively).
        end_idx = start_idx + modalities_dim[i] * (full_dim - offset - modalities_dim[i])

        # Extract the block of coefficients for the current modality.
        block = off_diag_coeffs[:, start_idx:end_idx].reshape(mu_list[0].shape[0], modalities_dim[i], -1)

        # Place the transpose of the block in the main matrix to fill the lower triangular elements.
        full_matrix[:, offset+modalities_dim[i]:, offset:offset+modalities_dim[i]] = block.transpose(-2, -1)

        # Move the starting index to end index for the next iteration.
        start_idx = end_idx

    return full_matrix

def assemble_covariance_matrix_corrected(mu_list, sigma_list, off_diag_coeffs, modalities_dim, epsilon=0.9, delta=1e-6):
    """
    Assembles the covariance matrix for a multimodal VAE, ensuring symmetry and positive definiteness.
    
    Parameters:
    - mu_list: List of tensors, each of shape (batch_size, dim_k), mean vectors from modality encoders.
    - sigma_list: List of tensors, each of shape (batch_size, dim_k, dim_k), diagonal covariance matrices from modality encoders.
    - off_diag_coeffs: Tensor of shape (batch_size, num_off_diag_elements), output from the global encoder.
    - modalities_dim: List of ints, dimensions of each modality.
    - epsilon: Scalar or Tensor of shape (total_dim,), with values less than 1.
    - delta: Small positive scalar to prevent division by zero.

    Returns:
    - covariance_matrix: Tensor of shape (batch_size, total_dim, total_dim), the assembled covariance matrix.
    """
    # Total dimension of the assembled matrix
    total_dim = sum(modalities_dim)
    batch_size = mu_list[0].shape[0]
    device = mu_list[0].device

    # 1. Assemble Lambda, the big diagonal matrix from sigma_list
    # Extract diagonal elements from each sigma matrix
    sigma_diags = [torch.diagonal(sigma, dim1=-2, dim2=-1) for sigma in sigma_list]  # Each of shape (batch_size, dim_k)
    
    # Concatenate diagonals to form Lambda_diag
    v = torch.cat(sigma_diags, dim=1)  # Shape: (batch_size, total_dim)

    # 2. Assemble M from off_diag_coeffs
    # Initialize M with zeros
    M = torch.zeros((batch_size, total_dim, total_dim), device=device)

    # Compute start and end indices for each modality
    start_indices = []
    end_indices = []
    start = 0
    for dim in modalities_dim:
        start_indices.append(start)
        end = start + dim
        end_indices.append(end)
        start = end

    # Prepare to fill M
    num_modalities = len(modalities_dim)
    off_diag_block_sizes = []
    modality_pairs = []
    for i in range(1, num_modalities):
        for j in range(i):
            block_size = modalities_dim[i] * modalities_dim[j]
            off_diag_block_sizes.append(block_size)
            modality_pairs.append((i, j))

    # Compute cumulative sum to get offsets
    off_diag_block_starts = [0]
    for size in off_diag_block_sizes:
        off_diag_block_starts.append(off_diag_block_starts[-1] + size)
    off_diag_block_starts = off_diag_block_starts[:-1]  # Exclude the last cumulative sum

    # Fill M with off-diagonal blocks
    for block_idx, (i, j) in enumerate(modality_pairs):
        start = off_diag_block_starts[block_idx]
        end = start + off_diag_block_sizes[block_idx]
        # Extract the block of coefficients
        block_coeffs = off_diag_coeffs[:, start:end]  # Shape: (batch_size, block_size)
        # Reshape to (batch_size, modalities_dim[i], modalities_dim[j])
        block_coeffs = block_coeffs.view(batch_size, modalities_dim[i], modalities_dim[j])
        # Place in M at positions (i, j) and (j, i) to ensure symmetry
        M[:, start_indices[i]:end_indices[i], start_indices[j]:end_indices[j]] = block_coeffs
        M[:, start_indices[j]:end_indices[j], start_indices[i]:end_indices[i]] = block_coeffs.transpose(1, 2)

    # Ensure M is symmetric (should already be symmetric due to the above step)
    # M = (M + M.transpose(1, 2)) / 2

    # 3. Compute s_i = sum_{j != i} |M_{ij}|
    s = torch.sum(torch.abs(M), dim=2) - torch.abs(torch.diagonal(M, dim1=1, dim2=2))
    s = s + delta  # Add delta to prevent division by zero

    # 4. Compute alpha_i
    if isinstance(epsilon, float) or isinstance(epsilon, int):
        epsilon = torch.full_like(v, epsilon)
    else:
        epsilon = epsilon.to(device)

    alpha = torch.minimum(torch.ones_like(s), (v * epsilon) / s)  # Shape: (batch_size, total_dim)

    # 5. Compute alpha_{ij} = sqrt(alpha_i * alpha_j)
    alpha_i_sqrt = torch.sqrt(alpha)
    alpha_matrix = alpha_i_sqrt.unsqueeze(2) * alpha_i_sqrt.unsqueeze(1)  # Shape: (batch_size, total_dim, total_dim)

    # 6. Scale M symmetrically
    M_adjusted = M * alpha_matrix

    # 7. Construct the covariance matrix
    covariance_matrix = torch.diag_embed(v) + M_adjusted  # Shape: (batch_size, total_dim, total_dim)

    return covariance_matrix

def sample_generalized_hyperbolic(mu, scale_tril, n_samples=1):
    """
    Samples from a generalized hyperbolic distribution parameterized either by batched means and
    scale_trils or by single mean and scale_tril for multiple samples.

    Parameters:
    - mu (torch.Tensor): Mean of the distribution; could be [dimensions] or [batch_size, dimensions].
    - scale_tril (torch.Tensor): Cholesky decomposition of the covariance matrix; could be
      [dimensions, dimensions] or [batch_size, dimensions, dimensions].
    - n_samples (int): Number of samples to generate per batch element.

    Returns:
    - samples (torch.Tensor): Samples generated from the distribution; shape [n_samples, batch_size, dimensions]
      if batched input, or [n_samples, dimensions] if single input.
    """

    # Check if the input is batched
    if mu.dim() == 1:
        # Input is not batched, expand dimensions to simulate batch size of 1
        mu = mu.unsqueeze(0)
        scale_tril = scale_tril.unsqueeze(0)

    batch_size, dimensions = mu.shape

    # Expand W to match the batch size and sample size, [n_samples, batch_size, 1]
    w = Exponential(1.0).sample((n_samples, batch_size, 1)).to(mu.device)

    # Sampling from the standard multivariate normal distribution for each batch
    x = MultivariateNormal(torch.zeros(dimensions, device=mu.device), scale_tril=scale_tril).rsample((n_samples,))

    # Calculating samples
    samples = torch.sqrt(w) * x + w * mu.unsqueeze(0)

    if mu.shape[0] == 1:
        # If the original input was not batched, remove the batch dimension
        samples = samples.squeeze(1)

    return samples


def set_seed(seed):
    """Set random seeds for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def save_checkpoint(model, optimizer, epoch, metrics, filepath):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics,
        'model_name': model.modelName if hasattr(model, 'modelName') else 'unknown'
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")


def load_checkpoint(filepath, model=None, optimizer=None):
    """Load model checkpoint"""
    checkpoint = torch.load(filepath)
    
    if model is not None:
        model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def count_parameters(model):
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def plot_training_curves(history, save_path=None):
    """Plot training curves from history"""
    epochs = len(history['train_loss'])
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Loss plot
    axes[0].plot(range(epochs), history['train_loss'], label='Train')
    axes[0].plot(range(epochs), history['val_loss'], label='Val')
    axes[0].set_xlabel('Epochs')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Reconstruction plot
    axes[1].plot(range(epochs), history['train_recon'], label='Train')
    axes[1].plot(range(epochs), history['val_recon'], label='Val')
    axes[1].set_xlabel('Epochs')
    axes[1].set_ylabel('Reconstruction Loss')
    axes[1].set_title('Reconstruction Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    # KL divergence plot
    axes[2].plot(range(epochs), history['train_kl'], label='Train')
    axes[2].plot(range(epochs), history['val_kl'], label='Val')
    axes[2].set_xlabel('Epochs')
    axes[2].set_ylabel('KL Divergence')
    axes[2].set_title('KL Divergence')
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_modalities(modalities, n_images=5, save_path=None):
    """
    Plot a grid of n_images x n_modalities to compare modalities
    
    Args:
        modalities: List of tensors, each with shape [batch_size, C, H, W]
        n_images: Number of images to display from each modality
    """
    n_modalities = len(modalities)
    fig, axes = plt.subplots(n_images, n_modalities, figsize=(n_modalities * 2, n_images * 2))
    
    # Handle single image case
    if n_images == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(n_images):
        for j in range(n_modalities):
            ax = axes[i][j] if n_images > 1 else axes[j]
            
            # Extract image
            img = modalities[j][i].detach().cpu()
            
            # Handle different number of channels
            if img.shape[0] == 1:  # Grayscale
                img = img.squeeze(0)
                ax.imshow(img, cmap='gray')
            else:  # RGB
                img = img.permute(1, 2, 0)
                img = torch.clamp(img, 0, 1)
                ax.imshow(img)
            
            ax.axis('off')
            
            if i == 0:
                ax.set_title(f'Modality {j+1}')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def plot_conditional_generation(condition, generated, n_samples=4, save_path=None):
    """
    Plot conditional generation results
    
    Args:
        condition: List of condition tensors
        generated: List of lists of generated samples
        n_samples: Number of samples to show per condition
    """
    n_conditions = len(condition)
    n_modalities = len(generated[0]) if generated else 0
    
    fig, axes = plt.subplots(n_samples + 1, n_conditions, 
                            figsize=(n_conditions * 2, (n_samples + 1) * 2))
    
    # Handle single row/column cases
    if n_samples + 1 == 1:
        axes = axes.reshape(1, -1)
    if n_conditions == 1:
        axes = axes.reshape(-1, 1)
    
    for i in range(n_conditions):
        # Plot condition
        ax = axes[0, i]
        img = condition[i][0].detach().cpu()
        
        if img.shape[0] == 1:
            ax.imshow(img.squeeze(0), cmap='gray')
        else:
            ax.imshow(img.permute(1, 2, 0))
        
        ax.set_title(f'Condition {i+1}')
        ax.axis('off')
        
        # Plot generated samples
        for k in range(n_samples):
            ax = axes[k + 1, i]
            if i < len(generated) and k < len(generated[i]):
                img = generated[i][k][0].detach().cpu()
                
                if img.shape[0] == 1:
                    ax.imshow(img.squeeze(0), cmap='gray')
                else:
                    ax.imshow(img.permute(1, 2, 0))
            
            ax.axis('off')
            if i == 0:
                ax.set_ylabel(f'Sample {k+1}', rotation=90)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=100, bbox_inches='tight')
        plt.close()
    else:
        plt.show()


def save_generated_images(images, save_dir, prefix='img', format='png'):
    """
    Save generated images to directory
    
    Args:
        images: Tensor of shape [N, C, H, W]
        save_dir: Directory to save images
        prefix: Prefix for image filenames
        format: Image format
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    for i, img in enumerate(images):
        filename = save_dir / f"{prefix}_{i:04d}.{format}"
        save_image(img, filename)


def create_experiment_log(config, log_dir):
    """Create experiment log with configuration and metadata"""
    log_info = {
        'timestamp': datetime.now().isoformat(),
        'config': config,
        'log_dir': str(log_dir),
        'git_hash': get_git_hash(),
        'pytorch_version': torch.__version__,
        'cuda_available': torch.cuda.is_available(),
        'cuda_device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    }
    
    log_path = Path(log_dir) / 'experiment_info.json'
    with open(log_path, 'w') as f:
        json.dump(log_info, f, indent=4)
    
    return log_info


def get_git_hash():
    """Get current git commit hash"""
    try:
        import subprocess
        return subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()
    except:
        return 'unknown'


class EarlyStopping:
    """Early stopping helper"""
    def __init__(self, patience=10, min_delta=0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
        elif self.mode == 'min':
            if score < self.best_score - self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
        else:  # mode == 'max'
            if score > self.best_score + self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
                if self.counter >= self.patience:
                    self.early_stop = True
        
        return self.early_stop


def warmup_lr(epoch, warmup_epochs, base_lr, target_lr):
    """Calculate learning rate with warmup"""
    if epoch < warmup_epochs:
        return base_lr + (target_lr - base_lr) * (epoch / warmup_epochs)
    return target_lr


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_device():
    """Get the best available device"""
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def move_to_device(data, device):
    """Move data to device, handling different data structures"""
    if isinstance(data, torch.Tensor):
        return data.to(device)
    elif isinstance(data, (list, tuple)):
        return [move_to_device(d, device) for d in data]
    elif isinstance(data, dict):
        return {k: move_to_device(v, device) for k, v in data.items()}
    else:
        return data


def get_ccoh(model, loader, clfs, n_iter = 1):
    accuracies = []
    # ssims = []
    it = 0
    for test_data,conditional_labels in tqdm(iter(loader)):
        it+=1
        for i in range(5):
            for j in range(5):
                label_classif = clfs[i](test_data[j]).argmax(1)
                cond_gen_ij = model.conditional_generate(test_data[j].to(device), i,j , n_sample=1)
                cond_gen_ij = cond_gen_ij.cpu()

                # ssims.append(ssim(test_data[j].numpy(),cond_gen_ij.detach().cpu().numpy() , channel_axis =1, data_range = 255.))

                generated_classif= clfs[i](cond_gen_ij).argmax(1)
                # First, find where the classifier correctly classifies the test data
                correct_classif = label_classif == conditional_labels

                # Then, filter out the correct classifications from the generated classifications
                correct_generated_classif = generated_classif[correct_classif]

                # Finally, filter out the labels for the correctly classified instances
                correct_conditional_labels = conditional_labels[correct_classif]

                # Now, calculate the accuracy: the ratio of correct generations among these instances
                accuracy = (correct_generated_classif == correct_conditional_labels).float().mean()
                accuracies.append(accuracy)
        if it==n_iter:
            break      
    accuracies_list = [t. item() for t in accuracies if not np.isnan(t)]
    return round(np.mean(accuracies_list),2)




def save_cross_generations(cross_generations, save_path):
    """
    Plot and save a 5x5 grid of cross-generated images.

    Args:
        cross_generations (list of lists): A 5x5 nested list where each element is a torch.Tensor 
                                           of shape [1, 3, 28, 28], located on GPU.
        save_path (str): The file path where the grid image will be saved.
    """
    # Initialize a 5x5 grid to store the images
    grid = []
    for row in cross_generations:
        row_images = torch.cat([img.squeeze(0).cpu() for img in row], dim=2)  # Concatenate images in the row
        grid.append(row_images)

    # Combine rows into one big grid
    full_grid = torch.cat(grid, dim=1)

    # Use make_grid to arrange the grid
    grid_image = make_grid(full_grid.unsqueeze(0), nrow=1, padding=2, normalize=False).permute(1, 2, 0)

    # Plot the grid using matplotlib
    plt.figure(figsize=(10, 10))
    plt.imshow(grid_image)
    plt.axis("off")
    plt.title("Cross-Generation Results")

    # Save the grid image
    plt.savefig(save_path, bbox_inches="tight")
    # plt.show()
    plt.close()

    print(f"Cross-generation grid saved to {save_path}")


def save_unconditional_generations(unconditional_generations, save_path, biked=False):
    """
    Create and save a grid for unconditional generations.

    Args:
        unconditional_generations (list of torch.Tensor): A list of 6 tensors, 
            each of shape [N, C, resolution, resolution].
        save_path (str): The file path to save the resulting image.
        biked (bool): Whether we are in BIKED mode (grayscale + superposition).
    """
    generations = [torch.mean(gen.cpu(), dim=1, keepdim=True) for gen in unconditional_generations]

    if biked:
        # Create the superposition
        superposition = torch.stack(generations, dim=0).sum(dim=0)
        all_generations = generations + [superposition]  # 7 columns
        cmap = "gray"
        title = "Unconditional Generations (5 components + superposition)"
    else:
        all_generations = generations  # Only 6 columns
        cmap = None
        title = "Unconditional Generations (5 components)"

    # Build grids
    grids = []
    for tensor in all_generations:
        tensor = tensor.view(-1, 1, tensor.shape[-2], tensor.shape[-1])
        grid = make_grid(tensor, nrow=1, padding=2, normalize=False)
        grids.append(grid)

    # Concatenate into single image
    full_grid = torch.cat(grids, dim=2)
    full_grid_image = full_grid.permute(1, 2, 0).numpy()

    # Plot & save
    plt.figure(figsize=(len(all_generations), len(unconditional_generations[0]) * 2))
    plt.imshow(full_grid_image, cmap=cmap, vmin=0, vmax=full_grid_image.max())
    plt.axis("off")
    plt.title(title)
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()

    print(f"Unconditional generation grid saved to {save_path}")



def train(model, dataloader, optimizer, epochs, beta, log_path, compute_elbo , 
          l1=False, log_interval=1, ccoh_freq = None, biked = False, clfs=None, device='cpu'):
    
    
    model.train()
    
    writer = SummaryWriter(log_path)
    mean_losses = []
    mean_log_px_zs = []
    mean_divs = []
    
    epochs_time = []
    for epoch in range(epochs):
        # start_time = time.time()  # Record start time
        # Lists to store metrics per batch in the current epoch
        batch_losses = []
        batch_log_px_zs = []
        batch_divs = []

        for dataT  in iter(dataloader):
            data = [d.to(device) for d in dataT[0]]
            # data = unpack_data_biked(dataT)
            model(data)
            elbo, log_px_z, div = compute_elbo(model, data, beta,l1=l1)
            loss = -elbo
            # print('inside train function loss shape', loss.shape)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Store the metrics for the current batch
            batch_losses.append(loss.item())

            batch_log_px_zs.append(log_px_z.item())
            batch_divs.append(div.item())
            # break
        # end_time = time.time()  # Record end time
        # elapsed_time = end_time - start_time  # Compute elapsed time
        # print(f"Time taken: {elapsed_time:.4f} seconds")
        epochs_time.append(elapsed_time)
        
        
        # Compute the mean values for the current epoch and store them
        mean_losses.append(sum(batch_losses) / len(batch_losses))
        mean_log_px_zs.append(sum(batch_log_px_zs) / len(batch_log_px_zs))
        mean_divs.append(sum(batch_divs) / len(batch_divs))
        
        
  
        # Log metrics to TensorBoard
        if epoch % log_interval == 0:  # Log every 'log_interval' epochs
            writer.add_scalar('Loss/train', mean_losses[-1], epoch)
            writer.add_scalar('log p(x|z)/train', mean_log_px_zs[-1], epoch)
            writer.add_scalar('DIV/train', mean_divs[-1], epoch)
            if not biked and clfs != None:
                ccoh = get_ccoh(model, test_loader, clfs, n_iter = 1)
                writer.add_scalar('Cross_coherence/train', ccoh, epoch)
        if not epoch %10 or epoch==epochs-1:#(epoch!=0 and not epoch %10) or epoch==epochs-1:
            recons_mat = model.self_and_cross_modal_generation([d[:1].to(device) for d in data])
            save_cross_generations(recons_mat, os.path.join(log_path, f'cross_gen_epoch_{epoch}'))
            generation = model.generate_for_calculating_unconditional_coherence(20)
            save_unconditional_generations(generation, os.path.join(log_path, f'uncond_gen_{epoch}'), biked=biked)
            
        if not epoch %50 or epoch==epochs-1:
            model_save_path = os.path.join(log_path, f'model_state_dict_{epoch}.pt')
            torch.save(model.state_dict(), model_save_path)

    mean_epoch_time = sum(epochs_time)/len(epochs_time)
    print('mean_epoch_time', mean_epoch_time)
    writer.add_scalar('mean_epoch_time', mean_epoch_time)
    writer.close()
    
    return mean_epoch_time, mean_losses, mean_log_px_zs, mean_divs
