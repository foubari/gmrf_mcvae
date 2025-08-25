#!/usr/bin/env python
"""
Training script for GMRF MVAE models (Biked or PolyMNIST experiments)
"""

# Standard library imports
import os
import argparse
from datetime import datetime
import time

# Third-party library imports
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from skimage.metrics import structural_similarity as ssim
from torch.distributions import MultivariateNormal
from torch.utils.tensorboard import SummaryWriter
from torchvision.utils import save_image
from tqdm import tqdm

# Local application/library specific imports
from objectives import compute_elbo_dist as compute_elbo
from utils import Constants, initialize_weights, unpack_data
from test_functions_torch import calculate_fid_routine
from utils import (
    get_ccoh, count_parameters, save_cross_generations, 
    save_unconditional_generations, create_log_dir, train
)


class Config:
    """Configuration class for training parameters"""
    def __init__(self):
        # Experiment selection
        self.experiment = 'polymnist'  # 'biked' or 'polymnist'
        
        # Model parameters
        self.latent_dim = 4
        self.hidden_dim = 128
        self.n_layers = 2
        self.diagonal_transf = 'softplus'  # 'exp', 'relu', 'softplus'
        self.reduced_diag = False
        self.centered = False
        
        # Training parameters
        self.lr = 0.0005
        self.batch_size = 256
        self.epochs = 1
        self.beta = 0.0001
        self.l1 = False
        self.is_mmd = False
        self.custom = True
        
        # System parameters
        self.num_workers = 4
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.seed = 0
        
        # Paths
        self.project_path = '../'
        self.tmpdir = '../data'
        self.inception_module_path = '/NAS/USERS/e020199/BOMRGD/phd_fouad/mrf_mvae_project/data/pt_inception-2015-12-05-6726825d.pth'
        
        # Training options
        self.ccoh_freq = None
        
        # Data parameters
        self.resolution = 64
        self.n_channels = 3


class Params:
    """Legacy params class for model compatibility"""
    def __init__(self, config):
        self.latent_dim = config.latent_dim
        self.diagonal_transf = config.diagonal_transf
        self.tmpdir = config.tmpdir
        self.hidden_dim = config.hidden_dim
        self.n_layers = config.n_layers
        self.device = config.device
        self.reduced_diag = config.reduced_diag
        self.centered = config.centered
        self.inception_module_path = config.inception_module_path


def load_classifiers(config):
    """Load pretrained classifiers for PolyMNIST experiment"""
    if config.experiment != 'polymnist':
        return None
    
    from models.clf_polyMNIST import ClfImg
    
    clfs = []
    def load_clf(path):
        clf = ClfImg()
        clf.load_state_dict(torch.load(path))
        return clf
    
    model_suffixes = ['m0', 'm1', 'm2', 'm3', 'm4']
    for suffix in model_suffixes:
        path = f'../data/pretrained_img_to_digit_clf_{suffix}'
        clfs.append(load_clf(path))
    
    return clfs


def setup_model(config):
    """Initialize the model based on experiment type"""
    params = Params(config)
    
    if config.experiment == 'biked':
        from models.gmrf_mvae_biked import Biked_GMMVAE
        model = Biked_GMMVAE(params).to(config.device)
    else:  # polymnist
        from models.gmrf_mvae_polymnist import POLYMNIST_GMMVAE
        model = POLYMNIST_GMMVAE(params).to(config.device)
    
    return model, params


def main(args):
    """Main training function"""
    # Create config
    config = Config()
    
    # Override config with command line arguments
    if args.experiment:
        config.experiment = args.experiment
    if args.epochs:
        config.epochs = args.epochs
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.lr:
        config.lr = args.lr
    if args.beta:
        config.beta = args.beta
    if args.latent_dim:
        config.latent_dim = args.latent_dim
    if args.hidden_dim:
        config.hidden_dim = args.hidden_dim
    if args.n_layers:
        config.n_layers = args.n_layers
    if args.diagonal_transf:
        config.diagonal_transf = args.diagonal_transf
    if args.num_workers:
        config.num_workers = args.num_workers
    if args.seed:
        config.seed = args.seed
    
    # Set random seeds
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    
    print(f"Running {config.experiment} experiment")
    print(f"Device: {config.device}")
    
    # Setup model
    model, params = setup_model(config)
    
    # Get data loaders
    train_loader, test_loader = model.getDataLoaders(
        batch_size=config.batch_size, 
        num_workers=config.num_workers, 
        pin_memory=False
    )
    
    # Setup optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=config.lr)
    
    # Create log directory
    log_path = create_log_dir(
        config.project_path, 
        config.epochs, 
        config.beta, 
        config.latent_dim, 
        config.n_layers, 
        config.hidden_dim, 
        config.diagonal_transf, 
        l1=config.l1, 
        biked=(config.experiment == 'biked')
    )
    
    # Load classifiers if needed
    clfs = load_classifiers(config)
    
    # Train model
    print(f"Starting training for {config.epochs} epochs...")
    mean_epoch_time, mean_losses, mean_log_px_zs, mean_kls = train(
        model, 
        train_loader, 
        optimizer, 
        epochs=config.epochs, 
        beta=config.beta, 
        log_path=log_path, 
        compute_elbo=compute_elbo,
        l1=config.l1, 
        ccoh_freq=config.ccoh_freq, 
        biked=(config.experiment == 'biked'), 
        clfs=clfs, 
        device=config.device
    )
    
    # Save losses
    loss_save_path = os.path.join(log_path, 'losses')
    np.savez(
        loss_save_path,
        mean_losses=mean_losses,
        mean_log_px_zs=mean_log_px_zs,
        mean_kls=mean_kls,
        mean_epoch_time=mean_epoch_time
    )
    
    print(f"Training completed. Results saved to {log_path}")
    
    # Print model parameter count
    print(f"Total parameters in model: {count_parameters(model):,}")
    if hasattr(model, 'modality_vaes'):
        for vae in model.modality_vaes:
            if hasattr(vae, 'modelName'):
                print(f"{vae.modelName}: {count_parameters(vae):,} parameters")
    
    return model, log_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train GMRF MVAE models')
    
    # Experiment selection
    parser.add_argument('--experiment', type=str, choices=['biked', 'polymnist'],
                        help='Choose experiment: biked or polymnist (default: polymnist)')
    
    # Model parameters
    parser.add_argument('--latent_dim', type=int, help='Latent dimension size')
    parser.add_argument('--hidden_dim', type=int, help='Hidden dimension size')
    parser.add_argument('--n_layers', type=int, help='Number of layers')
    parser.add_argument('--diagonal_transf', type=str, 
                        choices=['softplus', 'exp', 'relu'],
                        help='Diagonal transformation function')
    
    # Training parameters
    parser.add_argument('--epochs', type=int, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, help='Batch size')
    parser.add_argument('--lr', type=float, help='Learning rate')
    parser.add_argument('--beta', type=float, help='Beta parameter for VAE loss')
    
    # System parameters
    parser.add_argument('--num_workers', type=int, help='Number of data loader workers')
    parser.add_argument('--seed', type=int, help='Random seed')
    
    args = parser.parse_args()
    
    # Run training
    model, log_path = main(args)