#!/usr/bin/env python
"""
Testing script for GMRF MVAE models (Biked or PolyMNIST experiments)
"""

# Standard library imports
import os
import argparse
from datetime import datetime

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
from test_functions_torch import (
    calculate_fid_routine,
    compute_conditional_ssim,
    get_keypoints_unconditional_gmrf_mvae,
    get_key_points_for_gmrf_mvae,
    compute_wasserstein_distance_keypoints
)
from utils import Constants, initialize_weights, unpack_data_biked


class TestConfig:
    """Configuration class for testing parameters"""
    def __init__(self):
        # Experiment selection
        self.experiment = 'polymnist'  # 'biked' or 'polymnist'
        
        # Model parameters (must match training)
        self.latent_dim = 4
        self.hidden_dim = 128
        self.n_layers = 2
        self.diagonal_transf = 'softplus'
        self.reduced_diag = False
        self.centered = False
        
        # Testing parameters
        self.batch_size = 256
        self.num_workers = 4
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.seed = 0
        
        # Paths
        self.model_path = None  # Must be provided by user
        self.project_path = '../'
        self.tmpdir = '../data'
        self.inception_module_path = '../data/pt_inception-2015-12-05-6726825d.pth'
        
        # Test settings
        self.num_fid_samples = 1000
        self.max_ssim_batches = 10  # Set to None to process all
        self.compute_keypoints = False  # Only for Biked
        self.n_keypoint_gen = 1000  # Number of generations for keypoint metrics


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


def setup_model(config):
    """Initialize the model based on experiment type"""
    params = Params(config)
    
    if config.experiment == 'biked':
        from models.gmrf_mvae_biked import Biked_GMMVAE
        model = Biked_GMMVAE(params).to(config.device)
    else:  # polymnist
        from models.gmrf_mvae_polymnist import POLYMNIST_GMMVAE
        model = POLYMNIST_GMMVAE(params).to(config.device)
    
    # Load model weights
    if not os.path.exists(config.model_path):
        raise FileNotFoundError(f"Model weights not found at {config.model_path}")
    
    print(f"Loading model weights from: {config.model_path}")
    model.load_state_dict(torch.load(config.model_path, map_location=config.device), strict=False)
    model.eval()
    
    return model


def test_ssim(model, test_loader, config):
    """Test conditional SSIM"""
    print("\n" + "="*50)
    print("Computing Conditional SSIM...")
    print("="*50)
    
    results = compute_conditional_ssim(
        model=model,
        test_loader=test_loader,
        device=config.device,
        n_modalities=5,
        use_clamp=True,
        max_batches=config.max_ssim_batches
    )
    
    print(f"Mean SSIM: {results['mean_ssim']:.4f}")
    print(f"Mean Superposed SSIM: {results['mean_ssim_superposed']:.4f}")
    
    return results


def test_fid(model, test_loader, config):
    """Test FID scores"""
    print("\n" + "="*50)
    print("Computing FID Scores...")
    print("="*50)
    
    dataset = 'Biked' if config.experiment == 'biked' else 'PolyMNIST'
    fid_path = f'../fid/{dataset}/'
    datadir = f'../data/{dataset}'
    
    params = Params(config)
    
    mean_fid_randm, mean_fid_condgen, mean_fid_randm_superpos, mean_fid_condgen_superpos = calculate_fid_routine(
        model, 
        test_loader, 
        params, 
        datadir, 
        fid_path, 
        num_fid_samples=config.num_fid_samples, 
        device=config.device, 
        biked=(config.experiment == 'biked')
    )
    
    print(f"Random Generation FID: {mean_fid_randm:.2f}")
    print(f"Conditional Generation FID: {mean_fid_condgen:.2f}")
    print(f"Random Superposition FID: {mean_fid_randm_superpos:.2f}")
    print(f"Conditional Superposition FID: {mean_fid_condgen_superpos:.2f}")
    
    return {
        'fid_random': mean_fid_randm,
        'fid_conditional': mean_fid_condgen,
        'fid_random_superposed': mean_fid_randm_superpos,
        'fid_conditional_superposed': mean_fid_condgen_superpos
    }


def test_keypoints(model, train_loader, test_loader, config):
    """Test keypoint metrics (Biked only)"""
    print("\n" + "="*50)
    print("Computing Keypoint Metrics (Biked only)...")
    print("="*50)
    
    # Unconditional generation keypoints
    print("\nUnconditional Generation Keypoints:")
    key_points_real, key_points_generated = get_keypoints_unconditional_gmrf_mvae(
        model, 
        train_loader, 
        device=config.device, 
        n_gen=config.n_keypoint_gen, 
        use_clamp=True
    )
    
    wd_unconditional = compute_wasserstein_distance_keypoints(key_points_real, key_points_generated)
    print(f"Wasserstein Distance (Unconditional): {wd_unconditional:.4f}")
    
    # Conditional generation keypoints
    print("\nConditional Generation Keypoints:")
    key_points_real_cond, key_points_generated_cond = get_key_points_for_gmrf_mvae(
        model, 
        test_loader, 
        device=config.device, 
        use_clamp=True
    )
    
    wd_conditional = compute_wasserstein_distance_keypoints(key_points_real_cond, key_points_generated_cond)
    print(f"Wasserstein Distance (Conditional): {wd_conditional:.4f}")
    
    return {
        'wd_unconditional': wd_unconditional,
        'wd_conditional': wd_conditional
    }


def main(args):
    """Main testing function"""
    # Create config
    config = TestConfig()
    
    # Override config with command line arguments
    if args.experiment:
        config.experiment = args.experiment
    if args.model_path:
        config.model_path = args.model_path
    else:
        raise ValueError("Model path must be provided using --model_path argument")
    
    if args.batch_size:
        config.batch_size = args.batch_size
    if args.num_workers:
        config.num_workers = args.num_workers
    if args.latent_dim:
        config.latent_dim = args.latent_dim
    if args.hidden_dim:
        config.hidden_dim = args.hidden_dim
    if args.n_layers:
        config.n_layers = args.n_layers
    if args.diagonal_transf:
        config.diagonal_transf = args.diagonal_transf
    if args.num_fid_samples:
        config.num_fid_samples = args.num_fid_samples
    if args.max_ssim_batches:
        config.max_ssim_batches = args.max_ssim_batches
    if args.inception_path:
        config.inception_module_path = args.inception_path
    if args.seed:
        config.seed = args.seed
    
    # Set compute_keypoints based on experiment
    config.compute_keypoints = args.compute_keypoints and (config.experiment == 'biked')
    
    # Set random seed
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    
    print(f"Testing {config.experiment} experiment")
    print(f"Device: {config.device}")
    print(f"Model path: {config.model_path}")
    
    # Setup model
    model = setup_model(config)
    
    # Get data loaders
    batch_size_ssim = 16  # Smaller batch size for SSIM computation
    train_loader, test_loader = model.getDataLoaders(
        batch_size=config.batch_size, 
        num_workers=config.num_workers, 
        pin_memory=False
    )
    
    # For SSIM, we need smaller batch size
    _, test_loader_ssim = model.getDataLoaders(
        batch_size=batch_size_ssim, 
        num_workers=config.num_workers, 
        pin_memory=False
    )
    
    all_results = {}
    
    # Run SSIM tests
    if args.test_ssim:
        ssim_results = test_ssim(model, test_loader_ssim, config)
        all_results['ssim'] = ssim_results
    
    # Run FID tests
    if args.test_fid:
        fid_results = test_fid(model, test_loader, config)
        all_results['fid'] = fid_results
    
    # Run keypoint tests (Biked only)
    if config.compute_keypoints:
        if config.experiment != 'biked':
            print("\nWarning: Keypoint metrics are only available for Biked experiment. Skipping...")
        else:
            keypoint_results = test_keypoints(model, train_loader, test_loader, config)
            all_results['keypoints'] = keypoint_results
    
    # Print summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    
    if 'ssim' in all_results:
        print(f"SSIM: {all_results['ssim']['mean_ssim']:.4f}")
        print(f"SSIM Superposed: {all_results['ssim']['mean_ssim_superposed']:.4f}")
    
    if 'fid' in all_results:
        print(f"FID Random: {all_results['fid']['fid_random']:.2f}")
        print(f"FID Conditional: {all_results['fid']['fid_conditional']:.2f}")
        print(f"FID Random Superposed: {all_results['fid']['fid_random_superposed']:.2f}")
        print(f"FID Conditional Superposed: {all_results['fid']['fid_conditional_superposed']:.2f}")
    
    if 'keypoints' in all_results:
        print(f"Wasserstein Distance (Unconditional): {all_results['keypoints']['wd_unconditional']:.4f}")
        print(f"Wasserstein Distance (Conditional): {all_results['keypoints']['wd_conditional']:.4f}")
    
    # Save results if requested
    if args.save_results:
        results_path = args.save_results
        np.savez(results_path, **all_results)
        print(f"\nResults saved to: {results_path}")
    
    return all_results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Test GMRF MVAE models')
    
    # Required arguments
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to trained model weights (required)')
    
    # Experiment selection
    parser.add_argument('--experiment', type=str, choices=['biked', 'polymnist'],
                        default='polymnist',
                        help='Choose experiment: biked or polymnist (default: polymnist)')
    
    # Model parameters (must match training)
    parser.add_argument('--latent_dim', type=int, help='Latent dimension size')
    parser.add_argument('--hidden_dim', type=int, help='Hidden dimension size')
    parser.add_argument('--n_layers', type=int, help='Number of layers')
    parser.add_argument('--diagonal_transf', type=str,
                        choices=['softplus', 'exp', 'relu'],
                        help='Diagonal transformation function')
    
    # Testing parameters
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size for testing')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    parser.add_argument('--num_fid_samples', type=int, default=1000,
                        help='Number of samples for FID computation')
    parser.add_argument('--max_ssim_batches', type=int, default=10,
                        help='Maximum batches for SSIM computation (None for all)')
    parser.add_argument('--inception_path', type=str,
                        help='Path to inception model weights')
    
    # Test selection
    parser.add_argument('--test_ssim', action='store_true', default=True,
                        help='Compute SSIM metrics')
    parser.add_argument('--test_fid', action='store_true', default=True,
                        help='Compute FID scores')
    parser.add_argument('--compute_keypoints', action='store_true', default=False,
                        help='Compute keypoint metrics (Biked only)')
    
    # Other options
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')
    parser.add_argument('--save_results', type=str,
                        help='Path to save test results (.npz file)')
    
    args = parser.parse_args()
    
    # Run testing
    results = main(args)