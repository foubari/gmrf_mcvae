# Multi-Component VAE with Gaussian Markov Random Field (GMRF MCVAE)

## Abstract

Multi-component datasets with intricate dependencies, like industrial assemblies or multi-modal imaging, challenge current generative modeling techniques. Existing Multi-component Variational AutoEncoders typically rely on simplified aggregation strategies, neglecting critical nuances and consequently compromising structural coherence across generated components. To explicitly address this gap, we introduce the Gaussian Markov Random Field Multi-Component Variational AutoEncoder, a novel generative framework embedding Gaussian Markov Random Fields into both prior and posterior distributions. This design choice explicitly models cross-component relationships, enabling richer representation and faithful reproduction of complex interactions. Empirically, our GMRF MCVAE achieves state-of-the-art performance on a synthetic Copula dataset specifically constructed to evaluate intricate component relationships, demonstrates competitive results on the PolyMNIST benchmark, and significantly enhances structural coherence on the real-world BIKED dataset. Our results indicate that the GMRF MCVAE is especially suited for practical applications demanding robust and realistic modeling of multi-component coherence.

## Overview

This repository contains the implementation of GMRF MCVAE, a novel multi-component variational autoencoder that uses Gaussian Markov Random Fields to model complex dependencies between components. The model is evaluated on two main datasets:

- **PolyMNIST**: A multi-modal MNIST dataset where each sample consists of 5 different views of the same digit
- **BIKED**: A real-world dataset of bicycle designs with 5 structural components (saddle, frame, crank, wheels, handlebars)

## Repository Structure

```
.
├── data/                           # Data directory (download required)
│   ├── Biked/                     # BIKED dataset
│   ├── PolyMNIST/                 # PolyMNIST dataset
│   ├── pretrained_img_to_digit_clf_m0-m4  # Pre-trained classifiers for PolyMNIST
│   └── pt_inception-2015-12-05-6726825d.pth  # Inception model for FID
│
└── src/                           # Source code
    ├── train_models_gmrf.py       # Training script
    ├── test_models_gmrf.py        # Testing script
    ├── datasets.py                # Dataset loaders
    ├── objectives.py              # Loss functions and ELBO
    ├── test_functions_torch.py    # Testing utilities (FID, SSIM, etc.)
    ├── utils.py                   # General utilities
    ├── fid/                       # FID computation utilities
    └── models/                    # Model architectures
        ├── gmrf_mvae.py           # Base GMRF MCVAE
        ├── gmrf_mvae_polymnist.py # PolyMNIST-specific model
        ├── gmrf_mvae_biked.py     # BIKED-specific model
        ├── cov_model.py           # Covariance matrix construction
        └── clf_polyMNIST.py       # Classifier for PolyMNIST evaluation
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/gmrf-mcvae.git
cd gmrf-mcvae
```

2. Install dependencies:
```bash
pip install torch torchvision numpy matplotlib scikit-image tqdm tensorboard
```

3. Download the data:
```bash
# Download the data archive (link will be provided)
wget [DOWNLOAD_LINK] -O data.zip

# Extract to the data directory
unzip data.zip -d ./

# Verify the structure
ls data/
# Should show: Biked  PolyMNIST  pretrained_img_to_digit_clf_m0-m4  pt_inception-2015-12-05-6726825d.pth
```

## Usage

### Training

Train GMRF MCVAE on PolyMNIST:
```bash
cd src
python train_models_gmrf.py --experiment polymnist --epochs 100 --batch_size 256
```

Train GMRF MCVAE on BIKED:
```bash
cd src
python train_models_gmrf.py --experiment biked --epochs 100 --batch_size 256
```

#### Training Options
- `--experiment`: Choose dataset ('polymnist' or 'biked')
- `--epochs`: Number of training epochs (default: 1)
- `--batch_size`: Batch size (default: 256)
- `--lr`: Learning rate (default: 0.0005)
- `--beta`: Beta parameter for VAE loss (default: 0.0001)
- `--latent_dim`: Latent dimension size (default: 4)
- `--hidden_dim`: Hidden layer dimension (default: 128)
- `--n_layers`: Number of layers (default: 2)
- `--diagonal_transf`: Transformation function ('softplus', 'exp', 'relu')
- `--num_workers`: Number of data loader workers (default: 4)
- `--seed`: Random seed (default: 0)

### Testing

Test a trained model:
```bash
cd src
python test_models_gmrf.py --model_path /path/to/model.pt --experiment polymnist
```

Test with all metrics (including keypoints for BIKED):
```bash
python test_models_gmrf.py --model_path /path/to/model.pt --experiment biked --compute_keypoints
```

#### Testing Options
- `--model_path`: Path to trained model weights (required)
- `--experiment`: Dataset used for training ('polymnist' or 'biked')
- `--test_ssim`: Compute SSIM metrics (default: True)
- `--test_fid`: Compute FID scores (default: True)
- `--compute_keypoints`: Compute keypoint metrics (BIKED only)
- `--num_fid_samples`: Number of samples for FID (default: 1000)
- `--save_results`: Path to save test results as .npz file

## Datasets

### PolyMNIST
PolyMNIST extends MNIST into a five-component dataset where each sample consists of five images of the same digit rendered in different styles with various backgrounds. This tests the model's ability to capture shared digit identity while managing style variations.

![PolyMNIST Example](docs/polymnist_example.png)
*Example: conditional samples from PolyMNIST*

### BIKED
BIKED is a real-world dataset of 4,500 bicycle designs created by hundreds of designers. We use the five essential components: saddle, frame, crank, wheels, and handlebars. This dataset tests the model's ability to maintain structural coherence in industrial design applications.

![BIKED Example](docs/biked_example.png)
*Example: conditional samples from Biked*

## Model Architecture

GMRF MCVAE uses:
- **Component-specific encoders**: Each component has its own encoder that outputs unary potentials
- **Global encoder**: Models pairwise potentials between components
- **GMRF latent space**: Prior and posterior are Gaussian Markov Random Fields
- **Closed-form conditioning**: Enables efficient conditional generation without additional training

Key innovations:
- Blockwise covariance construction ensuring symmetric positive definiteness
- Efficient sampling via Cholesky decomposition
- Closed-form Gaussian conditioning for partial-to-full generation

## Evaluation Metrics

The model is evaluated using:
- **FID (Fréchet Inception Distance)**: Measures generation quality and diversity
- **SSIM (Structural Similarity Index)**: Assesses perceptual similarity
- **Coherence**: Measures cross-component consistency
- **Wasserstein Distance**: For BIKED, evaluates spatial distribution of components

## Results

| Dataset | Metric | GMRF MCVAE | Best Baseline |
|---------|--------|------------|---------------|
| PolyMNIST | FID ↓ | 118.21 | 87.23 (MMVAE+) |
| PolyMNIST | Coherence ↑ | 0.869 | 0.856 (MMVAE+) |
| BIKED | Component SSIM ↑ | 0.88 | 0.85 (MoPoE) |
| BIKED | Wasserstein Dist. ↓ | 0.31 | 0.46 (MVAE) |

## Citation

If you use this code in your research, please cite:

```bibtex
@article{oubari2025multi,
  title={Multi-Component VAE with Gaussian Markov Random Field},
  author={Oubari, Fouad and El-Baha, Mohamed and Meunier, Raphael and D{\'e}catoire, Rodrigue and Mougeot, Mathilde},
  journal={arXiv preprint arXiv:2507.12165},
  year={2025}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or issues, please open an issue on GitHub or contact:
- Fouad Oubari: oubarifouad@gmail.com

## Acknowledgments

This work was conducted at Université Paris-Saclay, CNRS, ENS Paris-Saclay, Centre Borelli in collaboration with Manufacture Française des Pneumatiques Michelin.
