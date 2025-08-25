# PolyMNIST model specification
import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
from numpy import sqrt
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.utils import save_image, make_grid
import numpy as np
from utils import Constants
from .gmrf_vae import GMRF_VAE


# Constants
dataSize = torch.Size([3, 28, 28])

def actvn(x):
    out = torch.nn.functional.leaky_relu(x, 2e-1)
    return out


import torch.nn as nn 

def actvn(x):
    out = nn.functional.leaky_relu(x, 2e-1)
    return out

class ResnetBlock(nn.Module):
    def __init__(self, fin, fout, fhidden=None, is_bias=True):
        super().__init__()
        # Attributes
        self.is_bias = is_bias
        self.learned_shortcut = (fin != fout)
        self.fin = fin
        self.fout = fout
        if fhidden is None:
            self.fhidden = min(fin, fout)
        else:
            self.fhidden = fhidden

        # Submodules
        self.conv_0 = nn.Conv2d(self.fin, self.fhidden, 3, stride=1, padding=1)
        self.conv_1 = nn.Conv2d(self.fhidden, self.fout, 3, stride=1, padding=1, bias=is_bias)
        if self.learned_shortcut:
            self.conv_s = nn.Conv2d(self.fin, self.fout, 1, stride=1, padding=0, bias=False)

    def forward(self, x):
        x_s = self._shortcut(x)
        dx = self.conv_0(actvn(x))
        dx = self.conv_1(actvn(dx))
        out = x_s + 0.1*dx

        return out
    
    def _shortcut(self, x):
        if self.learned_shortcut:
            x_s = self.conv_s(x)
        else:
            x_s = x
        return x_s
# Encoder network
class Enc(nn.Module):
    """ Generate latent parameters for SVHN image data. """

    def __init__(self,  latent_dim, diagonal_transf):
        super().__init__()
        self.diagonal_transf = diagonal_transf
        self.latent_dim = latent_dim
        s0 = self.s0 = 7  # kwargs['s0']
        nf = self.nf = 64  # nfilter
        nf_max = self.nf_max = 1024  # nfilter_max
        size = 28

        # Submodules
        nlayers = int(np.log2(size / s0))
        self.nf0 = min(nf_max, nf * 2**nlayers)


        blocks_z = [
            ResnetBlock(nf, nf)
        ]

        for i in range(nlayers):
            nf0 = min(nf * 2**i, nf_max)
            nf1 = min(nf * 2**(i+1), nf_max)
            blocks_z += [
                nn.AvgPool2d(3, stride=2, padding=1),
                ResnetBlock(nf0, nf1),
            ]

        self.conv_img_z = nn.Conv2d(3, 1 * nf, 3, padding=1)
        self.resnet_z = nn.Sequential(*blocks_z)
        
        # Separate layers for mean and log variance of beta
        self.fc_mu_z = nn.Linear(self.nf0 * s0 * s0, latent_dim)
        self.lambda_diag_layer = nn.Linear(self.nf0 * s0 * s0, latent_dim)  # Diagonal elements
        self.cov_layer = nn.Linear(self.nf0 * s0 * s0, latent_dim)
        self.cov_embedding = None # going to be fed to the off diagonal model
        
    def forward(self, x):

        out_z = self.conv_img_z(x)
        out_z = self.resnet_z(out_z)
        out_z = out_z.view(out_z.size()[0], self.nf0 * self.s0 * self.s0)
        self.cov_embedding = self.cov_layer(out_z) # going to be fed to the off diagonal model
        mu_z = self.fc_mu_z(out_z)
        
        # Diagonal should be positive
        
        raw_diag = self.lambda_diag_layer(out_z)
        
        
        if self.diagonal_transf == 'relu':
            lambda_diag = nn.ReLU()(raw_diag) + Constants.relu_shift
        
        elif self.diagonal_transf == 'softplus':
            lambda_diag = torch.nn.functional.softplus(raw_diag)+ Constants.relu_shift
                
        elif self.diagonal_transf == 'square':
            lambda_diag = torch.square(raw_diag)
            
        elif self.diagonal_transf == 'exp':
            lambda_diag = torch.exp(raw_diag)
            # lambda_diag = torch.exp((raw_diag +Constants. exp_shift)/Constants.exp_factor)
        elif self.diagonal_transf == 'sig':
            lambda_diag = nn.Sigmoid()(raw_diag)
        else:
            raise ValueError(f"Invalid value for diagonal_transf: {self.diagonal_transf}. Unknown transformation")


        # Constructing the full matrix using tril_indices method
        lambda_z = torch.zeros(out_z.size(0), self.latent_dim, self.latent_dim, device=out_z.device)
        lambda_z.diagonal(dim1=-2, dim2=-1).copy_(lambda_diag)  # Fill in the diagonal
       
        return mu_z, lambda_z
        # return torch.cat((self.fc_mu_w(out_w), self.fc_mu_z(out_z)), dim=-1), \
        #        torch.cat((F.softmax(lv_w, dim=-1) * lv_w.size(-1) + Constants.eta,
        #                   F.softmax(lv_z, dim=-1) * lv_z.size(-1) + Constants.eta), dim=-1)

# Decoder network
class Dec(nn.Module):
    """ Generate a SVHN image given a sample from the latent space. """

    def __init__(self, latent_dim):
        super().__init__()
        self.latent_dim = latent_dim
        # NOTE: I've set below variables according to Kieran's suggestions
        s0 = self.s0 = 7  # kwargs['s0']
        nf = self.nf = 64  # nfilter
        nf_max = self.nf_max = 512  # nfilter_max
        size = 28

        # Submodules
        nlayers = int(np.log2(size / s0))
        self.nf0 = min(nf_max, nf * 2**nlayers)

        self.fc = nn.Linear(latent_dim, self.nf0*s0*s0)

        blocks = []
        for i in range(nlayers):
            nf0 = min(nf * 2**(nlayers-i), nf_max)
            nf1 = min(nf * 2**(nlayers-i-1), nf_max)
            blocks += [
                ResnetBlock(nf0, nf1),
                nn.Upsample(scale_factor=2)
            ]

        blocks += [
            ResnetBlock(nf, nf),
        ]

        self.resnet = nn.Sequential(*blocks)
        self.conv_img = nn.Conv2d(nf, 3, 3, padding=1)
        
              
    def forward(self, u):
        out = self.fc(u).view(-1, self.nf0, self.s0, self.s0)
        out = self.resnet(out)
        out = self.conv_img(actvn(out))
        # out = out.view(*u.size()[:2], *out.size()[1:])
        # consider also predicting the length scale
        return out#, torch.tensor(0.75).to(u.device)  # mean, length scale


    
    
class GMRF_VAE_POLYMNIST(GMRF_VAE):
    def __init__(self, params):
        super(GMRF_VAE_POLYMNIST, self).__init__()
        self.enc = Enc(params.latent_dim, params.diagonal_transf)
        self.dec = Dec(params.latent_dim)
        self.latent_dim = params.latent_dim
        self.tmpdir = params.tmpdir
        
        
        self.modelName = 'gmrf_resnet'
        self.dataSize = dataSize
        # self.llik_scaling = 1.
        self.params = params
        
  
