# import os
# import torch

# import numpy as np
# import torch
# import glob
# from fid.inception import InceptionV3
# from fid.fid_score import get_activations
# from fid.fid_score import calculate_frechet_distance
# from sklearn.metrics import accuracy_score
# from torchvision.utils import save_image
# import shutil
# from tqdm import tqdm
# # from utils import unpack_data_polymnist
# from statistics import mean

# from scipy.stats import wasserstein_distance
# from scipy.ndimage import center_of_mass

# import torch
# import numpy as np
# from skimage.metrics import structural_similarity as ssim
# from tqdm import tqdm
# from typing import Dict, List, Tuple, Optional



# from PIL import Image
import os
import glob
import shutil
from statistics import mean
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
from PIL import Image
from scipy.stats import wasserstein_distance
from scipy.ndimage import center_of_mass
from skimage.metrics import structural_similarity as ssim
from sklearn.metrics import accuracy_score
from torchvision.utils import save_image
from tqdm import tqdm

from fid.inception import InceptionV3
from fid.fid_score import get_activations, calculate_frechet_distance



def unpack_data_polymnist(data, device='cuda'):
    data_nolabel = data[0]
    n_idxs = len(data_nolabel)
    return [data_nolabel[idx].to(device) for idx in range(n_idxs)], data[1].to(device)

def calculate_inception_features_for_gen_evaluation(inception_state_dict_path, device, dir_fid_base, datadir, dims=2048, batch_size=128):
    block_idx = InceptionV3.BLOCK_INDEX_BY_DIM[dims]
    model = InceptionV3([block_idx], path_state_dict=inception_state_dict_path).to(device)

    # 1) Compute real activations for m0..m4 as before
    for modality_num in range(5):
        modality = f"m{modality_num}"
        filename_act_real_calc = os.path.join(datadir, 'test', f"real_activations_{modality}.npy")
        if not os.path.exists(filename_act_real_calc):
            files_real_calc = glob.glob(os.path.join(datadir, 'test', modality, "*.png"))
            act_real_calc = get_activations(files_real_calc, model, device, batch_size, dims, verbose=False)
            np.save(filename_act_real_calc, act_real_calc)

    # 2) NEW: Compute real activations for "superpos"
    #    Make sure you have a folder datadir/test/superpos containing real superpos images
    filename_act_real_superpos = os.path.join(datadir, 'test', "real_activations_superpos.npy")
    if not os.path.exists(filename_act_real_superpos):
        files_real_superpos = glob.glob(os.path.join(datadir, 'test', "superpos", "*.png"))
        act_real_superpos = get_activations(files_real_superpos, model, device, batch_size, dims, verbose=False)
        np.save(filename_act_real_superpos, act_real_superpos)

    # 3) For prefix in ['random', 'm0', ..., 'm4', ALSO 'superpos'] or handle superpos separately
    #    Actually we only store generated images under random/ + m{i}/ + new superpos folder
    #    Let's do the same logic for each top-level
    for prefix in ['random', 'm0', 'm1', 'm2', 'm3', 'm4']:
        dir_gen = os.path.join(dir_fid_base, prefix)
        if not os.path.exists(dir_gen):
            raise RuntimeError('Invalid path: %s' % dir_gen)

        # For each target: 5 modalities + "superpos"
        for target in ['m0','m1','m2','m3','m4','superpos']:
            dir_target = os.path.join(dir_gen, target)
            if not os.path.isdir(dir_target):
                continue  # skip if folder not found
            files_gen = glob.glob(os.path.join(dir_target, "*.png"))
            filename_act = os.path.join(dir_gen, target + "_activations.npy")
            act_rand_gen = get_activations(files_gen, model, device, batch_size, dims, verbose=False)
            np.save(filename_act, act_rand_gen)
            
            
def create_superpos_images(fid_path):
    """
    Summation-based superpos:
      1) For random folder: gather random/m0..m4, sum each index -> save in random/superpos
      2) For each conditional folder mX: gather mX/m0..m4 -> sum -> mX/superpos
    Assumes each subfolder has the same filenames, e.g., 000000.png, 000001.png, etc.
    """
    # 1) Handle random
    random_dir = os.path.join(fid_path, "random")
    random_mod_folders = [os.path.join(random_dir, f"m{i}") for i in range(5)]
    random_superpos_dir = os.path.join(random_dir, "superpos")

    # We assume each m{i} folder has the same set of filenames
    filenames = os.listdir(random_mod_folders[0])  # e.g., [0000.png, 0001.png, ...]
    for fname in filenames:
        if not fname.endswith(".png"):
                continue
        imgs_sum = None
        # Sum across m0..m4
        for mod_folder in random_mod_folders:
            path_img = os.path.join(mod_folder, fname)
            if not os.path.exists(path_img):
                continue
            img = np.array(Image.open(path_img).convert("RGB"), dtype=np.float32)
            if imgs_sum is None:
                imgs_sum = img
            else:
                imgs_sum += img
        # Convert sum to valid range [0..255] or clamp
        imgs_sum = np.clip(imgs_sum, 0, 255).astype(np.uint8)
        # Save in superpos folder
        out_path = os.path.join(random_superpos_dir, fname)
        Image.fromarray(imgs_sum).save(out_path)

    # 2) Handle conditional folders: m0..m4
    for source_id in range(5):
        source_dir = os.path.join(fid_path, f"m{source_id}")
        cond_mod_folders = [os.path.join(source_dir, f"m{i}") for i in range(5)]
        cond_superpos_dir = os.path.join(source_dir, "superpos")

        # Again assume the same set of filenames in each subfolder
        filenames = os.listdir(cond_mod_folders[0])
        for fname in filenames:
            if not fname.endswith(".png"):
                continue
            imgs_sum = None
            for mod_folder in cond_mod_folders:
                path_img = os.path.join(mod_folder, fname)
                if not os.path.exists(path_img):
                    continue
                img = np.array(Image.open(path_img).convert("RGB"), dtype=np.float32)
                if imgs_sum is None:
                    imgs_sum = img
                else:
                    imgs_sum += img
            imgs_sum = np.clip(imgs_sum, 0, 255).astype(np.uint8)
            out_path = os.path.join(cond_superpos_dir, fname)
            Image.fromarray(imgs_sum).save(out_path)

    print("✅ Created superpos images by summing the 5 modalities.")



def calculate_fid_routine_polymnist(model, test_loader,  args, datadir, fid_path, num_fid_samples, epoch=None, writer= None, device='cpu'):
    "Calculates FID scores"
    total_cond = 0
    # Create new directories for conditional FIDs
    print(' Creating folders')
    for j in [0, 1, 2, 3, 4]:
        if os.path.exists(os.path.join(fid_path, 'random', 'm{}'.format(j))):
            shutil.rmtree(os.path.join(fid_path, 'random', 'm{}'.format(j)))
            os.makedirs(os.path.join(fid_path, 'random', 'm{}'.format(j)))
        else:
            os.makedirs(os.path.join(fid_path, 'random', 'm{}'.format(j)))
        for i in [0, 1, 2, 3, 4]:
            if os.path.exists(os.path.join(fid_path, 'm{}'.format(j), 'm{}'.format(i))):
                shutil.rmtree(os.path.join(fid_path, 'm{}'.format(j), 'm{}'.format(i)))
                os.makedirs(os.path.join(fid_path, 'm{}'.format(j), 'm{}'.format(i)))
            else:
                os.makedirs(os.path.join(fid_path, 'm{}'.format(j), 'm{}'.format(i)))
    
    with torch.no_grad():
        print('Generate unconditional fid samples')
        for tranche in tqdm(range(num_fid_samples // 100)):
            model.generate_for_fid(fid_path, 100, tranche)
            
        print('Generate conditional fid samples')
        for i, dataT in tqdm(enumerate(test_loader), total = len(test_loader)):
            data, _ = unpack_data_polymnist(dataT, device=device)#model.device)
            if total_cond < num_fid_samples:
                model.reconstruct_for_fid(data, fid_path, i)
                total_cond += data[0].size(0)
        calculate_inception_features_for_gen_evaluation(args.inception_module_path, device, fid_path, datadir)
        #model.device in the original code
        print('FID calculation')
        fid_randm_list = []
        fid_condgen_list = []
        for modality_target in tqdm(['m{}'.format(m) for m in range(5)], total=5):
            file_activations_real = os.path.join(datadir, 'test',
                                                 'real_activations_{}.npy'.format(modality_target))
            feats_real = np.load(file_activations_real)
            file_activations_randgen = os.path.join(fid_path, 'random',
                                                    modality_target + '_activations.npy')
            feats_randgen = np.load(file_activations_randgen)
            fid_randval = calculate_fid(feats_real, feats_randgen)
            if epoch != None:
                writer.add_scalar("FID/{}/{}".format('random', modality_target), fid_randval, epoch)
            fid_randm_list.append(fid_randval)
            fid_condgen_target_list = []
            for modality_source in ['m{}'.format(m) for m in range(5)]:
                file_activations_gen = os.path.join(fid_path, modality_source,
                                                    modality_target + '_activations.npy')
                feats_gen = np.load(file_activations_gen)
                fid_val = calculate_fid(feats_real, feats_gen)
                if epoch != None:
                    writer.add_scalar("FID/{}/{}".format(modality_source, modality_target), fid_val, epoch)
                fid_condgen_target_list.append(fid_val)
            fid_condgen_list.append(mean(fid_condgen_target_list))
        mean_fid_condgen = mean(fid_condgen_list)
        mean_fid_randm = mean(fid_randm_list)
        if epoch != None:
            writer.add_scalar("FID/random_overallavg", mean_fid_randm, epoch)
            writer.add_scalar("FID/condionalgeneration_overallavg", mean_fid_condgen, epoch)
        print("Mean Random FID", mean_fid_randm)
        print("Mean Cond FID", mean_fid_condgen)
        return mean_fid_randm, mean_fid_condgen
    
    if os.path.exists(fid_path):
        shutil.rmtree(fid_path)
        os.makedirs(fid_path)
        
def calculate_fid_routine_biked(model, test_loader,  args, datadir, fid_path, num_fid_samples, epoch=None, writer=None, device='cpu'):
    """
    Calculates FID scores for 5 existing modalities (random & conditional),
    then creates 'superpos' by summing the 5 images, and calculates FID again.
    """

    # 1) Create new directories for unconditional & conditional
    print(' Creating folders')
    for j in range(5):
        # random
        random_j = os.path.join(fid_path, 'random', f"m{j}")
        if os.path.exists(random_j):
            shutil.rmtree(random_j)
        os.makedirs(random_j)
        
        # conditional subfolders
        for i in range(5):
            cond_j_i = os.path.join(fid_path, f"m{j}", f"m{i}")
            if os.path.exists(cond_j_i):
                shutil.rmtree(cond_j_i)
            os.makedirs(cond_j_i)
            
        # Also ensure we have empty superpos folders:
        # random/superpos, m{j}/superpos
        random_superpos = os.path.join(fid_path, 'random', 'superpos')
        os.makedirs(random_superpos, exist_ok=True)

        cond_j_superpos = os.path.join(fid_path, f"m{j}", 'superpos')
        os.makedirs(cond_j_superpos, exist_ok=True)

    # 2) Generate unconditional images
    with torch.no_grad():
        print('Generate unconditional fid samples')
        for tranche in tqdm(range(num_fid_samples // 100)):
            model.generate_for_fid(fid_path, 100, tranche)  
            # This will populate random/m0..m4 with .png images

        # 3) Generate conditional images
        print('Generate conditional fid samples')
        total_cond = 0
        for i, dataT in tqdm(enumerate(test_loader), total=len(test_loader)):
            data, _ = unpack_data_polymnist(dataT, device=device)
            if total_cond < num_fid_samples:
                model.reconstruct_for_fid(data, fid_path, i)  
                # This populates m{source}/m{target} with .png images
                total_cond += data[0].size(0)

    # 4) NEW STEP: Create “superpos” images by summing the 5 modalities
    print('Superposing components')
    create_superpos_images(fid_path)

    # 5) Compute Inception features (includes superpos now)
    print('Computing Inception features')
    calculate_inception_features_for_gen_evaluation(args.inception_module_path, device, fid_path, datadir)

    # 6) FID calculation
    print('FID calculation')

    # We keep original random & cond FIDs
    fid_randm_list = []
    fid_condgen_list = []

    # NEW lists for superpos
    fid_randm_list_superpos = []
    fid_condgen_list_superpos = []

    # For each target = m0..m4, compute random & conditional FID
    for modality_target in tqdm([f"m{i}" for i in range(5)], total=5):
        file_activations_real = os.path.join(datadir, 'test', f"real_activations_{modality_target}.npy")
        feats_real = np.load(file_activations_real)

        # random
        file_activations_randgen = os.path.join(fid_path, 'random', f"{modality_target}_activations.npy")
        feats_randgen = np.load(file_activations_randgen)
        fid_randval = calculate_fid_torch(feats_real, feats_randgen)
        if epoch is not None:
            writer.add_scalar(f"FID/random/{modality_target}", fid_randval, epoch)
        fid_randm_list.append(fid_randval)

        # conditional
        fid_condgen_target_list = []
        for modality_source in [f"m{i}" for i in range(5)]:
            file_activations_gen = os.path.join(fid_path, modality_source, f"{modality_target}_activations.npy")
            feats_gen = np.load(file_activations_gen)
            fid_val = calculate_fid_torch(feats_real, feats_gen)
            if epoch is not None:
                writer.add_scalar(f"FID/{modality_source}/{modality_target}", fid_val, epoch)
            fid_condgen_target_list.append(fid_val)
        fid_condgen_list.append(mean(fid_condgen_target_list))

    # Original summary
    mean_fid_randm = mean(fid_randm_list)
    mean_fid_condgen = mean(fid_condgen_list)

    # === Now compute FID for superpos vs real superpos:
    file_act_real_superpos = os.path.join(datadir, 'test', 'real_activations_superpos.npy')
    feats_real_superpos = np.load(file_act_real_superpos)

    # 7) Random superpos FID
    file_activations_randgen_superpos = os.path.join(fid_path, 'random', 'superpos_activations.npy')
    feats_randgen_superpos = np.load(file_activations_randgen_superpos)
    fid_rand_superpos = calculate_fid_torch(feats_real_superpos, feats_randgen_superpos)
    fid_randm_list_superpos.append(fid_rand_superpos)

    # 8) Conditional superpos
    fid_condgen_superpos_all = []
    for modality_source in [f"m{i}" for i in range(5)]:
        file_activations_cond_superpos = os.path.join(fid_path, modality_source, "superpos_activations.npy")
        feats_cond_superpos = np.load(file_activations_cond_superpos)
        fid_val_superpos = calculate_fid_torch(feats_real_superpos, feats_cond_superpos)
        fid_condgen_superpos_all.append(fid_val_superpos)
        if epoch is not None:
            writer.add_scalar(f"FID/{modality_source}/superpos", fid_val_superpos, epoch)

    mean_fid_randm_superpos = mean(fid_randm_list_superpos)
    mean_fid_condgen_superpos = mean(fid_condgen_superpos_all)

    if epoch is not None:
        writer.add_scalar("FID/random_overallavg", mean_fid_randm, epoch)
        writer.add_scalar("FID/condgen_overallavg", mean_fid_condgen, epoch)
        writer.add_scalar("FID/random_superpos", mean_fid_randm_superpos, epoch)
        writer.add_scalar("FID/condgen_superpos", mean_fid_condgen_superpos, epoch)

    print("Mean Random FID:", mean_fid_randm)
    print("Mean Cond FID:", mean_fid_condgen)
    print("Mean Random FID (superpos):", mean_fid_randm_superpos)
    print("Mean Cond FID (superpos):", mean_fid_condgen_superpos)

    return mean_fid_randm, mean_fid_condgen, mean_fid_randm_superpos, mean_fid_condgen_superpos

def calculate_fid_routine(model, test_loader, args, datadir, fid_path, num_fid_samples, 
                          epoch=None, writer=None, device='cpu', biked=False):
    """
    Calculates FID scores for 5 modalities (random & conditional).
    
    Args:
        biked: If True, also creates 'superpos' by summing the 5 images and calculates FID for it.
               If False, uses the original polymnist routine without superposition.
    
    Returns:
        If biked=False: (mean_fid_randm, mean_fid_condgen)
        If biked=True: (mean_fid_randm, mean_fid_condgen, mean_fid_randm_superpos, mean_fid_condgen_superpos)
    """
    
    # 1) Create new directories for unconditional & conditional
    print(' Creating folders')
    for j in range(5):
        # random folders
        random_j = os.path.join(fid_path, 'random', f'm{j}')
        if os.path.exists(random_j):
            shutil.rmtree(random_j)
        os.makedirs(random_j)
        
        # conditional subfolders
        for i in range(5):
            cond_j_i = os.path.join(fid_path, f'm{j}', f'm{i}')
            if os.path.exists(cond_j_i):
                shutil.rmtree(cond_j_i)
            os.makedirs(cond_j_i)
        
        # If biked mode, also create superpos folders
        if biked:
            random_superpos = os.path.join(fid_path, 'random', 'superpos')
            os.makedirs(random_superpos, exist_ok=True)
            
            cond_j_superpos = os.path.join(fid_path, f'm{j}', 'superpos')
            os.makedirs(cond_j_superpos, exist_ok=True)
    
    # 2) Generate samples
    with torch.no_grad():
        print('Generate unconditional fid samples')
        for tranche in tqdm(range(num_fid_samples // 100)):
            model.generate_for_fid(fid_path, 100, tranche)
        
        print('Generate conditional fid samples')
        total_cond = 0
        for i, dataT in tqdm(enumerate(test_loader), total=len(test_loader)):
            data, _ = unpack_data_polymnist(dataT, device=device)
            if total_cond < num_fid_samples:
                model.reconstruct_for_fid(data, fid_path, i)
                total_cond += data[0].size(0)
    
    # 3) If biked mode, create superpos images
    if biked:
        print('Superposing components')
        create_superpos_images(fid_path)
    
    # 4) Compute Inception features
    print('Computing Inception features')
    calculate_inception_features_for_gen_evaluation(args.inception_module_path, device, fid_path, datadir)
    
    # 5) FID calculation
    print('FID calculation')
    fid_randm_list = []
    fid_condgen_list = []
    
    # Choose the FID calculation function based on mode
    fid_calc_fn = calculate_fid_torch if biked else calculate_fid
    
    # Calculate FID for each modality
    for modality_target in tqdm([f'm{m}' for m in range(5)], total=5):
        file_activations_real = os.path.join(datadir, 'test', 
                                            f'real_activations_{modality_target}.npy')
        feats_real = np.load(file_activations_real)
        
        # Random FID
        file_activations_randgen = os.path.join(fid_path, 'random',
                                               f'{modality_target}_activations.npy')
        feats_randgen = np.load(file_activations_randgen)
        fid_randval = fid_calc_fn(feats_real, feats_randgen)
        
        if epoch is not None:
            writer.add_scalar(f"FID/random/{modality_target}", fid_randval, epoch)
        fid_randm_list.append(fid_randval)
        
        # Conditional FID
        fid_condgen_target_list = []
        for modality_source in [f'm{m}' for m in range(5)]:
            file_activations_gen = os.path.join(fid_path, modality_source,
                                               f'{modality_target}_activations.npy')
            feats_gen = np.load(file_activations_gen)
            fid_val = fid_calc_fn(feats_real, feats_gen)
            
            if epoch is not None:
                writer.add_scalar(f"FID/{modality_source}/{modality_target}", fid_val, epoch)
            fid_condgen_target_list.append(fid_val)
        fid_condgen_list.append(mean(fid_condgen_target_list))
    
    # Calculate means
    mean_fid_randm = mean(fid_randm_list)
    mean_fid_condgen = mean(fid_condgen_list)
    
    if epoch is not None:
        writer.add_scalar("FID/random_overallavg", mean_fid_randm, epoch)
        writer.add_scalar(f"FID/{'condgen' if biked else 'condionalgeneration'}_overallavg", 
                         mean_fid_condgen, epoch)
    
    print("Mean Random FID:", mean_fid_randm)
    print("Mean Cond FID:", mean_fid_condgen)
    
    # If not biked mode, clean up and return early
    if not biked:
        if os.path.exists(fid_path):
            shutil.rmtree(fid_path)
            os.makedirs(fid_path)
        return mean_fid_randm, mean_fid_condgen
    
    # 6) Additional superpos calculations for biked mode
    fid_randm_list_superpos = []
    fid_condgen_superpos_all = []
    
    # Load real superpos features
    file_act_real_superpos = os.path.join(datadir, 'test', 'real_activations_superpos.npy')
    feats_real_superpos = np.load(file_act_real_superpos)
    
    # Random superpos FID
    file_activations_randgen_superpos = os.path.join(fid_path, 'random', 'superpos_activations.npy')
    feats_randgen_superpos = np.load(file_activations_randgen_superpos)
    fid_rand_superpos = fid_calc_fn(feats_real_superpos, feats_randgen_superpos)
    fid_randm_list_superpos.append(fid_rand_superpos)
    
    # Conditional superpos FID
    for modality_source in [f'm{i}' for i in range(5)]:
        file_activations_cond_superpos = os.path.join(fid_path, modality_source, 'superpos_activations.npy')
        feats_cond_superpos = np.load(file_activations_cond_superpos)
        fid_val_superpos = fid_calc_fn(feats_real_superpos, feats_cond_superpos)
        fid_condgen_superpos_all.append(fid_val_superpos)
        
        if epoch is not None:
            writer.add_scalar(f"FID/{modality_source}/superpos", fid_val_superpos, epoch)
    
    mean_fid_randm_superpos = mean(fid_randm_list_superpos)
    mean_fid_condgen_superpos = mean(fid_condgen_superpos_all)
    
    if epoch is not None:
        writer.add_scalar("FID/random_superpos", mean_fid_randm_superpos, epoch)
        writer.add_scalar("FID/condgen_superpos", mean_fid_condgen_superpos, epoch)
    
    print("Mean Random FID (superpos):", mean_fid_randm_superpos)
    print("Mean Cond FID (superpos):", mean_fid_condgen_superpos)
    
    return mean_fid_randm, mean_fid_condgen, mean_fid_randm_superpos, mean_fid_condgen_superpos

def torch_cov(x):
    """
    Compute covariance matrix for tensor x.
    x: Tensor of shape (n_samples, n_features)
    Returns: Covariance matrix of shape (n_features, n_features)
    """
    n = x.size(0)
    mean = torch.mean(x, dim=0, keepdim=True)
    x_centered = x - mean
    # Note: using (n-1) for an unbiased estimate
    cov = (x_centered.t() @ x_centered) / (n - 1)
    return cov

def calculate_frechet_distance_torch(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """
    Computes the Frechet Distance using PyTorch.
    Assumes that sigma1 and sigma2 are symmetric positive semi-definite.
    Adds safety measures (similar to NumPy's sqrtm approach) to handle near-singular cases.
    """
    diff = mu1 - mu2

    # 1) First attempt: compute product and do eigen-decomp
    prod = sigma1 @ sigma2
    prod = (prod + prod.t()) / 2  # Symmetrize for numerical stability
    eigvals, eigvecs = torch.linalg.eigh(prod)

    # 2) Check for numerical issues: if any eigvals are NaN or Inf, fallback
    if not torch.isfinite(eigvals).all():
        print("FID calculation produced non-finite eigenvalues; "
              f"adding eps={eps} to diagonals of covariances as a fallback.")

        eye = torch.eye(sigma1.size(0), dtype=sigma1.dtype, device=sigma1.device)
        sigma1 = sigma1 + eps * eye
        sigma2 = sigma2 + eps * eye

        # Recompute product and eigen-decomposition
        prod = sigma1 @ sigma2
        prod = (prod + prod.t()) / 2
        eigvals, eigvecs = torch.linalg.eigh(prod)

    # 3) Clamp negative eigenvalues (due to small numerical drift) to 0
    eigvals = torch.clamp(eigvals, min=0)

    # 4) Construct the matrix square root from eigen-decomp
    sqrt_prod = eigvecs @ torch.diag(torch.sqrt(eigvals)) @ eigvecs.t()
    tr_covmean = torch.trace(sqrt_prod)

    # 5) Compute the Frechet distance
    fid = diff.dot(diff) + torch.trace(sigma1) + torch.trace(sigma2) - 2.0 * tr_covmean
    return fid

def calculate_fid_torch(feats_real, feats_gen, device='cuda'):
    """
    Computes FID on GPU using PyTorch.
    feats_real and feats_gen: numpy arrays of shape (n_samples, n_features)
    """
    # Move features to torch tensors on the specified device
    feats_real_t = torch.tensor(feats_real, device=device, dtype=torch.float32)
    feats_gen_t = torch.tensor(feats_gen, device=device, dtype=torch.float32)
    
    # Compute means
    mu_real = torch.mean(feats_real_t, dim=0)
    mu_gen = torch.mean(feats_gen_t, dim=0)
    
    # Compute covariances
    sigma_real = torch_cov(feats_real_t)
    sigma_gen = torch_cov(feats_gen_t)
    
    # Calculate FID with safety measures
    fid = calculate_frechet_distance_torch(mu_real, sigma_real, mu_gen, sigma_gen)
    return fid.item()




def get_keypoints_unconditional_gmrf_mvae(model, train_loader, device='cuda', n_gen=1000, use_clamp=True):
    """
    Gathers center-of-mass keypoints for:
      - Real data from train_loader, which yields a list of 5 tensors:
         [m0_batch, m1_batch, ..., m4_batch],
        each of shape (batch_size, 3, 64, 64).
      - Unconditional generation from model.generate_for_calculating_unconditional_coherence(n),
        which returns a list of 5 tensors:
         [gen_m0, gen_m1, ..., gen_m4],
        each of shape (n, 3, 64, 64).

    Returns:
      key_points_real: a list (length = total # of real samples) of [ (row,col),..., (row,col) ] (5 items).
      key_points_generated: a list (length = n_gen) of [ (row,col),..., (row,col) ] (5 items).

    Each sample's set of 5 keypoints corresponds to the 5 modalities.
    """
    
    key_points_real = []       # Will hold [ [(r0,c0),(r1,c1),...,(r4,c4)], ... ] over real samples
    key_points_generated = []  # Will hold [ [(r0,c0),(r1,c1),...,(r4,c4)], ... ] over n_gen samples
    
    model.eval()
    with torch.no_grad():
        # ---- 1) Collect real data keypoints ----
        for batch_data, _ in tqdm(train_loader):
            # batch_data is presumably a list [m0_batch, m1_batch, ..., m4_batch]
            # each of shape (batch_size, 3, 64, 64).

            # Move each modality batch to device (if needed):
            for i in range(5):
                batch_data[i] = batch_data[i].to(device, non_blocking=True)
            
            batch_size = batch_data[0].shape[0]
            
            # For each sample in the batch
            for b in range(batch_size):
                # We'll gather 5 keypoints in a list => one per modality
                sample_5_real = []
                for i in range(5):
                    real_img = batch_data[i][b]  # shape (3,64,64)
                    if use_clamp:
                        real_img = real_img.clamp(0.0, 1.0)
                    
                    real_img_np = real_img.detach().cpu().numpy()  # move to CPU
                    kp = compute_center_of_mass_2d(real_img_np)
                    sample_5_real.append(kp)
                
                key_points_real.append(sample_5_real)
        
        # ---- 2) Collect unconditional generations ----
        # The method returns a list of 5 tensors: [gen_m0, gen_m1, ..., gen_m4],
        # each shape (n_gen, 3, 64, 64).
        gen_tensors = model.generate(n_gen)
        
        # Move them to CPU, clamp if needed
        for i in range(5):
            gen_tensors[i] = gen_tensors[i].detach().cpu()
            if use_clamp:
                gen_tensors[i] = torch.clamp(gen_tensors[i], 0.0, 1.0)
        
        # Now gen_tensors[i].shape = (n_gen, 3, 64, 64)
        # We'll iterate over each sample index g in range(n_gen),
        # and gather 5 keypoints for [m0..m4].
        for g in range(n_gen):
            sample_5_gen = []
            for i in range(5):
                gen_img = gen_tensors[i][g]  # shape (3,64,64)
                gen_img_np = gen_img.numpy()
                kp = compute_center_of_mass_2d(gen_img_np)
                sample_5_gen.append(kp)
            
            key_points_generated.append(sample_5_gen)
    
    return key_points_real, key_points_generated



def compute_wasserstein_distance_keypoints(real_sets, generated_sets):
    """
    real_sets: list of lists, each with 5 (row,col) => shape (N,5,2) after expansion
    generated_sets: shape (M,5,2).
    Flatten each 5x2 => 10D. Compute dimension-wise 1D Wasserstein, then average.
    """
    real_arr = np.array(real_sets)      # shape (N, 5, 2)
    gen_arr  = np.array(generated_sets) # shape (M, 5, 2)
    
    # Flatten => (N,10) and (M,10)
    real_arr_10d = real_arr.reshape(real_arr.shape[0], -1)  # (N,10)
    gen_arr_10d  = gen_arr.reshape(gen_arr.shape[0], -1)    # (M,10)

    dims = real_arr_10d.shape[1]  # = 10
    wd_dims = []
    for d in range(dims):
        wd_val = wasserstein_distance(real_arr_10d[:, d], gen_arr_10d[:, d])
        wd_dims.append(wd_val)
    return np.mean(wd_dims)


def get_key_points_for_gmrf_mvae(gmrf_mvae, test_loader, device='cuda', use_clamp=True):
    """
    Collects keypoints (centers of mass) for real images (only i==j)
    and for all generated images (all (i,j) pairs).
    
    Args:
        gmrf_mvae: The model with a .conditional_generate() method.
        test_loader: Iterable of (test_data, conditional_labels), 
                     where test_data is assumed to be a list/tuple of 5 images 
                     (each shape (3,H,W)) or similar.
        device: 'cuda' or 'cpu'
        use_clamp: whether to clamp images to [0,1] before computing keypoints.

    Returns:
        key_points_real: list of 2D tuples (row, col).
                         The length will be (#iterations_in_test_loader * 5).
        key_points_generated: list of 2D tuples (row, col).
                              The length will be (#iterations_in_test_loader * 25).
    """
    key_points_real = []
    key_points_generated = []
    
    gmrf_mvae.eval()
    with torch.no_grad():
        for test_data, conditional_labels in tqdm(test_loader):
                        
            for i in range(5):
                # real_img_i might be needed on GPU to pass to .conditional_generate
                real_img_i = test_data[i].to(device)  # shape (3,H,W)
               
                for j in range(5):
                   
                    real_img_j = test_data[j].detach()
                    # Optionally clamp:
                    if use_clamp:
                        real_img_j = real_img_j.clamp(0.0, 1.0)
                    
                    # If i == j, compute the real keypoint
                    if i == j:
                        real_np_j = real_img_j.cpu().numpy()  # shape (3,H,W)
                        key_pt_real_j = compute_center_of_mass_2d(real_np_j)
                        key_points_real.append(key_pt_real_j)
                    
                    # ~~~~~ Generate the conditional image ~~~~~
                    gen_img = gmrf_mvae.conditional_generate(
                        real_img_i,  # the "input" component
                        j,           # generate the j-th modality
                        i,           # conditioned on the i-th modality
                        n_sample=1
                    )
                    
                    # gen_img is on GPU, shape presumably (1,3,H,W) or (3,H,W)
                    gen_img = gen_img.detach().cpu()
                    if use_clamp:
                        gen_img = gen_img.clamp(0.0, 1.0)
                    
                    # If shape is (1,3,H,W), remove the batch dim:
                    if gen_img.ndim == 4 and gen_img.shape[0] == 1:
                        gen_img = gen_img.squeeze(0)  # now (3,H,W)
                    
                    gen_np = gen_img.numpy()  # shape (3,H,W)
                    
                    # Compute keypoint for generated image
                    key_pt_gen = compute_center_of_mass_2d(gen_np)
                    key_points_generated.append(key_pt_gen)
    
    return key_points_real, key_points_generated



def compute_center_of_mass_2d(img3ch):
    """
    img3ch: (3,64,64) or (C,H,W) array.
    We average across channels => (H,W), then compute center_of_mass.
    Returns (row_int, col_int) in integer pixel coords.
    """
    if img3ch.ndim == 3:
        img_mean = img3ch.mean(axis=0)  # (H,W)
    else:
        img_mean = img3ch

    total_val = img_mean.sum()
    if total_val == 0:
        return (0, 0)

    com = center_of_mass(img_mean)
    return (int(round(com[0])), int(round(com[1])))



def compute_conditional_ssim(model, test_loader, device, n_modalities=5, use_clamp=True, max_batches=None):
    """
    Compute SSIM for conditional generation across all modality pairs.
    
    Args:
        model: The trained GMRF-MVAE model
        test_loader: DataLoader for test data
        device: torch device (cuda/cpu)
        n_modalities: Number of modalities (default 5)
        use_clamp: Whether to clamp values to [0,1]
        max_batches: Maximum number of batches to process (None for all)
    
    Returns:
        dict: {'mean_ssim': float, 'mean_ssim_superposed': float, 
               'all_ssims': list, 'all_ssims_superposed': list}
    """
    model.eval()
    ssims = []
    ssims_superposed = []
    
    with torch.no_grad():
        for batch_idx, (test_data, conditional_labels) in enumerate(tqdm(test_loader, desc="Computing SSIM")):
            if max_batches and batch_idx >= max_batches:
                break
                
            for i in range(n_modalities):
                supperposed_real = None
                supperposed_gen = None
                real_img_i = test_data[i].detach().cpu()
                
                for j in range(n_modalities):
                    real_image_j = test_data[j].detach().cpu()
                    
                    # Generate conditional image
                    gen_img = model.conditional_generate(
                        real_img_i.to(device), j, i, n_sample=1
                    )
                    gen_img = gen_img.detach().cpu()
                    
                    if use_clamp:
                        real_img_j = torch.clamp(real_image_j, 0.0, 1.0)
                        gen_img = torch.clamp(gen_img, 0.0, 1.0)
                    
                    real_img_j = real_img_j.squeeze(0)
                    gen_img = gen_img.squeeze(0)
                    
                    # Build superposed images
                    if supperposed_real is None:
                        supperposed_real = torch.clone(real_img_j)
                    else:
                        supperposed_real += torch.clone(real_img_j)
                    
                    if supperposed_gen is None:
                        supperposed_gen = torch.clone(gen_img)
                    else:
                        supperposed_gen += torch.clone(gen_img)
                    
                    # Convert to numpy and compute SSIM
                    real_np_j = real_img_j.numpy()
                    gen_np = gen_img.numpy()
                    
                    for k in range(real_np_j.shape[0]):
                        ssim_val = ssim(real_np_j[k], gen_np[k], channel_axis=0, data_range=1.0)
                        ssims.append(ssim_val)
                
                # Compute superposed SSIM
                if use_clamp:
                    supperposed_real = torch.clamp(supperposed_real, 0.0, 1.0)
                    supperposed_gen = torch.clamp(supperposed_gen, 0.0, 1.0)
                
                supperposed_real = supperposed_real.numpy()
                supperposed_gen = supperposed_gen.numpy()
                
                for k in range(supperposed_real.shape[0]):
                    ssim_val_sup = ssim(supperposed_real[k], supperposed_gen[k], 
                                       channel_axis=0, data_range=1.0)
                    ssims_superposed.append(ssim_val_sup)
    
    mean_ssim = np.mean(ssims) if ssims else 0.0
    mean_ssim_sup = np.mean(ssims_superposed) if ssims_superposed else 0.0
    
    return {
        'mean_ssim': mean_ssim,
        'mean_ssim_superposed': mean_ssim_sup,
        'all_ssims': ssims,
        'all_ssims_superposed': ssims_superposed
    }