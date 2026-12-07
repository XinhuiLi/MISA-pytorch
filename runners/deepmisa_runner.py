import os
import math
import time
import torch
# import wandb
import pickle
import shutil
import numpy as np
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from picard import picard
from data.utils import to_one_hot
from dataset.dataset import Dataset
from torch.utils.data import DataLoader
from data.imca import generate_synthetic_data, ConditionalDataset
from metrics.mcc import mean_corr_coef, mean_corr_coef_per_segment
from metrics.mmse import MMSE
from model.ivae.ivae_core import iVAE, iMVAE, warm_start_from_linear
from model.ivae.ivae_wrapper import iVAE_wrapper, iVAE_init_wrapper
from model.MISAK import MISA
from model.misa_wrapper import deepmisa_wrapper
from model.icebeem_wrapper import ICEBEEM_wrapper_
from model.multiviewica import multiviewica
from model.mgpca import run_mgpca
from model.utils import set_seed
from runners.init_utils import mgpca_init, permica_init, mgpca_ica_init, mgpca_gica_init
from runners.data_utils import split_sim_data, split_sim_img_data, split_img_data, load_mnist_svhn, load_polymnist



def get_ivae_arch(args, config):
    """Encoder/decoder architecture options. CLI flags override config.ivae; defaults keep the linear setup."""
    activation = getattr(args, 'ivae_activation', None) or getattr(config.ivae, 'activation', 'none')
    residual = bool(getattr(args, 'ivae_residual', False) or getattr(config.ivae, 'residual', False))
    warm_start = getattr(args, 'ivae_warm_start', None) or getattr(config.ivae, 'warm_start', '') or ''
    if warm_start and not residual:
        raise ValueError('ivae warm_start requires residual=True')
    print(f'iVAE architecture: activation={activation}; residual={residual}; warm_start={warm_start or None}')
    return activation, residual, warm_start


def initialize_from_linear_checkpoint(model_ivae, warm_start, m):
    """warm_start is a checkpoint path template; '{m}' is replaced by the 1-based modality index."""
    if warm_start:
        warm_start_from_linear(model_ivae, warm_start.format(m=m+1))
    return model_ivae


def get_misa_lr_schedule(args, config):
    """MISA learning-rate schedule: 'dynamic' (step-decay from lr_init toward lr_target) or 'fixed' (lr_init throughout).
    CLI --lr_misa_schedule overrides config.misa.lr_schedule; defaults to 'dynamic'."""
    schedule = (getattr(args, 'lr_misa_schedule', None) or getattr(config.misa, 'lr_schedule', 'dynamic')).lower()
    if schedule not in ('dynamic', 'fixed'):
        raise ValueError(f"MISA lr_schedule must be 'dynamic' or 'fixed', got '{schedule}'")
    return schedule


def update_misa_lr(e, lr, lr_init, lr_target, lr_decay, lr_step, schedule, adam_betas):
    """Return the MISA learning rate for epoch e.
    fixed: always lr_init.
    dynamic: start at lr_init; every lr_decay epochs subtract lr_step until within ~1e-5 of lr_target, then snap to lr_target."""
    if e == 0 or schedule == 'fixed':
        return lr_init
    if e % lr_decay == 0:
        gap = np.abs(lr - lr_target)
        if gap > 9.9e-6: # TODO adjust this delta to be in the same scale as target lr
            lr -= lr_step
        elif gap > 9.9e-7: # TODO adjust this delta
            lr = lr_target
        else:
            return lr
        print(f'\nEpoch: {e}, MISA current learning rate: {lr}, target learning rate: {lr_target}, decay: {lr_step} every {lr_decay} epochs, Adam betas: {adam_betas} \n')
    return lr


def misa_lr_tag(lr_init, lr_target, lr_decay, schedule):
    """Learning-rate part of checkpoint filenames; unchanged for the dynamic schedule."""
    return f'{lr_init}-fixed' if schedule == 'fixed' else f'{lr_init}-{lr_target}-{lr_decay}'


def run_imvae(args, config, method="imvae"):
    # wandb.init(project=method, entity="deepmisa")
    start = time.time()
    
    seed = args.seed if args.seed else config.seed
    set_seed(seed)
    
    data_path = args.data_path
    n_modality = config.n_modality
    index = slice(0, n_modality)
    experiment = config.experiment
    dataset = config.dataset
    n_layer = args.n_layer if args.n_layer else config.n_layer
    n_epoch = args.n_epoch if args.n_epoch else config.n_epoch
    cuda = torch.cuda.is_available()
    device = torch.device('cuda') if cuda else torch.device('cpu')

    # iVAE config
    latent_dim = args.n_source if args.n_source else config.latent_dim
    hidden_dim = config.ivae.hidden_dim if config.ivae.hidden_dim != [] else latent_dim * 2
    n_segment = args.n_segment if args.n_segment else config.n_segment
    n_obs_per_seg = args.n_obs_per_seg if args.n_obs_per_seg else config.n_obs_per_seg
    batch_size_ivae = args.ivae_batch_size if args.ivae_batch_size else config.ivae.batch_size
    lr_ivae = args.lr_ivae if args.lr_ivae else config.ivae.lr
    mi_ivae = args.ivae_max_iter_per_epoch if args.ivae_max_iter_per_epoch else config.ivae.max_iter_per_epoch

    # MISA config
    input_dim = [latent_dim] * n_modality
    output_dim = [latent_dim] * n_modality
    subspace = config.subspace
    if subspace.lower() == 'iva':
        subspace = [torch.eye(dd, device=device) for dd in output_dim]
    scale_control = config.misa.scale_control

    eta = config.misa.eta
    beta = config.misa.beta
    lam = config.misa.lam

    if len(eta) > 0:
        eta = torch.tensor(eta, dtype=torch.float32, device=device)
        if len(eta) == 1:
            eta = eta*torch.ones(subspace[0].size(-2), device=device)
    
    if len(beta) > 0:
        beta = torch.tensor(beta, dtype=torch.float32, device=device)
        if len(beta) == 1:
            beta = beta*torch.ones(subspace[0].size(-2), device=device)
    
    if config.misa.fix_var:
        # set the variance to pi^2 / 3 for any parameter choice and any dimension
        nu = [(2*eta[i]+n_modality-1)/(2*beta[i]) for i in range(len(lam))]
        lam = [(3*math.gamma(nu[i]+(1/beta[i]))/((np.pi**2)*n_modality*math.gamma(nu[i])))**beta[i] for i in range(len(lam))]

    if len(lam) > 0:
        lam = torch.tensor(lam, dtype=torch.float32, device=device)
        if len(lam) == 1:
            lam = lam*torch.ones(subspace[0].size(-2), device=device)

    # lr_misa = args.lr_misa if args.lr_misa else config.misa.lr
    lr_misa_init = args.lr_misa_init if args.lr_misa_init else config.misa.lr_init
    lr_misa_target = args.lr_misa_target if args.lr_misa_target else config.misa.lr_target
    lr_misa_decay = args.lr_misa_decay if args.lr_misa_decay else config.misa.lr_decay
    lr_misa_schedule = get_misa_lr_schedule(args, config)
    batch_size_misa = args.misa_batch_size if args.misa_batch_size else config.misa.batch_size
    betas = args.misa_adam_betas if args.misa_adam_betas else config.misa.adam_betas
    betas_strlist = betas.split('-')
    betas_floatlist = [float(b) for b in betas_strlist]
    adam_betas = tuple(betas_floatlist)

    # initialization config
    init_method = config.init.method
    mgpca_segnorm = config.init.mgpca_segnorm

    epoch_interval = 5 # save result every n epochs
    loss_ivae = {'train':np.zeros(n_epoch), 'valid':np.zeros(n_epoch), 'test':np.zeros(n_epoch)}
    loss_misa = {'train':np.zeros((n_epoch, n_segment)), 'valid':np.zeros((n_epoch, n_segment)), 'test':np.zeros((n_epoch, n_segment))}
    res_recovered_source = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    
    if experiment == "sim":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg*3, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

        weight_init_list = []
    
    elif experiment == "sim-img":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_img_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

        weight_init_list = []
    
    elif experiment == "img":
        data = sio.loadmat(data_path)
        
        x_train, y_train, x_valid, y_valid, x_test, y_test = split_img_data(data)

        res_ground_truth_source = {}

        weight_init_list = []
        # weight_init_list = [ np.eye(latent_dim) for _ in range(n_modality) ]
    
    mi_misa = mi_ivae
    
    print(f'Running {method} experiment with L={n_layer}; n_obs_per_seg={n_obs_per_seg}; n_seg={n_segment}; n_source={latent_dim}; seed={seed}; n_epoch={n_epoch}; max_iter_per_epoch={mi_ivae}; lr_ivae={lr_ivae}; lr_misa={lr_misa_init} ({lr_misa_schedule})')
    
    data_dim = x_train.shape[1]
    aux_dim = y_train.shape[1]

    loader_params = {}  # datasets already live on `device`; forked workers and pinning fail on CUDA tensors

    # create iMVAE data loaders
    dset_train = ConditionalDataset(x_train.astype(np.float32), y_train.astype(np.float32), device)
    data_loader_train = DataLoader(dset_train, shuffle=True, batch_size=batch_size_ivae, **loader_params)
    dset_valid = ConditionalDataset(x_valid.astype(np.float32), y_valid.astype(np.float32), device)
    data_loader_valid = DataLoader(dset_valid, shuffle=False, batch_size=batch_size_ivae, **loader_params)
    dset_test = ConditionalDataset(x_test.astype(np.float32), y_test.astype(np.float32), device)
    data_loader_test = DataLoader(dset_test, shuffle=False, batch_size=batch_size_ivae, **loader_params)
    
    # create a list of MISA segment-specific data loaders
    segment_shuffled = np.arange(n_segment)
    np.random.shuffle(segment_shuffled)
    
    sdl_list_train, sdl_list_valid, sdl_list_test = [], [], []

    for seg in range(n_segment):
        if experiment == "sim":
            y_seg_train = y_train[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg]
            x_seg_train = x_train[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,:]
            y_seg_valid = y_valid[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg]
            x_seg_valid = x_valid[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,:]
            y_seg_test = y_test[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg]
            x_seg_test = x_test[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,:]
        elif experiment == "sim-img":
            n_obs_per_seg_train = int(n_obs_per_seg*0.6)
            n_obs_per_seg_valid = int(n_obs_per_seg*0.2)
            n_obs_per_seg_test = n_obs_per_seg - n_obs_per_seg_train - n_obs_per_seg_valid
            y_seg_train = y_train[seg*n_obs_per_seg_train:(seg+1)*n_obs_per_seg_train]
            x_seg_train = x_train[seg*n_obs_per_seg_train:(seg+1)*n_obs_per_seg_train,:,:]
            y_seg_valid = y_valid[seg*n_obs_per_seg_valid:(seg+1)*n_obs_per_seg_valid]
            x_seg_valid = x_valid[seg*n_obs_per_seg_valid:(seg+1)*n_obs_per_seg_valid,:,:]
            y_seg_test = y_test[seg*n_obs_per_seg_test:(seg+1)*n_obs_per_seg_test]
            x_seg_test = x_test[seg*n_obs_per_seg_test:(seg+1)*n_obs_per_seg_test,:,:]
        elif experiment == "img":
            ind_train = np.where(y_train[:,seg]==1)[0]
            y_seg_train = y_train[ind_train,:]
            x_seg_train = x_train[ind_train,:,:]
            ind_valid = np.where(y_valid[:,seg]==1)[0]
            y_seg_valid = y_valid[ind_valid,:]
            x_seg_valid = x_valid[ind_valid,:,:]
            ind_test = np.where(y_test[:,seg]==1)[0]
            y_seg_test = y_test[ind_test,:]
            x_seg_test = x_test[ind_test,:,:]
        
        # remove mean of segment
        x_seg_dm_train = x_seg_train - np.mean(x_seg_train, axis=0)
        x_seg_dm_valid = x_seg_valid - np.mean(x_seg_valid, axis=0)
        x_seg_dm_test = x_seg_test - np.mean(x_seg_test, axis=0)
        ds_train = ConditionalDataset(x_seg_dm_train.astype(np.float32), y_seg_train.astype(np.float32), device)
        ds_valid = ConditionalDataset(x_seg_dm_valid.astype(np.float32), y_seg_valid.astype(np.float32), device)
        ds_test = ConditionalDataset(x_seg_dm_test.astype(np.float32), y_seg_test.astype(np.float32), device)
        data_loader_train = DataLoader(ds_train, shuffle=False, batch_size=len(ds_train), **loader_params)
        data_loader_valid = DataLoader(ds_valid, shuffle=False, batch_size=len(ds_valid), **loader_params)
        data_loader_test = DataLoader(ds_test, shuffle=False, batch_size=len(ds_test), **loader_params)
        sdl_list_train.append(data_loader_train)
        sdl_list_valid.append(data_loader_valid)
        sdl_list_test.append(data_loader_test)

    # remove mean across subjects for each modality prior to MGPCA
    x_train_mean = x_train.mean(axis=0)[None,:,:]
    x_train_rm = x_train - x_train_mean

    if init_method == 'mgpca' and experiment in ['sim', 'sim-img']:
        s_init, w_mgpca = mgpca_init(x_train, n_modality, latent_dim, y_train, mgpca_segnorm)

    elif init_method == 'permica' and experiment in ['sim', 'sim-img']:
        s_init = permica_init(x_train, y_train)

    elif init_method == 'mgpca-ica' and experiment in ['sim', 'sim-img']:
        s_init = mgpca_ica_init(x_train, n_modality, latent_dim, y_train, mgpca_segnorm)

    elif init_method == 'mgpca-gica' and experiment in ['sim', 'sim-img']:
        s_init = mgpca_gica_init(x_train, n_modality, latent_dim, y_train, mgpca_segnorm)

    # initiate iMVAE model for each modality    
    ckpt_file_imvae = os.path.join(args.run, 'checkpoints', f'{experiment}_{method}_imvae_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}_epoch{n_epoch}_maxiter{mi_ivae}_lrivae{lr_ivae}_lrmisa{misa_lr_tag(lr_misa_init, lr_misa_target, lr_misa_decay, lr_misa_schedule)}_betas{adam_betas[0]}-{adam_betas[1]}.pt')
    
    model_ivae = iMVAE(latent_dim, 
                    data_dim, 
                    aux_dim, 
                    device=device, 
                    n_layer=n_layer, 
                    hidden_dim=hidden_dim)
    
    model_ivae, _ = iVAE_wrapper(data_loader=data_loader_train, batch_size=batch_size_ivae, 
                                n_layer=n_layer, cuda=cuda, max_iter=mi_ivae, lr=lr_ivae,
                                ckpt_file=ckpt_file_imvae, model=model_ivae, data_loader_valid=data_loader_valid)
    
    model_ivae.set_aux(False)

    model_misa = MISA(weights=weight_init_list,
                    index=index, 
                    subspace=subspace, 
                    eta=eta, 
                    beta=beta, 
                    lam=lam, 
                    input_dim=input_dim, 
                    output_dim=output_dim, 
                    seed=seed, 
                    device=device,
                    model=model_ivae,
                    latent_dim=latent_dim,
                    method="imvae")

    ckpt_file_misa = os.path.join(args.run, 'checkpoints', f'{experiment}_{method}_misa_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}_epoch{n_epoch}_maxiter{mi_ivae}_lrivae{lr_ivae}_lrmisa{misa_lr_tag(lr_misa_init, lr_misa_target, lr_misa_decay, lr_misa_schedule)}_betas{adam_betas[0]}-{adam_betas[1]}.pt')

    for e in range(n_epoch):
        print(f'Epoch: {e}')
        
        lr_misa = update_misa_lr(e, lr_misa_init if e == 0 else lr_misa, lr_misa_init, lr_misa_target,
                                 lr_misa_decay, 5e-6, lr_misa_schedule, adam_betas)

        # loop MISA through segments
        # remove the mean of segment because MISA loss assumes zero mean
        # randomize segment order
        for it in range(mi_misa):
            for ind_seg, seg in enumerate(segment_shuffled):
                model_misa, [rs_misa_train, rs_misa_valid], [loss_misa['train'][e,seg], loss_misa['valid'][e,seg]], res_misa_dict = \
                    deepmisa_wrapper(data_loader=sdl_list_train[seg], test_data_loader=sdl_list_valid[seg], n_iter=1, 
                                    lr=lr_misa, adam_betas=adam_betas, device=device, ckpt_file=ckpt_file_misa,
                                    model_MISA=model_misa, scale_control=scale_control)
                                    
                _, rs_misa_test, loss_misa['test'][e,seg], _ = \
                    deepmisa_wrapper(test=True, data_loader=sdl_list_test[seg], device=device, ckpt_file=ckpt_file_misa, 
                                    model_MISA=model_misa, scale_control=scale_control)

        model_misa.input_model.set_aux(True)
        # print(f"model_misa.input_model.use_aux = {model_misa.input_model.use_aux}")
        model_misa.input_model, [loss_ivae['train'][e], loss_ivae['valid'][e]] = \
            iVAE_wrapper(data_loader=data_loader_train, batch_size=batch_size_ivae, 
                        n_layer=n_layer, cuda=cuda, max_iter=mi_ivae, lr=lr_ivae, 
                        ckpt_file=ckpt_file_imvae, test=False, model=model_misa.input_model, 
                        data_loader_valid=data_loader_valid)
        
        _, loss_ivae['test'][e] = \
            iVAE_wrapper(data_loader=data_loader_test, batch_size=batch_size_ivae, 
                        n_layer=n_layer, cuda=cuda, max_iter=mi_ivae, lr=lr_ivae, 
                        ckpt_file=ckpt_file_imvae, test=True, model=model_misa.input_model, 
                        method="imvae", n_modality=n_modality)
        
        X_train, U_train = dset_train.x, dset_train.y
        # X_train, U_train = X_train.to(device), U_train.to(device)
        _, _, rs_ivae_train, _ = model_misa.input_model([X_train[:,:,m] for m in range(n_modality)], U_train)
        X_valid, U_valid = dset_valid.x, dset_valid.y
        # X_valid, U_valid = X_valid.to(device), U_valid.to(device)
        _, _, rs_ivae_valid, _ = model_misa.input_model([X_valid[:,:,m] for m in range(n_modality)], U_valid)
        X_test, U_test = dset_test.x, dset_test.y
        # X_test, U_test = X_test.to(device), U_test.to(device)
        _, _, rs_ivae_test, _ = model_misa.input_model([X_test[:,:,m] for m in range(n_modality)], U_test)

        model_misa.input_model.set_aux(False)
        # print(f"model_misa.input_model.use_aux = {model_misa.input_model.use_aux}")

        # store test results every epoch_interval epochs
        if e % epoch_interval == 0:
            res_recovered_source[e].append({'train': [rs.detach().cpu().numpy() for rs in rs_ivae_train], 
                                            'valid': [rs.detach().cpu().numpy() for rs in rs_ivae_valid], 
                                            'test': [rs.detach().cpu().numpy() for rs in rs_ivae_test]})

    end = time.time()
    t = (end - start) / 60
    print(f"Total time: {t:.3f} minutes")
    
    # prepare output
    Results = {
        'loss_ivae': loss_ivae,
        'loss_misa': loss_misa,
        'ground_truth_source': res_ground_truth_source,
        'recovered_source': res_recovered_source
    }

    return Results


def run_deepiva(args, config, method="diva"):
    # wandb.init(project=method, entity="deepmisa")
    start = time.time()
    
    seed = args.seed if args.seed else config.seed
    set_seed(seed)
    
    data_path = args.data_path
    n_modality = config.n_modality
    index = slice(0, n_modality)
    experiment = config.experiment
    dataset = config.dataset
    n_layer = args.n_layer if args.n_layer else config.n_layer
    n_epoch = args.n_epoch if args.n_epoch else config.n_epoch
    cuda = torch.cuda.is_available()
    device = torch.device('cuda') if cuda else torch.device('cpu')

    # iVAE config
    latent_dim = args.n_source if args.n_source else config.latent_dim
    hidden_dim = config.ivae.hidden_dim if config.ivae.hidden_dim != [] else latent_dim * 2
    if getattr(args, 'ivae_hidden_dim', None):
        hidden_dim = args.ivae_hidden_dim
    n_segment = args.n_segment if args.n_segment else config.n_segment
    n_obs_per_seg = args.n_obs_per_seg if args.n_obs_per_seg else config.n_obs_per_seg
    batch_size_ivae = args.ivae_batch_size if args.ivae_batch_size else config.ivae.batch_size
    lr_ivae = args.lr_ivae if args.lr_ivae else config.ivae.lr
    mi_ivae = args.ivae_max_iter_per_epoch if args.ivae_max_iter_per_epoch else config.ivae.max_iter_per_epoch
    activation, residual, warm_start = get_ivae_arch(args, config)

    # MISA config
    input_dim = [latent_dim] * n_modality
    output_dim = [latent_dim] * n_modality
    subspace = config.subspace
    if subspace.lower() == 'iva':
        subspace = [torch.eye(dd, device=device) for dd in output_dim]
    scale_control = config.misa.scale_control

    eta = config.misa.eta
    beta = config.misa.beta
    lam = config.misa.lam

    if len(eta) > 0:
        eta = torch.tensor(eta, dtype=torch.float32, device=device)
        if len(eta) == 1:
            eta = eta*torch.ones(subspace[0].size(-2), device=device)
    
    if len(beta) > 0:
        beta = torch.tensor(beta, dtype=torch.float32, device=device)
        if len(beta) == 1:
            beta = beta*torch.ones(subspace[0].size(-2), device=device)
    
    if config.misa.fix_var:
        # set the variance to pi^2 / 3 for any parameter choice and any dimension
        nu = [(2*eta[i]+n_modality-1)/(2*beta[i]) for i in range(len(lam))]
        lam = [(3*math.gamma(nu[i]+(1/beta[i]))/((np.pi**2)*n_modality*math.gamma(nu[i])))**beta[i] for i in range(len(lam))]

    if len(lam) > 0:
        lam = torch.tensor(lam, dtype=torch.float32, device=device)
        if len(lam) == 1:
            lam = lam*torch.ones(subspace[0].size(-2), device=device)

    # lr_misa = args.lr_misa if args.lr_misa else config.misa.lr
    lr_misa_init = args.lr_misa_init if args.lr_misa_init else config.misa.lr_init
    lr_misa_target = args.lr_misa_target if args.lr_misa_target else config.misa.lr_target
    lr_misa_decay = args.lr_misa_decay if args.lr_misa_decay else config.misa.lr_decay
    lr_misa_schedule = get_misa_lr_schedule(args, config)
    batch_size_misa = args.misa_batch_size if args.misa_batch_size else config.misa.batch_size
    betas = args.misa_adam_betas if args.misa_adam_betas else config.misa.adam_betas
    betas_strlist = betas.split('-')
    betas_floatlist = [float(b) for b in betas_strlist]
    adam_betas = tuple(betas_floatlist)

    # initialization config
    init_method = config.init.method
    mgpca_segnorm = config.init.mgpca_segnorm

    epoch_interval = 5 # save result every n epochs
    loss_ivae = {'train':np.zeros((n_epoch, n_modality)), 'valid':np.zeros((n_epoch, n_modality)), 'test':np.zeros((n_epoch, n_modality))}
    loss_misa = {'train':np.zeros((n_epoch, n_segment)), 'valid':np.zeros((n_epoch, n_segment)), 'test':np.zeros((n_epoch, n_segment))}
    # res_mcc = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    # res_metric = {e: {} for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    # res_model_weight = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_recovered_source = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_recovered_source_before_mgpca = []
    res_recovered_source_after_mgpca = []
    loss_pretrain_list = []

    if experiment == "sim":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg*3, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

        weight_init_list = []
    
    elif experiment == "sim-img":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_img_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

        weight_init_list = []
    
    elif experiment == "img":
        # load neuroimaging data
        data = sio.loadmat(data_path)
        
        x_train, y_train, x_valid, y_valid, x_test, y_test = split_img_data(data)

        res_ground_truth_source = {}

        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

        weight_init_list = []
        # weight_init_list = [ np.eye(latent_dim) for _ in range(n_modality) ]
    
    elif experiment == "mnist-svhn":
        # load MNIST-SVHN data
        x_train, y_train, x_valid, y_valid, x_test, y_test = load_mnist_svhn(data_path)

        res_ground_truth_source = {}

        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

        weight_init_list = []
    
    elif experiment == "polymnist":
        # load PolyMNIST data
        x_train, y_train, x_valid, y_valid, x_test, y_test = load_polymnist(data_path)

        res_ground_truth_source = {}
        
        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

        weight_init_list = []

    mi_misa = mi_ivae
    
    print(f'Running {method} experiment with L={n_layer}; n_obs_per_seg={n_obs_per_seg}; n_seg={n_segment}; n_source={latent_dim}; seed={seed}; n_epoch={n_epoch}; max_iter_per_epoch={mi_ivae}; lr_ivae={lr_ivae}; lr_misa={lr_misa_init} ({lr_misa_schedule})')
    
    model_ivae_list = []
    ckpt_file_ivae_list = []
    data_dim = x_train.shape[1]
    aux_dim = y_train.shape[1]

    loader_params = {}  # datasets already live on `device`; forked workers and pinning fail on CUDA tensors

    # create a list of iVAE modality-specific data loaders
    dset_list_train, dset_list_valid, dset_list_test = [], [], []
    dl_list_train, dl_list_valid, dl_list_test = [], [], []
    
    for m in range(n_modality):
        dset_train = ConditionalDataset(x_train[:,:,m].astype(np.float32), y_train.astype(np.float32), device)
        data_loader_train = DataLoader(dset_train, shuffle=True, batch_size=batch_size_ivae, **loader_params)
        dset_valid = ConditionalDataset(x_valid[:,:,m].astype(np.float32), y_valid.astype(np.float32), device)
        data_loader_valid = DataLoader(dset_valid, shuffle=False, batch_size=batch_size_ivae, **loader_params)
        dset_test = ConditionalDataset(x_test[:,:,m].astype(np.float32), y_test.astype(np.float32), device)
        data_loader_test = DataLoader(dset_test, shuffle=False, batch_size=batch_size_ivae, **loader_params)
        
        dset_list_train.append(dset_train)
        dset_list_valid.append(dset_valid)
        dset_list_test.append(dset_test)
        dl_list_train.append(data_loader_train)
        dl_list_valid.append(data_loader_valid)
        dl_list_test.append(data_loader_test)
        
    # create a list of MISA segment-specific data loaders
    segment_shuffled = np.arange(n_segment)
    np.random.shuffle(segment_shuffled)
    
    sdl_list_train, sdl_list_valid, sdl_list_test = [], [], []

    for seg in range(n_segment):
        if experiment == "sim":
            y_seg_train = y_train[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg]
            x_seg_train = x_train[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,:]
            y_seg_valid = y_valid[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg]
            x_seg_valid = x_valid[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,:]
            y_seg_test = y_test[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg]
            x_seg_test = x_test[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,:]
        elif experiment == "sim-img":
            n_obs_per_seg_train = int(n_obs_per_seg*0.6)
            n_obs_per_seg_valid = int(n_obs_per_seg*0.2)
            n_obs_per_seg_test = n_obs_per_seg - n_obs_per_seg_train - n_obs_per_seg_valid
            y_seg_train = y_train[seg*n_obs_per_seg_train:(seg+1)*n_obs_per_seg_train]
            x_seg_train = x_train[seg*n_obs_per_seg_train:(seg+1)*n_obs_per_seg_train,:,:]
            y_seg_valid = y_valid[seg*n_obs_per_seg_valid:(seg+1)*n_obs_per_seg_valid]
            x_seg_valid = x_valid[seg*n_obs_per_seg_valid:(seg+1)*n_obs_per_seg_valid,:,:]
            y_seg_test = y_test[seg*n_obs_per_seg_test:(seg+1)*n_obs_per_seg_test]
            x_seg_test = x_test[seg*n_obs_per_seg_test:(seg+1)*n_obs_per_seg_test,:,:]
        elif experiment in ["img", "mnist-svhn", "polymnist"]:
            ind_train = np.where(y_train[:,seg]==1)[0]
            y_seg_train = y_train[ind_train,:]
            x_seg_train = x_train[ind_train,:,:]
            ind_valid = np.where(y_valid[:,seg]==1)[0]
            y_seg_valid = y_valid[ind_valid,:]
            x_seg_valid = x_valid[ind_valid,:,:]
            ind_test = np.where(y_test[:,seg]==1)[0]
            y_seg_test = y_test[ind_test,:]
            x_seg_test = x_test[ind_test,:,:]
        
        # remove mean of segment
        x_seg_dm_train = x_seg_train - np.mean(x_seg_train, axis=0)
        x_seg_dm_valid = x_seg_valid - np.mean(x_seg_valid, axis=0)
        x_seg_dm_test = x_seg_test - np.mean(x_seg_test, axis=0)
        ds_train = ConditionalDataset(x_seg_dm_train.astype(np.float32), y_seg_train.astype(np.float32), device)
        ds_valid = ConditionalDataset(x_seg_dm_valid.astype(np.float32), y_seg_valid.astype(np.float32), device)
        ds_test = ConditionalDataset(x_seg_dm_test.astype(np.float32), y_seg_test.astype(np.float32), device)
        data_loader_train = DataLoader(ds_train, shuffle=False, batch_size=len(ds_train), **loader_params)
        data_loader_valid = DataLoader(ds_valid, shuffle=False, batch_size=len(ds_valid), **loader_params)
        data_loader_test = DataLoader(ds_test, shuffle=False, batch_size=len(ds_test), **loader_params)
        sdl_list_train.append(data_loader_train)
        sdl_list_valid.append(data_loader_valid)
        sdl_list_test.append(data_loader_test)

    # remove mean across subjects for each modality prior to MGPCA
    x_train_mean = x_train.mean(axis=0)[None,:,:]
    x_train_rm = x_train - x_train_mean

    if init_method == 'mgpca' and experiment in ['sim', 'sim-img']:
        s_init, w_mgpca = mgpca_init(x_train, n_modality, latent_dim, y_train, mgpca_segnorm)

    elif init_method == 'permica' and experiment in ['sim', 'sim-img']:
        s_init = permica_init(x_train, y_train)

    elif init_method == 'mgpca-ica' and experiment in ['sim', 'sim-img']:
        s_init = mgpca_ica_init(x_train, n_modality, latent_dim, y_train, mgpca_segnorm)

    elif init_method == 'mgpca-gica' and experiment in ['sim', 'sim-img']:
        s_init = mgpca_gica_init(x_train, n_modality, latent_dim, y_train, mgpca_segnorm)

    # initiate iVAE model for each modality
    seeds_ivae = np.random.randint(0, n_modality*100, n_modality)
    
    for m in range(n_modality):
        ckpt_file = os.path.join(args.run, 'checkpoints', f'{experiment}_{method}_ivae_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}_modality{m+1}_epoch{n_epoch}_maxiter{mi_ivae}_lrivae{lr_ivae}_lrmisa{misa_lr_tag(lr_misa_init, lr_misa_target, lr_misa_decay, lr_misa_schedule)}_betas{adam_betas[0]}-{adam_betas[1]}.pt')
        ckpt_file_ivae_list.append(ckpt_file)

        model_ivae = iVAE(latent_dim, 
                        data_dim, 
                        aux_dim, 
                        activation=activation, 
                        device=device, 
                        n_layer=n_layer, 
                        hidden_dim=hidden_dim,
                        method=method,
                        seed=seeds_ivae[m],
                        residual=residual)
        model_ivae = initialize_from_linear_checkpoint(model_ivae, warm_start, m)
        
        X_train, U_train = dset_list_train[m].x, dset_list_train[m].y
        _, _, rs_ivae_before_mgpca_train, _ = model_ivae(X_train, U_train)
        X_valid, U_valid = dset_list_valid[m].x, dset_list_valid[m].y
        _, _, rs_ivae_before_mgpca_valid, _ = model_ivae(X_valid, U_valid)
        X_test, U_test = dset_list_test[m].x, dset_list_test[m].y
        _, _, rs_ivae_before_mgpca_test, _ = model_ivae(X_test, U_test)
        
        res_recovered_source_before_mgpca.append({'train':rs_ivae_before_mgpca_train.detach().cpu().numpy(),
                                                  'valid':rs_ivae_before_mgpca_valid.detach().cpu().numpy(),
                                                  'test':rs_ivae_before_mgpca_test.detach().cpu().numpy()})

        if init_method == 'mvica':
            # initialize iVAE weights with multi-view ICA initial sources from PCA and perm ICA
            fname = os.path.join(args.run, f"res_mvica_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}.p")
            if os.path.exists(fname):
                print(f'Loading multi-view ICA weights {fname}')
                res = pickle.load(open(fname, 'rb'))
                s_init_mvica = res['initial_recovered_source'][m]['train']
                print('Initializing iVAE using multi-view ICA weights')
                model_ivae, _ = iVAE_init_wrapper(X=x_train[:,:,m], U=y_train, S=s_init_mvica, model=model_ivae, batch_size=batch_size_ivae)
            else:
                print(f'File {fname} not found. Initializing iVAE using random weights.')
        elif init_method in ['permica', 'mgpca', 'mgpca-ica', 'mgpca-gica']:
            print(f'Initializing iVAE using {init_method} weights')
            if experiment in ['sim', 'sim-img']:
                model_ivae, loss_pretrain = iVAE_init_wrapper(X=x_train[:,:,m], U=y_train, S=s_init[m], model=model_ivae, batch_size=batch_size_ivae, mi_ivae=1000)
            elif experiment == 'img':
                model_ivae, loss_pretrain = iVAE_init_wrapper(X=x_train[:,:,m], U=y_train, S=x_train[:,:,m], model=model_ivae, batch_size=batch_size_ivae, mi_ivae=1000)
            loss_pretrain_list.append(loss_pretrain)

        X_train, U_train = dset_list_train[m].x, dset_list_train[m].y
        _, _, rs_ivae_after_mgpca_train, _ = model_ivae(X_train, U_train)
        X_valid, U_valid = dset_list_valid[m].x, dset_list_valid[m].y
        _, _, rs_ivae_after_mgpca_valid, _ = model_ivae(X_valid, U_valid)
        X_test, U_test = dset_list_test[m].x, dset_list_test[m].y
        _, _, rs_ivae_after_mgpca_test, _ = model_ivae(X_test, U_test)

        res_recovered_source_after_mgpca.append({'train':rs_ivae_after_mgpca_train.detach().cpu().numpy(),
                                                 'valid':rs_ivae_after_mgpca_valid.detach().cpu().numpy(),
                                                 'test':rs_ivae_after_mgpca_test.detach().cpu().numpy()})

        model_ivae, _ = iVAE_wrapper(data_loader=dl_list_train[m], batch_size=batch_size_ivae, 
                                    n_layer=n_layer, cuda=cuda, max_iter=mi_ivae, lr=lr_ivae,
                                    ckpt_file=ckpt_file, seed=seeds_ivae[m], model=model_ivae, 
                                    data_loader_valid=dl_list_valid[m])
        
        model_ivae_list.append(model_ivae)
    
    for m in range(n_modality):
        model_ivae_list[m].set_aux(False)

    model_misa = MISA(weights=weight_init_list,
                    index=index, 
                    subspace=subspace, 
                    eta=eta, 
                    beta=beta, 
                    lam=lam, 
                    input_dim=input_dim, 
                    output_dim=output_dim, 
                    seed=seed, 
                    device=device,
                    model=model_ivae_list,
                    latent_dim=latent_dim,
                    method="deepiva")

    ckpt_file_misa = os.path.join(args.run, 'checkpoints', f'{experiment}_{method}_misa_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}_epoch{n_epoch}_maxiter{mi_ivae}_lrivae{lr_ivae}_lrmisa{misa_lr_tag(lr_misa_init, lr_misa_target, lr_misa_decay, lr_misa_schedule)}_betas{adam_betas[0]}-{adam_betas[1]}.pt')

    # update iVAE and MISA model weights
    # run iVAE per modality
    # lr_misa_init2 = 1.15e-4
    # lr_misa_target2 = 1.1563e-5
    # lr_misa_decay2 = 15
    # epoch_switch = 500

    for e in range(n_epoch):
        print(f'Epoch: {e}')
        
        lr_misa = update_misa_lr(e, lr_misa_init if e == 0 else lr_misa, lr_misa_init, lr_misa_target,
                                 lr_misa_decay, 1e-5, lr_misa_schedule, adam_betas)

        # if e > 0 and e < epoch_switch and e % lr_misa_decay == 0 and np.abs(lr_misa - lr_misa_target) > 1e-5: # TODO adjust this delta to be in the same scale as target lr
        #     lr_misa -= 1e-5
        #     print(f'\nEpoch: {e}, MISA current learning rate: {lr_misa}, target learning rate: {lr_misa_target}, decay: 1e-5 every {lr_misa_decay} epochs, Adam betas: {adam_betas} \n')
        # elif e == epoch_switch:
        #     # lr_misa = lr_misa_init2
        #     lr_misa -= 1e-5
        #     adam_betas = (0.97, 0.7125)
        #     print(f'\nEpoch: {e}, MISA current learning rate: {lr_misa}, Adam betas: {adam_betas} \n')
        # elif e > epoch_switch and (e - epoch_switch) % lr_misa_decay2 == 0 and np.abs(lr_misa - lr_misa_target2) > 1e-5:
        #     lr_misa -= 1e-5
        #     print(f'\nEpoch: {e}, MISA current learning rate: {lr_misa}, target learning rate: {lr_misa_target2}, decay: 1e-5 every {lr_misa_decay2} epochs, Adam betas: {adam_betas} \n')
        
        # loop MISA through segments
        # remove the mean of segment because MISA loss assumes zero mean
        # randomize segment order
        for it in range(mi_misa):
            for ind_seg, seg in enumerate(segment_shuffled):
                model_misa, [rs_misa_train, rs_misa_valid], [loss_misa['train'][e,seg], loss_misa['valid'][e,seg]], res_misa_dict = \
                    deepmisa_wrapper(data_loader=sdl_list_train[seg], test_data_loader=sdl_list_valid[seg], n_iter=1, 
                                    lr=lr_misa, adam_betas=adam_betas, device=device, ckpt_file=ckpt_file_misa,
                                    model_MISA=model_misa, scale_control=scale_control)
                                    
                _, rs_misa_test, loss_misa['test'][e,seg], _ = \
                    deepmisa_wrapper(test=True, data_loader=sdl_list_test[seg], device=device, ckpt_file=ckpt_file_misa, 
                                    model_MISA=model_misa, scale_control=scale_control)

        for m in range(n_modality):
            model_misa.input_model[m].set_aux(True)
            # print(f"model_misa.input_model[{m}].use_aux = {model_misa.input_model[m].use_aux}")
            model_misa.input_model[m], [loss_ivae['train'][e,m], loss_ivae['valid'][e,m]] = \
                iVAE_wrapper(data_loader=dl_list_train[m], batch_size=batch_size_ivae, 
                            n_layer=n_layer, cuda=cuda, max_iter=mi_ivae, lr=lr_ivae, 
                            ckpt_file=ckpt_file_ivae_list[m], seed=seeds_ivae[m], test=False, 
                            model=model_misa.input_model[m], data_loader_valid=dl_list_valid[m])
            
            _, loss_ivae['test'][e,m] = \
                iVAE_wrapper(data_loader=dl_list_test[m], batch_size=batch_size_ivae, 
                            n_layer=n_layer, cuda=cuda, max_iter=mi_ivae, lr=lr_ivae, 
                            ckpt_file=ckpt_file_ivae_list[m], seed=seeds_ivae[m], test=True, 
                            model=model_misa.input_model[m])
            
            X_train, U_train = dset_list_train[m].x, dset_list_train[m].y
            # X_train, U_train = X_train.to(device), U_train.to(device)
            _, _, rs_ivae_train, _ = model_misa.input_model[m](X_train, U_train)
            X_valid, U_valid = dset_list_valid[m].x, dset_list_valid[m].y
            # X_valid, U_valid = X_valid.to(device), U_valid.to(device)
            _, _, rs_ivae_valid, _ = model_misa.input_model[m](X_valid, U_valid)
            X_test, U_test = dset_list_test[m].x, dset_list_test[m].y
            # X_test, U_test = X_test.to(device), U_test.to(device)
            _, _, rs_ivae_test, _ = model_misa.input_model[m](X_test, U_test)
            
            model_misa.input_model[m].set_aux(False)
            # print(f"model_misa.input_model[{m}].use_aux = {model_misa.input_model[m].use_aux}")

            # store test results every epoch_interval epochs
            if e % epoch_interval == 0:
                rs_ivae_train = rs_ivae_train.detach().cpu().numpy()
                rs_ivae_valid = rs_ivae_valid.detach().cpu().numpy()
                rs_ivae_test = rs_ivae_test.detach().cpu().numpy()
                res_recovered_source[e].append({'train':rs_ivae_train, 'valid':rs_ivae_valid, 'test':rs_ivae_test})
            """
                if experiment in ['sim', 'sim-img']:
                    if experiment == 'sim':
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(rs_ivae_train, s_train[:,:,m], y_train), \
                                            'valid': mean_corr_coef_per_segment(rs_ivae_valid, s_valid[:,:,m], y_valid), \
                                            'test': mean_corr_coef_per_segment(rs_ivae_test, s_test[:,:,m], y_test)})
                    elif experiment == 'sim-img':
                        # res_mcc[e].append({'train': mean_corr_coef(rs_ivae_train, s_train[:,:,m]), \
                        #                     'valid': mean_corr_coef(rs_ivae_valid, s_valid[:,:,m]), \
                        #                     'test': mean_corr_coef(rs_ivae_test, s_test[:,:,m])})
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(rs_ivae_train, s_train[:,:,m], y_train), \
                                            'valid': mean_corr_coef_per_segment(rs_ivae_valid, s_valid[:,:,m], y_valid), \
                                            'test': mean_corr_coef_per_segment(rs_ivae_test, s_test[:,:,m], y_test), \
                                            'valid_test': mean_corr_coef_per_segment(np.concatenate([rs_ivae_valid, rs_ivae_test], axis=0), \
                                                                                     np.concatenate([s_valid[:,:,m], s_test[:,:,m]], axis=0), \
                                                                                     np.concatenate([y_valid, y_test], axis=0))})
                    
                    if m == n_modality - 1:
                        rs_train = np.dstack([r['train'] for r in res_recovered_source[e]])
                        rs_valid = np.dstack([r['valid'] for r in res_recovered_source[e]])
                        rs_test = np.dstack([r['test'] for r in res_recovered_source[e]])
                        metric_train = MMSE(rs_train, s_train, y_train)
                        metric_valid = MMSE(rs_valid, s_valid, y_valid)
                        metric_test = MMSE(rs_test, s_test, y_test)
                        res_metric[e] = {'train': metric_train, 'valid': metric_valid, 'test': metric_test}
                        if experiment == 'sim-img':
                            metric_valid_test = MMSE(np.concatenate([rs_valid, rs_test], axis=0), \
                                                     np.concatenate([s_valid, s_test], axis=0), \
                                                     np.concatenate([y_valid, y_test], axis=0))
                            res_metric[e]['valid_test'] = metric_valid_test
                
                if m == n_modality - 1:
                    rs_valid = [r['valid'] for r in res_recovered_source[e]]
                    mcc_valid, _ = mean_corr_coef_per_segment(rs_valid[0], rs_valid[1], y_valid)
                    current_mcc_valid = mcc_valid[0] # cross-modal MCC
                    # current_mcc_valid = np.mean([res_mcc[e][m]['valid'][0][0] for m in range(n_modality)]) # mean of unimodal MCCs
                    if e == 0:
                        best_mcc_valid = current_mcc_valid
                    if current_mcc_valid >= best_mcc_valid:
                        for m in range(n_modality):
                            ckpt_file_ivae_best = ckpt_file_ivae_list[m].replace('.pt', '_best.pt')
                            shutil.copyfile(ckpt_file_ivae_list[m], ckpt_file_ivae_best)
                        ckpt_file_misa_best = ckpt_file_misa.replace('.pt', '_best.pt')
                        shutil.copyfile(ckpt_file_misa, ckpt_file_misa_best)
                        # average loss across segments
                        loss_ivae_train = np.mean(loss_ivae['train'][e,:])
                        loss_misa_train = np.mean(loss_misa['train'][e,:])
                        loss_ivae_valid = np.mean(loss_ivae['valid'][e,:])
                        loss_misa_valid = np.mean(loss_misa['valid'][e,:])
                        loss_ivae_test = np.mean(loss_ivae['test'][e,:])
                        loss_misa_test = np.mean(loss_misa['test'][e,:])
                        print(f"Epoch: {e}; iVAE training loss: {loss_ivae_train}; MISA training loss: {loss_misa_train}; \
                              iVAE validation loss: {loss_ivae_valid}; MISA validation loss: {loss_misa_valid}; \
                              iVAE test loss: {loss_ivae_test}; MISA test loss: {loss_misa_test}; \
                              Validation MCC: {current_mcc_valid}; Saved checkpoint to: {ckpt_file_misa_best}")
                        best_mcc_valid = current_mcc_valid
                        best_epoch = e
            """
    end = time.time()
    t = (end - start) / 60
    print(f"Total time: {t:.3f} minutes")
    
    # prepare output
    Results = {
        'loss_ivae': loss_ivae,
        'loss_misa': loss_misa,
        # 'loss_pretrain': loss_pretrain_list,
        'ground_truth_source': res_ground_truth_source,
        'recovered_source': res_recovered_source,
        'dataset': res_dataset,
        # 'recovered_source_before_mgpca': res_recovered_source_before_mgpca,
        # 'recovered_source_after_mgpca': res_recovered_source_after_mgpca,
        # 'mcc': res_mcc,
        # 'metric': res_metric,
        # 'model_weight': res_model_weight,
        # 'best_epoch': best_epoch
    }

    return Results


def run_ivae(args, config, method="ivae"):
    # wandb.init(project=method, entity="deepmisa")
    start = time.time()

    seed = args.seed if args.seed else config.seed
    set_seed(seed)
    data_path = args.data_path
    n_modality = config.n_modality
    experiment = config.experiment
    dataset = config.dataset
    n_layer = args.n_layer if args.n_layer else config.n_layer
    n_epoch = args.n_epoch if args.n_epoch else config.n_epoch
    cuda = torch.cuda.is_available()
    device = torch.device('cuda') if cuda else torch.device('cpu')
    
    # iVAE config
    latent_dim = args.n_source if args.n_source else config.latent_dim
    hidden_dim = config.ivae.hidden_dim if config.ivae.hidden_dim != [] else latent_dim * 2
    if getattr(args, 'ivae_hidden_dim', None):
        hidden_dim = args.ivae_hidden_dim
    n_segment = args.n_segment if args.n_segment else config.n_segment
    n_obs_per_seg = args.n_obs_per_seg if args.n_obs_per_seg else config.n_obs_per_seg
    batch_size_ivae = args.ivae_batch_size if args.ivae_batch_size else config.ivae.batch_size
    lr_ivae = args.lr_ivae if args.lr_ivae else config.ivae.lr
    mi_ivae = args.ivae_max_iter_per_epoch if args.ivae_max_iter_per_epoch else config.ivae.max_iter_per_epoch
    activation, residual, warm_start = get_ivae_arch(args, config)
    init_method = config.init.method
    
    epoch_interval = 5 # save result every n epochs
    best_epoch = np.zeros(n_modality)
    loss = {'train':np.zeros((n_epoch, n_modality)), 'valid':np.zeros((n_epoch, n_modality)), 'test':np.zeros((n_epoch, n_modality))}
    res_mcc = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_metric = {e: {} for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_recovered_source = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_recovered_source_before_mgpca = []
    res_recovered_source_after_mgpca = []

    if experiment == "sim":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg*3, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)
        
        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}
        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

    elif experiment == "sim-img":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_img_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}
        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

    elif experiment == "img":
        data = sio.loadmat(data_path)
        
        x_train, y_train, x_valid, y_valid, x_test, y_test = split_img_data(data)

        res_ground_truth_source = {}
        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

    elif experiment == "mnist-svhn":
        # load MNIST-SVHN data
        x_train, y_train, x_valid, y_valid, x_test, y_test = load_mnist_svhn(data_path)

        res_ground_truth_source = {}
        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

    elif experiment == "polymnist":
        x_train, y_train, x_valid, y_valid, x_test, y_test = load_polymnist(data_path)

        res_ground_truth_source = {}
        res_dataset = {'train': (x_train, y_train), 'valid': (x_valid, y_valid), 'test': (x_test, y_test)}

    print(f'Running {method} experiment with L={n_layer}; n_obs_per_seg={n_obs_per_seg}; n_seg={n_segment}; n_source={latent_dim}; seed={seed}; n_epoch={n_epoch}; max_iter_per_epoch={mi_ivae}; lr_ivae={lr_ivae}')
    
    # intiate iVAE model for each modality
    model_ivae_list = []
    data_dim = x_train.shape[1]
    aux_dim = y_train.shape[1]

    loader_params = {}  # datasets already live on `device`; forked workers and pinning fail on CUDA tensors

    # create a list of iVAE modality-specific data loaders
    dset_list_train, dset_list_valid, dset_list_test = [], [], []
    dl_list_train, dl_list_valid, dl_list_test = [], [], []
    
    for m in range(n_modality):
        dset_train = ConditionalDataset(x_train[:,:,m].astype(np.float32), y_train.astype(np.float32), device)
        data_loader_train = DataLoader(dset_train, shuffle=True, batch_size=batch_size_ivae, **loader_params)
        dset_valid = ConditionalDataset(x_valid[:,:,m].astype(np.float32), y_valid.astype(np.float32), device)
        data_loader_valid = DataLoader(dset_valid, shuffle=False, batch_size=batch_size_ivae, **loader_params)
        dset_test = ConditionalDataset(x_test[:,:,m].astype(np.float32), y_test.astype(np.float32), device)
        data_loader_test = DataLoader(dset_test, shuffle=False, batch_size=batch_size_ivae, **loader_params)
        
        dset_list_train.append(dset_train)
        dset_list_valid.append(dset_valid)
        dset_list_test.append(dset_test)
        dl_list_train.append(data_loader_train)
        dl_list_valid.append(data_loader_valid)
        dl_list_test.append(data_loader_test)

    # remove mean across subjects for each modality prior to MGPCA
    x_train_mean = x_train.mean(axis=0)[None,:,:]
    x_train_rm = x_train - x_train_mean

    if init_method == 'mgpca' and experiment in ["sim", "sim-img"]:
        s_init_mgpca_rm, w_mgpca = run_mgpca(X=[x_train_rm[:,:,m].T for m in range(n_modality)], 
                                            n_source=latent_dim, 
                                            U=y_train)
        # add transformed data mean to MGPCA sources
        s_init_mgpca = []
        for m, sm in enumerate(s_init_mgpca_rm):
            s_init_mgpca.append(sm + x_train_mean[:,:,m] @ w_mgpca[m].T)

    loss_data_rec_list = []

    seeds_ivae = np.random.randint(0, n_modality*2, n_modality)

    for m in range(n_modality):
        print(f"Modality {m+1}")
        ckpt_file = os.path.join(args.run, 'checkpoints', f'{experiment}_{method}_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}_modality{m+1}_epoch{n_epoch}_maxiter{mi_ivae}_lrivae{lr_ivae}.pt')
        
        model_ivae = iVAE(latent_dim, 
                        data_dim, 
                        aux_dim, 
                        activation=activation, 
                        device=device, 
                        n_layer=n_layer, 
                        hidden_dim=hidden_dim,
                        method=method,
                        seed=seeds_ivae[m],
                        residual=residual)
        model_ivae = initialize_from_linear_checkpoint(model_ivae, warm_start, m)
        # model_ivae = torch.compile(model_ivae)

        X_train, U_train = dset_list_train[m].x, dset_list_train[m].y
        _, _, rs_ivae_before_mgpca_train, _ = model_ivae(X_train, U_train)
        X_valid, U_valid = dset_list_valid[m].x, dset_list_valid[m].y
        _, _, rs_ivae_before_mgpca_valid, _ = model_ivae(X_valid, U_valid)
        X_test, U_test = dset_list_test[m].x, dset_list_test[m].y
        _, _, rs_ivae_before_mgpca_test, _ = model_ivae(X_test, U_test)
        
        res_recovered_source_before_mgpca.append({'train':rs_ivae_before_mgpca_train.detach().cpu().numpy(),
                                                  'valid':rs_ivae_before_mgpca_valid.detach().cpu().numpy(),
                                                  'test':rs_ivae_before_mgpca_test.detach().cpu().numpy()})

        if init_method == 'mvica':
            # initialize iVAE weights with multi-view ICA initial sources from PCA and perm ICA
            fname = os.path.join(args.run, f"res_mvica_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}.p")
            if os.path.exists(fname):
                print(f'Loading multi-view ICA weights {fname}')
                res = pickle.load(open(fname, 'rb'))
                s_init_mvica = res['initial_recovered_source'][m]['train']
                model_ivae, _ = iVAE_init_wrapper(X=x_train[:,:,m], U=y_train, S=s_init_mvica, model=model_ivae, batch_size=batch_size_ivae)
            else:
                print(f'File {fname} not found. Initialize iVAE using random weights.')
        
        elif init_method == 'mgpca':
            print('Initializing iVAE using MGPCA weights')
            if experiment in ["sim", "sim-img"]:
                model_ivae, loss_data_rec = iVAE_init_wrapper(X=x_train[:,:,m], U=y_train, S=s_init_mgpca[m], model=model_ivae, batch_size=batch_size_ivae, mi_ivae=1000)
            elif experiment == 'img':
                model_ivae, loss_data_rec = iVAE_init_wrapper(X=x_train[:,:,m], U=y_train, S=x_train[:,:,m], model=model_ivae, batch_size=batch_size_ivae, mi_ivae=1000)
            loss_data_rec_list.append(loss_data_rec)

        X_train, U_train = dset_list_train[m].x, dset_list_train[m].y
        _, _, rs_ivae_after_mgpca_train, _ = model_ivae(X_train, U_train)
        X_valid, U_valid = dset_list_valid[m].x, dset_list_valid[m].y
        _, _, rs_ivae_after_mgpca_valid, _ = model_ivae(X_valid, U_valid)
        X_test, U_test = dset_list_test[m].x, dset_list_test[m].y
        _, _, rs_ivae_after_mgpca_test, _ = model_ivae(X_test, U_test)

        res_recovered_source_after_mgpca.append({'train':rs_ivae_after_mgpca_train.detach().cpu().numpy(),
                                                 'valid':rs_ivae_after_mgpca_valid.detach().cpu().numpy(),
                                                 'test':rs_ivae_after_mgpca_test.detach().cpu().numpy()})

        for e in range(n_epoch):
            print(f'Epoch: {e}')
            model_ivae, [loss['train'][e,m], loss['valid'][e,m]] = iVAE_wrapper(data_loader=dl_list_train[m], batch_size=batch_size_ivae, 
                                                                                n_layer=n_layer, cuda=cuda, max_iter=mi_ivae, lr=lr_ivae, 
                                                                                ckpt_file=ckpt_file, seed=seeds_ivae[m], test=False, model=model_ivae, 
                                                                                data_loader_valid=dl_list_valid[m])
            
            _, loss['test'][e,m] = iVAE_wrapper(data_loader=dl_list_test[m], batch_size=batch_size_ivae, 
                                                n_layer=n_layer, cuda=cuda, max_iter=mi_ivae, lr=lr_ivae, 
                                                ckpt_file=ckpt_file, seed=seeds_ivae[m], test=True, model=model_ivae)
            
            if e % epoch_interval == 0:
                X_train, U_train = dset_list_train[m].x, dset_list_train[m].y
                # X_train, U_train = X_train.to(device), U_train.to(device)
                _, _, rs_ivae_train, _ = model_ivae(X_train, U_train)
                X_valid, U_valid = dset_list_valid[m].x, dset_list_valid[m].y
                # X_valid, U_valid = X_valid.to(device), U_valid.to(device)
                _, _, rs_ivae_valid, _ = model_ivae(X_valid, U_valid)
                X_test, U_test = dset_list_test[m].x, dset_list_test[m].y
                # X_test, U_test = X_test.to(device), U_test.to(device)
                _, _, rs_ivae_test, _ = model_ivae(X_test, U_test)

                rs_ivae_train = rs_ivae_train.detach().cpu().numpy()
                rs_ivae_valid = rs_ivae_valid.detach().cpu().numpy()
                rs_ivae_test = rs_ivae_test.detach().cpu().numpy()
                res_recovered_source[e].append({'train': rs_ivae_train, 'valid': rs_ivae_valid, 'test': rs_ivae_test})
                """
                if experiment in ["sim", "sim-img"]:
                    if experiment == "sim":
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(rs_ivae_train, s_train[:,:,m], y_train), \
                                            'valid': mean_corr_coef_per_segment(rs_ivae_valid, s_valid[:,:,m], y_valid), \
                                            'test': mean_corr_coef_per_segment(rs_ivae_test, s_test[:,:,m], y_test)})
                    elif experiment == "sim-img":
                        # res_mcc[e].append({'train': mean_corr_coef(rs_ivae_train, s_train[:,:,m]), \
                        #                     'valid': mean_corr_coef(rs_ivae_valid, s_valid[:,:,m]), \
                        #                     'test': mean_corr_coef(rs_ivae_test, s_test[:,:,m])})
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(rs_ivae_train, s_train[:,:,m], y_train), \
                                            'valid': mean_corr_coef_per_segment(rs_ivae_valid, s_valid[:,:,m], y_valid), \
                                            'test': mean_corr_coef_per_segment(rs_ivae_test, s_test[:,:,m], y_test), \
                                            'valid_test': mean_corr_coef_per_segment(np.concatenate([rs_ivae_valid, rs_ivae_test], axis=0), \
                                                                                     np.concatenate([s_valid[:,:,m], s_test[:,:,m]], axis=0), \
                                                                                     np.concatenate([y_valid, y_test], axis=0))})
                        
                    current_mcc_valid = res_mcc[e][m]['valid'][0][0] # unimodal MCC
                    if e == 0:
                        best_mcc_valid = current_mcc_valid
                    if current_mcc_valid >= best_mcc_valid:
                        ckpt_file_best = ckpt_file.replace('.pt', '_best.pt')
                        shutil.copyfile(ckpt_file, ckpt_file_best)
                        loss_valid = loss['valid'][e,m]
                        print(f"Epoch: {e}; Validation loss: {loss_valid}; Validation MCC: {current_mcc_valid}; Saved checkpoint to: {ckpt_file_best}")
                        best_mcc_valid = current_mcc_valid
                        best_epoch[m] = e # measure validation loss in real data
                    
                    if m == n_modality - 1:
                        rs_train = np.dstack([r['train'] for r in res_recovered_source[e]])
                        rs_valid = np.dstack([r['valid'] for r in res_recovered_source[e]])
                        rs_test = np.dstack([r['test'] for r in res_recovered_source[e]])
                        metric_train = MMSE(rs_train, s_train, y_train)
                        metric_valid = MMSE(rs_valid, s_valid, y_valid)
                        metric_test = MMSE(rs_test, s_test, y_test)
                        res_metric[e] = {'train': metric_train, 'valid': metric_valid, 'test': metric_test}
                        if experiment == 'sim-img':
                            metric_valid_test = MMSE(np.concatenate([rs_valid, rs_test], axis=0), \
                                                     np.concatenate([s_valid, s_test], axis=0), \
                                                     np.concatenate([y_valid, y_test], axis=0))
                            res_metric[e]['valid_test'] = metric_valid_test
                """
        model_ivae_list.append(model_ivae)

    end = time.time()
    t = (end - start) / 60
    print(f"Total time: {t:.3f} minutes")

    # prepare output
    Results = {
        # 'loss_data_rec': loss_data_rec_list,
        'loss': loss,
        'ground_truth_source': res_ground_truth_source,
        'recovered_source': res_recovered_source,
        'dataset': res_dataset,
        # 'recovered_source_before_mgpca': res_recovered_source_before_mgpca,
        # 'recovered_source_after_mgpca': res_recovered_source_after_mgpca,
        # 'mcc': res_mcc,
        # 'metric': res_metric,
        # 'best_epoch': best_epoch
    }

    return Results


def run_jivae(args, config, method="jivae"):
    # wandb.init(project=method, entity="deepmisa")

    seed = args.seed if args.seed else config.seed
    set_seed(seed)
    data_path = args.data_path
    n_modality = config.n_modality
    experiment = config.experiment
    dataset = config.dataset
    n_layer = args.n_layer if args.n_layer else config.n_layer
    n_epoch = args.n_epoch if args.n_epoch else config.n_epoch
    cuda = torch.cuda.is_available()
    device = torch.device('cuda') if cuda else torch.device('cpu')
    
    # iVAE config
    latent_dim = args.n_source if args.n_source else config.latent_dim
    hidden_dim = config.ivae.hidden_dim if config.ivae.hidden_dim != [] else latent_dim * 2
    n_segment = args.n_segment if args.n_segment else config.n_segment
    n_obs_per_seg = args.n_obs_per_seg if args.n_obs_per_seg else config.n_obs_per_seg
    batch_size_ivae = args.ivae_batch_size if args.ivae_batch_size else config.ivae.batch_size
    lr_ivae = args.lr_ivae if args.lr_ivae else config.ivae.lr
    mi_ivae = args.ivae_max_iter_per_epoch if args.ivae_max_iter_per_epoch else config.ivae.max_iter_per_epoch
    init_method = config.init.method

    epoch_interval = 5 # save result every n epochs
    loss = {'train':np.zeros(n_epoch), 'valid':np.zeros(n_epoch), 'test':np.zeros(n_epoch)}
    res_mcc = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_metric = {e: {} for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_recovered_source = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    
    if experiment == "sim":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg*3, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)
        
        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "sim-img":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_img_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "img":
        data = sio.loadmat(data_path)
        
        x_train, y_train, x_valid, y_valid, x_test, y_test = split_img_data(data)

        res_ground_truth_source = {}

    print(f'Running {method} experiment with L={n_layer}; n_obs_per_seg={n_obs_per_seg}; n_seg={n_segment}; n_source={latent_dim}; seed={seed}; n_epoch={n_epoch}; max_iter_per_epoch={mi_ivae}; lr_ivae={lr_ivae}')
    
    # run a single iVAE model on concatenated modalities along sample dimension
    ckpt_file = os.path.join(args.run, 'checkpoints', f'{experiment}_{method}_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}_epoch{n_epoch}_maxiter{mi_ivae}_lrivae{lr_ivae}.pt')
    x_concat_train = np.vstack([x_train[:,:,m] for m in range(n_modality)])
    y_concat_train = np.concatenate([y_train]*n_modality, axis=0)
    x_concat_valid = np.vstack([x_valid[:,:,m] for m in range(n_modality)])
    y_concat_valid = np.concatenate([y_valid]*n_modality, axis=0)
    x_concat_test = np.vstack([x_test[:,:,m] for m in range(n_modality)])
    y_concat_test = np.concatenate([y_test]*n_modality, axis=0)

    data_dim = x_concat_train.shape[1]
    aux_dim = y_concat_train.shape[1]
    n_sample_train = x_train.shape[0]
    n_sample_valid = x_valid.shape[0]
    n_sample_test = x_test.shape[0]

    loader_params = {}  # datasets already live on `device`; forked workers and pinning fail on CUDA tensors

    # create iVAE data loaders
    dset_train = ConditionalDataset(x_concat_train.astype(np.float32), y_concat_train.astype(np.float32), device)
    data_loader_train = DataLoader(dset_train, shuffle=True, batch_size=batch_size_ivae, **loader_params)
    dset_valid = ConditionalDataset(x_concat_valid.astype(np.float32), y_concat_valid.astype(np.float32), device)
    data_loader_valid = DataLoader(dset_valid, shuffle=False, batch_size=batch_size_ivae, **loader_params)
    dset_test = ConditionalDataset(x_concat_test.astype(np.float32), y_concat_test.astype(np.float32), device)
    data_loader_test = DataLoader(dset_test, shuffle=False, batch_size=batch_size_ivae, **loader_params)
    
    model_ivae = iVAE(latent_dim, 
                    data_dim, 
                    aux_dim, 
                    activation='none', 
                    device=device, 
                    n_layer=n_layer, 
                    hidden_dim=hidden_dim,
                    method=method,
                    seed=seed)
    
    if init_method == 'mvica':
        # initialize iVAE weights with multi-view ICA initial sources from PCA and perm ICA
        fname = os.path.join(args.run, f"res_mvica_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}.p")
        if os.path.exists(fname):
            print(f'Loading multi-view ICA weights {fname}')
            res = pickle.load(open(fname, 'rb'))
            s_init_mvica = np.vstack([res['initial_recovered_source'][m]['train'] for m in range(n_modality)])
            model_ivae, _ = iVAE_init_wrapper(X=x_concat_train, U=y_concat_train, S=s_init_mvica, model=model_ivae, batch_size=batch_size_ivae)
        else:
            print(f'File {fname} not found. Initialize iVAE using random weights.')
    elif init_method == 'mgpca' and experiment in ["sim", "sim-img"]:
        # remove mean across subjects for each modality prior to MGPCA
        x_train_mean = x_train.mean(axis=0)[None,:,:]
        x_train_rm = x_train - x_train_mean
        s_init_mgpca_rm, w_mgpca = run_mgpca(X=[x_train_rm[:,:,m].T for m in range(n_modality)], 
                                            n_source=latent_dim, 
                                            U=y_train)
        # add transformed data mean to MGPCA sources
        s_init_mgpca = []
        for m, s in enumerate(s_init_mgpca_rm):
            s_init_mgpca.append(s + x_train_mean[:,:,m] @ w_mgpca[m].T)
        
        print('Initializing iVAE using MGPCA weights')
        model_ivae, _ = iVAE_init_wrapper(X=x_concat_train, U=y_concat_train, S=np.vstack(s_init_mgpca), model=model_ivae, batch_size=batch_size_ivae, mi_ivae=1000)
    elif init_method == 'mgpca' and experiment == 'img':
        print('Initializing iVAE using MGPCA weights')
        model_ivae, _ = iVAE_init_wrapper(X=x_concat_train, U=y_concat_train, S=x_concat_train, model=model_ivae, batch_size=batch_size_ivae, mi_ivae=1000)

    for e in range(n_epoch):
        print(f'Epoch: {e}')
        model_ivae, [loss['train'][e], loss['valid'][e]] = \
            iVAE_wrapper(data_loader=data_loader_train, batch_size=batch_size_ivae, 
                        n_layer=n_layer, cuda=cuda, max_iter=mi_ivae, lr=lr_ivae, 
                        ckpt_file=ckpt_file, seed=seed, test=False, model=model_ivae, 
                        data_loader_valid=data_loader_valid)

        _, loss['test'][e] = \
            iVAE_wrapper(data_loader=data_loader_test, batch_size=batch_size_ivae, n_layer=n_layer, cuda=cuda, 
                        max_iter=mi_ivae, lr=lr_ivae, ckpt_file=ckpt_file, seed=seed, test=True, model=model_ivae)

        if e % epoch_interval == 0:
            X_train, U_train = dset_train.x, dset_train.y
            # X_train, U_train = X_train.to(device), U_train.to(device)
            _, _, rs_ivae_train, _ = model_ivae(X_train, U_train)
            X_valid, U_valid = dset_valid.x, dset_valid.y
            # X_valid, U_valid = X_valid.to(device), U_valid.to(device)
            _, _, rs_ivae_valid, _ = model_ivae(X_valid, U_valid)
            X_test, U_test = dset_test.x, dset_test.y
            # X_test, U_test = X_test.to(device), U_test.to(device)
            _, _, rs_ivae_test, _ = model_ivae(X_test, U_test)

            rs_ivae_train = rs_ivae_train.detach().cpu().numpy()
            rs_ivae_valid = rs_ivae_valid.detach().cpu().numpy()
            rs_ivae_test = rs_ivae_test.detach().cpu().numpy()

            for m in range(n_modality):
                res_recovered_source[e].append({'train':rs_ivae_train[m*n_sample_train:(m+1)*n_sample_train,:], \
                                                'valid':rs_ivae_valid[m*n_sample_valid:(m+1)*n_sample_valid,:], \
                                                'test':rs_ivae_test[m*n_sample_test:(m+1)*n_sample_test,:]})
            """
            if experiment in ["sim", "sim-img"]:
                for m in range(n_modality):
                    if experiment == "sim":
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(rs_ivae_train[m*n_sample_train:(m+1)*n_sample_train,:], s_train[:,:,m], y_train), \
                                           'valid': mean_corr_coef_per_segment(rs_ivae_valid[m*n_sample_valid:(m+1)*n_sample_valid,:], s_valid[:,:,m], y_valid), \
                                           'test': mean_corr_coef_per_segment(rs_ivae_test[m*n_sample_test:(m+1)*n_sample_test,:], s_test[:,:,m], y_test)})
                    elif experiment == "sim-img":
                        # res_mcc[e].append({'train': mean_corr_coef(rs_ivae_train[m*n_sample_train:(m+1)*n_sample_train,:], s_train[:,:,m]), \
                        #                    'valid': mean_corr_coef(rs_ivae_valid[m*n_sample_valid:(m+1)*n_sample_valid,:], s_valid[:,:,m]), \
                        #                    'test': mean_corr_coef(rs_ivae_test[m*n_sample_test:(m+1)*n_sample_test,:], s_test[:,:,m])})
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(rs_ivae_train[m*n_sample_train:(m+1)*n_sample_train,:], s_train[:,:,m], y_train), \
                                           'valid': mean_corr_coef_per_segment(rs_ivae_valid[m*n_sample_valid:(m+1)*n_sample_valid,:], s_valid[:,:,m], y_valid), \
                                           'test': mean_corr_coef_per_segment(rs_ivae_test[m*n_sample_test:(m+1)*n_sample_test,:], s_test[:,:,m], y_test), \
                                           'valid_test': mean_corr_coef_per_segment(np.concatenate([rs_ivae_valid[m*n_sample_valid:(m+1)*n_sample_valid,:], rs_ivae_test[m*n_sample_test:(m+1)*n_sample_test,:]], axis=0), \
                                                                                    np.concatenate([s_valid[:,:,m], s_test[:,:,m]], axis=0), \
                                                                                    np.concatenate([y_valid, y_test], axis=0))})
                
                rs_train = np.dstack([r['train'] for r in res_recovered_source[e]])
                rs_valid = np.dstack([r['valid'] for r in res_recovered_source[e]])
                rs_test = np.dstack([r['test'] for r in res_recovered_source[e]])
                metric_train = MMSE(rs_train, s_train, y_train)
                metric_valid = MMSE(rs_valid, s_valid, y_valid)
                metric_test = MMSE(rs_test, s_test, y_test)
                res_metric[e] = {'train': metric_train, 'valid': metric_valid, 'test': metric_test}
                if experiment == 'sim-img':
                    metric_valid_test = MMSE(np.concatenate([rs_valid, rs_test], axis=0), \
                                             np.concatenate([s_valid, s_test], axis=0), \
                                             np.concatenate([y_valid, y_test], axis=0))
                    res_metric[e]['valid_test'] = metric_valid_test
                
            rs_valid = [r['valid'] for r in res_recovered_source[e]]
            mcc_valid, _ = mean_corr_coef_per_segment(rs_valid[0], rs_valid[1], y_valid)
            current_mcc_valid = mcc_valid[0] # cross-modal MCC
            # current_mcc_valid = np.mean([res_mcc[e][m]['valid'][0][0] for m in range(n_modality)]) # unimodal MCC
            if e == 0:
                best_mcc_valid = current_mcc_valid
            if current_mcc_valid >= best_mcc_valid:
                ckpt_file_best = ckpt_file.replace('.pt', '_best.pt')
                shutil.copyfile(ckpt_file, ckpt_file_best)
                loss_valid = loss['valid'][e]
                print(f"Epoch: {e}; Validation loss: {loss_valid}; Validation MCC: {current_mcc_valid}; Saved checkpoint to: {ckpt_file_best}")
                best_mcc_valid = current_mcc_valid
                best_epoch = e
            """

    # prepare output
    Results = {
        'loss': loss,
        'recovered_source': res_recovered_source,
        'ground_truth_source': res_ground_truth_source,
        # 'mcc': res_mcc,
        # 'metric': res_metric,
        # 'best_epoch': best_epoch
    }

    return Results


def run_givae(args, config, method="givae"):
    # wandb.init(project=method, entity="deepmisa")

    seed = args.seed if args.seed else config.seed
    set_seed(seed)
    data_path = args.data_path
    n_modality = config.n_modality
    experiment = config.experiment
    dataset = config.dataset
    n_layer = args.n_layer if args.n_layer else config.n_layer
    n_epoch = args.n_epoch if args.n_epoch else config.n_epoch
    cuda = torch.cuda.is_available()
    device = torch.device('cuda') if cuda else torch.device('cpu')
    
    # iVAE config
    latent_dim = args.n_source if args.n_source else config.latent_dim
    hidden_dim = config.ivae.hidden_dim if config.ivae.hidden_dim != [] else latent_dim * 2
    n_segment = args.n_segment if args.n_segment else config.n_segment
    n_obs_per_seg = args.n_obs_per_seg if args.n_obs_per_seg else config.n_obs_per_seg
    batch_size_ivae = args.ivae_batch_size if args.ivae_batch_size else config.ivae.batch_size
    lr_ivae = args.lr_ivae if args.lr_ivae else config.ivae.lr
    mi_ivae = args.ivae_max_iter_per_epoch if args.ivae_max_iter_per_epoch else config.ivae.max_iter_per_epoch
    init_method = config.init.method

    epoch_interval = 5 # save result every n epochs
    loss = {'train':np.zeros(n_epoch), 'valid':np.zeros(n_epoch), 'test':np.zeros(n_epoch)}
    res_mcc = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_metric = {e: {} for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_recovered_source = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}

    if experiment == "sim":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg*3, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)
        
        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "sim-img":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_img_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "img":
        data = sio.loadmat(data_path)
        
        x_train, y_train, x_valid, y_valid, x_test, y_test = split_img_data(data)

        res_ground_truth_source = {}

    print(f'Running {method} experiment with L={n_layer}; n_obs_per_seg={n_obs_per_seg}; n_seg={n_segment}; n_source={latent_dim}; seed={seed}; n_epoch={n_epoch}; max_iter_per_epoch={mi_ivae}; lr_ivae={lr_ivae}')
    
    # run a single iVAE model on concatenated modalities along feature dimension
    ckpt_file = os.path.join(args.run, 'checkpoints', f'{experiment}_givae_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}_epoch{n_epoch}_maxiter{mi_ivae}_lrivae{lr_ivae}.pt')
    x_concat_train = np.hstack([x_train[:,:,m] for m in range(n_modality)])
    x_concat_valid = np.hstack([x_valid[:,:,m] for m in range(n_modality)])
    x_concat_test = np.hstack([x_test[:,:,m] for m in range(n_modality)])
    data_dim = x_concat_train.shape[1]
    aux_dim = y_train.shape[1]

    loader_params = {}  # datasets already live on `device`; forked workers and pinning fail on CUDA tensors

    # create iVAE data loaders
    dset_train = ConditionalDataset(x_concat_train.astype(np.float32), y_train.astype(np.float32), device)
    data_loader_train = DataLoader(dset_train, shuffle=True, batch_size=batch_size_ivae, **loader_params)
    dset_valid = ConditionalDataset(x_concat_valid.astype(np.float32), y_valid.astype(np.float32), device)
    data_loader_valid = DataLoader(dset_valid, shuffle=False, batch_size=batch_size_ivae, **loader_params)
    dset_test = ConditionalDataset(x_concat_test.astype(np.float32), y_test.astype(np.float32), device)
    data_loader_test = DataLoader(dset_test, shuffle=False, batch_size=batch_size_ivae, **loader_params)

    model_ivae = iVAE(latent_dim, 
                    data_dim, 
                    aux_dim, 
                    activation='none', 
                    device=device, 
                    n_layer=n_layer, 
                    hidden_dim=hidden_dim,
                    method=method,
                    seed=seed)
    
    if init_method == 'mvica':
        # initialize iVAE weights with multi-view ICA initial sources from PCA and perm ICA
        fname = os.path.join(args.run, f"res_mvica_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}.p")
        if os.path.exists(fname):
            print(f'Loading multi-view ICA weights {fname}')
            res = pickle.load(open(fname, 'rb'))
            s_init_mvica = np.mean(np.dstack([res['initial_recovered_source'][m]['train'] for m in range(n_modality)]), axis=2)
            model_ivae, _ = iVAE_init_wrapper(X=x_concat_train, U=y_train, S=s_init_mvica, model=model_ivae, batch_size=batch_size_ivae)
        else:
            print(f'File {fname} not found. Initialize iVAE using random weights.')
    elif init_method == 'mgpca' and experiment in ["sim", "sim-img"]:
        # remove mean across subjects for each modality prior to MGPCA
        x_train_mean = x_train.mean(axis=0)[None,:,:]
        x_train_rm = x_train - x_train_mean
        s_init_mgpca_rm, w_mgpca = run_mgpca(X=[x_train_rm[:,:,m].T for m in range(n_modality)], 
                                            n_source=latent_dim, 
                                            U=y_train)
        # add transformed data mean to MGPCA sources
        s_init_mgpca = []
        for m, s in enumerate(s_init_mgpca_rm):
            s_init_mgpca.append(s + x_train_mean[:,:,m] @ w_mgpca[m].T)
        print('Initializing iVAE using MGPCA weights')
        model_ivae, _ = iVAE_init_wrapper(X=x_concat_train, U=y_train, S=np.mean(np.dstack(s_init_mgpca), axis=2), model=model_ivae, batch_size=batch_size_ivae, mi_ivae=1000)
    elif init_method == 'mgpca' and experiment == 'img':
        print('Initializing iVAE using MGPCA weights')
        model_ivae, _ = iVAE_init_wrapper(X=x_concat_train, U=y_train, S=np.mean(x_train, axis=2), model=model_ivae, batch_size=batch_size_ivae, mi_ivae=1000)

    for e in range(n_epoch):
        print(f'Epoch: {e}')
        model_ivae, [loss['train'][e], loss['valid'][e]] = \
            iVAE_wrapper(data_loader=data_loader_train, batch_size=batch_size_ivae, n_layer=n_layer, 
                        cuda=cuda, max_iter=mi_ivae, lr=lr_ivae, ckpt_file=ckpt_file, seed=seed, 
                        test=False, model=model_ivae, data_loader_valid=data_loader_valid)
        
        _, loss['test'][e] = \
            iVAE_wrapper(data_loader=data_loader_test, batch_size=batch_size_ivae, n_layer=n_layer, cuda=cuda, 
                        max_iter=mi_ivae, lr=lr_ivae, ckpt_file=ckpt_file, seed=seed, test=True, model=model_ivae)
        
        if e % epoch_interval == 0:
            X_train, U_train = dset_train.x, dset_train.y
            # X_train, U_train = X_train.to(device), U_train.to(device)
            _, _, rs_ivae_train, _ = model_ivae(X_train, U_train)
            X_valid, U_valid = dset_valid.x, dset_valid.y
            # X_valid, U_valid = X_valid.to(device), U_valid.to(device)
            _, _, rs_ivae_valid, _ = model_ivae(X_valid, U_valid)
            X_test, U_test = dset_test.x, dset_test.y
            # X_test, U_test = X_test.to(device), U_test.to(device)
            _, _, rs_ivae_test, _ = model_ivae(X_test, U_test)
            
            rs_ivae_test = rs_ivae_test.detach().cpu().numpy()
            rs_ivae_train = rs_ivae_train.detach().cpu().numpy()
            rs_ivae_valid = rs_ivae_valid.detach().cpu().numpy()
            for m in range(n_modality):
                res_recovered_source[e].append({'test':rs_ivae_test, 'train':rs_ivae_train, 'valid':rs_ivae_valid})

            """
            if experiment in ["sim", "sim-img"]:
                for m in range(n_modality):
                    if experiment == "sim":
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(rs_ivae_train, s_train[:,:,m], y_train), \
                                            'valid': mean_corr_coef_per_segment(rs_ivae_valid, s_valid[:,:,m], y_valid), \
                                            'test': mean_corr_coef_per_segment(rs_ivae_test, s_test[:,:,m], y_test)})
                    elif experiment == "sim-img":
                        # res_mcc[e].append({'train': mean_corr_coef(rs_ivae_train, s_train[:,:,m]), \
                        #                     'valid': mean_corr_coef(rs_ivae_valid, s_valid[:,:,m]), \
                        #                     'test': mean_corr_coef(rs_ivae_test, s_test[:,:,m])})
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(rs_ivae_train, s_train[:,:,m], y_train), \
                                            'valid': mean_corr_coef_per_segment(rs_ivae_valid, s_valid[:,:,m], y_valid), \
                                            'test': mean_corr_coef_per_segment(rs_ivae_test, s_test[:,:,m], y_test), \
                                            'valid_test': mean_corr_coef_per_segment(np.concatenate([rs_ivae_valid, rs_ivae_test], axis=0), \
                                                                                     np.concatenate([s_valid[:,:,m], s_test[:,:,m]], axis=0), \
                                                                                     np.concatenate([y_valid, y_test], axis=0))})
                
                rs_train = np.dstack([r['train'] for r in res_recovered_source[e]])
                rs_valid = np.dstack([r['valid'] for r in res_recovered_source[e]])
                rs_test = np.dstack([r['test'] for r in res_recovered_source[e]])
                metric_train = MMSE(rs_train, s_train, y_train)
                metric_valid = MMSE(rs_valid, s_valid, y_valid)
                metric_test = MMSE(rs_test, s_test, y_test)
                res_metric[e] = {'train': metric_train, 'valid': metric_valid, 'test': metric_test}
                if experiment == 'sim-img':
                    metric_valid_test = MMSE(np.concatenate([rs_valid, rs_test], axis=0), \
                                             np.concatenate([s_valid, s_test], axis=0), \
                                             np.concatenate([y_valid, y_test], axis=0))
                    res_metric[e]['valid_test'] = metric_valid_test

            rs_valid = [r['valid'] for r in res_recovered_source[e]]
            mcc_valid, _ = mean_corr_coef_per_segment(rs_valid[0], rs_valid[1], y_valid)
            current_mcc_valid = mcc_valid[0] # cross-modal MCC
            # current_mcc_valid = np.mean([res_mcc[e][m]['valid'][0][0] for m in range(n_modality)]) # unimodal MCC
            if e == 0:
                best_mcc_valid = current_mcc_valid
            if current_mcc_valid >= best_mcc_valid:
                ckpt_file_best = ckpt_file.replace('.pt', '_best.pt')
                shutil.copyfile(ckpt_file, ckpt_file_best)
                loss_valid = loss['valid'][e]
                print(f"Epoch: {e}; Validation loss: {loss_valid}; Validation MCC: {current_mcc_valid}; Saved checkpoint to: {ckpt_file_best}")
                best_mcc_valid = current_mcc_valid
                best_epoch = e
            """

    # prepare output
    Results = {
        'loss': loss,
        'recovered_source': res_recovered_source,
        'ground_truth_source': res_ground_truth_source,
        # 'mcc': res_mcc,
        # 'metric': res_metric,
        # 'best_epoch': best_epoch
    }

    return Results


def run_deepmisa(args, config, method="misa"):
    # wandb.init(project=method, entity="deepmisa")

    seed = args.seed if args.seed else config.seed
    set_seed(seed)
    data_path = args.data_path
    n_modality = config.n_modality
    index = slice(0, n_modality)
    experiment = config.experiment
    dataset = config.dataset
    n_layer = args.n_layer if args.n_layer else config.n_layer
    n_epoch = args.n_epoch if args.n_epoch else config.n_epoch
    cuda = torch.cuda.is_available()
    device = torch.device('cuda') if cuda else torch.device('cpu')
    
    # iVAE config
    latent_dim = args.n_source if args.n_source else config.latent_dim
    n_segment = args.n_segment if args.n_segment else config.n_segment
    n_obs_per_seg = args.n_obs_per_seg if args.n_obs_per_seg else config.n_obs_per_seg
    batch_size_ivae = args.ivae_batch_size if args.ivae_batch_size else config.ivae.batch_size
    lr_ivae = args.lr_ivae if args.lr_ivae else config.ivae.lr
    mi_ivae = args.ivae_max_iter_per_epoch if args.ivae_max_iter_per_epoch else config.ivae.max_iter_per_epoch

    # MISA config
    input_dim = [latent_dim] * n_modality
    output_dim = [latent_dim] * n_modality
    subspace = config.subspace
    if subspace.lower() == 'iva':
        subspace = [torch.eye(dd, device=device) for dd in output_dim]
    scale_control = config.misa.scale_control
    eta = config.misa.eta
    beta = config.misa.beta
    lam = config.misa.lam
    if len(eta) > 0:
        eta = torch.tensor(eta, dtype=torch.float32, device=device)
        if len(eta) == 1:
            eta = eta*torch.ones(subspace[0].size(-2), device=device)
    
    if len(beta) > 0:
        beta = torch.tensor(beta, dtype=torch.float32, device=device)
        if len(beta) == 1:
            beta = beta*torch.ones(subspace[0].size(-2), device=device)
    
    if len(lam) > 0:
        lam = torch.tensor(lam, dtype=torch.float32, device=device)
        if len(lam) == 1:
            lam = lam*torch.ones(subspace[0].size(-2), device=device)
    
    batch_size_misa = args.misa_batch_size if args.misa_batch_size else config.misa.batch_size
    run_segment = config.misa.run_segment

    init_method = config.init.method
    mgpca_segnorm = config.init.mgpca_segnorm
    
    epoch_interval = 5 # save result every n epochs
    loss = {'train':np.zeros((n_epoch, n_segment)), 'valid':np.zeros((n_epoch, n_segment)), 'test':np.zeros((n_epoch, n_segment))}
    res_mcc = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_metric = {e: {} for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_recovered_source = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}

    if experiment == "sim":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg*3, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)
        
        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

        weight_init_list = []

    elif experiment == "sim-img":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_img_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

        weight_init_list = []

    elif experiment == "img":
        data = sio.loadmat(data_path)
        
        x_train, y_train, x_valid, y_valid, x_test, y_test = split_img_data(data)

        res_ground_truth_source = {}

        weight_init_list = []
        # weight_init_list = [ np.eye(data_dim) for _ in range(n_modality) ]
    
    lr_misa = lr_ivae/n_segment
    mi_misa = mi_ivae
    
    print(f'Running {method} experiment with L={n_layer}; n_obs_per_seg={n_obs_per_seg}; n_seg={n_segment}; n_source={latent_dim}; seed={seed}; n_epoch={n_epoch}; max_iter_per_epoch={mi_ivae}; lr_ivae={lr_ivae}')

    ckpt_file = os.path.join(args.run, 'checkpoints', f'{experiment}_{method}_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}_epoch{n_epoch}_maxiter{mi_misa}_lrmisa{round(lr_misa, 5)}.pt')
    
    # weight initialization
    for m in range(n_modality):
        # initialize MISA model weights using iVAE sources as A = (z^T z)^{-1} z^T X
        if init_method == 'ivae':
            fname = os.path.join(args.run, f'src_ivae_m{m+1}_{experiment}_diva_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_bsmisa{batch_size_misa}_bsivae{batch_size_ivae}_lrivae{lr_ivae}_maxiter{mi_ivae}_seed{seed}.p')
            if os.path.exists(fname):
                print(f'Loading iVAE source {fname}')
                s_ivae = pickle.load(open(fname, 'rb'))
                weight_init = np.linalg.inv(s_ivae.T @ s_ivae) @ s_ivae.T @ x_train[:,:,m]
                weight_init_list.append(weight_init)
            else:
                print(f'File {fname} not found. Initialize MISA using random weights.')
        # initialize MISA model weights using multi-view ICA final weights
        elif init_method == 'mvica':
            fname = os.path.join(args.run, f"res_mvica_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}.p")
            if os.path.exists(fname):
                print(f'Loading multi-view ICA weights {fname}')
                res = pickle.load(open(fname, 'rb'))
                weight_init = res['weight_init']['train'][m,:,:]
                weight_init_list.append(weight_init)
            else:
                print(f'File {fname} not found. Initialize MISA using random weights.')
        # initialize MISA model weights using MGPCA final weights
        elif init_method == 'mgpca':
            print('Initializing MISA using MGPCA weights')
            # remove mean across subjects for each modality prior to MGPCA
            x_train_mean = x_train.mean(axis=0)[None,:,:]
            x_train_rm = x_train - x_train_mean
            s_init_mgpca, weight_init_list = run_mgpca(X=[x_train_rm[:,:,m].T for m in range(n_modality)],
                                                        n_source=latent_dim,
                                                        U=y_train,
                                                        segnorm=mgpca_segnorm)
            
    model_misa = MISA(weights=weight_init_list,
                    index=index, 
                    subspace=subspace, 
                    eta=eta, 
                    beta=beta, 
                    lam=lam, 
                    input_dim=input_dim, 
                    output_dim=output_dim, 
                    seed=seed, 
                    device=device,
                    latent_dim=latent_dim)

    segment_shuffled = np.arange(n_segment)
    np.random.shuffle(segment_shuffled)

    loader_params = {}  # datasets already live on `device`; forked workers and pinning fail on CUDA tensors

    if run_segment:
        sdl_list_train, sdl_list_valid, sdl_list_test = [], [], []
        for seg in range(n_segment):
            if experiment == "sim":
                x_seg_train = x_train[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,:]
                x_seg_valid = x_valid[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,:]
                x_seg_test = x_test[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,:]
            elif experiment == "sim-img":
                n_obs_per_seg_train = int(n_obs_per_seg*0.6)
                n_obs_per_seg_valid = int(n_obs_per_seg*0.2)
                n_obs_per_seg_test = n_obs_per_seg - n_obs_per_seg_train - n_obs_per_seg_valid
                x_seg_train = x_train[seg*n_obs_per_seg_train:(seg+1)*n_obs_per_seg_train,:,:]
                x_seg_valid = x_valid[seg*n_obs_per_seg_valid:(seg+1)*n_obs_per_seg_valid,:,:]
                x_seg_test = x_test[seg*n_obs_per_seg_test:(seg+1)*n_obs_per_seg_test,:,:]
            elif experiment == "img":
                ind_train = np.where(y_train[:,seg]==1)[0]
                x_seg_train = x_train[ind_train,:,:]
                ind_valid = np.where(y_valid[:,seg]==1)[0]
                x_seg_valid = x_valid[ind_valid,:,:]
                ind_test = np.where(y_test[:,seg]==1)[0]
                x_seg_test = x_test[ind_test,:,:]
            # remove mean of segment
            x_seg_dm_train = x_seg_train - np.mean(x_seg_train, axis=0)
            x_seg_dm_valid = x_seg_valid - np.mean(x_seg_valid, axis=0)
            x_seg_dm_test = x_seg_test - np.mean(x_seg_test, axis=0)
            # a list of datasets, each dataset dimension is sample x source
            ds_train = Dataset(data_in=x_seg_dm_train, device=device)
            ds_valid = Dataset(data_in=x_seg_dm_valid, device=device)
            ds_test = Dataset(data_in=x_seg_dm_test, device=device)
            data_loader_train = DataLoader(dataset=ds_train, batch_size=len(ds_train), shuffle=False, **loader_params)
            data_loader_valid = DataLoader(dataset=ds_valid, batch_size=len(ds_valid), shuffle=False, **loader_params)
            data_loader_test = DataLoader(dataset=ds_test, batch_size=len(ds_test), shuffle=False, **loader_params)
            sdl_list_train.append(data_loader_train)
            sdl_list_valid.append(data_loader_valid)
            sdl_list_test.append(data_loader_test)
    else:
        x_train_dm = x_train - np.mean(x_train, axis=0)
        x_valid_dm = x_valid - np.mean(x_valid, axis=0)
        x_test_dm = x_test - np.mean(x_test, axis=0)
        ds_train = Dataset(data_in=x_train_dm, device=device)
        ds_valid = Dataset(data_in=x_valid_dm, device=device)
        ds_test = Dataset(data_in=x_test_dm, device=device)
        data_loader_train = DataLoader(dataset=ds_train, batch_size=len(ds_train), shuffle=False, **loader_params)
        data_loader_valid = DataLoader(dataset=ds_valid, batch_size=len(ds_valid), shuffle=False, **loader_params)
        data_loader_test = DataLoader(dataset=ds_test, batch_size=len(ds_test), shuffle=False, **loader_params)

    if experiment in ["sim", "sim-img"]:
        res_rs_misa_train = np.zeros_like(s_train)
        res_rs_misa_valid = np.zeros_like(s_valid)
        res_rs_misa_test = np.zeros_like(s_test)
    else:
        res_rs_misa_train = np.zeros((x_train.shape[0], latent_dim, n_modality))
        res_rs_misa_valid = np.zeros((x_valid.shape[0], latent_dim, n_modality))
        res_rs_misa_test = np.zeros((x_test.shape[0], latent_dim, n_modality))

    for e in range(n_epoch):
        print(f'Epoch: {e}')
        if run_segment:
            # loop MISA through segments
            # remove the mean of segment because MISA loss assumes zero mean
            # randomize segment order
            for ind_seg, seg in enumerate(segment_shuffled):
                model_misa, [rs_misa_train, rs_misa_valid], [loss['train'][e,seg], loss['valid'][e,seg]], res_misa_dict = \
                    deepmisa_wrapper(data_loader=sdl_list_train[seg], test_data_loader=sdl_list_valid[seg],
                                n_iter=mi_misa, lr=lr_misa, device=device, ckpt_file=ckpt_file, 
                                model_MISA=model_misa, scale_control=scale_control)
                _, rs_misa_test, loss['test'][e,seg], _ = \
                    deepmisa_wrapper(test=True, data_loader=sdl_list_test[seg], device=device, ckpt_file=ckpt_file, 
                                model_MISA=model_misa, scale_control=scale_control)
                for m in range(n_modality):
                    if experiment == "sim":
                        res_rs_misa_train[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,m] = rs_misa_train[m].detach().cpu().numpy()
                        res_rs_misa_valid[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,m] = rs_misa_valid[m].detach().cpu().numpy()
                        res_rs_misa_test[seg*n_obs_per_seg:(seg+1)*n_obs_per_seg,:,m] = rs_misa_test[m].detach().cpu().numpy()
                    elif experiment == "sim-img":
                        n_obs_per_seg_train = int(n_obs_per_seg*0.6)
                        n_obs_per_seg_valid = int(n_obs_per_seg*0.2)
                        n_obs_per_seg_test = n_obs_per_seg - n_obs_per_seg_train - n_obs_per_seg_valid
                        res_rs_misa_train[seg*n_obs_per_seg_train:(seg+1)*n_obs_per_seg_train,:,m] = rs_misa_train[m].detach().cpu().numpy()
                        res_rs_misa_valid[seg*n_obs_per_seg_valid:(seg+1)*n_obs_per_seg_valid,:,m] = rs_misa_valid[m].detach().cpu().numpy()
                        res_rs_misa_test[seg*n_obs_per_seg_test:(seg+1)*n_obs_per_seg_test,:,m] = rs_misa_test[m].detach().cpu().numpy()
                    elif experiment == "img":
                        ind_train = np.where(y_train[:,seg]==1)[0]
                        ind_valid = np.where(y_valid[:,seg]==1)[0]
                        ind_test = np.where(y_test[:,seg]==1)[0]
                        res_rs_misa_train[ind_train,:,m] = rs_misa_train[m].detach().cpu().numpy()
                        res_rs_misa_valid[ind_valid,:,m] = rs_misa_valid[m].detach().cpu().numpy()
                        res_rs_misa_test[ind_test,:,m] = rs_misa_test[m].detach().cpu().numpy()
        else:
            model_misa, [rs_misa_train, rs_misa_valid], [loss['train'][e], loss['valid'][e]], res_misa_dict = \
                deepmisa_wrapper(data_loader=data_loader_train, test_data_loader=data_loader_valid,
                            n_iter=mi_misa, lr=lr_misa, device=device, ckpt_file=ckpt_file, 
                            model_MISA=model_misa, scale_control=scale_control)
            _, rs_misa_test, loss['test'][e], _ = \
                deepmisa_wrapper(test=True, data_loader=data_loader_test, device=device, ckpt_file=ckpt_file, 
                            model_MISA=model_misa, scale_control=scale_control)
            for m in range(n_modality):
                res_rs_misa_train[:,:,m] = rs_misa_train[m].detach().cpu().numpy()
                res_rs_misa_valid[:,:,m] = rs_misa_valid[m].detach().cpu().numpy()
                res_rs_misa_test[:,:,m] = rs_misa_test[m].detach().cpu().numpy()
        
        if e % epoch_interval == 0:
            for m in range(n_modality):
                res_recovered_source[e].append({'train': res_rs_misa_train[:,:,m], 'valid': res_rs_misa_valid[:,:,m], 'test': res_rs_misa_test[:,:,m]})
            
            """
            if experiment in ["sim", "sim-img"]:
                for m in range(n_modality):
                    if experiment == "sim":
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(res_rs_misa_train[:,:,m], s_train[:,:,m], y_train), \
                                           'valid': mean_corr_coef_per_segment(res_rs_misa_valid[:,:,m], s_valid[:,:,m], y_valid), \
                                           'test': mean_corr_coef_per_segment(res_rs_misa_test[:,:,m], s_test[:,:,m], y_test)})
                    elif experiment == "sim-img":
                        # res_mcc[e].append({'train': mean_corr_coef(res_rs_misa_train[:,:,m], s_train[:,:,m]), \
                        #                 'valid': mean_corr_coef(res_rs_misa_valid[:,:,m], s_valid[:,:,m]), \
                        #                 'test': mean_corr_coef(res_rs_misa_test[:,:,m], s_test[:,:,m])})
                        res_mcc[e].append({'train': mean_corr_coef_per_segment(res_rs_misa_train[:,:,m], s_train[:,:,m], y_train), \
                                           'valid': mean_corr_coef_per_segment(res_rs_misa_valid[:,:,m], s_valid[:,:,m], y_valid), \
                                           'test': mean_corr_coef_per_segment(res_rs_misa_test[:,:,m], s_test[:,:,m], y_test), \
                                           'valid_test': mean_corr_coef_per_segment(np.concatenate([res_rs_misa_valid[:,:,m], res_rs_misa_test[:,:,m]], axis=0), \
                                                                                    np.concatenate([s_valid[:,:,m], s_test[:,:,m]], axis=0), \
                                                                                    np.concatenate([y_valid, y_test], axis=0))})
                    
                    if m == n_modality - 1:
                        metric_train = MMSE(res_rs_misa_train, s_train, y_train)
                        metric_valid = MMSE(res_rs_misa_valid, s_valid, y_valid)
                        metric_test = MMSE(res_rs_misa_test, s_test, y_test)
                        res_metric[e] = {'train': metric_train, 'valid': metric_valid, 'test': metric_test}
                        if experiment == "sim-img":
                            metric_valid_test = MMSE(np.concatenate([res_rs_misa_valid, res_rs_misa_test], axis=0), \
                                                     np.concatenate([s_valid, s_test], axis=0), \
                                                     np.concatenate([y_valid, y_test], axis=0))
                            res_metric[e]['valid_test'] = metric_valid_test
                
            rs_valid = [r['valid'] for r in res_recovered_source[e]]
            mcc_valid, _ = mean_corr_coef_per_segment(rs_valid[0], rs_valid[1], y_valid)
            current_mcc_valid = mcc_valid[0] # cross-modal MCC
            # current_mcc_valid = np.mean([res_mcc[e][m]['valid'][0][0] for m in range(n_modality)]) # unimodal MCC
            if e == 0:
                best_mcc_valid = current_mcc_valid
            if current_mcc_valid >= best_mcc_valid:
                ckpt_file_best = ckpt_file.replace('.pt', '_best.pt')
                torch.save(res_misa_dict, ckpt_file_best)
                loss_valid = np.mean(loss['valid'][e,:]) # average across segments
                print(f"Epoch: {e}; Validation loss: {loss_valid}; Validation MCC: {current_mcc_valid}; Saved checkpoint to: {ckpt_file_best}")
                best_mcc_valid = current_mcc_valid
                best_epoch = e
            """

    # prepare output
    Results = {
        'loss': loss,
        'recovered_source': res_recovered_source,
        'ground_truth_source': res_ground_truth_source,
        # 'mcc': res_mcc,
        # 'metric': res_metric,
        # 'best_epoch': best_epoch
    }

    return Results


def run_icebeem(args, config, method="icebeem"):
    # wandb.init(project=method, entity="deepmisa")

    seed = args.seed if args.seed else config.seed
    set_seed(seed)
    data_path = args.data_path
    n_modality = config.n_modality
    experiment = config.experiment
    cuda = torch.cuda.is_available()
    device = torch.device('cuda') if cuda else torch.device('cpu')
    dataset = config.dataset
    n_layer = args.n_layer if args.n_layer else config.n_layer
    n_epoch = args.n_epoch if args.n_epoch else config.n_epoch
    latent_dim = args.n_source if args.n_source else config.latent_dim
    n_segment = args.n_segment if args.n_segment else config.n_segment
    n_obs_per_seg = args.n_obs_per_seg if args.n_obs_per_seg else config.n_obs_per_seg
    
    lr_flow = config.icebeem.lr_flow
    lr_ebm = config.icebeem.lr_ebm
    n_layer_flow = config.icebeem.n_layer_flow
    ebm_hidden_size = config.icebeem.ebm_hidden_size
    
    epoch_interval = 5
    loss = {'train':np.zeros((n_epoch, n_modality)), 'valid':np.zeros((n_epoch, n_modality)), 'test':np.zeros((n_epoch, n_modality))}
    res_mcc = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_metric = {e: {} for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    res_recovered_source = {e: [] for e in [n*epoch_interval for n in range(n_epoch//epoch_interval+1)]}
    best_epoch = np.zeros(n_modality)

    if experiment == "sim":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg*3, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)
        
        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "sim-img":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_img_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "img":
        data = sio.loadmat(data_path)
        
        x_train, y_train, x_valid, y_valid, x_test, y_test = split_img_data(data)

        res_ground_truth_source = {}
    
    n_layer_ebm = n_layer + 1
    print(f'Running {method} experiment with L={n_layer}; n_obs_per_seg={n_obs_per_seg}; n_seg={n_segment}; n_source={latent_dim}; seed={seed}; n_epoch={n_epoch}; ayerebm={n_layer_ebm}; layerflow={n_layer_flow}; lrebm={lr_ebm}; lrflow={lr_flow}')

    # intiate one model for each modality
    for m in range(n_modality):
        ckpt_file = os.path.join(args.run, 'checkpoints', f'{experiment}_{method}_layer{n_layer}_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}_epoch{n_epoch}_modality{m+1}_layerebm{n_layer_ebm}_layerflow{n_layer_flow}_lrebm{lr_ebm}_lrflow{lr_flow}.pt')
        
        # initialize iVAE weights with multi-view ICA initial sources from PCA and perm ICA
        fname = os.path.join(args.run, f"res_mvica_source{latent_dim}_obs{n_obs_per_seg}_seg{n_segment}_seed{seed}.p")
        if os.path.exists(fname):
            print(f'Loading multi-view ICA weights {fname}')
            res = pickle.load(open(fname, 'rb'))
            s_init_mvica = res['initial_recovered_source'][m]['train']
        else:
            print(f'File {fname} not found. Initialize iVAE using random weights.')

        if experiment == "sim":
            res_dict = ICEBEEM_wrapper_(X=x_train[:,:,m].astype(np.float32), Xv=x_valid[:,:,m].astype(np.float32), Xt=x_test[:,:,m].astype(np.float32),
                                        Y=y_train.astype(np.float32), Yv=y_valid.astype(np.float32), Yt=y_test.astype(np.float32),
                                        S=s_train[:,:,m].astype(np.float32), Sv=s_valid[:,:,m].astype(np.float32), St=s_test[:,:,m].astype(np.float32), 
                                        Sinit=s_init_mvica.astype(np.float32),
                                        ebm_hidden_size=ebm_hidden_size, n_layer_ebm=n_layer_ebm, 
                                        n_layer_flow=n_layer_flow, lr_flow=lr_flow, lr_ebm=lr_ebm, 
                                        seed=seed, ckpt_file=ckpt_file, n_epoch=n_epoch)
        elif experiment == "img":
            res_dict = ICEBEEM_wrapper_(X=x_train[:,:,m].astype(np.float32), Xv=x_valid[:,:,m].astype(np.float32), Xt=x_test[:,:,m].astype(np.float32), 
                                        Y=y_train.astype(np.float32), Yv=y_valid.astype(np.float32), Yt=y_test.astype(np.float32), 
                                        Sinit=s_init_mvica.astype(np.float32),
                                        ebm_hidden_size=ebm_hidden_size, n_layer_ebm=n_layer_ebm, 
                                        n_layer_flow=n_layer_flow, lr_flow=lr_flow, lr_ebm=lr_ebm, 
                                        seed=seed, ckpt_file=ckpt_file, n_epoch=n_epoch)
        
        best_epoch[m] = res_dict['best_epoch']

        # store results
        for e in range(n_epoch):
            loss['train'][e,m] = res_dict['loss']['train'][e]
            loss['valid'][e,m] = res_dict['loss']['valid'][e]
            loss['test'][e,m] = res_dict['loss']['test'][e]
            if e % epoch_interval == 0:
                res_recovered_source[e].append({'train': res_dict['res_recovered_source'][e]['train'], 'valid': res_dict['res_recovered_source'][e]['valid'], 'test': res_dict['res_recovered_source'][e]['test']})
                """
                if experiment in ["sim", "sim-img"]:
                    res_mcc[e].append({'train': res_dict['res_mcc'][e]['train'], 'valid': res_dict['res_mcc'][e]['valid'], 'test': res_dict['res_mcc'][e]['test']})
                    if m == n_modality - 1:
                        metric_train = MMSE(np.dstack([r['train'] for r in res_recovered_source[e]]), s_train, y_train)
                        metric_valid = MMSE(np.dstack([r['valid'] for r in res_recovered_source[e]]), s_valid, y_valid)
                        metric_test = MMSE(np.dstack([r['test'] for r in res_recovered_source[e]]), s_test, y_test)
                        res_metric[e] = {'train': metric_train, 'valid': metric_valid, 'test': metric_test}
                """
    # prepare output
    Results = {
        'loss': loss,
        'recovered_source': res_recovered_source,
        'ground_truth_source': res_ground_truth_source,
        # 'mcc': res_mcc,
        # 'metric': res_metric,
        # 'best_epoch': best_epoch
    }

    return Results


def run_mvica(args, config, method="mvica"):
    # wandb.init(project=method, entity="deepmisa")

    seed = args.seed if args.seed else config.seed
    set_seed(seed)
    data_path = args.data_path
    n_modality = config.n_modality
    experiment = config.experiment
    dataset = config.dataset
    n_layer = args.n_layer if args.n_layer else config.n_layer
    latent_dim = args.n_source if args.n_source else config.latent_dim
    n_segment = args.n_segment if args.n_segment else config.n_segment
    n_obs_per_seg = args.n_obs_per_seg if args.n_obs_per_seg else config.n_obs_per_seg

    # initialization
    init_method = config.init.method
    mgpca_segnorm = config.init.mgpca_segnorm

    if experiment == "sim":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg*3, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)
        
        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_data(x, y, s, n_segment, n_obs_per_seg)
        
        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "sim-img":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_img_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "img":
        data = sio.loadmat(data_path)
        
        x_train, y_train, x_valid, y_valid, x_test, y_test = split_img_data(data)

        res_ground_truth_source = {}
    
    print(f'Running {method} experiment with L={n_layer}; n_obs_per_seg={n_obs_per_seg}; n_seg={n_segment}; n_source={latent_dim}; seed={seed}')
    
    key_list = ['train', 'valid', 'test']
    x_dict = {'train': x_train, 'valid': x_valid, 'test': x_test}
    x_rs_dict = {}
    s_rec_dict = {}
    res_wp = {}
    res_w0p = {}
    res_recovered_shared_source = []
    res_initial_recovered_source = []
    res_recovered_source = []
    res_mcc = []
    res_metric = {}
    
    # remove mean across subjects for each modality prior to MGPCA
    x_train_mean = x_train.mean(axis=0)[None,:,:]
    x_train_rm = x_train - x_train_mean

    if init_method == 'mgpca':
        _, w_mgpca = run_mgpca(X=[x_train_rm[:,:,m].T for m in range(n_modality)], 
                                n_source=latent_dim, 
                                U=y_train,
                                segnorm=mgpca_segnorm)
        init = np.array(w_mgpca)
    else:
        init = np.stack([np.eye(latent_dim) for _ in range(n_modality)]) # identity initialization
        init += np.random.uniform(-0.1,0.1,(n_modality, latent_dim, latent_dim)) # random initialization

    for i, key in enumerate(key_list):
        x_set = x_dict[key]
        n_group = x_set.shape[2]
        n_feature = x_set.shape[1]
        n_sample = x_set.shape[0]
        x_rs = np.zeros((n_group, n_feature, n_sample))

        for i in range(n_group):
            for j in range(n_feature):
                for k in range(n_sample):
                    x_rs[i, j, k] = x_set[k, j, i]
        x_rs_dict[key] = x_rs

        p, w0, w, s_rec = multiviewica(x_rs, n_components=latent_dim, tol=1e-4, max_iter=10000, init=init, random_state=seed)
        s_rec_dict[key] = s_rec.T
        res_w0p[key] = np.stack([w0[m,:,:] @ p[m,:,:] for m in range(n_modality)])
        res_wp[key] = np.stack([w[m,:,:] @ p[m,:,:] for m in range(n_modality)])
        
    # store results
    for m in range(n_modality):
        res_recovered_shared_source.append(s_rec_dict)
        res_initial_recovered_source.append({'train':(res_w0p['train'][m,:,:]@x_rs_dict['train'][m,:,:]).T,\
                                                          'valid':(res_w0p['valid'][m,:,:]@x_rs_dict['valid'][m,:,:]).T,\
                                                          'test':(res_w0p['test'][m,:,:]@x_rs_dict['test'][m,:,:]).T})
        res_recovered_source.append({'train':(res_wp['train'][m,:,:]@x_rs_dict['train'][m,:,:]).T,\
                                                  'valid':(res_wp['valid'][m,:,:]@x_rs_dict['valid'][m,:,:]).T,\
                                                  'test':(res_wp['test'][m,:,:]@x_rs_dict['test'][m,:,:]).T})
    
    """
    if experiment in ["sim", "sim-img"]:
        for m in range(n_modality):
            if experiment == "sim":
                res_mcc.append({'train': mean_corr_coef_per_segment(s_rec_dict['train'], s_train[:,:,m], y_train), \
                                'valid': mean_corr_coef_per_segment(s_rec_dict['valid'], s_valid[:,:,m], y_valid), \
                                'test': mean_corr_coef_per_segment(s_rec_dict['test'], s_test[:,:,m], y_test)})
            elif experiment == "sim-img":
                # res_mcc.append({'train': mean_corr_coef(s_rec_dict['train'], s_train[:,:,m]), \
                #                 'valid': mean_corr_coef(s_rec_dict['valid'], s_valid[:,:,m]), \
                #                 'test': mean_corr_coef(s_rec_dict['test'], s_test[:,:,m])})
                res_mcc.append({'train': mean_corr_coef_per_segment(s_rec_dict['train'], s_train[:,:,m], y_train), \
                                'valid': mean_corr_coef_per_segment(s_rec_dict['valid'], s_valid[:,:,m], y_valid), \
                                'test': mean_corr_coef_per_segment(s_rec_dict['test'], s_test[:,:,m], y_test), \
                                'valid_test': mean_corr_coef_per_segment(np.concatenate([s_rec_dict['valid'], s_rec_dict['test']], axis=0), \
                                                                         np.concatenate([s_valid[:,:,m], s_test[:,:,m]], axis=0), \
                                                                         np.concatenate([y_valid, y_test], axis=0))})
        
        rs_train = np.dstack([r['train'] for r in res_recovered_source])
        rs_valid = np.dstack([r['valid'] for r in res_recovered_source])
        rs_test = np.dstack([r['test'] for r in res_recovered_source])
        metric_train = MMSE(rs_train, s_train, y_train)
        metric_valid = MMSE(rs_valid, s_valid, y_valid)
        metric_test = MMSE(rs_test, s_test, y_test)
        res_metric = {'train': metric_train, 'valid': metric_valid, 'test': metric_test}
        if experiment == "sim-img":
            metric_valid_test = MMSE(np.concatenate([rs_valid, rs_test], axis=0), \
                                     np.concatenate([s_valid, s_test], axis=0), \
                                     np.concatenate([y_valid, y_test], axis=0))
            res_metric['valid_test'] = metric_valid_test
    """

    # prepare output
    Results = {
        'recovered_shared_source': res_recovered_shared_source,
        'recovered_source': res_recovered_source,
        'initial_recovered_source': res_initial_recovered_source,
        'ground_truth_source': res_ground_truth_source,
        'weight': res_wp,
        'weight_init': res_w0p,
        'x': x_rs_dict,
        # 'mcc': res_mcc,
        # 'metric': res_metric,
    }

    return Results


def run_ica(args, config, method="ica"):
    # wandb.init(project=method, entity="deepmisa")

    seed = args.seed if args.seed else config.seed
    set_seed(seed)
    data_path = args.data_path
    n_modality = config.n_modality
    experiment = config.experiment
    dataset = config.dataset
    n_layer = args.n_layer if args.n_layer else config.n_layer
    latent_dim = args.n_source if args.n_source else config.latent_dim
    n_segment = args.n_segment if args.n_segment else config.n_segment
    n_obs_per_seg = args.n_obs_per_seg if args.n_obs_per_seg else config.n_obs_per_seg

    # initialization
    init_method = config.init.method
    mgpca_segnorm = config.init.mgpca_segnorm

    if experiment == "sim":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg*3, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)
        
        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_data(x, y, s, n_segment, n_obs_per_seg)
        
        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "sim-img":
        # generate synthetic data
        x, y, s = generate_synthetic_data(latent_dim, n_segment, n_obs_per_seg, n_layer, 
                                          seed=seed, simulation_method=dataset, 
                                          one_hot_labels=True, vary_mean=False)

        x_train, y_train, s_train, x_valid, y_valid, s_valid, x_test, y_test, s_test = split_sim_img_data(x, y, s, n_segment, n_obs_per_seg)

        res_ground_truth_source = {'train': s_train, 'valid': s_valid, 'test': s_test}

    elif experiment == "img":
        data = sio.loadmat(data_path)
        
        x_train, y_train, x_valid, y_valid, x_test, y_test = split_img_data(data)

        res_ground_truth_source = {}
    
    print(f'Running {method} experiment with L={n_layer}; n_obs_per_seg={n_obs_per_seg}; n_seg={n_segment}; n_source={latent_dim}; seed={seed}')
    
    key_list = ['train', 'valid', 'test']
    x_dict = {'train': x_train, 'valid': x_valid, 'test': x_test}
    s_rec_dict = {}
    res_recovered_source = []
    res_mcc = []
    res_metric = {}

    # remove mean across subjects for each modality prior to MGPCA
    x_train_mean = x_train.mean(axis=0)[None,:,:]
    x_train_rm = x_train - x_train_mean

    if init_method == 'mgpca':
        _, init = run_mgpca(X=[x_train_rm[:,:,m].T for m in range(n_modality)], 
                            n_source=latent_dim, 
                            U=y_train,
                            segnorm=mgpca_segnorm)
    else:
        init = [np.eye(latent_dim) + np.random.uniform(-0.1,0.1,(latent_dim, latent_dim)) for _ in range(n_modality)] # identity initialization + random initialization

    # MGPCA
    for i, key in enumerate(key_list):
        x_set = x_dict[key]
        s_ica = []
        for m in range(n_modality):
            Ki, Wi, Si = picard(x_set[:,:,m].T,
                                ortho=False,
                                extended=False,
                                centering=False,
                                w_init=init[m])
            scale = np.linalg.norm(Si, axis=1)
            s_norm = Si / scale[:, None]
            s_ica.append(s_norm.T)
        s_rec_dict[key] = s_ica

    # store results
    for m in range(n_modality):
        res_recovered_source.append({'train':s_rec_dict['train'][m], 'valid':s_rec_dict['valid'][m], 'test':s_rec_dict['test'][m]})
    """
    if experiment in ["sim", "sim-img"]:
        for m in range(n_modality):
            if experiment == "sim":
                res_mcc.append({'train': mean_corr_coef_per_segment(s_rec_dict['train'][m], s_train[:,:,m], y_train), \
                                'valid': mean_corr_coef_per_segment(s_rec_dict['valid'][m], s_valid[:,:,m], y_valid), \
                                'test': mean_corr_coef_per_segment(s_rec_dict['test'][m], s_test[:,:,m], y_test)})
            elif experiment == "sim-img":
                # res_mcc.append({'train': mean_corr_coef(s_rec_dict['train'][m], s_train[:,:,m]), \
                #                 'valid': mean_corr_coef(s_rec_dict['valid'][m], s_valid[:,:,m]), \
                #                 'test': mean_corr_coef(s_rec_dict['test'][m], s_test[:,:,m])})
                res_mcc.append({'train': mean_corr_coef_per_segment(s_rec_dict['train'][m], s_train[:,:,m], y_train), \
                                'valid': mean_corr_coef_per_segment(s_rec_dict['valid'][m], s_valid[:,:,m], y_valid), \
                                'test': mean_corr_coef_per_segment(s_rec_dict['test'][m], s_test[:,:,m], y_test), \
                                'valid_test': mean_corr_coef_per_segment(np.concatenate([s_rec_dict['valid'][m], s_rec_dict['test'][m]], axis=0), \
                                                                         np.concatenate([s_valid[:,:,m], s_test[:,:,m]], axis=0), \
                                                                         np.concatenate([y_valid, y_test], axis=0))})
                
        metric_train = MMSE(np.dstack(s_rec_dict['train']), s_train, y_train)
        metric_valid = MMSE(np.dstack(s_rec_dict['valid']), s_valid, y_valid)
        metric_test = MMSE(np.dstack(s_rec_dict['test']), s_test, y_test)
        res_metric = {'train': metric_train, 'valid': metric_valid, 'test': metric_test}
        if experiment == "sim-img":
            metric_valid_test = MMSE(np.concatenate([np.dstack(s_rec_dict['valid']), np.dstack(s_rec_dict['test'])], axis=0), \
                                     np.concatenate([s_valid, s_test], axis=0), \
                                     np.concatenate([y_valid, y_test], axis=0))
            res_metric['valid_test'] = metric_valid_test
    """
    
    # prepare output
    Results = {
        'recovered_source': res_recovered_source,
        'ground_truth_source': res_ground_truth_source,
        # 'mcc': res_mcc,
        # 'metric': res_metric
    }

    return Results