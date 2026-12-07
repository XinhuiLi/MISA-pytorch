import numpy as np
from scipy.optimize import linear_sum_assignment
from picard import picard
from model.mgpca import run_mgpca
from metrics.mcc import mean_corr_coef_per_segment
from runners.data_utils import run_picard


def mgpca_init(x_train, n_modality, latent_dim, y_train, mgpca_segnorm=None):
    # remove mean across subjects for each modality prior to MGPCA
    x_train_mean = x_train.mean(axis=0)[None,:,:]
    x_train_rm = x_train - x_train_mean
    s_init_mgpca_rm, w_mgpca = run_mgpca(X=[x_train_rm[:,:,m].T for m in range(n_modality)],
                                         n_source=latent_dim,
                                         U=y_train,
                                         segnorm=mgpca_segnorm)
    # add transformed data mean to MGPCA sources
    s_init = []
    for m, sm in enumerate(s_init_mgpca_rm):
        s_init.append(sm + x_train_mean[:,:,m] @ w_mgpca[m].T)
    return s_init, w_mgpca


def permica_init(x_train, y_train):
    n_modality = x_train.shape[2]
    x_ica_list = []
    for m in range(n_modality):
        x_ica_list.append(run_picard(x_train[:,:,m]))

    s_init = []
    for m in range(n_modality-1):
        _, rdc_ica_list = mean_corr_coef_per_segment(x_ica_list[m], x_ica_list[-1], y_train)
        rdc_ica = np.mean(np.abs(np.dstack(rdc_ica_list)), axis=2)
        _, cind = linear_sum_assignment(-rdc_ica.T)
        s_init.append(x_ica_list[m][:,cind])
    s_init.append(x_ica_list[-1])
    return s_init


def mgpca_ica_init(x_train, n_modality, latent_dim, y_train, mgpca_segnorm=None):
    # MGPCA
    s_init_mgpca_rm, _ = run_mgpca(X=[x_train[:,:,m].T for m in range(n_modality)],
                                   n_source=latent_dim,
                                   U=y_train,
                                   segnorm=mgpca_segnorm)
    # ICA
    s_init = []
    for sm in s_init_mgpca_rm:
        Ki, Wi, Si = picard(sm.T,
                            ortho=False,
                            extended=False,
                            centering=False)
        scale = np.linalg.norm(Si, axis=1)
        s_norm = Si / scale[:, None]
        s_init.append(s_norm.T)
    return s_init


def mgpca_gica_init(x_train, n_modality, latent_dim, y_train, mgpca_segnorm=None):
    s_init_mgpca_rm, _ = run_mgpca(X=[x_train[:,:,m].T for m in range(n_modality)],
                                   n_source=latent_dim,
                                   U=y_train,
                                   segnorm=mgpca_segnorm)
    Ki, Wi, Si = picard(np.concatenate(s_init_mgpca_rm, axis=1).T,
                        ortho=False,
                        extended=False,
                        centering=False)
    scale = np.linalg.norm(Si, axis=1)
    s_norm = Si / scale[:, None]
    s_init = [Si[m*latent_dim:(m+1)*latent_dim,:].T for m in range(n_modality)]
    return s_init
