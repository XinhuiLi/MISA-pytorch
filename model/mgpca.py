import numpy as np

def run_mgpca(X, n_source, U=None, segnorm=True, rec_type='WT', whiten=True):
    """
    Run multimodal group PCA on data X.
    :param X: list of numpy arrays, each of shape (n_feature, n_sample)
    :param n_source: int, number of components to extract
    :param U: array, one-hot encoded auxiliary variable with segment information (n_sample, n_segment)
    :param segnorm: bool, whether to normalize covariance by each segment
    :param rec_type: str, reconstruction type ('WT' or 'PINV')
    :return: S: list of numpy arrays, each of shape (n_sample, n_source)
    :return: whtM: list of numpy arrays, each of shape (n_source, n_feature)
    :return: H: numpy array, shape (n_source, n_sample)
    """
    
    M = range(len(X))
    n_sample = X[0].shape[1]
    V = [x.shape[0] for x in X]
    
    if n_sample <= min(V):
        cvx = np.zeros((n_sample, n_sample))
        
        if segnorm:
            n_segment = U.shape[1]
            for x in X:
                # for seg in range(n_segment):
                #     ind = np.where(U[:,seg]==1)[0]
                #     n_obs_per_seg = len(ind)
                #     cvx_ = np.cov(x[:, ind], rowvar=False)
                #     cvx += cvx_ / (len(M) * np.trace(cvx_) / n_obs_per_seg)
                x_segment_list = []
                for seg in range(n_segment):
                    ind = np.where(U[:,seg]==1)[0]
                    n_obs_per_seg = len(ind)
                    x_segment = x[:, ind]
                    x_segment_norm = np.sqrt(n_obs_per_seg / (len(M) * np.sum(x_segment**2))) * x_segment
                    x_segment_demeaned = x_segment_norm - np.mean(x_segment_norm, axis=0)[None, :]
                    x_segment_list.append(x_segment_demeaned)
                
                for seg1 in range(n_segment):
                    for seg2 in range(seg1, n_segment):
                        ind1 = np.where(U[:,seg1]==1)[0]
                        ind2 = np.where(U[:,seg2]==1)[0]
                        n_obs = np.sqrt(len(ind1) * len(ind2))
                        cvx_ = x_segment_list[seg1].T @ x_segment_list[seg2]
                        # TODO check if we need to normalize here
                        cvx_norm = cvx_ / (len(M) * np.trace(cvx_) / n_obs)
                        for i, ii in enumerate(ind1):
                            for j, jj in enumerate(ind2):
                                cvx[ii, jj] += cvx_norm[i, j]
                                cvx[jj, ii] += cvx_norm[i, j]
        else:
            for x in X:
                cvx_ = np.cov(x, rowvar=False)
                cvx += cvx_ / (len(M) * np.trace(cvx_) / n_sample)
        
        # Subject-level PCA reduction...
        eigval, H = np.linalg.eig(cvx)
        # print(eigval)
        eigval = eigval[:n_source]
        # print(eigval)
        H = H[:, :n_source] # H is the V matrix in X=USV^T, where X is concatenated modalities
    
    else:
        if segnorm:
            n_segment = U.shape[1]
            X_modality_list = []
            for x in X:
                X_segment_list = []
                for seg in range(n_segment):
                    ind = np.where(U[:,seg]==1)[0]
                    n_obs_per_seg = len(ind)
                    X_segment = np.sqrt(n_obs_per_seg / (len(M) * np.sum(x[:, ind]**2))) * x[:, ind]
                    # print(np.mean(X_segment, axis=0)[None, :])
                    X_segment_demeaned = X_segment - np.mean(X_segment, axis=0)[None, :]
                    X_segment_list.append(X_segment_demeaned)
                X_modality_list.append(np.concatenate(X_segment_list, axis=1))
            X_cat = np.concatenate(X_modality_list, axis=0)

            # X_cat2 = np.concatenate([np.sqrt(n_sample / (len(M) * np.sum(x**2))) * x for x in X], axis=0)
            # print("1", X_cat[:5,:5])
            # print("2", X_cat2[:5,:5])
            # print("max diff", np.max(np.abs(X_cat-X_cat2)))

        else:
            X_cat = np.concatenate([np.sqrt(n_sample / (len(M) * np.sum(x**2))) * x for x in X], axis=0)
        
        cvx = X_cat @ X_cat.T
        
        eigval, eigvec = np.linalg.eig(cvx)
        # print(eigval)
        eigval = eigval[:n_source]
        # print(eigval)
        eigvec = eigvec[:, :n_source]
        H = ((np.diag(1.0 / np.sqrt(eigval)) @ eigvec.T) @ X_cat).T # H is the V matrix in X=USV^T, where X is concatenated modalities
    
    init_A_list = [np.sqrt(n_sample / (len(M) * np.sum(x**2))) * (x @ H) for x in X]
    norm_A_list = [np.sum(a**2, axis=0) for a in init_A_list]
    
    if len(M) == 1:
        norm_A = np.sqrt(norm_A_list)
    else:
        norm_A = np.sqrt(np.sum(norm_A_list,axis=0)) # The sum of a list automatically stacks along the new (first) dimension, norm_A is the singular values
    
    A = [a / norm_A for a in init_A_list] # A is the U matrix in X=USV^T, where X is concatenated modalities
    
    if rec_type.upper() == 'WT':
        whtM = [a.T for a in A]
    elif rec_type.upper() == 'PINV':
        whtM = [np.linalg.pinv(a) for a in A]
    
    H = np.sqrt(n_sample - 1) * H.T
    if whiten:
        whtM = [np.sqrt(n_sample - 1) * np.sqrt(n_sample / (len(M) * np.sum(x**2))) * (1.0 / norm_A).reshape(-1, 1) * w for x, w in zip(X, whtM)]
    else:
        whtM = [np.sqrt(n_sample - 1) * np.sqrt(n_sample / (len(M) * np.sum(x**2))) * w for x, w in zip(X, whtM)]

    S = [(w @ x).T for x, w in zip(X, whtM)]
    
    return S, whtM


def compute_info_criteria_from_mgpca(X, n_source):
    """
    Compute information criteria from multimodal group PCA.
    :param X: list of numpy arrays, each of shape (n_feature, n_sample)
    :param n_source: int, number of components to extract
    :return: aic: numpy array, shape (n_source-1,)
    :return: kic: numpy array, shape (n_source-1,)
    :return: mdl: numpy array, shape (n_source-1,)
    """
    M = range(len(X))
    n_sample = X[0].shape[1]
    V = [x.shape[0] for x in X]
    
    if n_sample <= min(V):
        cvx = np.zeros((n_sample, n_sample))
        
        for mm in M:
            cvx_ = np.cov(X[mm], rowvar=False)
            cvx += cvx_ / (len(M) * np.trace(cvx_) / n_sample)
        
        # Subject-level PCA reduction...
        eigval, H = np.linalg.eig(cvx)
        eigval = eigval[:n_source]
        H = H[:, :n_source]
    
    else:
        X_cat = np.concatenate([np.sqrt(n_sample / (len(M) * np.sum(x**2))) * x for x in X], axis=0)
        cvx = X_cat @ X_cat.T
        
        eigval, eigvec = np.linalg.eig(cvx)
        eigval = eigval[:n_source]
        eigvec = eigvec[:, :n_source]
        H = ((np.diag(1.0 / np.sqrt(eigval)) @ eigvec.T) @ X_cat).T
    
    # Step 1: Compute eigvec and normalize
    eigvec = [(x @ H) for x in X]
    norm_eigvec = [np.sum(u**2, axis=0) for u in eigvec]
    norm_eigvec = np.sqrt(np.sum(np.array(norm_eigvec), axis=0))
    eigvec = [u / norm_eigvec for u in eigvec]
    eigvec = np.concatenate(eigvec, axis=1).T

    # Step 2: Compute square root of eigenvalues
    lambda_sqrt = np.sqrt(eigval)

    p = n_source
    aic = np.zeros(p - 1)
    kic = np.zeros(p - 1)
    mdl = np.zeros(p - 1)

    # Step 3: Loop through and compute AIC, KIC, and MDL
    for k in range(p - 1):
        LH = (1 / (p - k)) * np.sum(np.log(lambda_sqrt[k+1:])) - np.log(np.mean(lambda_sqrt[k+1:]))
        mlh = 0.5 * n_sample * (p - k) * LH
        df = 1 + 0.5 * k * (2 * p - k + 1)
        
        aic[k] = -2 * mlh + 2 * df
        kic[k] = -2 * mlh + 3 * df
        mdl[k] = -mlh + 0.5 * df * np.log(n_sample)
    
    return aic, kic, mdl