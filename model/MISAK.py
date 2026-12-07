import copy
# import wandb
import torch
import torch.nn as nn
import random
import numpy as np
import scipy.io as sio
from metrics.misi import MISI
from model.utils import set_seed
try:
    from torch.func import vmap, jacrev  # torch >= 2.0
except ImportError:
    from functorch import vmap, jacrev  # torch 1.13 (icebeem env)


def _batch_jacobian(g, x):
    """Per-sample Jacobians dg/dx of an encoder g, shape (N, out_dim, in_dim), detached.
    Same values as looping torch.autograd.functional.jacobian over samples."""
    x = x.detach()
    try:
        J = vmap(jacrev(lambda xi: g(xi.unsqueeze(0)).squeeze(0)))(x)
    except Exception:
        # fallback: original per-sample loop
        J = torch.stack([torch.autograd.functional.jacobian(g, x[i:i+1]).squeeze(2).squeeze(0) for i in range(x.size(0))])
    return J.detach()


def _batch_JD(J, compute_JD):
    """Batched version of compute_JD over (N, cc, rr) Jacobians; returns (N,) log-determinant terms."""
    cc, rr = J.shape[-2:]
    if cc == rr:
        return torch.linalg.slogdet(J)[1]
    try:
        D = torch.linalg.eigvalsh(J @ J.transpose(-1, -2))[..., -min(cc, rr):]
    except Exception:
        # ill-conditioned: fall back to the per-sample path (with its svd_lowrank fallback)
        return torch.stack([compute_JD(j) for j in J])
    return torch.sum(torch.log(torch.abs(torch.sqrt(D))), dim=-1)

class MISA(nn.Module):
    def __init__(self, weights=list(), index=None, subspace=list(), beta=0.5, eta=1, lam=1, input_dim=list(), output_dim=list(), bias=False, seed=0, device='cpu', model=None, latent_dim=15, method='iva'):
        # Read identity matrix from columns to rows, ie source = columns and subspace = rows
        super(MISA, self).__init__()
        self.seed = seed
        set_seed(self.seed)
        # Set arguments/filters
        assert torch.all(torch.gt(eta, (2-torch.sum(torch.cat(subspace[index], axis=1), axis=1))/2)).item(), "All eta parameters should be lagerer than (2-d)/2."
        assert torch.all(torch.gt(beta, torch.zeros_like(beta))).item(), "All beta parameters should be positive"  # Boolean operations in torch
        assert torch.all(torch.gt(lam, torch.zeros_like(lam))).item(), "All lambda parameters should be positive"
        nu = (2*eta + torch.sum(torch.cat(subspace[index], axis=1), dim=1) - 2)/(2*beta)
        assert torch.all(torch.gt(nu, torch.zeros_like(nu))).item(), "All nu parameter derived from eta and d should be positive."
        # Define variables
        self.device = device
        self.index = index  # M (slice object)
        self.subspace = subspace  # S
        self.beta = beta  # beta
        self.eta = eta  # eta
        self.lam = lam  # lambda
        self.nu = nu
        self.input_model = model
        self.n_modality = index.stop
        self.latent_dim = latent_dim
        self.method = method
        if self.input_model:
            if weights != []:
                self.input_dim = [weights[i].shape[1] for i in range(len(weights))]
                self.output_dim = [weights[i].shape[0] for i in range(len(weights))]
            else:
                self.input_dim = input_dim
                self.output_dim = output_dim
        elif (weights != []) and (not isinstance(weights,str)):
            self.input_dim = [weights[i].shape[1] for i in range(len(weights))]
            self.output_dim = [weights[i].shape[0] for i in range(len(weights))]
        else:
            self.input_dim = input_dim
            self.output_dim = output_dim
        if model is None:
            self.net = nn.ModuleList([nn.Linear(self.input_dim[i], self.output_dim[i], bias = bias) if i in range(self.n_modality)[self.index] else None for i in range(self.n_modality)])  # Optional argument/parameter (w0)
        else:
            self.net = None
        self.output = list()
        self.d = torch.sum(torch.cat(self.subspace[self.index], axis=1), axis=1)
        self.nes = torch.ne(self.d, torch.zeros_like(self.d, device=device))
        self.a = (torch.pow(self.lam, (-1/self.beta))) * torch.exp(torch.lgamma(self.nu + 1 / self.beta)) / (self.d * torch.exp(torch.lgamma(self.nu)))
        self.d_k = [(torch.sum(self.subspace[i].int(), axis=1)).int() for i in range(len(self.subspace))]
        self.K = self.nes.sum()
        if weights == "mgpca":
            pass
        elif weights != []:
            for m in range(self.n_modality)[self.index]:
                with torch.no_grad():
                    self.net[m].weight.copy_(torch.from_numpy(weights[m])) 

    def forward(self, x):
        if self.method == "iva":
            # IVA
            self.output = [l(x[i]) if isinstance(l, nn.Linear) else None for i, l in enumerate(self.net)]
        elif self.method == "deepiva":
            # iVAE
            z = []
            for m in range(self.n_modality):
                encoder_params = self.input_model[m].encoder_params(x[0][:,:,m], x[1]) #x[0]: input data, x[1]: auxiliary information
                # z.append(self.input_model[m].encoder_dist.sample(*encoder_params))
                z.append(encoder_params[0]) # mean, batch size x latent_dim
            self.output = z
        elif self.method == "imvae":
            # iMVAE
            encoder_params = self.input_model.encoder_params([x[0][:,:,m] for m in range(self.n_modality)], x[1]) #x[0]: input data, x[1]: auxiliary information
            self.output = encoder_params[0] # mean, batch size x latent_dim

    def loss(self, x=None, approximate_jacobian=False, scale_control=True):
        JE = 0
        JF = 0
        JC = 0
        JD = 0
        fc = 0
        self.nes
        N = self.output[0].shape[0]
        for kk in list(torch.where(self.nes)[0]):
            y_sub = torch.zeros(N, self.d[kk].int(), device=self.device)
            tot = 0
            for m in range(self.n_modality):
                ix = slice(tot, tot + self.d_k[m][kk].int())
                if ix.start < ix.stop:
                    y_sub[:, ix] = self.output[m][:,self.subspace[m][kk, :] == 1]
                tot = tot + self.d_k[m][kk].int()
            y_sub = y_sub - torch.mean(y_sub, dim=0, keepdim=True)
            yyT = y_sub.T @ y_sub
            try:
                yyT_inv = torch.linalg.inv(yyT)
                is_singular = False
            except RuntimeError:
                is_singular = True
                print("yyT matrix is ill-conditioned.")
                print(f"yyT: {yyT}")
                print(f"yyT condition number: {torch.linalg.cond(yyT)}")
                # np.save("y_sub.npy", y_sub.cpu().numpy())
                # return {"y_sub": y_sub.detach().cpu().numpy(), 
                #         "yyT": yyT.detach().cpu().numpy(),
                #         "weights": [self.input_model[m].f.fc[0].weight for m in range(self.n_modality)],
                #         "bias": [self.input_model[m].f.fc[0].bias for m in range(self.n_modality)]} # "model": self.input_model -> ModuleNotFoundError: No module named 'model'
            if scale_control:
                g_k = torch.pow(torch.diag(yyT), -.5)
                g2_k = torch.pow(torch.diag(yyT), -1)
                g_kInv = torch.pow(torch.diag(yyT), .5)
                ybar_sub = g_kInv * y_sub
                yyTInv = torch.linalg.inv(yyT)
                A = ybar_sub @ yyTInv
                z_k = torch.sum(ybar_sub * A, axis=1)
                z_k_beta = torch.pow(z_k, self.beta[kk])
                JE = JE + self.lam[kk] * torch.mean(z_k_beta)
                if torch.isnan(JE):
                    print("yyT matrix is ill-conditioned. JE is NaN.")
                    print(f"z_k: {z_k}")
                    print(f"z_k_beta: {z_k_beta}")
                    print(f"yyTInv: {yyTInv}")
                    print(f"yyT: {yyT}")
                    print(f"yyT condition number: {torch.linalg.cond(yyT)}")
                    # return {"y_sub": y_sub.detach().cpu().numpy(),
                    #         "yyT": yyT.detach().cpu().numpy(),
                    #         "weights": [self.input_model[m].f.fc[0].weight for m in range(self.n_modality)],
                    #         "bias": [self.input_model[m].f.fc[0].bias for m in range(self.n_modality)]}
                if self.eta[kk] != 1:
                    JF = JF + (1-self.eta[kk]) * torch.mean(torch.log(z_k))
                JC = JC + torch.sum(torch.log(torch.linalg.eigvalsh(g_k[:, None] * (yyT * g_k[None, :]))))
            else:
                D, t1 = torch.linalg.eigh(yyT)
                A = y_sub @ ((t1 * (1./D)) @ t1.T)
                z_k = torch.sum(y_sub * A, dim=1)
                z_k_beta = z_k ** self.beta[kk]
                JE += (self.lam[kk] * (((N - 1) * self.a[kk]) ** self.beta[kk]) / N) * torch.sum(z_k_beta)
                if self.eta[kk] != 1:
                    JF += (1 - self.eta[kk]) * (torch.log(N - 1) + torch.log(self.a[kk])) + ((1 - self.eta[kk]) / N) * torch.sum(torch.log(z_k))
                JC += torch.sum(torch.log(D))
        JC = JC / 2
        if scale_control:
            fc = 0.5 * torch.log(torch.tensor(torch.pi)) * torch.sum(self.d) + torch.sum(torch.lgamma(self.nu)) - torch.sum(torch.lgamma(0.5 * self.d)) - torch.sum(self.nu * torch.log(self.lam)) - torch.sum(torch.log(self.beta))
        else:
            fc = 0.5 * torch.log(torch.tensor(torch.pi)) * torch.sum(self.d[self.nes]) - 0.5 * torch.sum((torch.log(torch.tensor((N - 1))) + torch.log(self.a[self.nes])) * self.d[self.nes]) + torch.sum(torch.lgamma(self.nu[self.nes])) - torch.sum(torch.lgamma(0.5 * self.d[self.nes])) - torch.sum(self.nu[self.nes] * torch.log(self.lam[self.nes])) - torch.sum(torch.log(self.beta[self.nes]))

        def compute_JD(jacobian):
            jacobian = jacobian.squeeze()
            cc,rr = jacobian.size()
            ind = min(cc,rr)
            if rr == cc:
                # input: sample x n_source x (n_source + n_segment)
                jd = torch.linalg.slogdet(jacobian)[1]
            else:
                # rectangular matrix
                jacobian_sq = jacobian @ jacobian.T
                try:
                    D = torch.linalg.eigvalsh(jacobian_sq)[-ind:] # take the largest ind eigenvalues
                except:
                    print("Jacobian matrix is ill-conditioned.")
                    print(f"Jacobian matrix size: {jacobian_sq.size()}")
                    print(f"Jacobian matrix: {jacobian_sq}")
                    _, S, _ = torch.svd_lowrank(jacobian_sq, q=ind)
                    D = torch.flip(S, [0])
                    print(f"Jacobian eigenvalues: {D}")
                jd = torch.sum(torch.log(torch.abs(torch.sqrt(D))))
            return jd

        for m in range(self.n_modality):
            if self.net is not None:
                net_fc = self.net[m]
                jacobian = [net_fc.weight]
            elif self.method in ("deepiva", "imvae"):
                # Per-sample Jacobian of the encoder, vectorized; detached like the former per-sample
                # torch.autograd.functional.jacobian loop, so JD carries no gradient into the encoder
                g = self.input_model[m].g if self.method == "deepiva" else self.input_model.g[m]
                jacobian = _batch_jacobian(g, x[0][:,:,m]) # x[0]: input data, x[1]: auxiliary information
                if approximate_jacobian:
                    jacobian = [torch.mean(jacobian, dim = 0)]
                else:
                    JD = JD - torch.mean(_batch_JD(jacobian, compute_JD))
                    continue

            jd = []
            for j in jacobian:
                jd.append(compute_JD(j))
            JD = JD - torch.mean(torch.stack(jd))
            
        J = JE + JF + JC + JD + fc
        if torch.isnan(J):
            print(f"J: {J:.3f}, JE: {JE:.3f}, JF: {JF:.3f}, JC: {JC:.3f}, JD: {JD:.3f}, fc: {fc:.3f}")
        # wandb.log({'J': J, 'JE': JE, 'JF': JF, 'JC': JC, 'JD': JD, 'fc': fc})
        return J

    def train(self, train_data, n_iter, learning_rate, adam_betas, A=None, scale_control=True):
        if self.method == "iva":
            params = self.parameters()
        elif self.method == "deepiva":
            params = []
            for m in range(self.n_modality):
                params += list(self.input_model[m].parameters()) # remove rows corresponding to u, also look into requires_grad
        elif self.method == "imvae":
            params = self.input_model.parameters()
        
        # accelerator = Accelerator()
        # device = accelerator.device

        optimizer = torch.optim.Adam(params, lr=learning_rate, betas=adam_betas)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=20)
        # model, optimizer, train_data = accelerator.prepare(model, optimizer, train_data)

        training_loss = []
        training_MISI = []        
        trigger_times = 0
        nn_weight_threshold = 1e-12
        loss_threshold = 1e-4
        patience = 2
        
        for it in range(n_iter):
            batch_loss = []
            for i, data in enumerate(train_data):
                # if the number of samples in one batch is less than the number of sources or modalities, skip this batch
                if data[0].shape[0] <= max(self.latent_dim, self.n_modality):
                    continue
                data = [d.to(self.device) for d in data]
                optimizer.zero_grad()
                self.forward(data)
                l = self.loss(x=data, scale_control=scale_control)
                l.backward()
                optimizer.step()
                batch_loss.append(l)
            training_loss.append(batch_loss)
            scheduler.step(torch.mean(torch.stack(batch_loss)))
            
            if A is not None:
                training_MISI.append(MISI([nn.weight.detach().cpu().numpy() for nn in self.net],A,[ss.detach().cpu().numpy() for ss in self.subspace])[0])
                print('MISA \tloss: {} \tMISI: {}'.format(l.detach().cpu().numpy(), training_MISI[-1]))
            
            # early stop
            # if it == 0: 
            #     nn_weight_current = [nn.weight.detach().cpu().numpy() for nn in self.net]
            #     nn_weight_previous = copy.deepcopy(nn_weight_current)
            #     loss_current = l.detach().cpu().numpy()
            #     loss_previous = loss_current
            # else:
            #     nn_weight_current = [nn.weight.detach().cpu().numpy() for nn in self.net]
            #     nn_weight_diff = np.max(np.array([np.max(np.abs(nn_weight_previous[i]-c)) for i, c in enumerate(nn_weight_current)]))
            #     loss_current = l.detach().cpu().numpy()
            #     loss_diff = np.abs(loss_current-loss_previous)
            #     if nn_weight_diff < nn_weight_threshold or loss_diff < loss_threshold:
            #         trigger_times += 1
            #         print(f'Trigger Times: {trigger_times}; Maximum W Difference: {nn_weight_diff}; Loss Difference: {loss_diff}')
            #         if trigger_times > patience:
            #             print(f'Early stopping! \nThe maximum absolute difference of W matrix is less than {nn_weight_threshold} or that of loss is less than {loss_threshold} between the previous and current iteration for {trigger_times} iterations.')
            #             return training_loss, training_MISI, optimizer
            #     else:
            #         trigger_times = 0
            #     nn_weight_previous = copy.deepcopy(nn_weight_current)
            #     loss_previous = loss_current
        
        return training_loss, training_MISI, optimizer

    def predict(self, test_data):
        test_loss = []
        for i, data in enumerate(test_data, 0):
            data = [d.to(self.device) for d in data]
            self.forward(data)
            l = self.loss(x=data)
            test_loss.append(l.detach().cpu().numpy())
        return test_loss

if __name__ == "__main__":
    X_mat = sio.loadmat("simulation_data/X.mat")['X'].squeeze()
    x = [torch.tensor(np.float32(X_mat[i].T)) for i in range(len(X_mat))]
    N = x[0].size(0)
    num_modal = len(x)
    index = slice(0, num_modal)
    W0_mat = sio.loadmat("simulation_data/W0.mat")['W0'].squeeze()
    w = [torch.tensor(np.float32(W0_mat[i])) for i in range(len(W0_mat))]
    K = w[0].size(1) # number of subspaces
    subspace = [torch.eye(K) for _ in range(num_modal)]
    beta = 0.5 * torch.ones(K)
    eta = torch.ones(K)
    lam = torch.ones(K)
    model = MISA(weights=w, index=index, subspace=subspace, beta=beta, eta=eta, lam=lam, input_dim=[], output_dim=[])
    model.cuda()
    model.forward(x)
    print(model.output)
    l = model.loss()
    print(l)
