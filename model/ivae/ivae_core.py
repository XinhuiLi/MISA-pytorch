import numpy as np
import torch
from torch import optim
from torch import distributions as dist
from torch import nn
from torch.nn import functional as F
from numbers import Number
from model.utils import set_seed
# import pdb

def weights_init(m):
    if isinstance(m, nn.Linear):
        nn.init.xavier_uniform_(m.weight.data)


class ResidualMixin:
    """Adds an affine skip path to an MLP: out = skip(x) [+ aux_skip(u)] + branch(x).

    The nonlinear branch's last layer is zero-initialised (via `zero_branch_output`),
    so at initialisation the network is exactly affine. When the skip path is
    warm-started from a converged linear model, training starts at the linear
    solution and nonlinearity is only added where it improves the objective.
    """

    def _init_residual(self, residual, skip_in_dim, aux_dim=None):
        self.residual = residual
        if residual:
            self.skip = nn.Linear(skip_in_dim, self.output_dim)
            if aux_dim:
                self.aux_skip = nn.Linear(aux_dim, self.output_dim, bias=False)

    def zero_branch_output(self):
        if getattr(self, 'residual', False):
            nn.init.zeros_(self.fc[-1].weight)
            nn.init.zeros_(self.fc[-1].bias)


class MLP(ResidualMixin, nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layer, activation='none', slope=.1, device='cpu', residual=False):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_layer = n_layer
        self.device = device
        if isinstance(hidden_dim, Number):
            self.hidden_dim = [hidden_dim] * (self.n_layer - 1)
        elif isinstance(hidden_dim, list):
            self.hidden_dim = hidden_dim
        else:
            raise ValueError('Wrong argument type for hidden_dim: {}'.format(hidden_dim))

        if isinstance(activation, str):
            self.activation = [activation] * (self.n_layer - 1)
        elif isinstance(activation, list):
            self.hidden_dim = activation
        else:
            raise ValueError('Wrong argument type for activation: {}'.format(activation))

        self._act_f = []
        for act in self.activation:
            if act == 'lrelu':
                self._act_f.append(lambda x: F.leaky_relu(x, negative_slope=slope))
            elif act == 'xtanh':
                self._act_f.append(lambda x: self.xtanh(x, alpha=slope))
            elif act == 'sigmoid':
                self._act_f.append(F.sigmoid)
            elif act == 'none':
                self._act_f.append(lambda x: x)
            else:
                ValueError('Incorrect activation: {}'.format(act))

        if self.n_layer == 1:
            _fc_list = [nn.Linear(self.input_dim, self.output_dim)]
        else:
            _fc_list = [nn.Linear(self.input_dim, self.hidden_dim[0])]
            for i in range(1, self.n_layer - 1):
                # TODO dropout
                _fc_list.append(nn.Linear(self.hidden_dim[i - 1], self.hidden_dim[i]))
            _fc_list.append(nn.Linear(self.hidden_dim[self.n_layer - 2], self.output_dim))
        self.fc = nn.ModuleList(_fc_list)
        self._init_residual(residual, self.input_dim)
        self.to(self.device)

    @staticmethod
    def xtanh(x, alpha=.1):
        """tanh function plus an additional linear term"""
        return x.tanh() + alpha * x

    def forward(self, x):
        h = x
        for c in range(self.n_layer):
            if c == self.n_layer - 1:
                h = self.fc[c](h)
            else:
                h = self._act_f[c](self.fc[c](h))
        if self.residual:
            h = h + self.skip(x)
        return h


class MLP_aux(ResidualMixin, nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, n_layer, activation='none', slope=.1, device='cpu', use_aux=False, aux_dim=None, residual=False):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.n_layer = n_layer
        self.device = device
        self.use_aux = use_aux
        self.aux_dim = aux_dim
        if isinstance(hidden_dim, Number):
            self.hidden_dim = [hidden_dim] * (self.n_layer - 1)
        elif isinstance(hidden_dim, list):
            self.hidden_dim = hidden_dim
        else:
            raise ValueError('Wrong argument type for hidden_dim: {}'.format(hidden_dim))

        if isinstance(activation, str):
            self.activation = [activation] * (self.n_layer - 1)
        elif isinstance(activation, list):
            self.hidden_dim = activation
        else:
            raise ValueError('Wrong argument type for activation: {}'.format(activation))

        self._act_f = []
        for act in self.activation:
            if act == 'lrelu':
                self._act_f.append(lambda x: F.leaky_relu(x, negative_slope=slope))
            elif act == 'xtanh':
                self._act_f.append(lambda x: self.xtanh(x, alpha=slope))
            elif act == 'sigmoid':
                self._act_f.append(F.sigmoid)
            elif act == 'none':
                self._act_f.append(lambda x: x)
            else:
                ValueError('Incorrect activation: {}'.format(act))

        if self.n_layer == 1:
            _fc_list = [nn.Linear(self.input_dim, self.output_dim)]
        else:
            _fc_list = [nn.Linear(self.input_dim, self.hidden_dim[0])]
            for i in range(1, self.n_layer - 1):
                _fc_list.append(nn.Linear(self.hidden_dim[i - 1], self.hidden_dim[i]))
            _fc_list.append(nn.Linear(self.hidden_dim[self.n_layer - 2], self.output_dim))
        self.fc = nn.ModuleList(_fc_list)

        if use_aux:
            if n_layer == 1:
                _aux_fc_list = [nn.Linear(self.aux_dim, self.output_dim, bias=False)]
            else:
                _aux_fc_list = [nn.Linear(self.aux_dim, self.hidden_dim[0], bias=False)]
            self.aux_fc = nn.ModuleList(_aux_fc_list)
        self._init_residual(residual, self.input_dim, aux_dim if use_aux else None)
        self.to(self.device)

    @staticmethod
    def xtanh(x, alpha=.1):
        """tanh function plus an additional linear term"""
        return x.tanh() + alpha * x

    def forward(self, x):
        h = x[:,:self.input_dim] # data
        hu = x[:,self.input_dim:] # auxilliary information
        
        for c in range(self.n_layer):
            if self.n_layer == 1 and self.use_aux:
                h = self.fc[c](h) + self.aux_fc[c](hu)
            elif c == self.n_layer - 1:
                h = self.fc[c](h)
            elif c == 0 and self.use_aux:
                h = self._act_f[c](self.fc[c](h) + self.aux_fc[c](hu))
            else:
                h = self._act_f[c](self.fc[c](h))
        if self.residual:
            h = h + self.skip(x[:,:self.input_dim])
            if self.use_aux:
                h = h + self.aux_skip(hu)
        return h


def _collapse_affine(net, in_dim, aux_dim=0):
    """Return (A, B, c) such that net(x, u) = x A^T + u B^T + c for an affine (activation='none') net."""
    device = next(net.parameters()).device
    with torch.no_grad():
        zeros = torch.zeros(1, in_dim + aux_dim, device=device)
        c = net(zeros)[0]
        eye = torch.eye(in_dim + aux_dim, device=device)
        cols = net(eye) - c  # row j = response to unit input j
        A = cols[:in_dim].T
        B = cols[in_dim:].T if aux_dim else None
    return A, B, c


def warm_start_from_linear(model, ckpt_file):
    """Initialise the skip paths of a residual iVAE from a converged linear iVAE checkpoint.

    The linear checkpoint may have any depth/width; each of its sub-networks is
    collapsed to its equivalent affine map and copied into the corresponding
    `skip` / `aux_skip` layer. Together with the zero-initialised nonlinear branch,
    the residual model then reproduces the linear model exactly at initialisation.
    """
    sd = torch.load(ckpt_file, map_location='cpu', weights_only=False)
    if any(k.startswith('_orig_mod.') for k in sd):
        sd = {k.replace('_orig_mod.', '', 1): v for k, v in sd.items()}

    names = ['g', 'logv', 'f', 'logl']
    for name in names:
        net = getattr(model, name)
        if not getattr(net, 'residual', False):
            raise ValueError(f'warm_start_from_linear: model.{name} is not residual')
        n_fc = len([k for k in sd if k.startswith(f'{name}.fc.') and k.endswith('.weight')])
        if n_fc == 0:
            raise KeyError(f'warm_start_from_linear: no weights for {name} in {ckpt_file}')
        in_dim = sd[f'{name}.fc.0.weight'].shape[1]
        out_dim = sd[f'{name}.fc.{n_fc - 1}.weight'].shape[0]
        hidden = [sd[f'{name}.fc.{i}.weight'].shape[0] for i in range(n_fc - 1)] or 1
        has_aux = f'{name}.aux_fc.0.weight' in sd
        if isinstance(net, MLP_aux):
            aux_dim = sd[f'{name}.aux_fc.0.weight'].shape[1] if has_aux else 0
            lin = MLP_aux(in_dim, out_dim, hidden, n_fc, activation='none',
                          use_aux=has_aux, aux_dim=aux_dim if has_aux else None)
        else:
            aux_dim = 0
            lin = MLP(in_dim, out_dim, hidden, n_fc, activation='none')
        prefix = f'{name}.'
        lin.load_state_dict({k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)})
        A, B, c = _collapse_affine(lin, in_dim, aux_dim)

        if A.shape != net.skip.weight.shape:
            raise ValueError(f'warm_start_from_linear: {name} shape mismatch {tuple(A.shape)} vs {tuple(net.skip.weight.shape)}')
        with torch.no_grad():
            net.skip.weight.copy_(A.to(net.skip.weight.device))
            net.skip.bias.copy_(c.to(net.skip.bias.device))
            if hasattr(net, 'aux_skip'):
                if B is not None:
                    net.aux_skip.weight.copy_(B.to(net.aux_skip.weight.device))
                else:
                    nn.init.zeros_(net.aux_skip.weight)
        net.zero_branch_output()
    print(f'Warm-started residual iVAE skip paths from {ckpt_file}')
    return model


class Dist:
    def __init__(self):
        pass

    def sample(self, *args):
        pass

    def log_pdf(self, *args, **kwargs):
        pass


class Normal(Dist):
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        self.c = 2 * np.pi * torch.ones(1).to(self.device)
        self._dist = dist.normal.Normal(torch.zeros(1).to(self.device), torch.ones(1).to(self.device))
        self.name = 'gauss'

    def sample(self, mu, v):
        # reparameterization trick for sampling from a normal distribution with diagonal covariance
        eps = self._dist.sample(mu.size()).squeeze()
        scaled = eps.mul(v.sqrt())
        return scaled.add(mu)

    def log_pdf(self, x, mu, v, reduce=True, param_shape=None):
        """compute the log-pdf of a normal distribution with diagonal covariance"""
        if param_shape is not None:
            mu, v = mu.view(param_shape), v.view(param_shape)
        lpdf = -0.5 * (torch.log(self.c) + v.log() + (x - mu).pow(2).div(v))
        if reduce:
            return lpdf.sum(dim=-1)
        else:
            return lpdf

    def log_pdf_full(self, x, mu, v):
        """
        compute the log-pdf of a normal distribution with full covariance
        v is a batch of "pseudo sqrt" of covariance matrices of shape (batch_size, d_latent, d_latent)
        mu is batch of means of shape (batch_size, d_latent)
        """
        batch_size, d = mu.size()
        cov = torch.einsum('bik,bjk->bij', v, v)  # compute batch cov from its "pseudo sqrt"
        assert cov.size() == (batch_size, d, d)
        inv_cov = torch.inverse(cov)  # works on batches
        c = d * torch.log(self.c)
        # matrix log det doesn't work on batches!
        _, logabsdets = self._batch_slogdet(cov)
        xmu = x - mu
        return -0.5 * (c + logabsdets + torch.einsum('bi,bij,bj->b', [xmu, inv_cov, xmu]))

    def _batch_slogdet(self, cov_batch: torch.Tensor):
        """
        compute the log of the absolute value of determinants for a batch of 2D matrices. Uses torch.slogdet
        this implementation is just a for loop, but that is what's suggested in torch forums
        gpu compatible
        """
        batch_size = cov_batch.size(0)
        signs = torch.empty(batch_size, requires_grad=False).to(self.device)
        logabsdets = torch.empty(batch_size, requires_grad=False).to(self.device)
        for i, cov in enumerate(cov_batch):
            signs[i], logabsdets[i] = torch.slogdet(cov)
        return signs, logabsdets


class Laplace(Dist):
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        self._dist = dist.laplace.Laplace(torch.zeros(1).to(self.device), torch.ones(1).to(self.device) / np.sqrt(2))
        self.name = 'laplace'

    def sample(self, mu, b):
        eps = self._dist.sample(mu.size())
        scaled = eps.mul(b)
        return scaled.add(mu)

    def log_pdf(self, x, mu, b, reduce=True, param_shape=None):
        """compute the log-pdf of a laplace distribution with diagonal covariance"""
        if param_shape is not None:
            mu, b = mu.view(param_shape), b.view(param_shape)
        lpdf = -torch.log(2 * b) - (x - mu).abs().div(b)
        if reduce:
            return lpdf.sum(dim=-1)
        else:
            return lpdf


class Bernoulli(Dist):
    def __init__(self, device='cpu'):
        super().__init__()
        self.device = device
        self._dist = dist.bernoulli.Bernoulli(0.5 * torch.ones(1).to(self.device))
        self.name = 'bernoulli'

    def sample(self, p):
        eps = self._dist.sample(p.size())
        return eps

    def log_pdf(self, x, f, reduce=True, param_shape=None):
        """compute the log-pdf of a laplace distribution with diagonal covariance"""
        if param_shape is not None:
            f = f.view(param_shape)
        lpdf = x * torch.log(f) + (1 - x) * torch.log(1 - f)
        if reduce:
            return lpdf.sum(dim=-1)
        else:
            return lpdf


class iVAE(nn.Module):
    def __init__(self, latent_dim, data_dim, aux_dim, prior=None, decoder=None, encoder=None,
                 n_layer=3, hidden_dim=50, activation="lrelu", slope=.1, device="cpu", 
                 anneal=False, use_aux=False, method="diva", seed=0, residual=False):
        super().__init__()

        self.seed = seed
        set_seed(self.seed) # seed torch/numpy per modality so iVAE initial weights are reproducible
        self.data_dim = data_dim
        self.latent_dim = latent_dim
        self.aux_dim = aux_dim
        self.hidden_dim = hidden_dim
        self.n_layer = n_layer
        self.activation = activation
        self.slope = slope
        self.anneal_params = anneal
        self.use_aux = use_aux
        self.method = method
        self.residual = residual

        if prior is None:
            self.prior_dist = Normal(device=device)
        else:
            self.prior_dist = prior

        if decoder is None:
            self.decoder_dist = Normal(device=device)
        else:
            self.decoder_dist = decoder

        if encoder is None:
            self.encoder_dist = Normal(device=device)
        else:
            self.encoder_dist = encoder

        # prior params
        self.prior_mean = torch.zeros(1).to(device)
        if method == "diva":
            self.logl = MLP_aux(aux_dim, latent_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, use_aux=False, residual=residual)
            # decoder params
            self.f = MLP_aux(latent_dim, data_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, use_aux=False, residual=residual)
            self.decoder_var = .01 * torch.ones(1).to(device)
            # encoder params
            self.g = MLP_aux(data_dim, latent_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, use_aux=self.use_aux, aux_dim=aux_dim, residual=residual)
            self.logv = MLP_aux(data_dim, latent_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, use_aux=self.use_aux, aux_dim=aux_dim, residual=residual)
        elif method in ["ivae", "jivae", "givae"]:
            self.logl = MLP(aux_dim, latent_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, residual=residual)
            # decoder params
            self.f = MLP(latent_dim, data_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, residual=residual)
            self.decoder_var = .01 * torch.ones(1).to(device)
            # encoder params
            self.g = MLP(data_dim + aux_dim, latent_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, residual=residual)
            self.logv = MLP(data_dim + aux_dim, latent_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, residual=residual)

        self.apply(weights_init)
        if residual:
            for net in (self.g, self.logv, self.f, self.logl):
                net.zero_branch_output()

        self._training_hyperparams = [1., 1., 1., 1., 1]

    def encoder_params(self, x, u):
        xu = torch.cat((x, u), 1)
        g = self.g(xu)
        logv = self.logv(xu)
        return g, logv.exp() # size: (number of samples, number of latents)

    def decoder_params(self, s):
        f = self.f(s)
        return f, self.decoder_var

    def prior_params(self, u):
        logl = self.logl(u)
        return self.prior_mean, logl.exp()

    def set_aux(self, use_aux = True):
        self.use_aux = use_aux

    def forward(self, x, u):
        prior_params = self.prior_params(u)
        encoder_params = self.encoder_params(x, u)
        z = self.encoder_dist.sample(*encoder_params)
        decoder_params = self.decoder_params(z)
        return decoder_params, encoder_params, z, prior_params

    def elbo(self, x, u):
        decoder_params, (g, v), z, prior_params = self.forward(x, u)
        log_px_z = self.decoder_dist.log_pdf(x, *decoder_params)
        log_qz_xu = self.encoder_dist.log_pdf(z, g, v)
        log_pz_u = self.prior_dist.log_pdf(z, *prior_params)

        if self.anneal_params:
            a, b, c, d, N = self._training_hyperparams
            M = z.size(0)
            log_qz_tmp = self.encoder_dist.log_pdf(z.view(M, 1, self.latent_dim), g.view(1, M, self.latent_dim),
                                                   v.view(1, M, self.latent_dim), reduce=False)
            log_qz = torch.logsumexp(log_qz_tmp.sum(dim=-1), dim=1, keepdim=False) - np.log(M * N)
            log_qz_i = (torch.logsumexp(log_qz_tmp, dim=1, keepdim=False) - np.log(M * N)).sum(dim=-1)

            return (a * log_px_z - b * (log_qz_xu - log_qz) - c * (log_qz - log_qz_i) - d * (
                    log_qz_i - log_pz_u)).mean(), z

        else:
            return (log_px_z + log_pz_u - log_qz_xu).mean(), z

    def anneal(self, N, max_iter, it):
        thr = int(max_iter / 1.6)
        a = 0.5 / self.decoder_var.item()
        self._training_hyperparams[-1] = N
        self._training_hyperparams[0] = min(2 * a, a + a * it / thr)
        self._training_hyperparams[1] = max(1, a * .3 * (1 - it / thr))
        self._training_hyperparams[2] = min(1, it / thr)
        self._training_hyperparams[3] = max(1, a * .5 * (1 - it / thr))
        if it > thr:
            self.anneal_params = False


class MultivariateNormal(Dist):
    def __init__(self, latent_dim, n_modality, device='cpu'):
        super().__init__()
        self.device = device
        self.c = 2 * np.pi * torch.ones(1).to(self.device)
        self._dist = None #dist.multivariate_normal.MultivariateNormal(torch.zeros(latent_dim * n_modality).to(self.device), torch.eye(latent_dim * n_modality).to(self.device))
        self.latent_dim = latent_dim
        self.n_modality = n_modality
        self.name = 'multivariate_normal'

    def sample(self, mus, vs):
        # TODO check if cov is requires_grad=False
        cov = torch.eye(self.latent_dim * self.n_modality).to(self.device)

        # for i in range(self.n_modality):
        #     for j in range(i+1, self.n_modality):
        #         # element-wise product of mus
        #         prod_mus = mus[i] * mus[j]
        #         # sum over samples, divide by N-1 -> cross-covariance
        #         n_sample = prod_mus.size(0)
        #         cross_cov = prod_mus.sum(dim=0) / (n_sample - 1)
        #         # standard deviation of mus
        #         stds = [torch.clamp(mu.std(dim=0), min=1e-6) for mu in mus]
        #         # divide cross-covariance by product of standard deviations to get cross-correlation
        #         cross_corr = cross_cov / torch.prod(torch.stack(stds), dim=0)
        #         cross_corr = torch.clamp(cross_corr, min=-0.99, max=0.99) # enforce valid range
        #         cov[i*self.latent_dim:(i+1)*self.latent_dim, j*self.latent_dim:(j+1)*self.latent_dim] = torch.diag(cross_corr)
        #         cov[j*self.latent_dim:(j+1)*self.latent_dim, i*self.latent_dim:(i+1)*self.latent_dim] = torch.diag(cross_corr)

        self._dist = dist.multivariate_normal.MultivariateNormal(torch.zeros(self.latent_dim * self.n_modality).to(self.device), cov.to(self.device))
        # import pdb; pdb.set_trace()
        # reparameterization trick for sampling from a normal distribution with full covariance
        eps = self._dist.sample((mus[0].size(0),)) # shape (batch_size, total_dim)
        z = []
        for i, (mu, v) in enumerate(zip(mus, vs)):
            eps_i = eps[:, i*self.latent_dim:(i+1)*self.latent_dim]
            scaled = eps_i * v.sqrt() + mu
            z.append(scaled)
        
        # TODO test
        # v_concat = torch.cat(vs, dim=1)
        # mu_concat = torch.cat(mus, dim=1)
        # scaled_concat = eps * v_concat.sqrt() + mu_concat
        # z = [scaled_concat[:, i*self.latent_dim:(i+1)*self.latent_dim] for i in range(self.n_modality)]

        return z

    def log_pdf(self, xs, mus, vs, reduce=True, param_shape=None):
        lpdfs = []
        for m in range(self.n_modality):
            x = xs[m]
            mu = mus[m]
            v = vs[m]
            if param_shape is not None:
                mu, v = mu.view(param_shape), v.view(param_shape)
            lpdf = -0.5 * (torch.log(self.c) + v.log() + (x - mu).pow(2).div(v))
            if reduce:
                lpdf = lpdf.sum(dim=-1)
            lpdfs.append(lpdf)
        return lpdfs


class iMVAE(nn.Module):
    def __init__(self, latent_dim, data_dim, aux_dim, prior=None, decoder=None, encoder=None, n_modality=2,
                 n_layer=3, hidden_dim=50, activation="lrelu", slope=.1, device="cpu", use_aux=False, seed=0):
        super().__init__()

        self.seed = seed
        # set_seed(self.seed)
        self.data_dim = data_dim
        self.latent_dim = latent_dim
        self.aux_dim = aux_dim
        self.hidden_dim = hidden_dim
        self.n_modality = n_modality
        self.n_layer = n_layer
        self.activation = activation
        self.slope = slope
        self.use_aux = use_aux

        if prior is None:
            self.prior_dist = MultivariateNormal(latent_dim=latent_dim, n_modality=n_modality, device=device)
        else:
            self.prior_dist = prior

        if decoder is None:
            self.decoder_dist = MultivariateNormal(latent_dim=data_dim, n_modality=n_modality, device=device)
        else:
            self.decoder_dist = decoder

        if encoder is None:
            self.encoder_dist = MultivariateNormal(latent_dim=latent_dim, n_modality=n_modality, device=device)
        else:
            self.encoder_dist = encoder

        # prior params
        self.prior_mean = torch.zeros(1).to(device)
        self.logl = nn.ModuleList([MLP_aux(aux_dim, latent_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, use_aux=False) for _ in range(n_modality)])
        # decoder params
        self.f = nn.ModuleList([MLP_aux(latent_dim, data_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, use_aux=False) for _ in range(n_modality)])
        self.decoder_var = .01 * torch.ones(1).to(device)
        # encoder params
        self.g = nn.ModuleList([MLP_aux(data_dim, latent_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, use_aux=self.use_aux, aux_dim=aux_dim) for _ in range(n_modality)])
        self.logv = nn.ModuleList([MLP_aux(data_dim, latent_dim, hidden_dim, n_layer, activation=activation, slope=slope, device=device, use_aux=self.use_aux, aux_dim=aux_dim) for _ in range(n_modality)])
        self.apply(weights_init)

    def encoder_params(self, xs, u):
        xus = [torch.cat((x, u), 1) for x in xs]
        gs = [g(xu) for g, xu in zip(self.g, xus)] # size: 250, 10
        logv = [logv(xu) for logv, xu in zip(self.logv, xus)] # size: 250, 10
        return gs, [lv.exp() for lv in logv] # size: (number of samples, number of latents)

    def decoder_params(self, s):
        fs = [f(s[i]) for i, f in enumerate(self.f)] # size: 250, 10
        return fs, [self.decoder_var] * self.n_modality

    def prior_params(self, u):
        logl = [logl(u) for logl in self.logl] # size: 250, 10
        return [self.prior_mean] * self.n_modality, [l.exp() for l in logl]

    def set_aux(self, use_aux = True):
        self.use_aux = use_aux

    def forward(self, xs, u):
        prior_params = self.prior_params(u)
        encoder_params = self.encoder_params(xs, u)
        z = self.encoder_dist.sample(*encoder_params) # size: 250, 10
        decoder_params = self.decoder_params(z)
        return decoder_params, encoder_params, z, prior_params

    def elbo(self, x, u):
        xs = [x[:,:,m] for m in range(self.n_modality)]
        decoder_params, (g, v), z, prior_params = self.forward(xs, u)
        log_px_z = self.decoder_dist.log_pdf(xs, *decoder_params)
        log_qz_xu = self.encoder_dist.log_pdf(z, g, v)
        log_pz_u = self.prior_dist.log_pdf(z, *prior_params)
        l = [(log_px_z[m] + log_pz_u[m] - log_qz_xu[m]).mean() for m in range(self.n_modality)]
        print(f"L1={l[0].item():.3f}, L2={l[1].item():.3f}")
        return torch.stack(l).sum(), z


if __name__ == "__main__":
    # test iMVAE
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = iMVAE(latent_dim=10, data_dim=10, aux_dim=5, device=device)
    x = torch.randn(250, 10, 2).to(device)
    u = torch.randn(250, 11).to(device)

    optimizer = optim.Adam(model.parameters(), lr=10e-3)
    for step in range(50):
        optimizer.zero_grad()
        elbo, z = model.elbo(x, u)
        print(f"Step: {step}; ELBO: {elbo.item():.3f}")
        elbo.mul(-1).backward()
        optimizer.step()