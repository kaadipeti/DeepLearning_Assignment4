"""
Deep Learning, Assignment 4A, questions 7-9.

Builds on vae.py (questions 1-6): the Encoder, Decoder, VAE, sample(), kl(),
elbo_loss() and train() used here are the ones from vae.py.

Run from the repo folder:
    python q7_9.py q7     # reconstructions + samples from the trained model (vae_bernoulli.pt)
    python q7_9.py q8     # train with latent size 2, plot the latent space
    python q7_9.py q9     # same, with a learned multivariate Gaussian prior
"""
import sys
import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torchvision import datasets, transforms

from vae import VAE, sample, kl, elbo_loss, to_target, train

DATA_ROOT = 'data'


def get_data(batch_size=128, root=DATA_ROOT):
    """Same split as vae.get_data (50k train / 10k validation), without downloading."""
    data = datasets.MNIST(root, train=True, download=False, transform=transforms.ToTensor())
    train_set, val_set = torch.utils.data.random_split(data, [50000, 10000])
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size)
    return train_loader, val_loader


# ---------------------------------------------------------------------------
# Question 9: a multivariate Gaussian prior p(z) = N(m, S), with S = L L^T.
# m and L are learned together with the encoder and decoder.
# ---------------------------------------------------------------------------
class VAEMultiPrior(VAE):
    def __init__(self, latent=2, hidden=300, dist='bernoulli'):
        super().__init__(latent, hidden, dist)
        self.prior_mean = nn.Parameter(torch.zeros(latent))         # m
        self.prior_L_raw = nn.Parameter(torch.zeros(latent, latent))  # gives L below

    def prior_L(self):
        """Lower-triangular L with a positive diagonal, so S = L L^T is a valid covariance.
        At the start (all zeros) L = I, so the prior starts as N(0, I)."""
        L = torch.tril(self.prior_L_raw, diagonal=-1)
        return L + torch.diag(torch.exp(torch.diagonal(self.prior_L_raw)))

    @torch.no_grad()
    def sample(self, n):
        # reparametrization for the prior: z = m + L eps, eps ~ N(0, I)
        eps = torch.randn(n, self.latent)
        z = self.prior_mean + eps @ self.prior_L().T
        x = self.output_dist(self.decoder(z)).sample()
        if self.dist == 'categorical':
            x = x.float() / 255
        return x


def kl_multi(mu, logvar, m, L):
    """KL( N(mu, diag(exp(logvar))) || N(m, L L^T) ), one value per image -> (batch,).

    KL = 0.5 * [ tr(S^-1 D) + (m - mu)^T S^-1 (m - mu) - k + log det S - log det D ]
    with D = diag(sigma^2) and S = L L^T.
    """
    k = mu.size(1)
    var = torch.exp(logvar)                                   # (batch, k)
    L_inv = torch.linalg.inv(L)                               # (k, k)
    S_inv = L_inv.T @ L_inv                                   # S^-1
    trace = (var * torch.diagonal(S_inv)).sum(dim=1)          # tr(S^-1 D)
    diff = (m - mu) @ L_inv.T                                 # L^-1 (m - mu), per row
    mahal = (diff ** 2).sum(dim=1)                            # (m-mu)^T S^-1 (m-mu)
    logdet_S = 2 * torch.log(torch.diagonal(L)).sum()
    logdet_D = logvar.sum(dim=1)
    return 0.5 * (trace + mahal - k + logdet_S - logdet_D)


def elbo_loss_multi(model, x):
    """Same as elbo_loss in vae.py, but with the KL to the learned prior."""
    px, mu, logvar = model(x)
    target = to_target(x, model.dist)
    rec = -px.log_prob(target).sum(dim=(1, 2, 3))            # (batch,)
    kl_term = kl_multi(mu, logvar, model.prior_mean, model.prior_L())  # (batch,)
    loss = (rec + kl_term).mean()
    return loss, rec.mean(), kl_term.mean()


def train_with(model, loss_fn, train_loader, val_loader, epochs=10, lr=1e-3):
    """Same loop as train() in vae.py, but with the loss function as an argument."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses, val_losses = [], []
    for epoch in range(epochs):
        model.train()
        total = 0
        for x, _ in train_loader:
            loss, _, _ = loss_fn(model, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        train_losses.append(total / len(train_loader))
        model.eval()
        total = 0
        with torch.no_grad():
            for x, _ in val_loader:
                loss, _, _ = loss_fn(model, x)
                total += loss.item()
        val_losses.append(total / len(val_loader))
        print(f'epoch {epoch+1}: train loss {train_losses[-1]:.2f}, val loss {val_losses[-1]:.2f}', flush=True)
    return train_losses, val_losses


@torch.no_grad()
def latent_means(model, loader):
    """Encoder means (the centre of q(z|x)) and labels for every image in loader."""
    model.eval()
    zs, ys, xs = [], [], []
    for x, y in loader:
        mu, _ = model.encoder(x)
        zs.append(mu); ys.append(y); xs.append(x)
    return torch.cat(zs), torch.cat(ys), torch.cat(xs)


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def image_grid(images, nrow):
    """(n, 1, 28, 28) -> one big (rows*28, nrow*28) image with 2-pixel gaps."""
    n = images.size(0)
    rows = math.ceil(n / nrow)
    grid = torch.zeros(rows * 30 - 2, nrow * 30 - 2)   # 0 = white gaps when drawn with cmap='gray_r'
    for i in range(n):
        r, c = divmod(i, nrow)
        grid[r * 30:r * 30 + 28, c * 30:c * 30 + 28] = images[i, 0]
    return grid


def plot_latent_scatter(ax, z, y, prior=None):
    """Q8/Q9: latent means coloured by digit (one legend entry per digit).
    prior: optional (mean, covariance) of the prior, drawn as 1- and 2-sd ellipses (Q9)."""
    cmap = plt.get_cmap('tab10')
    for d in range(10):
        pts = z[y == d]
        ax.scatter(pts[:, 0], pts[:, 1], s=1.5, color=cmap(d), alpha=0.5, linewidths=0,
                   rasterized=True, label=str(d))
    if prior is not None:
        m, S = prior
        vals, vecs = torch.linalg.eigh(S)
        t = torch.linspace(0, 2 * math.pi, 200)
        circle = torch.stack([torch.cos(t), torch.sin(t)], dim=1)
        for r, ls in [(1, '-'), (2, '--')]:
            ell = m + r * (circle * vals.sqrt()) @ vecs.T
            ax.plot(ell[:, 0], ell[:, 1], color='black', lw=0.8, ls=ls)
    ax.set_xlabel('$z_1$'); ax.set_ylabel('$z_2$')
    ax.set_aspect('equal')


def plot_latent_images(ax, z, x, n_show=700, size=0.06, seed=0):
    """Q8/Q9: the same latent space, with points replaced by the actual images.
    n_show random validation images are drawn; size is a thumbnail's width as a fraction of the plot."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(z.size(0), generator=g)[:n_show]
    lo, hi = z.min(0).values, z.max(0).values
    span = (hi - lo).max().item()
    half = span * size / 2                      # half a thumbnail's width, in latent units
    for (a, b), img in zip(z[idx].tolist(), x[idx]):
        ax.imshow(img[0], cmap='gray_r', vmin=0, vmax=1, interpolation='nearest',
                  extent=(a - half, a + half, b - half, b + half))
    ax.set_xlabel('$z_1$'); ax.set_ylabel('$z_2$')
    ax.set_aspect('equal')


# ---------------------------------------------------------------------------
# The three questions
# ---------------------------------------------------------------------------
@torch.no_grad()
def q7(model_path='vae_bernoulli.pt', n=12):
    """Reconstructions of validation images and new samples from the trained model."""
    model = VAE(32, 300, 'bernoulli')
    model.load_state_dict(torch.load(model_path))
    model.eval()
    _, val_loader = get_data()
    x = next(iter(val_loader))[0][:n]

    mu, logvar = model.encoder(x)
    probs = torch.sigmoid(model.decoder(sample(mu, logvar)))
    rows_a = [(x, 'input'), (probs, 'reconstruction\n(probabilities)'), (torch.bernoulli(probs), 'reconstruction\n(sampled)')]

    probs = torch.sigmoid(model.decoder(torch.randn(n, 32)))
    rows_b = [(probs, 'sample\n(probabilities)'), (torch.bernoulli(probs), 'sample\n(sampled)')]

    fig, axes = plt.subplots(2, 1, figsize=(6.0, 3.4), gridspec_kw=dict(height_ratios=[3, 2], hspace=0.35))
    for ax, rows, title in [(axes[0], rows_a, '(a) Reconstructions of validation images'),
                            (axes[1], rows_b, '(b) New samples from the prior, z ~ N(0, I)')]:
        ax.imshow(image_grid(torch.cat([r[0] for r in rows]), nrow=n), cmap='gray_r', vmin=0, vmax=1)
        ax.set_xticks([]); ax.set_yticks([30 * i + 14 for i in range(len(rows))])
        ax.set_yticklabels([r[1] for r in rows], fontsize=7); ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=9, loc='left')
    fig.savefig('q7_vae_bernoulli.png', dpi=300, bbox_inches='tight')


def latent_figure(z, y, x, path, title, prior=None):
    """Q8/Q9 figure: (a) scatter coloured by digit, (b) the same space drawn with the images."""
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6), gridspec_kw=dict(wspace=0.3))
    plot_latent_scatter(axes[0], z, y, prior=prior)
    plot_latent_images(axes[1], z, x)
    axes[1].set_xlim(axes[0].get_xlim()); axes[1].set_ylim(axes[0].get_ylim())
    axes[0].set_title('(a) Encoder means, coloured by digit', fontsize=9, loc='left')
    axes[1].set_title('(b) Same space, as images', fontsize=9, loc='left')
    fig.suptitle(title, x=0.02, ha='left', fontsize=9)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=10, markerscale=5, bbox_to_anchor=(0.5, -0.06), title='digit')
    fig.savefig(path, dpi=300, bbox_inches='tight')


def q8(epochs=20):
    """Train a VAE with a 2-D latent space (standard normal prior) and plot the latent space."""
    train_loader, val_loader = get_data()
    model = VAE(2, 300, 'bernoulli')
    train(model, train_loader, val_loader, epochs=epochs)
    torch.save(model.state_dict(), 'vae_latent2.pt')
    z, y, x = latent_means(model, val_loader)
    latent_figure(z, y, x, 'q8_latent_space.png', 'Latent size 2, standard normal prior N(0, I)')


def q9(epochs=20):
    """Same as q8, but with the learned multivariate Gaussian prior N(m, L L^T)."""
    train_loader, val_loader = get_data()
    model = VAEMultiPrior(2, 300, 'bernoulli')
    train_with(model, elbo_loss_multi, train_loader, val_loader, epochs=epochs)
    torch.save(model.state_dict(), 'vae_latent2_multiprior.pt')
    with torch.no_grad():
        L = model.prior_L()
        prior = (model.prior_mean.clone(), L @ L.T)
    print('learned prior mean', prior[0].tolist())
    print('learned prior covariance', prior[1].tolist())
    z, y, x = latent_means(model, val_loader)
    latent_figure(z, y, x, 'q9_latent_space.png',
                  'Latent size 2, learned prior N(m, S) (black: 1 and 2 sd contours)', prior=prior)


if __name__ == '__main__':
    torch.manual_seed(0)            # same seed as run_training in vae.py, so the same train/validation split
    question = sys.argv[1] if len(sys.argv) > 1 else ''
    if question in ('q7', 'q8', 'q9'):
        globals()[question]()
    else:
        print('usage: python q7_9.py q7|q8|q9')
