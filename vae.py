import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# question 1 decoder
class Decoder(nn.Module):
    """
    latent space z goes through linear layer and ReLU, and second linear layer
    result is reshaped into image.
    outputs logits
    """
    def __init__(self, latent=32, hidden=300, dist='bernoulli'):
        super().__init__()
        
        # Bernoulli: 1 number per pixel. Categorical: 256 numbers per pixel (one per grey value)
        self.C = 1 if dist == 'bernoulli' else 256   # logits per pixel
        self.lin1 = nn.Linear(latent, hidden)
        self.lin2 = nn.Linear(hidden, self.C * 28 * 28)

    def forward(self, z):
        # z: batch, latent
        h = self.lin1(z) # (batch, hidden)
        h = torch.relu(h) # (batch, hidden)
        out = self.lin2(h) # (bathc, C*28*28)
        logits = out.reshape(-1, self.C, 28, 28) # (batch, C, 28, 28)
        return logits


def sample_output(logits, dist):
    """turns logits into probabilties (sigmoid for Bernoulli, softmax for categorical)
    draws random pixels.
    """
    if dist == 'bernoulli':
        probs = torch.sigmoid(logits) # probability that each pixel is 1 (bathc, 1, 28, 28)
        x = torch.bernoulli(probs) # random 0/1 pixels (batch, 1, 28, 28)
        return x

    # categorical: softmax over the 256 grey values of each pixel
    probs = F.softmax(logits, dim=1) # (bathc, 256, 28, 28), sum to 1 over dim 1
    probs = probs.permutate(0, 2, 3, 1) # (batch, 28, 28, 256), categories last

    x = torch.distribution.Categorical(probs=probs).sample() # (batch, 28, 28), values 0...256
    x = x.float()/255 # scale to 0,1
    x = x.unsqueeze(1) # (batch, 1, 28, 28)

    return x

# question 2 encoder
class Encoder(nn.Module):
    """
    flatten image and runs through linear layer, ReLU, linear layer.
    output split in half: mu (mean) and logvar (variance)
    """
    def __init__(self, latent=32, hidden=300):
        super().__init__()
        self.latent = latent
        self.lin1 = nn.Linear(28 * 28, hidden)
        self.lin2 = nn.Linear(hidden, 2 * latent) # one half for mu, one half for logvar

    def forward(self, x):
        # x = (batch, 1, 28, 28)
        x = x.flatten(1) # (batch, 784)
        h = self.lin1(x) # (batch, hidden)
        h = torch.relu(h) # (batch, hidden)
        out = self.lin2(h) # (batch, 2* latent)
        mu, logvar = out.chunk(2, dim=1) # two tensor of (batch, laten)

        return mu, logvar

# question 4 helpe function
def sample(mu, logvar):
    """Reparametrization trick: returns z: (B, M).
    """
    std = torch.exp(0.5 * logvar) # std (batch, latent)
    eps = torch.randn_like(std) # noise from normal distribution (batch, latent)
    z = mu + std * eps
    return z

def kl(mu, logvar):
    """KL: compute KL term for each latent dimension,
    sum over latent dimensions.
    returns: (B,).
    """
    var = torch.exp(logvar) # variance (batch, latent)
    per_dim = var + mu **2 - 1 - logvar # KL part for each laten dim (batch, latent)
    KL_per_image = 0.5*per_dim.sum(dim=1) # add up latent dimensions (batch,)
    return KL_per_image

#Question 5 
class VAE(nn.Module):
    """
    encoder > sample z > decoder
    """
    def __init__(self, latent=32, hidden=300, dist='bernoulli'):
        super().__init__()
        self.latent = latent
        self.dist = dist
        self.encoder = Encoder(latent, hidden)
        self.decoder = Decoder(latent, hidden, dist)

    def output_dist(self, logits):
        if self.dist == 'bernoulli':
            return torch.distributions.Bernoulli(logits=logits) # (batch, 1, 28, 28)
        # categorical: move the 256 grey values to the last dim
        logits = logits.permute(0, 2, 3, 1).unsqueeze(1) # (batch, 1, 28, 28, 256)
        return torch.distributions.Categorical(logits=logits) # (batch, 1, 28, 28)

    def forward(self, x):
        # x: (batch, 1, 28, 28)
        mu, logvar = self.encoder(x) # (batch, latent) each
        z = sample(mu, logvar) # (batch, latent)
        logits = self.decoder(z) # (batch, C, 28, 28)
        return self.output_dist(logits), mu, logvar

    @torch.no_grad()
    def sample(self, n):
        z = torch.randn(n, self.latent) # (n, latent)
        logits = self.decoder(z)
        x = self.output_dist(logits).sample() # (n, 1, 28, 28)
        if self.dist == 'categorical':
            x = x.float() / 255 # grey values 0..255 -> 0..1
        return x


def to_target(x, dist):
    
    if dist == 'bernoulli':
        return (x > 0.5).float() # binary pixels 0/1
    return (x * 255).round().long() # grey values 0..255


#Question 6 
def elbo_loss(model, x):
    px, mu, logvar = model(x)
    target = to_target(x, model.dist)

    rec = -px.log_prob(target).sum(dim=(1, 2, 3)) # reconstruction loss per image (batch,)
    kl_term = kl(mu, logvar) # KL per image (batch,)
    loss = (rec + kl_term).mean() # sum both terms per image, then average over batch

    return loss, rec.mean(), kl_term.mean()


def get_data(batch_size=128):
    from torchvision import datasets, transforms
    data = datasets.MNIST('data', train=True, download=True, transform=transforms.ToTensor())
    train_set, val_set = torch.utils.data.random_split(data, [50000, 10000])
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=batch_size)
    return train_loader, val_loader


def train(model, train_loader, val_loader, epochs=10, lr=1e-3):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_losses, val_losses = [], [] # one value per epoch

    for epoch in range(epochs):
        # training
        model.train()
        total = 0
        for x, _ in train_loader:
            loss, rec, kl_term = elbo_loss(model, x)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        train_losses.append(total / len(train_loader))

        # validation
        model.eval()
        total = 0
        with torch.no_grad():
            for x, _ in val_loader:
                loss, _, _ = elbo_loss(model, x)
                total += loss.item()
        val_losses.append(total / len(val_loader))

        print(f'epoch {epoch+1}: train loss {train_losses[-1]:.2f}, val loss {val_losses[-1]:.2f}')

    return train_losses, val_losses

def run_training(dist='bernoulli', epochs=10):
    """trains VAE, save model(q5, q6)"""
    torch.manual_seed(0)
    train_loader, val_loader = get_data()
    model = VAE(latent=32, hidden=300, dist=dist)
    train_losses, val_losses = train(model, train_loader, val_loader, epochs=epochs)

    torch.save(model.state_dict(), f'vae_{dist}.pt')

    plt.figure()
    plt.plot(range(1, epochs + 1), train_losses, label='train')
    plt.plot(range(1, epochs + 1), val_losses, label='validation')
    plt.xlabel('epoch')
    plt.ylabel('negative ELBO')
    plt.legend()
    plt.savefig(f'loss_{dist}.png', dpi=200)
    return model



if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'train':
    dist = sys.argv[2] if len(sys.argv) > 2 else 'bernoulli'
    run_training(dist)

# check for q1 untrained samples
elif __name__ == '__main__':
    fig, axes = plt.subplots(2, 1, figsize=(10, 3.4))

    for ax, dist in zip(axes, ['bernoulli', 'categorical']):
        decoder = Decoder(latent=32, dist=dist)   # untrained: random weights

        z = torch.randn(16, 32)                   # random input: 16 vectors from N(0, 1)
        logits = decoder(z)                       # output distribution parameters
        images = sample_output(logits, dist)      # random output: sample the pixels

        row = torch.cat(list(images[:, 0]), dim=1)    # put the 16 images side by side, (28, 28*16)
        ax.imshow(row.detach(), cmap='gray')
        ax.set_title(dist)
        ax.axis('off')

    plt.savefig('untrained_samples.png', dpi=200)
    