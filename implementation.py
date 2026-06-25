import torch
import torch.nn as nn
import numpy as np

# Temporal Convolutional Network (TCN) block
class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation):
        super(TCNBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=(kernel_size-1)*dilation, dilation=dilation)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=(kernel_size-1)*dilation, dilation=dilation)
        self.residual = nn.Conv1d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else None

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        if self.residual:
            x = self.residual(x)
        return self.relu(out + x)

# Generator using TCN
class Generator(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers, kernel_size):
        super(Generator, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(TCNBlock(
                in_channels=input_dim if i == 0 else hidden_dim,
                out_channels=hidden_dim,
                kernel_size=kernel_size,
                dilation=2**i
            ))
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.tcn(x)
        x = x.mean(dim=-1)  # Global average pooling
        return self.fc(x)

# Discriminator using TCN
class Discriminator(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, kernel_size):
        super(Discriminator, self).__init__()
        layers = []
        for i in range(num_layers):
            layers.append(TCNBlock(
                in_channels=input_dim if i == 0 else hidden_dim,
                out_channels=hidden_dim,
                kernel_size=kernel_size,
                dilation=2**i
            ))
        self.tcn = nn.Sequential(*layers)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = self.tcn(x)
        x = x.mean(dim=-1)  # Global average pooling
        return torch.sigmoid(self.fc(x))

# Training loop
def train_gan(generator, discriminator, data, num_epochs, batch_size, lr, device):
    criterion = nn.BCELoss()
    optimizer_g = torch.optim.Adam(generator.parameters(), lr=lr)
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=lr)

    for epoch in range(num_epochs):
        for i in range(0, len(data) - batch_size, batch_size):
            real_data = data[i:i+batch_size].to(device)
            batch_size = real_data.size(0)

            # Train Discriminator
            optimizer_d.zero_grad()
            real_labels = torch.ones(batch_size, 1).to(device)
            fake_labels = torch.zeros(batch_size, 1).to(device)

            real_preds = discriminator(real_data)
            real_loss = criterion(real_preds, real_labels)

            noise = torch.randn(batch_size, 1, real_data.size(2)).to(device)
            fake_data = generator(noise).unsqueeze(1)
            fake_preds = discriminator(fake_data.detach())
            fake_loss = criterion(fake_preds, fake_labels)

            d_loss = real_loss + fake_loss
            d_loss.backward()
            optimizer_d.step()

            # Train Generator
            optimizer_g.zero_grad()
            fake_preds = discriminator(fake_data)
            g_loss = criterion(fake_preds, real_labels)
            g_loss.backward()
            optimizer_g.step()

        print(f"Epoch [{epoch+1}/{num_epochs}], D Loss: {d_loss.item():.4f}, G Loss: {g_loss.item():.4f}")

if __name__ == '__main__':
    # Hyperparameters
    input_dim = 1
    hidden_dim = 64
    output_dim = 1
    num_layers = 3
    kernel_size = 3
    num_epochs = 10
    batch_size = 32
    lr = 0.001
    seq_length = 100
    num_samples = 1000

    # Generate dummy financial time series data
    np.random.seed(42)
    data = np.cumsum(np.random.randn(num_samples, seq_length), axis=1)
    data = torch.tensor(data, dtype=torch.float32).unsqueeze(1)  # Add channel dimension

    # Initialize models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    generator = Generator(input_dim, hidden_dim, output_dim, num_layers, kernel_size).to(device)
    discriminator = Discriminator(input_dim, hidden_dim, num_layers, kernel_size).to(device)

    # Train GAN
    train_gan(generator, discriminator, data, num_epochs, batch_size, lr, device)