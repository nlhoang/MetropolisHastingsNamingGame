"""
Perception building blocks shared by both MHNG agents:
`Encoder` (image -> latent, chosen by a `backbone` name string)
`Decoder`/`GenericDecoder` (latent -> image, chosen by dataset)
`GaussianHead` and `GenericMLP` (with `output_gaussian=True`) both implement the VAE reparameterization trick.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from base.cifar_resnet import resnet18 as cifar_resnet18
from base.cifar_resnet import resnet34 as cifar_resnet34
from torchvision.models import (
    resnet18, resnet34, resnet50, resnet101,
    ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, ResNet101_Weights
)


class Encoder(nn.Module):
    def __init__(
            self,
            backbone='resnet18',
            pretrained=False,
            weights=None,           # torchvision weights OR None
            ckpt_path=None,         # SSL checkpoint OR None
            freeze_backbone=False,
    ):
        super(Encoder, self).__init__()

        if not pretrained:
            weights = None
            ckpt_path = None

        if pretrained and weights is None and ckpt_path is None:
            if backbone == "resnet18":
                weights = ResNet18_Weights.DEFAULT
            elif backbone == "resnet34":
                weights = ResNet34_Weights.DEFAULT
            elif backbone == "resnet50":
                weights = ResNet50_Weights.DEFAULT
            elif backbone == "resnet101":
                weights = ResNet101_Weights.DEFAULT

        if backbone == 'resnet18':
            self.resnet = resnet18(weights=weights, zero_init_residual=True)
            self.resnet.fc = nn.Identity()
            self.backbone = self.resnet
            if pretrained:
                print(f'Load ResNet18 with weights={weights}')

        elif backbone == 'resnet34':
            self.resnet = resnet34(weights=weights, zero_init_residual=True)
            self.resnet.fc = nn.Identity()
            self.backbone = self.resnet
            if pretrained:
                print(f'Load ResNet34 with weights={weights}')

        elif backbone == 'resnet50':
            self.resnet = resnet50(weights=weights, zero_init_residual=True)
            self.resnet.fc = nn.Identity()
            self.backbone = self.resnet
            if pretrained:
                print(f'Load ResNet50 with weights={weights}')

        elif backbone == 'resnet101':
            self.resnet = resnet101(weights=weights, zero_init_residual=True)
            self.resnet.fc = nn.Identity()
            self.backbone = self.resnet
            if pretrained:
                print(f'Load ResNet101 with weights={weights}')

        elif backbone == 'resnet_cifar18':
            self.resnet = cifar_resnet18(weights=weights, zero_init_residual=True)
            self.resnet.fc = nn.Identity()
            self.backbone = self.resnet
        elif backbone == 'resnet_cifar34':
            self.resnet = cifar_resnet34(weights=weights, zero_init_residual=True)
            self.resnet.fc = nn.Identity()
            self.backbone = self.resnet

        elif backbone == 'generic-mlp-MNIST-1':
            self.backbone = GenericMLP_Enc(input_dim=28*28, feature_dim=512, hidden_dim=1024, num_layers=2)
        elif backbone == 'generic-mlp-MNIST-2':
            self.backbone = GenericMLP_Enc(input_dim=28*28, feature_dim=512, hidden_dim=1024, num_layers=3)
        elif backbone == 'generic-cnn-MNIST-1':
            self.backbone = GenericCNN_MNIST(channels=[16, 32], output_dim=512)
        elif backbone == 'generic-cnn-MNIST-2':
            self.backbone = GenericCNN_MNIST(channels=[16, 32, 64], output_dim=512)

        elif backbone == 'cnn-cifar-1':
            self.backbone = GenericCNN_CIFAR(d=512, in_channels=3, channels=(64, 128, 256),
                                             blocks_per_stage=(2, 2, 2),
                                             use_bn=True, l2_normalize=True, pool_type="avg")
        elif backbone == 'cnn-cifar-2':
            self.backbone = GenericCNN_CIFAR(d=256, in_channels=3, channels=(64, 128),
                                             blocks_per_stage=(1, 1),
                                             use_bn=True, l2_normalize=True, pool_type="avg")
        elif backbone == 'cnn-cifar-3':
            self.backbone = GenericCNN_CIFAR(d=512, in_channels=3, channels=(64, 128, 256, 512),
                                             blocks_per_stage=(2, 2, 2, 2),
                                             use_bn=True, l2_normalize=True, pool_type="avg")

        else:
            print('Backbone not supported')

        if ckpt_path is not None:
            ckpt = torch.load(ckpt_path, map_location="cpu")
            state_dict = ckpt.get("state_dict", ckpt)
            self.backbone.load_state_dict(state_dict, strict=False)
            print(f"Loaded ResNet weights from {ckpt_path}")

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, x):
        x = self.backbone(x)
        return x

#--------------------------------------

class GenericDecoder(nn.Module):
    def __init__(
            self,
            latent_dim: int,
            input_channels: int,
            output_channels: int,
            start_size: int,
            num_upsamples: int
    ):
        super(GenericDecoder, self).__init__()

        # --- 1. Latent Space to Initial Feature Map ---
        flat_size = input_channels * start_size * start_size
        self.fc = nn.Linear(latent_dim, flat_size)
        self.input_channels = input_channels
        self.start_size = start_size

        # --- 2. Build the Upsampling Decoder (ConvTranspose Layers) ---
        layers = []
        in_channels = input_channels

        # Create the ConvTranspose+ReLU blocks
        for i in range(num_upsamples):
            if i < num_upsamples - 1:
                out_channels = in_channels // 2
                layers.append(nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1))
                layers.append(nn.ReLU(inplace=True))
                in_channels = out_channels  # Update channels for the next iteration
            else:  # Last layer: output channels match the target image channels (1 for MNIST, 3 for RGB)
                layers.append(nn.ConvTranspose2d(in_channels, output_channels, kernel_size=4, stride=2, padding=1))
                layers.append(nn.Sigmoid())

        self.decoder = nn.Sequential(*layers)

    def forward(self, z):
        x = self.fc(z)
        x = x.view(z.size(0), self.input_channels, self.start_size, self.start_size)
        x = self.decoder(x)
        return x


def Decoder(dataset: str, latent_dim: int) -> nn.Module:
    if dataset.lower() in ['mnist', 'fashionmnist', 'kmnist']:  # MNIST (28x28, 1 Channel)
        return GenericDecoder(
            latent_dim=latent_dim,  # e.g., 512
            input_channels=128,  # Channels after Linear Layer: 128 * 7 * 7
            output_channels=1,  # Grayscale image
            start_size=7,  # Initial spatial size
            num_upsamples=2  # 7->14->28
        )

    else:  # Settings for Images (224x224, 3 Channels)
        return GenericDecoder(
            latent_dim=latent_dim,  # e.g., 16
            input_channels=256,  # Channels after Linear Layer: 256 * 7 * 7
            output_channels=3,  # RGB image
            start_size=7,  # Initial spatial size
            num_upsamples=5  # 7->14->28->56->112->224
        )

#--------------------------------------

class GenericMLP(nn.Module):
    def __init__(
            self,
            input_dim: int,             # input dimension
            hidden_dim: int = None,     # hidden dimension
            output_dim: int = None,     # output dim (or latent dim if output_gaussian=True)
            num_layers: int = 1,        # number of hidden layers
            last_relu: bool = False,    # apply ReLU on final output layer
            last_bn: bool = False,      # apply BN on final output layer
            output_gaussian: bool = False,  # output mu, logvar
    ):
        super(GenericMLP, self).__init__()
        self.output_gaussian = output_gaussian

        if hidden_dim is None:
            hidden_dim = input_dim // 2
        if output_dim is None:
            output_dim = hidden_dim

        # if gaussian: output_dim is interpreted as latent_dim
        self.latent_dim = output_dim if output_gaussian else None
        final_out_dim = 2 * output_dim if output_gaussian else output_dim

        layers = []
        in_dim = input_dim

        # ----- hidden layers -----
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())  # always ReLU for hidden layers
            in_dim = hidden_dim

        # ----- final output layer -----
        layers.append(nn.Linear(in_dim, final_out_dim))

        # For Gaussian mu/logvar, we don't want BN/ReLU on top of them
        if not output_gaussian:
            if last_bn:
                layers.append(nn.BatchNorm1d(final_out_dim))
            if last_relu:
                layers.append(nn.ReLU())

        self.net = nn.Sequential(*layers)

    def forward(self, x):
        out = self.net(x)  # if gaussian: shape (B, 2 * latent_dim)
        if self.output_gaussian:
            mu, logvar = torch.chunk(out, 2, dim=-1)  # each (B, latent_dim)
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
            return z, mu, logvar
        else:
            return out

#--------------------------------------

class GaussianHead(nn.Module):
    """MLP head projecting a feature vector to a Gaussian (mu, logvar)
    Used in MHNG for the Metropolis-Hastings acceptance ratio calculation.
    """
    def __init__(
        self,
        input_dim: int,
        latent_dim: int,
        hidden_dim: int = None,
        num_layers: int = 1,
        use_layernorm: bool = False,
    ):
        super().__init__()

        if hidden_dim is None:
            hidden_dim = input_dim

        layers = []
        in_dim = input_dim

        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            if use_layernorm:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            in_dim = hidden_dim

        self.mlp = nn.Sequential(*layers)
        self.fc = nn.Linear(in_dim, 2 * latent_dim)

    def forward(self, h):
        h = self.mlp(h)
        mu, logvar = self.fc(h).chunk(2, dim=-1)

        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
        else:
            z = mu

        return z, mu, logvar


class GenericMLP_Enc(nn.Module):
    def __init__(
            self,
            feature_dim: int,
            input_dim: int = 28 * 28,
            hidden_dim: int = None,
            num_layers: int = None,     # number of hidden layers
            last_relu: bool = False,    # apply ReLU on last hidden layer
            last_bn: bool = False       # apply BN on final output layer
    ):
        super().__init__()
        self.flatten = nn.Flatten()
        self.encoder = GenericMLP(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            output_dim=feature_dim,
            num_layers=num_layers,
            last_relu=last_relu,
            last_bn=last_bn
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.encoder(x)


class GenericCNN_MNIST(nn.Module):
    def __init__(
        self,
        in_channels=1,
        channels=[16, 32],      # number of conv layers = len(channels)
        kernel_size=4,
        stride=2,
        padding=1,
        output_dim=512          # final feature dimension
    ):
        super().__init__()

        layers = []
        prev_c = in_channels

        # ----- conv layers -----
        for c in channels:
            layers.append(nn.Conv2d(prev_c, c, kernel_size=kernel_size, stride=stride, padding=padding))
            layers.append(nn.ReLU())
            prev_c = c

        self.conv = nn.Sequential(*layers)

        x = torch.zeros(1, 1, 28, 28)
        with torch.no_grad():
            h = self.conv(x)
        conv_output_dim = h.numel()

        # ----- final linear layer -----
        self.fc = nn.Linear(conv_output_dim, output_dim)

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class GenericCNN_CIFAR(nn.Module):
    def __init__(
        self,
        d=512,
        in_channels=3,
        channels=(64, 128, 256),      # channels per stage
        blocks_per_stage=(2, 2, 2),   # conv layers per stage
        use_bn=True,
        l2_normalize=True,
        pool_type="avg",              # "avg" or "max"
    ):
        super().__init__()

        assert len(channels) == len(blocks_per_stage), \
            "channels and blocks_per_stage must have same length"

        layers = []
        curr_in = in_channels

        for stage_idx, (c_out, n_blocks) in enumerate(zip(channels, blocks_per_stage)):
            for b in range(n_blocks):
                layers.append(nn.Conv2d(curr_in, c_out, kernel_size=3, padding=1))
                if use_bn:
                    layers.append(nn.BatchNorm2d(c_out))
                layers.append(nn.ReLU(inplace=True))
                curr_in = c_out

            # Add spatial downsampling between stages (except after last stage)
            if stage_idx < len(channels) - 1:
                layers.append(nn.MaxPool2d(kernel_size=2))

        self.features = nn.Sequential(*layers)

        if pool_type == "avg":
            self.pool = nn.AdaptiveAvgPool2d(1)
        elif pool_type == "max":
            self.pool = nn.AdaptiveMaxPool2d(1)
        else:
            raise ValueError("pool_type must be 'avg' or 'max'")

        self.fc = nn.Linear(channels[-1], d)
        self.l2_normalize = l2_normalize

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x, return_featmap=False):
        x = self.features(x)
        featmap = x
        x = self.pool(x).flatten(1)
        z = self.fc(x)
        if self.l2_normalize:
            z = F.normalize(z, dim=1)
        return (z, featmap) if return_featmap else z
