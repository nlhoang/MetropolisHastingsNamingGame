"""
Metropolis-Hastings Naming Game (MHNG) with a Transformer-Decoder language coder.

Two agents (1 and 2), each with its own encoder/decoder pair, learn a shared discrete emergent language by repeatedly
playing a naming game:
  - a speaker encodes its perception of an image into a message (a sequence of discrete symbols) using its LangCoder;
  - a listener decodes that message back into its own latent space and reconstructs the image from it;
  - the listener uses a Metropolis-Hastings (MH) acceptance (see `compute_2Gaussian_ratio`) to decide, per sample,
  whether to accept the speaker's signal.

`communicate_1to2` / `communicate_2to1` run one direction of this game (agent 1 speaks to
agent 2, or vice versa); `train()` alternates both directions every epoch.
"""

import os
import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from base.base_model import Encoder, Decoder, GaussianHead
from base.utils import display_2data, ce_loss, vicreg_loss
from langCoder import LangCoder


# Gumbel-softmax temperature schedule (see `anneal_temperature`): ensure gradients flow through the discrete message
INIT_TAU: float = 2.0
MIN_TAU: float = 1.0
ANNEAL_RATE: float = 1e-2


class MHNG(nn.Module):
    """Two-agent Metropolis-Hastings Naming Game model.

    Each agent i has an `encoder_i + decoder_i` (latent <-> image), and a `langCoder_i` (latent <-> discrete message).
    `langCoder_i_dist` maps a langCoder's reconstructed latent to a Gaussian (mu, logvar)
    so that the MH acceptance ratio in `_communicate` can be computed as a likelihood ratio between two Gaussians.
    """
    def __init__(
            self,
            dataset: str,
            feature_dim: int,
            word_length: int,
            dictionary_size: int,
            backbone1: str,
            backbone2: str,
            pretrained_backbone: bool = True,
            freeze_backbone: bool = False,
            use_soft_decode: bool = True,  # decode messages with Gumbel/soft probs during training
        ):
        super(MHNG, self).__init__()
        self.use_soft_decode = use_soft_decode
        self.word_length = word_length
        self.dictionary_size = dictionary_size

        self.register_buffer('tau', torch.tensor(INIT_TAU))
        self.register_buffer('global_step', torch.tensor(0.0))

        # Perception Encoder: image -> latent (backbone1/2 may differ, e.g. resnet18 vs resnet34)
        self.encoder1 = Encoder(backbone=backbone1, freeze_backbone=freeze_backbone, pretrained=pretrained_backbone)
        self.encoder2 = Encoder(backbone=backbone2, freeze_backbone=freeze_backbone, pretrained=pretrained_backbone)

        # Perception Decoder: latent -> image (for the reconstruction loss)
        self.decoder1 = Decoder(dataset=dataset, latent_dim=feature_dim)
        self.decoder2 = Decoder(dataset=dataset, latent_dim=feature_dim)

        # Turns a langCoder's decoded latent into a Gaussian belief (mu, logvar)
        self.langCoder1_dist = GaussianHead(input_dim=feature_dim, latent_dim=feature_dim, hidden_dim=feature_dim,
                                            num_layers=1, use_layernorm=False)
        self.langCoder2_dist = GaussianHead(input_dim=feature_dim, latent_dim=feature_dim, hidden_dim=feature_dim,
                                            num_layers=1, use_layernorm=False)

        # Language: latent <-> discrete message (Transformer-decoder based, see langCoder.py)
        self.langCoder1 = LangCoder(latent_dim=feature_dim,
                                    word_length=word_length, dictionary_size=dictionary_size,
                                    hidden_size=256, num_heads=4, num_layers=2, dim_feedforward=256)

        self.langCoder2 = LangCoder(latent_dim=feature_dim,
                                    word_length=word_length, dictionary_size=dictionary_size,
                                    hidden_size=256, num_heads=4, num_layers=2, dim_feedforward=256)

    def communicate_1to2(self, x1, x2): # 1 = speaker, 2 = listener
        return self._communicate(x1, x2,
                                 speaker_encoder=self.encoder1, speaker_langCoder=self.langCoder1,
                                 listener_encoder=self.encoder2, listener_langCoder=self.langCoder2,
                                 listener_langCoder_dist=self.langCoder2_dist, listener_decoder=self.decoder2)

    def communicate_2to1(self, x1, x2): # 2 = speaker, 1 = listener
        return self._communicate(x2, x1,
                                 speaker_encoder=self.encoder2, speaker_langCoder=self.langCoder2,
                                 listener_encoder=self.encoder1, listener_langCoder=self.langCoder1,
                                 listener_langCoder_dist=self.langCoder1_dist, listener_decoder=self.decoder1)

    def _communicate(
            self, x_speaker, x_listener,
            speaker_encoder, speaker_langCoder,
            listener_encoder, listener_langCoder, listener_langCoder_dist, listener_decoder):
        """One direction of the naming game: `speaker` encodes its own image and emits a message;
        `listener` encodes its own image, decodes both its own message and the speaker's message,
        and runs an MH accept/reject test per sample to decide which one to train on this step.
        """
        # Speaker's message is produced under no_grad(): the speaker's encoder/langCoder
        # are only updated when it is itself the listener in `communicate_2to1`, not here.
        with torch.no_grad():
            z_sp = speaker_encoder(x_speaker)
            probs_sp, onehot_sp, _, m_sp = speaker_langCoder.encoder(z_sp, tau=self.tau)
        tokens_sp = probs_sp if (self.training and self.use_soft_decode) else onehot_sp

        z_li = listener_encoder(x_listener)
        probs_li, onehot_li, _, m_li = listener_langCoder.encoder(z_li, tau=self.tau)
        tokens_li = probs_li if (self.training and self.use_soft_decode) else onehot_li

        # Rejection: listener decodes its own message.
        p_li = listener_langCoder.decoder(tokens_li, m_li)
        p_li_z, p_li_mu, p_li_logvar = listener_langCoder_dist(p_li)
        rec_li = listener_decoder(p_li_z)

        # Acceptance: listener decodes the speaker's message instead, using
        # its own memory (m_li) as cross-attention context (tokens_sp.detach() since the
        # speaker's message generation isn't optimized from the listener's loss).
        p_recv = listener_langCoder.decoder(tokens_sp.detach(), m_li)
        p_recv_z, p_recv_mu, p_recv_logvar = listener_langCoder_dist(p_recv)
        rec_recv = listener_decoder(p_recv_z)

        # Metropolis-Hastings rate: accept the speaker's message for a given sample with
        # probability min(1, p(recv)/p(own)) under the listener's own Gaussian beliefs.
        MH_rate = compute_2Gaussian_ratio(p_li_z, p_li_mu, p_li_logvar, p_recv_z, p_recv_mu, p_recv_logvar)
        judge_r = torch.minimum(torch.tensor(1.0).to(MH_rate.device), MH_rate)
        rand_u = torch.tensor(np.random.rand(MH_rate.size(0)), dtype=torch.float32).to(MH_rate.device)

        # Create masks based on the acceptance criterion
        accept_mask = judge_r >= rand_u
        accept_count = torch.sum(accept_mask).item()

        # Accepted samples are trained to better decode the speaker's message;
        # Rejected samples reinforce the listener's own current message
        if accept_mask.all():  # All are accepted
            loss_accept = self.elbo(x_listener, z_li, tokens_li, tokens_sp, p_recv_z, rec_recv)
            loss_reject = 0
        elif (~accept_mask).all():  # All samples are rejected
            loss_reject = self.elbo(x_listener, z_li, tokens_li, None, p_li_z, rec_li)
            loss_accept = 0
        else:
            loss_accept = self.elbo(x_listener[accept_mask], z_li[accept_mask],
                                    tokens_li[accept_mask], tokens_sp[accept_mask],
                                    p_recv_z[accept_mask], rec_recv[accept_mask])
            loss_reject = self.elbo(x_listener[~accept_mask], z_li[~accept_mask],
                                    tokens_li[~accept_mask], None,
                                    p_li_z[~accept_mask], rec_li[~accept_mask])

        loss = loss_accept + loss_reject
        return loss, accept_count

    def elbo(self, x, z, w, w_received, p, rec_x, beta_w=3.0, type='ce'):
        """Training objective for one branch (accepted or rejected) of the MH step:
        image reconstruction (loss_x)
        latent reconstruction through the langCoder (loss_z)
        message-alignment term (loss_w).

        loss_w depends on whether a message was actually received this step:
        - `w_received`: pull the listener's own message `w` towards the (detached) received message on accepted samples.
        - otherwise (rejected samples, no message received): KL(w || Uniform) to keep the
            listener's own message distribution close to uniform usage of the dictionary.
        - type='vicreg': VICReg-style variance/covariance regularizer on `w` instead.
        """
        loss_x = self.compute_recontruct_loss(x, rec_x)
        loss_z = self.compute_recontruct_loss(z, p)

        if w_received is not None and type == 'ce':
            loss_w = ce_loss(w, w_received.detach())
        elif type == 'vicreg':
            loss_w = vicreg_loss(w)
        else:
            loss_w = self.compute_KL_w(w)

        return loss_x + loss_z + beta_w * loss_w

    @staticmethod
    def compute_recontruct_loss(inputs, recon, loss='mse'):
        if loss == 'mse':
            recon_loss = F.mse_loss(recon, inputs, reduction='sum') / inputs.size(0)
        else:
            recon_loss = F.binary_cross_entropy_with_logits(recon, inputs, reduction='sum') / inputs.size(0)
        return recon_loss

    @staticmethod
    def compute_KL_w(w, eps=1e-8):
        """
        KL(p_bar || Uniform) = sum p_bar * log(p_bar / (1/V)) = sum p_bar * log(p_bar * V)
        where p_bar is the dictionary usage averaged over the batch and message positions ([B, L, V] -> [V]).
        Encourages the language to spread usage across the whole dictionary rather than collapsing onto a few symbols.
        """
        V = w.size(-1)
        w_clamped = torch.clamp(w, eps, 1.0)  # [B, L, V]
        p_bar = w_clamped.mean(dim=(0, 1))  # [V]
        loss = torch.sum(p_bar * (torch.log(p_bar + eps) + math.log(V)))
        return loss

    def anneal_temperature(self): # Exponential anneal: tau = max(min_tau, init_tau * exp(-anneal_rate * step))
        init_tau, min_tau, rate = INIT_TAU, MIN_TAU, ANNEAL_RATE
        step = int(self.global_step.item())
        value = max(min_tau, init_tau * math.exp(-rate * step))
        self.tau.fill_(value)


def multivariate_gaussian_logpdf(x, mu, logvar):
    """Log-density of a diagonal-covariance Gaussian N(x; mu, diag(exp(logvar))), summed over the feature dimension.
    Used to turn each langCoder decode into a likelihood the MH test can compare.
    """
    pi = torch.tensor(3.14159265358979323846)
    logvar_clamped = torch.clamp(logvar, min=-10, max=10)  # Preventing logvar from causing division by near-zero
    variance = torch.exp(logvar_clamped)
    log_coefficient = -0.5 * (logvar_clamped + torch.log(2.0 * pi))
    exponential_term = - (x - mu) ** 2 / (2 * variance)
    joint_logprob = torch.sum(log_coefficient + exponential_term, dim=1)
    return joint_logprob


def compute_2Gaussian_ratio(
        recon_Li, mean_Li, logvar_Li,
        recon_Sp, mean_Sp, logvar_Sp,
        threshold: float = 10.0
):
    """Per-sample Metropolis-Hastings acceptance ratio
    R = p(recon_Sp | listener's belief) / p(recon_Li | listener's belief), computed in log-space for stability.

    It compares how likely the reconstruction obtained by decoding the speaker's message (recon_Sp)
    is versus the reconstruction from decoding its own message (recon_Li).
    R > 1 means the speaker's message explains the listener's latent at least as well as its own message did;
    R < exp(-threshold) is treated as effectively 0 to avoid numerical blow-up from `exp` on negative log-ratios.
    """
    term_recon_Li = multivariate_gaussian_logpdf(recon_Li, mean_Li, logvar_Li)
    term_recon_Sp = multivariate_gaussian_logpdf(recon_Sp, mean_Sp, logvar_Sp)
    log_R = term_recon_Sp - term_recon_Li  # [B]

    reject_mask = log_R < -threshold
    accept_mask = log_R > 0.0
    mid_mask = ~(reject_mask | accept_mask)   # -threshold <= log_R <= 0
    R = torch.zeros_like(log_R)
    R[accept_mask] = 1.0
    R[mid_mask] = torch.exp(log_R[mid_mask])
    return R


def train(model, dataloader, learning_rate, device,
          epochs=100, save_interval=1, save_prefix='MHNG_'):
    """Train an MHNG model for `epochs` epochs. Each epoch runs the naming game in both directions:
    agent 1 speaks to agent 2 (`communicate_1to2`), then agent 2 speaks to agent 1 (`communicate_2to1`)
    so both agents get to update their perception/decoder/langCoder as a listener once per epoch.
    Message discreteness is warmed up gradually so the model first learns soft messages
    before being forced through the harder Gumbel/straight-through.
    """
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(device='cuda')
    model.train()
    loss_history_a, loss_history_b  = [], []
    accept_history_a, accept_history_b = [], []

    save_path = f'{save_prefix}_0.pth'
    torch.save(model.state_dict(), save_path)
    print(f'Model saved to {save_path}')
    model_dir = os.path.dirname(os.path.abspath(save_path))

    for epoch in range(epochs):
        """First `ep_warmup` epochs: plain softmax messages, no Gumbel noise / straight-through estimator
        so the langCoders and perception can settle before the discretization is introduced. 
        Then, switch on Gumbel-softmax + STE and start annealing tau
        """
        ep_warmup = 20
        if epoch < ep_warmup:
            model.langCoder1.use_gumbel = False
            model.langCoder1.use_STE = False
            model.langCoder2.use_gumbel = False
            model.langCoder2.use_STE = False
        else:
            model.langCoder1.use_gumbel = True
            model.langCoder1.use_STE = True
            model.langCoder2.use_gumbel = True
            model.langCoder2.use_STE = True
            model.global_step.fill_(float(epoch - ep_warmup))
            model.anneal_temperature()

        start_time = time.perf_counter()
        print(f'====> Epoch [{epoch + 1}/{epochs}]')
        train_loss, a_accept = 0, 0
        for batch_idx, (x1, x2) in enumerate(dataloader):
            x1, x2 = x1.to(device), x2.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda', enabled=True):
                loss, accept = model.communicate_1to2(x1, x2)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            a_accept += accept

        avg_loss = train_loss / len(dataloader)
        loss_history_a.append(avg_loss)
        accept_history_a.append(a_accept)
        print(f'A Accept: {a_accept}, A Loss: {avg_loss:.4f}')

        train_loss, b_accept = 0, 0
        for batch_idx, (x1, x2) in enumerate(dataloader):
            x1, x2 = x1.to(device), x2.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast(device_type='cuda', enabled=True):
                loss, accept = model.communicate_2to1(x1, x2)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item()
            b_accept += accept

        avg_loss = train_loss / len(dataloader)
        loss_history_b.append(avg_loss)
        accept_history_b.append(b_accept)
        print(f'B Accept: {b_accept}, B Loss: {avg_loss:.4f}')

        scheduler.step()
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        temp_tau = model.tau.item()
        print(f'Temperature: {temp_tau:.4f}, Running time: {elapsed_time:.4f} seconds')
        if (epoch + 1) % save_interval == 0:
            save_path = f'{save_prefix}_{epoch + 1}.pth'
            torch.save(model.state_dict(), save_path)
            print(f'Model saved to {save_path}')

    display_2data(loss_history_a, loss_history_b,
                  title='Training Loss', lb='Loss',
                  save_path=os.path.join(model_dir, 'loss.png'))
    display_2data(accept_history_a, accept_history_b,
                  title='Acceptance Counting in MH sampling', lb='Number of Acceptance',
                  save_path=os.path.join(model_dir, 'accept.png'))

    return None

#-------------------------------------

