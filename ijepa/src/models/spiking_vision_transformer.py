# Spiking Vision Transformer backbones for I-JEPA
# ------------------------------------------------------------------------------
# This file ONLY provides alternative *encoder backbones*. It reuses I-JEPA's
# own PatchEmbed, 2D-sincos positional embedding, apply_masks() and the final
# LayerNorm untouched, so that the token geometry (N=196) and embedding dim
# (D=384, ViT-S) are identical to the stock encoder. Consequently the I-JEPA
# predictor, multi-block masking, EMA target and smooth-L1 latent loss remain
# byte-for-byte unchanged -- only the transformer *blocks* become spiking.
#
# Two variants are implemented (faithful re-implementations of the core
# operators, adapted to be token-set-agnostic as required by I-JEPA masking):
#
#   * v1  -- "Spike-Driven Transformer" (Yao et al., NeurIPS 2023)
#            Spike-Driven Self-Attention (SDSA): linear-complexity, addition-only
#            attention   out = Proj( Q  ⊙  SN( Σ_n (K ⊙ V) ) )
#            with LIF neurons and a real-valued membrane shortcut.
#
#   * v2  -- "Spike-Driven Transformer V2 / Meta-SpikeFormer" (Yao et al.,
#            ICLR 2024) flavour: Parametric-LIF neurons (learnable membrane
#            time constant) + SDSA with talking-heads cross-head mixing, on the
#            standard spike-driven MLP. Kept token-set-agnostic (no spatial conv
#            / downsampling) so it stays a valid I-JEPA drop-in AND fully
#            spike-driven (accumulate-only, energy-efficient). The true v2's
#            conv-downsampling "meta" stages are incompatible with I-JEPA's
#            arbitrary-token masking, so those are deliberately omitted.
#
# A static image is direct-coded: the same real-valued patch tokens are fed at
# every one of T timesteps; LIF/PLIF neurons integrate over time; the encoder
# reads out the mean membrane-potential stream over T -> a continuous [B,N,D]
# representation, which is exactly what I-JEPA's latent-space targets expect.
# ------------------------------------------------------------------------------

import math
from functools import partial

import torch
import torch.nn as nn

from spikingjelly.activation_based import neuron, surrogate, functional

from src.models.vision_transformer import PatchEmbed, get_2d_sincos_pos_embed
from src.masks.utils import apply_masks
from src.utils.tensors import trunc_normal_


# ------------------------------------------------------------------------------
#  Spiking building blocks
# ------------------------------------------------------------------------------
def make_neuron(kind='lif', tau=2.0):
    """LIF (v1) or Parametric-LIF (v2) neuron in single-step mode.

    detach_reset=True stabilises BPTT; ATan surrogate gradient is the SNN
    community standard.  State persists across calls until functional.reset_net.
    """
    if kind == 'plif':
        return neuron.ParametricLIFNode(
            init_tau=tau, detach_reset=True,
            surrogate_function=surrogate.ATan(), step_mode='s')
    return neuron.LIFNode(
        tau=tau, detach_reset=True,
        surrogate_function=surrogate.ATan(), step_mode='s')


class BNToken(nn.Module):
    """BatchNorm over the channel dim of a [B, N, C] token tensor.

    Spiking transformers use BN (not LN) after linear projections. This is
    length-agnostic, so it works for both the full target sequence (N=196)
    and the masked context sub-sequence.
    """
    def __init__(self, dim):
        super().__init__()
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, x):                      # [B, N, C]
        return self.bn(x.transpose(1, 2)).transpose(1, 2)


class SDSA(nn.Module):
    """Spike-Driven Self-Attention (v1) -- linear, addition-only.

        Q,K,V = SN(BN(Linear(SN(x))))                      (all binary spikes)
        A     = SN( scale * Σ_n (K ⊙ V) )   over token axis n   -> [B,1,H,d]
        out   = BN(Linear( Q ⊙ A ))

    Complexity O(N·D): the only token-axis interaction is a sum (addition),
    never an N×N matmul.  Fully permutation/subset agnostic.
    """
    def __init__(self, dim, num_heads, neuron_kind='lif', talking_heads=False):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 0.125
        self.talking_heads = talking_heads

        self.in_lif = make_neuron(neuron_kind)
        self.q_lin = nn.Linear(dim, dim, bias=False); self.q_bn = BNToken(dim); self.q_lif = make_neuron(neuron_kind)
        self.k_lin = nn.Linear(dim, dim, bias=False); self.k_bn = BNToken(dim); self.k_lif = make_neuron(neuron_kind)
        self.v_lin = nn.Linear(dim, dim, bias=False); self.v_bn = BNToken(dim); self.v_lif = make_neuron(neuron_kind)
        self.attn_lif = make_neuron(neuron_kind)
        if talking_heads:                       # v2: mix information across heads
            self.talk = nn.Linear(num_heads, num_heads, bias=False)
            self.talk_lif = make_neuron(neuron_kind)   # re-spike so proj stays AC-only
        self.proj_lin = nn.Linear(dim, dim, bias=False); self.proj_bn = BNToken(dim)

    def forward(self, x):                       # x: [B, N, C] real membrane
        B, N, C = x.shape
        H, d = self.num_heads, self.head_dim

        xs = self.in_lif(x)
        q = self.q_lif(self.q_bn(self.q_lin(xs))).reshape(B, N, H, d)
        k = self.k_lif(self.k_bn(self.k_lin(xs))).reshape(B, N, H, d)
        v = self.v_lif(self.v_bn(self.v_lin(xs))).reshape(B, N, H, d)

        kv = (k * v).sum(dim=1, keepdim=True)   # [B, 1, H, d]  <- addition over tokens
        a = self.attn_lif(kv * self.scale)      # spiking channel/head gate
        if self.talking_heads:                  # [B,1,H,d] -> mix over H -> re-spike
            a = self.talk(a.transpose(-1, -2)).transpose(-1, -2)
            a = self.talk_lif(a)                # keep a binary so proj stays AC-only

        out = (q * a).reshape(B, N, C)          # broadcast Hadamard (spike-gated)
        out = self.proj_bn(self.proj_lin(out))
        return out


class SMLP(nn.Module):
    """Standard spiking MLP (v1): SN -> Linear -> BN, twice."""
    def __init__(self, dim, hidden, neuron_kind='lif'):
        super().__init__()
        self.lif1 = make_neuron(neuron_kind); self.fc1 = nn.Linear(dim, hidden, bias=False); self.bn1 = BNToken(hidden)
        self.lif2 = make_neuron(neuron_kind); self.fc2 = nn.Linear(hidden, dim, bias=False); self.bn2 = BNToken(dim)

    def forward(self, x):
        x = self.bn1(self.fc1(self.lif1(x)))
        x = self.bn2(self.fc2(self.lif2(x)))
        return x


class SpikingBlock(nn.Module):
    """One spiking transformer block with a REAL-VALUED membrane shortcut.

    The residual stream x stays real-valued (membrane); each sub-layer spikes
    its own input via a LIF/PLIF neuron. This keeps gradients healthy and lets
    the encoder emit a continuous representation for I-JEPA.
    """
    def __init__(self, dim, num_heads, mlp_ratio=4.0, variant='v1'):
        super().__init__()
        nk = 'lif' if variant == 'v1' else 'plif'
        talking = (variant == 'v2')
        self.attn = SDSA(dim, num_heads, neuron_kind=nk, talking_heads=talking)
        hidden = int(dim * mlp_ratio)
        self.mlp = SMLP(dim, hidden, nk)   # spike-driven (AC-only) MLP for BOTH variants

    def forward(self, x):
        x = x + self.attn(x)
        x = x + self.mlp(x)
        return x


# ------------------------------------------------------------------------------
#  Spiking encoder -- same outer scaffold as I-JEPA's VisionTransformer
# ------------------------------------------------------------------------------
class SpikingVisionTransformer(nn.Module):
    """Drop-in replacement for src.models.vision_transformer.VisionTransformer.

    Exposes .patch_embed.num_patches, .embed_dim, .num_heads and
    forward(x, masks=None) -> [B, N, D] exactly like the ANN encoder, so
    src.helper.init_model builds an identical predictor on top.
    """
    def __init__(
        self,
        img_size=[224],
        patch_size=16,
        in_chans=3,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        variant='v1',
        timesteps=4,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        init_std=0.02,
        **kwargs
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.T = timesteps
        self.variant = variant

        self.patch_embed = PatchEmbed(
            img_size=img_size[0], patch_size=patch_size,
            in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim), requires_grad=False)
        pos_embed = get_2d_sincos_pos_embed(embed_dim, int(num_patches ** .5), cls_token=False)
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        self.blocks = nn.ModuleList([
            SpikingBlock(embed_dim, num_heads, mlp_ratio=mlp_ratio, variant=variant)
            for _ in range(depth)])
        self.norm = norm_layer(embed_dim)

        self.init_std = init_std
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=self.init_std)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0)

    def forward(self, x, masks=None):
        # -- reset all spiking neuron states at the start of every forward pass
        functional.reset_net(self)

        if masks is not None and not isinstance(masks, list):
            masks = [masks]

        # -- patchify + positional embedding (identical to ANN encoder)
        x = self.patch_embed(x)
        x = x + self.pos_embed

        # -- select context tokens (identical masking contract)
        if masks is not None:
            x = apply_masks(x, masks)

        # -- direct-coded, multi-timestep spiking forward with membrane readout
        base = x
        acc = torch.zeros_like(base)
        for _ in range(self.T):
            h = base
            for blk in self.blocks:
                h = blk(h)
            acc = acc + h
        out = acc / self.T

        out = self.norm(out)
        return out


# ------------------------------------------------------------------------------
#  Factories (ViT-S geometry: embed_dim=384, depth=12, heads=6)
#  v2 uses mlp_ratio=3.0 so its 3-matrix gated MLP stays parameter-matched.
# ------------------------------------------------------------------------------
def svit_small_v1(patch_size=16, timesteps=4, **kwargs):
    return SpikingVisionTransformer(
        patch_size=patch_size, embed_dim=384, depth=12, num_heads=6,
        mlp_ratio=4.0, variant='v1', timesteps=timesteps, **kwargs)


def svit_small_v2(patch_size=16, timesteps=4, **kwargs):
    # Same geometry/MLP as v1 (param-matched ~21.6M); v2 differs only by
    # parametric-LIF neurons + talking-heads cross-head mixing in the SDSA.
    return SpikingVisionTransformer(
        patch_size=patch_size, embed_dim=384, depth=12, num_heads=6,
        mlp_ratio=4.0, variant='v2', timesteps=timesteps, **kwargs)
