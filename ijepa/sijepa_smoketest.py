"""Smoke test: verify the spiking encoders are true I-JEPA drop-ins."""
import torch
import torch.nn.functional as F

import src.models.vision_transformer as vit
import src.models.spiking_vision_transformer as svit
from src.helper import init_model

dev = 'cuda'
B, crop, ps = 4, 224, 16


def count(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def fake_masks(n_ctxt=49, n_pred=25, nenc=1, npred=4):
    # index tensors like MBMaskCollator produces: [B, n_keep]
    enc = [torch.randint(0, 196, (B, n_ctxt), device=dev) for _ in range(nenc)]
    pred = [torch.randint(0, 196, (B, n_pred), device=dev) for _ in range(npred)]
    return enc, pred


print("=== ANN reference ===")
ann = vit.vit_small(img_size=[crop], patch_size=ps).to(dev)
print("vit_small params:", f"{count(ann)/1e6:.2f}M  embed={ann.embed_dim} heads={ann.num_heads} "
      f"num_patches={ann.patch_embed.num_patches}")

for name, factory in [("SDT-v1", svit.svit_small_v1), ("SDT-v2", svit.svit_small_v2)]:
    print(f"\n=== {name} ===")
    enc = factory(patch_size=ps, timesteps=4, img_size=[crop]).to(dev)
    print(f"params: {count(enc)/1e6:.2f}M  embed={enc.embed_dim} heads={enc.num_heads} "
          f"num_patches={enc.patch_embed.num_patches} T={enc.T}")

    imgs = torch.randn(B, 3, crop, crop, device=dev)

    # (1) target-encoder path: full sequence, no masks
    h = enc(imgs)
    assert h.shape == (B, 196, 384), h.shape
    print(f"target fwd  -> {tuple(h.shape)}  (mean={h.mean().item():.3f} std={h.std().item():.3f})")

    # (2) context-encoder path: masked subset
    masks_enc, masks_pred = fake_masks()
    z = enc(imgs, masks_enc)
    assert z.shape == (B * 1, 49, 384), z.shape
    print(f"context fwd -> {tuple(z.shape)}")

    # (3) backward flows to encoder params
    loss = F.smooth_l1_loss(z, torch.randn_like(z))
    loss.backward()
    gnorm = sum(p.grad.abs().sum().item() for p in enc.parameters() if p.grad is not None)
    n_with_grad = sum(1 for p in enc.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
    print(f"backward OK  loss={loss.item():.4f}  grad_norm_sum={gnorm:.1f}  params_with_grad={n_with_grad}")
    assert gnorm > 0, "no gradient reached encoder!"

    # (4) determinism across forwards (reset_net working): same input -> same output
    enc.eval()
    with torch.no_grad():
        a = enc(imgs); b = enc(imgs)
    print(f"reset_net deterministic across forwards: max|a-b|={ (a-b).abs().max().item():.2e}")
    assert torch.allclose(a, b, atol=1e-4), "neuron state leaked across forwards!"

    # (5) full I-JEPA model builds an identical predictor on top
    del enc
    torch.cuda.empty_cache()

print("\n=== predictor built on spiking encoder (via helper.init_model shim) ===")
# init_model looks up vit.__dict__[model_name]; expose our factory there so the
# stock predictor-construction path runs unchanged.
vit.svit_small_v1 = svit.svit_small_v1
e, p = init_model(device=dev, patch_size=ps, crop_size=crop,
                  pred_depth=12, pred_emb_dim=384, model_name='svit_small_v1')
print(f"encoder params={count(e)/1e6:.2f}M  predictor params={count(p)/1e6:.2f}M")
print("ALL SMOKE TESTS PASSED")
