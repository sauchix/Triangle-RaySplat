"""
Integration test: encoder -> TriangleAdapter -> DecoderTriangleCUDA -> CUDA rasterizer.
 
Loads the encoder and decoder, fabricates a tiny batch, runs forward and
backward, and checks that every parameter with requires_grad=True receives
a nonzero gradient. Special attention to the γ output channel of the
triangle_head, which is the new wiring most likely to be silently broken.
 
Run from the project root:
    python test_integration.py
"""
 
import torch
 
from src.model.encoder.encoder_triangleraysplat import (
    EncoderTriangleRaySplat, EncoderTriangleRaySplatCfg,
)
from src.model.encoder.common.gaussian_adapter import TriangleAdapterCfg
from src.model.encoder.visualization.encoder_visualizer_depthsplat_cfg import (
    EncoderVisualizerDepthSplatCfg,
)
from src.model.decoder.decoder_triangle_cuda import (
    DecoderTriangleCUDA, DecoderTriangleCUDACfg,
)
 
 
# ============================================================
# Build a minimal encoder config
# ============================================================
# Mirror the values your re10k experiment uses; if anything here is
# wrong for your setup, the encoder forward will fail fast.
def make_encoder_cfg() -> EncoderTriangleRaySplatCfg:
    return EncoderTriangleRaySplatCfg(
        name="triangleraysplat",
        d_feature=128,
        num_depth_candidates=128,
        num_surfaces=1,
        visualizer=EncoderVisualizerDepthSplatCfg(
            num_samples=8,
            min_resolution=256,
            export_ply=False,
        ),
        triangle_adapter=TriangleAdapterCfg(
            sh_degree=4,
            gamma_min=1.0,
            gamma_max=20.0,
        ),
        unimatch_weights_path=None,            # skip pretrained for test
        downscale_factor=4,
        shim_patch_size=4,
        multiview_trans_attn_split=2,
        costvolume_unet_feat_dim=128,
        costvolume_unet_channel_mult=[1, 1, 1],
        costvolume_unet_attn_res=[],
        depth_unet_feat_dim=64,
        depth_unet_attn_res=[],
        depth_unet_channel_mult=[1, 1, 1],
        num_scales=1,
        upsample_factor=4,
        lowest_feature_resolution=4,
        depth_unet_channels=64,
        grid_sample_disable_cudnn=False,
        init_sh_input_img=True,
        feature_upsampler_channels=64,
        triangle_regressor_channels=64,
        supervise_intermediate_depth=False,
        return_depth=False,
        train_depth_only=False,
        monodepth_vit_type="vits",
        local_mv_match=2,
        init_gamma_moderate=False,
    )
 
 
# ============================================================
# Minimal dataset config stub (DecoderTriangleCUDA reads bg_color)
# ============================================================
class FakeDatasetCfg:
    background_color = [0.0, 0.0, 0.0]
 
 
def main():
    device = torch.device("cuda")
    torch.manual_seed(0)
 
    H, W = 64, 64       # small for fast test
    B, V = 1, 2         # one batch element, two input views
 
    # ---- Build models
    print("Building encoder...")
    encoder = EncoderTriangleRaySplat(make_encoder_cfg()).to(device)
    encoder.train()
    GAMMA_CH = 1
    with torch.no_grad():
        encoder.triangle_head[-1].weight[GAMMA_CH:GAMMA_CH+1].zero_()
        encoder.triangle_head[-1].bias[GAMMA_CH].fill_(-2.94)
 
    print("Building decoder...")
    decoder = DecoderTriangleCUDA(
        DecoderTriangleCUDACfg(name="triangle_cuda"),
        FakeDatasetCfg(),
    ).to(device)
 
    # ---- Fabricate a tiny batch
    # Images: random in [0, 1]
    image = torch.rand(B, V, 3, H, W, device=device)
 
    # Identity-ish extrinsics (slightly offset so two views differ)
    extrinsics = torch.eye(4, device=device).expand(B, V, 4, 4).clone()
    extrinsics[:, 1, 0, 3] = 0.1     # offset second view in X
 
    # Normalised intrinsics (DepthSplat convention: fx/W, cx/W, fy/H, cy/H)
    intrinsics = torch.tensor(
        [[0.5, 0.0, 0.5],
         [0.0, 0.5, 0.5],
         [0.0, 0.0, 1.0]],
        device=device,
    ).expand(B, V, 3, 3).contiguous()
 
    near = torch.full((B, V), 0.5, device=device)
    far  = torch.full((B, V), 100.0, device=device)
 
    context = {
        "image": image,
        "extrinsics": extrinsics,
        "intrinsics": intrinsics,
        "near": near,
        "far": far,
    }
 
    # ---- Forward through encoder
    print("\nRunning encoder forward...")
    triangles = encoder(context, global_step=0)
    print(f"  vertices: {triangles.vertices.shape} {triangles.vertices.dtype}")
    print(f"  faces:    {triangles.faces.shape} {triangles.faces.dtype}")
    print(f"  opacity:  {triangles.opacities.shape} (range: "
          f"{triangles.opacities.min().item():.3f} - {triangles.opacities.max().item():.3f})")
    print(f"  gammas:   {triangles.gammas.shape} (range: "
          f"{triangles.gammas.min().item():.3f} - {triangles.gammas.max().item():.3f})")
    print(f"  harmonics:{triangles.harmonics.shape}")
 
    # ---- Forward through decoder (CUDA rasterizer)
    print("\nRunning decoder forward (CUDA rasterizer)...")
    out = decoder(triangles, extrinsics, intrinsics, near, far, (H, W))
    color = out.color
    print(f"  color:    {color.shape} (range: "
          f"{color.min().item():.4f} - {color.max().item():.4f})")
    assert color.requires_grad, "Output color is not on the autograd graph!"
 
    # ---- Backward
    print("\nRunning backward...")
    target = torch.rand_like(color)
    loss = (color - target).abs().mean()
    print(f"  loss: {loss.item():.4f}")
    loss.backward()
 
    # ---- Check gradients on every encoder parameter
    print("\nChecking gradients on encoder parameters...")
    zero_grad_params = []
    nonzero_grad_params = []
    for name, p in encoder.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            zero_grad_params.append((name, "grad is None"))
        elif p.grad.abs().sum().item() == 0.0:
            zero_grad_params.append((name, "grad is all zero"))
        else:
            nonzero_grad_params.append((name, p.grad.norm().item()))
 
    print(f"  parameters with nonzero grad: {len(nonzero_grad_params)}")
    print(f"  parameters with zero grad:    {len(zero_grad_params)}")
 
    # ---- Special check: γ output channel of triangle_head
    # The last conv of triangle_head outputs num_triangle_parameters channels.
    # Channel 1 is γ. If THIS channel's grad is zero, something is broken
    # in the γ wiring even if other parameters are fine.
    last_conv_w = encoder.triangle_head[-1].weight   # [out_ch, in_ch, 3, 3]
    last_conv_b = encoder.triangle_head[-1].bias     # [out_ch]
    GAMMA_CH = 1
    gamma_w_grad_norm = last_conv_w.grad[GAMMA_CH:GAMMA_CH+1].norm().item() if last_conv_w.grad is not None else 0.0
    gamma_b_grad_norm = last_conv_b.grad[GAMMA_CH:GAMMA_CH+1].norm().item() if last_conv_b.grad is not None else 0.0
    print(f"\n  γ-channel weight grad norm: {gamma_w_grad_norm:.6f}")
    print(f"  γ-channel bias   grad norm: {gamma_b_grad_norm:.6f}")
 
    # ---- Verdict
    print("\n" + "=" * 60)
    if zero_grad_params:
        print("FAIL: some parameters did not receive gradient:")
        for name, why in zero_grad_params[:10]:
            print(f"  - {name}: {why}")
        if len(zero_grad_params) > 10:
            print(f"  ... and {len(zero_grad_params) - 10} more")
    elif gamma_w_grad_norm == 0.0 and gamma_b_grad_norm == 0.0:
        print("FAIL: γ-channel of triangle_head got zero gradient.")
        print("  The γ wiring (encoder → adapter → decoder → CUDA) is broken.")
    else:
        print("PASS: every encoder parameter got nonzero gradient.")
        print("  The γ wiring is intact.")
    print("=" * 60)
    
    print("\nGradient magnitude statistics:")
    all_norms = [(name, p.grad.norm().item()) for name, p in encoder.named_parameters()
                if p.grad is not None and p.grad.abs().sum() > 0]
    all_norms.sort(key=lambda x: -x[1])
    print("  Top 5 by grad norm:")
    for name, n in all_norms[:5]:
        print(f"    {n:.6e}  {name}")
    print("  Bottom 5 by grad norm:")
    for name, n in all_norms[-5:]:
        print(f"    {n:.6e}  {name}")

    # Now check γ-channel against this distribution
    print(f"\n  γ-channel weight: {gamma_w_grad_norm:.6e}")
    print(f"  γ-channel bias:   {gamma_b_grad_norm:.6e}")
    print(f"  median grad norm: {sorted([n for _, n in all_norms])[len(all_norms)//2]:.6e}")

 
if __name__ == "__main__":
    main()
 