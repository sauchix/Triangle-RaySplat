"""
Diagnostic: does γ affect the rendered image when the geometry comes
from the encoder (not hand-crafted)?
 
If γ=2 and γ=20 produce identical images on the encoder's geometry, then
the geometry is degenerate in a way that doesn't exercise the window
function's γ dependence. If they differ, γ is wired correctly.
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
from triangle_raysplat import raysplat_triangles
 
 
def make_encoder_cfg():
    return EncoderTriangleRaySplatCfg(
        name="triangleraysplat",
        d_feature=128, num_depth_candidates=128, num_surfaces=1,
        visualizer=EncoderVisualizerDepthSplatCfg(num_samples=8, min_resolution=256, export_ply=False),
        triangle_adapter=TriangleAdapterCfg(sh_degree=4, gamma_min=1.0, gamma_max=20.0),
        unimatch_weights_path=None, downscale_factor=4, shim_patch_size=4,
        multiview_trans_attn_split=2, costvolume_unet_feat_dim=128,
        costvolume_unet_channel_mult=[1, 1, 1], costvolume_unet_attn_res=[],
        depth_unet_feat_dim=64, depth_unet_attn_res=[], depth_unet_channel_mult=[1, 1, 1],
        num_scales=1, upsample_factor=4, lowest_feature_resolution=4,
        depth_unet_channels=64, grid_sample_disable_cudnn=False,
        init_sh_input_img=True, feature_upsampler_channels=64,
        triangle_regressor_channels=64,
        supervise_intermediate_depth=False, return_depth=False,
        train_depth_only=False, monodepth_vit_type="vits", local_mv_match=2,
        init_gamma_moderate=True,
    )
 
 
class FakeDatasetCfg:
    background_color = [0.0, 0.0, 0.0]
 
 
def main():
    device = torch.device("cuda")
    torch.manual_seed(0)
    H, W = 64, 64
    B, V = 1, 2
 
    encoder = EncoderTriangleRaySplat(make_encoder_cfg()).to(device)
    encoder.eval()
 
    image = torch.rand(B, V, 3, H, W, device=device)
    extrinsics = torch.eye(4, device=device).expand(B, V, 4, 4).clone()
    extrinsics[:, 1, 0, 3] = 0.1
    intrinsics = torch.tensor([[0.5, 0.0, 0.5], [0.0, 0.5, 0.5], [0.0, 0.0, 1.0]],
                              device=device).expand(B, V, 3, 3).contiguous()
    near = torch.full((B, V), 0.5, device=device)
    far  = torch.full((B, V), 100.0, device=device)
    context = {"image": image, "extrinsics": extrinsics, "intrinsics": intrinsics,
               "near": near, "far": far}
 
    with torch.no_grad():
        triangles = encoder(context, global_step=0)
 
    # Detach everything
    verts_b = triangles.vertices[0].contiguous()
    harms_b = triangles.harmonics[0].contiguous()
    opac_b  = triangles.opacities[0].contiguous()
    faces_i32 = triangles.faces.to(torch.int32)
 
    # Build pixel intrinsics
    intr_pix = intrinsics.clone()
    intr_pix[..., 0, 0] *= W; intr_pix[..., 1, 1] *= H
    intr_pix[..., 0, 2] *= W; intr_pix[..., 1, 2] *= H
    ext_c2w = extrinsics[0, 0]
    ext_w2c = torch.inverse(ext_c2w)
    intr = intr_pix[0, 0]
 
    bg = torch.zeros(3, device=device)
 
    # ---- Render with γ = 2 everywhere
    gam_low = torch.full_like(opac_b, 2.0)
    color_low, _ = raysplat_triangles(
        verts_b, faces_i32, harms_b, opac_b, gam_low,
        ext_w2c.contiguous(), ext_c2w.contiguous(), intr.contiguous(),
        bg, H, W,
    )
 
    # ---- Render with γ = 20 everywhere
    gam_high = torch.full_like(opac_b, 20.0)
    color_high, _ = raysplat_triangles(
        verts_b, faces_i32, harms_b, opac_b, gam_high,
        ext_w2c.contiguous(), ext_c2w.contiguous(), intr.contiguous(),
        bg, H, W,
    )
 
    diff = (color_low - color_high).abs()
    print(f"γ=2  image min/max:  {color_low.min().item():.4f} / {color_low.max().item():.4f}")
    print(f"γ=20 image min/max:  {color_high.min().item():.4f} / {color_high.max().item():.4f}")
    print(f"diff max:  {diff.max().item():.6e}")
    print(f"diff mean: {diff.mean().item():.6e}")
    print(f"diff num pixels >1e-4: {(diff > 1e-4).sum().item()} / {diff.numel()}")
 
    if diff.max().item() < 1e-5:
        print("\nFAIL: γ has NO effect on encoder-geometry rendering")
        print("  This means either:")
        print("  - the encoder geometry is hitting a pathological case in the kernel")
        print("  - the kernel is reading γ from the wrong location")
    else:
        print("\nPASS: γ does affect rendering on encoder geometry")
        print("  The original integration test's near-zero γ-grad must")
        print("  be from gradient cancellation / mean-reduction, not from")
        print("  γ being disconnected.")
 
    # ---- Diagnostic: how many triangles actually contributed?
    # We can infer this from radii being nonzero
    _, radii = raysplat_triangles(
        verts_b, faces_i32, harms_b, opac_b, gam_low,
        ext_w2c.contiguous(), ext_c2w.contiguous(), intr.contiguous(),
        bg, H, W,
    )
    nonzero_radii = (radii > 0).sum().item()
    print(f"\ntriangles with nonzero radius: {nonzero_radii} / {radii.numel()}")
    print(f"radii max: {radii.max().item()}, min nonzero: {radii[radii > 0].min().item() if nonzero_radii > 0 else 'N/A'}")
 
 
if __name__ == "__main__":
    main()