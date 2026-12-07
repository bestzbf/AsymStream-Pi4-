"""Tier 2 Cross-Chunk Parallel-Scan Dual-State SSM + 3D N2N Spatial Coupler + Z-Buffer Refiner."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import SSMRefinerConfig

try:
    from mamba_ssm import Mamba as _OfficialMamba  # type: ignore
except Exception:
    _OfficialMamba = None


def parallel_associative_scan(
    decay: torch.Tensor,
    drive: torch.Tensor,
    init_state: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Division-free Kogge-Stone O(log T) parallel associative scan for h_t = decay_t * h_{t-1} + drive_t.

    Out-of-place across log2(T) levels so PyTorch autograd computes exact gradients without
    in-place version conflicts or TapNext-style division-by-small-weight instability.

    Args:
        decay: [B, T, D] multiplicative transition coefficients a_t.
        drive: [B, T, D] additive input drive b_t.
        init_state: Optional [B, D] initial h_{-1}. Defaults to zeros.
    Returns:
        states: [B, T, D] exact recurrent hidden states h_0 .. h_{T-1}.
    """
    _, t_len, _ = decay.shape
    if t_len == 0:
        return drive
    if t_len == 1:
        if init_state is None:
            return drive
        return decay * init_state.unsqueeze(1) + drive

    a = decay
    b = drive
    step = 1
    while step < t_len:
        a_prev = a[:, :-step]
        b_prev = b[:, :-step]
        a_cur = a[:, step:]
        b_cur = b[:, step:]
        a = torch.cat((a[:, :step], a_cur * a_prev), dim=1)
        b = torch.cat((b[:, :step], a_cur * b_prev + b_cur), dim=1)
        step *= 2

    if init_state is not None:
        return a * init_state.unsqueeze(1) + b
    return b


def compute_zbuffer_depth_diff(
    tracks_2d: torch.Tensor,
    tracks_3d: torch.Tensor,
    camera_poses: torch.Tensor,
    local_points: torch.Tensor,
    metric_scale: float = 1.0,
) -> torch.Tensor:
    """Compute physical 3D Z-buffer residual delta_z = z_cam(p_track) - D_recon(u, v).

    Positive delta_z indicates the predicted 3D point lies behind the reconstructed surface
    along the camera ray (physically occluded by foreground geometry).
    """
    t_len, height, width, _ = local_points.shape
    n_q = tracks_2d.shape[0]
    device = tracks_2d.device

    w2c = torch.linalg.inv(camera_poses.float())
    rot = w2c[:, :3, :3]  # [T, 3, 3]
    trans = w2c[:, :3, 3] * float(metric_scale)  # [T, 3]
    p_cam = torch.einsum("tij,ntj->nti", rot, tracks_3d.float()) + trans[:, None, :].transpose(0, 1)
    z_track = p_cam[..., 2]  # [N_q, T]

    depth_map = (local_points[..., 2] * float(metric_scale)).unsqueeze(1)  # [T, 1, H, W]
    norm_x = (tracks_2d[..., 0].float() + 0.5) * (2.0 / width) - 1.0
    norm_y = (tracks_2d[..., 1].float() + 0.5) * (2.0 / height) - 1.0
    grid = torch.stack((norm_x, norm_y), dim=-1).transpose(0, 1).unsqueeze(2)  # [T, N_q, 1, 2]
    sampled_z = F.grid_sample(
        depth_map,
        grid.clamp(-1.5, 1.5),
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    z_recon = sampled_z[:, 0, :, 0].transpose(0, 1)  # [N_q, T]

    z_diff = torch.where(
        torch.isfinite(z_track) & torch.isfinite(z_recon),
        z_track - z_recon,
        torch.zeros(n_q, t_len, device=device, dtype=torch.float32),
    )
    return z_diff


def compute_propagated_zbuffer_depth_diff(
    tracks_3d: torch.Tensor,
    camera_poses: torch.Tensor,
    local_points: torch.Tensor,
    vis_prior: torch.Tensor,
    mot_conf: torch.Tensor,
    metric_scale: float = 1.0,
    vis_update_thresh: float = 0.65,
    conf_update_thresh: float = 0.50,
    scale_invariant: bool = False,
) -> torch.Tensor:
    """Compute non-self-referential Z-buffer residual by projecting each track's prior 3D candidate.

    Avoids the self-referential collapse where tracks lifted from D_recon(u, v) always yield dz ~= 0
    when snapped onto an occluder. Instead, propagates each point's last reliable world 3D state
    (with damped velocity) forward to frame t, projects into camera t, and compares z_prop - D_recon.
    When `scale_invariant=True`, clamps velocity relative to local camera-ray depth so scaling all
    3D geometry by `c > 0` scales the returned `zdiff` by exact `c` (and `zdiff / z_scale` is strictly invariant).
    """
    t_len, height, width, _ = local_points.shape
    n_q = tracks_3d.shape[0]
    device = tracks_3d.device
    if t_len == 0 or n_q == 0:
        return torch.zeros((n_q, t_len), device=device, dtype=torch.float32)

    t3d = tracks_3d.float()
    vis = torch.nan_to_num(vis_prior.float(), nan=0.0)
    conf = torch.nan_to_num(mot_conf.float(), nan=0.0)
    fin3d = torch.isfinite(t3d).all(dim=-1)
    reliable = fin3d & (vis >= vis_update_thresh) & (conf >= conf_update_thresh)
    cam_centers = camera_poses[:, :3, 3].float() * float(metric_scale)

    # Causal candidate propagation: candidate at frame t depends ONLY on reliable states at <= t-1
    prop_3d = torch.zeros_like(t3d)
    has_prop = torch.zeros((n_q, t_len), device=device, dtype=torch.bool)
    last_p = torch.zeros((n_q, 3), device=device, dtype=torch.float32)
    last_v = torch.zeros((n_q, 3), device=device, dtype=torch.float32)
    last_t = torch.full((n_q,), -1, device=device, dtype=torch.long)

    for t in range(t_len):
        active = last_t >= 0
        if active.any():
            dt = (t - last_t[active]).float().clamp(min=1.0, max=4.0).unsqueeze(-1)
            prop_3d[active, t] = last_p[active] + 0.5 * last_v[active] * dt
            has_prop[active, t] = True

        upd = reliable[:, t]
        if upd.any():
            cur_p = t3d[upd, t]
            had_prev = last_t[upd] >= 0
            new_v = torch.zeros_like(cur_p)
            if had_prev.any():
                dt_u = (t - last_t[upd][had_prev]).float().clamp(min=1.0).unsqueeze(-1)
                raw_v = (cur_p[had_prev] - last_p[upd][had_prev]) / dt_u
                v_norm = raw_v.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                if scale_invariant:
                    dist_cam = (cur_p[had_prev] - cam_centers[t : t + 1]).norm(dim=-1, keepdim=True).clamp(min=1e-4)
                    v_cap = 0.15 * dist_cam
                    raw_v = raw_v * (torch.minimum(v_norm, v_cap) / v_norm)
                else:
                    raw_v = raw_v * (v_norm.clamp(max=0.35) / v_norm)
                new_v[had_prev] = 0.5 * last_v[upd][had_prev] + 0.5 * raw_v
            last_p[upd] = cur_p
            last_v[upd] = new_v
            last_t[upd] = t

    # Estimate shared pinhole (fx, fy, cx, cy) directly from local_points (no GT intrinsics required)
    cx = (width - 1) * 0.5
    cy = (height - 1) * 0.5
    step = max(1, min(height, width) // 16)
    lp_sub = local_points[:: max(1, t_len // 8), ::step, ::step].float()
    ys = torch.arange(0, height, step, device=device, dtype=torch.float32)
    xs = torch.arange(0, width, step, device=device, dtype=torch.float32)
    vv, uu = torch.meshgrid(ys, xs, indexing="ij")
    z_sub = lp_sub[..., 2]
    fin_s = torch.isfinite(lp_sub).all(dim=-1) & (z_sub > (1e-4 if scale_invariant else 0.1))
    f_def = float(max(height, width))
    z_floor = 1e-4 if scale_invariant else 0.1

    fx_val = f_def
    mx = fin_s & ((lp_sub[..., 0] / z_sub.clamp(min=z_floor)).abs() > 0.05) & ((uu[None] - cx).abs() > 2.0)
    if int(mx.sum()) >= 16:
        cfx = (uu[None].expand_as(z_sub)[mx] - cx) / (lp_sub[..., 0][mx] / z_sub[mx])
        cfx = cfx[torch.isfinite(cfx) & (cfx > 0.25 * f_def) & (cfx < 4.0 * f_def)]
        if cfx.numel() >= 16:
            fx_val = float(torch.median(cfx).item())

    fy_val = fx_val
    my = fin_s & ((lp_sub[..., 1] / z_sub.clamp(min=z_floor)).abs() > 0.05) & ((vv[None] - cy).abs() > 2.0)
    if int(my.sum()) >= 16:
        cfy = (vv[None].expand_as(z_sub)[my] - cy) / (lp_sub[..., 1][my] / z_sub[my])
        cfy = cfy[torch.isfinite(cfy) & (cfy > 0.25 * f_def) & (cfy < 4.0 * f_def)]
        if cfy.numel() >= 16:
            fy_val = float(torch.median(cfy).item())

    w2c = torch.linalg.inv(camera_poses.float())
    rot = w2c[:, :3, :3]
    trans = w2c[:, :3, 3] * float(metric_scale)
    p_cam = torch.einsum("tij,ntj->nti", rot, prop_3d) + trans[:, None, :].transpose(0, 1)
    z_prop = p_cam[..., 2]
    z_min_p = 1e-4 if scale_invariant else 0.05
    u_proj = fx_val * (p_cam[..., 0] / z_prop.clamp(min=z_min_p)) + cx
    v_proj = fy_val * (p_cam[..., 1] / z_prop.clamp(min=z_min_p)) + cy
    in_bounds = (
        has_prop
        & torch.isfinite(z_prop)
        & (z_prop > z_min_p)
        & (u_proj >= 0.0)
        & (u_proj <= width - 1.0)
        & (v_proj >= 0.0)
        & (v_proj <= height - 1.0)
    )

    depth_map = (local_points[..., 2].float() * float(metric_scale)).unsqueeze(1)
    norm_x = (u_proj.clamp(0.0, width - 1.0) + 0.5) * (2.0 / width) - 1.0
    norm_y = (v_proj.clamp(0.0, height - 1.0) + 0.5) * (2.0 / height) - 1.0
    grid = torch.stack((norm_x, norm_y), dim=-1).transpose(0, 1).unsqueeze(2)
    sampled_z = F.grid_sample(depth_map, grid, mode="bilinear", padding_mode="border", align_corners=False)
    z_recon = sampled_z[:, 0, :, 0].transpose(0, 1)

    return torch.where(
        in_bounds & torch.isfinite(z_recon) & (z_recon > z_min_p),
        z_prop - z_recon,
        torch.zeros((n_q, t_len), device=device, dtype=torch.float32),
    )


def tracking_visibility_channels(
    t2d: torch.Tensor, t3d: torch.Tensor, mot_conf: torch.Tensor, geo_conf_map: torch.Tensor,
    vis_prior: torch.Tensor, seam_flags: torch.Tensor, refresh_tracks_3d: Optional[torch.Tensor],
    dino_cos_origin: Optional[torch.Tensor], dino_cos_refresh: Optional[torch.Tensor],
) -> tuple[torch.Tensor, ...]:
    """Shared scalar observations and alternate-anchor delta for tracks with sanitized XY and XYZ."""
    n_q, t_len = t3d.shape[:2]
    h, w = geo_conf_map.shape[1:]
    gconf_t = geo_conf_map.unsqueeze(1).float()
    gx = (t2d[..., 0] + 0.5) * (2.0 / w) - 1.0
    gy = (t2d[..., 1] + 0.5) * (2.0 / h) - 1.0
    grid = torch.stack((gx, gy), dim=-1).transpose(0, 1).unsqueeze(2).clamp(-1.5, 1.5)
    gconf_pts = F.grid_sample(gconf_t, grid, align_corners=False)[:, 0, :, 0].transpose(0, 1)

    mc = torch.nan_to_num(mot_conf.float(), nan=0.0)
    vp = torch.nan_to_num(vis_prior.float(), nan=0.0)
    dino_o = torch.nan_to_num(dino_cos_origin.float(), nan=0.0) if dino_cos_origin is not None else vp
    dino_r = torch.nan_to_num(dino_cos_refresh.float(), nan=0.0) if dino_cos_refresh is not None else mc
    seam_exp = seam_flags.float().view(1, t_len, 1).expand(n_q, -1, 1)

    if refresh_tracks_3d is not None:
        r3d = torch.where(torch.isfinite(refresh_tracks_3d), refresh_tracks_3d.float(), t3d)
        anchor_delta = r3d - t3d
    else:
        anchor_delta = torch.zeros_like(t3d)

    return mc, gconf_pts, dino_o, dino_r, seam_exp[..., 0], anchor_delta


def build_tier2_refiner_features(
    tracks_2d: torch.Tensor,
    tracks_3d: torch.Tensor,
    camera_poses: torch.Tensor,
    local_points: torch.Tensor,
    mot_conf: torch.Tensor,
    geo_conf_map: torch.Tensor,
    vis_prior: torch.Tensor,
    seam_flags: torch.Tensor,
    query_frames: Optional[torch.Tensor] = None,
    refresh_tracks_3d: Optional[torch.Tensor] = None,
    dino_cos_origin: Optional[torch.Tensor] = None,
    dino_cos_refresh: Optional[torch.Tensor] = None,
    metric_scale: float = 1.0,
    use_propagated_zbuf: bool = False,
) -> torch.Tensor:
    """Assemble the canonical 12-dim feature sequence [N_q, T, 12] for Tier-2 SSM refinement.

    Layout:
        [rel_xyz (3), zbuf_diff (1), mot_conf (1), geo_conf (1),
         dino_cos_origin (1), dino_cos_refresh (1), seam_flag (1), anchor_delta_xyz (3)]
    """
    n_q, t_len, _ = tracks_3d.shape
    device = tracks_3d.device
    t2d = torch.nan_to_num(tracks_2d.float(), nan=0.0)
    t3d = torch.nan_to_num(tracks_3d.float(), nan=0.0)

    if use_propagated_zbuf:
        zdiff = compute_propagated_zbuffer_depth_diff(
            tracks_3d=tracks_3d,
            camera_poses=camera_poses.float(),
            local_points=local_points.float(),
            vis_prior=vis_prior,
            mot_conf=mot_conf,
            metric_scale=metric_scale,
        )
    else:
        zdiff = compute_zbuffer_depth_diff(
            t2d, t3d, camera_poses.float(), local_points.float(), metric_scale=metric_scale
        )

    if query_frames is not None and len(query_frames) == n_q:
        qf = query_frames.long().clamp(0, t_len - 1)
        origin_xyz = t3d[torch.arange(n_q, device=device), qf].unsqueeze(1)
    else:
        origin_xyz = t3d[:, :1, :]
    rel_xyz = t3d - origin_xyz

    mc, gconf_pts, dino_o, dino_r, seam, anchor_delta = tracking_visibility_channels(
        t2d, t3d, mot_conf, geo_conf_map, vis_prior, seam_flags, refresh_tracks_3d,
        dino_cos_origin, dino_cos_refresh,
    )
    return torch.cat(
        (
            rel_xyz,
            zdiff.unsqueeze(-1),
            mc.unsqueeze(-1),
            gconf_pts.unsqueeze(-1),
            dino_o.unsqueeze(-1),
            dino_r.unsqueeze(-1),
            seam.unsqueeze(-1),
            anchor_delta,
        ),
        dim=-1,
    )


def build_scale_invariant_tier2_features(
    tracks_2d: torch.Tensor,
    tracks_3d: torch.Tensor,
    camera_poses: torch.Tensor,
    local_points: torch.Tensor,
    mot_conf: torch.Tensor,
    geo_conf_map: torch.Tensor,
    vis_prior: torch.Tensor,
    seam_flags: torch.Tensor,
    query_frames: Optional[torch.Tensor] = None,
    refresh_tracks_3d: Optional[torch.Tensor] = None,
    dino_cos_origin: Optional[torch.Tensor] = None,
    dino_cos_refresh: Optional[torch.Tensor] = None,
    metric_scale: float = 1.0,
    use_propagated_zbuf: bool = True,
) -> torch.Tensor:
    """Assemble 100% dimensionless, scale-invariant 16-dim feature tensor [N_q, T, 16] for Tier-2 v2.

    Scaling ALL 3D quantities (tracks_3d, refresh_tracks_3d, camera_poses translation, local_points)
    by ANY positive constant c > 0 leaves ALL 16 feature channels mathematically invariant!

    Layout (16 dims):
        [0..2]   rel_xyz_norm = tanh((t3d - origin_xyz) / (2 * s_track))
        [3]      zbuf_rel     = clamp(zdiff / s_{n,t}, -2.0, 2.0)
        [4]      mot_conf     in [0, 1]
        [5]      geo_conf     in [0, 1]
        [6]      dino_origin  in [0, 1]
        [7]      dino_refresh in [0, 1]
        [8]      seam_flag    in {0, 1}
        [9..11]  anchor_delta_norm = tanh((r3d - t3d) / (0.5 * s_{n,t}))
        [12]     vis_prior    in [0, 1] (calibrated Tier-1 visibility)
        [13..15] vel_xyz_norm = tanh((t3d[t] - t3d[t-1]) / (0.25 * s_{n,t}))
    """
    n_q, t_len, _ = tracks_3d.shape
    device = tracks_3d.device
    t2d = torch.nan_to_num(tracks_2d.float(), nan=0.0)
    t3d = torch.nan_to_num(tracks_3d.float(), nan=0.0)
    poses_f = camera_poses.float()
    cam_centers = poses_f[:, :3, 3] * float(metric_scale)  # [T, 3]

    # Local camera-ray distance s_{n,t} = ||p_{n,t} - c_t|| (strictly proportional to scene scale c!)
    ray_dist = (t3d - cam_centers[None, :, :]).norm(dim=-1)  # [N_q, T]
    valid_d = torch.isfinite(ray_dist) & (ray_dist > 1e-4)
    fallback_s = float(torch.median(ray_dist[valid_d]).item()) if valid_d.any() else 1.0
    fallback_s = max(fallback_s, 1e-3)
    s_nt = torch.where(valid_d, ray_dist, torch.full_like(ray_dist, fallback_s)).clamp(min=1e-4)
    # Per-track median depth scale s_n [N_q, 1, 1]
    s_track = torch.median(s_nt, dim=1, keepdim=True).values.clamp(min=1e-4).unsqueeze(-1)
    s_nt_3 = s_nt.unsqueeze(-1)

    if use_propagated_zbuf:
        zdiff = compute_propagated_zbuffer_depth_diff(
            tracks_3d=tracks_3d,
            camera_poses=poses_f,
            local_points=local_points.float(),
            vis_prior=vis_prior,
            mot_conf=mot_conf,
            metric_scale=metric_scale,
            scale_invariant=True,
        )
    else:
        zdiff = compute_zbuffer_depth_diff(
            t2d, t3d, poses_f, local_points.float(), metric_scale=metric_scale
        )
    zbuf_rel = (zdiff / s_nt).clamp(-2.0, 2.0)

    if query_frames is not None and len(query_frames) == n_q:
        qf = query_frames.long().clamp(0, t_len - 1)
        origin_xyz = t3d[torch.arange(n_q, device=device), qf].unsqueeze(1)
    else:
        origin_xyz = t3d[:, :1, :]
    rel_xyz_norm = torch.tanh((t3d - origin_xyz) / (2.0 * s_track))

    vel = torch.zeros_like(t3d)
    if t_len >= 2:
        vel[:, 1:] = t3d[:, 1:] - t3d[:, :-1]
    vel_xyz_norm = torch.tanh(vel / (0.25 * s_nt_3))

    mc, gconf_pts, dino_o, dino_r, seam, anchor_delta = tracking_visibility_channels(
        t2d, t3d, mot_conf, geo_conf_map, vis_prior, seam_flags, refresh_tracks_3d,
        dino_cos_origin, dino_cos_refresh,
    )
    anchor_delta_norm = torch.tanh(anchor_delta / (0.5 * s_nt_3))
    vp = torch.nan_to_num(vis_prior.float(), nan=0.0).clamp(0.0, 1.0)

    return torch.cat(
        (
            rel_xyz_norm,
            zbuf_rel.unsqueeze(-1),
            mc.clamp(0.0, 1.0).unsqueeze(-1),
            gconf_pts.clamp(0.0, 1.0).unsqueeze(-1),
            dino_o.clamp(0.0, 1.0).unsqueeze(-1),
            dino_r.clamp(0.0, 1.0).unsqueeze(-1),
            seam.clamp(0.0, 1.0).unsqueeze(-1),
            anchor_delta_norm,
            vp.unsqueeze(-1),
            vel_xyz_norm,
        ),
        dim=-1,
    )


class BidirectionalDiagonalSSMBlock(nn.Module):
    """Bidirectional parallel-scan selective diagonal SSM block (eliminates post-occlusion inertia)."""

    def __init__(self, hidden_dim: int, state_dim: int = 32, dropout: float = 0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fwd = SelectiveDiagonalSSMBlock(hidden_dim, state_dim=state_dim, dropout=dropout, causal=True)
        self.bwd = SelectiveDiagonalSSMBlock(hidden_dim, state_dim=state_dim, dropout=dropout, causal=True)
        self.fuse_norm = nn.LayerNorm(hidden_dim * 2)
        self.fuse_proj = nn.Linear(hidden_dim * 2, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y_f = self.fwd(x)
        y_b = torch.flip(self.bwd(torch.flip(x, dims=(1,))), dims=(1,))
        return x + self.drop(self.fuse_proj(self.fuse_norm(torch.cat((y_f - x, y_b - x), dim=-1))))


class SelectiveDiagonalSSMBlock(nn.Module):
    """Causal parallel-scan O(1)-state gated selective SSM block."""

    def __init__(
        self,
        hidden_dim: int,
        state_dim: int = 32,
        dropout: float = 0.1,
        causal: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.state_dim = state_dim
        self.causal = causal
        self.norm = nn.LayerNorm(hidden_dim)
        self.in_proj = nn.Linear(hidden_dim, hidden_dim * 2)
        self.kernel_size = 3
        self.conv1d = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=self.kernel_size,
            padding=0 if causal else 1,
            groups=hidden_dim,
        )
        self.delta_proj = nn.Linear(hidden_dim, hidden_dim)
        self.b_proj = nn.Linear(hidden_dim, hidden_dim)
        self.A_log = nn.Parameter(torch.linspace(-4.0, -0.5, hidden_dim))
        self.D = nn.Parameter(torch.ones(hidden_dim))
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def _apply_conv1d(self, u: torch.Tensor) -> torch.Tensor:
        u_t = u.transpose(1, 2)  # [B, C, T]
        if self.causal:
            u_t = F.pad(u_t, (self.kernel_size - 1, 0))
        return F.silu(self.conv1d(u_t).transpose(1, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Parallel-scan forward x: [B, T, C] -> [B, T, C] mathematically identical to sequential recurrence."""
        if self.causal:
            out, _ = self.forward_chunk(x, state=None)
            return out
        residual = x
        h_in = self.norm(x)
        u, gate = self.in_proj(h_in).chunk(2, dim=-1)
        u = self._apply_conv1d(u)

        dt = F.softplus(self.delta_proj(u)).clamp(1e-4, 2.0)
        a_neg = -torch.exp(self.A_log).view(1, 1, self.hidden_dim)
        decay = torch.exp(dt * a_neg)
        b_drive = dt * torch.tanh(self.b_proj(u)) * u

        y = parallel_associative_scan(decay, b_drive) + self.D.view(1, 1, self.hidden_dim) * u
        y = y * F.silu(gate)
        return residual + self.drop(self.out_proj(y))

    def forward_chunk(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """O(1)-state causal chunked parallel-scan forward with exact parity to full-sequence forward."""
        if not self.causal:
            raise RuntimeError("forward_chunk requires causal=True")
        bsz, t_len, dim = x.shape
        if state is None:
            conv_buf = x.new_zeros(bsz, dim, self.kernel_size - 1)
            ssm_state = x.new_zeros(bsz, dim)
        else:
            conv_buf, ssm_state = state
        if t_len == 0:
            return x, (conv_buf, ssm_state)

        residual = x
        h_in = self.norm(x)
        u_raw, gate = self.in_proj(h_in).chunk(2, dim=-1)

        if self.kernel_size > 1:
            u_cat = torch.cat((conv_buf, u_raw.transpose(1, 2)), dim=-1)
            new_conv_buf = u_cat[:, :, -(self.kernel_size - 1) :].detach()
        else:
            u_cat = u_raw.transpose(1, 2)
            new_conv_buf = conv_buf
        u = F.silu(self.conv1d(u_cat).transpose(1, 2))

        dt = F.softplus(self.delta_proj(u)).clamp(1e-4, 2.0)
        a_neg = -torch.exp(self.A_log).view(1, 1, self.hidden_dim)
        decay = torch.exp(dt * a_neg)
        b_drive = dt * torch.tanh(self.b_proj(u)) * u

        states = parallel_associative_scan(decay, b_drive, init_state=ssm_state)
        new_ssm_state = states[:, -1, :].detach()
        y = (states + self.D.view(1, 1, self.hidden_dim) * u) * F.silu(gate)
        return residual + self.drop(self.out_proj(y)), (new_conv_buf, new_ssm_state)

    def forward_step(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """O(1)-state streaming single-step update (requires causal=True for exact parity with forward)."""
        bsz, dim = x_t.shape
        h_in = self.norm(x_t)
        u_raw, gate = self.in_proj(h_in).chunk(2, dim=-1)

        if state is None:
            conv_buf = x_t.new_zeros(bsz, dim, self.kernel_size - 1)
            ssm_state = x_t.new_zeros(bsz, dim)
        else:
            conv_buf, ssm_state = state

        conv_win = torch.cat((conv_buf, u_raw.unsqueeze(-1)), dim=-1)  # [B, C, K]
        new_conv_buf = conv_win[:, :, 1:].detach()
        w = self.conv1d.weight.view(dim, self.kernel_size)
        u = (conv_win * w.unsqueeze(0)).sum(dim=-1)
        if self.conv1d.bias is not None:
            u = u + self.conv1d.bias.unsqueeze(0)
        u = F.silu(u)

        dt = F.softplus(self.delta_proj(u)).clamp(1e-4, 2.0)
        a_neg = -torch.exp(self.A_log).view(1, dim)
        decay = torch.exp(dt * a_neg)
        b_drive = dt * torch.tanh(self.b_proj(u)) * u

        new_ssm_state = decay * ssm_state + b_drive
        y = new_ssm_state + self.D.view(1, dim) * u
        y = y * F.silu(gate)
        out_t = x_t + self.drop(self.out_proj(y))
        return out_t, (new_conv_buf, new_ssm_state)


class GatedDeltaNetBlock(nn.Module):
    """Gated DeltaNet associative-memory block with surgical key erasure & decay (ICLR 2025/2026)."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int = 4,
        head_dim: int = 16,
        dropout: float = 0.1,
        causal: bool = True,
        chunk_size: int = 32,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner_dim = num_heads * head_dim
        self.causal = causal
        self.chunk_size = max(1, int(chunk_size))
        self.kernel_size = 3

        self.norm = nn.LayerNorm(hidden_dim)
        self.conv1d = nn.Conv1d(
            hidden_dim,
            hidden_dim,
            kernel_size=self.kernel_size,
            padding=0 if causal else 1,
            groups=hidden_dim,
        )
        self.q_proj = nn.Linear(hidden_dim, self.inner_dim)
        self.k_proj = nn.Linear(hidden_dim, self.inner_dim)
        self.v_proj = nn.Linear(hidden_dim, self.inner_dim)
        self.alpha_proj = nn.Linear(hidden_dim, num_heads)
        self.beta_proj = nn.Linear(hidden_dim, num_heads)
        nn.init.constant_(self.alpha_proj.bias, 2.0)
        nn.init.constant_(self.beta_proj.bias, -1.0)
        self.out_gate = nn.Linear(hidden_dim, self.inner_dim)
        self.o_proj = nn.Linear(self.inner_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def _delta_step(
        self,
        u_t: torch.Tensor,
        s_mat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = u_t.shape[0]
        h, d = self.num_heads, self.head_dim
        q_t = F.normalize(self.q_proj(u_t).view(bsz, h, d), dim=-1, eps=1e-6)
        k_t = F.normalize(self.k_proj(u_t).view(bsz, h, d), dim=-1, eps=1e-6)
        v_t = self.v_proj(u_t).view(bsz, h, d)
        alpha_t = torch.sigmoid(self.alpha_proj(u_t)).view(bsz, h, 1, 1)
        beta_t = torch.sigmoid(self.beta_proj(u_t)).view(bsz, h, 1, 1)

        # S_t = alpha_t * S_{t-1} * (I - beta_t k_t k_t^T) + beta_t v_t k_t^T
        sk = torch.einsum("bhij,bhj->bhi", s_mat, k_t)
        s_erased = s_mat - beta_t * torch.einsum("bhi,bhj->bhij", sk, k_t)
        s_new = alpha_t * s_erased + beta_t * torch.einsum("bhi,bhj->bhij", v_t, k_t)
        y_t = torch.einsum("bhij,bhj->bhi", s_new, q_t).reshape(bsz, self.inner_dim)
        y_t = y_t * F.silu(self.out_gate(u_t))
        return y_t, s_new

    @staticmethod
    def _wy_scan(
        q: torch.Tensor,  # [B, H, M, C, D]
        k: torch.Tensor,  # [B, H, M, C, D]
        v: torch.Tensor,  # [B, H, M, C, D]
        log_alpha: torch.Tensor,  # [B, H, M, C]
        beta: torch.Tensor,  # [B, H, M, C]
        s_mat: torch.Tensor,  # [B, H, D, D]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        num_chunks = q.shape[2]
        c_len = q.shape[3]
        d = q.shape[4]

        g = torch.cumsum(log_alpha, dim=-1)
        gamma = torch.exp(g)
        tril_incl = torch.ones((c_len, c_len), device=q.device, dtype=torch.bool).tril()
        tril_strict = torch.ones((c_len, c_len), device=q.device, dtype=torch.bool).tril(-1)
        eye_c = torch.eye(c_len, device=q.device, dtype=torch.float32)

        g_diff = g.unsqueeze(-1) - g.unsqueeze(-2)
        decay_incl = torch.exp(torch.where(tril_incl, g_diff, torch.zeros_like(g_diff))) * tril_incl
        decay_strict = decay_incl * tril_strict

        k_kt = torch.matmul(k, k.transpose(-1, -2))
        a_mat = eye_c + beta.unsqueeze(-1) * decay_strict * k_kt
        rhs = torch.cat((v * beta.unsqueeze(-1), k * (beta * gamma).unsqueeze(-1)), dim=-1)
        wy = torch.linalg.solve_triangular(a_mat, rhs, upper=False, unitriangular=True)
        v_tilde, w_tilde = wy.split(d, dim=-1)

        l_mat = torch.matmul(q, k.transpose(-1, -2)) * decay_incl
        q_gamma = q * gamma.unsqueeze(-1)
        g_end = g[..., -1:]
        gamma_end = torch.exp(g_end).unsqueeze(-1)
        k_decay = k * torch.exp(g_end - g).unsqueeze(-1)

        y_chunks = []
        for c in range(num_chunks):
            s_t = s_mat.transpose(-1, -2)
            u_c = v_tilde[:, :, c] - torch.matmul(w_tilde[:, :, c], s_t)
            y_c = torch.matmul(q_gamma[:, :, c], s_t) + torch.matmul(l_mat[:, :, c], u_c)
            y_chunks.append(y_c)
            s_mat = gamma_end[:, :, c] * s_mat + torch.matmul(u_c.transpose(-1, -2), k_decay[:, :, c])
        return torch.cat(y_chunks, dim=2), s_mat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.causal:
            out, _ = self.forward_chunk(x, state=None)
            return out
        bsz, t_len, _ = x.shape
        if t_len == 0:
            return x
        h_in = self.norm(x)
        u_t = h_in.transpose(1, 2)
        u = F.silu(self.conv1d(u_t).transpose(1, 2))
        y, _ = self._project_and_scan(u, s_mat=x.new_zeros(bsz, self.num_heads, self.head_dim, self.head_dim, dtype=torch.float32))
        return x + self.drop(self.o_proj(y.to(x.dtype)))

    def _project_and_scan(
        self,
        u: torch.Tensor,
        s_mat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, t_len, _ = u.shape
        h, d = self.num_heads, self.head_dim
        q = F.normalize(self.q_proj(u).view(bsz, t_len, h, d), dim=-1, eps=1e-6).transpose(1, 2).float()
        k = F.normalize(self.k_proj(u).view(bsz, t_len, h, d), dim=-1, eps=1e-6).transpose(1, 2).float()
        v = self.v_proj(u).view(bsz, t_len, h, d).transpose(1, 2).float()
        log_alpha = F.logsigmoid(self.alpha_proj(u)).transpose(1, 2).float()
        beta = torch.sigmoid(self.beta_proj(u)).transpose(1, 2).float()
        gate = F.silu(self.out_gate(u))

        c_len = min(self.chunk_size, t_len)
        n_full = t_len // c_len
        full_t = n_full * c_len
        rem = t_len - full_t

        y_parts = []
        if n_full > 0:
            y_full, s_mat = self._wy_scan(
                q[:, :, :full_t].view(bsz, h, n_full, c_len, d),
                k[:, :, :full_t].view(bsz, h, n_full, c_len, d),
                v[:, :, :full_t].view(bsz, h, n_full, c_len, d),
                log_alpha[:, :, :full_t].view(bsz, h, n_full, c_len),
                beta[:, :, :full_t].view(bsz, h, n_full, c_len),
                s_mat,
            )
            y_parts.append(y_full)
        if rem > 0:
            y_rem, s_mat = self._wy_scan(
                q[:, :, full_t:].view(bsz, h, 1, rem, d),
                k[:, :, full_t:].view(bsz, h, 1, rem, d),
                v[:, :, full_t:].view(bsz, h, 1, rem, d),
                log_alpha[:, :, full_t:].view(bsz, h, 1, rem),
                beta[:, :, full_t:].view(bsz, h, 1, rem),
                s_mat,
            )
            y_parts.append(y_rem)

        y = torch.cat(y_parts, dim=2).transpose(1, 2).reshape(bsz, t_len, self.inner_dim)
        return y.to(u.dtype) * gate, s_mat

    def forward_chunk(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """O(1)-state causal chunked WY forward with exact parity to full-sequence forward."""
        if not self.causal:
            raise RuntimeError("forward_chunk requires causal=True")
        bsz, t_len, dim = x.shape
        if state is None:
            conv_buf = x.new_zeros(bsz, dim, self.kernel_size - 1)
            s_mat = x.new_zeros(bsz, self.num_heads, self.head_dim, self.head_dim, dtype=torch.float32)
        else:
            conv_buf, s_mat = state
            s_mat = s_mat.float()
        if t_len == 0:
            return x, (conv_buf, s_mat)

        h_in = self.norm(x)
        if self.kernel_size > 1:
            u_cat = torch.cat((conv_buf, h_in.transpose(1, 2)), dim=-1)
            new_conv_buf = u_cat[:, :, -(self.kernel_size - 1) :].detach()
        else:
            u_cat = h_in.transpose(1, 2)
            new_conv_buf = conv_buf
        u = F.silu(self.conv1d(u_cat).transpose(1, 2))
        y, new_s_mat = self._project_and_scan(u, s_mat)
        return x + self.drop(self.o_proj(y)), (new_conv_buf, new_s_mat.detach())

    def forward_step(
        self,
        x_t: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        bsz, dim = x_t.shape
        h_in = self.norm(x_t)
        if state is None:
            conv_buf = x_t.new_zeros(bsz, dim, self.kernel_size - 1)
            s_mat = x_t.new_zeros(bsz, self.num_heads, self.head_dim, self.head_dim)
        else:
            conv_buf, s_mat = state

        conv_win = torch.cat((conv_buf, h_in.unsqueeze(-1)), dim=-1)
        new_conv_buf = conv_win[:, :, 1:].detach()
        w = self.conv1d.weight.view(dim, self.kernel_size)
        u = (conv_win * w.unsqueeze(0)).sum(dim=-1)
        if self.conv1d.bias is not None:
            u = u + self.conv1d.bias.unsqueeze(0)
        u = F.silu(u)
        y_t, s_new = self._delta_step(u, s_mat)
        out_t = x_t + self.drop(self.o_proj(y_t))
        return out_t, (new_conv_buf, s_new.detach())


class Spatial3DNeighborhoodCoupler(nn.Module):
    """TAPIP3D + EfficientUpdateFormer-inspired 3D k-NN cross-track attention + virtual-track bottleneck.

    Lets occluded points borrow smooth 3D velocity & rigid/articulated displacement from visible
    3D neighboring points in the same scene without changing O(1)-state temporal streaming.
    """

    def __init__(
        self,
        hidden_dim: int,
        k_neighbors: int = 8,
        num_virtual: int = 16,
        num_heads: int = 4,
        dropout: float = 0.1,
        scale_invariant: bool = False,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.k_neighbors = k_neighbors
        self.num_virtual = num_virtual
        self.num_heads = num_heads
        self.scale_invariant = bool(scale_invariant)
        self.head_dim = hidden_dim // num_heads
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} must be divisible by num_heads={num_heads}")

        self.norm = nn.LayerNorm(hidden_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.knn_out = nn.Linear(hidden_dim, hidden_dim)
        self.gamma_knn = nn.Parameter(torch.zeros(hidden_dim))

        self.virtual_tokens = nn.Parameter(torch.randn(1, num_virtual, hidden_dim) * 0.02)
        self.v2p_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.v_self_norm = nn.LayerNorm(hidden_dim)
        self.v_self = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.p2v_attn = nn.MultiheadAttention(hidden_dim, num_heads, dropout=dropout, batch_first=True)
        self.gamma_virt = nn.Parameter(torch.zeros(hidden_dim))
        self.drop = nn.Dropout(dropout)

    def _forward_bt_chunk(
        self,
        h_bt: torch.Tensor,  # [BT_c, N, D]
        xyz_bt: torch.Tensor,  # [BT_c, N, 3]
        vis_bt: torch.Tensor,  # [BT_c, N, 1]
        xyz_prev_bt: Optional[torch.Tensor] = None,  # [BT_c, N, 3]
        xyz_next_bt: Optional[torch.Tensor] = None,  # [BT_c, N, 3]
    ) -> torch.Tensor:
        bt, n_pts, dim = h_bt.shape
        h_norm = self.norm(h_bt)
        k_eff = min(self.k_neighbors, n_pts)

        # Sub-block A: 3D Local Pairwise k-NN Cross-Track Attention (TAPIP3D-inspired)
        dist_mat = torch.cdist(xyz_bt, xyz_bt)  # [BT_c, N, N]
        nbr_idx = dist_mat.topk(k=k_eff, dim=-1, largest=False).indices  # [BT_c, N, k]

        q_h = self.q_proj(h_norm).view(bt, n_pts, self.num_heads, self.head_dim)
        k_all = self.k_proj(h_norm)
        v_all = self.v_proj(h_norm)

        flat_idx = nbr_idx.reshape(bt, n_pts * k_eff)
        k_nbr = torch.gather(k_all, 1, flat_idx.unsqueeze(-1).expand(-1, -1, dim)).view(bt, n_pts, k_eff, dim)
        v_nbr = torch.gather(v_all, 1, flat_idx.unsqueeze(-1).expand(-1, -1, dim)).view(bt, n_pts, k_eff, dim)
        xyz_nbr = torch.gather(xyz_bt, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(bt, n_pts, k_eff, 3)
        vis_nbr = torch.gather(vis_bt, 1, flat_idx.unsqueeze(-1)).view(bt, n_pts, k_eff, 1)

        rel_xyz = xyz_nbr - xyz_bt.unsqueeze(2)
        rel_norm = torch.linalg.norm(rel_xyz, dim=-1, keepdim=True)
        if self.scale_invariant:
            # Strictly Sim(3)-invariant (rotation + translation + scale invariant!) rigidity & co-motion edge features:
            # [tanh(d_cur), tanh(5*(d_cur - d_prev)), tanh(5*(d_next - d_cur)), vel_align_cos, vis_nbr]
            spread = torch.linalg.norm(xyz_bt - xyz_bt.mean(dim=1, keepdim=True), dim=-1).mean(dim=1)
            f_scale = spread.clamp(min=1e-5).view(bt, 1, 1, 1)
            d_cur = rel_norm / f_scale
            if xyz_prev_bt is not None and xyz_next_bt is not None:
                xp_nbr = torch.gather(xyz_prev_bt, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(
                    bt, n_pts, k_eff, 3
                )
                xn_nbr = torch.gather(xyz_next_bt, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(
                    bt, n_pts, k_eff, 3
                )
                d_prev = torch.linalg.norm(xp_nbr - xyz_prev_bt.unsqueeze(2), dim=-1, keepdim=True) / f_scale
                d_next = torch.linalg.norm(xn_nbr - xyz_next_bt.unsqueeze(2), dim=-1, keepdim=True) / f_scale
                vel_i = 0.5 * (xyz_next_bt - xyz_prev_bt).unsqueeze(2)  # [BT_c, N, 1, 3]
                vel_j = 0.5 * (xn_nbr - xp_nbr)  # [BT_c, N, k, 3]
                vi_n = torch.linalg.norm(vel_i, dim=-1, keepdim=True)
                vj_n = torch.linalg.norm(vel_j, dim=-1, keepdim=True)
                eps_sq = (1e-3 * f_scale).pow(2)
                vel_cos = (vel_i * vel_j).sum(dim=-1, keepdim=True) / (vi_n * vj_n + eps_sq)
                edge_in = torch.cat(
                    (
                        torch.tanh(d_cur),
                        torch.tanh(5.0 * (d_cur - d_prev)),
                        torch.tanh(5.0 * (d_next - d_cur)),
                        vel_cos.clamp(-1.0, 1.0),
                        vis_nbr,
                    ),
                    dim=-1,
                )
            else:
                zeros_e = torch.zeros_like(d_cur)
                edge_in = torch.cat((torch.tanh(d_cur), zeros_e, zeros_e, zeros_e, vis_nbr), dim=-1)
            edge_feat = self.edge_mlp(edge_in)
        else:
            edge_feat = self.edge_mlp(torch.cat((rel_xyz, rel_norm, vis_nbr), dim=-1))

        k_h = (k_nbr + edge_feat).view(bt, n_pts, k_eff, self.num_heads, self.head_dim)
        v_h = (v_nbr + edge_feat).view(bt, n_pts, k_eff, self.num_heads, self.head_dim)

        logits = torch.einsum("bnhd,bnkhd->bnhk", q_h, k_h) / (self.head_dim ** 0.5)
        # Weight down occluded neighbors softly by log(visibility)
        logits = logits + torch.log(vis_nbr.squeeze(-1)).unsqueeze(2)
        attn = torch.softmax(logits, dim=-1)
        agg = torch.einsum("bnhk,bnkhd->bnhd", attn, v_h).reshape(bt, n_pts, dim)
        h_mid = h_bt + self.gamma_knn.view(1, 1, dim) * self.drop(self.knn_out(agg))

        # Sub-block B: Global Virtual-Track Bottleneck (EfficientUpdateFormer-inspired)
        virt = self.virtual_tokens.expand(bt, -1, -1)
        v_upd, _ = self.v2p_attn(virt, h_norm, h_norm, need_weights=False)
        virt = virt + v_upd
        vn = self.v_self_norm(virt)
        vs, _ = self.v_self(vn, vn, vn, need_weights=False)
        virt = virt + vs
        p_upd, _ = self.p2v_attn(h_norm, virt, virt, need_weights=False)
        return h_mid + self.gamma_virt.view(1, 1, dim) * self.drop(p_upd)

    def forward(
        self,
        h: torch.Tensor,  # [B, N, T, D]
        xyz: torch.Tensor,  # [B, N, T, 3]
        vis_prior: torch.Tensor,  # [B, N, T]
    ) -> torch.Tensor:
        bsz, n_pts, t_len, dim = h.shape
        if n_pts <= 1:
            return h

        bt = bsz * t_len
        h_bt = h.permute(0, 2, 1, 3).reshape(bt, n_pts, dim)
        xyz_f = torch.nan_to_num(xyz.float(), nan=0.0)
        xyz_bt = xyz_f.permute(0, 2, 1, 3).reshape(bt, n_pts, 3)
        vis_bt = vis_prior.permute(0, 2, 1).reshape(bt, n_pts, 1).float().clamp(0.05, 1.0)
        if self.scale_invariant:
            if t_len >= 2:
                xyz_prev = torch.cat((xyz_f[:, :, :1], xyz_f[:, :, :-1]), dim=2)
                xyz_next = torch.cat((xyz_f[:, :, 1:], xyz_f[:, :, -1:]), dim=2)
            else:
                xyz_prev = xyz_f
                xyz_next = xyz_f
            xyz_prev_bt = xyz_prev.permute(0, 2, 1, 3).reshape(bt, n_pts, 3)
            xyz_next_bt = xyz_next.permute(0, 2, 1, 3).reshape(bt, n_pts, 3)
        else:
            xyz_prev_bt = None
            xyz_next_bt = None

        chunk_bt = 256
        if bt <= chunk_bt:
            h_out = self._forward_bt_chunk(h_bt, xyz_bt, vis_bt, xyz_prev_bt=xyz_prev_bt, xyz_next_bt=xyz_next_bt)
        else:
            outs = [
                self._forward_bt_chunk(
                    h_bt[s : s + chunk_bt],
                    xyz_bt[s : s + chunk_bt],
                    vis_bt[s : s + chunk_bt],
                    xyz_prev_bt=(xyz_prev_bt[s : s + chunk_bt] if xyz_prev_bt is not None else None),
                    xyz_next_bt=(xyz_next_bt[s : s + chunk_bt] if xyz_next_bt is not None else None),
                )
                for s in range(0, bt, chunk_bt)
            ]
            h_out = torch.cat(outs, dim=0)

        return h_out.view(bsz, t_len, n_pts, dim).permute(0, 2, 1, 3)


class CrossChunkDualStateSSMRefiner(nn.Module):
    """Lightweight O(1)-VRAM cross-chunk 3D trajectory, N2N spatial, & visibility refiner.

    Supports both legacy v1 (12-dim causal) and Phase 3 v2 (`scale_invariant_v2=True`, 16-dim
    exact Sim(3)-invariant kinematic/Z-buffer features + Bidirectional Parallel-Scan SSM +
    Sim(3)-Equivariant Multi-Scale Temporal Basis Refiner + exact zero-init residual gates).
    """

    INPUT_DIM = 12
    INPUT_DIM_V2 = 16
    TEMPORAL_BASIS_OFFSETS: Tuple[int, ...] = (-8, -4, -2, -1, 1, 2, 4, 8)

    def __init__(self, cfg: SSMRefinerConfig):
        super().__init__()
        self.cfg = cfg
        self.scale_invariant_v2 = bool(getattr(cfg, "scale_invariant_v2", False))
        self.bidirectional = bool(getattr(cfg, "bidirectional", False))
        self.in_dim = self.INPUT_DIM_V2 if self.scale_invariant_v2 else self.INPUT_DIM
        d = cfg.hidden_dim
        self.in_embed = nn.Sequential(
            nn.Linear(self.in_dim, d),
            nn.GELU(),
            nn.Linear(d, d),
        )
        self.traj_blocks = nn.ModuleList()
        self.vis_blocks = nn.ModuleList()
        self.spatial_couplers = nn.ModuleList() if cfg.use_spatial_n2n else None

        for _ in range(cfg.num_layers):
            if self.bidirectional:
                self.traj_blocks.append(BidirectionalDiagonalSSMBlock(d, cfg.state_dim, cfg.dropout))
                self.vis_blocks.append(BidirectionalDiagonalSSMBlock(d, cfg.state_dim, cfg.dropout))
            elif getattr(cfg, "use_gated_deltanet", False):
                self.traj_blocks.append(
                    GatedDeltaNetBlock(
                        d,
                        num_heads=int(getattr(cfg, "deltanet_num_heads", 4)),
                        head_dim=int(getattr(cfg, "deltanet_head_dim", 16)),
                        dropout=cfg.dropout,
                        causal=cfg.causal,
                    )
                )
                self.vis_blocks.append(
                    GatedDeltaNetBlock(
                        d,
                        num_heads=int(getattr(cfg, "deltanet_num_heads", 4)),
                        head_dim=int(getattr(cfg, "deltanet_head_dim", 16)),
                        dropout=cfg.dropout,
                        causal=cfg.causal,
                    )
                )
            elif _OfficialMamba is not None and cfg.use_mamba_if_available:
                self.traj_blocks.append(_OfficialMamba(d_model=d, d_state=cfg.state_dim))
                self.vis_blocks.append(_OfficialMamba(d_model=d, d_state=cfg.state_dim))
            else:
                self.traj_blocks.append(
                    SelectiveDiagonalSSMBlock(d, cfg.state_dim, cfg.dropout, causal=cfg.causal)
                )
                self.vis_blocks.append(
                    SelectiveDiagonalSSMBlock(d, cfg.state_dim, cfg.dropout, causal=cfg.causal)
                )
            if self.spatial_couplers is not None:
                self.spatial_couplers.append(
                    Spatial3DNeighborhoodCoupler(
                        d,
                        k_neighbors=cfg.n2n_k_neighbors,
                        num_virtual=cfg.num_virtual_tracks,
                        num_heads=4,
                        dropout=cfg.dropout,
                        scale_invariant=self.scale_invariant_v2,
                    )
                )

        self.cross_fuse = nn.Sequential(
            nn.LayerNorm(d * 2),
            nn.Linear(d * 2, d),
            nn.GELU(),
        )
        # In scale_invariant_v2 mode, predict K=8 scalar temporal-basis weights (exact Sim(3)-equivariant!)
        # instead of raw world-frame (dx, dy, dz) offsets that break SO(3) equivariance.
        self.delta_head = nn.Linear(d, len(self.TEMPORAL_BASIS_OFFSETS) if self.scale_invariant_v2 else 3)
        self.res_gate_head = nn.Linear(d, 1)
        self.anchor_gate_head = nn.Linear(d, 1)
        self.vis_head = nn.Linear(d, 1)
        self.ego_logz_head = (
            nn.Linear(d, 1) if getattr(cfg, "enable_ego_allo_decoupling", False) else None
        )
        if self.ego_logz_head is not None:
            nn.init.zeros_(self.ego_logz_head.weight)
            nn.init.zeros_(self.ego_logz_head.bias)

        if self.scale_invariant_v2:
            # Non-zero head weights + strictly zero scalar gates => exact identity at step 0
            # (refined_3d == raw_3d AND visibility == vis_prior) with strong step-1 gate gradients!
            nn.init.normal_(self.delta_head.weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.delta_head.bias)
            nn.init.normal_(self.vis_head.weight, mean=0.0, std=0.05)
            nn.init.zeros_(self.vis_head.bias)
            nn.init.zeros_(self.res_gate_head.weight)
            nn.init.constant_(self.res_gate_head.bias, 0.0)
            nn.init.zeros_(self.anchor_gate_head.weight)
            nn.init.constant_(self.anchor_gate_head.bias, 0.0)
            self.vis_res_gate = nn.Parameter(torch.zeros(1))
            self.delta_res_gate = nn.Parameter(torch.zeros(1))
            self.anchor_res_gate = nn.Parameter(torch.zeros(1))
        else:
            nn.init.zeros_(self.delta_head.weight)
            nn.init.zeros_(self.delta_head.bias)
            nn.init.zeros_(self.res_gate_head.weight)
            nn.init.constant_(self.res_gate_head.bias, -2.0)
            nn.init.zeros_(self.anchor_gate_head.weight)
            nn.init.constant_(self.anchor_gate_head.bias, -3.0)
            nn.init.zeros_(self.vis_head.weight)
            nn.init.zeros_(self.vis_head.bias)
            self.vis_res_gate = None
            self.delta_res_gate = None
            self.anchor_res_gate = None

    @staticmethod
    def _build_sim3_invariant_inputs(
        feats_4d: torch.Tensor,
        raw_4d: torch.Tensor,
        ref_4d: Optional[torch.Tensor],
        vis_prior_4d: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Project cached/live inputs into a strictly Sim(3)-invariant 16-dim tensor [B, N, T, 16].

        Invariant under ANY global rotation R in SO(3), translation t in R^3, and positive scale s > 0!
        """
        bsz, n_pts, t_len, _ = feats_4d.shape
        raw = torch.nan_to_num(raw_4d.float(), nan=0.0)
        if n_pts > 1:
            disp_t = (raw - raw.mean(dim=1, keepdim=True)).norm(dim=-1).mean(dim=1)  # [B, T]
            spread_scene = torch.median(disp_t, dim=1).values.view(bsz, 1, 1, 1)
        else:
            spread_scene = torch.zeros((bsz, 1, 1, 1), device=raw.device, dtype=raw.dtype)
        extent_n = (raw - raw.mean(dim=2, keepdim=True)).norm(dim=-1).mean(dim=2, keepdim=True).unsqueeze(-1)
        s_scale = torch.maximum(spread_scene, extent_n).clamp(min=1e-5)  # [B, N, 1, 1]
        eps_sq = (1e-3 * s_scale).squeeze(-1).pow(2)  # [B, N, 1]

        disp_mean = (raw - raw.mean(dim=2, keepdim=True)).norm(dim=-1)  # [B, N, T]
        vel_bwd = torch.zeros_like(raw)
        vel_fwd = torch.zeros_like(raw)
        if t_len >= 2:
            step_v = raw[:, :, 1:] - raw[:, :, :-1]
            vel_bwd[:, :, 1:] = step_v
            vel_fwd[:, :, :-1] = step_v
        accel = vel_fwd - vel_bwd
        vb_n = vel_bwd.norm(dim=-1)
        vf_n = vel_fwd.norm(dim=-1)
        acc_n = accel.norm(dim=-1)
        cos_turn = ((vel_bwd * vel_fwd).sum(dim=-1) / (vb_n * vf_n + eps_sq)).clamp(-1.0, 1.0)

        if ref_4d is not None:
            ref_c = torch.where(torch.isfinite(ref_4d), ref_4d.float(), raw)
            anc_diff = ref_c - raw
        else:
            anc_diff = torch.zeros_like(raw)
        anc_n = anc_diff.norm(dim=-1)
        cos_anc = ((anc_diff * vel_bwd).sum(dim=-1) / (anc_n * vb_n + eps_sq)).clamp(-1.0, 1.0)

        vp = (
            vis_prior_4d.float() if vis_prior_4d is not None else feats_4d[..., 12].float()
        ).clamp(0.0, 1.0)
        vp_bwd = torch.zeros_like(vp)
        vp_fwd = torch.zeros_like(vp)
        if t_len >= 2:
            dvp = vp[:, :, 1:] - vp[:, :, :-1]
            vp_bwd[:, :, 1:] = dvp
            vp_fwd[:, :, :-1] = dvp

        s_flat = s_scale.squeeze(-1)  # [B, N, 1]
        return torch.stack(
            (
                feats_4d[..., 3].float().clamp(-2.0, 2.0),           # 0: zbuf_rel
                feats_4d[..., 4].float().clamp(0.0, 1.0),            # 1: mot_conf
                feats_4d[..., 5].float().clamp(0.0, 1.0),            # 2: geo_conf
                feats_4d[..., 6].float().clamp(0.0, 1.0),            # 3: dino_origin
                feats_4d[..., 7].float().clamp(0.0, 1.0),            # 4: dino_refresh
                feats_4d[..., 8].float().clamp(0.0, 1.0),            # 5: seam_flag
                vp,                                                  # 6: vis_prior
                torch.tanh(disp_mean / (1.5 * s_flat)),              # 7: norm disp from track centroid
                torch.tanh(vb_n / (0.10 * s_flat)),                  # 8: norm backward speed
                torch.tanh(vf_n / (0.10 * s_flat)),                  # 9: norm forward speed
                torch.tanh(acc_n / (0.10 * s_flat)),                 # 10: norm 2nd-order acceleration/jerk
                cos_turn,                                            # 11: velocity turning cosine
                torch.tanh(anc_n / (0.20 * s_flat)),                 # 12: norm anchor discrepancy
                cos_anc,                                             # 13: anchor-motion cosine
                vp_bwd.clamp(-1.0, 1.0),                             # 14: backward vis gradient (occlusion onset)
                vp_fwd.clamp(-1.0, 1.0),                             # 15: forward vis gradient (reappearance onset)
            ),
            dim=-1,
        ).to(dtype=feats_4d.dtype)

    def _decode_outputs(
        self,
        feats_4d: torch.Tensor,
        raw_4d: torch.Tensor,
        ref_4d: Optional[torch.Tensor],
        h_traj: torch.Tensor,
        h_vis: torch.Tensor,
        vis_prior_4d: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_pts, t_len, _ = feats_4d.shape
        fused = self.cross_fuse(torch.cat((h_traj, h_vis), dim=-1))

        if self.scale_invariant_v2:
            assert (
                self.vis_res_gate is not None
                and self.delta_res_gate is not None
                and self.anchor_res_gate is not None
            )
            mot_c = feats_4d[..., 4:5].clamp(0.0, 1.0)
            geo_c = feats_4d[..., 5:6].clamp(0.0, 1.0)
            dino_c = feats_4d[..., 6:7].clamp(0.0, 1.0)
            tau_rel = max(float(getattr(self.cfg, "zbuf_rel_tau", 0.04)), 1e-3)
            z_surf = torch.exp(-feats_4d[..., 3:4].abs() / (2.0 * tau_rel))
            seam_f = feats_4d[..., 8:9].clamp(0.0, 1.0)
            clear_conf = (mot_c * geo_c * dino_c * z_surf * (1.0 - 0.85 * seam_f)).clamp(0.0, 1.0)

            res_gate = torch.sigmoid(self.res_gate_head(fused)).view(bsz, n_pts, t_len, 1)
            eff_gate = res_gate * (1.0 - 0.60 * clear_conf)

            # Exact zero-init residual on calibrated Tier-1 visibility logit with surface-consistency protection:
            # protect clearly visible on-surface points (clear_conf ~ 1) from false negative kills while keeping
            # 100% suppression power on occluded/Z-buffered points and 100% positive boost for reappearance recovery!
            base_vis_prob = (
                vis_prior_4d.float()
                if vis_prior_4d is not None
                else feats_4d[..., 12].float()
            ).clamp(1e-3, 1.0 - 1e-3)
            base_vis_logit = torch.logit(base_vis_prob)
            v_scale = float(getattr(self.cfg, "vis_res_max", 3.0)) * torch.tanh(self.vis_res_gate)
            raw_v_delta = v_scale * torch.tanh(
                self.vis_head(h_vis).view(bsz, n_pts, t_len).float() / 2.0
            )
            neg_keep = (1.0 - 0.55 * clear_conf.squeeze(-1).float()).clamp(0.25, 1.0)
            v_delta = torch.where(raw_v_delta < 0.0, raw_v_delta * neg_keep, raw_v_delta)
            vis_logit = base_vis_logit + v_delta

            # Exact Sim(3)-Equivariant Multi-Scale Temporal Basis Refiner:
            # delta_X_t = eff_gate * d_scale * sum_k w_{t,k} * vis_{t+k} * (X_{t+k} - X_t)
            # Transforms strictly covariantly as s * R @ delta_X_t under ANY global (s, R, t) in Sim(3)!
            raw_clean = torch.nan_to_num(raw_4d.float(), nan=0.0)
            t_idx = torch.arange(t_len, device=raw_4d.device)
            diffs = []
            vis_nbrs = []
            for k in self.TEMPORAL_BASIS_OFFSETS:
                idx_k = (t_idx + k).clamp(0, t_len - 1)
                diffs.append(raw_clean.index_select(2, idx_k) - raw_clean)
                vis_nbrs.append(base_vis_prob.index_select(2, idx_k))
            diff_stack = torch.stack(diffs, dim=-2)  # [B, N, T, K, 3]
            vis_stack = torch.stack(vis_nbrs, dim=-1)  # [B, N, T, K]
            n_basis = len(self.TEMPORAL_BASIS_OFFSETS)
            basis_w = torch.tanh(self.delta_head(fused).view(bsz, n_pts, t_len, n_basis)) / float(n_basis)
            d_scale = float(getattr(self.cfg, "delta_res_max", 0.50)) * torch.tanh(self.delta_res_gate)
            delta_xyz = (
                eff_gate * d_scale * ((basis_w * vis_stack).unsqueeze(-1) * diff_stack).sum(dim=-2)
            ).to(dtype=raw_4d.dtype)

            a_scale = 0.35 * torch.tanh(self.anchor_res_gate).clamp(0.0, 1.0)
            alpha = a_scale * torch.sigmoid(self.anchor_gate_head(fused)).view(bsz, n_pts, t_len, 1)

            blended = ((1.0 - alpha) * raw_4d + alpha * ref_4d) if ref_4d is not None else raw_4d
            refined_3d = blended + delta_xyz
            return refined_3d, delta_xyz, alpha, vis_logit

        mot_c = feats_4d[..., 4:5].clamp(0.0, 1.0)
        geo_c = feats_4d[..., 5:6].clamp(0.0, 1.0)
        dino_c = feats_4d[..., 6:7].clamp(0.0, 1.0)
        z_surf = torch.exp(-feats_4d[..., 3:4].abs() / max(float(self.cfg.zbuffer_tau) * 2.0, 0.05))
        seam_f = feats_4d[..., 8:9].clamp(0.0, 1.0)
        clear_conf = (mot_c * geo_c * dino_c * z_surf * (1.0 - 0.85 * seam_f)).clamp(0.0, 1.0)

        res_gate = torch.sigmoid(self.res_gate_head(fused)).view(bsz, n_pts, t_len, 1)
        eff_gate = res_gate * (1.0 - 0.75 * clear_conf)
        raw_scale = raw_4d.norm(dim=-1, keepdim=True).clamp(min=0.5, max=20.0).detach()
        delta_xyz = eff_gate * raw_scale * 0.35 * torch.tanh(
            self.delta_head(fused).view(bsz, n_pts, t_len, 3)
        )
        alpha = torch.sigmoid(self.anchor_gate_head(fused)).view(bsz, n_pts, t_len, 1)

        # Tier-2 visibility residual trained on channel-6 (dino_cos_origin) logit base
        dino_base_logit = torch.logit(feats_4d[..., 6].float().clamp(1e-3, 1.0 - 1e-3))
        t2_vis_logit = self.vis_head(h_vis).view(bsz, n_pts, t_len).float() + dino_base_logit
        if vis_prior_4d is not None:
            # Fuse calibrated Tier-1 tracker visibility with Tier-2 Z-buffer & seam-aware logit
            p1 = vis_prior_4d.float().clamp(1e-3, 1.0 - 1e-3)
            l1 = torch.logit(p1)
            u1 = 4.0 * p1 * (1.0 - p1)
            tau = max(float(self.cfg.zbuffer_tau), 0.02)
            z_occ = torch.sigmoid(((feats_4d[..., 3].float() - 2.5 * tau) / (0.75 * tau)).clamp(-20.0, 20.0))
            w2 = (0.15 + 0.35 * u1 + 0.35 * z_occ + 0.15 * seam_f.squeeze(-1).float()).clamp(0.0, 0.75)
            vis_logit = (1.0 - w2) * l1 + w2 * t2_vis_logit
        else:
            vis_logit = t2_vis_logit

        if ref_4d is not None:
            blended = (1.0 - alpha) * raw_4d + alpha * ref_4d
        else:
            blended = raw_4d
        if self.ego_logz_head is not None:
            rad_scale = torch.exp(
                torch.tanh(self.ego_logz_head(fused).view(bsz, n_pts, t_len, 1)) * 0.35
            )
            refined_3d = blended * rad_scale + delta_xyz
        else:
            refined_3d = blended + delta_xyz
        return refined_3d, delta_xyz, alpha, vis_logit

    def forward(
        self,
        features: torch.Tensor,
        raw_tracks_3d: torch.Tensor,
        refresh_tracks_3d: Optional[torch.Tensor] = None,
        vis_prior: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Refine cross-chunk 3D point tracks and visibility logits.

        Accepts either `[N, T, 12]` (single scene of N co-existing tracks) or `[B, N, T, 12]`.
        """
        squeeze_batch = features.ndim == 3
        if squeeze_batch:
            feats_4d = features.unsqueeze(0)
            raw_4d = raw_tracks_3d.unsqueeze(0)
            ref_4d = refresh_tracks_3d.unsqueeze(0) if refresh_tracks_3d is not None else None
            vp_4d = vis_prior.unsqueeze(0) if (vis_prior is not None and vis_prior.ndim == 2) else vis_prior
        elif features.ndim == 4:
            feats_4d = features
            raw_4d = raw_tracks_3d
            ref_4d = refresh_tracks_3d
            vp_4d = vis_prior.unsqueeze(0) if (vis_prior is not None and vis_prior.ndim == 2) else vis_prior
        else:
            raise ValueError(f"Expected 3D or 4D features tensor, got shape {tuple(features.shape)}")

        bsz, n_pts, t_len, _ = feats_4d.shape
        d = self.cfg.hidden_dim

        in_feats = (
            self._build_sim3_invariant_inputs(feats_4d, raw_4d, ref_4d, vp_4d)
            if self.scale_invariant_v2
            else feats_4d
        )
        h = self.in_embed(in_feats.reshape(bsz * n_pts, t_len, self.in_dim))
        h_traj = h
        h_vis = h
        spatial_vis = (
            (vp_4d if vp_4d is not None else feats_4d[..., 12])
            if self.scale_invariant_v2
            else feats_4d[..., 6]
        )

        for l_idx, (tb, vb) in enumerate(zip(self.traj_blocks, self.vis_blocks)):
            h_traj = tb(h_traj)
            h_vis = vb(h_vis)
            if self.spatial_couplers is not None:
                h_traj_4d = h_traj.view(bsz, n_pts, t_len, d)
                h_traj_4d = self.spatial_couplers[l_idx](h_traj_4d, raw_4d, spatial_vis)
                h_traj = h_traj_4d.reshape(bsz * n_pts, t_len, d)

        refined_3d, delta_xyz, alpha, vis_logit = self._decode_outputs(
            feats_4d, raw_4d, ref_4d, h_traj, h_vis, vis_prior_4d=vp_4d
        )

        if squeeze_batch:
            refined_3d = refined_3d.squeeze(0)
            delta_xyz = delta_xyz.squeeze(0)
            alpha = alpha.squeeze(0)
            vis_logit = vis_logit.squeeze(0)

        return {
            "refined_tracks_3d": refined_3d,
            "delta_xyz": delta_xyz,
            "anchor_alpha": alpha.squeeze(-1),
            "vis_logit": vis_logit,
            "visibility": torch.sigmoid(vis_logit),
        }

    @torch.inference_mode()
    def forward_streaming(
        self,
        features: torch.Tensor,
        raw_tracks_3d: torch.Tensor,
        refresh_tracks_3d: Optional[torch.Tensor] = None,
        vis_prior: Optional[torch.Tensor] = None,
        chunk_size: int = 256,
        device: Optional[torch.device] = None,
    ) -> Dict[str, torch.Tensor]:
        """O(1)-VRAM streaming inference: exact causal chunk scan OR bidirectional Hann-blended windows."""
        target_dev = device if device is not None else next(self.parameters()).device

        # Bidirectional O(1)-VRAM overlapping-window streaming (for long 4,000+ frame videos)
        if self.bidirectional:
            squeeze_batch = features.ndim == 3
            if squeeze_batch:
                feats_4d = features.unsqueeze(0)
                raw_4d = raw_tracks_3d.unsqueeze(0)
                ref_4d = refresh_tracks_3d.unsqueeze(0) if refresh_tracks_3d is not None else None
                vp_4d = vis_prior.unsqueeze(0) if (vis_prior is not None and vis_prior.ndim == 2) else vis_prior
            elif features.ndim == 4:
                feats_4d = features
                raw_4d = raw_tracks_3d
                ref_4d = refresh_tracks_3d
                vp_4d = vis_prior.unsqueeze(0) if (vis_prior is not None and vis_prior.ndim == 2) else vis_prior
            else:
                raise ValueError(f"Expected 3D or 4D features tensor, got shape {tuple(features.shape)}")

            bsz, n_pts, t_len, _ = feats_4d.shape
            win = max(16, int(chunk_size))
            if t_len <= win:
                out_full = self.forward(
                    feats_4d.to(target_dev),
                    raw_4d.to(target_dev),
                    refresh_tracks_3d=(ref_4d.to(target_dev) if ref_4d is not None else None),
                    vis_prior=(vp_4d.to(target_dev) if vp_4d is not None else None),
                )
                out_dev = raw_4d.device
                res = {k: v.to(out_dev) for k, v in out_full.items()}
                if squeeze_batch:
                    res = {k: v.squeeze(0) for k, v in res.items()}
                return res

            ov = min(win // 2, max(8, int(getattr(self.cfg, "stream_overlap", 64))))
            stride = max(1, win - ov)
            out_dev = raw_4d.device
            out_dtype = raw_4d.dtype

            acc_3d = torch.zeros((bsz, n_pts, t_len, 3), dtype=torch.float32, device=out_dev)
            acc_delta = torch.zeros((bsz, n_pts, t_len, 3), dtype=torch.float32, device=out_dev)
            acc_alpha = torch.zeros((bsz, n_pts, t_len), dtype=torch.float32, device=out_dev)
            acc_vlog = torch.zeros((bsz, n_pts, t_len), dtype=torch.float32, device=out_dev)
            acc_w = torch.zeros((1, 1, t_len), dtype=torch.float32, device=out_dev)

            starts = list(range(0, max(1, t_len - win + 1), stride))
            if starts[-1] + win < t_len:
                starts.append(max(0, t_len - win))

            for wi, t0 in enumerate(starts):
                t1 = min(t_len, t0 + win)
                tc = t1 - t0
                pred_w = self.forward(
                    feats_4d[:, :, t0:t1].to(target_dev),
                    raw_4d[:, :, t0:t1].to(target_dev),
                    refresh_tracks_3d=(ref_4d[:, :, t0:t1].to(target_dev) if ref_4d is not None else None),
                    vis_prior=(vp_4d[:, :, t0:t1].to(target_dev) if vp_4d is not None else None),
                )
                # Raised-cosine taper on interior overlap edges (flat 1.0 on sequence boundaries)
                w_win = torch.ones((tc,), dtype=torch.float32, device=out_dev)
                if wi > 0 and ov > 1:
                    ramp_l = min(ov, tc)
                    w_win[:ramp_l] *= 0.5 * (
                        1.0 - torch.cos(torch.linspace(0.0, 3.141592653589793, ramp_l, device=out_dev))
                    )
                if wi < len(starts) - 1 and ov > 1:
                    ramp_r = min(ov, tc)
                    w_win[-ramp_r:] *= 0.5 * (
                        1.0 + torch.cos(torch.linspace(0.0, 3.141592653589793, ramp_r, device=out_dev))
                    )
                w_win = w_win.clamp_min(1e-3).view(1, 1, tc)

                acc_3d[:, :, t0:t1] += pred_w["refined_tracks_3d"].float().to(out_dev) * w_win.unsqueeze(-1)
                acc_delta[:, :, t0:t1] += pred_w["delta_xyz"].float().to(out_dev) * w_win.unsqueeze(-1)
                acc_alpha[:, :, t0:t1] += pred_w["anchor_alpha"].float().to(out_dev) * w_win
                acc_vlog[:, :, t0:t1] += pred_w["vis_logit"].float().to(out_dev) * w_win
                acc_w[:, :, t0:t1] += w_win

            w_inv = 1.0 / acc_w.clamp_min(1e-6)
            out_3d = (acc_3d * w_inv.unsqueeze(-1)).to(dtype=out_dtype)
            out_delta = (acc_delta * w_inv.unsqueeze(-1)).to(dtype=out_dtype)
            out_alpha = (acc_alpha * w_inv).to(dtype=out_dtype)
            out_vis_logit = acc_vlog * w_inv
            out_vis = torch.sigmoid(out_vis_logit)
            if squeeze_batch:
                out_3d = out_3d.squeeze(0)
                out_delta = out_delta.squeeze(0)
                out_alpha = out_alpha.squeeze(0)
                out_vis_logit = out_vis_logit.squeeze(0)
                out_vis = out_vis.squeeze(0)
            return {
                "refined_tracks_3d": out_3d,
                "delta_xyz": out_delta,
                "anchor_alpha": out_alpha,
                "vis_logit": out_vis_logit,
                "visibility": out_vis,
            }

        can_stream = (
            self.cfg.causal
            and all(hasattr(tb, "forward_chunk") for tb in self.traj_blocks)
            and all(hasattr(vb, "forward_chunk") for vb in self.vis_blocks)
        )
        if not can_stream:
            return self.forward(
                features.to(target_dev),
                raw_tracks_3d.to(target_dev),
                refresh_tracks_3d=(refresh_tracks_3d.to(target_dev) if refresh_tracks_3d is not None else None),
                vis_prior=(vis_prior.to(target_dev) if vis_prior is not None else None),
            )

        squeeze_batch = features.ndim == 3
        if squeeze_batch:
            feats_4d = features.unsqueeze(0)
            raw_4d = raw_tracks_3d.unsqueeze(0)
            ref_4d = refresh_tracks_3d.unsqueeze(0) if refresh_tracks_3d is not None else None
            vp_4d = vis_prior.unsqueeze(0) if (vis_prior is not None and vis_prior.ndim == 2) else vis_prior
        elif features.ndim == 4:
            feats_4d = features
            raw_4d = raw_tracks_3d
            ref_4d = refresh_tracks_3d
            vp_4d = vis_prior.unsqueeze(0) if (vis_prior is not None and vis_prior.ndim == 2) else vis_prior
        else:
            raise ValueError(f"Expected 3D or 4D features tensor, got shape {tuple(features.shape)}")

        bsz, n_pts, t_len, _ = feats_4d.shape
        d = self.cfg.hidden_dim
        out_dev = raw_4d.device
        out_dtype = raw_4d.dtype

        out_3d = torch.empty((bsz, n_pts, t_len, 3), dtype=out_dtype, device=out_dev)
        out_delta = torch.empty((bsz, n_pts, t_len, 3), dtype=out_dtype, device=out_dev)
        out_alpha = torch.empty((bsz, n_pts, t_len), dtype=out_dtype, device=out_dev)
        out_vis_logit = torch.empty((bsz, n_pts, t_len), dtype=torch.float32, device=out_dev)
        out_vis = torch.empty((bsz, n_pts, t_len), dtype=torch.float32, device=out_dev)

        traj_states: list = [None] * len(self.traj_blocks)
        vis_states: list = [None] * len(self.vis_blocks)
        step = max(1, int(chunk_size))

        for t0 in range(0, t_len, step):
            t1 = min(t_len, t0 + step)
            tc = t1 - t0
            f_c = feats_4d[:, :, t0:t1].to(target_dev, non_blocking=True)
            r_c = raw_4d[:, :, t0:t1].to(target_dev, non_blocking=True)
            rf_c = ref_4d[:, :, t0:t1].to(target_dev, non_blocking=True) if ref_4d is not None else None
            vp_c = vp_4d[:, :, t0:t1].to(target_dev, non_blocking=True) if vp_4d is not None else None

            in_c = (
                self._build_sim3_invariant_inputs(f_c, r_c, rf_c, vp_c)
                if self.scale_invariant_v2
                else f_c
            )
            h = self.in_embed(in_c.reshape(bsz * n_pts, tc, self.in_dim))
            h_traj = h
            h_vis = h
            spatial_vis_c = (
                (vp_c if vp_c is not None else f_c[..., 12])
                if self.scale_invariant_v2
                else f_c[..., 6]
            )

            for l_idx, (tb, vb) in enumerate(zip(self.traj_blocks, self.vis_blocks)):
                h_traj, traj_states[l_idx] = tb.forward_chunk(h_traj, traj_states[l_idx])
                h_vis, vis_states[l_idx] = vb.forward_chunk(h_vis, vis_states[l_idx])
                if self.spatial_couplers is not None:
                    h_traj_4d = h_traj.view(bsz, n_pts, tc, d)
                    h_traj_4d = self.spatial_couplers[l_idx](h_traj_4d, r_c, spatial_vis_c)
                    h_traj = h_traj_4d.reshape(bsz * n_pts, tc, d)

            ref_3d_c, delta_c, alpha_c, vlog_c = self._decode_outputs(
                f_c, r_c, rf_c, h_traj, h_vis, vis_prior_4d=vp_c
            )
            out_3d[:, :, t0:t1] = ref_3d_c.to(out_dev, dtype=out_dtype)
            out_delta[:, :, t0:t1] = delta_c.to(out_dev, dtype=out_dtype)
            out_alpha[:, :, t0:t1] = alpha_c.squeeze(-1).to(out_dev, dtype=out_dtype)
            out_vis_logit[:, :, t0:t1] = vlog_c.to(out_dev, dtype=torch.float32)
            out_vis[:, :, t0:t1] = torch.sigmoid(vlog_c).to(out_dev, dtype=torch.float32)

        if squeeze_batch:
            out_3d = out_3d.squeeze(0)
            out_delta = out_delta.squeeze(0)
            out_alpha = out_alpha.squeeze(0)
            out_vis_logit = out_vis_logit.squeeze(0)
            out_vis = out_vis.squeeze(0)

        return {
            "refined_tracks_3d": out_3d,
            "delta_xyz": out_delta,
            "anchor_alpha": out_alpha,
            "vis_logit": out_vis_logit,
            "visibility": out_vis,
        }


class Tier2RefinerLoss(nn.Module):
    """Huber 3D + 2D reprojection + BCE visibility + chunk-seam smoothness loss (supports 3D & 4D)."""

    def __init__(self, cfg: SSMRefinerConfig):
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        gt_3d: torch.Tensor,
        gt_vis: torch.Tensor,
        valid_mask: torch.Tensor,
        seam_mask: Optional[torch.Tensor] = None,
        camera_poses_w2c: Optional[torch.Tensor] = None,
        intrinsics: Optional[torch.Tensor] = None,
        gt_2d: Optional[torch.Tensor] = None,
        zbuf_diff: Optional[torch.Tensor] = None,
        sample_weight: Optional[torch.Tensor] = None,
        proj_valid_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        pred_3d = pred["refined_tracks_3d"]
        vis_logit = pred["vis_logit"]

        # Flatten leading batch/point dimensions into [M_tracks, T, ...] cleanly
        t_len = pred_3d.shape[-2]
        p3d = pred_3d.reshape(-1, t_len, 3)
        g3d = gt_3d.reshape(-1, t_len, 3)
        vlog = vis_logit.reshape(-1, t_len)
        gvis = gt_vis.reshape(-1, t_len)
        valid = valid_mask.reshape(-1, t_len).bool()
        vis_valid = valid & (gvis > 0.5)

        w_flat: Optional[torch.Tensor] = None
        if sample_weight is not None:
            sw = sample_weight.float()
            if sw.ndim == 0:
                w_flat = sw.view(1, 1).expand_as(vlog)
            elif sw.ndim == 1 and pred_3d.ndim == 4 and sw.shape[0] == pred_3d.shape[0]:
                w_flat = sw.view(pred_3d.shape[0], 1, 1).expand(pred_3d.shape[0], pred_3d.shape[1], t_len).reshape(-1, t_len)
            elif sw.ndim == 1 and sw.shape[0] == p3d.shape[0]:
                w_flat = sw.view(-1, 1).expand(-1, t_len)
            elif sw.ndim == 2 and pred_3d.ndim == 4 and sw.shape == pred_3d.shape[:2]:
                w_flat = sw.unsqueeze(-1).expand(-1, -1, t_len).reshape(-1, t_len)
            else:
                w_flat = sw.reshape(-1, t_len)

        is_v2 = bool(getattr(self.cfg, "scale_invariant_v2", False))
        # Optional reappearance / occlusion-transition boost weighting (directly lifts AJ_3D_reapp & OA_reapp!)
        reapp_boost = float(getattr(self.cfg, "reapp_loss_weight", 1.0)) if is_v2 else 1.0
        if is_v2 and reapp_boost > 1.0 and t_len >= 4:
            gvis_b = gvis > 0.5
            trans = torch.zeros_like(gvis)
            trans[:, 1:] = (gvis_b[:, 1:] != gvis_b[:, :-1]).float()
            # Dilate transition mask by +/- 4 frames so pre-occlusion & post-reappearance frames are emphasized
            trans_dil = F.max_pool1d(trans.unsqueeze(1), kernel_size=9, stride=1, padding=4)[:, 0]
            reapp_w = 1.0 + (reapp_boost - 1.0) * trans_dil
            w_flat = reapp_w if w_flat is None else (w_flat * reapp_w)

        if vis_valid.any():
            depth_norm = g3d.norm(dim=-1, keepdim=True).clamp(min=(1e-4 if is_v2 else 0.5)).detach()
            p3d_norm = p3d[vis_valid] / depth_norm[vis_valid]
            g3d_norm = g3d[vis_valid] / depth_norm[vis_valid]
            if is_v2:
                # Cauchy / log-L1 loss aligned to TAPVid-3D APD_3D buckets (1%, 2%, 4%, 8%, 16%):
                # maximizes precision on accurate points and suppresses 50%+ outlier blur!
                rel_dist = (p3d_norm - g3d_norm).norm(dim=-1)
                el_3d = 0.02 * torch.log1p(rel_dist / 0.02)
                if w_flat is None:
                    loss_3d = el_3d.mean()
                else:
                    wt_3d = w_flat[vis_valid]
                    loss_3d = (el_3d * wt_3d).sum() / wt_3d.sum().clamp_min(1e-6)
            elif w_flat is None:
                loss_3d = F.smooth_l1_loss(p3d_norm, g3d_norm, beta=0.05)
            else:
                el_3d = F.smooth_l1_loss(p3d_norm, g3d_norm, beta=0.05, reduction="none")
                wt_3d = w_flat[vis_valid].unsqueeze(-1)
                loss_3d = (el_3d * wt_3d).sum() / (wt_3d.sum().clamp_min(1e-6) * 3.0)
        else:
            loss_3d = p3d.sum() * 0.0

        loss_reg = p3d.sum() * 0.0
        if "delta_xyz" in pred and valid.any():
            d_flat = pred["delta_xyz"].reshape(-1, t_len, 3)
            d_norm = d_flat[valid] / g3d.norm(dim=-1, keepdim=True).clamp(min=(1e-4 if is_v2 else 0.5)).detach()[valid]
            if w_flat is None:
                loss_reg = 0.02 * d_norm.pow(2).mean()
            else:
                wt_reg = w_flat[valid].unsqueeze(-1)
                loss_reg = 0.02 * (d_norm.pow(2) * wt_reg).sum() / (wt_reg.sum().clamp_min(1e-6) * 3.0)

        if valid.any():
            if is_v2:
                # Jaccard-optimal (AJ_3D-aligned) asymmetric visibility loss:
                #   1. pos_weight=1.5 neutralizes multi-domain occlusion base-rate skew (e.g. 40% vis in Mugen)
                #   2. Differentiable Soft-AJ_3D enforces exact Bayes-optimal 1 : AJ recall/precision trade-off
                #   3. Post-occlusion reappearance recall term prevents OA_reapp collapse on visible recoveries!
                pw = torch.tensor(1.5, device=vlog.device, dtype=vlog.dtype)
                if w_flat is None:
                    loss_bce = F.binary_cross_entropy_with_logits(
                        vlog[valid], gvis[valid].float(), pos_weight=pw
                    )
                else:
                    el_vis = F.binary_cross_entropy_with_logits(
                        vlog[valid], gvis[valid].float(), pos_weight=pw, reduction="none"
                    )
                    wt_vis = w_flat[valid]
                    loss_bce = (el_vis * wt_vis).sum() / wt_vis.sum().clamp_min(1e-6)

                p_vis = torch.sigmoid(vlog)
                y_vis = (gvis > 0.5).float()
                with torch.no_grad():
                    d_norm_all = g3d.norm(dim=-1).clamp(min=1e-4)
                    rel_err_all = (p3d - g3d).norm(dim=-1) / d_norm_all
                    acc_det = torch.zeros_like(rel_err_all)
                    for thr in (0.01, 0.02, 0.04, 0.08, 0.16):
                        acc_det = acc_det + torch.sigmoid((thr - rel_err_all) / (0.25 * thr))
                    acc_det = (acc_det / 5.0).clamp(0.0, 1.0)
                tp_soft = (y_vis * p_vis * acc_det)[valid].sum()
                den_soft = (y_vis + (1.0 - y_vis) * p_vis)[valid].sum().clamp_min(1.0)
                loss_soft_aj = 1.0 - tp_soft / den_soft

                occ_seen = torch.cumsum((valid & (gvis <= 0.5)).long(), dim=1) > 0
                reapp_vis = valid & (gvis > 0.5) & occ_seen
                if reapp_vis.any():
                    loss_reapp_rec = F.binary_cross_entropy_with_logits(
                        vlog[reapp_vis], torch.ones_like(vlog[reapp_vis])
                    )
                else:
                    loss_reapp_rec = vlog.sum() * 0.0

                loss_vis = 0.60 * loss_bce + 0.80 * loss_soft_aj + 0.30 * loss_reapp_rec
            elif w_flat is None:
                loss_vis = F.binary_cross_entropy_with_logits(vlog[valid], gvis[valid].float())
            else:
                el_vis = F.binary_cross_entropy_with_logits(
                    vlog[valid], gvis[valid].float(), reduction="none"
                )
                wt_vis = w_flat[valid]
                loss_vis = (el_vis * wt_vis).sum() / wt_vis.sum().clamp_min(1e-6)
        else:
            loss_vis = vlog.sum() * 0.0

        loss_2d = p3d.sum() * 0.0
        if (
            camera_poses_w2c is not None
            and intrinsics is not None
            and gt_2d is not None
            and vis_valid.any()
        ):
            g2d = gt_2d.reshape(-1, t_len, 2).float()
            w2c = camera_poses_w2c.float()
            intr = intrinsics.float()
            if pred_3d.ndim == 4:
                bsz_l, n_grp = pred_3d.shape[0], pred_3d.shape[1]
                if w2c.ndim == 4 and w2c.shape[0] == bsz_l:
                    w2c = w2c.unsqueeze(1).expand(bsz_l, n_grp, t_len, 4, 4)
                if intr.ndim == 4 and intr.shape[0] == bsz_l:
                    intr = intr.unsqueeze(1).expand(bsz_l, n_grp, t_len, 3, 3)
            elif w2c.ndim == 3:
                w2c = w2c.unsqueeze(0).expand(p3d.shape[0], t_len, 4, 4)
                intr = intr.unsqueeze(0).expand(p3d.shape[0], t_len, 3, 3)
            w2c = w2c.reshape(-1, t_len, 4, 4)
            intr = intr.reshape(-1, t_len, 3, 3)

            p_cam = torch.einsum("btij,btj->bti", w2c[..., :3, :3], p3d.float()) + w2c[..., :3, 3]
            z_pos = p_cam[..., 2] > 0.1
            mask_2d = vis_valid & z_pos & torch.isfinite(g2d).all(dim=-1) & torch.isfinite(p_cam).all(dim=-1)
            if proj_valid_mask is not None:
                pvm = proj_valid_mask.bool()
                if pvm.ndim == 1 and pred_3d.ndim == 4 and pvm.shape[0] == pred_3d.shape[0]:
                    pvm = pvm.view(pred_3d.shape[0], 1, 1).expand(pred_3d.shape[0], pred_3d.shape[1], t_len)
                elif pvm.ndim == 1 and pvm.shape[0] == p3d.shape[0]:
                    pvm = pvm.view(-1, 1).expand(-1, t_len)
                mask_2d = mask_2d & pvm.reshape(-1, t_len)
            if mask_2d.any():
                z = p_cam[..., 2:3].clamp(min=0.1)
                uv_h = torch.einsum("btij,btj->bti", intr, p_cam / z)
                # Normalize pixel error by 100 px so loss_2d (~0.05-0.15) balances cleanly with depth-normalized loss_3d
                uv_pred_n = uv_h[..., :2][mask_2d] / 100.0
                uv_gt_n = g2d[mask_2d] / 100.0
                if w_flat is None:
                    loss_2d = F.smooth_l1_loss(uv_pred_n, uv_gt_n, beta=0.05)
                else:
                    el_2d = F.smooth_l1_loss(uv_pred_n, uv_gt_n, beta=0.05, reduction="none")
                    wt_2d = w_flat[mask_2d].unsqueeze(-1)
                    loss_2d = (el_2d * wt_2d).sum() / (wt_2d.sum().clamp_min(1e-6) * 2.0)

        loss_seam = p3d.sum() * 0.0
        if t_len >= 3:
            accel = p3d[:, 2:] - 2.0 * p3d[:, 1:-1] + p3d[:, :-2]
            if is_v2:
                d_mid = g3d[:, 1:-1].norm(dim=-1, keepdim=True).clamp(min=1e-4).detach()
                accel = accel / d_mid
            accel_valid = valid[:, 2:] & valid[:, 1:-1] & valid[:, :-2]
            if seam_mask is not None:
                sm = seam_mask.reshape(-1, t_len)
                accel_valid = accel_valid & sm[:, 1:-1].bool()
            if accel_valid.any():
                if w_flat is None:
                    loss_seam = accel[accel_valid].pow(2).mean()
                else:
                    wt_seam = w_flat[:, 1:-1][accel_valid].unsqueeze(-1)
                    loss_seam = (accel[accel_valid].pow(2) * wt_seam).sum() / (wt_seam.sum().clamp_min(1e-6) * 3.0)

        loss_zbuf_phys = vlog.sum() * 0.0
        if zbuf_diff is not None and valid.any():
            zdiff = zbuf_diff.reshape(-1, t_len).float()
            fin_z = torch.isfinite(zdiff)
            tau = float(getattr(self.cfg, "zbuf_rel_tau", 0.04)) if is_v2 else float(self.cfg.zbuffer_tau)
            occ_phys = valid & fin_z & (zdiff > (2.5 if is_v2 else 2.0) * tau)
            if is_v2:
                occ_phys = occ_phys & (gvis < 0.25)
            surf_phys = valid & fin_z & (zdiff.abs() < 0.5 * tau) & (gvis > 0.75)
            parts = []
            if occ_phys.any():
                parts.append(
                    F.binary_cross_entropy_with_logits(vlog[occ_phys], torch.zeros_like(vlog[occ_phys]))
                )
            if surf_phys.any():
                parts.append(
                    F.binary_cross_entropy_with_logits(vlog[surf_phys], torch.ones_like(vlog[surf_phys]))
                )
            if parts:
                loss_zbuf_phys = sum(parts) / len(parts)

        total = (
            self.cfg.loss_w_3d * loss_3d
            + self.cfg.loss_w_2d * loss_2d
            + self.cfg.loss_w_vis * loss_vis
            + self.cfg.loss_w_seam * loss_seam
            + float(getattr(self.cfg, "loss_w_zbuf", 0.15)) * loss_zbuf_phys
            + loss_reg
        )
        metrics = {
            "loss_total": float(total.detach().item()),
            "loss_3d": float(loss_3d.detach().item()),
            "loss_2d": float(loss_2d.detach().item()),
            "loss_vis": float(loss_vis.detach().item()),
            "loss_seam": float(loss_seam.detach().item()),
            "loss_zbuf": float(loss_zbuf_phys.detach().item()),
        }
        return total, metrics
