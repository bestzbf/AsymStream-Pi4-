"""Dynamic-masked Dual-Anchor Sim(3) Huber-IRLS stitcher, Lie-group maps, and LM pose-graph optimizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation, Slerp

from ..config import Sim3Config


def _skew(w: np.ndarray) -> np.ndarray:
    wx, wy, wz = float(w[0]), float(w[1]), float(w[2])
    return np.array([[0.0, -wz, wy], [wz, 0.0, -wx], [-wy, wx, 0.0]], dtype=np.float64)


def _sim3_left_jacobian(omega: np.ndarray, sigma: float) -> np.ndarray:
    """Exact integral W(w, s) = int_0^1 exp(sigma*t) exp(t * [w]_x) dt for Sim(3)."""
    theta = float(np.linalg.norm(omega))
    w_hat = _skew(omega)
    w_hat2 = w_hat @ w_hat
    exp_s = float(np.exp(np.clip(sigma, -20.0, 20.0)))

    if abs(sigma) < 1e-6:
        c0 = 1.0 + 0.5 * sigma + (sigma ** 2) / 6.0
        m1 = 0.5 + sigma / 3.0 + (sigma ** 2) / 8.0
        m2 = 1.0 / 6.0 + sigma / 8.0 + (sigma ** 2) / 20.0
    else:
        c0 = (exp_s - 1.0) / sigma
        m1 = ((sigma - 1.0) * exp_s + 1.0) / (sigma ** 2)
        m2 = (((sigma ** 2) - 2.0 * sigma + 2.0) * exp_s - 2.0) / (2.0 * (sigma ** 3))

    if theta < 1e-5:
        t2 = theta ** 2
        c1 = m1 - t2 * (m2 / 3.0)
        c2 = m2
    elif abs(sigma) < 1e-6:
        c1 = (1.0 - np.cos(theta)) / (theta ** 2)
        c2 = (theta - np.sin(theta)) / (theta ** 3)
    else:
        denom = sigma ** 2 + theta ** 2
        sin_t = float(np.sin(theta))
        cos_t = float(np.cos(theta))
        i_sin = (exp_s * (sigma * sin_t - theta * cos_t) + theta) / denom
        i_cos = (exp_s * (sigma * cos_t + theta * sin_t) - sigma) / denom
        c1 = i_sin / theta
        c2 = (c0 - i_cos) / (theta ** 2)

    return c0 * np.eye(3, dtype=np.float64) + c1 * w_hat + c2 * w_hat2


@dataclass
class Sim3Transform:
    """Similarity transform x_global = scale * R @ x_local + t."""

    scale: float
    rotation: np.ndarray  # [3, 3]
    translation: np.ndarray  # [3]

    @classmethod
    def identity(cls) -> "Sim3Transform":
        return cls(
            scale=1.0,
            rotation=np.eye(3, dtype=np.float64),
            translation=np.zeros(3, dtype=np.float64),
        )

    def inverse(self) -> "Sim3Transform":
        s_inv = 1.0 / max(float(self.scale), 1e-12)
        r_inv = np.asarray(self.rotation, dtype=np.float64).T
        t_inv = -s_inv * (r_inv @ np.asarray(self.translation, dtype=np.float64))
        return Sim3Transform(scale=s_inv, rotation=r_inv, translation=t_inv)

    def compose(self, other: "Sim3Transform") -> "Sim3Transform":
        """Group product self o other so (self o other)(x) = self(other(x))."""
        s1 = float(self.scale)
        r1 = np.asarray(self.rotation, dtype=np.float64)
        t1 = np.asarray(self.translation, dtype=np.float64)
        s2 = float(other.scale)
        r2 = np.asarray(other.rotation, dtype=np.float64)
        t2 = np.asarray(other.translation, dtype=np.float64)
        return Sim3Transform(
            scale=s1 * s2,
            rotation=r1 @ r2,
            translation=s1 * (r1 @ t2) + t1,
        )

    def to_matrix(self) -> np.ndarray:
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = float(self.scale) * np.asarray(self.rotation, dtype=np.float64)
        mat[:3, 3] = np.asarray(self.translation, dtype=np.float64)
        return mat

    def apply_points(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        return self.scale * (pts @ self.rotation.T) + self.translation

    def apply_camera_poses(self, c2w: np.ndarray) -> np.ndarray:
        """Transform camera-to-world [..., 4, 4] matrices into global world coordinates."""
        poses = np.asarray(c2w, dtype=np.float64).copy()
        poses[..., :3, :3] = self.rotation @ poses[..., :3, :3]
        poses[..., :3, 3] = self.scale * (poses[..., :3, 3] @ self.rotation.T) + self.translation
        return poses


def sim3_exp(xi: np.ndarray) -> Sim3Transform:
    """Exponential map sim(3) [v(3), w(3), sigma(1)] -> Sim3Transform."""
    xi = np.asarray(xi, dtype=np.float64).reshape(7)
    upsilon = xi[:3]
    omega = xi[3:6]
    sigma = float(xi[6])
    scale = float(np.exp(np.clip(sigma, -20.0, 20.0)))
    rot = Rotation.from_rotvec(omega).as_matrix()
    w_mat = _sim3_left_jacobian(omega, sigma)
    trans = w_mat @ upsilon
    return Sim3Transform(scale=scale, rotation=rot, translation=trans)


def sim3_log(tf: Sim3Transform) -> np.ndarray:
    """Logarithm map Sim3Transform -> sim(3) [v(3), w(3), sigma(1)]."""
    sigma = float(np.log(max(float(tf.scale), 1e-12)))
    rot = np.asarray(tf.rotation, dtype=np.float64)
    # Orthogonalize via SVD in case accumulated matrix products drifted numerically
    u, _, vt = np.linalg.svd(rot)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1.0
    rot_orth = u @ vt
    omega = Rotation.from_matrix(rot_orth).as_rotvec()
    w_mat = _sim3_left_jacobian(omega, sigma)
    upsilon = np.linalg.solve(w_mat, np.asarray(tf.translation, dtype=np.float64))
    return np.concatenate((upsilon, omega, np.array([sigma], dtype=np.float64)))


@dataclass
class Sim3Edge:
    """Relative Sim(3) constraint between chunk node i and node j: T_j ~= T_i o rel_sim3."""

    src: int
    dst: int
    rel_sim3: Sim3Transform
    weight: float = 1.0


class Sim3PoseGraphOptimizer:
    """VGGT-Long-inspired pure-Python sparse Levenberg-Marquardt Sim(3) pose-graph optimizer."""

    def __init__(self, max_iters: int = 15, huber_delta: float = 0.05, lambda_init: float = 1e-3):
        self.max_iters = int(max_iters)
        self.huber_delta = float(huber_delta)
        self.lambda_init = float(lambda_init)

    @staticmethod
    def _edge_residual(nodes: Sequence[Sim3Transform], edge: Sim3Edge) -> np.ndarray:
        t_i = nodes[edge.src]
        t_j = nodes[edge.dst]
        err = edge.rel_sim3.inverse().compose(t_i.inverse()).compose(t_j)
        return sim3_log(err)

    def _compute_cost(self, nodes: Sequence[Sim3Transform], edges: Sequence[Sim3Edge]) -> float:
        total = 0.0
        w_sum = 0.0
        for edge in edges:
            r = self._edge_residual(nodes, edge)
            r_norm = float(np.linalg.norm(r))
            huber = 1.0 if r_norm <= self.huber_delta else self.huber_delta / max(r_norm, 1e-8)
            w = float(edge.weight) * huber
            total += w * float(np.dot(r, r))
            w_sum += max(w, 1e-8)
        return total / max(w_sum, 1e-8)

    def optimize(
        self,
        init_nodes: Sequence[Sim3Transform],
        edges: Sequence[Sim3Edge],
    ) -> Tuple[List[Sim3Transform], Dict[str, float]]:
        """Optimize chunk world transforms [T_0, ..., T_{N-1}] keeping node 0 fixed."""
        n_nodes = len(init_nodes)
        nodes = [
            Sim3Transform(
                scale=float(n.scale),
                rotation=np.array(n.rotation, dtype=np.float64, copy=True),
                translation=np.array(n.translation, dtype=np.float64, copy=True),
            )
            for n in init_nodes
        ]
        valid_edges = [e for e in edges if 0 <= e.src < n_nodes and 0 <= e.dst < n_nodes and e.src != e.dst]
        if n_nodes < 2 or not valid_edges:
            return nodes, {"init_cost": 0.0, "final_cost": 0.0, "iters": 0.0}

        init_cost = self._compute_cost(nodes, valid_edges)
        cur_cost = init_cost
        lmbda = self.lambda_init
        eps_fd = 1e-5
        iters_done = 0

        for it in range(self.max_iters):
            iters_done = it + 1
            rows: List[int] = []
            cols: List[int] = []
            data: List[float] = []
            rhs_blocks: List[np.ndarray] = []

            for e_idx, edge in enumerate(valid_edges):
                r0 = self._edge_residual(nodes, edge)
                r_norm = float(np.linalg.norm(r0))
                huber = 1.0 if r_norm <= self.huber_delta else self.huber_delta / max(r_norm, 1e-8)
                w_sqrt = float(np.sqrt(max(edge.weight * huber, 1e-12)))
                rhs_blocks.append(w_sqrt * r0)

                # Gauge-fix node 0: only populate columns for node indices >= 1
                for node_id in (edge.src, edge.dst):
                    if node_id == 0:
                        continue
                    orig = nodes[node_id]
                    jac = np.zeros((7, 7), dtype=np.float64)
                    for k in range(7):
                        d_plus = np.zeros(7, dtype=np.float64)
                        d_plus[k] = eps_fd
                        d_minus = np.zeros(7, dtype=np.float64)
                        d_minus[k] = -eps_fd

                        nodes[node_id] = orig.compose(sim3_exp(d_plus))
                        rp = self._edge_residual(nodes, edge)
                        nodes[node_id] = orig.compose(sim3_exp(d_minus))
                        rm = self._edge_residual(nodes, edge)
                        jac[:, k] = (rp - rm) / (2.0 * eps_fd)
                    nodes[node_id] = orig

                    jac_w = w_sqrt * jac
                    col_base = (node_id - 1) * 7
                    row_base = e_idx * 7
                    for rr in range(7):
                        for cc in range(7):
                            val = float(jac_w[rr, cc])
                            if abs(val) > 1e-14:
                                rows.append(row_base + rr)
                                cols.append(col_base + cc)
                                data.append(val)

            n_vars = (n_nodes - 1) * 7
            n_res = len(valid_edges) * 7
            j_mat = coo_matrix((data, (rows, cols)), shape=(n_res, n_vars)).tocsc()
            r_vec = np.concatenate(rhs_blocks, axis=0)

            h_mat = j_mat.T @ j_mat
            diag = h_mat.diagonal()
            h_damped = h_mat.copy().tolil()
            h_damped.setdiag(diag * (1.0 + lmbda) + 1e-8)
            g_vec = -(j_mat.T @ r_vec)

            try:
                delta = spsolve(h_damped.tocsc(), g_vec)
            except Exception:
                break

            if not np.isfinite(delta).all():
                lmbda *= 4.0
                continue

            trial = [nodes[0]]
            for nid in range(1, n_nodes):
                xi_i = delta[(nid - 1) * 7 : nid * 7]
                trial.append(nodes[nid].compose(sim3_exp(xi_i)))

            new_cost = self._compute_cost(trial, valid_edges)
            if new_cost < cur_cost:
                rel_impr = (cur_cost - new_cost) / max(cur_cost, 1e-12)
                nodes = trial
                cur_cost = new_cost
                lmbda = max(lmbda * 0.5, 1e-7)
                if cur_cost < 1e-12 or rel_impr < 1e-5:
                    break
            else:
                lmbda *= 2.5
                if lmbda > 1e6:
                    break

        return nodes, {
            "init_cost": float(init_cost),
            "final_cost": float(cur_cost),
            "iters": float(iters_done),
        }


def solve_weighted_sim3(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
    fix_scale: bool = False,
) -> Sim3Transform:
    """Weighted Umeyama Sim(3) alignment minimizing sum_i w_i ||s R src_i + t - dst_i||^2."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if src.shape[0] < 3:
        return Sim3Transform.identity()

    if weights is None:
        w = np.ones(src.shape[0], dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64).clip(min=0.0)

    w_sum = float(w.sum())
    if w_sum <= 1e-12:
        return Sim3Transform.identity()
    wn = w / w_sum

    mu_s = (wn[:, None] * src).sum(axis=0)
    mu_d = (wn[:, None] * dst).sum(axis=0)
    sc = src - mu_s
    dc = dst - mu_d

    cov = (dc * wn[:, None]).T @ sc
    u, singular_vals, vt = np.linalg.svd(cov)
    d_sign = np.ones(3, dtype=np.float64)
    if np.linalg.det(u @ vt) < 0:
        d_sign[-1] = -1.0
    rot = u @ np.diag(d_sign) @ vt

    if fix_scale:
        scale = 1.0
    else:
        var_s = float((wn * np.sum(sc ** 2, axis=1)).sum())
        if var_s <= 1e-12:
            scale = 1.0
        else:
            scale = float(np.sum(singular_vals * d_sign) / var_s)
            scale = float(np.clip(scale, 1e-3, 1e3))

    trans = mu_d - scale * (rot @ mu_s)
    return Sim3Transform(scale=scale, rotation=rot, translation=trans)


def compute_salad_root_scale(
    chunk_root_pts: np.ndarray,
    global_root_pts: np.ndarray,
    chunk_conf: np.ndarray,
    global_conf: np.ndarray,
    chunk_dyn: Optional[np.ndarray] = None,
    global_dyn: Optional[np.ndarray] = None,
    tau_motion: float = 0.35,
) -> Tuple[Optional[float], float]:
    """SALAD-inspired Fixed-Root Scale Anchoring ratio over shared static root points."""
    src = np.asarray(chunk_root_pts, dtype=np.float64).reshape(-1, 3)
    dst = np.asarray(global_root_pts, dtype=np.float64).reshape(-1, 3)
    c_src = np.asarray(chunk_conf, dtype=np.float64).reshape(-1)
    c_dst = np.asarray(global_conf, dtype=np.float64).reshape(-1)
    valid = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1) & (c_src > 0.15) & (c_dst > 0.15)
    if valid.sum() < 32:
        return None, 0.0

    if chunk_dyn is not None:
        d_src = np.asarray(chunk_dyn, dtype=np.float64).reshape(-1)
        d = np.maximum(d_src, np.asarray(global_dyn, dtype=np.float64).reshape(-1)) if global_dyn is not None else d_src
        stat = valid & (d < tau_motion)
        static_ratio = float(stat.sum() / max(1, int(valid.sum())))
    else:
        stat = valid
        static_ratio = 1.0

    if stat.sum() < 32:
        return None, static_ratio

    p_sub = src[stat]
    p_ref = dst[stat]
    r_sub = np.linalg.norm(p_sub - np.median(p_sub, axis=0, keepdims=True), axis=1)
    r_ref = np.linalg.norm(p_ref - np.median(p_ref, axis=0, keepdims=True), axis=1)
    keep = r_sub > 1e-4
    if keep.sum() < 32:
        return None, static_ratio
    med_sub = float(np.median(r_sub[keep]))
    med_ref = float(np.median(r_ref[keep]))
    if med_sub < 1e-5 or med_ref < 1e-5:
        return None, static_ratio
    return float(med_ref / med_sub), static_ratio


class DynamicMaskedSim3Stitcher:
    """Aligns chunk world pointmaps to the global coordinate frame via Huber-IRLS Sim(3)."""

    def __init__(self, cfg: Sim3Config):
        self.cfg = cfg

    def align_chunk(
        self,
        chunk_world_pts: np.ndarray,
        global_world_pts: np.ndarray,
        chunk_geo_conf: np.ndarray,
        global_geo_conf: np.ndarray,
        chunk_dyn_mask: Optional[np.ndarray] = None,
        global_dyn_mask: Optional[np.ndarray] = None,
        max_samples: int = 50000,
        scale_anchor_target: Optional[float] = None,
        scale_anchor_weight: float = 0.0,
    ) -> Tuple[Sim3Transform, Dict[str, float]]:
        """Estimate Sim(3) from shared frames (O_k U M_stat) with dynamic masking and scale prior."""
        src = chunk_world_pts.reshape(-1, 3).astype(np.float64)
        dst = global_world_pts.reshape(-1, 3).astype(np.float64)
        c_src = chunk_geo_conf.reshape(-1).astype(np.float64)
        c_dst = global_geo_conf.reshape(-1).astype(np.float64)

        valid = np.isfinite(src).all(axis=1) & np.isfinite(dst).all(axis=1)
        if valid.sum() < 16:
            return Sim3Transform.identity(), {"static_ratio": 0.0, "num_inliers": 0.0, "scale": 1.0}

        if self.cfg.mode == "naive_full_pixel" or chunk_dyn_mask is None:
            base_w = np.sqrt(np.clip(c_src * c_dst, 1e-6, 1.0))
            static_ratio = 1.0
        else:
            dyn_s = chunk_dyn_mask.reshape(-1).astype(np.float64)
            if global_dyn_mask is not None:
                dyn = np.maximum(dyn_s, global_dyn_mask.reshape(-1).astype(np.float64))
            else:
                dyn = dyn_s
            is_static = (dyn < self.cfg.tau_motion) & valid
            static_ratio = float(is_static.sum() / max(1, int(valid.sum())))
            if static_ratio < self.cfg.min_static_ratio:
                base_w = np.clip(1.0 - dyn, 0.05, 1.0) * np.sqrt(np.clip(c_src * c_dst, 1e-6, 1.0))
            else:
                base_w = (
                    is_static.astype(np.float64)
                    * (1.0 - dyn)
                    * np.clip(c_src * c_dst, 1e-6, 1.0)
                )

        keep = valid & (base_w > 1e-8)
        if keep.sum() < 16:
            return Sim3Transform.identity(), {"static_ratio": static_ratio, "num_inliers": 0.0, "scale": 1.0}

        src_k = src[keep]
        dst_k = dst[keep]
        w_k = base_w[keep]

        if src_k.shape[0] > max_samples:
            rng = np.random.default_rng(0)
            sel = rng.choice(src_k.shape[0], size=max_samples, replace=False)
            src_k, dst_k, w_k = src_k[sel], dst_k[sel], w_k[sel]

        fix_scale = (
            self.cfg.mode == "masked_dual_anchor"
            and static_ratio < self.cfg.min_static_ratio
        )
        transform = solve_weighted_sim3(src_k, dst_k, w_k, fix_scale=fix_scale)

        use_salad_anchor = (
            not fix_scale
            and scale_anchor_target is not None
            and float(scale_anchor_target) > 1e-5
            and scale_anchor_weight > 0.0
            and static_ratio >= self.cfg.salad_min_static_ratio
        )
        w_anchor = float(np.clip(scale_anchor_weight, 0.0, 0.9)) if use_salad_anchor else 0.0

        delta = self.cfg.huber_delta
        for _ in range(max(1, self.cfg.irls_iters)):
            pred = transform.apply_points(src_k)
            res = np.linalg.norm(pred - dst_k, axis=1)
            huber = np.where(res <= delta, 1.0, delta / np.maximum(res, 1e-8))
            transform = solve_weighted_sim3(src_k, dst_k, w_k * huber, fix_scale=fix_scale)
            s_log = float(np.log(max(transform.scale, 1e-6)))
            if not fix_scale and self.cfg.mode == "masked_dual_anchor" and self.cfg.lambda_scale_prior > 0:
                damp = 1.0 / (1.0 + self.cfg.lambda_scale_prior * (1.0 - static_ratio))
                s_log = damp * s_log
            if use_salad_anchor:
                assert scale_anchor_target is not None
                s_log = (1.0 - w_anchor) * s_log + w_anchor * float(np.log(float(scale_anchor_target)))
            if (not fix_scale and self.cfg.mode == "masked_dual_anchor" and self.cfg.lambda_scale_prior > 0) or use_salad_anchor:
                s_reg = float(np.exp(s_log))
                mu_s = np.average(src_k, axis=0, weights=w_k * huber)
                mu_d = np.average(dst_k, axis=0, weights=w_k * huber)
                transform = Sim3Transform(
                    scale=s_reg,
                    rotation=transform.rotation,
                    translation=mu_d - s_reg * (transform.rotation @ mu_s),
                )

        final_res = np.linalg.norm(transform.apply_points(src_k) - dst_k, axis=1)
        stats = {
            "static_ratio": static_ratio,
            "num_inliers": float((final_res < 3.0 * delta).sum()),
            "scale": float(transform.scale),
            "median_residual": float(np.median(final_res)),
        }
        return transform, stats


def interpolate_poses_se3(
    key_indices: np.ndarray,
    key_poses: np.ndarray,
    total_frames: int,
) -> np.ndarray:
    """Interpolate [K, 4, 4] camera-to-world poses to [T, 4, 4] via SLERP + linear translation."""
    key_indices = np.asarray(key_indices, dtype=np.float64)
    key_poses = np.asarray(key_poses, dtype=np.float64)
    if len(key_indices) == 1:
        return np.repeat(key_poses[:1], total_frames, axis=0)

    target_t = np.clip(np.arange(total_frames, dtype=np.float64), key_indices[0], key_indices[-1])
    rots = Rotation.from_matrix(key_poses[:, :3, :3])
    slerp = Slerp(key_indices, rots)
    interp_rots = slerp(target_t).as_matrix()

    out = np.repeat(np.eye(4, dtype=np.float64)[None], total_frames, axis=0)
    out[:, :3, :3] = interp_rots
    for ax in range(3):
        out[:, ax, 3] = np.interp(target_t, key_indices, key_poses[:, ax, 3])
    return out


def interpolate_sim3_keyframes(
    total_frames: int,
    keyframe_indices: Sequence[int],
    keyframe_deltas: Sequence[Sim3Transform],
) -> List[Sim3Transform]:
    """Geodesically interpolate Sim(3) correction transforms across [0, total_frames)."""
    if total_frames <= 0:
        return []
    if not keyframe_indices or len(keyframe_indices) != len(keyframe_deltas):
        return [Sim3Transform.identity() for _ in range(total_frames)]

    pairs = sorted(zip([int(k) for k in keyframe_indices], keyframe_deltas), key=lambda x: x[0])
    kf_idx = [p[0] for p in pairs]
    kf_del = [p[1] for p in pairs]
    if len(kf_idx) == 1:
        return [kf_del[0] for _ in range(total_frames)]

    seg_logs = [sim3_log(kf_del[j].inverse().compose(kf_del[j + 1])) for j in range(len(kf_idx) - 1)]
    out: List[Sim3Transform] = []
    seg = 0
    n_seg = len(seg_logs)
    for t in range(total_frames):
        if t <= kf_idx[0]:
            out.append(kf_del[0])
            continue
        if t >= kf_idx[-1]:
            out.append(kf_del[-1])
            continue
        while seg + 1 < n_seg and t > kf_idx[seg + 1]:
            seg += 1
        t0, t1 = kf_idx[seg], kf_idx[seg + 1]
        if t1 <= t0:
            out.append(kf_del[seg])
        elif t == t0:
            out.append(kf_del[seg])
        elif t == t1:
            out.append(kf_del[seg + 1])
        else:
            w = float(t - t0) / float(t1 - t0)
            out.append(kf_del[seg].compose(sim3_exp(w * seg_logs[seg])))
    return out
