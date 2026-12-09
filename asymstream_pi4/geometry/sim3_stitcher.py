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


def _orth_rot(rot: np.ndarray) -> np.ndarray:
    """Project a 3x3 matrix onto SO(3) via SVD to guard against fp32 numerical drift."""
    u, _, vt = np.linalg.svd(np.asarray(rot, dtype=np.float64))
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1.0
    return u @ vt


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
    info_diag: Optional[np.ndarray] = None  # [7] anisotropic prec [tx, ty, tz, rx, ry, rz, s]
    quality: float = 1.0
    is_loop: Optional[bool] = None

    def edge_is_loop(self) -> bool:
        if self.is_loop is not None:
            return bool(self.is_loop)
        return abs(int(self.dst) - int(self.src)) > 1


class Sim3PoseGraphOptimizer:
    """Sparse Levenberg-Marquardt Sim(3) pose-graph optimizer with optional anisotropic GNC-TLS."""

    def __init__(
        self,
        max_iters: int = 15,
        huber_delta: float = 0.05,
        lambda_init: float = 1e-3,
        normalize_translation: bool = False,
        robust_kernel: str = "huber",
        gnc_cbar: float = 0.12,
        gnc_stages: int = 8,
    ):
        self.max_iters = int(max_iters)
        self.huber_delta = float(huber_delta)
        self.lambda_init = float(lambda_init)
        self.normalize_translation = bool(normalize_translation)
        self.robust_kernel = str(robust_kernel or "huber")
        self.gnc_cbar = max(float(gnc_cbar), 1e-3)
        self.gnc_stages = max(1, int(gnc_stages))
        self._eff_trans_norm = 1.0

    @staticmethod
    def _edge_prec_sqrt(edge: Sim3Edge) -> np.ndarray:
        if edge.info_diag is None:
            return np.ones(7, dtype=np.float64)
        prec = np.clip(np.asarray(edge.info_diag, dtype=np.float64).reshape(-1), 1e-4, 1e4)
        if prec.shape[0] != 7:
            return np.ones(7, dtype=np.float64)
        return np.sqrt(prec)

    def _edge_residual(self, nodes: Sequence[Sim3Transform], edge: Sim3Edge) -> np.ndarray:
        t_i = nodes[edge.src]
        t_j = nodes[edge.dst]
        err = edge.rel_sim3.inverse().compose(t_i.inverse()).compose(t_j)
        r = sim3_log(err)
        if self.normalize_translation and self._eff_trans_norm > 0.0:
            r = r.copy()
            r[:3] /= self._eff_trans_norm
        return r

    def _edge_robust_weight(
        self,
        nodes: Sequence[Sim3Transform],
        edge: Sim3Edge,
        fixed_loop_weight: Optional[float] = None,
        r0_pre: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        r0 = self._edge_residual(nodes, edge) if r0_pre is None else r0_pre
        p_sqrt = self._edge_prec_sqrt(edge)
        if fixed_loop_weight is not None:
            # GNC-TLS mode: loop edges use annealed TLS weight; sequential edges stay quadratic L2
            # so unclipped outlier loops at Stage 0 cannot snap the odometry chain.
            rob_w = float(max(fixed_loop_weight, 0.0)) if edge.edge_is_loop() else 1.0
        else:
            r_norm = float(np.linalg.norm(p_sqrt * r0))
            rob_w = 1.0 if r_norm <= self.huber_delta else self.huber_delta / max(r_norm, 1e-8)
        return r0, p_sqrt, float(edge.weight) * rob_w

    def _compute_cost(
        self,
        nodes: Sequence[Sim3Transform],
        edges: Sequence[Sim3Edge],
        loop_weights: Optional[Sequence[float]] = None,
        edge_rel_invs: Optional[Sequence[Sim3Transform]] = None,
        node_invs: Optional[Sequence[Sim3Transform]] = None,
    ) -> float:
        total = 0.0
        w_sum = 0.0
        use_fast = edge_rel_invs is not None and node_invs is not None
        for e_idx, edge in enumerate(edges):
            lw = loop_weights[e_idx] if loop_weights is not None else None
            r0_pre = None
            if use_fast:
                err = edge_rel_invs[e_idx].compose(node_invs[edge.src]).compose(nodes[edge.dst])
                r0_pre = sim3_log(err)
                if self.normalize_translation and self._eff_trans_norm > 0.0:
                    r0_pre = r0_pre.copy()
                    r0_pre[:3] /= self._eff_trans_norm
            r0, p_sqrt, w = self._edge_robust_weight(nodes, edge, fixed_loop_weight=lw, r0_pre=r0_pre)
            rp = p_sqrt * r0
            total += w * float(np.dot(rp, rp))
            w_sum += max(w, 1e-8)
        return total / max(w_sum, 1e-8)

    def _run_lm_inner(
        self,
        nodes: List[Sim3Transform],
        valid_edges: Sequence[Sim3Edge],
        max_iters: int,
        loop_weights: Optional[Sequence[float]] = None,
        edge_rel_invs: Optional[Sequence[Sim3Transform]] = None,
    ) -> Tuple[List[Sim3Transform], float, int]:
        n_nodes = len(nodes)
        rel_invs = edge_rel_invs if edge_rel_invs is not None else [e.rel_sim3.inverse() for e in valid_edges]
        node_invs = [n.inverse() for n in nodes]
        cur_cost = self._compute_cost(
            nodes, valid_edges, loop_weights=loop_weights, edge_rel_invs=rel_invs, node_invs=node_invs
        )
        lmbda = self.lambda_init
        eps_fd = 1e-6
        basis_fwd = []
        for k in range(7):
            dk = np.zeros(7, dtype=np.float64)
            dk[k] = eps_fd
            basis_fwd.append(sim3_exp(dk))
        inv_basis_fwd = [b.inverse() for b in basis_fwd]
        iters_done = 0

        for it in range(max_iters):
            iters_done = it + 1
            rows: List[int] = []
            cols: List[int] = []
            data: List[float] = []
            rhs_blocks: List[np.ndarray] = []

            for e_idx, edge in enumerate(valid_edges):
                lw = loop_weights[e_idx] if loop_weights is not None else None
                rel_inv = rel_invs[e_idx]
                t_i_inv = node_invs[edge.src]
                t_j = nodes[edge.dst]
                r0 = sim3_log(rel_inv.compose(t_i_inv).compose(t_j))
                if self.normalize_translation and self._eff_trans_norm > 0.0:
                    r0[:3] /= self._eff_trans_norm
                r0, p_sqrt, w_total = self._edge_robust_weight(nodes, edge, fixed_loop_weight=lw, r0_pre=r0)
                w_vec = float(np.sqrt(max(w_total, 1e-12))) * p_sqrt
                rhs_blocks.append(w_vec * r0)
                if w_total <= 1e-10:
                    continue

                # Gauge-fix node 0: 1-sided cached forward differences (~4x faster than 2-sided naive)
                for node_id in (edge.src, edge.dst):
                    if node_id == 0:
                        continue
                    jac = np.empty((7, 7), dtype=np.float64)
                    if node_id == edge.dst:
                        base_err = rel_inv.compose(t_i_inv).compose(t_j)
                        for k in range(7):
                            rp = sim3_log(base_err.compose(basis_fwd[k]))
                            if self.normalize_translation and self._eff_trans_norm > 0.0:
                                rp[:3] /= self._eff_trans_norm
                            jac[:, k] = (rp - r0) / eps_fd
                    else:
                        for k in range(7):
                            # (orig o basis_k)^{-1} = basis_k^{-1} o orig^{-1}
                            rp = sim3_log(rel_inv.compose(inv_basis_fwd[k]).compose(t_i_inv).compose(t_j))
                            if self.normalize_translation and self._eff_trans_norm > 0.0:
                                rp[:3] /= self._eff_trans_norm
                            jac[:, k] = (rp - r0) / eps_fd

                    jac_w = w_vec[:, None] * jac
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
            trial_invs = [n.inverse() for n in trial]

            new_cost = self._compute_cost(
                trial, valid_edges, loop_weights=loop_weights, edge_rel_invs=rel_invs, node_invs=trial_invs
            )
            if new_cost < cur_cost:
                rel_impr = (cur_cost - new_cost) / max(cur_cost, 1e-12)
                nodes = trial
                node_invs = trial_invs
                cur_cost = new_cost
                lmbda = max(lmbda * 0.5, 1e-7)
                if cur_cost < 1e-12 or rel_impr < 1e-5:
                    break
            else:
                lmbda *= 2.5
                if lmbda > 1e6:
                    break

        return nodes, cur_cost, iters_done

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
            return nodes, {"init_cost": 0.0, "final_cost": 0.0, "iters": 0.0, "gnc_inlier_loops": 0.0}

        if self.normalize_translation:
            seq_steps = [
                float(np.linalg.norm(e.rel_sim3.translation))
                for e in valid_edges
                if abs(e.dst - e.src) == 1
            ]
            if not seq_steps:
                seq_steps = [float(np.linalg.norm(e.rel_sim3.translation)) for e in valid_edges]
            med_step = float(np.median(seq_steps)) if seq_steps else 1.0
            self._eff_trans_norm = max(med_step, 0.25)
        else:
            self._eff_trans_norm = 1.0

        rel_invs = [e.rel_sim3.inverse() for e in valid_edges]
        loop_indices = [i for i, e in enumerate(valid_edges) if e.edge_is_loop()]
        if self.robust_kernel == "gnc_tls" and loop_indices:
            c2 = self.gnc_cbar ** 2
            init_r2 = []
            tls_w = [1.0 for _ in valid_edges]
            for li in loop_indices:
                e = valid_edges[li]
                rp = self._edge_prec_sqrt(e) * self._edge_residual(nodes, e)
                r2_i = float(np.dot(rp, rp))
                init_r2.append(r2_i)
                # Gentle Huber warm-damping before Stage 0 prevents massive aliased outliers
                # from pulling the graph away from true loops before the first TLS update.
                r_n = float(np.sqrt(max(r2_i, 0.0)))
                tls_w[li] = min(1.0, (4.0 * self.gnc_cbar) / max(r_n, 1e-6))
            max_r2 = max(init_r2) if init_r2 else c2
            mu = float(np.clip(c2 / max(2.0 * max_r2 - c2, c2), 1e-4, 0.25))
            mu_growth = float(max(1.5, (50.0 / mu) ** (1.0 / max(1, self.gnc_stages - 1))))
            init_cost = self._compute_cost(nodes, valid_edges, loop_weights=tls_w)
            inner_iters = max(3, self.max_iters // 3)
            total_iters = 0
            cur_cost = init_cost
            for _st in range(self.gnc_stages):
                nodes, cur_cost, it_s = self._run_lm_inner(
                    nodes, valid_edges, max_iters=inner_iters, loop_weights=tls_w, edge_rel_invs=rel_invs
                )
                total_iters += it_s
                thr_lo = c2 * mu / (mu + 1.0)
                thr_hi = c2 * (mu + 1.0) / max(mu, 1e-8)
                for li in loop_indices:
                    e = valid_edges[li]
                    rp = self._edge_prec_sqrt(e) * self._edge_residual(nodes, e)
                    r2 = float(np.dot(rp, rp))
                    if r2 <= thr_lo:
                        tls_w[li] = 1.0
                    elif r2 >= thr_hi:
                        tls_w[li] = 0.0
                    else:
                        tls_w[li] = float(
                            np.clip(np.sqrt(c2 * mu * (mu + 1.0) / max(r2, 1e-12)) - mu, 0.0, 1.0)
                        )
                mu = min(mu * mu_growth, 1e3)
            # Final polish with converged inlier TLS weights
            nodes, cur_cost, it_f = self._run_lm_inner(
                nodes,
                valid_edges,
                max_iters=max(6, self.max_iters // 2),
                loop_weights=tls_w,
                edge_rel_invs=rel_invs,
            )
            total_iters += it_f
            inliers = sum(1 for li in loop_indices if tls_w[li] > 0.25)
            return nodes, {
                "init_cost": float(init_cost),
                "final_cost": float(cur_cost),
                "iters": float(total_iters),
                "gnc_inlier_loops": float(inliers),
            }

        init_cost = self._compute_cost(nodes, valid_edges)
        nodes, cur_cost, iters_done = self._run_lm_inner(
            nodes, valid_edges, max_iters=self.max_iters, loop_weights=None, edge_rel_invs=rel_invs
        )
        return nodes, {
            "init_cost": float(init_cost),
            "final_cost": float(cur_cost),
            "iters": float(iters_done),
            "gnc_inlier_loops": float(len(loop_indices)),
        }


def check_pgo_solution_safety(
    init_nodes: Sequence[Sim3Transform],
    opt_nodes: Sequence[Sim3Transform],
    max_seq_rot_deg: float = 6.0,
    max_seq_log_scale: float = 0.12,
    use_length_scaled_caps: bool = True,
    legacy_rot_cap_deg: float = 45.0,
    legacy_log_scale_cap: float = 0.45,
) -> Tuple[bool, str, Dict[str, float]]:
    """Verify converged PGO both globally (length-scaled by chunk count) and locally per sequential edge."""
    n_nodes = min(len(init_nodes), len(opt_nodes))
    if n_nodes < 2:
        return True, "ok", {
            "max_pgo_rot_deg": 0.0,
            "max_pgo_log_scale": 0.0,
            "max_seq_rot_deg": 0.0,
            "max_seq_log_scale": 0.0,
        }

    max_pgo_rot_deg = 0.0
    max_pgo_log_scale = 0.0
    for k in range(n_nodes):
        ok = opt_nodes[k]
        ik = init_nodes[k]
        if not (
            np.isfinite(ok.scale)
            and np.isfinite(ok.rotation).all()
            and np.isfinite(ok.translation).all()
        ):
            return False, "non_finite_node", {
                "max_pgo_rot_deg": float("inf"),
                "max_pgo_log_scale": float("inf"),
                "max_seq_rot_deg": float("inf"),
                "max_seq_log_scale": float("inf"),
            }
        dk = ok.compose(ik.inverse())
        tr_d = float(np.clip((np.trace(dk.rotation) - 1.0) * 0.5, -1.0, 1.0))
        max_pgo_rot_deg = max(max_pgo_rot_deg, float(np.degrees(np.arccos(tr_d))))
        max_pgo_log_scale = max(max_pgo_log_scale, abs(float(np.log(max(float(dk.scale), 1e-6)))))

    max_seq_rot_obs = 0.0
    max_seq_log_s_obs = 0.0
    for k in range(n_nodes - 1):
        rel_init = init_nodes[k].inverse().compose(init_nodes[k + 1])
        rel_opt = opt_nodes[k].inverse().compose(opt_nodes[k + 1])
        diff = rel_init.inverse().compose(rel_opt)
        tr_s = float(np.clip((np.trace(diff.rotation) - 1.0) * 0.5, -1.0, 1.0))
        max_seq_rot_obs = max(max_seq_rot_obs, float(np.degrees(np.arccos(tr_s))))
        max_seq_log_s_obs = max(max_seq_log_s_obs, abs(float(np.log(max(float(diff.scale), 1e-6)))))

    if use_length_scaled_caps:
        rot_cap = min(120.0, 25.0 + 0.35 * float(n_nodes))
        scale_cap = min(1.80, 0.35 + 0.006 * float(n_nodes))
    else:
        rot_cap = float(legacy_rot_cap_deg)
        scale_cap = float(legacy_log_scale_cap)

    stats = {
        "max_pgo_rot_deg": float(max_pgo_rot_deg),
        "max_pgo_log_scale": float(max_pgo_log_scale),
        "max_seq_rot_deg": float(max_seq_rot_obs),
        "max_seq_log_scale": float(max_seq_log_s_obs),
    }
    if max_seq_rot_obs > float(max_seq_rot_deg):
        return False, "seq_rot_distortion", stats
    if max_seq_log_s_obs > float(max_seq_log_scale):
        return False, "seq_scale_distortion", stats
    if max_pgo_rot_deg > rot_cap:
        return False, "global_rot_cap", stats
    if max_pgo_log_scale > scale_cap:
        return False, "global_scale_cap", stats
    return True, "ok", stats


def filter_pcm_consistent_loop_edges(
    chunk_sim3_init: Sequence[Sim3Transform],
    loop_edges: Sequence[Sim3Edge],
    min_clique_size: int = 2,
    max_rot_deg: float = 12.0,
    max_scale_log: float = 0.15,
    max_trans_ratio: float = 0.15,
    max_trans_floor: float = 2.5,
    chunk_centers: Optional[Sequence[np.ndarray]] = None,
    rot_drift_deg_per_100m: float = 0.0,
    scale_drift_per_100m: float = 0.0,
    scale_invariant_arc: bool = False,
    trans_floor_steps: float = 0.25,
    span_weighted: bool = False,
    span_weight_beta: float = 0.75,
    reference_nodes: Optional[Sequence[Sim3Transform]] = None,
) -> Tuple[List[Sim3Edge], Dict[str, float]]:
    """Pairwise Consistent Measurement (PCM) max-clique filter on Sim(3) loop edges.

    Supports optional span-weighted clique scoring (preventing dense clusters of short-span
    loops from outvoting outer-loop closures) and Stage-2 cascaded evaluation via `reference_nodes`.
    """
    m = len(loop_edges)
    if m == 0:
        return [], {"raw_loops": 0.0, "pcm_kept": 0.0, "max_clique": 0.0, "max_span_kept": 0.0}
    if m < int(min_clique_size):
        return [], {"raw_loops": float(m), "pcm_kept": 0.0, "max_clique": float(m), "max_span_kept": 0.0}

    ref_nodes = reference_nodes if reference_nodes is not None else chunk_sim3_init
    n_nodes = len(ref_nodes)
    # Precompute cumulative odometry arc length between nodes for adaptive tolerance
    cum_arc = np.zeros(max(1, n_nodes), dtype=np.float64)
    step_lens: List[float] = []
    for k in range(1, n_nodes):
        if chunk_centers is not None and reference_nodes is None and k < len(chunk_centers):
            p_cur = np.asarray(chunk_centers[k], dtype=np.float64)
            p_prev = np.asarray(chunk_centers[k - 1], dtype=np.float64)
        else:
            p_cur = np.asarray(ref_nodes[k].translation, dtype=np.float64)
            p_prev = np.asarray(ref_nodes[k - 1].translation, dtype=np.float64)
        d_step = float(np.linalg.norm(p_cur - p_prev))
        cum_arc[k] = cum_arc[k - 1] + d_step
        if d_step > 1e-6:
            step_lens.append(d_step)
    med_step = float(np.median(step_lens)) if step_lens else 1.0

    def _arc_dist(u: int, v: int) -> float:
        iu = min(max(0, u), n_nodes - 1)
        iv = min(max(0, v), n_nodes - 1)
        return float(abs(cum_arc[iv] - cum_arc[iu]))

    import math as _math

    node_invs = [t.inverse() for t in ref_nodes]
    edge_vals = [
        (
            max(float(e.quality), 0.1)
            * (1.0 + float(span_weight_beta) * float(_math.log1p(abs(int(e.dst) - int(e.src)) / 10.0)))
        )
        if span_weighted
        else 1.0
        for e in loop_edges
    ]
    # Precompute per-edge endpoint factors:
    #   L_a = rel_a^{-1} o T_init[src_a]^{-1},   M_b = T_init[src_b] o rel_b o T_init[dst_b]^{-1}
    # so cycle = L_a o M_b o T_init[dst_a] needs only 2 compositions in the O(m^2) loop (~3x faster).
    valid_edge_idx = [
        0 <= e.src < n_nodes and 0 <= e.dst < n_nodes for e in loop_edges
    ]
    left_factors: List[Optional[Sim3Transform]] = [
        loop_edges[idx].rel_sim3.inverse().compose(node_invs[loop_edges[idx].src]) if valid_edge_idx[idx] else None
        for idx in range(m)
    ]
    mid_factors: List[Optional[Sim3Transform]] = [
        ref_nodes[loop_edges[idx].src].compose(loop_edges[idx].rel_sim3).compose(node_invs[loop_edges[idx].dst])
        if valid_edge_idx[idx]
        else None
        for idx in range(m)
    ]
    cum_arc_list = cum_arc.tolist()
    arc_scale_div = (max(med_step, 1e-4) * 10.0) if scale_invariant_arc else 100.0
    t_floor = (float(trans_floor_steps) * med_step) if scale_invariant_arc else float(max_trans_floor)
    adj: List[set[int]] = [set() for _ in range(m)]
    for a in range(m):
        if not valid_edge_idx[a]:
            continue
        ea = loop_edges[a]
        l_a = left_factors[a]
        ta_d = ref_nodes[ea.dst]
        assert l_a is not None
        sa_scale = float(ta_d.scale)
        src_a = min(max(0, ea.src), n_nodes - 1)
        dst_a = min(max(0, ea.dst), n_nodes - 1)
        arc_sa = cum_arc_list[src_a]
        arc_da = cum_arc_list[dst_a]
        for b in range(a + 1, m):
            if not valid_edge_idx[b]:
                continue
            eb = loop_edges[b]
            if ea.src == eb.src and ea.dst == eb.dst:
                continue
            m_b = mid_factors[b]
            assert m_b is not None
            cycle = l_a.compose(m_b).compose(ta_d)

            rm = cycle.rotation
            tr_c = ((float(rm[0, 0]) + float(rm[1, 1]) + float(rm[2, 2])) - 1.0) * 0.5
            if tr_c > 1.0:
                tr_c = 1.0
            elif tr_c < -1.0:
                tr_c = -1.0
            rot_deg_err = _math.degrees(_math.acos(tr_c))
            scale_err = abs(_math.log(max(float(cycle.scale), 1e-6)))
            ct = cycle.translation
            t_err_world = _math.sqrt(float(ct[0]) ** 2 + float(ct[1]) ** 2 + float(ct[2]) ** 2) * sa_scale

            src_b = min(max(0, eb.src), n_nodes - 1)
            dst_b = min(max(0, eb.dst), n_nodes - 1)
            local_arc = abs(cum_arc_list[src_b] - arc_sa) + abs(cum_arc_list[dst_b] - arc_da)
            arc_units = local_arc / arc_scale_div
            rot_tol_deg = float(max_rot_deg) + float(rot_drift_deg_per_100m) * arc_units
            scale_tol = float(max_scale_log) + float(scale_drift_per_100m) * arc_units
            trans_tol = max(t_floor, float(max_trans_ratio) * local_arc)

            if rot_deg_err <= rot_tol_deg and scale_err <= scale_tol and t_err_world <= trans_tol:
                adj[a].add(b)
                adj[b].add(a)

    # Greedy multi-start seed + bounded weighted/unweighted Bron-Kerbosch
    if not span_weighted:
        deg_order = sorted(range(m), key=lambda u: len(adj[u]), reverse=True)
        best_clique: List[int] = []
        for seed in deg_order[: min(m, 32)]:
            cand = [seed]
            common = set(adj[seed])
            while common:
                nxt = max(common, key=lambda u: len(adj[u] & common))
                cand.append(nxt)
                common &= adj[nxt]
            if len(cand) > len(best_clique):
                best_clique = cand
        best_score = float(len(best_clique))
        bk_budget = [100000]

        def _bron_kerbosch_unw(r_set: List[int], p_set: set[int], x_set: set[int]) -> None:
            nonlocal best_clique, best_score
            if bk_budget[0] <= 0 or len(r_set) + len(p_set) <= len(best_clique):
                return
            bk_budget[0] -= 1
            if not p_set and not x_set:
                if len(r_set) > len(best_clique):
                    best_clique = list(r_set)
                    best_score = float(len(best_clique))
                return
            union_px = p_set | x_set
            pivot = max(union_px, key=lambda u: len(adj[u] & p_set))
            cands = sorted(p_set - adj[pivot], key=lambda u: len(adj[u] & p_set), reverse=True)
            for v in cands:
                if bk_budget[0] <= 0 or len(r_set) + len(p_set) <= len(best_clique):
                    break
                _bron_kerbosch_unw(r_set + [v], p_set & adj[v], x_set & adj[v])
                p_set.remove(v)
                x_set.add(v)

        _bron_kerbosch_unw([], set(range(m)), set())
    else:
        def _clique_score(nodes_idx: Sequence[int]) -> float:
            return float(sum(edge_vals[u] for u in nodes_idx))

        deg_order = sorted(range(m), key=lambda u: edge_vals[u] + sum(edge_vals[v] for v in adj[u]), reverse=True)
        best_clique = []
        best_score = 0.0
        for seed in deg_order[: min(m, 32)]:
            cand = [seed]
            common = set(adj[seed])
            while common:
                nxt = max(common, key=lambda u: edge_vals[u] + sum(edge_vals[v] for v in (adj[u] & common)))
                cand.append(nxt)
                common &= adj[nxt]
            sc = _clique_score(cand)
            if sc > best_score and len(cand) >= int(min_clique_size):
                best_clique = cand
                best_score = sc
            elif not best_clique and len(cand) > len(best_clique):
                best_clique = cand
                best_score = sc

        bk_budget = [100000]

        def _bron_kerbosch_w(r_set: List[int], r_val: float, p_set: set[int], x_set: set[int]) -> None:
            nonlocal best_clique, best_score
            p_bound = sum(edge_vals[u] for u in p_set)
            if bk_budget[0] <= 0 or (r_val + p_bound) <= (best_score + 1e-12):
                return
            if len(r_set) + len(p_set) < int(min_clique_size):
                return
            bk_budget[0] -= 1
            if not p_set and not x_set:
                if len(r_set) >= int(min_clique_size) and r_val > best_score:
                    best_clique = list(r_set)
                    best_score = float(r_val)
                return
            union_px = p_set | x_set
            pivot = max(union_px, key=lambda u: len(adj[u] & p_set))
            cands = sorted(
                p_set - adj[pivot],
                key=lambda u: len(adj[u] & p_set),
                reverse=True,
            )
            for v in cands:
                p_bound_now = sum(edge_vals[u] for u in p_set)
                if bk_budget[0] <= 0 or (r_val + p_bound_now) <= (best_score + 1e-12):
                    break
                _bron_kerbosch_w(r_set + [v], r_val + edge_vals[v], p_set & adj[v], x_set & adj[v])
                p_set.remove(v)
                x_set.add(v)

        _bron_kerbosch_w([], 0.0, set(range(m)), set())
    if len(best_clique) < int(min_clique_size):
        return [], {
            "raw_loops": float(m),
            "pcm_kept": 0.0,
            "max_clique": float(len(best_clique)),
            "max_span_kept": 0.0,
            "best_score": float(best_score),
        }
    best_clique.sort()
    kept = [loop_edges[i] for i in best_clique]
    max_span = max((abs(int(e.dst) - int(e.src)) for e in kept), default=0)
    return kept, {
        "raw_loops": float(m),
        "pcm_kept": float(len(kept)),
        "max_clique": float(len(best_clique)),
        "max_span_kept": float(max_span),
        "best_score": float(best_score),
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
        chunk_poses: Optional[np.ndarray] = None,
        global_poses: Optional[np.ndarray] = None,
    ) -> Tuple[Sim3Transform, Dict[str, float]]:
        """Estimate Sim(3) from shared frames (O_k U M_stat) with dynamic masking, inverse-depth & pose constraints."""
        src = chunk_world_pts.reshape(-1, 3).astype(np.float64)
        dst = global_world_pts.reshape(-1, 3).astype(np.float64)
        c_src = chunk_geo_conf.reshape(-1).astype(np.float64)
        c_dst = global_geo_conf.reshape(-1).astype(np.float64)

        if (
            chunk_poses is not None
            and chunk_world_pts.ndim == 4
            and len(chunk_poses) == chunk_world_pts.shape[0]
        ):
            cam_c = np.asarray(chunk_poses, dtype=np.float64)[:, None, None, :3, 3]
            dist_all = np.linalg.norm(chunk_world_pts.astype(np.float64) - cam_c, axis=-1).reshape(-1)
        else:
            dist_all = np.linalg.norm(src, axis=1)

        if (
            global_poses is not None
            and global_world_pts.ndim == 4
            and len(global_poses) == global_world_pts.shape[0]
        ):
            g_cam_c = np.asarray(global_poses, dtype=np.float64)[:, None, None, :3, 3]
            dst_dist_all = np.linalg.norm(global_world_pts.astype(np.float64) - g_cam_c, axis=-1).reshape(-1)
        else:
            fin_dst = np.isfinite(dst).all(axis=1)
            dst_med = np.median(dst[fin_dst], axis=0, keepdims=True) if np.any(fin_dst) else np.zeros((1, 3))
            dst_dist_all = np.linalg.norm(dst - dst_med, axis=1)

        valid = (
            np.isfinite(src).all(axis=1)
            & np.isfinite(dst).all(axis=1)
            & np.isfinite(dist_all)
            & np.isfinite(dst_dist_all)
        )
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

        if self.cfg.inverse_depth_weighting:
            if self.cfg.scale_normalized_inv_depth:
                d_med = max(float(np.median(dist_all[valid])), 1.0)
                base_w = base_w / ((dist_all / d_med) ** 2 + 1.0)
            else:
                base_w = base_w / (dist_all ** 2 + 1.0)

        keep = valid & (base_w > 1e-12)
        if keep.sum() < 16:
            return Sim3Transform.identity(), {"static_ratio": static_ratio, "num_inliers": 0.0, "scale": 1.0}

        src_k = src[keep]
        dst_k = dst[keep]
        w_k = base_w[keep]
        dist_k = dist_all[keep]
        dst_dist_k = dst_dist_all[keep]

        if src_k.shape[0] > max_samples:
            rng = np.random.default_rng(0)
            sel = rng.choice(src_k.shape[0], size=max_samples, replace=False)
            src_k, dst_k, w_k, dist_k, dst_dist_k = (
                src_k[sel],
                dst_k[sel],
                w_k[sel],
                dist_k[sel],
                dst_dist_k[sel],
            )

        fix_scale = (
            self.cfg.mode == "masked_dual_anchor"
            and static_ratio < self.cfg.min_static_ratio
        )
        transform = solve_weighted_sim3(src_k, dst_k, w_k, fix_scale=fix_scale)

        use_pose_cons = (
            float(self.cfg.pose_consistency_weight) > 0.0
            and chunk_poses is not None
            and global_poses is not None
            and len(chunk_poses) > 0
            and len(chunk_poses) == len(global_poses)
        )
        pose_src_c: Optional[np.ndarray] = None
        pose_dst_c: Optional[np.ndarray] = None
        pose_src_r: Optional[np.ndarray] = None
        pose_dst_r: Optional[np.ndarray] = None
        tripod_r = max(0.25 * float(np.median(dist_k)) if len(dist_k) > 0 else 0.5, 0.15)
        if use_pose_cons:
            cp = np.asarray(chunk_poses, dtype=np.float64)
            gp = np.asarray(global_poses, dtype=np.float64)
            fin_p = np.isfinite(cp).all(axis=(1, 2)) & np.isfinite(gp).all(axis=(1, 2))
            if np.any(fin_p):
                pose_src_c = cp[fin_p, :3, 3]
                pose_dst_c = gp[fin_p, :3, 3]
                pose_src_r = np.stack([_orth_rot(r) for r in cp[fin_p, :3, :3]], axis=0)
                pose_dst_r = np.stack([_orth_rot(r) for r in gp[fin_p, :3, :3]], axis=0)
            else:
                use_pose_cons = False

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
            w_pts = w_k * huber
            if use_pose_cons and pose_src_c is not None and pose_dst_c is not None:
                assert pose_src_r is not None and pose_dst_r is not None
                s_cur = float(transform.scale)
                m_p = pose_src_c.shape[0]
                p_src_list = [pose_src_c]
                p_dst_list = [pose_dst_c]
                for ax in range(3):
                    p_src_list.append(pose_src_c + tripod_r * pose_src_r[:, :, ax])
                    p_dst_list.append(pose_dst_c + (s_cur * tripod_r) * pose_dst_r[:, :, ax])
                p_src = np.concatenate(p_src_list, axis=0)
                p_dst = np.concatenate(p_dst_list, axis=0)
                w_pose_total = float(self.cfg.pose_consistency_weight) * max(float(w_pts.sum()), 1e-12)
                w_pose = np.full(4 * m_p, w_pose_total / float(4 * m_p), dtype=np.float64)
                src_fit = np.concatenate((src_k, p_src), axis=0)
                dst_fit = np.concatenate((dst_k, p_dst), axis=0)
                w_fit = np.concatenate((w_pts, w_pose), axis=0)
            else:
                src_fit, dst_fit, w_fit = src_k, dst_k, w_pts

            transform = solve_weighted_sim3(src_fit, dst_fit, w_fit, fix_scale=fix_scale)
            s_log = float(np.log(max(transform.scale, 1e-6)))
            if not fix_scale and self.cfg.mode == "masked_dual_anchor" and self.cfg.lambda_scale_prior > 0:
                damp = 1.0 / (1.0 + self.cfg.lambda_scale_prior * (1.0 - static_ratio))
                s_log = damp * s_log
            if use_salad_anchor:
                assert scale_anchor_target is not None
                s_log = (1.0 - w_anchor) * s_log + w_anchor * float(np.log(float(scale_anchor_target)))
            if (not fix_scale and self.cfg.mode == "masked_dual_anchor" and self.cfg.lambda_scale_prior > 0) or use_salad_anchor:
                s_reg = float(np.exp(s_log))
                mu_s = np.average(src_fit, axis=0, weights=w_fit)
                mu_d = np.average(dst_fit, axis=0, weights=w_fit)
                transform = Sim3Transform(
                    scale=s_reg,
                    rotation=transform.rotation,
                    translation=mu_d - s_reg * (transform.rotation @ mu_s),
                )

        final_res = np.linalg.norm(transform.apply_points(src_k) - dst_k, axis=1)
        rel_res = final_res / np.maximum(dst_dist_k, 0.25)
        stats = {
            "static_ratio": static_ratio,
            "num_inliers": float((final_res < 3.0 * delta).sum()),
            "scale": float(transform.scale),
            "median_residual": float(np.median(final_res)),
            "rel_median_residual": float(np.median(rel_res)),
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


def blend_se3_pose(pose_old: np.ndarray, pose_new: np.ndarray, w_new: float) -> np.ndarray:
    """Smoothly interpolate two [4, 4] c2w SE(3) poses using SLERP rotation and linear translation."""
    w = float(np.clip(w_new, 0.0, 1.0))
    p_old = np.asarray(pose_old, dtype=np.float64)
    p_new = np.asarray(pose_new, dtype=np.float64)
    r_old = _orth_rot(p_old[:3, :3])
    r_new = _orth_rot(p_new[:3, :3])
    slerp = Slerp(np.array([0.0, 1.0]), Rotation.from_matrix(np.stack((r_old, r_new), axis=0)))
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = slerp(w).as_matrix()
    out[:3, 3] = (1.0 - w) * p_old[:3, 3] + w * p_new[:3, 3]
    return out


def warp_trajectory_to_keyframe_poses(
    cur_poses: np.ndarray,
    keyframe_indices: Sequence[int],
    target_poses: np.ndarray,
    keyframe_scales: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray, List[Sim3Transform]]:
    """Anchor a streaming trajectory exactly to global bidirectional keyframe poses while preserving local motion.

    For every frame t in [0, T), computes an exact world-space Sim(3) correction delta_t such that:
      1. At every keyframe f_j, delta_{f_j}.apply_camera_poses(cur_poses[f_j]) == target_poses[j].
      2. Between consecutive keyframes [f_j, f_{j+1}], local inter-frame displacement is propagated forward
         from f_j and backward from f_{j+1} with SLERP rotation & log-linear scale (eliminating origin
         lever-arm sag while preserving exact camera-ray reprojection invariance for 3D points/tracks).
    """
    poses_in = np.asarray(cur_poses, dtype=np.float64)
    t_len = poses_in.shape[0]
    if t_len == 0:
        return poses_in.copy(), np.ones((0,), dtype=np.float64), []
    if len(keyframe_indices) == 0:
        return poses_in.copy(), np.ones((t_len,), dtype=np.float64), [Sim3Transform.identity() for _ in range(t_len)]

    # Deduplicate and sort keyframes strictly ascending within [0, t_len)
    seen: Dict[int, int] = {}
    for pos, kf in enumerate(keyframe_indices):
        f = int(kf)
        if 0 <= f < t_len:
            seen[f] = pos
    kf_list = sorted(seen.keys())
    if not kf_list:
        return poses_in.copy(), np.ones((t_len,), dtype=np.float64), [Sim3Transform.identity() for _ in range(t_len)]

    tgt_in = np.asarray(target_poses, dtype=np.float64)
    k_num = len(kf_list)
    kf_idx = np.asarray(kf_list, dtype=np.int64)
    tgt_r = np.stack([_orth_rot(tgt_in[seen[f], :3, :3]) for f in kf_list], axis=0)
    tgt_c = np.stack([tgt_in[seen[f], :3, 3] for f in kf_list], axis=0)
    cur_r_kf = np.stack([_orth_rot(poses_in[f, :3, :3]) for f in kf_list], axis=0)
    cur_c_kf = np.stack([poses_in[f, :3, 3] for f in kf_list], axis=0)
    dr_kf = np.einsum("kij,klj->kil", tgt_r, cur_r_kf)  # tgt_r @ cur_r_kf^T
    dr_kf = np.stack([_orth_rot(r) for r in dr_kf], axis=0)
    log_s_kf = np.array(
        [np.log(float(np.clip(keyframe_scales[seen[f]], 1e-3, 1e3))) for f in kf_list],
        dtype=np.float64,
    )

    slerp_dr = Slerp(kf_idx.astype(np.float64), Rotation.from_matrix(dr_kf)) if k_num >= 2 else None
    new_poses = np.repeat(np.eye(4, dtype=np.float64)[None], t_len, axis=0)
    scales_out = np.ones((t_len,), dtype=np.float64)
    deltas_out: List[Sim3Transform] = []

    seg = 0
    for t in range(t_len):
        r_cur = _orth_rot(poses_in[t, :3, :3])
        c_cur = poses_in[t, :3, 3]

        if k_num == 1 or t <= int(kf_idx[0]):
            dr_t = dr_kf[0]
            s_t = float(np.exp(log_s_kf[0]))
            c_new = tgt_c[0] + s_t * (dr_t @ (c_cur - cur_c_kf[0]))
        elif t >= int(kf_idx[-1]):
            dr_t = dr_kf[-1]
            s_t = float(np.exp(log_s_kf[-1]))
            c_new = tgt_c[-1] + s_t * (dr_t @ (c_cur - cur_c_kf[-1]))
        else:
            while seg + 1 < k_num - 1 and t > int(kf_idx[seg + 1]):
                seg += 1
            f0 = int(kf_idx[seg])
            f1 = int(kf_idx[seg + 1])
            w = float(t - f0) / float(max(f1 - f0, 1))
            assert slerp_dr is not None
            dr_t = slerp_dr(float(t)).as_matrix()
            s_t = float(np.exp((1.0 - w) * log_s_kf[seg] + w * log_s_kf[seg + 1]))
            p_fwd = tgt_c[seg] + s_t * (dr_kf[seg] @ (c_cur - cur_c_kf[seg]))
            p_bwd = tgt_c[seg + 1] + s_t * (dr_kf[seg + 1] @ (c_cur - cur_c_kf[seg + 1]))
            c_new = (1.0 - w) * p_fwd + w * p_bwd

        r_new = _orth_rot(dr_t @ r_cur)
        t_delta = c_new - s_t * (dr_t @ c_cur)
        new_poses[t, :3, :3] = r_new
        new_poses[t, :3, 3] = c_new
        scales_out[t] = s_t
        deltas_out.append(Sim3Transform(scale=s_t, rotation=dr_t, translation=t_delta))

    return new_poses, scales_out, deltas_out
