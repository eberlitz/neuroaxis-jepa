//! Same-Modality Swappable Encoder Alignment, Relative Representations & Semantic Drift Compensation (`M31`, `M143-1`).
//!
//! Enables hot-swapping a same-modality perceptual encoder (different architecture, rotation, or
//! dimensionality — e.g. `V_1 -> V_2`, `A_1 -> A_2`) without retraining `neuroaxis`'s frozen 512d core:
//! - [`AlignedEncoderBridge::fit_procrustes`]: `f64` rectangular thin-SVD Stiefel partial-isometry
//!   Procrustes alignment (`W = U_r V_r^T`, `W^T W = I_r` on the anchored subspace) with optional
//!   Liang et al. (NeurIPS 2022) modality-gap mean debiasing and exact transitive [`Self::compose`].
//!   Per `R-376` (`arXiv:2610.25252`), linear bridges are strictly forbidden across distinct modalities
//!   (cross-modal Vision<->Text / Audio<->Text alignment must use nonlinear `FusionHygiene` MLPs).
//! - [`relative_representation`]: Moschella et al. (ICLR 2023) anchor-relative cosine coordinates,
//!   strictly invariant to orthogonal/isometric re-parameterizations of the encoder space.
//! - [`semantic_drift_compensation`]: Yu et al. (CVPR 2020) kernel-weighted prototype translation
//!   that migrates previously stored `modality_prototypes` into the new encoder's coordinate frame
//!   without re-encoding historical raw data.

use neuroaxis_core::{ConceptId, ModalityId, l2_distance, l2_norm, l2_normalize};
use neuroaxis_memory::AssociativeMemory;
use serde::{Deserialize, Serialize};

use crate::model::WorkspaceError;

fn default_modality() -> ModalityId {
    ModalityId::vision()
}

fn default_uniform_scale() -> f32 {
    1.0
}

/// Paired anchor linking an external encoder vector to a target hub embedding in `neuroaxis`'s space.
#[derive(Debug, Clone, PartialEq)]
pub struct AnchorPair {
    pub source_vec: Vec<f32>,
    pub target_hub_vec: Vec<f32>,
    pub concept_id: Option<ConceptId>,
}

/// Same-modality Stiefel partial-isometry Procrustes alignment bridge (`source_dim -> hub_dim`)
/// with optional modality-gap mean debiasing (`y = l2_norm(uniform_scale * (x - mu_s) W + mu_t)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AlignedEncoderBridge {
    #[serde(default = "default_modality")]
    pub source_modality: ModalityId,
    #[serde(default = "default_modality")]
    pub target_modality: ModalityId,
    pub in_dim: usize,
    pub out_dim: usize,
    pub source_mean: Option<Vec<f32>>,
    pub target_mean: Option<Vec<f32>>,
    /// Row-major `[in_dim, out_dim]` Stiefel partial isometry `W = U_r V_r^T`.
    pub matrix: Vec<f32>,
    /// Positive uniform Frobenius/trace gain `alpha = tr(Sigma_r) / ||X_c U_r||_F^2`.
    #[serde(default = "default_uniform_scale")]
    pub uniform_scale: f32,
    /// Effective SVD rank `r` retained in `W`.
    #[serde(default)]
    pub spectral_rank: usize,
    pub num_anchors: usize,
}

impl AlignedEncoderBridge {
    /// Fits a same-modality rectangular thin-SVD Stiefel partial-isometry Procrustes bridge
    /// `W = U_r V_r^T` in `f64`.
    ///
    /// Rejects cross-modal fits (`source_modality != target_modality`) per `R-376` (`arXiv:2610.25252`).
    pub fn fit_procrustes(
        source_modality: ModalityId,
        target_modality: ModalityId,
        anchors: &[AnchorPair],
        debias_modality_gap: bool,
        spectral_rank: Option<usize>,
    ) -> Result<Self, WorkspaceError> {
        if source_modality != target_modality {
            return Err(WorkspaceError::InvalidConfig(format!(
                "AlignedEncoderBridge::fit_procrustes forbids cross-modal linear alignment ({source_modality} -> {target_modality}); use nonlinear FusionHygiene (R-376)"
            )));
        }
        let m = anchors.len();
        if m == 0 {
            return Err(WorkspaceError::InvalidConfig(
                "AlignedEncoderBridge::fit_procrustes requires at least 1 anchor pair".to_string(),
            ));
        }
        if spectral_rank == Some(0) {
            return Err(WorkspaceError::InvalidConfig(
                "AlignedEncoderBridge::fit_procrustes spectral_rank must be >= 1".to_string(),
            ));
        }
        let in_dim = anchors[0].source_vec.len();
        let out_dim = anchors[0].target_hub_vec.len();
        if in_dim == 0 || out_dim == 0 {
            return Err(WorkspaceError::InvalidConfig(
                "AlignedEncoderBridge anchor dimensions must be positive".to_string(),
            ));
        }
        for (idx, pair) in anchors.iter().enumerate() {
            if pair.source_vec.len() != in_dim || pair.target_hub_vec.len() != out_dim {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "anchor {idx} dimension mismatch: expected ({in_dim}, {out_dim}), got ({}, {})",
                    pair.source_vec.len(),
                    pair.target_hub_vec.len()
                )));
            }
        }

        let mut x_mean = vec![0.0f64; in_dim];
        let mut y_mean = vec![0.0f64; out_dim];
        if debias_modality_gap {
            for pair in anchors {
                for (dst, &v) in x_mean.iter_mut().zip(pair.source_vec.iter()) {
                    *dst += f64::from(v);
                }
                for (dst, &v) in y_mean.iter_mut().zip(pair.target_hub_vec.iter()) {
                    *dst += f64::from(v);
                }
            }
            let inv_m = 1.0 / (m as f64);
            for v in &mut x_mean {
                *v *= inv_m;
            }
            for v in &mut y_mean {
                *v *= inv_m;
            }
        }

        // Centered matrices Xc [m, in_dim] and Yc [m, out_dim].
        let mut xc = vec![0.0f64; m * in_dim];
        let mut yc = vec![0.0f64; m * out_dim];
        for (i, pair) in anchors.iter().enumerate() {
            for j in 0..in_dim {
                xc[i * in_dim + j] = f64::from(pair.source_vec[j]) - x_mean[j];
            }
            for k in 0..out_dim {
                yc[i * out_dim + k] = f64::from(pair.target_hub_vec[k]) - y_mean[k];
            }
        }

        let rank_cap = spectral_rank.unwrap_or(usize::MAX).min(in_dim).min(out_dim);
        let (u_cols, v_cols, sigmas) = thin_svd_cross_cov(&xc, &yc, m, in_dim, out_dim, rank_cap)?;
        let r = sigmas.len();
        if r == 0 {
            return Err(WorkspaceError::InvalidConfig(
                "AlignedEncoderBridge::fit_procrustes encountered zero-energy cross-covariance"
                    .to_string(),
            ));
        }

        // Form W = U_r V_r^T (row-major [in_dim, out_dim]).
        let mut matrix = vec![0.0f32; in_dim * out_dim];
        for i in 0..in_dim {
            let row = &mut matrix[i * out_dim..(i + 1) * out_dim];
            for k in 0..r {
                let u_ik = u_cols[k][i];
                if u_ik.abs() <= 1e-15 {
                    continue;
                }
                let vk = &v_cols[k];
                for j in 0..out_dim {
                    row[j] += (u_ik * vk[j]) as f32;
                }
            }
        }

        // Uniform trace/Frobenius gain: alpha = tr(Sigma_r) / ||X_c U_r||_F^2.
        let sum_sigma: f64 = sigmas.iter().sum();
        let mut denom = 0.0f64;
        for i in 0..m {
            let xi = &xc[i * in_dim..(i + 1) * in_dim];
            for uk in &u_cols {
                let mut dot = 0.0f64;
                for j in 0..in_dim {
                    dot += xi[j] * uk[j];
                }
                denom += dot * dot;
            }
        }
        let uniform_scale = if denom > 1e-12 && sum_sigma.is_finite() {
            (sum_sigma / denom).clamp(1e-4, 1e4) as f32
        } else {
            1.0
        };

        let (source_mean, target_mean) = if debias_modality_gap {
            (
                Some(x_mean.into_iter().map(|v| v as f32).collect()),
                Some(y_mean.into_iter().map(|v| v as f32).collect()),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            source_modality,
            target_modality,
            in_dim,
            out_dim,
            source_mean,
            target_mean,
            matrix,
            uniform_scale,
            spectral_rank: r,
            num_anchors: m,
        })
    }

    /// Returns the row-major `[in_dim, out_dim]` matrix multiplied by `uniform_scale`.
    ///
    /// Matches [`Self::project`] identically when installed inside `HostAdapterCache`.
    pub fn scaled_matrix(&self) -> Vec<f32> {
        self.matrix.iter().map(|&v| v * self.uniform_scale).collect()
    }

    /// Projects a source encoder vector into the aligned hub space (`L2`-normalized).
    pub fn project(&self, x: &[f32]) -> Result<Vec<f32>, WorkspaceError> {
        if x.len() != self.in_dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "AlignedEncoderBridge expected dim {}, got {}",
                self.in_dim,
                x.len()
            )));
        }
        let mut lin = vec![0.0f32; self.out_dim];
        for (i, &xi_raw) in x.iter().enumerate() {
            let xi = match &self.source_mean {
                Some(sm) => xi_raw - sm[i],
                None => xi_raw,
            };
            if xi.abs() <= 1e-8 {
                continue;
            }
            let row = &self.matrix[i * self.out_dim..(i + 1) * self.out_dim];
            for (dst, &w) in lin.iter_mut().zip(row.iter()) {
                *dst += xi * w;
            }
        }
        let mut out = match &self.target_mean {
            Some(tm) => tm.clone(),
            None => vec![0.0f32; self.out_dim],
        };
        let scale = self.uniform_scale;
        for (dst, &lv) in out.iter_mut().zip(lin.iter()) {
            *dst += scale * lv;
        }
        let norm = l2_normalize(&out);
        if l2_norm(&norm) <= 1e-6 {
            return Err(WorkspaceError::InvalidConfig(
                "AlignedEncoderBridge produced zero-energy projection".to_string(),
            ));
        }
        Ok(norm)
    }

    /// Transitive composition `self (A -> B)` followed by `next (B -> C)` yielding `A -> C`
    /// without running encoder `B`.
    pub fn compose(&self, next: &Self) -> Result<Self, WorkspaceError> {
        if self.out_dim != next.in_dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "cannot compose bridges: out_dim {} != next.in_dim {}",
                self.out_dim, next.in_dim
            )));
        }
        if self.target_modality != next.source_modality {
            return Err(WorkspaceError::InvalidConfig(format!(
                "cannot compose bridges across mismatched modalities ({} -> {})",
                self.target_modality, next.source_modality
            )));
        }
        let d_a = self.in_dim;
        let d_b = self.out_dim;
        let d_c = next.out_dim;
        let mut w12 = vec![0.0f64; d_a * d_c];
        for i in 0..d_a {
            let r1 = &self.matrix[i * d_b..(i + 1) * d_b];
            let out_r = &mut w12[i * d_c..(i + 1) * d_c];
            for (k, &w1_ik_f32) in r1.iter().enumerate() {
                let w1_ik = f64::from(w1_ik_f32);
                if w1_ik.abs() <= 1e-15 {
                    continue;
                }
                let r2 = &next.matrix[k * d_c..(k + 1) * d_c];
                for j in 0..d_c {
                    out_r[j] += w1_ik * f64::from(r2[j]);
                }
            }
        }
        let target_mean =
            if self.target_mean.is_some() || next.source_mean.is_some() || next.target_mean.is_some()
            {
                let mut mu = vec![0.0f64; d_c];
                if let Some(ref mt2) = next.target_mean {
                    for (dst, &v) in mu.iter_mut().zip(mt2.iter()) {
                        *dst = f64::from(v);
                    }
                }
                let s2 = f64::from(next.uniform_scale);
                for k in 0..d_b {
                    let t1 = self
                        .target_mean
                        .as_ref()
                        .map_or(0.0f64, |v| f64::from(v[k]));
                    let s2m = next
                        .source_mean
                        .as_ref()
                        .map_or(0.0f64, |v| f64::from(v[k]));
                    let diff = t1 - s2m;
                    if diff.abs() <= 1e-15 {
                        continue;
                    }
                    let r2 = &next.matrix[k * d_c..(k + 1) * d_c];
                    let coeff = s2 * diff;
                    for j in 0..d_c {
                        mu[j] += coeff * f64::from(r2[j]);
                    }
                }
                Some(mu.into_iter().map(|v| v as f32).collect())
            } else {
                None
            };

        Ok(Self {
            source_modality: self.source_modality.clone(),
            target_modality: next.target_modality.clone(),
            in_dim: d_a,
            out_dim: d_c,
            source_mean: self.source_mean.clone(),
            target_mean,
            matrix: w12.into_iter().map(|v| v as f32).collect(),
            uniform_scale: self.uniform_scale * next.uniform_scale,
            spectral_rank: self.spectral_rank.min(next.spectral_rank),
            num_anchors: self.num_anchors.min(next.num_anchors),
        })
    }

    /// Computes the partial-isometry Stiefel defect `||W W^T W - W||_F` in `f64`.
    ///
    /// For any exact square orthogonal or rectangular partial-isometry matrix (`W = U_r V_r^T`),
    /// this equals `0.0` (verified `< 1e-5` in `M143-1` gates).
    pub fn stiefel_orthogonality_error(&self) -> f64 {
        let m = self.in_dim;
        let n = self.out_dim;
        if m == 0 || n == 0 || self.matrix.len() != m * n {
            return f64::INFINITY;
        }
        // Compute (W W^T W - W) via the smaller Gram matrix (W W^T or W^T W).
        let mut err_sq = 0.0f64;
        if m <= n {
            let mut g = vec![0.0f64; m * m];
            for i in 0..m {
                let ri = &self.matrix[i * n..(i + 1) * n];
                for j in i..m {
                    let rj = &self.matrix[j * n..(j + 1) * n];
                    let mut dot = 0.0f64;
                    for k in 0..n {
                        dot += f64::from(ri[k]) * f64::from(rj[k]);
                    }
                    g[i * m + j] = dot;
                    g[j * m + i] = dot;
                }
            }
            for i in 0..m {
                for k in 0..n {
                    let mut val = 0.0f64;
                    for j in 0..m {
                        val += g[i * m + j] * f64::from(self.matrix[j * n + k]);
                    }
                    let d = val - f64::from(self.matrix[i * n + k]);
                    err_sq += d * d;
                }
            }
        } else {
            let mut g = vec![0.0f64; n * n];
            for i in 0..n {
                for j in i..n {
                    let mut dot = 0.0f64;
                    for k in 0..m {
                        dot += f64::from(self.matrix[k * n + i]) * f64::from(self.matrix[k * n + j]);
                    }
                    g[i * n + j] = dot;
                    g[j * n + i] = dot;
                }
            }
            for k in 0..m {
                let row = &self.matrix[k * n..(k + 1) * n];
                for j in 0..n {
                    let mut val = 0.0f64;
                    for i in 0..n {
                        val += f64::from(row[i]) * g[i * n + j];
                    }
                    let d = val - f64::from(row[j]);
                    err_sq += d * d;
                }
            }
        }
        err_sq.sqrt()
    }
}

/// Pure-Rust `f64` cyclic Jacobi eigensolver for symmetric matrices (descending eigenvalues).
fn cyclic_jacobi_symmetric_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 80usize;
    for _ in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-13 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k == p || k == q {
                        continue;
                    }
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;
                    a[k * n + p] = new_kp;
                    a[p * n + k] = new_kp;
                    a[k * n + q] = new_kq;
                    a[q * n + k] = new_kq;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
        if max_off <= 1e-12 {
            break;
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let mut evals = Vec::with_capacity(n);
    let mut evecs = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        evals.push(a[old_col * n + old_col]);
        for row in 0..n {
            evecs[row * n + new_col] = v[row * n + old_col];
        }
    }
    (evals, evecs)
}

/// Two-pass Modified Gram-Schmidt re-orthogonalization in `f64`.
fn reorthogonalize_mgs(cols: &mut Vec<Vec<f64>>) {
    let mut keep: Vec<Vec<f64>> = Vec::with_capacity(cols.len());
    for mut col in std::mem::take(cols) {
        for _ in 0..2 {
            for prev in &keep {
                let mut dot = 0.0f64;
                for (a, &b) in col.iter().zip(prev.iter()) {
                    dot += *a * b;
                }
                for (a, &b) in col.iter_mut().zip(prev.iter()) {
                    *a -= dot * b;
                }
            }
        }
        let norm: f64 = col.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for v in &mut col {
                *v *= inv;
            }
            keep.push(col);
        }
    }
    *cols = keep;
}

type ThinSvdResult = (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>);

/// Computes the thin SVD of `M = Xc^T Yc` (`in_dim x out_dim`) using dual/primal reduction.
fn thin_svd_cross_cov(
    xc: &[f64],
    yc: &[f64],
    m: usize,
    in_dim: usize,
    out_dim: usize,
    rank_cap: usize,
) -> Result<ThinSvdResult, WorkspaceError> {
    if m <= in_dim && m <= out_dim {
        // Dual path: QR(Xc^T) = Qx Rx (r_x <= m), B = Rx Yc (r_x x out_dim), eig(B B^T).
        let mut qx: Vec<Vec<f64>> = Vec::with_capacity(m);
        for i in 0..m {
            let mut col = xc[i * in_dim..(i + 1) * in_dim].to_vec();
            for _ in 0..2 {
                for prev in &qx {
                    let mut dot = 0.0f64;
                    for (a, &b) in col.iter().zip(prev.iter()) {
                        dot += *a * b;
                    }
                    for (a, &b) in col.iter_mut().zip(prev.iter()) {
                        *a -= dot * b;
                    }
                }
            }
            let norm: f64 = col.iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 1e-10 {
                let inv = 1.0 / norm;
                for v in &mut col {
                    *v *= inv;
                }
                qx.push(col);
            }
        }
        let rx_dim = qx.len();
        if rx_dim == 0 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        // B = Qx^T Xc^T Yc = (Qx^T Xc^T) Yc  [rx_dim x out_dim]
        let mut rx = vec![0.0f64; rx_dim * m];
        for (a, qa) in qx.iter().enumerate() {
            for i in 0..m {
                let xi = &xc[i * in_dim..(i + 1) * in_dim];
                let mut dot = 0.0f64;
                for j in 0..in_dim {
                    dot += qa[j] * xi[j];
                }
                rx[a * m + i] = dot;
            }
        }
        let mut b_mat = vec![0.0f64; rx_dim * out_dim];
        for a in 0..rx_dim {
            let out_r = &mut b_mat[a * out_dim..(a + 1) * out_dim];
            for i in 0..m {
                let r_ai = rx[a * m + i];
                if r_ai.abs() <= 1e-15 {
                    continue;
                }
                let yi = &yc[i * out_dim..(i + 1) * out_dim];
                for j in 0..out_dim {
                    out_r[j] += r_ai * yi[j];
                }
            }
        }
        let mut gram = vec![0.0f64; rx_dim * rx_dim];
        for a in 0..rx_dim {
            let ba = &b_mat[a * out_dim..(a + 1) * out_dim];
            for b in a..rx_dim {
                let bb = &b_mat[b * out_dim..(b + 1) * out_dim];
                let mut dot = 0.0f64;
                for j in 0..out_dim {
                    dot += ba[j] * bb[j];
                }
                gram[a * rx_dim + b] = dot;
                gram[b * rx_dim + a] = dot;
            }
        }
        let (evals, evecs) = cyclic_jacobi_symmetric_eigen(&gram, rx_dim);
        let sigma_max = evals.first().copied().unwrap_or(0.0).max(0.0).sqrt();
        if sigma_max <= 1e-12 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let thresh = sigma_max * 1e-9;
        let mut u_cols = Vec::new();
        let mut v_cols = Vec::new();
        let mut sigmas = Vec::new();
        for (k, &ev) in evals.iter().enumerate() {
            if sigmas.len() >= rank_cap {
                break;
            }
            let s = ev.max(0.0).sqrt();
            if s <= thresh {
                break;
            }
            let mut uk = vec![0.0f64; in_dim];
            let mut vk = vec![0.0f64; out_dim];
            for a in 0..rx_dim {
                let e_ak = evecs[a * rx_dim + k];
                if e_ak.abs() <= 1e-15 {
                    continue;
                }
                let qa = &qx[a];
                for j in 0..in_dim {
                    uk[j] += e_ak * qa[j];
                }
                let ba = &b_mat[a * out_dim..(a + 1) * out_dim];
                let coeff = e_ak / s;
                for j in 0..out_dim {
                    vk[j] += coeff * ba[j];
                }
            }
            u_cols.push(uk);
            v_cols.push(vk);
            sigmas.push(s);
        }
        reorthogonalize_mgs(&mut u_cols);
        reorthogonalize_mgs(&mut v_cols);
        let r = u_cols.len().min(v_cols.len()).min(sigmas.len());
        u_cols.truncate(r);
        v_cols.truncate(r);
        sigmas.truncate(r);
        return Ok((u_cols, v_cols, sigmas));
    }

    // Primal path: form M = Xc^T Yc [in_dim x out_dim].
    let mut mat = vec![0.0f64; in_dim * out_dim];
    for i in 0..m {
        let xi = &xc[i * in_dim..(i + 1) * in_dim];
        let yi = &yc[i * out_dim..(i + 1) * out_dim];
        for r in 0..in_dim {
            let xir = xi[r];
            if xir.abs() <= 1e-15 {
                continue;
            }
            let out_r = &mut mat[r * out_dim..(r + 1) * out_dim];
            for c in 0..out_dim {
                out_r[c] += xir * yi[c];
            }
        }
    }

    if in_dim <= out_dim {
        let mut gram = vec![0.0f64; in_dim * in_dim];
        for i in 0..in_dim {
            let mi = &mat[i * out_dim..(i + 1) * out_dim];
            for j in i..in_dim {
                let mj = &mat[j * out_dim..(j + 1) * out_dim];
                let mut dot = 0.0f64;
                for c in 0..out_dim {
                    dot += mi[c] * mj[c];
                }
                gram[i * in_dim + j] = dot;
                gram[j * in_dim + i] = dot;
            }
        }
        let (evals, evecs) = cyclic_jacobi_symmetric_eigen(&gram, in_dim);
        let sigma_max = evals.first().copied().unwrap_or(0.0).max(0.0).sqrt();
        if sigma_max <= 1e-12 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let thresh = sigma_max * 1e-9;
        let mut u_cols = Vec::new();
        let mut v_cols = Vec::new();
        let mut sigmas = Vec::new();
        for (k, &ev) in evals.iter().enumerate() {
            if sigmas.len() >= rank_cap {
                break;
            }
            let s = ev.max(0.0).sqrt();
            if s <= thresh {
                break;
            }
            let mut uk = vec![0.0f64; in_dim];
            let mut vk = vec![0.0f64; out_dim];
            for i in 0..in_dim {
                let u_ik = evecs[i * in_dim + k];
                uk[i] = u_ik;
                if u_ik.abs() <= 1e-15 {
                    continue;
                }
                let coeff = u_ik / s;
                let mi = &mat[i * out_dim..(i + 1) * out_dim];
                for c in 0..out_dim {
                    vk[c] += coeff * mi[c];
                }
            }
            u_cols.push(uk);
            v_cols.push(vk);
            sigmas.push(s);
        }
        reorthogonalize_mgs(&mut u_cols);
        reorthogonalize_mgs(&mut v_cols);
        let r = u_cols.len().min(v_cols.len()).min(sigmas.len());
        u_cols.truncate(r);
        v_cols.truncate(r);
        sigmas.truncate(r);
        Ok((u_cols, v_cols, sigmas))
    } else {
        let mut gram = vec![0.0f64; out_dim * out_dim];
        for i in 0..out_dim {
            for j in i..out_dim {
                let mut dot = 0.0f64;
                for r in 0..in_dim {
                    dot += mat[r * out_dim + i] * mat[r * out_dim + j];
                }
                gram[i * out_dim + j] = dot;
                gram[j * out_dim + i] = dot;
            }
        }
        let (evals, evecs) = cyclic_jacobi_symmetric_eigen(&gram, out_dim);
        let sigma_max = evals.first().copied().unwrap_or(0.0).max(0.0).sqrt();
        if sigma_max <= 1e-12 {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let thresh = sigma_max * 1e-9;
        let mut u_cols = Vec::new();
        let mut v_cols = Vec::new();
        let mut sigmas = Vec::new();
        for (k, &ev) in evals.iter().enumerate() {
            if sigmas.len() >= rank_cap {
                break;
            }
            let s = ev.max(0.0).sqrt();
            if s <= thresh {
                break;
            }
            let mut uk = vec![0.0f64; in_dim];
            let mut vk = vec![0.0f64; out_dim];
            for c in 0..out_dim {
                vk[c] = evecs[c * out_dim + k];
            }
            for r in 0..in_dim {
                let mr = &mat[r * out_dim..(r + 1) * out_dim];
                let mut dot = 0.0f64;
                for c in 0..out_dim {
                    dot += mr[c] * vk[c];
                }
                uk[r] = dot / s;
            }
            u_cols.push(uk);
            v_cols.push(vk);
            sigmas.push(s);
        }
        reorthogonalize_mgs(&mut u_cols);
        reorthogonalize_mgs(&mut v_cols);
        let r = u_cols.len().min(v_cols.len()).min(sigmas.len());
        u_cols.truncate(r);
        v_cols.truncate(r);
        sigmas.truncate(r);
        Ok((u_cols, v_cols, sigmas))
    }
}

/// Computes the Moschella et al. (ICLR 2023) relative representation of `x` against `anchor_sources`.
///
/// The resulting L2-normalized vector of cosine similarities `[cos(x, a_0), ..., cos(x, a_{k-1})]`
/// is strictly invariant to any orthogonal rotation/reflection of the encoder space.
pub fn relative_representation(x: &[f32], anchor_sources: &[Vec<f32>]) -> Vec<f32> {
    if anchor_sources.is_empty() {
        return Vec::new();
    }
    let rel: Vec<f32> = anchor_sources
        .iter()
        .map(|a| neuroaxis_core::cosine_similarity(x, a))
        .collect();
    if l2_norm(&rel) > 1e-6 {
        l2_normalize(&rel)
    } else {
        rel
    }
}

/// Summary returned by [`semantic_drift_compensation`].
#[derive(Debug, Clone, PartialEq)]
pub struct SdcReport {
    pub modality: ModalityId,
    pub prototypes_updated: usize,
    pub mean_shift: f32,
}

/// Semantic Drift Compensation (Yu et al., CVPR 2020) for encoder swaps or adapter updates.
///
/// Translates every stored `modality_prototype` in `memory` for `modality` by a Gaussian
/// kernel-weighted average of observed anchor drift vectors `(z_new - z_old)` and updates
/// `AssociativeMemory` (which also marks affected VRAM rows dirty).
pub fn semantic_drift_compensation(
    memory: &mut AssociativeMemory,
    modality: &ModalityId,
    old_new_anchors: &[(Vec<f32>, Vec<f32>)],
    sigma: f32,
) -> Result<SdcReport, WorkspaceError> {
    if old_new_anchors.is_empty() {
        return Ok(SdcReport {
            modality: modality.clone(),
            prototypes_updated: 0,
            mean_shift: 0.0,
        });
    }
    let dim = old_new_anchors[0].0.len();
    if dim == 0 {
        return Err(WorkspaceError::InvalidConfig(
            "SDC anchor vectors must be non-empty".to_string(),
        ));
    }
    let two_sigma_sq = (2.0 * sigma.max(0.05) * sigma.max(0.05)) as f64;
    let deltas: Vec<Vec<f32>> = old_new_anchors
        .iter()
        .filter(|(old_v, new_v)| old_v.len() == dim && new_v.len() == dim)
        .map(|(old_v, new_v)| {
            old_v
                .iter()
                .zip(new_v.iter())
                .map(|(&o, &n)| n - o)
                .collect()
        })
        .collect();
    if deltas.is_empty() {
        return Ok(SdcReport {
            modality: modality.clone(),
            prototypes_updated: 0,
            mean_shift: 0.0,
        });
    }

    let protos = memory.modality_prototypes_for(modality);
    let mut updated_count = 0usize;
    let mut shift_sum = 0.0f32;

    for (cid, proto) in protos {
        if proto.len() != dim {
            continue;
        }
        let mut weights = Vec::with_capacity(deltas.len());
        let mut w_sum = 0.0f64;
        for (old_v, _) in old_new_anchors.iter().filter(|(o, n)| o.len() == dim && n.len() == dim) {
            let dist = l2_distance(&proto, old_v) as f64;
            let w = (-(dist * dist) / two_sigma_sq).exp();
            weights.push(w);
            w_sum += w;
        }
        let mut shifted = proto.clone();
        if w_sum > 1e-12 {
            for (w, delta) in weights.iter().zip(deltas.iter()) {
                let norm_w = (*w / w_sum) as f32;
                for (dst, &d) in shifted.iter_mut().zip(delta.iter()) {
                    *dst += norm_w * d;
                }
            }
        } else {
            let inv = 1.0 / (deltas.len() as f32);
            for delta in &deltas {
                for (dst, &d) in shifted.iter_mut().zip(delta.iter()) {
                    *dst += inv * d;
                }
            }
        }
        let normalized = if l2_norm(&shifted) > 1e-6 {
            l2_normalize(&shifted)
        } else {
            proto.clone()
        };
        shift_sum += l2_distance(&proto, &normalized);
        memory.update_perceptual_embedding(cid, modality.clone(), normalized, true)?;
        updated_count += 1;
    }

    Ok(SdcReport {
        modality: modality.clone(),
        prototypes_updated: updated_count,
        mean_shift: if updated_count > 0 {
            shift_sum / (updated_count as f32)
        } else {
            0.0
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::{cosine_similarity, deterministic_unit_vec, stable_hash};
    use neuroaxis_memory::seed_english_lexicon;

    /// Applies a deterministic orthogonal Householder reflection `H = I - 2 u u^T` to `v`.
    fn householder_rotate(v: &[f32], u: &[f32]) -> Vec<f32> {
        let dot: f32 = v.iter().zip(u.iter()).map(|(a, b)| a * b).sum();
        v.iter()
            .zip(u.iter())
            .map(|(&vi, &ui)| vi - 2.0 * dot * ui)
            .collect()
    }

    fn build_orthonormal_cols(seed: &[u8], rows: usize, cols: usize) -> Vec<Vec<f64>> {
        let mut qs: Vec<Vec<f64>> = (0..cols)
            .map(|c| {
                let mut h = seed.to_vec();
                h.extend_from_slice(&(c as u32).to_le_bytes());
                deterministic_unit_vec(stable_hash(&h), rows)
                    .into_iter()
                    .map(f64::from)
                    .collect()
            })
            .collect();
        reorthogonalize_mgs(&mut qs);
        qs
    }

    fn apply_isometry(x: &[f32], q_in: &[Vec<f64>], q_out: &[Vec<f64>]) -> Vec<f32> {
        let r = q_in.len().min(q_out.len());
        let out_dim = q_out[0].len();
        let mut y = vec![0.0f64; out_dim];
        for k in 0..r {
            let mut dot = 0.0f64;
            for (xv, &qv) in x.iter().zip(q_in[k].iter()) {
                dot += f64::from(*xv) * qv;
            }
            for (dst, &ov) in y.iter_mut().zip(q_out[k].iter()) {
                *dst += dot * ov;
            }
        }
        l2_normalize(&y.into_iter().map(|v| v as f32).collect::<Vec<f32>>())
    }

    #[test]
    fn procrustes_rejects_cross_modal_linear_alignment_r376() {
        let anchors = vec![AnchorPair {
            source_vec: deterministic_unit_vec(stable_hash(b"xm_s"), 32),
            target_hub_vec: deterministic_unit_vec(stable_hash(b"xm_t"), 32),
            concept_id: None,
        }];
        let err = AlignedEncoderBridge::fit_procrustes(
            ModalityId::vision(),
            ModalityId::text(),
            &anchors,
            true,
            None,
        )
        .expect_err("R-376 must forbid linear cross-modal alignment");
        assert!(
            err.to_string().contains("R-376"),
            "unexpected error message: {err}"
        );
    }

    #[test]
    fn procrustes_preserves_origin_rotation_and_stiefel_orthogonality() {
        let dim = 64usize;
        let u1 = deterministic_unit_vec(stable_hash(b"h1"), dim);
        let u2 = deterministic_unit_vec(stable_hash(b"h2"), dim);
        let rot = |x: &[f32]| householder_rotate(&householder_rotate(x, &u1), &u2);

        let anchors: Vec<AnchorPair> = (0..96usize)
            .map(|i| {
                let s = deterministic_unit_vec(stable_hash(format!("orth_{i}").as_bytes()), dim);
                AnchorPair {
                    source_vec: s.clone(),
                    target_hub_vec: rot(&s),
                    concept_id: Some(ConceptId(i as u32)),
                }
            })
            .collect();

        let bridge = AlignedEncoderBridge::fit_procrustes(
            ModalityId::vision(),
            ModalityId::vision(),
            &anchors,
            false,
            None,
        )
        .expect("square procrustes fit");
        assert_eq!(bridge.spectral_rank, dim);
        let orth_err = bridge.stiefel_orthogonality_error();
        assert!(orth_err < 1e-4, "expected Stiefel err < 1e-4, got {orth_err:.2e}");

        // Verify zero cosine distortion on unseen test vectors.
        for i in 0..24usize {
            let s = deterministic_unit_vec(stable_hash(format!("orth_test_{i}").as_bytes()), dim);
            let t = rot(&s);
            let p = bridge.project(&s).expect("project");
            let c = cosine_similarity(&p, &t);
            assert!(c > 1.0 - 1e-5, "expected zero distortion, got cos={c:.7}");
        }

        // Verify JSON serde round-trip.
        let json = serde_json::to_string(&bridge).expect("serialize");
        let back: AlignedEncoderBridge = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back.spectral_rank, bridge.spectral_rank);
        assert_eq!(back.source_modality, ModalityId::vision());
        assert_eq!(back.target_modality, ModalityId::vision());
    }

    #[test]
    fn aligned_encoder_bridge_achieves_high_top1_and_transitive_composition() {
        let in_dim = 128usize;
        let mid_dim = 64usize;
        let out_dim = 256usize;
        let q_a = build_orthonormal_cols(b"qa", in_dim, 32);
        let q_b = build_orthonormal_cols(b"qb", mid_dim, 32);
        let q_c = build_orthonormal_cols(b"qc", out_dim, 32);

        let gap_src: Vec<f32> = (0..in_dim).map(|i| if i % 2 == 0 { 0.15 } else { -0.10 }).collect();
        let gap_mid: Vec<f32> = (0..mid_dim).map(|i| if i % 3 == 0 { 0.08 } else { -0.05 }).collect();
        let gap_tgt = deterministic_unit_vec(stable_hash(b"gap_tgt_c"), out_dim);

        let mut anc_ac = Vec::with_capacity(160);
        let mut anc_ab = Vec::with_capacity(160);
        let mut anc_bc = Vec::with_capacity(160);
        for i in 0..160usize {
            let lat = deterministic_unit_vec(stable_hash(format!("lat_{i}").as_bytes()), 32);
            let s_a_base = apply_isometry(&lat, &build_orthonormal_cols(b"id32", 32, 32), &q_a);
            let s_b_base = apply_isometry(&lat, &build_orthonormal_cols(b"id32", 32, 32), &q_b);
            let s_c_base = apply_isometry(&lat, &build_orthonormal_cols(b"id32", 32, 32), &q_c);
            let s_a: Vec<f32> = s_a_base.iter().zip(gap_src.iter()).map(|(a, b)| a + b).collect();
            let s_b: Vec<f32> = s_b_base.iter().zip(gap_mid.iter()).map(|(a, b)| a + b).collect();
            let s_c: Vec<f32> = s_c_base.iter().zip(gap_tgt.iter()).map(|(a, b)| a + 0.15 * b).collect();
            anc_ac.push(AnchorPair { source_vec: s_a.clone(), target_hub_vec: s_c.clone(), concept_id: None });
            anc_ab.push(AnchorPair { source_vec: s_a, target_hub_vec: s_b.clone(), concept_id: None });
            anc_bc.push(AnchorPair { source_vec: s_b, target_hub_vec: s_c, concept_id: None });
        }

        // Dual path (M <= in_dim) & primal path (M > in_dim).
        let dual_ac = AlignedEncoderBridge::fit_procrustes(
            ModalityId::vision(), ModalityId::vision(), &anc_ac[..48], true, None,
        ).expect("dual fit");
        let b_ac = AlignedEncoderBridge::fit_procrustes(
            ModalityId::vision(), ModalityId::vision(), &anc_ac, true, Some(32),
        ).expect("primal ac");
        let b_ab = AlignedEncoderBridge::fit_procrustes(
            ModalityId::vision(), ModalityId::vision(), &anc_ab, true, Some(32),
        ).expect("primal ab");
        let b_bc = AlignedEncoderBridge::fit_procrustes(
            ModalityId::vision(), ModalityId::vision(), &anc_bc, true, Some(32),
        ).expect("primal bc");
        let b_comp = b_ab.compose(&b_bc).expect("compose A->B->C");
        assert!(dual_ac.stiefel_orthogonality_error() < 1e-4);
        assert!(b_ac.stiefel_orthogonality_error() < 1e-4);

        let mut test_a = Vec::new();
        let mut test_c = Vec::new();
        for i in 0..32usize {
            let lat = deterministic_unit_vec(stable_hash(format!("lat_t_{i}").as_bytes()), 32);
            let s_a_base = apply_isometry(&lat, &build_orthonormal_cols(b"id32", 32, 32), &q_a);
            let s_c_base = apply_isometry(&lat, &build_orthonormal_cols(b"id32", 32, 32), &q_c);
            test_a.push(s_a_base.iter().zip(gap_src.iter()).map(|(a, b)| a + b).collect::<Vec<f32>>());
            test_c.push(l2_normalize(&s_c_base.iter().zip(gap_tgt.iter()).map(|(a, b)| a + 0.15 * b).collect::<Vec<f32>>()));
        }

        let mut hits = 0usize;
        let mut dir_cos = 0.0f32;
        let mut cmp_cos = 0.0f32;
        for (i, sa) in test_a.iter().enumerate() {
            let p_dir = b_ac.project(sa).expect("project dir");
            let p_cmp = b_comp.project(sa).expect("project comp");
            dir_cos += cosine_similarity(&p_dir, &test_c[i]);
            cmp_cos += cosine_similarity(&p_cmp, &test_c[i]);
            let best = test_c
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| cosine_similarity(&p_dir, a).total_cmp(&cosine_similarity(&p_dir, b)))
                .map(|(idx, _)| idx);
            if best == Some(i) {
                hits += 1;
            }
        }
        let top1 = (hits as f32) / (test_a.len() as f32);
        let retention = cmp_cos / dir_cos.max(1e-6);
        assert!(top1 >= 0.90, "expected top-1 >= 0.90, got {top1:.3}");
        assert!(retention >= 0.97, "expected transitive retention >= 0.97, got {retention:.4}");
    }

    #[test]
    fn relative_representation_is_strictly_invariant_to_orthogonal_rotation() {
        let dim = 64usize;
        let u = deterministic_unit_vec(stable_hash(b"householder_axis"), dim);
        let anchors: Vec<Vec<f32>> = (0..16)
            .map(|i| deterministic_unit_vec(stable_hash(format!("rel_anc_{i}").as_bytes()), dim))
            .collect();
        let rotated_anchors: Vec<Vec<f32>> = anchors.iter().map(|a| householder_rotate(a, &u)).collect();

        let x = deterministic_unit_vec(stable_hash(b"query_point"), dim);
        let x_rot = householder_rotate(&x, &u);

        let r1 = relative_representation(&x, &anchors);
        let r2 = relative_representation(&x_rot, &rotated_anchors);
        let max_diff = r1
            .iter()
            .zip(r2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "relative representation rotation diff={max_diff}");
    }

    #[test]
    fn semantic_drift_compensation_translates_stored_prototypes_smoothly() {
        let dim = 32usize;
        let mut memory = seed_english_lexicon(dim);
        let modality = ModalityId::audio();
        let shift = deterministic_unit_vec(stable_hash(b"encoder_drift_vec"), dim);

        let cids: Vec<ConceptId> = memory.concept_order().iter().copied().take(6).collect();
        let mut old_new = Vec::new();
        for &cid in &cids {
            let old_p = deterministic_unit_vec(stable_hash(format!("p_{}", cid.0).as_bytes()), dim);
            let new_p = l2_normalize(
                &old_p
                    .iter()
                    .zip(shift.iter())
                    .map(|(a, b)| a + 0.35 * b)
                    .collect::<Vec<f32>>(),
            );
            memory
                .update_perceptual_embedding(cid, modality.clone(), old_p.clone(), true)
                .expect("store proto");
            old_new.push((old_p, new_p));
        }

        // Use first 4 as SDC anchors, check held-out 5th & 6th prototypes also shift toward new_p.
        let report = semantic_drift_compensation(&mut memory, &modality, &old_new[..4], 1.2)
            .expect("sdc");
        assert_eq!(report.prototypes_updated, 6);
        assert!(report.mean_shift > 0.05);

        let updated_protos: std::collections::HashMap<ConceptId, Vec<f32>> =
            memory.modality_prototypes_for(&modality).into_iter().collect();
        for idx in 4..6 {
            let cid = cids[idx];
            let (ref old_p, ref new_p) = old_new[idx];
            let after_p = &updated_protos[&cid];
            assert!(
                cosine_similarity(after_p, new_p) > cosine_similarity(old_p, new_p),
                "SDC must move held-out prototype closer to new encoder frame"
            );
        }
    }
}
