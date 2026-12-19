//! Swappable Encoder Alignment, Relative Representations & Semantic Drift Compensation (`M31`).
//!
//! Enables hot-swapping an external perceptual encoder (different architecture, rotation, or
//! dimensionality) without retraining `neuroaxis`'s frozen 512d core:
//! - [`AlignedEncoderBridge::fit`]: closed-form dual/primal ridge linear alignment in `f64` with
//!   optional Liang et al. (NeurIPS 2022) modality-gap mean debiasing.
//! - [`relative_representation`]: Moschella et al. (ICLR 2023) anchor-relative cosine coordinates,
//!   strictly invariant to orthogonal/isometric re-parameterizations of the encoder space.
//! - [`semantic_drift_compensation`]: Yu et al. (CVPR 2020) kernel-weighted prototype translation
//!   that migrates previously stored `modality_prototypes` into the new encoder's coordinate frame
//!   without re-encoding historical raw data.

use neuroaxis_core::{ConceptId, ModalityId, l2_distance, l2_norm, l2_normalize};
use neuroaxis_memory::AssociativeMemory;

use crate::model::WorkspaceError;

/// Paired anchor linking an external encoder vector to a target hub embedding in `neuroaxis`'s space.
#[derive(Debug, Clone, PartialEq)]
pub struct AnchorPair {
    pub source_vec: Vec<f32>,
    pub target_hub_vec: Vec<f32>,
    pub concept_id: Option<ConceptId>,
}

/// Closed-form ridge linear alignment bridge (`source_dim -> hub_dim`) with optional modality-gap
/// mean debiasing (`y = l2_norm((x - mu_s) W + mu_t)`).
#[derive(Debug, Clone, PartialEq)]
pub struct AlignedEncoderBridge {
    pub in_dim: usize,
    pub out_dim: usize,
    pub source_mean: Option<Vec<f32>>,
    pub target_mean: Option<Vec<f32>>,
    /// Row-major `[in_dim, out_dim]` alignment matrix `W`.
    pub matrix: Vec<f32>,
    pub ridge_lambda: f64,
    pub num_anchors: usize,
}

impl AlignedEncoderBridge {
    /// Fits a ridge linear bridge `W = argmin_W ||X_c W - Y_c||_F^2 + lambda ||W||_F^2` in `f64`.
    ///
    /// Automatically selects the dual solve (`M × M`) when `anchors.len() <= in_dim` and the
    /// primal solve (`in_dim × in_dim`) when `anchors.len() > in_dim`.
    pub fn fit(
        anchors: &[AnchorPair],
        ridge_lambda: f64,
        debias_modality_gap: bool,
    ) -> Result<Self, WorkspaceError> {
        let m = anchors.len();
        if m == 0 {
            return Err(WorkspaceError::InvalidConfig(
                "AlignedEncoderBridge::fit requires at least 1 anchor pair".to_string(),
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

        let lambda = ridge_lambda.max(1e-8);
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

        let w_f64 = if m <= in_dim {
            // Dual ridge: (Xc Xc^T + lambda I_m) A = Yc, then W = Xc^T A.
            let mut gram = vec![0.0f64; m * m];
            for i in 0..m {
                for j in i..m {
                    let mut dot = 0.0f64;
                    let ri = &xc[i * in_dim..(i + 1) * in_dim];
                    let rj = &xc[j * in_dim..(j + 1) * in_dim];
                    for d in 0..in_dim {
                        dot += ri[d] * rj[d];
                    }
                    if i == j {
                        dot += lambda;
                    }
                    gram[i * m + j] = dot;
                    gram[j * m + i] = dot;
                }
            }
            let dual_a = solve_linear_system_multi_rhs(&gram, &yc, m, out_dim)?;
            let mut w = vec![0.0f64; in_dim * out_dim];
            for d in 0..in_dim {
                for i in 0..m {
                    let x_id = xc[i * in_dim + d];
                    if x_id.abs() <= 1e-15 {
                        continue;
                    }
                    let a_row = &dual_a[i * out_dim..(i + 1) * out_dim];
                    let w_row = &mut w[d * out_dim..(d + 1) * out_dim];
                    for k in 0..out_dim {
                        w_row[k] += x_id * a_row[k];
                    }
                }
            }
            w
        } else {
            // Primal ridge: (Xc^T Xc + lambda I_d) W = Xc^T Yc.
            let mut xtx = vec![0.0f64; in_dim * in_dim];
            let mut xty = vec![0.0f64; in_dim * out_dim];
            for i in 0..m {
                let xi = &xc[i * in_dim..(i + 1) * in_dim];
                let yi = &yc[i * out_dim..(i + 1) * out_dim];
                for r in 0..in_dim {
                    let xir = xi[r];
                    if xir.abs() <= 1e-15 {
                        continue;
                    }
                    for c in r..in_dim {
                        xtx[r * in_dim + c] += xir * xi[c];
                    }
                    let rhs_row = &mut xty[r * out_dim..(r + 1) * out_dim];
                    for k in 0..out_dim {
                        rhs_row[k] += xir * yi[k];
                    }
                }
            }
            for r in 0..in_dim {
                xtx[r * in_dim + r] += lambda;
                for c in (r + 1)..in_dim {
                    xtx[c * in_dim + r] = xtx[r * in_dim + c];
                }
            }
            solve_linear_system_multi_rhs(&xtx, &xty, in_dim, out_dim)?
        };

        let matrix: Vec<f32> = w_f64.into_iter().map(|v| v as f32).collect();
        let (source_mean, target_mean) = if debias_modality_gap {
            (
                Some(x_mean.into_iter().map(|v| v as f32).collect()),
                Some(y_mean.into_iter().map(|v| v as f32).collect()),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            in_dim,
            out_dim,
            source_mean,
            target_mean,
            matrix,
            ridge_lambda: lambda,
            num_anchors: m,
        })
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
        let mut out = match &self.target_mean {
            Some(tm) => tm.clone(),
            None => vec![0.0f32; self.out_dim],
        };
        for (i, &xi_raw) in x.iter().enumerate() {
            let xi = match &self.source_mean {
                Some(sm) => xi_raw - sm[i],
                None => xi_raw,
            };
            if xi.abs() <= 1e-8 {
                continue;
            }
            let row = &self.matrix[i * self.out_dim..(i + 1) * self.out_dim];
            for (dst, &w) in out.iter_mut().zip(row.iter()) {
                *dst += xi * w;
            }
        }
        let norm = l2_normalize(&out);
        if l2_norm(&norm) <= 1e-6 {
            return Err(WorkspaceError::InvalidConfig(
                "AlignedEncoderBridge produced zero-energy projection".to_string(),
            ));
        }
        Ok(norm)
    }
}

/// Solves `A X = B` for symmetric/general square `A` (`n × n`) and multi-column `B` (`n × rhs_cols`)
/// using Gaussian elimination with partial pivoting in `f64`.
fn solve_linear_system_multi_rhs(
    a_flat: &[f64],
    b_flat: &[f64],
    n: usize,
    rhs_cols: usize,
) -> Result<Vec<f64>, WorkspaceError> {
    if n == 0 || a_flat.len() != n * n || b_flat.len() != n * rhs_cols {
        return Err(WorkspaceError::InvalidConfig(
            "invalid linear system dimensions".to_string(),
        ));
    }
    let mut a = a_flat.to_vec();
    let mut b = b_flat.to_vec();

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > pivot_abs {
                pivot_abs = v;
                pivot_row = r;
            }
        }
        if pivot_abs <= 1e-14 {
            return Err(WorkspaceError::InvalidConfig(
                "singular matrix in ridge alignment solver".to_string(),
            ));
        }
        if pivot_row != col {
            for k in col..n {
                a.swap(col * n + k, pivot_row * n + k);
            }
            for k in 0..rhs_cols {
                b.swap(col * rhs_cols + k, pivot_row * rhs_cols + k);
            }
        }

        let pivot = a[col * n + col];
        for r in (col + 1)..n {
            let factor = a[r * n + col] / pivot;
            if factor.abs() <= 1e-15 {
                continue;
            }
            a[r * n + col] = 0.0;
            for k in (col + 1)..n {
                a[r * n + k] -= factor * a[col * n + k];
            }
            for k in 0..rhs_cols {
                b[r * rhs_cols + k] -= factor * b[col * rhs_cols + k];
            }
        }
    }

    let mut x = vec![0.0f64; n * rhs_cols];
    for r in (0..n).rev() {
        let diag = a[r * n + r];
        for k in 0..rhs_cols {
            let mut sum = b[r * rhs_cols + k];
            for c in (r + 1)..n {
                sum -= a[r * n + c] * x[c * rhs_cols + k];
            }
            x[r * rhs_cols + k] = sum / diag;
        }
    }
    Ok(x)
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
        v.iter().zip(u.iter()).map(|(&vi, &ui)| vi - 2.0 * dot * ui).collect()
    }

    #[test]
    fn aligned_encoder_bridge_achieves_high_top1_on_rotated_128d_encoder() {
        let in_dim = 128usize;
        let out_dim = 512usize;
        // Build a synthetic linear map from 128d source space into 512d hub space + modality-gap shift.
        let mut true_w = vec![0.0f32; in_dim * out_dim];
        for r in 0..in_dim {
            let row = deterministic_unit_vec(stable_hash(format!("true_w_{r}").as_bytes()), out_dim);
            true_w[r * out_dim..(r + 1) * out_dim].copy_from_slice(&row);
        }
        let gap_src: Vec<f32> = (0..in_dim).map(|i| if i % 2 == 0 { 0.25 } else { -0.15 }).collect();
        let gap_tgt = deterministic_unit_vec(stable_hash(b"modality_gap_hub"), out_dim);

        let project_true = |x: &[f32]| -> Vec<f32> {
            let mut y = gap_tgt.clone();
            for i in 0..in_dim {
                let xi = x[i] - gap_src[i];
                for j in 0..out_dim {
                    y[j] += xi * true_w[i * out_dim + j];
                }
            }
            l2_normalize(&y)
        };

        // 160 training anchors (> in_dim -> primal solve) and 32 held-out test vectors.
        let mut anchors = Vec::with_capacity(160);
        for i in 0..160usize {
            let base = deterministic_unit_vec(stable_hash(format!("anc_{i}").as_bytes()), in_dim);
            let src: Vec<f32> = base.iter().zip(gap_src.iter()).map(|(a, b)| a + b).collect();
            let tgt = project_true(&src);
            anchors.push(AnchorPair {
                source_vec: src,
                target_hub_vec: tgt,
                concept_id: Some(ConceptId(i as u32)),
            });
        }

        // Also test dual solve path (M <= in_dim).
        let dual_bridge = AlignedEncoderBridge::fit(&anchors[..64], 1e-2, true).expect("dual fit");
        let primal_bridge = AlignedEncoderBridge::fit(&anchors, 1e-3, true).expect("primal fit");
        assert_eq!(dual_bridge.in_dim, in_dim);
        assert_eq!(primal_bridge.out_dim, out_dim);

        let mut test_src = Vec::new();
        let mut test_tgt = Vec::new();
        for i in 0..32usize {
            let base = deterministic_unit_vec(stable_hash(format!("test_{i}").as_bytes()), in_dim);
            let src: Vec<f32> = base.iter().zip(gap_src.iter()).map(|(a, b)| a + b).collect();
            test_tgt.push(project_true(&src));
            test_src.push(src);
        }

        let mut hits = 0usize;
        for (i, src) in test_src.iter().enumerate() {
            let pred = primal_bridge.project(src).expect("project");
            let best = test_tgt
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| {
                    cosine_similarity(&pred, a).total_cmp(&cosine_similarity(&pred, b))
                })
                .map(|(idx, _)| idx);
            if best == Some(i) {
                hits += 1;
            }
        }
        let top1 = (hits as f32) / (test_src.len() as f32);
        assert!(top1 >= 0.90, "expected aligned bridge top-1 >= 0.90, got {top1:.3}");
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
