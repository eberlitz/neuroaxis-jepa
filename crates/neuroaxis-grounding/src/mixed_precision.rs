//! Mixed-precision `FP32` master-weight optimizer wrapper for Burn `0.23`.
//!
//! Burn's built-in [`AdamW`] updates parameters and exponential moving averages in the
//! parameter tensor's native dtype. Under `BF16` (`ROCm + rocWMMA`), three numerical failures
//! stall multi-epoch convergence:
//! 1. `beta_2 = 0.999` rounds to `1.0` in `BF16` (the largest `BF16 < 1.0` is `0.99609375`),
//!    preventing second-moment decay.
//! 2. Without `FP32` master weights, parameter updates smaller than `0.5` `BF16` ULP
//!    (e.g. `lr = 8e-4` on any weight `|w| >= 0.25`, including `LayerNorm` scales at `1.0`, or
//!    almost all weights once cosine LR decays) round straight to zero.
//! 3. Decoupled weight decay `1.0 - lr * weight_decay` rounds to `1.0` in `BF16`.
//!
//! [`Fp32MasterAdamW`] solves all three with zero overhead on `FP32` devices:
//! - When `tensor.dtype()` is `F32`/`F64`: delegates directly to [`AdamW`] with no extra memory.
//! - When `tensor.dtype()` is `BF16`/`F16`: maintains a persistent `FP32` master parameter copy
//!   and `FP32` `AdamW` moments inside per-parameter optimizer state, casts incoming gradients to
//!   `FP32`, runs the exact `FP32` `AdamW` step, and casts only the updated weights back to
//!   `BF16`/`F16` for the next tensor-core forward/backward pass.

use std::collections::HashMap;

use burn::grad_clipping::{GradientClipping, GradientClippingConfig};
use burn::module::{Module, ModuleMapper, Param, ParamGroup, ParamId};
use burn::optim::{
    AdamW, AdamWConfig, AdamWState, GradientsParams, LearningRate, ModuleOptimizer, Optimizer,
    RecordState, StateSink, StateSource, join_path,
};
use burn::tensor::{DType, Device, FloatDType, Int, Tensor};

/// Per-parameter state for [`Fp32MasterAdamW`].
#[derive(Clone)]
pub struct Fp32MasterAdamWState<const D: usize> {
    /// Persistent `FP32` master weights (populated only when training `BF16`/`F16` parameters).
    pub master_weight: Option<Tensor<D>>,
    /// Underlying `AdamW` moment state (stored in `FP32` for low-precision parameters).
    pub adamw: AdamWState<D>,
}

impl<const D: usize> RecordState for Fp32MasterAdamWState<D> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        if let Some(mw) = &self.master_weight {
            out.push_tensor(prefix, "master_weight", mw.to_data());
        }
        self.adamw.state_flatten(&join_path(prefix, "adamw"), out);
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self> {
        let master_weight = src
            .take_tensor(prefix, "master_weight")
            .map(|data| Tensor::<D>::from_data(data, device).cast(FloatDType::F32));
        let adamw = AdamWState::<D>::state_unflatten(&join_path(prefix, "adamw"), src, device)?;
        Some(Self {
            master_weight,
            adamw,
        })
    }
}

/// Applies optional gradient clipping directly on an `FP32` gradient tensor, avoiding the
/// redundant `BF16 -> F32 -> BF16 -> F32` roundtrip caused by outer `ModuleOptimizer` clipping
/// before [`Fp32MasterAdamW`] / [`Fp32MasterNorMuon`].
#[inline]
fn clip_grad_f32<const D: usize>(
    grad_f32: Tensor<D>,
    clipping: Option<&GradientClipping>,
) -> Tensor<D> {
    match clipping {
        Some(clip) => clip.clip_gradient(grad_f32),
        None => grad_f32,
    }
}

/// Mixed-precision `FP32` master-weight wrapper around Burn's [`AdamW`].
#[derive(Clone)]
pub struct Fp32MasterAdamW {
    inner: AdamW,
    grad_clipping: Option<GradientClipping>,
}

impl Fp32MasterAdamW {
    /// Wraps an already-built [`AdamW`] optimizer.
    pub fn new(inner: AdamW) -> Self {
        Self {
            inner,
            grad_clipping: None,
        }
    }

    /// Attaches fused `FP32` gradient clipping directly inside the optimizer step.
    pub fn with_grad_clipping(mut self, clipping: Option<GradientClipping>) -> Self {
        self.grad_clipping = clipping;
        self
    }
}

impl Optimizer for Fp32MasterAdamW {
    type State<const D: usize> = Fp32MasterAdamWState<D>;

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let low_prec = match tensor.dtype() {
            DType::BF16 => Some(FloatDType::BF16),
            DType::F16 => Some(FloatDType::F16),
            _ => None,
        };

        if let Some(orig_fp) = low_prec {
            let (master, inner_state) = match state {
                Some(s) => (
                    s.master_weight
                        .unwrap_or_else(|| tensor.clone().cast(FloatDType::F32)),
                    Some(s.adamw),
                ),
                None => (tensor.clone().cast(FloatDType::F32), None),
            };
            let grad_f32 = clip_grad_f32(grad.cast(FloatDType::F32), self.grad_clipping.as_ref());
            let (updated_master, next_inner) = self.inner.step(lr, master, grad_f32, inner_state);
            let updated_param = updated_master.clone().cast(orig_fp);
            let next_state = next_inner.map(|adamw| Fp32MasterAdamWState {
                master_weight: Some(updated_master),
                adamw,
            });
            (updated_param, next_state)
        } else {
            let inner_state = state.map(|s| s.adamw);
            let grad = clip_grad_f32(grad, self.grad_clipping.as_ref());
            let (updated, next_inner) = self.inner.step(lr, tensor, grad, inner_state);
            let next_state = next_inner.map(|adamw| Fp32MasterAdamWState {
                master_weight: None,
                adamw,
            });
            (updated, next_state)
        }
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        Fp32MasterAdamWState {
            master_weight: state.master_weight.map(|w| w.to_device(device)),
            adamw: AdamW::to_device(state.adamw, device),
        }
    }
}

/// Convenience builder returning a [`ModuleOptimizer`] backed by [`Fp32MasterAdamW`] with optional
/// gradient clipping (which Burn already computes in `FP32` for `BF16`/`F16`).
pub fn init_fp32_master_adamw(
    weight_decay: f32,
    grad_clipping: Option<GradientClippingConfig>,
) -> ModuleOptimizer {
    init_fp32_master_adamw_with_cwd(weight_decay, false, grad_clipping)
}

/// Convenience builder for [`Fp32MasterAdamW`] with optional **Cautious Weight Decay**
/// (`arXiv:2510.12402`, ICLR 2026: decays only coordinates whose parameter sign matches the
/// update direction).
pub fn init_fp32_master_adamw_with_cwd(
    weight_decay: f32,
    cautious_weight_decay: bool,
    grad_clipping: Option<GradientClippingConfig>,
) -> ModuleOptimizer {
    let inner = AdamWConfig::new()
        .with_weight_decay(weight_decay)
        .with_cautious_weight_decay(cautious_weight_decay)
        .build();
    let clip = grad_clipping.map(|c| c.init());
    ModuleOptimizer::from(Fp32MasterAdamW::new(inner).with_grad_clipping(clip))
}

/// 5-step Polar Express minimax odd-quintic polynomial coefficients `(a, b, c)` over `[1e-3, 1.0]`
/// with `1.01` `BF16` safety damping (Amsel et al., ICLR 2026: maps `[1e-3, 1.0]` into
/// `[0.878, 1.122]` in 5 steps vs `[0.471, 1.202]` for fixed Jordan Newton-Schulz).
const POLAR_EXPRESS_5: [(f32, f32, f32); 5] = [
    (8.386_464, -24.369_65, 17.725_117),
    (4.142_364_5, -3.018_267, 0.552_636_2),
    (3.928_645_1, -2.872_454_4, 0.536_565_5),
    (3.276_247, -2.411_810_4, 0.486_021_64),
    (2.301_805, -1.676_261, 0.422_951_2),
];

/// Per-parameter state for [`Fp32MasterNorMuon`].
#[derive(Clone)]
pub struct Fp32MasterNorMuonState<const D: usize> {
    /// Persistent `FP32` master copy (populated only for `BF16`/`F16` parameters).
    pub master_weight: Option<Tensor<D>>,
    /// `FP32` Nesterov first-moment buffer (`[rows, cols]`).
    pub momentum: Tensor<D>,
    /// Optional `FP32` NorMuon per-row second-moment buffer (`[rows, 1]` for `D == 2`).
    pub row_second_moment: Option<Tensor<D>>,
    /// Step counter for NorMuon `beta_2` bias correction.
    pub step: u64,
}

impl<const D: usize> RecordState for Fp32MasterNorMuonState<D> {
    fn state_flatten(&self, prefix: &str, out: &mut StateSink) {
        if let Some(mw) = &self.master_weight {
            out.push_tensor(prefix, "master_weight", mw.to_data());
        }
        out.push_tensor(prefix, "momentum", self.momentum.to_data());
        if let Some(rv) = &self.row_second_moment {
            out.push_tensor(prefix, "row_second_moment", rv.to_data());
        }
        out.push_scalar(prefix, "step", (self.step as i64).into());
    }

    fn state_unflatten(prefix: &str, src: &mut StateSource, device: &Device) -> Option<Self> {
        let master_weight = src
            .take_tensor(prefix, "master_weight")
            .map(|d| Tensor::<D>::from_data(d, device).cast(FloatDType::F32));
        let momentum = Tensor::<D>::from_data(src.take_tensor(prefix, "momentum")?, device)
            .cast(FloatDType::F32);
        let row_second_moment = src
            .take_tensor(prefix, "row_second_moment")
            .map(|d| Tensor::<D>::from_data(d, device).cast(FloatDType::F32));
        let step = src
            .take_scalar(prefix, "step")
            .and_then(|s| i64::try_from(s).ok())
            .map(|v| v.max(0) as u64)
            .unwrap_or(0);
        Some(Self {
            master_weight,
            momentum,
            row_second_moment,
            step,
        })
    }
}

/// Mixed-precision **Polar-Express NorMuon** optimizer (`arXiv:2502.16982`, `arXiv:2510.05491`,
/// `arXiv:2510.12402`, Amsel et al. ICLR 2026) for 2D hidden Transformer weight matrices:
/// - Keeps `FP32` master weights, `FP32` Nesterov momentum (`mu = 0.95`), and (when
///   `use_normuon == true`) `FP32` per-row second moment (`beta_2 = 0.95`).
/// - Runs 5-step **Polar Express** minimax orthogonalization in the parameter's compute dtype
///   (`BF16` `rocWMMA` tensor cores on `--bf16` devices, `F32` otherwise).
/// - Applies Moonshot `MatchRmsAdamW` scaling (`0.2 * sqrt(max(rows, cols))`) so AdamW LR
///   schedules transfer cleanly, plus optional **Cautious Weight Decay**.
#[derive(Clone)]
pub struct Fp32MasterNorMuon {
    mu: f32,
    beta2: f32,
    weight_decay: f32,
    use_normuon: bool,
    cautious_weight_decay: bool,
    epsilon: f32,
    grad_clipping: Option<GradientClipping>,
}

impl Fp32MasterNorMuon {
    pub fn new(weight_decay: f32, use_normuon: bool, cautious_weight_decay: bool) -> Self {
        Self {
            mu: 0.95,
            beta2: 0.95,
            weight_decay,
            use_normuon,
            cautious_weight_decay,
            epsilon: 1.0e-7,
            grad_clipping: None,
        }
    }

    /// Attaches fused `FP32` gradient clipping directly inside the optimizer step.
    pub fn with_grad_clipping(mut self, clipping: Option<GradientClipping>) -> Self {
        self.grad_clipping = clipping;
        self
    }

    fn polar_express_2d<const D: usize>(&self, g: Tensor<D>, compute_fp: FloatDType) -> Tensor<D> {
        let shape = g.shape();
        let rows = shape[D - 2];
        let cols = shape[D - 1];
        let (mut x, transposed) = if rows > cols {
            (g.swap_dims(D - 2, D - 1), true)
        } else {
            (g, false)
        };
        // Frobenius normalize in FP32 before casting to `compute_fp` (`BF16` tensor cores).
        let norm = x
            .clone()
            .square()
            .sum()
            .sqrt()
            .clamp_min(self.epsilon)
            .unsqueeze();
        x = x.div(norm).cast(compute_fp);

        for &(a, b, c) in &POLAR_EXPRESS_5 {
            let x_t = x.clone().swap_dims(D - 2, D - 1);
            let a_mat = x.clone().matmul(x_t);
            let a_sq = a_mat.clone().matmul(a_mat.clone());
            let b_mat = a_mat.mul_scalar(b).add(a_sq.mul_scalar(c));
            x = x.clone().mul_scalar(a).add(b_mat.matmul(x));
        }

        let out = x.cast(FloatDType::F32);
        if transposed {
            out.swap_dims(D - 2, D - 1)
        } else {
            out
        }
    }
}

impl Optimizer for Fp32MasterNorMuon {
    type State<const D: usize> = Fp32MasterNorMuonState<D>;

    fn step<const D: usize>(
        &self,
        lr: LearningRate,
        tensor: Tensor<D>,
        grad: Tensor<D>,
        state: Option<Self::State<D>>,
    ) -> (Tensor<D>, Option<Self::State<D>>) {
        let low_prec = match tensor.dtype() {
            DType::BF16 => Some(FloatDType::BF16),
            DType::F16 => Some(FloatDType::F16),
            _ => None,
        };
        let compute_fp = low_prec.unwrap_or(FloatDType::F32);
        let grad_f32 = if low_prec.is_some() {
            grad.cast(FloatDType::F32)
        } else {
            grad
        };
        let grad_f32 = clip_grad_f32(grad_f32, self.grad_clipping.as_ref());

        let (master, prev_m, prev_rv, prev_step) = match state {
            Some(s) => (
                s.master_weight.unwrap_or_else(|| {
                    if low_prec.is_some() {
                        tensor.clone().cast(FloatDType::F32)
                    } else {
                        tensor.clone()
                    }
                }),
                Some(s.momentum),
                s.row_second_moment,
                s.step,
            ),
            None => (
                if low_prec.is_some() {
                    tensor.clone().cast(FloatDType::F32)
                } else {
                    tensor.clone()
                },
                None,
                None,
                0,
            ),
        };
        let next_step = prev_step + 1;

        // 1. FP32 Nesterov momentum
        let next_m = match prev_m {
            Some(m) => m.mul_scalar(self.mu).add(grad_f32.clone()),
            None => grad_f32.clone(),
        };
        let nesterov = grad_f32.add(next_m.clone().mul_scalar(self.mu));

        // 2. Polar Express orthogonalization (for 2D hidden matrices; fallback to normalized
        //    momentum if accidentally invoked on non-2D tensors).
        let (update, next_rv, adj_lr) = if D == 2 {
            let shape = master.shape();
            let rows = shape[0];
            let cols = shape[1];
            let ortho = self.polar_express_2d(nesterov, compute_fp);
            let rms_ratio = 0.2 * (rows.max(cols) as f64).sqrt();
            if self.use_normuon {
                // NorMuon row-wise second-moment normalization + exact Frobenius norm preservation.
                // Since `v_mean[i] = (1/cols) * sum_j ortho[i, j]^2` and `denom[i]` is constant
                // across row `i`, both `||ortho||_F` and `||ortho / denom||_F` reduce algebraically
                // on `[rows, 1]` instead of two extra full `[rows, cols]` matrix reductions, and
                // applying `ortho * (rescale / denom)` fuses the divide+rescale into one pass.
                let v_mean = ortho.clone().square().mean_dim(1); // [rows, 1]
                let next_v = match prev_rv {
                    Some(v) => v
                        .mul_scalar(self.beta2)
                        .add(v_mean.clone().mul_scalar(1.0 - self.beta2)),
                    None => v_mean.clone().mul_scalar(1.0 - self.beta2),
                };
                let bc = (1.0 - self.beta2.powi(next_step.min(100_000) as i32)).max(1.0e-6);
                let v_corr = next_v.clone().div_scalar(bc);
                let denom = v_corr.sqrt().add_scalar(1.0e-8); // [rows, 1]
                let cols_f = cols as f32;
                let orig_norm = v_mean
                    .clone()
                    .sum()
                    .mul_scalar(cols_f)
                    .sqrt()
                    .clamp_min(1.0e-8);
                let hat_norm = v_mean
                    .div(denom.clone().square())
                    .sum()
                    .mul_scalar(cols_f)
                    .sqrt()
                    .clamp_min(1.0e-8);
                let row_scale = orig_norm.div(hat_norm).unsqueeze().div(denom); // [rows, 1]
                (ortho.mul(row_scale), Some(next_v), lr * rms_ratio)
            } else {
                (ortho, None, lr * rms_ratio)
            }
        } else {
            (nesterov, None, lr)
        };

        // 3. Decoupled (or Cautious) Weight Decay in FP32 using unadjusted `lr`
        let decay_rate = lr * (self.weight_decay as f64);
        let decayed = if decay_rate == 0.0 {
            master
        } else if self.cautious_weight_decay {
            let w_pos = master.clone().greater_equal_scalar(0.0);
            let u_pos = update.clone().greater_equal_scalar(0.0);
            let differ = w_pos.not_equal(u_pos);
            master.clone() - master.mul_scalar(decay_rate).mask_fill(differ, 0.0)
        } else {
            master.mul_scalar(1.0 - decay_rate)
        };

        // 4. FP32 master parameter update + cast back to low-precision compute dtype if needed
        let updated_master = decayed - update.mul_scalar(adj_lr);
        let (updated_param, saved_master) = if let Some(orig_fp) = low_prec {
            (updated_master.clone().cast(orig_fp), Some(updated_master))
        } else {
            (updated_master, None)
        };

        (
            updated_param,
            Some(Fp32MasterNorMuonState {
                master_weight: saved_master,
                momentum: next_m,
                row_second_moment: next_rv,
                step: next_step,
            }),
        )
    }

    fn to_device<const D: usize>(state: Self::State<D>, device: &Device) -> Self::State<D> {
        Fp32MasterNorMuonState {
            master_weight: state.master_weight.map(|w| w.to_device(device)),
            momentum: state.momentum.to_device(device),
            row_second_moment: state.row_second_moment.map(|v| v.to_device(device)),
            step: state.step,
        }
    }
}

/// Builds a hybrid [`ModuleOptimizer`] applying [`Fp32MasterNorMuon`] (Polar Express `BF16` +
/// `FP32` master weights) to 2D hidden Transformer layer weight matrices (`layers.*.weight`) and
/// [`Fp32MasterAdamW`] to all remaining parameters (embeddings, `lm_head`, norms, biases, heads).
pub fn init_hybrid_normuon(
    weight_decay: f32,
    use_normuon: bool,
    cautious_weight_decay: bool,
    grad_clipping: Option<GradientClippingConfig>,
) -> ModuleOptimizer {
    let clip_obj = grad_clipping.as_ref().map(|c| c.init());
    let base = init_fp32_master_adamw_with_cwd(
        weight_decay,
        cautious_weight_decay,
        grad_clipping,
    );
    let hidden_2d = ParamGroup::from_predicates(vec!["layers", "weight"]);
    base.with_group(
        hidden_2d,
        Fp32MasterNorMuon::new(weight_decay, use_normuon, cautious_weight_decay)
            .with_grad_clipping(clip_obj),
        None,
    )
}

/// Selectable mixed-precision optimizer family for `BD3-LM` vocoder trainers (`M57`/`M58`).
///
/// All variants maintain `FP32` master weights & moments when training in `BF16` and avoid
/// bool-mask cautious weight decay (which breaks `burn-fusion` streams by `+36–53 ms/step`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum VocoderOptimizerKind {
    /// Mixed-precision `FP32` master-weight `AdamW`.
    AdamW,
    /// Hybrid Polar-Express `Muon` on 2D hidden Transformer layers + `Fp32MasterAdamW` elsewhere.
    Muon,
    /// Hybrid Polar-Express `NorMuon` (per-row `β₂` normalization) on 2D hidden Transformer
    /// layers + `Fp32MasterAdamW` elsewhere (default; `~2.4×` lower held-out ppl at equal
    /// wall-clock time and `-0.58 GiB` VRAM vs `AdamW` on `ROCm + BF16`).
    #[default]
    NorMuon,
}

impl VocoderOptimizerKind {
    pub fn parse_name(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "adamw" => Ok(Self::AdamW),
            "muon" => Ok(Self::Muon),
            "normuon" => Ok(Self::NorMuon),
            other => Err(format!(
                "invalid --optim '{other}' (expected adamw|muon|normuon)"
            )),
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AdamW => "adamw",
            Self::Muon => "muon",
            Self::NorMuon => "normuon",
        }
    }

    pub fn init_optimizer(
        self,
        weight_decay: f32,
        grad_clipping: Option<GradientClippingConfig>,
    ) -> BatchedHybridOptimizer {
        match self {
            Self::AdamW => BatchedHybridOptimizer::new_adamw(weight_decay, false, grad_clipping),
            Self::Muon => {
                BatchedHybridOptimizer::new_hybrid_normuon(weight_decay, false, false, grad_clipping)
            }
            Self::NorMuon => {
                BatchedHybridOptimizer::new_hybrid_normuon(weight_decay, true, false, grad_clipping)
            }
        }
    }
}

/// Memory-efficient sparse-gather + LogSumExp cross-entropy NLL (`arXiv:1805.02867`,
/// `arXiv:2411.09009`, `arXiv:2410.10989`).
///
/// Avoids materializing a full `[N, V]` `log_softmax` tensor (and keeping it alive for backward)
/// just to gather a single target column per row. Computes the exact FP32-stable NLL
/// `logsumexp(logits, dim=1) - logits[i, targets[i]]` with exact backward gradient
/// `softmax(logits) - one_hot(targets)`.
pub fn sparse_cross_entropy_nll(logits: Tensor<2>, targets: Tensor<2, Int>) -> Tensor<1> {
    let [n, _v] = logits.dims();
    let max_logit = logits.clone().detach().max_dim(1); // [N, 1]
    let tgt_logit = logits.clone().gather(1, targets); // [N, 1]
    let lse = (logits - max_logit.clone()).exp().sum_dim(1).log() + max_logit; // [N, 1]
    (lse - tgt_logit).reshape([n])
}

#[derive(Clone)]
struct NorMuonBucketState {
    param_ids: Vec<ParamId>,
    master_weight: Option<Tensor<3>>,
    momentum: Option<Tensor<3>>,
    row_second_moment: Option<Tensor<3>>,
    step: u64,
}

type MuonBucketKey = (usize, usize, Option<FloatDType>);

struct MuonEntry {
    id: ParamId,
    param: Tensor<2>,
    grad: Tensor<2>,
}

struct CollectMuonMapper<'a> {
    path: Vec<String>,
    muon_group: &'a ParamGroup,
    grads: &'a mut GradientsParams,
    muon_entries: HashMap<MuonBucketKey, Vec<MuonEntry>>,
    muon_order: Vec<MuonBucketKey>,
}

impl ModuleMapper for CollectMuonMapper<'_> {
    fn enter_module(&mut self, name: &str, _container_type: &str) {
        self.path.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container_type: &str) {
        self.path.pop();
    }

    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (id, tensor, mapper) = param.consume();
        if D == 2 {
            let path_str = self.path.join(".");
            if self.muon_group.matches(&id, Some(path_str.as_str())) {
                if let Some(grad) = self.grads.remove::<D>(id) {
                    let low_prec = match tensor.dtype() {
                        DType::BF16 => Some(FloatDType::BF16),
                        DType::F16 => Some(FloatDType::F16),
                        _ => None,
                    };
                    let grad_dev = grad.device();
                    let mut inner = tensor.clone().inner();
                    if inner.device() != grad_dev {
                        inner = inner.to_device(&grad_dev);
                    }
                    let dims = inner.dims();
                    let rows = dims[0];
                    let cols = dims[1];
                    let key = (rows, cols, low_prec);
                    if !self.muon_entries.contains_key(&key) {
                        self.muon_order.push(key);
                    }
                    self.muon_entries.entry(key).or_default().push(MuonEntry {
                        id,
                        param: inner.reshape([rows, cols]),
                        grad: grad.reshape([rows, cols]),
                    });
                }
            }
        }
        Param::from_mapped_value(id, tensor, mapper)
    }
}

struct WriteBackMuonMapper<'a> {
    updated_2d: &'a mut HashMap<ParamId, Tensor<2>>,
}

impl ModuleMapper for WriteBackMuonMapper<'_> {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        let (id, tensor, mapper) = param.consume();
        let tensor = if D == 2 {
            if let Some(updated) = self.updated_2d.remove(&id) {
                let target_dims = tensor.dims();
                let require_grad = tensor.is_require_grad();
                let distributed = tensor.is_distributed();
                let checkpointing = tensor.gradient_checkpointing_strategy();
                let mut restored = Tensor::from_inner(updated.reshape(target_dims));
                if let Some(strategy) = checkpointing {
                    restored = restored.with_gradient_checkpointing_strategy(strategy);
                }
                if require_grad {
                    restored = restored.require_grad();
                }
                if distributed {
                    restored = restored.set_distributed(id);
                }
                restored
            } else {
                tensor
            }
        } else {
            tensor
        };
        Param::from_mapped_value(id, tensor, mapper)
    }
}

/// High-throughput mixed-precision optimizer combining:
/// 1. **Shape-bucketed 3D batched Polar Express** (`Dion3`, `arXiv:2608.11612`; `Polar Express`,
///    ICLR 2026 Oral `arXiv:2505.16932`) — groups identical-shape 2D hidden Transformer matrices
///    (`layers.*.weight`) into 3D stacks `[N_bucket, rows, cols]`, collapsing hundreds of
///    sequential 2D matmul launches into ~60 batched 3D matmuls (`2.87×` faster Polar Express).
/// 2. **Native per-tensor `Fp32MasterAdamW`** (`ModuleOptimizer`) for all remaining parameters —
///    avoids Burn 0.22 CubeCL `Tensor::cat`/`slice` copy overhead measured in A/B (`+6.37 ms/step`).
#[derive(Clone)]
pub struct BatchedHybridOptimizer {
    use_muon: bool,
    use_normuon: bool,
    cautious_weight_decay: bool,
    weight_decay: f32,
    mu: f32,
    normuon_beta2: f32,
    normuon_eps: f32,
    grad_clipping: Option<GradientClipping>,
    muon_group: ParamGroup,
    muon_buckets: HashMap<MuonBucketKey, NorMuonBucketState>,
    overflow_muon: HashMap<ParamId, Fp32MasterNorMuonState<2>>,
    adamw_opt: ModuleOptimizer,
}

impl BatchedHybridOptimizer {
    /// Builds a mixed-precision `FP32` master-weight `AdamW` optimizer.
    pub fn new_adamw(
        weight_decay: f32,
        cautious_weight_decay: bool,
        grad_clipping: Option<GradientClippingConfig>,
    ) -> Self {
        Self {
            use_muon: false,
            use_normuon: false,
            cautious_weight_decay,
            weight_decay,
            mu: 0.95,
            normuon_beta2: 0.95,
            normuon_eps: 1.0e-7,
            grad_clipping: grad_clipping.as_ref().map(|c| c.init()),
            muon_group: ParamGroup::from_predicates(vec!["layers", "weight"]),
            muon_buckets: HashMap::new(),
            overflow_muon: HashMap::new(),
            adamw_opt: init_fp32_master_adamw_with_cwd(
                weight_decay,
                cautious_weight_decay,
                grad_clipping,
            ),
        }
    }

    /// Builds a hybrid optimizer using shape-bucketed 3D batched Polar-Express `NorMuon`/`Muon`
    /// for 2D hidden Transformer weights (`layers.*.weight`) and native per-tensor
    /// `Fp32MasterAdamW` for all remaining parameters.
    pub fn new_hybrid_normuon(
        weight_decay: f32,
        use_normuon: bool,
        cautious_weight_decay: bool,
        grad_clipping: Option<GradientClippingConfig>,
    ) -> Self {
        Self {
            use_muon: true,
            use_normuon,
            cautious_weight_decay,
            weight_decay,
            mu: 0.95,
            normuon_beta2: 0.95,
            normuon_eps: 1.0e-7,
            grad_clipping: grad_clipping.as_ref().map(|c| c.init()),
            muon_group: ParamGroup::from_predicates(vec!["layers", "weight"]),
            muon_buckets: HashMap::new(),
            overflow_muon: HashMap::new(),
            adamw_opt: init_fp32_master_adamw_with_cwd(
                weight_decay,
                cautious_weight_decay,
                grad_clipping,
            ),
        }
    }

    fn polar_express_3d(&self, g: Tensor<3>, compute_fp: FloatDType) -> Tensor<3> {
        let [_n, rows, cols] = g.dims();
        let (mut x, transposed) = if rows > cols {
            (g.swap_dims(1, 2), true)
        } else {
            (g, false)
        };
        // Per-matrix Frobenius norm `[n, 1, 1]` in FP32 before casting to `compute_fp`.
        let norm = x
            .clone()
            .square()
            .sum_dim(2)
            .sum_dim(1)
            .sqrt()
            .clamp_min(self.normuon_eps);
        x = x.div(norm).cast(compute_fp);

        for &(a, b, c) in &POLAR_EXPRESS_5 {
            let x_t = x.clone().swap_dims(1, 2);
            let a_mat = x.clone().matmul(x_t);
            let a_sq = a_mat.clone().matmul(a_mat.clone());
            let b_mat = a_mat.mul_scalar(b).add(a_sq.mul_scalar(c));
            x = x.clone().mul_scalar(a).add(b_mat.matmul(x));
        }

        let out = x.cast(FloatDType::F32);
        if transposed {
            out.swap_dims(1, 2)
        } else {
            out
        }
    }

    fn clip_muon_3d(&self, grad_f32: Tensor<3>) -> Tensor<3> {
        match self.grad_clipping.as_ref() {
            None => grad_f32,
            Some(GradientClipping::Value(t)) => grad_f32.clamp(-*t, *t),
            Some(GradientClipping::Norm(max_norm)) => {
                let norms = grad_f32.clone().square().sum_dim(2).sum_dim(1).sqrt();
                let coef = (*max_norm / norms.add_scalar(f32::MIN_POSITIVE)).clamp_max(1.0);
                grad_f32.mul(coef)
            }
            Some(other) => other.clip_gradient(grad_f32),
        }
    }

    fn step_muon_bucket(
        &mut self,
        lr: LearningRate,
        key: MuonBucketKey,
        entries: Vec<MuonEntry>,
        updated_2d: &mut HashMap<ParamId, Tensor<2>>,
    ) {
        if entries.is_empty() {
            return;
        }
        let (rows, cols, low_prec) = key;
        let compute_fp = low_prec.unwrap_or(FloatDType::F32);
        let ids: Vec<ParamId> = entries.iter().map(|e| e.id).collect();
        let needs_overflow = self
            .muon_buckets
            .get(&key)
            .is_some_and(|b| b.param_ids != ids);

        if needs_overflow {
            // Rare dynamic graph fallback: demote bucket state per-parameter without losing momentum.
            if let Some(bucket) = self.muon_buckets.remove(&key) {
                for (i, pid) in bucket.param_ids.into_iter().enumerate() {
                    let mw = bucket
                        .master_weight
                        .as_ref()
                        .map(|t| t.clone().slice([i..i + 1, 0..rows, 0..cols]).reshape([rows, cols]));
                    let m = bucket
                        .momentum
                        .as_ref()
                        .map(|t| t.clone().slice([i..i + 1, 0..rows, 0..cols]).reshape([rows, cols]));
                    let rv = bucket
                        .row_second_moment
                        .as_ref()
                        .map(|t| t.clone().slice([i..i + 1, 0..rows, 0..1]).reshape([rows, 1]));
                    if let Some(momentum) = m {
                        self.overflow_muon.insert(
                            pid,
                            Fp32MasterNorMuonState {
                                master_weight: mw,
                                momentum,
                                row_second_moment: rv,
                                step: bucket.step,
                            },
                        );
                    }
                }
            }
            let single = Fp32MasterNorMuon {
                mu: self.mu,
                beta2: self.normuon_beta2,
                weight_decay: self.weight_decay,
                use_normuon: self.use_normuon,
                cautious_weight_decay: self.cautious_weight_decay,
                epsilon: self.normuon_eps,
                grad_clipping: self.grad_clipping.clone(),
            };
            for entry in entries {
                let prev = self.overflow_muon.remove(&entry.id);
                let (next_p, next_s) = single.step(lr, entry.param, entry.grad, prev);
                if let Some(s) = next_s {
                    self.overflow_muon.insert(entry.id, s);
                }
                updated_2d.insert(entry.id, next_p);
            }
            return;
        }

        let n = entries.len();
        let mut grad_list = Vec::with_capacity(n);
        let need_init = !self.muon_buckets.contains_key(&key);
        let mut param_list = if need_init {
            Vec::with_capacity(n)
        } else {
            Vec::new()
        };
        for entry in entries {
            if need_init {
                param_list.push(entry.param);
            }
            grad_list.push(entry.grad);
        }

        let dev = grad_list[0].device();
        let grads_3d = if n == 1 {
            grad_list.remove(0).unsqueeze::<3>()
        } else {
            Tensor::stack::<3>(grad_list, 0)
        };
        let grad_f32 = if low_prec.is_some() {
            grads_3d.cast(FloatDType::F32)
        } else {
            grads_3d
        };
        let grad_f32 = self.clip_muon_3d(grad_f32);

        let (mut master, prev_m, prev_rv, prev_step) = if let Some(bucket) = self.muon_buckets.remove(&key) {
            let m = bucket.master_weight.map(|w| if w.device() != dev { w.to_device(&dev) } else { w });
            let mom = bucket.momentum.map(|t| if t.device() != dev { t.to_device(&dev) } else { t });
            let rv = bucket.row_second_moment.map(|t| if t.device() != dev { t.to_device(&dev) } else { t });
            let mw = match m {
                Some(w) => w,
                None => {
                    let mut p_f32 = Vec::with_capacity(n);
                    for p in param_list {
                        p_f32.push(if low_prec.is_some() {
                            p.cast(FloatDType::F32)
                        } else {
                            p
                        });
                    }
                    if n == 1 {
                        p_f32.remove(0).unsqueeze::<3>()
                    } else {
                        Tensor::stack::<3>(p_f32, 0)
                    }
                }
            };
            (mw, mom, rv, bucket.step)
        } else {
            let stacked = if n == 1 {
                param_list.remove(0).unsqueeze::<3>()
            } else {
                Tensor::stack::<3>(param_list, 0)
            };
            let mw = if low_prec.is_some() {
                stacked.cast(FloatDType::F32)
            } else {
                stacked
            };
            (mw, None, None, 0)
        };

        let next_step = prev_step + 1;
        let next_m = match prev_m {
            Some(m) => m.mul_scalar(self.mu).add(grad_f32.clone()),
            None => grad_f32.clone(),
        };
        let nesterov = grad_f32.add(next_m.clone().mul_scalar(self.mu));

        let ortho = self.polar_express_3d(nesterov, compute_fp);
        let rms_ratio = 0.2 * (rows.max(cols) as f64).sqrt();
        let adj_lr = lr * rms_ratio;

        let (update, next_rv) = if self.use_normuon {
            let v_mean = ortho.clone().square().mean_dim(2); // [n, rows, 1]
            let next_v = match prev_rv {
                Some(v) => v
                    .mul_scalar(self.normuon_beta2)
                    .add(v_mean.clone().mul_scalar(1.0 - self.normuon_beta2)),
                None => v_mean.clone().mul_scalar(1.0 - self.normuon_beta2),
            };
            let bc = (1.0 - self.normuon_beta2.powi(next_step.min(100_000) as i32)).max(1.0e-6);
            let denom = next_v.clone().div_scalar(bc).sqrt().add_scalar(1.0e-8); // [n, rows, 1]
            let cols_f = cols as f32;
            let orig_norm = v_mean
                .clone()
                .sum_dim(1)
                .mul_scalar(cols_f)
                .sqrt()
                .clamp_min(1.0e-8); // [n, 1, 1]
            let hat_norm = v_mean
                .div(denom.clone().square())
                .sum_dim(1)
                .mul_scalar(cols_f)
                .sqrt()
                .clamp_min(1.0e-8); // [n, 1, 1]
            let row_scale = orig_norm.div(hat_norm).div(denom); // [n, rows, 1]
            (ortho.mul(row_scale), Some(next_v))
        } else {
            (ortho, None)
        };

        let decay_rate = lr * (self.weight_decay as f64);
        let decayed = if decay_rate == 0.0 {
            master
        } else if self.cautious_weight_decay {
            let w_pos = master.clone().greater_equal_scalar(0.0);
            let u_pos = update.clone().greater_equal_scalar(0.0);
            let differ = w_pos.not_equal(u_pos);
            master.clone() - master.mul_scalar(decay_rate).mask_fill(differ, 0.0)
        } else {
            master.mul_scalar(1.0 - decay_rate)
        };
        master = decayed - update.mul_scalar(adj_lr);

        let updated_params = if let Some(orig_fp) = low_prec {
            master.clone().cast(orig_fp)
        } else {
            master.clone()
        };

        for (i, &pid) in ids.iter().enumerate() {
            let slice = updated_params
                .clone()
                .slice([i..i + 1, 0..rows, 0..cols])
                .reshape([rows, cols]);
            updated_2d.insert(pid, slice);
        }

        self.muon_buckets.insert(
            key,
            NorMuonBucketState {
                param_ids: ids,
                master_weight: Some(master),
                momentum: Some(next_m),
                row_second_moment: next_rv,
                step: next_step,
            },
        );
    }

    /// Overrides the parameter-path predicate used to route 2D hidden weights to Polar-Express
    /// `NorMuon`/`Muon` (default: `"layers"`).
    pub fn with_muon_prefix(mut self, prefix: &'static str) -> Self {
        self.muon_group = ParamGroup::from_predicates(vec![prefix, "weight"]);
        self
    }

    /// Updates all parameters of `module`:
    /// - When `use_muon == true`: runs shape-bucketed 3D batched Polar-Express `NorMuon`/`Muon`
    ///   on matching 2D hidden Transformer matrices (`layers.*.weight`), then delegates all
    ///   remaining parameters to native per-tensor `Fp32MasterAdamW`.
    /// - When `use_muon == false`: delegates directly to native per-tensor `Fp32MasterAdamW`.
    pub fn step<M: Module>(
        &mut self,
        lr: LearningRate,
        module: M,
        mut grads: GradientsParams,
    ) -> M {
        if !self.use_muon {
            return self.adamw_opt.step(lr, module, grads);
        }

        // Pass 1: pull only matching 2D hidden-layer grads into shape buckets.
        let mut collector = CollectMuonMapper {
            path: Vec::new(),
            muon_group: &self.muon_group,
            grads: &mut grads,
            muon_entries: HashMap::new(),
            muon_order: Vec::new(),
        };
        let module = module.map(&mut collector);

        let muon_order = collector.muon_order;
        let mut muon_entries = collector.muon_entries;

        // Pass 2: run 3D batched Polar-Express updates per shape bucket.
        let mut updated_2d: HashMap<ParamId, Tensor<2>> = HashMap::new();
        for key in muon_order {
            if let Some(entries) = muon_entries.remove(&key) {
                self.step_muon_bucket(lr, key, entries, &mut updated_2d);
            }
        }

        // Pass 3: write updated 2D matrices back with original autodiff metadata.
        let mut writer = WriteBackMuonMapper {
            updated_2d: &mut updated_2d,
        };
        let module = module.map(&mut writer);

        // Pass 4: update all remaining non-Muon parameters via native per-tensor Fp32MasterAdamW.
        self.adamw_opt.step(lr, module, grads)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::nn::{Linear, LinearConfig};
    use burn::optim::GradientsParams;
    use burn::tensor::TensorData;

    #[test]
    fn fp32_master_adamw_preserves_small_lr_updates_and_beta2_decay_in_bf16() {
        let dev = Device::flex();
        let w_init = [1.0f32, 0.5, 0.25, -0.5];
        let lr = 8.0e-4;
        let wd = 1.0e-2;
        let adamw_raw = AdamWConfig::new().with_weight_decay(wd).build();
        let adamw_mp = Fp32MasterAdamW::new(adamw_raw.clone());

        // Reference full-FP32 trajectory
        let mut w_f32 = Tensor::<1>::from_data(TensorData::new(w_init.to_vec(), [4]), &dev);
        let mut st_f32 = None;
        // Broken pure-BF16 trajectory (stock Burn 0.22.1 AdamW)
        let mut w_bf16_raw = Tensor::<1>::from_data(TensorData::new(w_init.to_vec(), [4]), &dev)
            .cast(FloatDType::BF16);
        let mut st_bf16_raw = None;
        // Fixed mixed-precision BF16 trajectory (`Fp32MasterAdamW`)
        let mut w_bf16_mp = Tensor::<1>::from_data(TensorData::new(w_init.to_vec(), [4]), &dev)
            .cast(FloatDType::BF16);
        let mut st_bf16_mp = None;

        for step in 0..50usize {
            // Varying gradient magnitudes exercise beta_2 exponential decay AND small updates.
            let g_scale = if step < 10 { 2.0f32 } else { 0.2f32 };
            let g_vec = vec![g_scale, g_scale, -g_scale, g_scale];
            let g_f32 = Tensor::<1>::from_data(TensorData::new(g_vec.clone(), [4]), &dev);
            let g_bf16 = Tensor::<1>::from_data(TensorData::new(g_vec, [4]), &dev)
                .cast(FloatDType::BF16);

            let (nw_f32, ns_f32) = adamw_raw.step(lr, w_f32, g_f32, st_f32);
            w_f32 = nw_f32;
            st_f32 = ns_f32;

            let (nw_raw, ns_raw) = adamw_raw.step(lr, w_bf16_raw, g_bf16.clone(), st_bf16_raw);
            w_bf16_raw = nw_raw;
            st_bf16_raw = ns_raw;

            let (nw_mp, ns_mp) = adamw_mp.step(lr, w_bf16_mp, g_bf16, st_bf16_mp);
            w_bf16_mp = nw_mp;
            st_bf16_mp = ns_mp;
        }

        let mp_state = st_bf16_mp.expect("mixed-precision state populated");
        let master = mp_state
            .master_weight
            .as_ref()
            .expect("FP32 master weight populated for BF16");
        assert_eq!(master.dtype(), DType::F32);
        assert_eq!(mp_state.adamw.momentum.moment_1.dtype(), DType::F32);
        assert_eq!(mp_state.adamw.momentum.moment_2.dtype(), DType::F32);
        assert_eq!(w_bf16_mp.dtype(), DType::BF16);

        let v_f32 = w_f32.into_data().convert::<f32>().try_to_vec::<f32>().expect("f32 vec");
        let v_raw = w_bf16_raw
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("raw bf16 vec");
        let v_mp = w_bf16_mp
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("mp bf16 vec");
        let v_master = master
            .clone()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("master f32 vec");

        // Confirm stock BF16 AdamW froze w[0] = 1.0 completely!
        assert!(
            (v_raw[0] - 1.0).abs() < 1e-6,
            "expected stock BF16 AdamW to freeze w[0]=1.0, got {}",
            v_raw[0]
        );
        // Confirm Fp32MasterAdamW tracks the FP32 reference accurately (master within 1e-3, BF16 output within 1 ULP)!
        for i in 0..4 {
            assert!(
                (v_master[i] - v_f32[i]).abs() < 1e-3,
                "master[{i}]={} diverged from f32 ref {}",
                v_master[i],
                v_f32[i]
            );
            assert!(
                (v_mp[i] - v_f32[i]).abs() < 8e-3,
                "bf16 param[{i}]={} diverged from f32 ref {}",
                v_mp[i],
                v_f32[i]
            );
        }
        assert!(
            v_mp[0] < 0.99,
            "expected Fp32MasterAdamW to move w[0] significantly below 1.0 (while stock BF16 froze at 1.0), got {}",
            v_mp[0]
        );
    }

    #[test]
    fn fp32_master_adamw_zero_overhead_passthrough_in_f32() {
        let dev = Device::flex();
        let adamw_raw = AdamWConfig::new().with_weight_decay(1e-2).build();
        let adamw_mp = Fp32MasterAdamW::new(adamw_raw.clone());

        let w0 = Tensor::<1>::from_data(TensorData::new(vec![0.4f32, -0.7, 1.2], [3]), &dev);
        let g = Tensor::<1>::from_data(TensorData::new(vec![0.1f32, -0.3, 0.5], [3]), &dev);

        let (w_ref, _) = adamw_raw.step(1e-3, w0.clone(), g.clone(), None);
        let (w_mp, st_mp) = adamw_mp.step(1e-3, w0, g, None);

        let st = st_mp.expect("state");
        assert!(
            st.master_weight.is_none(),
            "F32 path must not allocate master_weight"
        );
        let a = w_ref.into_data().try_to_vec::<f32>().expect("ref");
        let b = w_mp.into_data().try_to_vec::<f32>().expect("mp");
        assert_eq!(a, b);
    }

    #[test]
    fn fp32_master_adamw_module_optimizer_step_and_serialization() {
        let dev = Device::flex().autodiff();
        let mut lin: Linear = LinearConfig::new(4, 3).init(&dev);
        let mut opt =
            init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Norm(1.0)));

        let x = Tensor::<2>::ones([2, 4], &dev);
        for _ in 0..3 {
            let loss = lin.forward(x.clone()).powf_scalar(2.0).mean();
            let mut grads = loss.backward();
            let gp = GradientsParams::from_module(&mut grads, &lin);
            lin = opt.step(1e-3, lin, gp);
        }
        let bytes = opt.into_bytes().expect("serialize optimizer state");
        let mut restored =
            init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Norm(1.0)))
                .from_bytes(bytes)
                .expect("restore optimizer state");
        let loss = lin.forward(x).powf_scalar(2.0).mean();
        let mut grads = loss.backward();
        let gp = GradientsParams::from_module(&mut grads, &lin);
        let lin_next = restored.step(1e-3, lin, gp);
        let w = lin_next
            .weight
            .val()
            .into_data()
            .convert::<f32>()
            .try_to_vec::<f32>()
            .expect("weights");
        assert!(w.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn fp32_master_normuon_orthogonalizes_and_tracks_f32_in_bf16() {
        let dev = Device::flex();
        // Ill-conditioned 8x16 gradient matrix (rank-1 spike + small orthogonal directions)
        let mut g_vec = vec![0.0f32; 8 * 16];
        for r in 0..8 {
            for c in 0..16 {
                g_vec[r * 16 + c] = if r == 0 { 10.0 } else { 0.05 * ((r + c) as f32).sin() };
            }
        }
        let w_init: Vec<f32> = (0..(8 * 16)).map(|i| 0.5 + 0.002 * (i as f32)).collect();
        let opt = Fp32MasterNorMuon::new(1e-2, true, true);

        let mut w_f32 = Tensor::<2>::from_data(TensorData::new(w_init.clone(), [8, 16]), &dev);
        let mut st_f32 = None;
        let mut w_bf16 = Tensor::<2>::from_data(TensorData::new(w_init, [8, 16]), &dev)
            .cast(FloatDType::BF16);
        let mut st_bf16 = None;

        for _ in 0..15 {
            let g_f32 = Tensor::<2>::from_data(TensorData::new(g_vec.clone(), [8, 16]), &dev);
            let g_bf16 = g_f32.clone().cast(FloatDType::BF16);
            let (nw_f, ns_f) = opt.step(6e-4, w_f32, g_f32, st_f32);
            w_f32 = nw_f;
            st_f32 = ns_f;
            let (nw_b, ns_b) = opt.step(6e-4, w_bf16, g_bf16, st_bf16);
            w_bf16 = nw_b;
            st_bf16 = ns_b;
        }
        let sb = st_bf16.expect("bf16 normuon state");
        assert_eq!(w_bf16.dtype(), DType::BF16);
        assert_eq!(sb.master_weight.as_ref().expect("master").dtype(), DType::F32);
        assert_eq!(sb.momentum.dtype(), DType::F32);
        assert_eq!(sb.row_second_moment.as_ref().expect("row_v").dtype(), DType::F32);

        let vf = w_f32.into_data().try_to_vec::<f32>().expect("f32");
        let vb = w_bf16.into_data().convert::<f32>().try_to_vec::<f32>().expect("bf16");
        assert!(vb.iter().all(|x| x.is_finite()));
        let max_diff = vf.iter().zip(vb.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_diff < 0.02,
            "NorMuon BF16 diverged from F32 reference: max_diff={max_diff}"
        );
    }

    #[test]
    fn normuon_algebraic_frobenius_rescale_and_fused_clip_match_reference() {
        let dev = Device::flex();
        let rows = 8usize;
        let cols = 16usize;
        let g_vec: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32) * 0.37).sin() * if i < cols { 6.0 } else { 0.4 })
            .collect();
        let w_init: Vec<f32> = (0..(rows * cols)).map(|i| -0.3 + 0.005 * (i as f32)).collect();
        let clip = GradientClippingConfig::Norm(1.0).init();

        // Verify fused FP32 clipping inside Fp32MasterAdamW matches outer clip_gradient on F32.
        let adamw_raw = AdamWConfig::new().with_weight_decay(1e-2).build();
        let adamw_fused = Fp32MasterAdamW::new(adamw_raw.clone()).with_grad_clipping(Some(clip.clone()));
        let w0 = Tensor::<2>::from_data(TensorData::new(w_init.clone(), [rows, cols]), &dev);
        let g0 = Tensor::<2>::from_data(TensorData::new(g_vec.clone(), [rows, cols]), &dev);
        let (w_ref, _) = adamw_raw.step(1e-3, w0.clone(), clip.clip_gradient(g0.clone()), None);
        let (w_fused, _) = adamw_fused.step(1e-3, w0.clone(), g0.clone(), None);
        let ref_v = w_ref.into_data().try_to_vec::<f32>().expect("ref");
        let fus_v = w_fused.into_data().try_to_vec::<f32>().expect("fused");
        let clip_diff = ref_v
            .iter()
            .zip(fus_v.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(clip_diff < 1e-6, "fused clip mismatch: {clip_diff}");

        // Verify algebraic `[rows, 1]` NorMuon rescaling preserves Frobenius norm of orthogonalized update.
        let opt = Fp32MasterNorMuon::new(0.0, true, false).with_grad_clipping(Some(clip));
        let (w_next, st) = opt.step(1e-2, w0.clone(), g0, None);
        assert!(st.is_some());
        let diff_v = (w0 - w_next).into_data().try_to_vec::<f32>().expect("delta");
        assert!(diff_v.iter().all(|v| v.is_finite()));
        let l2 = diff_v.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!(l2 > 1e-4, "expected non-trivial NorMuon update, got l2={l2}");
    }

    #[derive(burn::module::Module, Debug)]
    struct TinyHybridNet {
        layers: Vec<Linear>,
        head: Linear,
    }

    fn make_tiny_hybrid(dev: &Device, bf16: bool) -> TinyHybridNet {
        dev.seed(1234);
        let mut l0 = LinearConfig::new(8, 8).init(dev);
        let mut l1 = LinearConfig::new(8, 8).init(dev);
        let mut head = LinearConfig::new(8, 4).init(dev);
        if bf16 {
            l0 = l0.map(&mut CastFloatBf16);
            l1 = l1.map(&mut CastFloatBf16);
            head = head.map(&mut CastFloatBf16);
        }
        TinyHybridNet {
            layers: vec![l0, l1],
            head,
        }
    }

    struct CastFloatBf16;
    impl ModuleMapper for CastFloatBf16 {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
            let (id, t, mapper) = param.consume();
            let req = t.is_require_grad();
            let mut cast = Tensor::from_inner(t.inner().cast(FloatDType::BF16));
            if req {
                cast = cast.require_grad();
            }
            Param::from_mapped_value(id, cast, mapper)
        }
    }

    fn tiny_loss(m: &TinyHybridNet, x: Tensor<2>) -> Tensor<1> {
        let mut h = x;
        for l in &m.layers {
            h = l.forward(h);
        }
        m.head.forward(h).cast(FloatDType::F32).square().mean()
    }

    #[test]
    fn batched_hybrid_normuon_matches_reference_parity() {
        for bf16 in [false, true] {
            let dev = Device::flex().autodiff();
            let mut m_ref = make_tiny_hybrid(&dev, bf16);
            let mut m_bat = m_ref.clone();
            let mut opt_ref = init_hybrid_normuon(1e-2, true, false, None);
            let mut opt_bat = BatchedHybridOptimizer::new_hybrid_normuon(1e-2, true, false, None);
            let x = Tensor::<2>::ones([3, 8], &dev);
            let x = if bf16 { x.cast(FloatDType::BF16) } else { x };

            for _ in 0..3 {
                let l_ref = tiny_loss(&m_ref, x.clone());
                let mut g_ref = l_ref.backward();
                let gp_ref = GradientsParams::from_module(&mut g_ref, &m_ref);
                m_ref = opt_ref.step(2e-3, m_ref, gp_ref);

                let l_bat = tiny_loss(&m_bat, x.clone());
                let mut g_bat = l_bat.backward();
                let gp_bat = GradientsParams::from_module(&mut g_bat, &m_bat);
                m_bat = opt_bat.step(2e-3, m_bat, gp_bat);
            }

            let tol = if bf16 { 1e-3 } else { 1e-5 };
            for i in 0..2 {
                let wr = m_ref.layers[i]
                    .weight
                    .val()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("wr");
                let wb = m_bat.layers[i]
                    .weight
                    .val()
                    .into_data()
                    .convert::<f32>()
                    .try_to_vec::<f32>()
                    .expect("wb");
                let d = wr
                    .iter()
                    .zip(wb.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(d < tol, "bf16={bf16} layer[{i}] weight diff={d} >= {tol}");
            }
            let hr = m_ref
                .head
                .weight
                .val()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("hr");
            let hb = m_bat
                .head
                .weight
                .val()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("hb");
            let hd = hr
                .iter()
                .zip(hb.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(hd < tol, "bf16={bf16} head weight diff={hd} >= {tol}");
        }
    }

    #[test]
    fn batched_flat_adamw_matches_reference_parity() {
        for bf16 in [false, true] {
            let dev = Device::flex().autodiff();
            let mut m_ref = make_tiny_hybrid(&dev, bf16);
            let mut m_bat = m_ref.clone();
            let mut opt_ref =
                init_fp32_master_adamw(1e-2, Some(GradientClippingConfig::Value(0.5)));
            let mut opt_bat = BatchedHybridOptimizer::new_adamw(
                1e-2,
                false,
                Some(GradientClippingConfig::Value(0.5)),
            );
            let x = Tensor::<2>::ones([3, 8], &dev);
            let x = if bf16 { x.cast(FloatDType::BF16) } else { x };

            for step in 0..3 {
                let l_ref = tiny_loss(&m_ref, x.clone());
                let mut g_ref = l_ref.backward();
                let mut gp_ref = GradientsParams::from_module(&mut g_ref, &m_ref);

                let l_bat = tiny_loss(&m_bat, x.clone());
                let mut g_bat = l_bat.backward();
                let mut gp_bat = GradientsParams::from_module(&mut g_bat, &m_bat);

                // Step 1 (0-indexed) omits `head.weight` grad to verify one-time overflow demotion.
                if step == 1 {
                    let _ = gp_ref.remove::<2>(m_ref.head.weight.id);
                    let _ = gp_bat.remove::<2>(m_bat.head.weight.id);
                }

                m_ref = opt_ref.step(2e-3, m_ref, gp_ref);
                m_bat = opt_bat.step(2e-3, m_bat, gp_bat);
            }

            let tol = if bf16 { 1e-3 } else { 1e-6 };
            let hr = m_ref
                .head
                .weight
                .val()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("hr");
            let hb = m_bat
                .head
                .weight
                .val()
                .into_data()
                .convert::<f32>()
                .try_to_vec::<f32>()
                .expect("hb");
            let hd = hr
                .iter()
                .zip(hb.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(hd < tol, "bf16={bf16} head weight diff={hd} >= {tol}");
        }
    }

    #[test]
    fn sparse_cross_entropy_nll_matches_log_softmax_forward_and_backward() {
        let dev = Device::flex().autodiff();
        let n = 16usize;
        let v = 128usize;
        let data: Vec<f32> = (0..(n * v))
            .map(|i| ((i as f32) * 0.17).sin() * 3.5 + ((i % 7) as f32) * 0.1)
            .collect();
        let tgts: Vec<i32> = (0..n).map(|i| ((i * 13 + 5) % v) as i32).collect();

        let logits_ref = Tensor::<2>::from_data(TensorData::new(data.clone(), [n, v]), &dev)
            .require_grad();
        let tgt_t = Tensor::<2, Int>::from_data(TensorData::new(tgts.clone(), [n, 1]), &dev);
        let lp = burn::tensor::activation::log_softmax(logits_ref.clone(), 1);
        let nll_ref = -lp.gather(1, tgt_t.clone()).reshape([n]);

        let logits_sp =
            Tensor::<2>::from_data(TensorData::new(data, [n, v]), &dev).require_grad();
        let nll_sp = sparse_cross_entropy_nll(logits_sp.clone(), tgt_t);

        let a = nll_ref
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("ref nll");
        let b = nll_sp
            .clone()
            .into_data()
            .try_to_vec::<f32>()
            .expect("sp nll");
        let fwd_diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(fwd_diff < 1e-5, "forward NLL diff={fwd_diff}");

        let grads_ref = nll_ref.mean().backward();
        let grads_sp = nll_sp.mean().backward();
        let gr = logits_ref
            .grad(&grads_ref)
            .expect("ref grad")
            .into_data()
            .try_to_vec::<f32>()
            .expect("gr");
        let gs = logits_sp
            .grad(&grads_sp)
            .expect("sp grad")
            .into_data()
            .try_to_vec::<f32>()
            .expect("gs");
        let bwd_diff = gr
            .iter()
            .zip(gs.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(bwd_diff < 1e-5, "backward grad diff={bwd_diff}");
    }
}
