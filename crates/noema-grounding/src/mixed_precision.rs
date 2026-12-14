//! Mixed-precision `FP32` master-weight optimizer wrapper for Burn `0.22.1`.
//!
//! Burn `0.22.1`'s built-in [`AdamW`] updates parameters and exponential moving averages in the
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

use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{
    AdamW, AdamWConfig, AdamWState, LearningRate, ModuleOptimizer, Optimizer, RecordState,
    StateSink, StateSource, join_path,
};
use burn::tensor::{DType, Device, FloatDType, Tensor};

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

/// Mixed-precision `FP32` master-weight wrapper around Burn's [`AdamW`].
#[derive(Clone)]
pub struct Fp32MasterAdamW {
    inner: AdamW,
}

impl Fp32MasterAdamW {
    /// Wraps an already-built [`AdamW`] optimizer.
    pub fn new(inner: AdamW) -> Self {
        Self { inner }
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
            let grad_f32 = grad.cast(FloatDType::F32);
            let (updated_master, next_inner) = self.inner.step(lr, master, grad_f32, inner_state);
            let updated_param = updated_master.clone().cast(orig_fp);
            let next_state = next_inner.map(|adamw| Fp32MasterAdamWState {
                master_weight: Some(updated_master),
                adamw,
            });
            (updated_param, next_state)
        } else {
            let inner_state = state.map(|s| s.adamw);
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
    let inner = AdamWConfig::new().with_weight_decay(weight_decay).build();
    let mut optim = ModuleOptimizer::from(Fp32MasterAdamW::new(inner));
    if let Some(clip) = grad_clipping {
        optim = optim.with_grad_clipping(clip.init());
    }
    optim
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
}
