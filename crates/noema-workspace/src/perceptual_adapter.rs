//! Lightweight neural modal adapters (`modality -> dim`) and zero-stall host inference caches
//! allowing sleep plasticity to refine perceptual projections without retraining `noema`'s core.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use burn::nn::{Initializer, LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::store::ModuleRecord;
use burn::tensor::{TensorData, activation};
use noema_core::{ModalityId, l2_norm, l2_normalize};
use serde::{Deserialize, Serialize};

use crate::model::{WorkspaceError, l2_normalize_rows};
use crate::perceptual::{base_projection_matrix, project_perceptual_base};

const ADAPTER_HIDDEN_DIM: usize = 128;
const DEFAULT_RESIDUAL_SCALE: f32 = 0.45;
const LAYER_NORM_EPS: f64 = 1e-5;

/// Lightweight residual neural adapter aligning modality-specific raw descriptors (`[B, in_dim]`)
/// with `noema`'s frozen `256d` semantic space via `l2_norm(base + residual_scale * MLP(raw))`.
#[derive(Module, Debug)]
pub struct ModalAdapterModule {
    pub fc1: Linear,
    pub norm: LayerNorm,
    pub fc2: Linear,
    pub in_dim: usize,
    pub out_dim: usize,
    pub residual_scale: f32,
}

impl ModalAdapterModule {
    /// Initializes a residual adapter whose output starts near the frozen Johnson-Lindenstrauss base.
    pub fn new(in_dim: usize, out_dim: usize, device: &Device) -> Self {
        let safe_in = in_dim.max(1);
        let safe_out = out_dim.max(1);
        Self {
            fc1: LinearConfig::new(safe_in, ADAPTER_HIDDEN_DIM).init(device),
            norm: LayerNormConfig::new(ADAPTER_HIDDEN_DIM)
                .with_epsilon(LAYER_NORM_EPS)
                .init(device),
            fc2: LinearConfig::new(ADAPTER_HIDDEN_DIM, safe_out)
                .with_initializer(Initializer::Normal {
                    mean: 0.0,
                    std: 0.02,
                })
                .init(device),
            in_dim: safe_in,
            out_dim: safe_out,
            residual_scale: DEFAULT_RESIDUAL_SCALE,
        }
    }

    /// Forward pass combining frozen base projection `raw_x @ base_matrix` with learned residual delta.
    pub fn forward_with_base(&self, raw_x: Tensor<2>, base_matrix: Tensor<2>) -> Tensor<2> {
        let base = raw_x.clone().matmul(base_matrix);
        let h = activation::gelu(self.norm.forward(self.fc1.forward(raw_x)));
        let delta = self.fc2.forward(h);
        l2_normalize_rows(base + delta * self.residual_scale, self.out_dim)
    }

    /// Saves adapter weights to `path` in Burn `.bpk` format.
    pub fn save_checkpoint(&self, path: &Path) -> Result<(), WorkspaceError> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| WorkspaceError::Store(format!("failed creating dir: {e}")))?;
            }
        }
        self.clone()
            .into_record()
            .save(path)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }

    /// Loads adapter weights from a Burn `.bpk` checkpoint.
    pub fn load_checkpoint(self, path: &Path) -> Result<Self, WorkspaceError> {
        let record = ModuleRecord::load(path).map_err(|e| WorkspaceError::Store(e.to_string()))?;
        self.try_load_record(record)
            .map_err(|e| WorkspaceError::Store(e.to_string()))
    }
}

/// Returns the base projection matrix for `ModalAdapterModule`:
/// exact identity when `in_dim == out_dim` (inward-only residual refinement over frozen neural
/// encoders), or the modality's frozen Johnson-Lindenstrauss projection when `in_dim != out_dim`.
pub fn adapter_base_matrix(modality: &ModalityId, in_dim: usize, out_dim: usize) -> Vec<f32> {
    if in_dim == out_dim && in_dim > 0 {
        let mut eye = vec![0.0f32; in_dim * out_dim];
        for i in 0..in_dim {
            eye[i * out_dim + i] = 1.0;
        }
        eye
    } else {
        base_projection_matrix(modality, in_dim, out_dim)
    }
}

fn is_identity_matrix(mat: &[f32], in_dim: usize, out_dim: usize) -> bool {
    if in_dim == 0 || in_dim != out_dim || mat.len() != in_dim.saturating_mul(out_dim) {
        return false;
    }
    for r in 0..in_dim {
        let row = &mat[r * out_dim..(r + 1) * out_dim];
        for (c, &v) in row.iter().enumerate() {
            let expected = if r == c { 1.0 } else { 0.0 };
            if (v - expected).abs() > 1e-6 {
                return false;
            }
        }
    }
    true
}

/// Host CPU mirror of an adapted [`ModalAdapterModule`] guaranteeing `< 0.05 ms` awake inference
/// with zero Vulkan synchronization stalls.
#[derive(Debug, Clone)]
pub struct HostAdapterCache {
    in_dim: usize,
    hidden_dim: usize,
    out_dim: usize,
    residual_scale: f32,
    is_identity_base: bool,
    base_matrix: Vec<f32>,
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    ln_gamma: Vec<f32>,
    ln_beta: Vec<f32>,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

impl HostAdapterCache {
    /// Extracts all weights in a single batched tensor readback from `module`.
    pub fn from_module(
        module: &ModalAdapterModule,
        base_matrix: Vec<f32>,
    ) -> Result<Self, WorkspaceError> {
        let in_dim = module.in_dim;
        let out_dim = module.out_dim;
        let hidden_dim = ADAPTER_HIDDEN_DIM;
        if base_matrix.len() != in_dim * out_dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "base_matrix len {} != {}*{}",
                base_matrix.len(),
                in_dim,
                out_dim
            )));
        }

        let w1 = module.fc1.weight.val().reshape([in_dim * hidden_dim]);
        let b1 = module
            .fc1
            .bias
            .as_ref()
            .map(|p| p.val().reshape([hidden_dim]))
            .unwrap_or_else(|| Tensor::<1>::zeros([hidden_dim], &w1.device()));
        let gamma = module.norm.gamma.val().reshape([hidden_dim]);
        let beta = module
            .norm
            .beta
            .as_ref()
            .map(|p| p.val().reshape([hidden_dim]))
            .unwrap_or_else(|| Tensor::<1>::zeros([hidden_dim], &w1.device()));
        let w2 = module.fc2.weight.val().reshape([hidden_dim * out_dim]);
        let b2 = module
            .fc2
            .bias
            .as_ref()
            .map(|p| p.val().reshape([out_dim]))
            .unwrap_or_else(|| Tensor::<1>::zeros([out_dim], &w1.device()));

        let l1 = in_dim * hidden_dim;
        let l2 = hidden_dim;
        let l3 = hidden_dim;
        let l4 = hidden_dim;
        let l5 = hidden_dim * out_dim;
        let l6 = out_dim;

        let flat = Tensor::cat(vec![w1, b1, gamma, beta, w2, b2], 0)
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut off = 0usize;
        let take = |off: &mut usize, len: usize| -> Result<Vec<f32>, WorkspaceError> {
            let next = *off + len;
            let s = flat
                .get(*off..next)
                .ok_or_else(|| WorkspaceError::TensorRead("truncated adapter weight cache".to_string()))?
                .to_vec();
            *off = next;
            Ok(s)
        };

        let is_identity_base = is_identity_matrix(&base_matrix, in_dim, out_dim);

        Ok(Self {
            in_dim,
            hidden_dim,
            out_dim,
            residual_scale: module.residual_scale,
            is_identity_base,
            base_matrix,
            fc1_w: take(&mut off, l1)?,
            fc1_b: take(&mut off, l2)?,
            ln_gamma: take(&mut off, l3)?,
            ln_beta: take(&mut off, l4)?,
            fc2_w: take(&mut off, l5)?,
            fc2_b: take(&mut off, l6)?,
        })
    }

    /// Evaluates `l2_norm(raw @ base + residual_scale * fc2(gelu(norm(fc1(raw)))))` on CPU.
    pub fn project_single_fast(&self, raw_features: &[f32]) -> Result<Vec<f32>, WorkspaceError> {
        if raw_features.len() != self.in_dim {
            return Err(WorkspaceError::InvalidConfig(format!(
                "adapter expected raw_features dim {}, got {}",
                self.in_dim,
                raw_features.len()
            )));
        }
        let x = l2_normalize(raw_features);
        if l2_norm(&x) <= 1e-6 {
            return Err(WorkspaceError::InvalidConfig(
                "cannot project zero-energy features through HostAdapterCache".to_string(),
            ));
        }

        let mut base = if self.is_identity_base {
            x.clone()
        } else {
            let mut acc = vec![0.0f32; self.out_dim];
            for i in 0..self.in_dim {
                let xi = x[i];
                if xi.abs() <= 1e-7 {
                    continue;
                }
                let row = &self.base_matrix[i * self.out_dim..(i + 1) * self.out_dim];
                for (dst, &b) in acc.iter_mut().zip(row.iter()) {
                    *dst += xi * b;
                }
            }
            acc
        };

        let mut h = self.fc1_b.clone();
        for i in 0..self.in_dim {
            let xi = x[i];
            if xi.abs() <= 1e-7 {
                continue;
            }
            let row = &self.fc1_w[i * self.hidden_dim..(i + 1) * self.hidden_dim];
            for (dst, &w) in h.iter_mut().zip(row.iter()) {
                *dst += xi * w;
            }
        }

        let n_f = self.hidden_dim as f32;
        let mean = h.iter().sum::<f32>() / n_f;
        let var = h.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n_f;
        let inv_std = 1.0 / (var + (LAYER_NORM_EPS as f32)).sqrt();
        for idx in 0..self.hidden_dim {
            let normed = (h[idx] - mean) * inv_std * self.ln_gamma[idx] + self.ln_beta[idx];
            h[idx] = exact_gelu(normed);
        }

        let mut delta = self.fc2_b.clone();
        for k in 0..self.hidden_dim {
            let hk = h[k];
            if hk.abs() <= 1e-7 {
                continue;
            }
            let row = &self.fc2_w[k * self.out_dim..(k + 1) * self.out_dim];
            for (dst, &w) in delta.iter_mut().zip(row.iter()) {
                *dst += hk * w;
            }
        }

        for (b, &d) in base.iter_mut().zip(delta.iter()) {
            *b += self.residual_scale * d;
        }
        Ok(l2_normalize(&base))
    }
}

fn exact_erf(z: f32) -> f32 {
    let sign = if z < 0.0 { -1.0_f64 } else { 1.0_f64 };
    let az = f64::from(z.abs());
    let t = 1.0 / (1.0 + 0.3275911 * az);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t
        + 0.254829592)
        * t;
    let y = 1.0 - poly * (-az * az).exp();
    (sign * y) as f32
}

fn exact_gelu(x: f32) -> f32 {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + exact_erf(x * inv_sqrt2))
}

#[derive(Debug, Clone)]
pub struct ManagedModalAdapter {
    pub modality: ModalityId,
    pub module: ModalAdapterModule,
    pub base_matrix_cpu: Vec<f32>,
    pub in_dim: usize,
    pub out_dim: usize,
    pub updates: u64,
    pub cache: HostAdapterCache,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AdapterRecordMeta {
    modality: ModalityId,
    in_dim: usize,
    out_dim: usize,
    updates: u64,
    checkpoint_file: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct AdapterManifest {
    adapters: Vec<AdapterRecordMeta>,
}

fn sanitize_modality_filename(modality: &ModalityId) -> String {
    let clean: String = modality
        .as_str()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    format!("perceptual_adapter_{clean}.bpk")
}

/// Collection of per-modality residual perceptual adapters (`modality -> 256d`) trained only during sleep.
#[derive(Debug, Clone, Default)]
pub struct PerceptualAdapterBank {
    adapters: HashMap<ModalityId, ManagedModalAdapter>,
}

impl PerceptualAdapterBank {
    pub fn new() -> Self {
        Self::default()
    }

    /// Sum of completed sleep adapter updates across all modalities.
    pub fn total_updates(&self) -> u64 {
        self.adapters.values().map(|a| a.updates).sum()
    }

    pub fn get(&self, modality: &ModalityId) -> Option<&ManagedModalAdapter> {
        self.adapters.get(modality)
    }

    /// Iterates over all initialized `(ModalityId, ManagedModalAdapter)` pairs.
    pub fn entries(&self) -> impl Iterator<Item = (&ModalityId, &ManagedModalAdapter)> {
        self.adapters.iter()
    }

    /// Lazily ensures a [`ManagedModalAdapter`] exists for `(modality, in_dim -> out_dim)`.
    pub fn ensure_adapter(
        &mut self,
        modality: &ModalityId,
        in_dim: usize,
        out_dim: usize,
        device: &Device,
    ) -> Result<&ManagedModalAdapter, WorkspaceError> {
        let needs_create = match self.adapters.get(modality) {
            Some(existing) => existing.in_dim != in_dim || existing.out_dim != out_dim,
            None => true,
        };
        if needs_create {
            let infer_dev = device.clone().without_autodiff();
            let base_matrix_cpu = adapter_base_matrix(modality, in_dim, out_dim);
            let module = ModalAdapterModule::new(in_dim, out_dim, &infer_dev).valid();
            let cache = HostAdapterCache::from_module(&module, base_matrix_cpu.clone())?;
            self.adapters.insert(
                modality.clone(),
                ManagedModalAdapter {
                    modality: modality.clone(),
                    module,
                    base_matrix_cpu,
                    in_dim,
                    out_dim,
                    updates: 0,
                    cache,
                },
            );
        }
        self.adapters.get(modality).ok_or_else(|| {
            WorkspaceError::InvalidConfig(format!("missing modal adapter for '{modality}'"))
        })
    }

    /// Projects `raw_features` into `dim`-dimensional conceptual space on CPU without GPU syncs.
    /// Uses the frozen base before any sleep adaptation (`identity` when `in_dim == dim`), or
    /// [`HostAdapterCache`] once adapted for matching `(in_dim, dim)`.
    pub fn project_embedding(
        &mut self,
        modality: &ModalityId,
        raw_features: &[f32],
        dim: usize,
        _device: &Device,
    ) -> Result<Vec<f32>, WorkspaceError> {
        let in_dim = raw_features.len();
        if in_dim == 0 || dim == 0 {
            return Err(WorkspaceError::InvalidConfig(
                "cannot project empty raw_features or zero dim".to_string(),
            ));
        }
        if let Some(managed) = self
            .adapters
            .get(modality)
            .filter(|a| a.updates > 0 && a.in_dim == in_dim && a.out_dim == dim)
        {
            return managed.cache.project_single_fast(raw_features);
        }
        if in_dim == dim {
            let norm = l2_normalize(raw_features);
            if l2_norm(&norm) <= 1e-6 {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "zero-energy neural embedding for modality '{modality}'"
                )));
            }
            Ok(norm)
        } else {
            project_perceptual_base(modality, raw_features, dim)
        }
    }

    /// Returns a GPU tensor `[in_dim, out_dim]` for the frozen base matrix of `modality` on `device`.
    pub fn base_tensor(
        &self,
        modality: &ModalityId,
        device: &Device,
    ) -> Result<Tensor<2>, WorkspaceError> {
        let managed = self.adapters.get(modality).ok_or_else(|| {
            WorkspaceError::InvalidConfig(format!("missing modal adapter for '{modality}'"))
        })?;
        Ok(Tensor::<2>::from_data(
            TensorData::new(
                managed.base_matrix_cpu.clone(),
                [managed.in_dim, managed.out_dim],
            ),
            device,
        ))
    }

    /// Commits a sleep-adapted [`ModalAdapterModule`] and rebuilds its fast CPU cache.
    pub fn install_adapted(
        &mut self,
        modality: &ModalityId,
        module: ModalAdapterModule,
        device: &Device,
    ) -> Result<(), WorkspaceError> {
        let infer_dev = device.clone().without_autodiff();
        let valid_mod = module.valid().to_device(&infer_dev);
        let in_dim = valid_mod.in_dim;
        let out_dim = valid_mod.out_dim;
        let base_matrix_cpu = self
            .adapters
            .get(modality)
            .filter(|a| a.in_dim == in_dim && a.out_dim == out_dim)
            .map(|a| a.base_matrix_cpu.clone())
            .unwrap_or_else(|| adapter_base_matrix(modality, in_dim, out_dim));
        let cache = HostAdapterCache::from_module(&valid_mod, base_matrix_cpu.clone())?;
        let updates = self
            .adapters
            .get(modality)
            .map(|a| a.updates.saturating_add(1))
            .unwrap_or(1);

        self.adapters.insert(
            modality.clone(),
            ManagedModalAdapter {
                modality: modality.clone(),
                module: valid_mod,
                base_matrix_cpu,
                in_dim,
                out_dim,
                updates,
                cache,
            },
        );
        Ok(())
    }

    /// Persists adapted modal adapters (with `updates > 0`) into `dir`.
    pub fn save_to_dir(&self, dir: &Path) -> Result<(), WorkspaceError> {
        let mut records: Vec<AdapterRecordMeta> = Vec::new();
        let mut sorted: Vec<(&ModalityId, &ManagedModalAdapter)> =
            self.adapters.iter().filter(|(_, a)| a.updates > 0).collect();
        sorted.sort_by(|a, b| a.0.cmp(b.0));

        if sorted.is_empty() {
            return Ok(());
        }
        fs::create_dir_all(dir)
            .map_err(|e| WorkspaceError::Store(format!("failed creating adapter dir: {e}")))?;

        for (modality, adapter) in sorted {
            let file_name = sanitize_modality_filename(modality);
            adapter.module.save_checkpoint(&dir.join(&file_name))?;
            records.push(AdapterRecordMeta {
                modality: modality.clone(),
                in_dim: adapter.in_dim,
                out_dim: adapter.out_dim,
                updates: adapter.updates,
                checkpoint_file: file_name,
            });
        }
        let manifest = AdapterManifest { adapters: records };
        let manifest_path = dir.join("perceptual_adapters.json");
        let tmp_path = dir.join("perceptual_adapters.json.tmp");
        let payload = serde_json::to_string_pretty(&manifest)
            .map_err(|e| WorkspaceError::Store(format!("failed serializing adapter manifest: {e}")))?;
        fs::write(&tmp_path, payload)
            .map_err(|e| WorkspaceError::Store(format!("failed writing adapter manifest: {e}")))?;
        fs::rename(&tmp_path, &manifest_path)
            .map_err(|e| WorkspaceError::Store(format!("failed renaming adapter manifest: {e}")))?;
        Ok(())
    }

    /// Restores previously persisted modal adapters from `dir` onto `device`. Returns count loaded.
    pub fn load_from_dir(
        &mut self,
        dir: &Path,
        device: &Device,
    ) -> Result<usize, WorkspaceError> {
        let manifest_path = dir.join("perceptual_adapters.json");
        if !manifest_path.is_file() {
            return Ok(0);
        }
        let raw = fs::read_to_string(&manifest_path).map_err(|e| {
            WorkspaceError::Store(format!("failed reading adapter manifest: {e}"))
        })?;
        let manifest: AdapterManifest = serde_json::from_str(&raw).map_err(|e| {
            WorkspaceError::Store(format!("failed parsing adapter manifest: {e}"))
        })?;

        let infer_dev = device.clone().without_autodiff();
        let mut loaded = 0usize;
        for rec in manifest.adapters {
            let ckpt_path = dir.join(&rec.checkpoint_file);
            if !ckpt_path.is_file() {
                continue;
            }
            let base_matrix_cpu = adapter_base_matrix(&rec.modality, rec.in_dim, rec.out_dim);
            let module = ModalAdapterModule::new(rec.in_dim, rec.out_dim, &infer_dev)
                .load_checkpoint(&ckpt_path)?
                .valid()
                .to_device(&infer_dev);
            let cache = HostAdapterCache::from_module(&module, base_matrix_cpu.clone())?;
            self.adapters.insert(
                rec.modality.clone(),
                ManagedModalAdapter {
                    modality: rec.modality,
                    module,
                    base_matrix_cpu,
                    in_dim: rec.in_dim,
                    out_dim: rec.out_dim,
                    updates: rec.updates.max(1),
                    cache,
                },
            );
            loaded += 1;
        }
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use noema_core::{deterministic_unit_vec, stable_hash};

    #[test]
    fn host_adapter_cache_matches_burn_forward_within_1e4_and_roundtrips_bpk() {
        let device = Device::flex();
        device.seed(19);
        let in_dim = 48usize;
        let out_dim = 64usize;
        let modality = ModalityId::sensor();
        let base_cpu = base_projection_matrix(&modality, in_dim, out_dim);
        let module = ModalAdapterModule::new(in_dim, out_dim, &device);
        let cache = HostAdapterCache::from_module(&module, base_cpu.clone()).expect("cache builds");

        let raw: Vec<f32> = (0..in_dim)
            .map(|i| ((i as f32) * 0.37).sin())
            .collect();
        let raw_norm = l2_normalize(&raw);

        let x_t = Tensor::<2>::from_data(TensorData::new(raw_norm.clone(), [1, in_dim]), &device);
        let b_t = Tensor::<2>::from_data(TensorData::new(base_cpu, [in_dim, out_dim]), &device);
        let gpu_out = module
            .forward_with_base(x_t, b_t)
            .try_into_data()
            .expect("data")
            .try_to_vec::<f32>()
            .expect("vec");
        let cpu_out = cache.project_single_fast(&raw_norm).expect("cpu cache runs");

        let max_diff = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "expected HostAdapterCache parity < 1e-4, got max_diff={max_diff}"
        );

        let mut bank = PerceptualAdapterBank::new();
        bank.install_adapted(&modality, module, &device)
            .expect("install succeeds");
        let bank_out = bank
            .project_embedding(&modality, &raw, out_dim, &device)
            .expect("bank projects");
        let diff_bank = bank_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff_bank < 1e-5);

        let tmp_dir = std::env::temp_dir().join(format!("noema_adapter_bpk_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        bank.save_to_dir(&tmp_dir).expect("save_to_dir succeeds");

        let mut reloaded = PerceptualAdapterBank::new();
        let cnt = reloaded
            .load_from_dir(&tmp_dir, &device)
            .expect("load_from_dir succeeds");
        let _ = fs::remove_dir_all(&tmp_dir);
        assert_eq!(cnt, 1);

        let probe = deterministic_unit_vec(stable_hash(b"probe_sensor"), in_dim);
        let p1 = bank
            .project_embedding(&modality, &probe, out_dim, &device)
            .expect("p1");
        let p2 = reloaded
            .project_embedding(&modality, &probe, out_dim, &device)
            .expect("p2");
        let reload_diff = p1
            .iter()
            .zip(p2.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(reload_diff < 1e-5, "reload parity failed: {reload_diff}");
    }

    #[test]
    fn identity_base_neural_adapter_starts_exact_and_matches_forward_after_install() {
        let device = Device::flex();
        device.seed(41);
        let dim = 64usize;
        let modality = ModalityId::vision();
        let probe = deterministic_unit_vec(stable_hash(b"neural_vision_512"), dim);

        let mut bank = PerceptualAdapterBank::new();
        let before = bank
            .project_embedding(&modality, &probe, dim, &device)
            .expect("before sleep");
        let diff_ident = before
            .iter()
            .zip(probe.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            diff_ident < 1e-5,
            "unadapted same-dim adapter must be exact identity (diff={diff_ident})"
        );

        let base_cpu = adapter_base_matrix(&modality, dim, dim);
        let module = ModalAdapterModule::new(dim, dim, &device);
        let x_t = Tensor::<2>::from_data(TensorData::new(probe.clone(), [1, dim]), &device);
        let b_t = Tensor::<2>::from_data(TensorData::new(base_cpu, [dim, dim]), &device);
        let gpu_out = module
            .forward_with_base(x_t, b_t)
            .try_into_data()
            .expect("data")
            .try_to_vec::<f32>()
            .expect("vec");

        bank.install_adapted(&modality, module, &device)
            .expect("install same-dim adapter");
        let cpu_out = bank
            .project_embedding(&modality, &probe, dim, &device)
            .expect("cpu adapted");
        let max_diff = gpu_out
            .iter()
            .zip(cpu_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "same-dim HostAdapterCache mismatch: {max_diff}"
        );
    }
}
