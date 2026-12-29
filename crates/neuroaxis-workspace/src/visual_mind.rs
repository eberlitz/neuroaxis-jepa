//! Live `CognitiveEngine` integration for the Unified Non-LLM Visual Mind (`M135`/`M136`, `D-154`/`D-162`):
//! - [`LivePhysicsWorldState`]: lazy `Arc`-wrapped [`Dorsal3dPhysicsWorldModel`] (`M136` `K=16`)
//!   with monocular inverse depth `1/Z`, learned 6-DoF ego-motion (`Pose6DDelta` ->
//!   `CameraPoseAccumulator`), ray-aligned scale-free ordinal z-buffer occlusion coasting, and
//!   single knob-free `voe_3d_pred_err` epistemic surprise triggering (`O(1)` snapshot clone).
//! - [`LiveVisualConceptReasoner`]: strictly lazy (`Default` mints **zero** concepts inside
//!   `CognitiveEngine::new()`), persistent `HybridVisualHost` arena keeping Wake
//!   `ProgramTrace.io_samples` handles valid across Sleep `Stitch` & `repair`, strict `M67`
//!   `is_imagination: true` quarantine, Helmholtz Dream/Play auto-discovery, behavioral
//!   equivalence clustering (`R-323`), unfolded `ThoughtIR`, and ASCII grid rendering.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::Arc;

use neuroaxis_core::{
    AbstractionStatus, ConceptExpr, ConceptId, ConceptProgramLibrary, DEFAULT_CONCEPT_DIM,
    EvalBudget, LanguageTag, ProgramHost, ProgramTrace, StitchConfig, StitchConsolidationReport,
    evaluate_expr, unfold_concept_expr_for_listener,
};
use neuroaxis_memory::AssociativeMemory;

use burn::prelude::*;
use burn::tensor::TensorData;
use crate::concept_arc_bench::{Grid, GridPair, GridState};
use crate::concept_runtime::{AssociativeSearchConfig, HJepaMacroPredictor, JepaProgramProposer};
use crate::discourse_planner::MemoryTomUnfoldResolver;
use crate::model::WorkspaceError;
use crate::object_graph::{
    ObjectGraphHost, ObjectGraphRegistry, encode_residual_512d, task_graph_delta_512d,
    task_pure_delta_128d,
};
use crate::object_graph_synth::{
    eval_hybrid_expr_on_grid, seed_associative_memory_from_expr, synthesize_hybrid_visual_expr,
};
use crate::camera::{CameraPoseAccumulator, Pose6DDelta};
use crate::dorsal_3d::{
    DORSAL_POSE_DIM, Dorsal3dPhysicsWorldModel, PersistentSlotState3D,
    compute_roll_invariant_landmark_desc, compute_voe_3d_pred_err,
    extract_video_scene_from_states_with_poses,
};
use crate::video_concepts::{
    VideoDreamReport, VideoKernelRegistry, VideoTrajectoryScene,
    evaluate_video_invariant_violation, run_video_helmholtz_play_dream_phase,
};
use crate::physics_slots::{
    PHYSICS_GRID_H, PHYSICS_GRID_W, PHYSICS_NUM_PATCHES, PHYSICS_NUM_SLOTS, PHYSICS_PATCH_DIM,
    PHYSICS_SLOT_DIM, PHYSICS_WINDOW_FRAMES, PhysicsStaticGrids,
};
use crate::vision_dual_tower::DorsalPyramidTap;
use crate::visual_micro_kernel::{
    HelmholtzDreamReport, HybridVisualHost, MicroKernelRegistry, canonicalize_visual_trace_expr,
    cluster_behavioral_equivalents_in_traces, run_helmholtz_play_dream_phase,
};

/// Default VoE surprise threshold above which `CognitiveEngine` elevates deliberative steps.
pub const DEFAULT_VOE_EPISTEMIC_THRESHOLD: f32 = 0.22;

/// Formats a 2D ARC-style grid into compact human-inspectable ASCII.
pub fn format_grid_ascii(grid: &Grid) -> String {
    let mut out = String::new();
    for r in 0..grid.height {
        if r > 0 {
            out.push('\n');
        }
        for c in 0..grid.width {
            let v = grid.cells.get(r * grid.width + c).copied().unwrap_or(0);
            if v == 0 {
                out.push('.');
            } else if v <= 9 {
                out.push(char::from(b'0' + v));
            } else {
                out.push('?');
            }
        }
    }
    out
}

/// Telemetry returned by [`LivePhysicsWorldState::step_patch_frame`].
#[derive(Debug, Clone)]
pub struct PhysicsStepTelemetry {
    pub step_index: u64,
    pub voe_score: f32,
    pub topdown_voe_score: f32,
    pub combined_voe_score: f32,
    pub max_voe_score: f32,
    pub active_slots: f32,
    pub occluded_coasting_slots: usize,
    pub loop_closure_count: u64,
    pub all_finite: bool,
    pub voe_epistemic_triggered: bool,
}

const RECENT_VIDEO_RING_CAP: usize = 24;

/// Persistent [`Dorsal3dPhysicsWorldModel`] runtime state carried inside `CognitiveEngine`.
/// `loaded_model` uses `Arc` so `EngineEvalSnapshot` clones in `O(1)`.
#[derive(Clone, Debug)]
pub struct LivePhysicsWorldState {
    loaded_model: Option<Arc<(Dorsal3dPhysicsWorldModel, PhysicsStaticGrids)>>,
    checkpoint_path: Option<String>,
    prior_state: Option<PersistentSlotState3D>,
    prev_spatial_16: Option<Tensor<4>>,
    prev_tap: Option<DorsalPyramidTap>,
    pub pose_accumulator: CameraPoseAccumulator,
    pub last_pose_delta: Pose6DDelta,
    slot_history: VecDeque<(Tensor<3>, Tensor<3>, Tensor<3>, [f32; DORSAL_POSE_DIM])>,
    recent_video_states: VecDeque<(PersistentSlotState3D, Pose6DDelta)>,
    patch_map_history: VecDeque<Tensor<4>>,
    prev_pred: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>, // (pred_patches, sigma_16, valid_3d)
    pub video_reg: Option<VideoKernelRegistry>,
    pub step_count: u64,
    pub last_voe_score: f32,
    pub last_topdown_voe_score: f32,
    pub lambda_topdown: f32,
    pub max_voe_score: f32,
    pub baseline_voe_ema: f32,
    pub last_active_slots: f32,
    pub last_occluded_coasting_slots: usize,
    pub voe_epistemic_threshold: f32,
    pub voe_epistemic_triggers: u64,
}

impl Default for LivePhysicsWorldState {
    fn default() -> Self {
        Self {
            loaded_model: None,
            checkpoint_path: None,
            prior_state: None,
            prev_spatial_16: None,
            prev_tap: None,
            pose_accumulator: CameraPoseAccumulator::default(),
            last_pose_delta: Pose6DDelta::default(),
            slot_history: VecDeque::with_capacity(PHYSICS_WINDOW_FRAMES),
            recent_video_states: VecDeque::with_capacity(RECENT_VIDEO_RING_CAP),
            patch_map_history: VecDeque::with_capacity(3),
            prev_pred: None,
            video_reg: None,
            step_count: 0,
            last_voe_score: 0.0,
            last_topdown_voe_score: 0.0,
            lambda_topdown: 0.0,
            max_voe_score: 0.0,
            baseline_voe_ema: 0.0,
            last_active_slots: 0.0,
            last_occluded_coasting_slots: 0,
            voe_epistemic_threshold: DEFAULT_VOE_EPISTEMIC_THRESHOLD,
            voe_epistemic_triggers: 0,
        }
    }
}

impl LivePhysicsWorldState {
    pub fn is_loaded(&self) -> bool {
        self.loaded_model.is_some()
    }

    pub fn checkpoint_path(&self) -> Option<&str> {
        self.checkpoint_path.as_deref()
    }

    pub fn load_checkpoint(&mut self, ckpt_path: &Path, device: &Device) -> Result<(), WorkspaceError> {
        let model = Dorsal3dPhysicsWorldModel::new(device).load_checkpoint(ckpt_path)?;
        let grids = PhysicsStaticGrids::new(device);
        self.loaded_model = Some(Arc::new((model, grids)));
        self.checkpoint_path = Some(ckpt_path.display().to_string());
        self.reset_trajectory();
        Ok(())
    }

    pub fn reset_trajectory(&mut self) {
        self.prior_state = None;
        self.prev_spatial_16 = None;
        self.prev_tap = None;
        self.pose_accumulator = CameraPoseAccumulator::default();
        self.last_pose_delta = Pose6DDelta::default();
        self.slot_history.clear();
        self.recent_video_states.clear();
        self.patch_map_history.clear();
        self.prev_pred = None;
        self.step_count = 0;
        self.last_voe_score = 0.0;
        self.last_topdown_voe_score = 0.0;
        self.max_voe_score = 0.0;
        self.baseline_voe_ema = 0.0;
        self.last_active_slots = 0.0;
        self.last_occluded_coasting_slots = 0;
    }

    /// Extracts a detached [`VideoTrajectoryScene`] from the bounded recent Dorsal-3D slot ring.
    pub fn extract_recent_video_scene(
        &self,
        scene_id: u64,
    ) -> Result<Option<VideoTrajectoryScene>, WorkspaceError> {
        if self.recent_video_states.len() < 4 {
            return Ok(None);
        }
        let states: Vec<PersistentSlotState3D> =
            self.recent_video_states.iter().map(|x| x.0.clone()).collect();
        let poses: Vec<Pose6DDelta> =
            self.recent_video_states.iter().map(|x| x.1).collect();
        let focal = poses
            .last()
            .map(|p| p.focal_norm)
            .filter(|f| f.is_finite() && *f > 0.1)
            .unwrap_or(0.85);
        extract_video_scene_from_states_with_poses(scene_id, &states, &poses, focal).map(Some)
    }

    /// Lazily ensures the [`VideoKernelRegistry`] is seeded in `memory` and runs Helmholtz
    /// Dream/Play `Stitch` consolidation (`is_imagination: true`, strict `M67 == 0`).
    pub fn consolidate_video_concepts_in_sleep(
        &mut self,
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        n_dream_scenes: usize,
        seed: u64,
        epoch: u64,
    ) -> VideoDreamReport {
        let reg = self.video_reg.get_or_insert_with(|| {
            VideoKernelRegistry::from_existing(memory, lang)
                .unwrap_or_else(|| VideoKernelRegistry::seed_into(memory, lang))
        });
        run_video_helmholtz_play_dream_phase(memory, reg, n_dream_scenes, seed, epoch)
    }

    /// Full multi-scale pyramid step feeding `DepthHead`, `Pose6DHead`, `CameraPoseAccumulator`,
    /// and 3D z-buffer persistent slots (`M136`).
    pub fn step_dorsal_pyramid_tap(
        &mut self,
        tap: &DorsalPyramidTap,
        has_highres_pyramid: bool,
        patches_flat_opt: Option<&[f32]>,
        device: &Device,
    ) -> Result<PhysicsStepTelemetry, WorkspaceError> {
        let Some(bundle) = self.loaded_model.as_ref().map(Arc::clone) else {
            return Err(WorkspaceError::Store(
                "Dorsal3dPhysicsWorldModel checkpoint is not loaded".to_string(),
            ));
        };
        let (ref model, ref grids) = *bundle;
        let expected = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        let obs_flat: Vec<f32> = if let Some(p) = patches_flat_opt {
            if p.len() != expected {
                return Err(WorkspaceError::InvalidConfig(format!(
                    "expected {expected} patch floats (16x16x320), got {}",
                    p.len()
                )));
            }
            p.to_vec()
        } else {
            tap.spatial_16
                .clone()
                .permute([0, 2, 3, 1])
                .reshape([expected])
                .try_into_data()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
                .try_to_vec::<f32>()
                .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
        };

        let voe_score = self
            .prev_pred
            .as_ref()
            .map(|(pred, sig, valid)| compute_voe_3d_pred_err(pred, &obs_flat, sig, valid, 0.0))
            .unwrap_or(0.0);

        let prev_tap_arg = if has_highres_pyramid {
            self.prev_tap.as_ref()
        } else {
            None
        };
        let (cur_state, pose_delta, _d64, _s64) = model.step_persistent_3d(
            tap,
            prev_tap_arg,
            self.prev_spatial_16.as_ref(),
            self.prior_state.as_ref(),
            grids,
        )?;
        let lm_desc = compute_roll_invariant_landmark_desc(tap);
        let _ = self
            .pose_accumulator
            .integrate_with_landmark(&pose_delta, lm_desc.as_deref());
        self.last_pose_delta = pose_delta;
        if self.recent_video_states.len() >= RECENT_VIDEO_RING_CAP {
            self.recent_video_states.pop_front();
        }
        self.recent_video_states
            .push_back((cur_state.clone(), pose_delta));

        let pres_vec = cur_state
            .presence
            .clone()
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let occ_vec = cur_state
            .occ_score
            .clone()
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;

        let mut active_slots = 0.0f32;
        let mut occluded_coasting_slots = 0usize;
        let mut all_finite = voe_score.is_finite();
        for i in 0..PHYSICS_NUM_SLOTS {
            let p = pres_vec.get(i).copied().unwrap_or(0.0);
            let oc = occ_vec.get(i).copied().unwrap_or(0.0);
            if !p.is_finite() || !oc.is_finite() {
                all_finite = false;
            }
            if p > 0.50 {
                active_slots += 1.0;
                if oc > 0.55 {
                    occluded_coasting_slots += 1;
                }
            }
        }

        let pose_arr = [
            pose_delta.trans[0],
            pose_delta.trans[1],
            pose_delta.trans[2],
            pose_delta.rot_axis_angle[0],
            pose_delta.rot_axis_angle[1],
            pose_delta.rot_axis_angle[2],
            pose_delta.focal_norm,
        ];
        if self.slot_history.len() >= PHYSICS_WINDOW_FRAMES {
            self.slot_history.pop_front();
        }
        self.slot_history.push_back((
            cur_state.slots.clone(),
            cur_state.xyz.clone(),
            cur_state.vel_xyz.clone(),
            pose_arr,
        ));
        if self.patch_map_history.len() >= 3 {
            self.patch_map_history.pop_front();
        }
        self.patch_map_history.push_back(tap.spatial_16.clone());

        let mut s_frames = Vec::with_capacity(PHYSICS_WINDOW_FRAMES);
        let mut x_frames = Vec::with_capacity(PHYSICS_WINDOW_FRAMES);
        let mut v_frames = Vec::with_capacity(PHYSICS_WINDOW_FRAMES);
        let mut p_frames = Vec::with_capacity(PHYSICS_WINDOW_FRAMES * DORSAL_POSE_DIM);
        if let Some(first) = self.slot_history.front() {
            let pad = PHYSICS_WINDOW_FRAMES.saturating_sub(self.slot_history.len());
            for _ in 0..pad {
                s_frames.push(first.0.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]));
                x_frames.push(first.1.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, 3]));
                v_frames.push(first.2.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, 3]));
                p_frames.extend_from_slice(&first.3);
            }
            for item in &self.slot_history {
                s_frames.push(item.0.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, PHYSICS_SLOT_DIM]));
                x_frames.push(item.1.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, 3]));
                v_frames.push(item.2.clone().reshape([1, 1, PHYSICS_NUM_SLOTS, 3]));
                p_frames.extend_from_slice(&item.3);
            }
        }
        let slot_win = Tensor::cat(s_frames, 1);
        let xyz_win = Tensor::cat(x_frames, 1);
        let vel_win = Tensor::cat(v_frames, 1);
        let pose_win = Tensor::<3>::from_data(
            TensorData::new(p_frames, [1, PHYSICS_WINDOW_FRAMES, DORSAL_POSE_DIM]),
            device,
        );
        let cur_m = self
            .patch_map_history
            .back()
            .cloned()
            .ok_or_else(|| WorkspaceError::Store("empty patch history".to_string()))?;
        let prev1_m = if self.patch_map_history.len() >= 2 {
            self.patch_map_history[self.patch_map_history.len() - 2].clone()
        } else {
            cur_m.clone()
        };
        let prev2_m = self
            .patch_map_history
            .front()
            .cloned()
            .unwrap_or_else(|| prev1_m.clone());

        let prev_d16 = self
            .prior_state
            .as_ref()
            .map(|p| p.inv_depth_16.clone())
            .unwrap_or_else(|| cur_state.inv_depth_16.clone());
        let (_ns, _nxyz, _np, pred_map, valid_m) = model.predict_next_3d(
            slot_win,
            xyz_win,
            vel_win,
            pose_win,
            &pose_delta,
            prev_d16,
            cur_state.inv_depth_16.clone(),
            cur_state.sigma_16.clone(),
            cur_state.slot_app.clone(),
            cur_m,
            prev1_m,
            prev2_m,
            grids,
        );
        let pred_vec = pred_map
            .permute([0, 2, 3, 1])
            .reshape([expected])
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let sig_vec = cur_state
            .sigma_16
            .clone()
            .reshape([PHYSICS_NUM_PATCHES])
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        let val_vec = valid_m
            .reshape([PHYSICS_NUM_PATCHES])
            .try_into_data()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?
            .try_to_vec::<f32>()
            .map_err(|e| WorkspaceError::TensorRead(e.to_string()))?;
        if pred_vec.iter().any(|x| !x.is_finite()) {
            all_finite = false;
        }
        self.prev_pred = Some((pred_vec, sig_vec, val_vec));

        self.prev_spatial_16 = Some(tap.spatial_16.clone());
        self.prev_tap = if has_highres_pyramid {
            Some(tap.clone())
        } else {
            None
        };
        self.prior_state = Some(cur_state);
        let topdown_voe_score = if self.recent_video_states.len() >= 4 {
            self.extract_recent_video_scene(self.step_count)
                .ok()
                .flatten()
                .map(|sc| evaluate_video_invariant_violation(&sc))
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
        } else {
            0.0
        };
        let combined_voe_score = voe_score + self.lambda_topdown * topdown_voe_score;
        if !combined_voe_score.is_finite() {
            all_finite = false;
        }
        self.step_count += 1;
        self.last_voe_score = voe_score;
        self.last_topdown_voe_score = topdown_voe_score;
        if combined_voe_score > self.max_voe_score {
            self.max_voe_score = combined_voe_score;
        }
        self.last_active_slots = active_slots;
        self.last_occluded_coasting_slots = occluded_coasting_slots;

        let prev_base = self.baseline_voe_ema;
        let rel_spike =
            self.step_count >= 2 && prev_base > 2e-5 && combined_voe_score > 3.0 * prev_base;
        let voe_epistemic_triggered = self.step_count >= 2
            && (combined_voe_score > self.voe_epistemic_threshold || rel_spike);
        if self.step_count == 2 {
            self.baseline_voe_ema = combined_voe_score;
        } else if self.step_count > 2 && !voe_epistemic_triggered {
            self.baseline_voe_ema = 0.8 * prev_base + 0.2 * combined_voe_score;
        }
        if voe_epistemic_triggered {
            self.voe_epistemic_triggers += 1;
        }
        Ok(PhysicsStepTelemetry {
            step_index: self.step_count,
            voe_score,
            topdown_voe_score,
            combined_voe_score,
            max_voe_score: self.max_voe_score,
            active_slots,
            occluded_coasting_slots,
            loop_closure_count: self.pose_accumulator.loop_closure_count(),
            all_finite,
            voe_epistemic_triggered,
        })
    }

    /// Convenience entrypoint when only `16×16×320` spatial tokens are supplied.
    pub fn step_patch_frame(
        &mut self,
        patches_16x16x320: &[f32],
        _legacy_unused: [f32; 2],
        device: &Device,
    ) -> Result<PhysicsStepTelemetry, WorkspaceError> {
        let expected = PHYSICS_NUM_PATCHES * PHYSICS_PATCH_DIM;
        if patches_16x16x320.len() != expected {
            return Err(WorkspaceError::InvalidConfig(format!(
                "expected {expected} patch floats (16x16x320), got {}",
                patches_16x16x320.len()
            )));
        }
        let s16 = Tensor::<4>::from_data(
            TensorData::new(
                patches_16x16x320.to_vec(),
                [1, PHYSICS_GRID_H, PHYSICS_GRID_W, PHYSICS_PATCH_DIM],
            ),
            device,
        )
        .permute([0, 3, 1, 2]);
        let tap = DorsalPyramidTap {
            s1_64: Tensor::<4>::zeros([1, 96, 64, 64], device),
            s2_32: Tensor::<4>::zeros([1, 192, 32, 32], device),
            spatial_16: s16,
        };
        self.step_dorsal_pyramid_tap(&tap, false, Some(patches_16x16x320), device)
    }
}

/// Output of [`LiveVisualConceptReasoner::solve_grid_task`].
#[derive(Debug, Clone)]
pub struct LiveVisualSolveReport {
    pub train_exact: bool,
    pub expr: Option<ConceptExpr>,
    pub expr_signature: String,
    pub thought_ir_summary: String,
    pub ascii_render: String,
    pub test_predictions: Vec<Grid>,
    pub nodes_expanded: usize,
    pub skill_invocations: usize,
    pub trace_recorded: bool,
    pub is_imagination: bool,
}

/// Summary returned by [`LiveVisualConceptReasoner::consolidate_in_sleep`].
#[derive(Debug, Clone, Default)]
pub struct LiveVisualSleepReport {
    pub dream_skills_l1: usize,
    pub dream_skills_l2: usize,
    pub wake_admitted: usize,
    pub total_skills: usize,
    pub max_abstraction_level: u8,
    pub behavioral_clusters_merged: usize,
    pub proposer_trained: bool,
    pub used_live_hybrid_host: bool,
    pub m67_wake_imagination_traces: usize,
    pub stitch_report: StitchConsolidationReport,
}

fn collect_concepts_local(expr: &ConceptExpr, out: &mut Vec<ConceptId>) {
    match expr {
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => {}
        ConceptExpr::Call { concept, args } => {
            if !out.contains(concept) {
                out.push(*concept);
            }
            for a in args {
                collect_concepts_local(a, out);
            }
        }
        ConceptExpr::Compose { first, second } => {
            collect_concepts_local(first, out);
            collect_concepts_local(second, out);
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => {
            collect_concepts_local(body, out);
        }
        ConceptExpr::Map { list, func } => {
            collect_concepts_local(list, out);
            collect_concepts_local(func, out);
        }
        ConceptExpr::Filter { list, pred } => {
            collect_concepts_local(list, out);
            collect_concepts_local(pred, out);
        }
        ConceptExpr::Fold { list, init, func } => {
            collect_concepts_local(list, out);
            collect_concepts_local(init, out);
            collect_concepts_local(func, out);
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            collect_concepts_local(cond, out);
            collect_concepts_local(then_br, out);
            collect_concepts_local(else_br, out);
        }
        ConceptExpr::Seq(xs) | ConceptExpr::And(xs) | ConceptExpr::Fallback(xs) => {
            for x in xs {
                collect_concepts_local(x, out);
            }
        }
        ConceptExpr::RelMatch { predicate, args } => {
            if !out.contains(predicate) {
                out.push(*predicate);
            }
            for a in args {
                collect_concepts_local(a, out);
            }
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            collect_concepts_local(cond, out);
            collect_concepts_local(body, out);
        }
        ConceptExpr::Cmp { left, right, .. } => {
            collect_concepts_local(left, out);
            collect_concepts_local(right, out);
        }
    }
}

/// Strictly lazy live visual concept reasoner wired into `CognitiveEngine`.
/// `Default` mints **zero** concepts so `CognitiveEngine::new()` never mutates memory.
#[derive(Debug, Clone)]
pub struct LiveVisualConceptReasoner {
    og_reg: Option<ObjectGraphRegistry>,
    micro_reg: Option<MicroKernelRegistry>,
    pub arena_host: Option<HybridVisualHost>,
    pub proposer: JepaProgramProposer,
    pub h_jepa: HashMap<ConceptId, HJepaMacroPredictor>,
    wake_concept_examples: Vec<(Vec<f32>, Vec<ConceptId>)>,
    wake_delta_examples: Vec<(Vec<f32>, Vec<ConceptId>)>,
    value_examples: Vec<(Vec<f32>, bool)>,
    pub last_dream_report: Option<HelmholtzDreamReport>,
}

impl Default for LiveVisualConceptReasoner {
    fn default() -> Self {
        Self {
            og_reg: None,
            micro_reg: None,
            arena_host: None,
            proposer: JepaProgramProposer::new(128, 64, 0x135_A11C_E001),
            h_jepa: HashMap::new(),
            wake_concept_examples: Vec::new(),
            wake_delta_examples: Vec::new(),
            value_examples: Vec::new(),
            last_dream_report: None,
        }
    }
}

impl LiveVisualConceptReasoner {
    pub fn is_seeded(&self) -> bool {
        self.og_reg.is_some() && self.micro_reg.is_some() && self.arena_host.is_some()
    }

    pub fn arena_host_mut(&mut self) -> Option<&mut HybridVisualHost> {
        self.arena_host.as_mut()
    }

    pub fn wake_example_count(&self) -> usize {
        self.wake_concept_examples.len()
    }

    /// Idempotently recovers or seeds `ObjectGraphRegistry` + `MicroKernelRegistry` and
    /// initializes the persistent `HybridVisualHost` arena.
    pub fn ensure_seeded(&mut self, memory: &mut AssociativeMemory, lang: &LanguageTag) {
        if self.is_seeded() {
            return;
        }
        let og_reg = ObjectGraphRegistry::from_existing(memory, lang)
            .unwrap_or_else(|| ObjectGraphRegistry::seed_into(memory, lang));
        let micro_reg = MicroKernelRegistry::from_existing(memory, lang)
            .unwrap_or_else(|| MicroKernelRegistry::seed_into(memory, lang));
        let host = HybridVisualHost::new(ObjectGraphHost::from_registry(&og_reg), Some(&micro_reg));
        self.og_reg = Some(og_reg);
        self.micro_reg = Some(micro_reg);
        self.arena_host = Some(host);
    }

    /// Returns true when every primitive concept referenced in `wake_traces` is known to this
    /// live visual host (keeps synthetic non-visual integer tests such as `m128_4` isolated).
    pub fn traces_belong_to_visual_host(&self, lib: &ConceptProgramLibrary) -> bool {
        let Some(ref host) = self.arena_host else {
            return false;
        };
        if lib.wake_traces.is_empty() {
            return false;
        }
        for tr in &lib.wake_traces {
            let mut cids = Vec::new();
            collect_concepts_local(&tr.expr, &mut cids);
            if cids.is_empty() {
                return false;
            }
            for cid in cids {
                let is_og = host.og.cid_to_op.contains_key(&cid);
                let is_micro = host.micro_cid_to_op.contains_key(&cid);
                let is_lib = lib.get(cid).is_some();
                if !is_og && !is_micro && !is_lib {
                    return false;
                }
            }
        }
        true
    }

    /// Evaluates a visual expression directly through the live `HybridVisualHost`.
    pub fn eval_on_grid(
        &self,
        expr: &ConceptExpr,
        grid: &Grid,
        library: &ConceptProgramLibrary,
    ) -> Option<Grid> {
        let og_reg = self.og_reg.as_ref()?;
        let micro_reg = self.micro_reg.as_ref()?;
        eval_hybrid_expr_on_grid(expr, grid, og_reg, Some(micro_reg), library)
    }

    /// Runs unified joint visual synthesis on a grid task inside `CognitiveEngine`.
    /// Enforces strict `M67` quarantine when `is_imagination == true`.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_grid_task(
        &mut self,
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        epoch: u64,
        task_uid: u64,
        train: &[GridPair],
        test_inputs: &[Grid],
        max_nodes: usize,
        max_depth: usize,
        is_imagination: bool,
    ) -> LiveVisualSolveReport {
        if !is_imagination {
            self.ensure_seeded(memory, lang);
        }
        let mut scratch_mem = None;
        let (og_reg_ref, micro_reg_ref, lib_ref) = if let (Some(og), Some(mr)) =
            (self.og_reg.as_ref(), self.micro_reg.as_ref())
        {
            (og, mr, memory.concept_programs())
        } else {
            let mut sm = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
            let og = ObjectGraphRegistry::seed_into(&mut sm, lang);
            let mr = MicroKernelRegistry::seed_into(&mut sm, lang);
            scratch_mem = Some((sm, og, mr));
            let Some((ref sm, ref og, ref mr)) = scratch_mem else {
                return LiveVisualSolveReport {
                    train_exact: false,
                    expr: None,
                    expr_signature: String::new(),
                    thought_ir_summary: String::new(),
                    ascii_render: String::new(),
                    test_predictions: Vec::new(),
                    nodes_expanded: 0,
                    skill_invocations: 0,
                    trace_recorded: false,
                    is_imagination,
                };
            };
            (og, mr, sm.concept_programs())
        };
        let prop_opt = if self.proposer.trained {
            Some(&self.proposer)
        } else {
            None
        };
        let hjepa_opt = if !self.h_jepa.is_empty() {
            Some(&self.h_jepa)
        } else {
            None
        };
        let assoc_opt = if !memory.hopfield_step_bank().is_empty() {
            Some((&*memory, AssociativeSearchConfig::full()))
        } else {
            None
        };
        let syn = synthesize_hybrid_visual_expr(
            train,
            og_reg_ref,
            Some(micro_reg_ref),
            lib_ref,
            prop_opt,
            hjepa_opt,
            assoc_opt,
            max_nodes,
            max_depth,
            !is_imagination,
            true,
        );
        let top1 = syn.attempts.first().cloned();
        let train_exact = top1.as_ref().is_some_and(|a| a.train_exact);
        let expr_opt = top1.as_ref().map(|a| a.expr.clone());
        let skill_invocations = top1.as_ref().map(|a| a.skill_invocations).unwrap_or(0);
        let expr_signature = expr_opt
            .as_ref()
            .map(|e| e.canonical_signature(0))
            .unwrap_or_default();

        let mut test_predictions = Vec::with_capacity(test_inputs.len());
        let mut ascii_render = String::new();
        if let Some(ref expr) = expr_opt {
            for (i, g_in) in test_inputs.iter().enumerate() {
                if let Some(g_out) =
                    eval_hybrid_expr_on_grid(expr, g_in, og_reg_ref, Some(micro_reg_ref), lib_ref)
                {
                    if i == 0 {
                        ascii_render = format!(
                            "INPUT ({}x{}):\n{}\nPREDICTED ({}x{}):\n{}",
                            g_in.height,
                            g_in.width,
                            format_grid_ascii(g_in),
                            g_out.height,
                            g_out.width,
                            format_grid_ascii(&g_out)
                        );
                    }
                    test_predictions.push(g_out);
                }
            }
        }

        let thought_ir_summary = if let Some(ref expr) = expr_opt {
            let resolver = MemoryTomUnfoldResolver::new(memory);
            let ir = unfold_concept_expr_for_listener(expr, lang, None, &resolver, 6);
            ir.to_sexpr()
        } else {
            String::new()
        };

        let mut trace_recorded = false;
        if !is_imagination && train_exact {
            if let (Some(expr), Some(ref mut host), Some(mreg)) =
                (expr_opt.clone(), self.arena_host.as_mut(), self.micro_reg.as_ref())
            {
                let canon_expr = canonicalize_visual_trace_expr(&expr, mreg);
                let mut cids = Vec::new();
                collect_concepts_local(&canon_expr, &mut cids);
                let ctx = task_graph_delta_512d(train);
                let d128 = task_pure_delta_128d(train);
                let _ = encode_residual_512d;
                self.wake_concept_examples.push((ctx, cids.clone()));
                self.wake_delta_examples.push((d128, cids));
                for dv in &syn.on_path_states {
                    self.value_examples.push((dv.clone(), true));
                }
                for dv in &syn.off_path_states {
                    self.value_examples.push((dv.clone(), false));
                }
                let og_reg_clone = self.og_reg.clone();
                let mreg_clone = mreg.clone();
                let lib_snap = memory.concept_programs().clone();
                if let Some(og_r) = og_reg_clone.as_ref() {
                    seed_associative_memory_from_expr(
                        memory,
                        &canon_expr,
                        train,
                        og_r,
                        Some(&mreg_clone),
                        &lib_snap,
                        epoch,
                        false,
                        4.0,
                    );
                    memory.rebuild_hopfield_csls_cohorts(10);
                }
                let io_samples = train
                    .iter()
                    .map(|p| {
                        let ih = host.insert_grid(GridState::from_input(&p.input));
                        let oh = host.insert_grid(GridState::from_input(&p.output));
                        (vec![ih], oh)
                    })
                    .collect();
                trace_recorded = memory.record_wake_program_trace(
                    ProgramTrace {
                        task_id: task_uid,
                        expr: canon_expr,
                        io_samples,
                        epoch,
                        is_imagination: false,
                    },
                    false,
                );
            }
        }
        // Keep `scratch_mem` alive until here without borrowing conflict.
        let _ = scratch_mem;

        LiveVisualSolveReport {
            train_exact,
            expr: expr_opt,
            expr_signature,
            thought_ir_summary,
            ascii_render,
            test_predictions,
            nodes_expanded: syn.nodes_expanded,
            skill_invocations,
            trace_recorded,
            is_imagination,
        }
    }

    /// Runs Sleep consolidation directly against the live persistent `HybridVisualHost`
    /// (zero `NullProgramHost` fallback!): behavioral equivalence clustering (`R-323`),
    /// `Stitch` MDL compression, optional M67-quarantined Helmholtz Dream/Play (`L1 + L2`),
    /// and `JEPA-2` proposer distillation.
    pub fn consolidate_in_sleep(
        &mut self,
        memory: &mut AssociativeMemory,
        lang: &LanguageTag,
        epoch: u64,
        run_dream_play: bool,
        dream_seed: u64,
        stitch_cfg: &StitchConfig,
    ) -> LiveVisualSleepReport {
        self.ensure_seeded(memory, lang);
        let mut behavioral_clusters_merged = 0usize;
        let mut dream_skills_l1 = 0usize;
        let mut dream_skills_l2 = 0usize;
        let mut m67_wake_imagination_traces = memory
            .concept_programs()
            .wake_traces
            .iter()
            .filter(|t| t.is_imagination)
            .count();

        if let Some(ref mut host) = self.arena_host {
            let mut traces_tmp: Vec<ProgramTrace> = memory
                .concept_programs()
                .wake_traces
                .iter()
                .cloned()
                .collect();
            let lib_snap = memory.concept_programs().clone();
            if !traces_tmp.is_empty() {
                behavioral_clusters_merged = cluster_behavioral_equivalents_in_traces(
                    &mut traces_tmp,
                    host,
                    &lib_snap,
                    dream_seed,
                );
                if behavioral_clusters_merged > 0 {
                    memory.concept_programs_mut().wake_traces = traces_tmp.into();
                }
            }
        }

        let stitch_report = if let Some(ref mut host) = self.arena_host {
            let host_dyn: &mut dyn ProgramHost = host;
            memory.consolidate_concept_programs_stitch(stitch_cfg, Some(host_dyn), epoch)
        } else {
            StitchConsolidationReport::default()
        };
        let wake_admitted = stitch_report.admitted_concepts.len();

        let mut dream_proposer = None;
        if run_dream_play {
            if let Some(ref mreg) = self.micro_reg {
                // M141-2: Bridge M139 3D persistent slot-track object-files into live
                // `memory.hopfield_step_bank` (`is_imagination = true`, strictly M67 == 0)
                // and ground cross-domain analogies without throwing away the result.
                let _ = crate::video_concepts::seed_video_object_files_into_hopfield(
                    memory,
                    mreg,
                    self.og_reg.as_ref(),
                    dream_seed ^ 0x1412,
                    32,
                );
                let (dp, drep) = run_helmholtz_play_dream_phase(memory, mreg, dream_seed, 24);
                memory.rebuild_hopfield_csls_cohorts(10);
                dream_skills_l1 = drep.dream_skills_l1;
                dream_skills_l2 = drep.dream_skills_l2;
                m67_wake_imagination_traces += drep.wake_traces_imagination;
                self.last_dream_report = Some(drep);
                dream_proposer = Some(dp);
            }
        }

        if !self.wake_delta_examples.is_empty() {
            let mut p = JepaProgramProposer::new(128, 64, dream_seed ^ 0xBEEF);
            p.train_on_wake_examples_regularized(
                &self.wake_delta_examples,
                &self.value_examples,
                24,
                0.04,
                1e-3,
                0.02,
            );
            p.fit_knn_ood_and_calibrate(&self.wake_delta_examples, &self.value_examples);
            self.proposer = p;
        } else if let Some(dp) = dream_proposer {
            self.proposer = dp;
        }

        let lib = memory.concept_programs();
        let total_skills = lib
            .programs
            .iter()
            .filter(|p| p.status != AbstractionStatus::Retired)
            .count();
        let max_abstraction_level = lib.max_abstraction_level();

        // Compact arena handles once Wake traces are drained and no active program carries
        // counterexamples requiring old handle replay.
        let has_counterexamples = lib
            .programs
            .iter()
            .any(|p| p.status != AbstractionStatus::Retired && !p.counterexamples.is_empty());
        if lib.wake_traces.is_empty() && !has_counterexamples {
            if let Some(ref mut host) = self.arena_host {
                host.reset();
            }
        }

        LiveVisualSleepReport {
            dream_skills_l1,
            dream_skills_l2,
            wake_admitted,
            total_skills,
            max_abstraction_level,
            behavioral_clusters_merged,
            proposer_trained: self.proposer.trained,
            used_live_hybrid_host: self.arena_host.is_some(),
            m67_wake_imagination_traces,
            stitch_report,
        }
    }

    /// Evaluates a live visual expression with budget checks (used by tests & diagnostics).
    pub fn eval_expr_checked(
        &mut self,
        expr: &ConceptExpr,
        grid: &Grid,
        library: &ConceptProgramLibrary,
    ) -> Option<Grid> {
        let host = self.arena_host.as_mut()?;
        let gh = host.insert_grid(GridState::from_input(grid));
        let val = evaluate_expr(expr, &[gh], library, host, EvalBudget::default()).ok()?;
        host.get_grid(&val).map(|g| g.current.clone())
    }
}
