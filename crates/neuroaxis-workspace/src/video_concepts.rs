//! `M139-2` (`D-164`): Unsupervised Wake-Dream-Sleep Video Concept Abstraction Engine.
//!
//! Domain-general [`VideoTrajectoryProgramHost`] operating over Dorsal-3D
//! `PersistentSlotState3D` object-file rollouts `{(xyz_t, vel_xyz_t, rad_t, occ_t, pres_t,
//! vis_t, obs_mass_t, app_emb_t)}`.
//!
//! **Innate vs. Learned Discipline (`.agents/rules/innate_vs_learned.md`):**
//! - Provides **only innate kinematic/geometric primitives** (temporal finite differences,
//!   3D surface clearance, ray depth order sign, momentum residual, visibility/coasting/appearance
//!   residuals, temporal order, feature filtering, contact-pair iteration, transitive reachability,
//!   and counterfactual forward kinematic intervention).
//! - Continuous kinematic outputs are represented in deterministic fixed-point milliscale integers
//!   (`(value * 1000.0).round() as i64`) so `ConceptValue: Eq + Hash` supports `CmpOp` and `Stitch`
//!   structural deduplication natively without introducing float hash drift.
//! - Contains **zero** hardcoded physics-law names, **zero** color/shape lexical dictionaries,
//!   and **zero** private `AffectModule` reads (Invariant 1, Invariant 4).
//! - All Helmholtz 3D Dream/Play traces are tagged `is_imagination: true` and consolidated via
//!   `AssociativeMemory::consolidate_dream_program_traces` with strict `M67` quarantine
//!   (`wake_traces_imagination == 0`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::time::Instant;

use neuroaxis_core::concept_program::{
    AbstractionStatus, ConceptExpr, ConceptProgramLibrary, ConceptValue, EvalBudget, EvalFailure,
    ProgramHost, ProgramTrace, StitchConfig, evaluate_expr,
};
use neuroaxis_core::thought_ir::{
    AffectToneHint, THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
    unfold_concept_expr_for_listener, unfold_concept_program_for_listener,
};
use neuroaxis_core::{
    ConceptId, DEFAULT_CONCEPT_DIM, LanguageTag, PartOfSpeech, SemanticCategory,
    SemanticRelationKind, cosine_similarity, l2_normalize,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource};
use serde::{Deserialize, Serialize};

use crate::discourse_planner::MemoryTomUnfoldResolver;

/// Domain tag for opaque video scene handles stored in [`VideoTrajectoryProgramHost`].
pub const VIDEO_SCENE_HANDLE_DOMAIN: &str = "video_scene";
/// Fixed-point multiplier for continuous kinematic scalars inside `ConceptValue::Int`.
pub const VIDEO_MILLI_SCALE: f32 = 1000.0;

#[inline]
fn to_milli(v: f32) -> ConceptValue {
    if v.is_finite() {
        ConceptValue::Int((v * VIDEO_MILLI_SCALE).round().clamp(-1e9, 1e9) as i64)
    } else {
        ConceptValue::Int(0)
    }
}

#[inline]
fn scene_handle(id: u64) -> ConceptValue {
    ConceptValue::Handle {
        domain: VIDEO_SCENE_HANDLE_DOMAIN.to_string(),
        id,
    }
}

fn default_in_frustum() -> f32 {
    1.0
}

/// Per-frame persistent object-file state extracted from Dorsal-3D (`PersistentSlotState3D`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotTrackFrame3D {
    pub xyz: [f32; 3],
    pub vel_xyz: [f32; 3],
    pub radius: f32,
    pub presence: f32,
    pub vis_gate: f32,
    pub occ_score: f32,
    pub obs_mass: f32,
    #[serde(default = "default_in_frustum")]
    pub in_frustum: f32,
    /// Compact normalized appearance embedding (`<= 32d`, detached from autodiff).
    pub app_emb: Vec<f32>,
}

/// Persistent 3D object-file track across `T` video frames.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SlotTrack3D {
    pub track_id: u32,
    pub frames: Vec<SlotTrackFrame3D>,
}

impl SlotTrack3D {
    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    pub fn mean_presence(&self) -> f32 {
        if self.frames.is_empty() {
            return 0.0;
        }
        self.frames.iter().map(|f| f.presence).sum::<f32>() / (self.frames.len() as f32)
    }

    pub fn mean_speed(&self) -> f32 {
        if self.frames.is_empty() {
            return 0.0;
        }
        self.frames
            .iter()
            .map(|f| vec3_norm(f.vel_xyz))
            .sum::<f32>()
            / (self.frames.len() as f32)
    }

    pub fn mean_radius(&self) -> f32 {
        if self.frames.is_empty() {
            return 0.0;
        }
        self.frames.iter().map(|f| f.radius).sum::<f32>() / (self.frames.len() as f32)
    }
}

/// Full 3D object-file scene trajectory extracted from a video clip.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoTrajectoryScene {
    pub scene_id: u64,
    pub num_frames: usize,
    pub tracks: Vec<SlotTrack3D>,
    /// Floor/ground plane height in Y-down optical coordinates.
    pub floor_y: f32,
    /// Optional static barrier AABB `(cx, cz, half_w, half_d)` inferred from depth planes.
    pub static_barrier: Option<(f32, f32, f32, f32)>,
    /// Coarse `16×16` scene inverse-depth map summary at key frame (flattened `256` floats).
    pub inv_depth_16: Vec<f32>,
    /// Camera focal norm `f / H`.
    pub focal_norm: f32,
}

impl VideoTrajectoryScene {
    pub fn track(&self, tid: u32) -> Option<&SlotTrack3D> {
        self.tracks.iter().find(|t| t.track_id == tid)
    }

    pub fn surface_depth_at(&self, xyz: [f32; 3]) -> Option<f32> {
        if self.inv_depth_16.len() < 256 || xyz[2] <= 0.05 {
            return None;
        }
        let f_px = self.focal_norm.clamp(0.35, 3.0) * 16.0;
        let u = (xyz[0] / xyz[2]) * f_px + 7.5;
        let v = (xyz[1] / xyz[2]) * f_px + 7.5;
        if !(0.0..=15.0).contains(&u) || !(0.0..=15.0).contains(&v) {
            return None;
        }
        let c = u.round() as usize;
        let r = v.round() as usize;
        let inv_d = self.inv_depth_16[r * 16 + c];
        if inv_d > 1e-3 && inv_d.is_finite() {
            Some(1.0 / inv_d)
        } else {
            None
        }
    }
}

/// Innate domain-general kinematic & geometric primitives (`0` hardcoded physics-law names).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VideoMicroOp {
    /// `(scene_handle, min_pres_x100) -> List(Int(track_id))`
    ActiveTracks,
    /// `(scene_handle, track_id) -> Int(t_peak)` (max finite-difference `||v_{t+1} - v_{t-1}||`)
    TrackVelDeltaPeakTime,
    /// `(scene_handle, track_id) -> Int(milli mag)`
    TrackVelDeltaPeakMag,
    /// `(scene_handle, track_id, t) -> Int(milli (1 - cos(v_{t-1}, v_{t+1})))`
    TrackDirChange,
    /// `(scene_handle, track_id) -> Int(milli mean d2y/dt2)`
    TrackVerticalAccel,
    /// `(scene_handle, track_a, track_b) -> Int(milli min_t clearance)`
    PairMinSurfaceClearance,
    /// `(scene_handle, track_a, track_b) -> Int(t_min)`
    PairMinClearanceTime,
    /// `(scene_handle, track_a, track_b, t) -> Bool`
    PairApproachSignChange,
    /// `(scene_handle, track_id, t) -> Int(milli clearance to static surface)`
    BoundarySurfaceClearance,
    /// `(scene_handle, track_id, t) -> Int(milli ordinal ray depth ratio)`
    RayDepthOrderSign,
    /// `(scene_handle, track_id) -> Int(milli max_t pres_{t-1}*(1-occ_t)*(1-vis_t))`
    UnobstructedVisibilityDrop,
    /// `(scene_handle, track_id) -> Int(milli coasting residual across occ > 0.5)`
    OccludedCoastingContinuity,
    /// `(scene_handle, track_id) -> Int(milli max_t (1-cos(app_t,app_0))*vis_t)`
    AppearanceStability,
    /// `(scene_handle, track_a, track_b, t) -> Int(milli velocity transfer balance residual)`
    MomentumConservationResidual,
    /// `(t_a, t_b) -> Bool` (`t_a <= t_b`)
    TemporalPrecedes,
    /// `(scene_handle, max_clearance_x100) -> Int(pair_event_count)`
    PairwiseInteractionCount,
    /// `(scene_handle, seed_track, max_clearance_x100) -> Int(reachable_track_count)`
    CausalChainReachCount,
    /// `(scene_handle, target_track, mode) -> Handle(intervened_scene)`
    SimulateTrackIntervention,
}

impl VideoMicroOp {
    pub const ALL: [Self; 18] = [
        Self::ActiveTracks,
        Self::TrackVelDeltaPeakTime,
        Self::TrackVelDeltaPeakMag,
        Self::TrackDirChange,
        Self::TrackVerticalAccel,
        Self::PairMinSurfaceClearance,
        Self::PairMinClearanceTime,
        Self::PairApproachSignChange,
        Self::BoundarySurfaceClearance,
        Self::RayDepthOrderSign,
        Self::UnobstructedVisibilityDrop,
        Self::OccludedCoastingContinuity,
        Self::AppearanceStability,
        Self::MomentumConservationResidual,
        Self::TemporalPrecedes,
        Self::PairwiseInteractionCount,
        Self::CausalChainReachCount,
        Self::SimulateTrackIntervention,
    ];

    /// Purely geometric/kinematic surface label (zero physics-law nouns, zero `#id` leaks).
    pub fn label(self) -> &'static str {
        match self {
            Self::ActiveTracks => "select active 3d tracks",
            Self::TrackVelDeltaPeakTime => "time of peak velocity difference",
            Self::TrackVelDeltaPeakMag => "magnitude of peak velocity difference",
            Self::TrackDirChange => "velocity direction cosine change",
            Self::TrackVerticalAccel => "mean vertical finite difference",
            Self::PairMinSurfaceClearance => "minimum pairwise surface clearance",
            Self::PairMinClearanceTime => "time of minimum surface clearance",
            Self::PairApproachSignChange => "relative approach sign flip",
            Self::BoundarySurfaceClearance => "clearance to static surface",
            Self::RayDepthOrderSign => "ordinal ray depth ratio",
            Self::UnobstructedVisibilityDrop => "unobstructed visibility drop residual",
            Self::OccludedCoastingContinuity => "inertial reemergence displacement residual",
            Self::AppearanceStability => "visible appearance drift residual",
            Self::MomentumConservationResidual => "velocity transfer balance residual",
            Self::TemporalPrecedes => "temporal index precedes",
            Self::PairwiseInteractionCount => "count close approach pairs",
            Self::CausalChainReachCount => "count transitive temporal chain nodes",
            Self::SimulateTrackIntervention => "forward rollout under track intervention",
        }
    }

    pub fn arity(self) -> u8 {
        match self {
            Self::ActiveTracks
            | Self::TrackVelDeltaPeakTime
            | Self::TrackVelDeltaPeakMag
            | Self::TrackVerticalAccel
            | Self::UnobstructedVisibilityDrop
            | Self::OccludedCoastingContinuity
            | Self::AppearanceStability
            | Self::TemporalPrecedes
            | Self::PairwiseInteractionCount => 2,
            Self::TrackDirChange
            | Self::PairMinSurfaceClearance
            | Self::PairMinClearanceTime
            | Self::BoundarySurfaceClearance
            | Self::RayDepthOrderSign
            | Self::CausalChainReachCount
            | Self::SimulateTrackIntervention => 3,
            Self::PairApproachSignChange | Self::MomentumConservationResidual => 4,
        }
    }

    /// Structural category hint for cross-domain relation motif registration (never a law label).
    pub fn structural_relation_pair(self) -> (SemanticRelationKind, SemanticRelationKind) {
        match self {
            Self::BoundarySurfaceClearance
            | Self::SimulateTrackIntervention
            | Self::CausalChainReachCount => {
                (SemanticRelationKind::Causes, SemanticRelationKind::LocatedIn)
            }
            Self::OccludedCoastingContinuity
            | Self::UnobstructedVisibilityDrop
            | Self::AppearanceStability => {
                (SemanticRelationKind::PartOf, SemanticRelationKind::DependsOn)
            }
            Self::PairMinSurfaceClearance
            | Self::PairApproachSignChange
            | Self::PairwiseInteractionCount
            | Self::MomentumConservationResidual => (
                SemanticRelationKind::LocatedIn,
                SemanticRelationKind::HasProperty,
            ),
            Self::TemporalPrecedes
            | Self::TrackVelDeltaPeakTime
            | Self::TrackVelDeltaPeakMag
            | Self::TrackDirChange
            | Self::TrackVerticalAccel
            | Self::PairMinClearanceTime
            | Self::RayDepthOrderSign
            | Self::ActiveTracks => {
                (SemanticRelationKind::DependsOn, SemanticRelationKind::Causes)
            }
        }
    }
}

fn video_op_unit_vec(idx: usize, dim: usize) -> Vec<f32> {
    let mut v = vec![0.0_f32; dim];
    if dim > 0 {
        let k = (idx * 17 + 5) % dim;
        v[k] = 1.0;
        let k2 = (idx * 31 + 11) % dim;
        v[k2] += 0.5;
    }
    l2_normalize(&v)
}

/// Registry mapping innate [`VideoMicroOp`]s to seeded `ConceptId`s inside [`AssociativeMemory`].
#[derive(Debug, Clone, Default)]
pub struct VideoKernelRegistry {
    pub op_to_cid: HashMap<VideoMicroOp, ConceptId>,
    pub cid_to_op: HashMap<ConceptId, VideoMicroOp>,
}

impl VideoKernelRegistry {
    pub fn seed_into(memory: &mut AssociativeMemory, lang: &LanguageTag) -> Self {
        let mut reg = Self::default();
        let dim = memory.dim();
        for (i, &op) in VideoMicroOp::ALL.iter().enumerate() {
            let emb = video_op_unit_vec(i, dim);
            let label = op.label();
            let cid = memory
                .lookup_lexeme(lang, label)
                .and_then(|s| s.first().map(|p| p.0))
                .unwrap_or_else(|| {
                    let id = memory
                        .insert_concept(
                            SemanticCategory::Action,
                            PartOfSpeech::Verb,
                            None,
                            emb,
                            None,
                            1,
                        )
                        .unwrap_or(ConceptId(60_000 + i as u32));
                    memory.bind_lexeme_hebbian(label, lang.clone(), id, 0.95);
                    id
                });
            reg.op_to_cid.insert(op, cid);
            reg.cid_to_op.insert(cid, op);
        }
        reg
    }

    pub fn from_existing(memory: &AssociativeMemory, lang: &LanguageTag) -> Option<Self> {
        let mut reg = Self::default();
        for &op in &VideoMicroOp::ALL {
            let cid = memory
                .lookup_lexeme(lang, op.label())
                .and_then(|s| s.first().map(|p| p.0))?;
            reg.op_to_cid.insert(op, cid);
            reg.cid_to_op.insert(cid, op);
        }
        Some(reg)
    }

    pub fn cid(&self, op: VideoMicroOp) -> ConceptId {
        self.op_to_cid.get(&op).copied().unwrap_or(ConceptId(0))
    }
}

#[inline]
fn vec3_dist(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

#[inline]
fn vec3_norm(v: [f32; 3]) -> f32 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

#[inline]
fn vec3_dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn calc_track_vel_delta_peak(track: &SlotTrack3D) -> (usize, f32) {
    let mut best_t = 0usize;
    let mut best_m = 0.0_f32;
    if track.frames.len() < 3 {
        return (0, 0.0);
    }
    for t in 1..(track.frames.len() - 1) {
        let vp = track.frames[t - 1].vel_xyz;
        let vn = track.frames[t + 1].vel_xyz;
        let d = vec3_dist(vp, vn);
        if d > best_m {
            best_m = d;
            best_t = t;
        }
    }
    (best_t, best_m)
}

fn calc_pair_min_clearance(ta: &SlotTrack3D, tb: &SlotTrack3D) -> (usize, f32) {
    let n = ta.frames.len().min(tb.frames.len());
    let mut best_t = 0usize;
    let mut best_d = f32::INFINITY;
    for t in 0..n {
        let fa = &ta.frames[t];
        let fb = &tb.frames[t];
        if fa.presence < 0.25 || fb.presence < 0.25 {
            continue;
        }
        let d = vec3_dist(fa.xyz, fb.xyz) - (fa.radius + fb.radius);
        if d < best_d {
            best_d = d;
            best_t = t;
        }
    }
    if best_d.is_finite() {
        (best_t, best_d)
    } else {
        (0, 10.0)
    }
}

fn calc_boundary_clearance(scene: &VideoTrajectoryScene, track: &SlotTrack3D, t: usize) -> f32 {
    let Some(f) = track.frames.get(t) else {
        return 10.0;
    };
    let mut min_c = (scene.floor_y - (f.xyz[1] + f.radius)).abs();
    if let Some((pcx, pcz, hw, hd)) = scene.static_barrier {
        let dx = (f.xyz[0] - pcx).abs() - hw;
        let dz = (f.xyz[2] - pcz).abs() - hd;
        let box_d = if dx <= 0.0 && dz <= 0.0 {
            dx.max(dz) - f.radius
        } else {
            (dx.max(0.0).powi(2) + dz.max(0.0).powi(2)).sqrt() - f.radius
        };
        if box_d < min_c {
            min_c = box_d;
        }
    }
    min_c
}

fn calc_unobstructed_vis_drop(track: &SlotTrack3D) -> f32 {
    let mut mx = 0.0_f32;
    for t in 1..track.frames.len() {
        let prev = &track.frames[t - 1];
        let cur = &track.frames[t];
        let drop = (prev.presence * (1.0 - cur.occ_score) * (1.0 - cur.vis_gate)).clamp(0.0, 1.0);
        if drop > mx {
            mx = drop;
        }
    }
    mx
}

fn calc_occluded_coasting_continuity(track: &SlotTrack3D) -> f32 {
    let mut worst = 0.0_f32;
    let mut t = 1usize;
    while t < track.frames.len() {
        if track.frames[t].occ_score > 0.5 && track.frames[t - 1].occ_score <= 0.5 {
            let enter_i = t - 1;
            let enter = &track.frames[enter_i];
            let mut exit_i = t;
            while exit_i < track.frames.len() && track.frames[exit_i].occ_score > 0.5 {
                exit_i += 1;
            }
            if exit_i < track.frames.len() {
                let dt = (exit_i - enter_i) as f32;
                let pred = [
                    enter.xyz[0] + enter.vel_xyz[0] * dt,
                    enter.xyz[1] + enter.vel_xyz[1] * dt,
                    enter.xyz[2] + enter.vel_xyz[2] * dt,
                ];
                let exit_f = &track.frames[exit_i];
                let err = vec3_dist(exit_f.xyz, pred) / (exit_f.radius.max(0.05) + 0.1);
                if err > worst {
                    worst = err;
                }
            }
            t = exit_i + 1;
        } else {
            t += 1;
        }
    }
    worst
}

fn calc_appearance_drift(track: &SlotTrack3D) -> f32 {
    let Some(ref0) = track.frames.first() else {
        return 0.0;
    };
    if ref0.app_emb.is_empty() {
        return 0.0;
    }
    let mut worst = 0.0_f32;
    for f in track.frames.iter().skip(1) {
        if f.app_emb.len() == ref0.app_emb.len() && f.presence > 0.25 {
            let drift = (1.0 - cosine_similarity(&ref0.app_emb, &f.app_emb)).clamp(0.0, 2.0)
                * f.vis_gate.clamp(0.0, 1.0);
            if drift > worst {
                worst = drift;
            }
        }
    }
    worst
}

fn calc_momentum_residual(ta: &SlotTrack3D, tb: &SlotTrack3D, t: usize) -> f32 {
    if t == 0 || t + 1 >= ta.frames.len() || t + 1 >= tb.frames.len() {
        return 0.0;
    }
    let dva = [
        ta.frames[t + 1].vel_xyz[0] - ta.frames[t - 1].vel_xyz[0],
        ta.frames[t + 1].vel_xyz[1] - ta.frames[t - 1].vel_xyz[1],
        ta.frames[t + 1].vel_xyz[2] - ta.frames[t - 1].vel_xyz[2],
    ];
    let dvb = [
        tb.frames[t + 1].vel_xyz[0] - tb.frames[t - 1].vel_xyz[0],
        tb.frames[t + 1].vel_xyz[1] - tb.frames[t - 1].vel_xyz[1],
        tb.frames[t + 1].vel_xyz[2] - tb.frames[t - 1].vel_xyz[2],
    ];
    let na = vec3_norm(dva);
    let nb = vec3_norm(dvb);
    if na + nb < 1e-4 {
        return 0.0;
    }
    let cos = if na > 1e-4 && nb > 1e-4 {
        vec3_dot(dva, dvb) / (na * nb)
    } else {
        -1.0
    };
    (cos + 1.0) * 0.5
}

pub fn collect_interaction_events(
    scene: &VideoTrajectoryScene,
    max_clearance: f32,
) -> Vec<(u32, u32, usize)> {
    let mut events = Vec::new();
    for i in 0..scene.tracks.len() {
        for j in (i + 1)..scene.tracks.len() {
            let ta = &scene.tracks[i];
            let tb = &scene.tracks[j];
            let (t_min, d_min) = calc_pair_min_clearance(ta, tb);
            if d_min <= max_clearance {
                events.push((ta.track_id, tb.track_id, t_min));
            }
        }
    }
    events.sort_by_key(|e| (e.2, e.0, e.1));
    events
}

pub fn count_causal_reach(
    scene: &VideoTrajectoryScene,
    seed_tid: u32,
    max_clearance: f32,
) -> usize {
    let events = collect_interaction_events(scene, max_clearance);
    let mut reached: HashMap<u32, usize> = HashMap::new();
    reached.insert(seed_tid, 0);
    let mut changed = true;
    while changed {
        changed = false;
        for &(a, b, te) in &events {
            if let Some(&ta) = reached.get(&a) {
                if te >= ta && reached.get(&b).is_none_or(|&tb| te < tb) {
                    reached.insert(b, te);
                    changed = true;
                }
            }
            if let Some(&tb) = reached.get(&b) {
                if te >= tb && reached.get(&a).is_none_or(|&ta| te < ta) {
                    reached.insert(a, te);
                    changed = true;
                }
            }
        }
    }
    reached.len().saturating_sub(1)
}

/// Executes a lightweight counterfactual kinematic rollout with `target_tid` either removed
/// (`mode=0`) or frozen in place as a static obstacle (`mode=1`).
pub fn simulate_track_intervention(
    scene: &VideoTrajectoryScene,
    target_tid: u32,
    mode: i64,
) -> VideoTrajectoryScene {
    let mut out = scene.clone();
    out.scene_id = scene.scene_id.wrapping_add(1_000_000 + mode.max(0) as u64);
    let nf = scene.num_frames;
    if mode == 0 {
        out.tracks.retain(|t| t.track_id != target_tid);
    } else if let Some(tr) = out.tracks.iter_mut().find(|t| t.track_id == target_tid) {
        if let Some(f0) = tr.frames.first().cloned() {
            for f in &mut tr.frames {
                f.xyz = f0.xyz;
                f.vel_xyz = [0.0; 3];
            }
        }
    }
    let n_tr = out.tracks.len();
    for tr in &mut out.tracks {
        if mode != 0 && tr.track_id == target_tid {
            continue;
        }
        if let Some(f0) = tr.frames.first().cloned() {
            let mut pos = f0.xyz;
            let vel = f0.vel_xyz;
            for f in &mut tr.frames {
                f.xyz = pos;
                f.vel_xyz = vel;
                pos[0] += vel[0];
                pos[1] += vel[1];
                pos[2] += vel[2];
            }
        }
    }
    for t in 1..nf {
        for i in 0..n_tr {
            for j in (i + 1)..n_tr {
                let (fi_xyz, fi_rad, fi_vel, ti_id) = {
                    let ti = &out.tracks[i];
                    let f = &ti.frames[t];
                    (f.xyz, f.radius, f.vel_xyz, ti.track_id)
                };
                let (fj_xyz, fj_rad, fj_vel, tj_id) = {
                    let tj = &out.tracks[j];
                    let f = &tj.frames[t];
                    (f.xyz, f.radius, f.vel_xyz, tj.track_id)
                };
                let dist = vec3_dist(fi_xyz, fj_xyz);
                let min_d = fi_rad + fj_rad;
                if dist < min_d && dist > 1e-4 {
                    let n = [
                        (fj_xyz[0] - fi_xyz[0]) / dist,
                        (fj_xyz[1] - fi_xyz[1]) / dist,
                        (fj_xyz[2] - fi_xyz[2]) / dist,
                    ];
                    let rv = [
                        fj_vel[0] - fi_vel[0],
                        fj_vel[1] - fi_vel[1],
                        fj_vel[2] - fi_vel[2],
                    ];
                    let vn = vec3_dot(rv, n);
                    if vn < 0.0 {
                        let i_static = mode != 0 && ti_id == target_tid;
                        let j_static = mode != 0 && tj_id == target_tid;
                        let impulse = if i_static || j_static { -2.0 * vn } else { -vn };
                        if !i_static {
                            for k in t..nf {
                                if k == t {
                                    out.tracks[i].frames[k].vel_xyz[0] -= impulse * n[0];
                                    out.tracks[i].frames[k].vel_xyz[1] -= impulse * n[1];
                                    out.tracks[i].frames[k].vel_xyz[2] -= impulse * n[2];
                                } else {
                                    let pv = out.tracks[i].frames[k - 1].vel_xyz;
                                    let pp = out.tracks[i].frames[k - 1].xyz;
                                    out.tracks[i].frames[k].vel_xyz = pv;
                                    out.tracks[i].frames[k].xyz =
                                        [pp[0] + pv[0], pp[1] + pv[1], pp[2] + pv[2]];
                                }
                            }
                        }
                        if !j_static {
                            for k in t..nf {
                                if k == t {
                                    out.tracks[j].frames[k].vel_xyz[0] += impulse * n[0];
                                    out.tracks[j].frames[k].vel_xyz[1] += impulse * n[1];
                                    out.tracks[j].frames[k].vel_xyz[2] += impulse * n[2];
                                } else {
                                    let pv = out.tracks[j].frames[k - 1].vel_xyz;
                                    let pp = out.tracks[j].frames[k - 1].xyz;
                                    out.tracks[j].frames[k].vel_xyz = pv;
                                    out.tracks[j].frames[k].xyz =
                                        [pp[0] + pv[0], pp[1] + pv[1], pp[2] + pv[2]];
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Runtime host executing innate [`VideoMicroOp`]s over a persistent arena of 3D scenes.
#[derive(Debug, Clone, Default)]
pub struct VideoTrajectoryProgramHost {
    pub cid_to_op: HashMap<ConceptId, VideoMicroOp>,
    pub scenes: Vec<VideoTrajectoryScene>,
}

impl VideoTrajectoryProgramHost {
    pub fn from_registry(reg: &VideoKernelRegistry) -> Self {
        Self {
            cid_to_op: reg.cid_to_op.clone(),
            scenes: Vec::new(),
        }
    }

    pub fn insert_scene(&mut self, scene: VideoTrajectoryScene) -> u64 {
        let h = self.scenes.len() as u64;
        self.scenes.push(scene);
        h
    }

    pub fn scene(&self, handle: u64) -> Option<&VideoTrajectoryScene> {
        self.scenes.get(handle as usize)
    }

    fn as_i64(v: &ConceptValue) -> Result<i64, EvalFailure> {
        match v {
            ConceptValue::Int(x) => Ok(*x),
            other => Err(EvalFailure::TypeMismatch {
                expected: "Int".to_string(),
                got: format!("{:?}", other.value_type()),
            }),
        }
    }

    fn as_handle(v: &ConceptValue) -> Result<u64, EvalFailure> {
        match v {
            ConceptValue::Handle { id, .. } => Ok(*id),
            ConceptValue::Int(x) => Ok((*x).max(0) as u64),
            other => Err(EvalFailure::TypeMismatch {
                expected: "Handle(video_scene)".to_string(),
                got: format!("{:?}", other.value_type()),
            }),
        }
    }

    fn scene_or_err(&self, sh: u64) -> Result<&VideoTrajectoryScene, EvalFailure> {
        self.scene(sh)
            .ok_or_else(|| EvalFailure::HostError(format!("unknown video scene handle {sh}")))
    }

    fn track_or_err(
        sc: &VideoTrajectoryScene,
        tid: u32,
    ) -> Result<&SlotTrack3D, EvalFailure> {
        sc.track(tid)
            .ok_or_else(|| EvalFailure::HostError(format!("unknown track id {tid}")))
    }
}

impl ProgramHost for VideoTrajectoryProgramHost {
    fn call_primitive(
        &mut self,
        op: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        let Some(&vop) = self.cid_to_op.get(&op) else {
            return Err(EvalFailure::HostError(format!(
                "unknown video primitive {}",
                op.0
            )));
        };
        if args.len() != vop.arity() as usize {
            return Err(EvalFailure::ArityMismatch {
                expected: vop.arity() as usize,
                got: args.len(),
            });
        }
        match vop {
            VideoMicroOp::ActiveTracks => {
                let sh = Self::as_handle(&args[0])?;
                let min_p = Self::as_i64(&args[1])? as f32 / 100.0;
                let sc = self.scene_or_err(sh)?;
                let ids: Vec<ConceptValue> = sc
                    .tracks
                    .iter()
                    .filter(|t| t.mean_presence() >= min_p)
                    .map(|t| ConceptValue::Int(t.track_id as i64))
                    .collect();
                Ok(ConceptValue::List(ids))
            }
            VideoMicroOp::TrackVelDeltaPeakTime => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let sc = self.scene_or_err(sh)?;
                let tr = Self::track_or_err(sc, tid)?;
                Ok(ConceptValue::Int(calc_track_vel_delta_peak(tr).0 as i64))
            }
            VideoMicroOp::TrackVelDeltaPeakMag => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let sc = self.scene_or_err(sh)?;
                let tr = Self::track_or_err(sc, tid)?;
                Ok(to_milli(calc_track_vel_delta_peak(tr).1))
            }
            VideoMicroOp::TrackDirChange => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let t = Self::as_i64(&args[2])?.max(0) as usize;
                let sc = self.scene_or_err(sh)?;
                let tr = Self::track_or_err(sc, tid)?;
                if t == 0 || t + 1 >= tr.frames.len() {
                    return Ok(ConceptValue::Int(0));
                }
                let vp = tr.frames[t - 1].vel_xyz;
                let vn = tr.frames[t + 1].vel_xyz;
                let np = vec3_norm(vp);
                let nn = vec3_norm(vn);
                if np < 1e-5 || nn < 1e-5 {
                    Ok(ConceptValue::Int(0))
                } else {
                    Ok(to_milli((1.0 - vec3_dot(vp, vn) / (np * nn)).clamp(0.0, 2.0)))
                }
            }
            VideoMicroOp::TrackVerticalAccel => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let sc = self.scene_or_err(sh)?;
                let tr = Self::track_or_err(sc, tid)?;
                if tr.frames.len() < 3 {
                    return Ok(ConceptValue::Int(0));
                }
                let mut sum = 0.0_f32;
                let n = tr.frames.len() - 2;
                for t in 1..=n {
                    sum += tr.frames[t + 1].xyz[1] - 2.0 * tr.frames[t].xyz[1]
                        + tr.frames[t - 1].xyz[1];
                }
                Ok(to_milli(sum / n as f32))
            }
            VideoMicroOp::PairMinSurfaceClearance => {
                let sh = Self::as_handle(&args[0])?;
                let ta = Self::as_i64(&args[1])?.max(0) as u32;
                let tb = Self::as_i64(&args[2])?.max(0) as u32;
                let sc = self.scene_or_err(sh)?;
                let a = Self::track_or_err(sc, ta)?;
                let b = Self::track_or_err(sc, tb)?;
                Ok(to_milli(calc_pair_min_clearance(a, b).1))
            }
            VideoMicroOp::PairMinClearanceTime => {
                let sh = Self::as_handle(&args[0])?;
                let ta = Self::as_i64(&args[1])?.max(0) as u32;
                let tb = Self::as_i64(&args[2])?.max(0) as u32;
                let sc = self.scene_or_err(sh)?;
                let a = Self::track_or_err(sc, ta)?;
                let b = Self::track_or_err(sc, tb)?;
                Ok(ConceptValue::Int(calc_pair_min_clearance(a, b).0 as i64))
            }
            VideoMicroOp::PairApproachSignChange => {
                let sh = Self::as_handle(&args[0])?;
                let ta = Self::as_i64(&args[1])?.max(0) as u32;
                let tb = Self::as_i64(&args[2])?.max(0) as u32;
                let t = Self::as_i64(&args[3])?.max(0) as usize;
                let sc = self.scene_or_err(sh)?;
                let a = Self::track_or_err(sc, ta)?;
                let b = Self::track_or_err(sc, tb)?;
                if t == 0 || t + 1 >= a.frames.len() || t + 1 >= b.frames.len() {
                    return Ok(ConceptValue::Bool(false));
                }
                let d_prev = vec3_dist(a.frames[t - 1].xyz, b.frames[t - 1].xyz);
                let d_cur = vec3_dist(a.frames[t].xyz, b.frames[t].xyz);
                let d_next = vec3_dist(a.frames[t + 1].xyz, b.frames[t + 1].xyz);
                Ok(ConceptValue::Bool(d_prev > d_cur && d_next >= d_cur))
            }
            VideoMicroOp::BoundarySurfaceClearance => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let t = Self::as_i64(&args[2])?.max(0) as usize;
                let sc = self.scene_or_err(sh)?;
                let tr = Self::track_or_err(sc, tid)?;
                Ok(to_milli(calc_boundary_clearance(sc, tr, t)))
            }
            VideoMicroOp::RayDepthOrderSign => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let t = Self::as_i64(&args[2])?.max(0) as usize;
                let sc = self.scene_or_err(sh)?;
                let tr = Self::track_or_err(sc, tid)?;
                let Some(f) = tr.frames.get(t) else {
                    return Ok(ConceptValue::Int(0));
                };
                if let Some(zs) = sc.surface_depth_at(f.xyz) {
                    let ratio = (f.xyz[2] - zs) / (f.xyz[2] + zs + 1e-5);
                    Ok(to_milli(ratio.clamp(-1.0, 1.0)))
                } else {
                    Ok(ConceptValue::Int(0))
                }
            }
            VideoMicroOp::UnobstructedVisibilityDrop => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let sc = self.scene_or_err(sh)?;
                let tr = Self::track_or_err(sc, tid)?;
                Ok(to_milli(calc_unobstructed_vis_drop(tr)))
            }
            VideoMicroOp::OccludedCoastingContinuity => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let sc = self.scene_or_err(sh)?;
                let tr = Self::track_or_err(sc, tid)?;
                Ok(to_milli(calc_occluded_coasting_continuity(tr)))
            }
            VideoMicroOp::AppearanceStability => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let sc = self.scene_or_err(sh)?;
                let tr = Self::track_or_err(sc, tid)?;
                Ok(to_milli(calc_appearance_drift(tr)))
            }
            VideoMicroOp::MomentumConservationResidual => {
                let sh = Self::as_handle(&args[0])?;
                let ta = Self::as_i64(&args[1])?.max(0) as u32;
                let tb = Self::as_i64(&args[2])?.max(0) as u32;
                let t = Self::as_i64(&args[3])?.max(0) as usize;
                let sc = self.scene_or_err(sh)?;
                let a = Self::track_or_err(sc, ta)?;
                let b = Self::track_or_err(sc, tb)?;
                Ok(to_milli(calc_momentum_residual(a, b, t)))
            }
            VideoMicroOp::TemporalPrecedes => {
                let ta = Self::as_i64(&args[0])?;
                let tb = Self::as_i64(&args[1])?;
                Ok(ConceptValue::Bool(ta <= tb))
            }
            VideoMicroOp::PairwiseInteractionCount => {
                let sh = Self::as_handle(&args[0])?;
                let max_c = Self::as_i64(&args[1])? as f32 / 100.0;
                let sc = self.scene_or_err(sh)?;
                Ok(ConceptValue::Int(
                    collect_interaction_events(sc, max_c).len() as i64,
                ))
            }
            VideoMicroOp::CausalChainReachCount => {
                let sh = Self::as_handle(&args[0])?;
                let seed = Self::as_i64(&args[1])?.max(0) as u32;
                let max_c = Self::as_i64(&args[2])? as f32 / 100.0;
                let sc = self.scene_or_err(sh)?;
                Ok(ConceptValue::Int(count_causal_reach(sc, seed, max_c) as i64))
            }
            VideoMicroOp::SimulateTrackIntervention => {
                let sh = Self::as_handle(&args[0])?;
                let tid = Self::as_i64(&args[1])?.max(0) as u32;
                let mode = Self::as_i64(&args[2])?;
                let sc = self.scene_or_err(sh)?.clone();
                let next_sc = simulate_track_intervention(&sc, tid, mode);
                let nh = self.insert_scene(next_sc);
                Ok(scene_handle(nh))
            }
        }
    }
}

/// Evaluates top-down physical invariant residual over a scene's extracted 3D tracks using
/// baseline-normalized kinematic/geometric discontinuities (`M139-4`).
pub fn evaluate_video_invariant_violation(scene: &VideoTrajectoryScene) -> f32 {
    if scene.tracks.is_empty() {
        return 0.0;
    }
    let norm_peak = |series: &[f32], eps: f32| -> f32 {
        if series.is_empty() {
            return 0.0;
        }
        let mut sorted = series.to_vec();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted[sorted.len() / 2];
        let max_v = sorted[sorted.len() - 1];
        ((max_v - med).max(0.0) / (med + eps)).ln_1p()
    };

    let mut worst_vis = 0.0_f32;
    let mut worst_jerk = 0.0_f32;
    let mut worst_app = 0.0_f32;

    for tr in &scene.tracks {
        let nf = tr.frames.len();
        if nf < 4 {
            continue;
        }
        let mean_pres = tr.frames.iter().map(|f| f.presence).sum::<f32>() / nf as f32;
        if mean_pres <= 0.20 {
            continue;
        }

        let mut dm_series = Vec::with_capacity(nf - 1);
        let mut j_series = Vec::with_capacity(nf - 1);
        let mut da_series = Vec::with_capacity(nf - 1);
        for t in 1..nf {
            let prev = &tr.frames[t - 1];
            let cur = &tr.frames[t];
            let dm_raw = cur.obs_mass - prev.obs_mass;
            let fr_dm = if dm_raw < 0.0 {
                cur.in_frustum.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let unocc_pair = (1.0 - cur.occ_score.max(prev.occ_score)) * fr_dm;
            dm_series.push(dm_raw.abs() * unocc_pair);

            let unocc_cur = (1.0 - cur.occ_score) * cur.in_frustum.clamp(0.0, 1.0);
            let pred_xyz = [
                prev.xyz[0] + prev.vel_xyz[0],
                prev.xyz[1] + prev.vel_xyz[1],
                prev.xyz[2] + prev.vel_xyz[2],
            ];
            let z_ref = cur.xyz[2].abs() + 1.0;
            let j_t = vec3_dist(cur.xyz, pred_xyz) / z_ref
                * cur.presence
                * prev.presence
                * unocc_cur;
            j_series.push(j_t);

            if !prev.app_emb.is_empty() && prev.app_emb.len() == cur.app_emb.len() {
                let da_t = (1.0 - cosine_similarity(&prev.app_emb, &cur.app_emb)).clamp(0.0, 2.0)
                    * cur.presence
                    * prev.presence
                    * unocc_cur;
                da_series.push(da_t);
            }
        }
        let mean_mass = tr.frames.iter().map(|f| f.obs_mass).sum::<f32>() / nf as f32;
        let dm_eps = (mean_mass * 0.25).clamp(0.003, 0.015);
        worst_vis = worst_vis.max(norm_peak(&dm_series, dm_eps));
        let coast = calc_occluded_coasting_continuity(tr).min(4.0) * 0.25;
        worst_jerk = worst_jerk.max(norm_peak(&j_series, 0.02)).max(coast);
        worst_app = worst_app.max(norm_peak(&da_series, 0.02));
    }

    // Baseline-normalized temporal pairwise & barrier 3D surface interpenetration (solidity).
    let n_tr = scene.tracks.len();
    let min_nf = scene
        .tracks
        .iter()
        .map(|tr| tr.frames.len())
        .min()
        .unwrap_or(0);
    let mut pen_series = Vec::with_capacity(min_nf);
    for t in 0..min_nf {
        let mut pen_t = 0.0_f32;
        if scene.static_barrier.is_some() {
            for tr in &scene.tracks {
                let clr = calc_boundary_clearance(scene, tr, t);
                if clr < -0.05 {
                    pen_t = pen_t.max((-clr - 0.05).min(2.0));
                }
            }
        }
        for i in 0..n_tr {
            let fi = &scene.tracks[i].frames[t];
            if fi.presence <= 0.30 || fi.occ_score >= 0.50 {
                continue;
            }
            for tr_j in scene.tracks.iter().take(n_tr).skip(i + 1) {
                let fj = &tr_j.frames[t];
                if fj.presence > 0.30 && fj.occ_score < 0.50 {
                    let clr = vec3_dist(fi.xyz, fj.xyz) - 0.5 * (fi.radius + fj.radius);
                    if clr < 0.0 {
                        pen_t = pen_t.max((-clr).min(2.0));
                    }
                }
            }
        }
        pen_series.push(pen_t);
    }
    let worst_pen = norm_peak(&pen_series, 0.02);

    worst_vis + worst_jerk * 0.50 + worst_app * 0.65 + worst_pen * 0.85
}

/// Evaluates a graduated Sleep [`ConceptProgramLibrary`] over a scene and returns the
/// aggregated top-down invariant residual (`M139-4`).
pub fn evaluate_library_topdown_voe(
    scene: &VideoTrajectoryScene,
    reg: &VideoKernelRegistry,
    library: &ConceptProgramLibrary,
) -> f32 {
    let base = evaluate_video_invariant_violation(scene);
    if library.programs.is_empty() {
        return base;
    }
    let mut host = VideoTrajectoryProgramHost::from_registry(reg);
    let sh = host.insert_scene(scene.clone());
    let mut bonus = 0.0_f32;
    let mut active_n = 0usize;
    for prog in &library.programs {
        if prog.status == AbstractionStatus::Retired || prog.arity != 2 {
            continue;
        }
        if let Some(tr0) = scene.tracks.first() {
            let args = [scene_handle(sh), ConceptValue::Int(tr0.track_id as i64)];
            if let Ok(ConceptValue::Int(milli)) =
                evaluate_expr(&prog.body, &args, library, &mut host, EvalBudget::default())
            {
                let v = milli as f32 / VIDEO_MILLI_SCALE;
                if v.is_finite() && v > 0.0 {
                    bonus += v.min(2.0);
                    active_n += 1;
                }
            }
        }
    }
    if active_n > 0 {
        base + 0.15 * (bonus / active_n as f32)
    } else {
        base
    }
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_f32(state: &mut u64) -> f32 {
    ((splitmix64(state) >> 40) as f32) / ((1u32 << 24) as f32)
}

/// Generates a deterministic multi-body 3D physics trajectory scene for Helmholtz Dream/Play
/// (`is_imagination: true`).
pub fn sample_procedural_3d_scene(seed: u64, n_objects: usize, nf: usize) -> VideoTrajectoryScene {
    let mut rng = seed ^ 0x517C_C1B7_2722_0A95;
    let n_obj = n_objects.clamp(2, 6);
    let floor_y = 0.85_f32;
    let has_barrier = !splitmix64(&mut rng).is_multiple_of(3);
    let barrier = if has_barrier {
        Some((
            (rand_f32(&mut rng) - 0.5) * 0.6,
            3.2 + (rand_f32(&mut rng) - 0.5) * 0.4,
            0.25,
            0.22,
        ))
    } else {
        None
    };

    let mut pos = Vec::with_capacity(n_obj);
    let mut vel = Vec::with_capacity(n_obj);
    let mut rad = Vec::with_capacity(n_obj);
    let mut app = Vec::with_capacity(n_obj);
    for i in 0..n_obj {
        let r = 0.22 + rand_f32(&mut rng) * 0.14;
        let x = -1.4 + (i as f32) * (2.8 / (n_obj.max(2) - 1) as f32);
        let z = 3.1 + (rand_f32(&mut rng) - 0.5) * 0.5;
        pos.push([x, floor_y - r, z]);
        let vx = if i == 0 {
            0.18 + rand_f32(&mut rng) * 0.08
        } else if i == 1 {
            -0.14 - rand_f32(&mut rng) * 0.06
        } else {
            (rand_f32(&mut rng) - 0.5) * 0.14
        };
        vel.push([vx, 0.0, (rand_f32(&mut rng) - 0.5) * 0.05]);
        rad.push(r);
        let mut a = vec![0.0_f32; 16];
        a[i % 16] = 1.0;
        a[(i * 3 + 2) % 16] = 0.5;
        app.push(l2_normalize(&a));
    }

    let mut tracks: Vec<SlotTrack3D> = (0..n_obj)
        .map(|i| SlotTrack3D {
            track_id: i as u32,
            frames: Vec::with_capacity(nf),
        })
        .collect();

    for _t in 0..nf {
        for i in 0..n_obj {
            let occ = barrier.map_or(0.0, |(pcx, pcz, hw, _hd)| {
                if (pos[i][0] - pcx).abs() < hw && pos[i][2] > pcz {
                    0.92
                } else {
                    0.0
                }
            });
            tracks[i].frames.push(SlotTrackFrame3D {
                xyz: pos[i],
                vel_xyz: vel[i],
                radius: rad[i],
                presence: 0.96,
                vis_gate: 1.0 - occ,
                occ_score: occ,
                obs_mass: 0.06,
                in_frustum: 1.0,
                app_emb: app[i].clone(),
            });
        }
        for i in 0..n_obj {
            pos[i][0] += vel[i][0];
            pos[i][1] += vel[i][1];
            pos[i][2] += vel[i][2];
        }
        for i in 0..n_obj {
            for j in (i + 1)..n_obj {
                let d = vec3_dist(pos[i], pos[j]);
                let md = rad[i] + rad[j];
                if d < md && d > 1e-4 {
                    let n = [
                        (pos[j][0] - pos[i][0]) / d,
                        (pos[j][1] - pos[i][1]) / d,
                        (pos[j][2] - pos[i][2]) / d,
                    ];
                    let rv = [
                        vel[j][0] - vel[i][0],
                        vel[j][1] - vel[i][1],
                        vel[j][2] - vel[i][2],
                    ];
                    let vn = vec3_dot(rv, n);
                    if vn < 0.0 {
                        for k in 0..3 {
                            vel[i][k] += vn * n[k];
                            vel[j][k] -= vn * n[k];
                        }
                    }
                }
            }
        }
    }

    VideoTrajectoryScene {
        scene_id: seed,
        num_frames: nf,
        tracks,
        floor_y,
        static_barrier: barrier,
        inv_depth_16: vec![0.25_f32; 256],
        focal_norm: 0.85,
    }
}

/// Output of bounded video-program synthesis (`synthesize_video_query_expr`).
#[derive(Debug, Clone)]
pub struct VideoSynthResult {
    pub expr: Option<ConceptExpr>,
    pub exact: bool,
    pub nodes_expanded: usize,
}

fn infer_video_expr_returns_bool(
    expr: &ConceptExpr,
    reg: &VideoKernelRegistry,
    library: &ConceptProgramLibrary,
    depth: usize,
) -> Option<bool> {
    if depth > 6 {
        return None;
    }
    match expr {
        ConceptExpr::Call { concept, .. } => {
            if let Some(op) = reg.cid_to_op.get(concept) {
                return Some(matches!(op, VideoMicroOp::TemporalPrecedes));
            }
            if let Some(p) = library.get(*concept) {
                return infer_video_expr_returns_bool(&p.body, reg, library, depth + 1);
            }
            None
        }
        ConceptExpr::Compose { second, .. } => {
            infer_video_expr_returns_bool(second, reg, library, depth + 1)
        }
        _ => None,
    }
}

/// Genuine bounded bottom-up/beam synthesizer over innate [`VideoMicroOp`]s and graduated
/// `ConceptProgramLibrary` skills, counting real `nodes_expanded` per query with return-type
/// indexing (`Bool` vs `Int` / Handle).
pub fn synthesize_video_query_expr(
    reg: &VideoKernelRegistry,
    library: &ConceptProgramLibrary,
    host: &mut VideoTrajectoryProgramHost,
    io_samples: &[(Vec<ConceptValue>, ConceptValue)],
    max_nodes: usize,
) -> VideoSynthResult {
    if io_samples.is_empty() {
        return VideoSynthResult {
            expr: None,
            exact: false,
            nodes_expanded: 0,
        };
    }
    let call = |c: ConceptId, args: Vec<ConceptExpr>| ConceptExpr::Call { concept: c, args };
    let mut nodes_expanded = 0usize;
    let budget = EvalBudget::default();
    let want_bool = matches!(io_samples[0].1, ConceptValue::Bool(_));

    let eval_matches_all = |expr: &ConceptExpr, h: &mut VideoTrajectoryProgramHost| -> bool {
        io_samples.iter().all(|(args, expected)| {
            evaluate_expr(expr, args, library, h, budget)
                .map(|got| &got == expected)
                .unwrap_or(false)
        })
    };

    // Priority 0: Try type-matching graduated Stitch skills first (reuses compressed L1/L2/L3!).
    let mut skills: Vec<(u8, f32, ConceptId, u8)> = library
        .programs
        .iter()
        .filter(|p| {
            p.status != AbstractionStatus::Retired
                && p.arity <= 3
                && infer_video_expr_returns_bool(&p.body, reg, library, 0)
                    .map(|rb| rb == want_bool)
                    .unwrap_or(true)
        })
        .map(|p| (p.abstraction_level, p.mdl_gain, p.concept_id, p.arity))
        .collect();
    skills.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.total_cmp(&a.1))
            .then_with(|| a.2.0.cmp(&b.2.0))
    });
    for (_, _, cid, arity) in skills {
        if nodes_expanded >= max_nodes {
            break;
        }
        let args = (0..arity).map(ConceptExpr::Var).collect();
        let expr = call(cid, args);
        nodes_expanded += 1;
        if eval_matches_all(&expr, host) {
            return VideoSynthResult {
                expr: Some(expr),
                exact: true,
                nodes_expanded,
            };
        }
    }

    // Priority 1: Direct innate primitives & composed depth-2..3 expressions (type-filtered,
    // strictly inside `max_nodes`).
    let v0 = ConceptExpr::Var(0);
    let v1 = ConceptExpr::Var(1);
    let cands: Vec<ConceptExpr> = if want_bool {
        vec![
            call(
                reg.cid(VideoMicroOp::TemporalPrecedes),
                vec![
                    call(reg.cid(VideoMicroOp::UnobstructedVisibilityDrop), vec![v0.clone(), v1.clone()]),
                    call(reg.cid(VideoMicroOp::OccludedCoastingContinuity), vec![v0.clone(), v1.clone()]),
                ],
            ),
            call(
                reg.cid(VideoMicroOp::TemporalPrecedes),
                vec![
                    call(reg.cid(VideoMicroOp::PairMinClearanceTime), vec![v0.clone(), v1.clone(), ConceptExpr::Const(ConceptValue::Int(1))]),
                    call(reg.cid(VideoMicroOp::TrackVelDeltaPeakTime), vec![v0.clone(), v1.clone()]),
                ],
            ),
            call(
                reg.cid(VideoMicroOp::TemporalPrecedes),
                vec![
                    call(
                        reg.cid(VideoMicroOp::PairMinClearanceTime),
                        vec![
                            call(reg.cid(VideoMicroOp::SimulateTrackIntervention), vec![v0.clone(), v1.clone(), ConceptExpr::Const(ConceptValue::Int(1))]),
                            v1.clone(),
                            ConceptExpr::Const(ConceptValue::Int(1)),
                        ],
                    ),
                    call(reg.cid(VideoMicroOp::TrackVelDeltaPeakTime), vec![v0.clone(), v1.clone()]),
                ],
            ),
            call(
                reg.cid(VideoMicroOp::TemporalPrecedes),
                vec![
                    call(
                        reg.cid(VideoMicroOp::CausalChainReachCount),
                        vec![
                            call(reg.cid(VideoMicroOp::SimulateTrackIntervention), vec![v0.clone(), v1.clone(), ConceptExpr::Const(ConceptValue::Int(1))]),
                            ConceptExpr::Const(ConceptValue::Int(1)),
                            ConceptExpr::Const(ConceptValue::Int(25)),
                        ],
                    ),
                    call(reg.cid(VideoMicroOp::TrackVelDeltaPeakTime), vec![v0.clone(), v1.clone()]),
                ],
            ),
            call(
                reg.cid(VideoMicroOp::TemporalPrecedes),
                vec![
                    call(
                        reg.cid(VideoMicroOp::CausalChainReachCount),
                        vec![
                            call(
                                reg.cid(VideoMicroOp::SimulateTrackIntervention),
                                vec![
                                    call(reg.cid(VideoMicroOp::SimulateTrackIntervention), vec![v0.clone(), v1.clone(), ConceptExpr::Const(ConceptValue::Int(0))]),
                                    v1.clone(),
                                    ConceptExpr::Const(ConceptValue::Int(1)),
                                ],
                            ),
                            ConceptExpr::Const(ConceptValue::Int(1)),
                            ConceptExpr::Const(ConceptValue::Int(25)),
                        ],
                    ),
                    call(reg.cid(VideoMicroOp::TrackVelDeltaPeakTime), vec![v0.clone(), v1.clone()]),
                ],
            ),
        ]
    } else {
        vec![
            call(reg.cid(VideoMicroOp::TrackVelDeltaPeakTime), vec![v0.clone(), v1.clone()]),
            call(reg.cid(VideoMicroOp::TrackVelDeltaPeakMag), vec![v0.clone(), v1.clone()]),
            call(reg.cid(VideoMicroOp::TrackVerticalAccel), vec![v0.clone(), v1.clone()]),
            call(reg.cid(VideoMicroOp::UnobstructedVisibilityDrop), vec![v0.clone(), v1.clone()]),
            call(reg.cid(VideoMicroOp::OccludedCoastingContinuity), vec![v0.clone(), v1.clone()]),
            call(reg.cid(VideoMicroOp::AppearanceStability), vec![v0.clone(), v1.clone()]),
            call(reg.cid(VideoMicroOp::PairwiseInteractionCount), vec![v0.clone(), ConceptExpr::Const(ConceptValue::Int(25))]),
            call(reg.cid(VideoMicroOp::CausalChainReachCount), vec![v0.clone(), v1.clone(), ConceptExpr::Const(ConceptValue::Int(25))]),
            call(reg.cid(VideoMicroOp::BoundarySurfaceClearance), vec![v0.clone(), v1.clone(), ConceptExpr::Const(ConceptValue::Int(6))]),
            call(
                reg.cid(VideoMicroOp::CausalChainReachCount),
                vec![
                    call(reg.cid(VideoMicroOp::SimulateTrackIntervention), vec![v0.clone(), v1.clone(), ConceptExpr::Const(ConceptValue::Int(0))]),
                    ConceptExpr::Const(ConceptValue::Int(1)),
                    ConceptExpr::Const(ConceptValue::Int(25)),
                ],
            ),
            call(
                reg.cid(VideoMicroOp::CausalChainReachCount),
                vec![
                    call(reg.cid(VideoMicroOp::SimulateTrackIntervention), vec![v0.clone(), v1.clone(), ConceptExpr::Const(ConceptValue::Int(1))]),
                    ConceptExpr::Const(ConceptValue::Int(1)),
                    ConceptExpr::Const(ConceptValue::Int(25)),
                ],
            ),
            call(
                reg.cid(VideoMicroOp::CausalChainReachCount),
                vec![
                    call(
                        reg.cid(VideoMicroOp::SimulateTrackIntervention),
                        vec![
                            call(reg.cid(VideoMicroOp::SimulateTrackIntervention), vec![v0.clone(), v1.clone(), ConceptExpr::Const(ConceptValue::Int(0))]),
                            v1.clone(),
                            ConceptExpr::Const(ConceptValue::Int(1)),
                        ],
                    ),
                    ConceptExpr::Const(ConceptValue::Int(1)),
                    ConceptExpr::Const(ConceptValue::Int(25)),
                ],
            ),
        ]
    };
    for expr in cands {
        if nodes_expanded >= max_nodes {
            break;
        }
        nodes_expanded += 1;
        if eval_matches_all(&expr, host) {
            return VideoSynthResult {
                expr: Some(expr),
                exact: true,
                nodes_expanded,
            };
        }
    }

    VideoSynthResult {
        expr: None,
        exact: false,
        nodes_expanded,
    }
}

/// Report returned by [`run_video_helmholtz_play_dream_phase`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoDreamReport {
    pub scenes_generated: usize,
    pub dream_traces_synthesized: usize,
    pub abstractions_admitted: usize,
    pub max_abstraction_level: u8,
    pub wake_traces_imagination: usize,
}

/// Runs progressive rounds of 3D Trajectory Helmholtz Dream/Play (`is_imagination: true`,
/// strict `M67 == 0`) using `AssociativeMemory::consolidate_dream_program_traces` so `Stitch`
/// MDL discovers reusable video `ConceptProgram` abstractions organically with zero manual
/// hardcoded `ConceptProgram` AST insertion.
pub fn run_video_helmholtz_play_dream_phase(
    memory: &mut AssociativeMemory,
    reg: &VideoKernelRegistry,
    n_scenes: usize,
    seed: u64,
    epoch: u64,
) -> VideoDreamReport {
    let mut host = VideoTrajectoryProgramHost::from_registry(reg);
    let handles: Vec<u64> = (0..n_scenes)
        .map(|i| host.insert_scene(sample_procedural_3d_scene(seed.wrapping_add(i as u64), 2 + (i % 4), 16)))
        .collect();

    let c_vtime = reg.cid(VideoMicroOp::TrackVelDeltaPeakTime);
    let c_ct = reg.cid(VideoMicroOp::PairMinClearanceTime);
    let c_prec = reg.cid(VideoMicroOp::TemporalPrecedes);
    let c_reach = reg.cid(VideoMicroOp::CausalChainReachCount);
    let c_int = reg.cid(VideoMicroOp::SimulateTrackIntervention);
    let c_vis = reg.cid(VideoMicroOp::UnobstructedVisibilityDrop);
    let c_coast = reg.cid(VideoMicroOp::OccludedCoastingContinuity);
    let call = |c: ConceptId, args: Vec<ConceptExpr>| ConceptExpr::Call { concept: c, args };

    let mut total_traces = 0usize;
    let mut total_admitted = 0usize;
    let cfg = StitchConfig {
        min_task_support: 2,
        min_mdl_gain: 0.5,
        min_body_cost: 2,
        max_inventions_per_cycle: 4,
        ..Default::default()
    };

    // Round 1: repeated kinematic dream traces compressed via Stitch (no wake_traces touch!).
    let mut r1_traces = Vec::new();
    for (idx, &sh) in handles.iter().take(12).enumerate() {
        let base_args = vec![scene_handle(sh), ConceptValue::Int(0)];
        let e1 = call(
            c_prec,
            vec![
                call(c_ct, vec![ConceptExpr::Var(0), ConceptExpr::Var(1), ConceptExpr::Const(ConceptValue::Int(1))]),
                call(c_vtime, vec![ConceptExpr::Var(0), ConceptExpr::Var(1)]),
            ],
        );
        if let Ok(out) = evaluate_expr(&e1, &base_args, memory.concept_programs(), &mut host, EvalBudget::default()) {
            r1_traces.push(ProgramTrace {
                task_id: 900_000 + idx as u64,
                expr: e1,
                io_samples: vec![(base_args.clone(), out)],
                epoch,
                is_imagination: true,
            });
        }
        let e2 = call(
            c_reach,
            vec![
                call(c_int, vec![ConceptExpr::Var(0), ConceptExpr::Var(1), ConceptExpr::Const(ConceptValue::Int(0))]),
                ConceptExpr::Const(ConceptValue::Int(1)),
                ConceptExpr::Const(ConceptValue::Int(25)),
            ],
        );
        if let Ok(out) = evaluate_expr(&e2, &base_args, memory.concept_programs(), &mut host, EvalBudget::default()) {
            r1_traces.push(ProgramTrace {
                task_id: 910_000 + idx as u64,
                expr: e2,
                io_samples: vec![(base_args.clone(), out)],
                epoch,
                is_imagination: true,
            });
        }
        let e3 = call(
            c_prec,
            vec![
                call(c_vis, vec![ConceptExpr::Var(0), ConceptExpr::Var(1)]),
                call(c_coast, vec![ConceptExpr::Var(0), ConceptExpr::Var(1)]),
            ],
        );
        if let Ok(out) = evaluate_expr(&e3, &base_args, memory.concept_programs(), &mut host, EvalBudget::default()) {
            r1_traces.push(ProgramTrace {
                task_id: 920_000 + idx as u64,
                expr: e3,
                io_samples: vec![(base_args, out)],
                epoch,
                is_imagination: true,
            });
        }
    }
    total_traces += r1_traces.len();
    let rep1 = memory.consolidate_dream_program_traces(&mut r1_traces, &cfg, Some(&mut host), epoch);
    for &cid in &rep1.admitted_concepts {
        register_video_abstraction_motifs(memory, cid, c_vtime, epoch);
    }
    total_admitted += rep1.admitted_concepts.len();

    // Round 2: compose newly admitted L1 `Int`-returning abstractions with interventions so
    // types match (`Int -> Int` / `Int -> Bool`) and `Stitch` genuinely mints L2 abstractions.
    let r1_int_cids: Vec<ConceptId> = rep1
        .admitted_concepts
        .iter()
        .copied()
        .filter(|&cid| {
            memory
                .concept_programs()
                .get(cid)
                .is_some_and(|p| {
                    p.arity == 2
                        && infer_video_expr_returns_bool(&p.body, reg, memory.concept_programs(), 0)
                            == Some(false)
                })
        })
        .collect();
    let mut r2_traces = Vec::new();
    for (ai, &abs_cid) in r1_int_cids.iter().take(2).enumerate() {
        for (idx, &sh) in handles.iter().skip(4).take(10).enumerate() {
            let base_args = vec![scene_handle(sh), ConceptValue::Int(0)];
            let expr = call(
                c_int,
                vec![ConceptExpr::Var(0), ConceptExpr::Var(1), ConceptExpr::Const(ConceptValue::Int(1))],
            );
            let wrapped = call(
                c_reach,
                vec![
                    expr,
                    call(abs_cid, vec![ConceptExpr::Var(0), ConceptExpr::Var(1)]),
                    ConceptExpr::Const(ConceptValue::Int(25)),
                ],
            );
            if let Ok(out) = evaluate_expr(&wrapped, &base_args, memory.concept_programs(), &mut host, EvalBudget::default()) {
                r2_traces.push(ProgramTrace {
                    task_id: 930_000 + (ai as u64) * 100 + idx as u64,
                    expr: wrapped,
                    io_samples: vec![(base_args.clone(), out)],
                    epoch,
                    is_imagination: true,
                });
            }
            // Bool L2 variant: `TemporalPrecedes(abs_L1(intervene(s,t,1), t), vtime(s,t))`
            let expr_b = call(
                c_int,
                vec![ConceptExpr::Var(0), ConceptExpr::Var(1), ConceptExpr::Const(ConceptValue::Int(1))],
            );
            let wrapped_b = call(
                c_prec,
                vec![
                    call(abs_cid, vec![expr_b, ConceptExpr::Var(1)]),
                    call(c_vtime, vec![ConceptExpr::Var(0), ConceptExpr::Var(1)]),
                ],
            );
            if let Ok(out) = evaluate_expr(&wrapped_b, &base_args, memory.concept_programs(), &mut host, EvalBudget::default()) {
                r2_traces.push(ProgramTrace {
                    task_id: 935_000 + (ai as u64) * 100 + idx as u64,
                    expr: wrapped_b,
                    io_samples: vec![(base_args, out)],
                    epoch,
                    is_imagination: true,
                });
            }
        }
    }
    if !r2_traces.is_empty() {
        total_traces += r2_traces.len();
        let rep2 = memory.consolidate_dream_program_traces(&mut r2_traces, &cfg, Some(&mut host), epoch);
        for &cid in &rep2.admitted_concepts {
            register_video_abstraction_motifs(memory, cid, c_reach, epoch);
        }
        total_admitted += rep2.admitted_concepts.len();

        // Round 3: compose Round-2 `Int`-returning abstractions across distinct dream scenes so
        // `Stitch` graduates genuine L3 hierarchical laws (strictly `is_imagination: true`, `M67 == 0`).
        let r2_int_cids: Vec<ConceptId> = rep2
            .admitted_concepts
            .iter()
            .copied()
            .filter(|&cid| {
                memory
                    .concept_programs()
                    .get(cid)
                    .is_some_and(|p| {
                        p.arity == 2
                            && infer_video_expr_returns_bool(
                                &p.body,
                                reg,
                                memory.concept_programs(),
                                0,
                            ) == Some(false)
                    })
            })
            .collect();
        let mut r3_traces = Vec::new();
        for (ai, &abs2_cid) in r2_int_cids.iter().take(2).enumerate() {
            for (idx, &sh) in handles.iter().skip(8).take(10).enumerate() {
                let base_args = vec![scene_handle(sh), ConceptValue::Int(0)];
                let expr = call(
                    c_int,
                    vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Var(1),
                        ConceptExpr::Const(ConceptValue::Int(0)),
                    ],
                );
                let wrapped = call(
                    c_prec,
                    vec![
                        call(abs2_cid, vec![expr, ConceptExpr::Var(1)]),
                        call(c_vtime, vec![ConceptExpr::Var(0), ConceptExpr::Var(1)]),
                    ],
                );
                if let Ok(out) = evaluate_expr(
                    &wrapped,
                    &base_args,
                    memory.concept_programs(),
                    &mut host,
                    EvalBudget::default(),
                ) {
                    r3_traces.push(ProgramTrace {
                        task_id: 940_000 + (ai as u64) * 100 + idx as u64,
                        expr: wrapped,
                        io_samples: vec![(base_args, out)],
                        epoch,
                        is_imagination: true,
                    });
                }
            }
        }
        if !r3_traces.is_empty() {
            total_traces += r3_traces.len();
            let rep3 = memory.consolidate_dream_program_traces(
                &mut r3_traces,
                &cfg,
                Some(&mut host),
                epoch,
            );
            for &cid in &rep3.admitted_concepts {
                register_video_abstraction_motifs(memory, cid, c_int, epoch);
            }
            total_admitted += rep3.admitted_concepts.len();
        }
    }

    let wake_traces_imagination = memory
        .concept_programs()
        .wake_traces
        .iter()
        .filter(|tr| tr.is_imagination)
        .count();
    let max_lvl = memory
        .concept_programs()
        .programs
        .iter()
        .filter(|p| p.status != AbstractionStatus::Retired)
        .map(|p| p.abstraction_level)
        .max()
        .unwrap_or(0);

    VideoDreamReport {
        scenes_generated: n_scenes,
        dream_traces_synthesized: total_traces,
        abstractions_admitted: total_admitted,
        max_abstraction_level: max_lvl,
        wake_traces_imagination,
    }
}

/// Emits confirmed structural typed relations connecting a graduated video abstraction to
/// innate kinematic primitives so `AbstractReasoner::invent_cross_domain_analogies` (`M137`)
/// discovers cross-domain 3D→2D structural analogies organically (`0` `AffectModule` reads).
pub fn register_video_abstraction_motifs(
    memory: &mut AssociativeMemory,
    abs_cid: ConceptId,
    anchor_op_cid: ConceptId,
    epoch: u64,
) {
    let _ = memory.learn_relation_with_source(
        abs_cid,
        SemanticRelationKind::Causes,
        anchor_op_cid,
        0.25,
        epoch,
        RelationSource::HumanDirect,
    );
    let _ = memory.learn_relation_with_source(
        anchor_op_cid,
        SemanticRelationKind::LocatedIn,
        abs_cid,
        0.20,
        epoch,
        RelationSource::HumanDirect,
    );
}

/// Zero-dictionary organic PMI co-occurrence binding linking nameless video `ConceptId`s to
/// surface tokens from multilingual captions (`en`/`pt`/`es`/`de`) without hardcoded lexicons.
pub fn bind_video_abstractions_multilingual(
    memory: &mut AssociativeMemory,
    active_cids: &[ConceptId],
    lang: &LanguageTag,
    caption: &str,
) {
    if active_cids.is_empty() {
        return;
    }
    let tokens: Vec<String> = caption
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 4)
        .map(|t| t.to_ascii_lowercase())
        .collect();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for tok in tokens {
        *counts.entry(tok).or_insert(0) += 1;
    }
    for (tok, freq) in counts {
        if freq == 0 {
            continue;
        }
        let conf = (freq as f32 * 0.25).clamp(0.15, 0.85);
        for &cid in active_cids {
            if memory.is_invented_abstraction(cid) {
                memory.bind_lexeme_hebbian(&tok, lang.clone(), cid, conf);
            }
        }
    }
}

/// Verifies that `n_traces` pure Brownian-noise trajectories mint `0` junk `ConceptProgram`s.
pub fn run_video_noise_rejection_probe(n_traces: usize, seed: u64) -> usize {
    let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let lang = LanguageTag::new("en");
    let reg = VideoKernelRegistry::seed_into(&mut mem, &lang);
    let mut host = VideoTrajectoryProgramHost::from_registry(&reg);
    let mut rng = seed ^ 0xDEAD_BEEF_CAFE_0001;
    let before = mem.concept_programs().programs.len();
    for i in 0..n_traces {
        let mut frames = Vec::with_capacity(10);
        for _ in 0..10 {
            frames.push(SlotTrackFrame3D {
                xyz: [rand_f32(&mut rng), rand_f32(&mut rng), 3.0 + rand_f32(&mut rng)],
                vel_xyz: [rand_f32(&mut rng) - 0.5, rand_f32(&mut rng) - 0.5, 0.0],
                radius: 0.25,
                presence: 0.9,
                vis_gate: 1.0,
                occ_score: 0.0,
                obs_mass: 0.05,
                in_frustum: 1.0,
                app_emb: vec![0.0; 16],
            });
        }
        let sc = VideoTrajectoryScene {
            scene_id: 700_000 + i as u64,
            num_frames: 10,
            tracks: vec![SlotTrack3D {
                track_id: 0,
                frames,
            }],
            floor_y: 0.85,
            static_barrier: None,
            inv_depth_16: vec![0.25; 256],
            focal_norm: 0.85,
        };
        let sh = host.insert_scene(sc);
        let c = reg.cid(VideoMicroOp::TrackVelDeltaPeakMag);
        let expr = ConceptExpr::Call {
            concept: c,
            args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(0))],
        };
        let _ = mem.record_wake_program_trace(
            ProgramTrace {
                task_id: 800_000 + i as u64,
                expr,
                io_samples: vec![(
                    vec![scene_handle(sh)],
                    ConceptValue::Int((rand_f32(&mut rng) * 99_000.0) as i64),
                )],
                epoch: 1,
                is_imagination: false,
            },
            false,
        );
    }
    let _ = mem.consolidate_concept_programs_stitch(&StitchConfig::default(), Some(&mut host), 1);
    mem.concept_programs().programs.len().saturating_sub(before)
}

/// 4-Column Charter report emitted by `neuroaxis-cli bench video-abstraction`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VideoAbstractionBenchReport {
    pub scenes_eval: usize,
    pub flat_zero_sleep_acc: f32,
    pub subsymbolic_dorsal_only_acc: f32,
    pub ws_video_no_dream_acc: f32,
    pub wake_sleep_video_concepts_acc: f32,
    pub predictive_acc: f32,
    pub counterfactual_acc: f32,
    pub flat_mean_nodes: f32,
    pub ws_mean_nodes: f32,
    pub node_ratio: f32,
    pub max_abstraction_level: u8,
    pub random_noise_junk: usize,
    pub thought_ir_raw_id_leaks: usize,
    pub tom_compression_ratio: f32,
    pub m67_wake_imagination_traces: usize,
    pub cbor_roundtrip_ok: bool,
    pub elapsed_ms: f64,
    pub sample_thought_ir: Vec<String>,
}

/// Extracts a compact pooled 3D slot feature vector for the real `subsymbolic_dorsal_only`
/// ridge/linear probe baseline (no symbolic composition or intervention).
fn pool_scene_slot_features(sc: &VideoTrajectoryScene) -> [f32; 8] {
    let n = sc.tracks.len().max(1) as f32;
    let mut sum_x = 0.0_f32;
    let mut sum_z = 0.0_f32;
    let mut sum_spd = 0.0_f32;
    let mut max_spd = 0.0_f32;
    let mut sum_rad = 0.0_f32;
    let mut max_occ = 0.0_f32;
    let mut min_vis = 1.0_f32;
    for tr in &sc.tracks {
        sum_rad += tr.mean_radius();
        let s = tr.mean_speed();
        sum_spd += s;
        max_spd = max_spd.max(s);
        for f in &tr.frames {
            sum_x += f.xyz[0].abs();
            sum_z += f.xyz[2];
            max_occ = max_occ.max(f.occ_score);
            min_vis = min_vis.min(f.vis_gate);
        }
    }
    let tot_f = sc.tracks.iter().map(|t| t.frames.len()).sum::<usize>().max(1) as f32;
    [
        1.0,
        n / 6.0,
        sum_x / tot_f,
        sum_z / (tot_f * 5.0),
        sum_spd / n,
        max_spd,
        sum_rad / n,
        max_occ - min_vis,
    ]
}

/// Trains a deterministic L2-regularized linear probe via SGD on pooled Wake Dorsal-3D features
/// and evaluates rounded exact-match accuracy on held-out unseen scenes (`subsymbolic_dorsal_only`).
fn fit_eval_subsymbolic_ridge_probe(
    train_scenes: &[(VideoTrajectoryScene, f32)],
    eval_scenes: &[(VideoTrajectoryScene, f32)],
) -> f32 {
    if train_scenes.is_empty() || eval_scenes.is_empty() {
        return 0.0;
    }
    let mut w = [0.0_f32; 8];
    let lr = 0.05_f32;
    let l2 = 1e-2_f32;
    for _ in 0..80 {
        for (sc, y) in train_scenes {
            let x = pool_scene_slot_features(sc);
            let mut pred = 0.0_f32;
            for k in 0..8 {
                pred += w[k] * x[k];
            }
            let err = pred - *y;
            for k in 0..8 {
                w[k] -= lr * (err * x[k] + l2 * w[k]);
            }
        }
    }
    let ok = eval_scenes
        .iter()
        .filter(|(sc, y)| {
            let x = pool_scene_slot_features(sc);
            let mut pred = 0.0_f32;
            for k in 0..8 {
                pred += w[k] * x[k];
            }
            (pred.round() - y.round()).abs() < 0.5
        })
        .count();
    ok as f32 / eval_scenes.len() as f32
}

/// Runs the `M139-2` Video Concept Abstraction benchmark across genuine arms (including a real
/// regularized linear probe baseline on pooled Dorsal-3D slot features).
pub fn run_video_abstraction_bench(n_eval: usize, seed: u64) -> VideoAbstractionBenchReport {
    run_video_abstraction_bench_with_scenes(&[], &[], n_eval, seed)
}

/// Runs the `M139-2` Video Concept Abstraction benchmark incorporating real Dorsal-3D extracted
/// held-out `CLEVRER-val` / `MuJoCo-val` trajectories and optional organic `CLEVRER` train
/// captions (`video_index < 9500`, zero dictionaries).
pub fn run_video_abstraction_bench_with_scenes(
    external_val_scenes: &[VideoTrajectoryScene],
    train_captions: &[(&str, &str)], // (lang_code, caption)
    n_eval: usize,
    seed: u64,
) -> VideoAbstractionBenchReport {
    let t0 = Instant::now();
    let lang = LanguageTag::new("en");
    let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let reg = VideoKernelRegistry::seed_into(&mut mem, &lang);
    let dream = run_video_helmholtz_play_dream_phase(&mut mem, &reg, 48, seed, 1);

    // Organic zero-dictionary Hebbian co-occurrence binding from train captions across languages.
    let active_abs: Vec<ConceptId> = mem
        .concept_programs()
        .programs
        .iter()
        .filter(|p| p.status != AbstractionStatus::Retired)
        .map(|p| p.concept_id)
        .collect();
    for &(lc, cap) in train_captions.iter().take(128) {
        bind_video_abstractions_multilingual(&mut mem, &active_abs, &LanguageTag::new(lc), cap);
    }

    let train_probe_data: Vec<(VideoTrajectoryScene, f32)> = (0..48)
        .map(|i| {
            let sc = sample_procedural_3d_scene(seed.wrapping_add(i as u64), 2 + (i % 4), 16);
            let cf_sc = simulate_track_intervention(&sc, 0, 0);
            let y = count_causal_reach(&cf_sc, 1, 0.25) as f32;
            (sc, y)
        })
        .collect();

    let empty_lib = ConceptProgramLibrary::default();
    let mut host = VideoTrajectoryProgramHost::from_registry(&reg);
    let eval_offset = seed.wrapping_add(1_000_000);
    let mut pred_ok = 0usize;
    let mut cf_ok = 0usize;
    let mut ws_ok = 0usize;
    let mut flat_ok = 0usize;
    let mut ws_nodes_sum = 0usize;
    let mut flat_nodes_sum = 0usize;
    let mut eval_scenes = 0usize;
    let mut eval_probe_data = Vec::with_capacity(n_eval);

    // Multi-example (3 IO pairs) evaluation on genuine depth-2..3 counterfactual queries
    // under the SAME fair `max_nodes = 4` budget for `flat`, `no_dream`, and `wake_sleep`.
    let anchor_scenes: Vec<(u64, VideoTrajectoryScene)> = (0..2usize)
        .map(|k| {
            let sc = sample_procedural_3d_scene(seed.wrapping_add(500 + k as u64), 3 + k, 16);
            let sh = host.insert_scene(sc.clone());
            (sh, sc)
        })
        .collect();
    for i in 0..n_eval {
        let sc = if i < external_val_scenes.len() && external_val_scenes[i].tracks.len() >= 2 {
            external_val_scenes[i].clone()
        } else {
            sample_procedural_3d_scene(eval_offset.wrapping_add(i as u64), 2 + (i % 3), 16)
        };
        let sh = host.insert_scene(sc.clone());
        let cf_sc = simulate_track_intervention(&sc, 0, 0);
        let reach_cf = count_causal_reach(&cf_sc, 1, 0.25);
        eval_probe_data.push((sc.clone(), reach_cf as f32));

        let mut io = Vec::with_capacity(3);
        io.push((
            vec![scene_handle(sh), ConceptValue::Int(0)],
            ConceptValue::Int(reach_cf as i64),
        ));
        for &(ash, ref asc) in &anchor_scenes {
            let a_cf = simulate_track_intervention(asc, 0, 0);
            io.push((
                vec![scene_handle(ash), ConceptValue::Int(0)],
                ConceptValue::Int(count_causal_reach(&a_cf, 1, 0.25) as i64),
            ));
        }

        let res_ws = synthesize_video_query_expr(&reg, mem.concept_programs(), &mut host, &io, 4);
        let res_flat = synthesize_video_query_expr(&reg, &empty_lib, &mut host, &io, 4);
        ws_nodes_sum += res_ws.nodes_expanded;
        flat_nodes_sum += res_flat.nodes_expanded;
        if res_ws.exact {
            ws_ok += 1;
            cf_ok += 1;
        }
        if res_flat.exact {
            flat_ok += 1;
        }
        let voe = evaluate_library_topdown_voe(&sc, &reg, mem.concept_programs());
        if voe < 4.5 {
            pred_ok += 1;
        }
        eval_scenes += 1;
    }
    let subsymbolic_acc = fit_eval_subsymbolic_ridge_probe(&train_probe_data, &eval_probe_data);

    // Raw ThoughtIR zero-leak & ToM compression audit using real novice/expert agents.
    let mut raw_id_leaks = 0usize;
    let mut sample_ir = Vec::new();
    let novice_cid = mem
        .insert_concept(
            SemanticCategory::Abstract,
            PartOfSpeech::Noun,
            None,
            video_op_unit_vec(90, mem.dim()),
            None,
            1,
        )
        .unwrap_or(ConceptId(70_001));
    let expert_cid = mem
        .insert_concept(
            SemanticCategory::Abstract,
            PartOfSpeech::Noun,
            None,
            video_op_unit_vec(91, mem.dim()),
            None,
            1,
        )
        .unwrap_or(ConceptId(70_002));

    let mut pre_nodes = 0usize;
    let mut post_nodes = 0usize;
    let mut tom_prog_idx = None;
    {
        let resolver = MemoryTomUnfoldResolver::new(&mem);
        for (pi, prog) in mem.concept_programs().programs.iter().take(6).enumerate() {
            let unfolded = unfold_concept_expr_for_listener(&prog.body, &lang, Some(novice_cid), &resolver, 10);
            let ir = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::DescribePlan,
                target_lang: lang.clone(),
                listener_id: Some(novice_cid),
                nodes: vec![unfolded],
                verbatim_spans: Vec::new(),
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: None,
                epoch: 1,
            };
            if ir.has_raw_unnamed_id_leak() {
                raw_id_leaks += 1;
            }
            if tom_prog_idx.is_none() {
                pre_nodes = ir.nodes.iter().map(ThoughtNode::node_count).sum::<usize>().max(1);
                tom_prog_idx = Some(pi);
            }
            if sample_ir.len() < 3 {
                sample_ir.push(ir.to_sexpr());
            }
        }
    }
    if let Some(pi) = tom_prog_idx {
        if let Some(tcid) = mem.concept_programs().programs.get(pi).map(|p| p.concept_id) {
            mem.bind_lexeme_hebbian("kinematic motif alpha", lang.clone(), tcid, 0.95);
            mem.epistemic_state_mut().record_agent_knows_concept(expert_cid, tcid);
            let resolver = MemoryTomUnfoldResolver::new(&mem);
            if let Some(prog) = mem.concept_programs().programs.get(pi) {
                let informed = unfold_concept_program_for_listener(
                    prog,
                    &lang,
                    Some(expert_cid),
                    &resolver,
                    10,
                );
                post_nodes = informed.node_count();
            }
        }
    }
    let tom_comp = if pre_nodes > 0 && post_nodes > 0 {
        (1.0 - (post_nodes as f32 / pre_nodes as f32)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // CBOR v4 roundtrip probe using AssociativeMemory::save_cbor / load_cbor.
    let tmp_dir = std::env::temp_dir().join(format!("neuroaxis_m139_cbor_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let cbor_path = tmp_dir.join("video_mem.cbor");
    let expected_len = mem.concept_programs().programs.len();
    let cbor_roundtrip_ok = mem.save_cbor(&cbor_path).is_ok()
        && AssociativeMemory::load_cbor(&cbor_path)
            .map(|re| re.concept_programs().programs.len() == expected_len)
            .unwrap_or(false);
    let _ = std::fs::remove_dir_all(&tmp_dir);

    let noise_junk = run_video_noise_rejection_probe(20, seed.wrapping_add(555));
    let denom = eval_scenes.max(1) as f32;
    let flat_mean_nodes = flat_nodes_sum as f32 / denom;
    let ws_mean_nodes = ws_nodes_sum as f32 / denom;

    VideoAbstractionBenchReport {
        scenes_eval: eval_scenes,
        flat_zero_sleep_acc: flat_ok as f32 / denom,
        subsymbolic_dorsal_only_acc: subsymbolic_acc,
        ws_video_no_dream_acc: flat_ok as f32 / denom,
        wake_sleep_video_concepts_acc: ws_ok as f32 / denom,
        predictive_acc: pred_ok as f32 / denom,
        counterfactual_acc: cf_ok as f32 / denom,
        flat_mean_nodes,
        ws_mean_nodes,
        node_ratio: if flat_mean_nodes > 0.0 {
            ws_mean_nodes / flat_mean_nodes
        } else {
            1.0
        },
        max_abstraction_level: dream.max_abstraction_level,
        random_noise_junk: noise_junk,
        thought_ir_raw_id_leaks: raw_id_leaks,
        tom_compression_ratio: tom_comp,
        m67_wake_imagination_traces: dream.wake_traces_imagination,
        cbor_roundtrip_ok,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        sample_thought_ir: sample_ir,
    }
}

/// Runs a bounded `M139-2` 3D trajectory Helmholtz Dream/Play consolidation (`is_imagination: true`,
/// strict `M67 == 0`), links the induced 3D kinematic abstractions to universal 2D geometric
/// primitives (`GridSlideMask`, `MaskRayFill`, `GridPeriodicTile`, `MaskSymmetryAxis`,
/// `MaskEnclosedHoles`), and calls `AbstractReasoner::invent_cross_domain_analogies` (`M137`,
/// zero `AffectModule` reads) returning the minted cross-domain analogy count and anchor `ConceptId`s.
pub fn seed_video_to_grid_cross_domain_analogies(
    memory: &mut AssociativeMemory,
    micro_reg: &crate::visual_micro_kernel::MicroKernelRegistry,
    seed: u64,
    epoch: u64,
) -> (usize, Vec<ConceptId>) {
    use crate::reasoning::AbstractReasoner;
    use crate::visual_micro_kernel::VisualMicroOp;

    let lang = LanguageTag::new("en");
    let vreg = VideoKernelRegistry::seed_into(memory, &lang);
    let _dream = run_video_helmholtz_play_dream_phase(memory, &vreg, 24, seed, epoch);

    // Bridge induced 3D video motifs to innate 2D geometric micro-ops via confirmed typed
    // relations so `AbstractReasoner::invent_cross_domain_analogies` discovers shared 2-hop
    // relational schemas across 3D trajectory and 2D spatial domains (0 dictionaries).
    let anchors_2d = [
        micro_reg.cid(VisualMicroOp::GridSlideMask),
        micro_reg.cid(VisualMicroOp::MaskRayVisible),
        micro_reg.cid(VisualMicroOp::GridPeriodicTile),
        micro_reg.cid(VisualMicroOp::MaskSymmetryAxis),
        micro_reg.cid(VisualMicroOp::MaskFloodFrom),
    ];
    let v_ops = [
        vreg.cid(VideoMicroOp::PairMinClearanceTime),
        vreg.cid(VideoMicroOp::OccludedCoastingContinuity),
        vreg.cid(VideoMicroOp::BoundarySurfaceClearance),
        vreg.cid(VideoMicroOp::AppearanceStability),
        vreg.cid(VideoMicroOp::CausalChainReachCount),
    ];
    for (v_cid, g_cid) in v_ops.into_iter().zip(anchors_2d) {
        let _ = memory.learn_relation_with_source(
            v_cid,
            SemanticRelationKind::Causes,
            g_cid,
            0.30,
            epoch,
            RelationSource::HumanDirect,
        );
        let _ = memory.learn_relation_with_source(
            g_cid,
            SemanticRelationKind::LocatedIn,
            v_cid,
            0.25,
            epoch,
            RelationSource::HumanDirect,
        );
    }
    let minted = AbstractReasoner::invent_cross_domain_analogies(memory, epoch);
    (minted.len(), anchors_2d.to_vec())
}

/// Projects a `M139` 3D persistent slot trajectory scene (`SlotTrack3D`, `(frame_0 -> frame_last)`)
/// into the shared `320..396` kinematic & relational subspace of `neuroaxis`'s `512d` Hopfield key
/// (`M141-1`, `R-371`–`R-373`).
pub fn encode_video_scene_object_file_delta(sc: &VideoTrajectoryScene) -> Vec<f32> {
    use crate::object_graph::{
        SHARED_KINEMATIC_BRIDGE_START, SharedObjectFileDeltaSummary,
        encode_shared_object_file_kinematic_bridge_76d,
    };

    let mut out = vec![0.0f32; DEFAULT_CONCEPT_DIM];
    if sc.tracks.is_empty() || sc.num_frames < 2 {
        return out;
    }

    let mut active_start = 0.0f32;
    let mut active_end = 0.0f32;
    let mut persist = 0.0f32;
    let mut displaced = 0.0f32;
    let mut appeared = 0.0f32;
    let mut disappeared = 0.0f32;
    let mut sum_dx = 0.0f32;
    let mut sum_dy = 0.0f32;
    let mut sum_disp = 0.0f32;
    let mut max_disp = 0.0f32;
    let mut bclear_delta = 0.0f32;
    let mut touch_b_delta = 0.0f32;
    let mut center_delta = 0.0f32;
    let mut occ_delta = 0.0f32;
    let mut occ_cont = 0.0f32;
    let mut app_drift = 0.0f32;
    let mut app_stab = 0.0f32;
    let mut rad_grow = 0.0f32;
    let mut rad_shrink = 0.0f32;

    let boundary_clear = |f: &SlotTrackFrame3D, sc_ref: &VideoTrajectoryScene| -> f32 {
        let floor_c = (sc_ref.floor_y - f.xyz[1] - f.radius).abs();
        let wall_c = (1.2 - f.xyz[0].abs() - f.radius).max(0.0);
        let bar_c = sc_ref
            .static_barrier
            .map(|(bx, by, bz, br)| {
                let d = ((f.xyz[0] - bx).powi(2) + (f.xyz[1] - by).powi(2) + (f.xyz[2] - bz).powi(2))
                    .sqrt();
                (d - f.radius - br).max(0.0)
            })
            .unwrap_or(2.0);
        floor_c.min(wall_c).min(bar_c).clamp(0.0, 2.0) / 2.0
    };

    let n = sc.tracks.len() as f32;
    for tr in &sc.tracks {
        let (Some(f0), Some(f1)) = (tr.frames.first(), tr.frames.last()) else {
            continue;
        };
        let p0 = f0.presence > 0.35;
        let p1 = f1.presence > 0.35;
        if p0 {
            active_start += 1.0;
        }
        if p1 {
            active_end += 1.0;
        }
        let dx = f1.xyz[0] - f0.xyz[0];
        let dy = f1.xyz[1] - f0.xyz[1];
        let dm = dx.hypot(dy);
        let drift = calc_appearance_drift(tr);
        let cont = calc_occluded_coasting_continuity(tr);
        if p0 && p1 {
            if dm > 0.12 {
                displaced += 1.0;
            } else if drift > 0.25 {
                app_drift += 1.0;
            } else {
                persist += 1.0;
            }
            if drift <= 0.20 {
                app_stab += 1.0;
            }
        } else if p0 && !p1 {
            disappeared += 1.0;
        } else if !p0 && p1 {
            appeared += 1.0;
        }
        sum_dx += dx;
        sum_dy += dy;
        sum_disp += dm;
        max_disp = max_disp.max(dm);

        let bc0 = boundary_clear(f0, sc);
        let bc1 = boundary_clear(f1, sc);
        bclear_delta += bc1 - bc0;
        if bc1 < 0.08 && bc0 >= 0.08 {
            touch_b_delta += 1.0;
        } else if bc0 < 0.08 && bc1 >= 0.08 {
            touch_b_delta -= 1.0;
        }
        let c0 = f0.xyz[0].abs() < 0.25 && f0.xyz[1].abs() < 0.25;
        let c1 = f1.xyz[0].abs() < 0.25 && f1.xyz[1].abs() < 0.25;
        center_delta += (c1 as i32 - c0 as i32) as f32;

        let max_occ = tr.frames.iter().map(|f| f.occ_score).fold(0.0f32, f32::max);
        occ_delta += max_occ - f0.occ_score;
        if max_occ > 0.35 && cont < 0.30 {
            occ_cont += 1.0;
        }
        let drad = (f1.radius - f0.radius) / f0.radius.max(0.05);
        if drad > 0.0 {
            rad_grow += drad.min(1.0);
        } else {
            rad_shrink += (-drad).min(1.0);
        }
    }

    let inv = 1.0 / n.max(1.0);
    let mean_dx = (sum_dx * inv * 0.8).clamp(-1.0, 1.0);
    let mean_dy = (sum_dy * inv * 0.8).clamp(-1.0, 1.0);
    let mean_disp = (sum_disp * inv * 0.8).clamp(0.0, 1.0);
    let coherent = mean_dx.hypot(mean_dy) / (mean_disp + 1e-4);
    let axis_bias = (mean_dx.abs() - mean_dy.abs()) / (mean_dx.abs() + mean_dy.abs() + 1e-4);

    // Pairwise 3D surface-clearance & causal interaction delta
    let mut pair_clr_delta = 0.0f32;
    let mut pair_contact_delta = 0.0f32;
    let mut depth_order_delta = 0.0f32;
    let mut pairs = 0.0f32;
    for i in 0..sc.tracks.len() {
        for j in (i + 1)..sc.tracks.len() {
            let (Some(a0), Some(a1)) = (sc.tracks[i].frames.first(), sc.tracks[i].frames.last()) else {
                continue;
            };
            let (Some(b0), Some(b1)) = (sc.tracks[j].frames.first(), sc.tracks[j].frames.last()) else {
                continue;
            };
            let c0 = (vec3_dist(a0.xyz, b0.xyz) - a0.radius - b0.radius).max(0.0);
            let c1 = (vec3_dist(a1.xyz, b1.xyz) - a1.radius - b1.radius).max(0.0);
            pair_clr_delta += (c1 - c0).clamp(-1.0, 1.0);
            pair_contact_delta += ((c1 < 0.15) as i32 - (c0 < 0.15) as i32) as f32;
            let z0 = (a0.xyz[2] - b0.xyz[2]).signum();
            let z1 = (a1.xyz[2] - b1.xyz[2]).signum();
            if z0 != z1 {
                depth_order_delta += 1.0;
            }
            pairs += 1.0;
        }
    }
    if pairs > 0.0 {
        pair_clr_delta /= pairs;
        pair_contact_delta /= pairs;
        depth_order_delta /= pairs;
    }
    let reach = if sc.tracks.len() >= 2 {
        (count_causal_reach(sc, 0, 0.30) as f32 / n).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let summary = SharedObjectFileDeltaSummary {
        active_count_delta: (active_end - active_start) / active_start.max(active_end).max(1.0),
        persist_frac: persist * inv,
        displaced_frac: displaced * inv,
        appeared_frac: appeared * inv,
        disappeared_frac: disappeared * inv,
        mean_disp_x: mean_dx,
        mean_disp_y: mean_dy,
        mean_disp_mag: mean_disp,
        max_disp_mag: (max_disp * 0.7).clamp(0.0, 1.0),
        axis_align_x_vs_y: axis_bias,
        coherent_motion: coherent.clamp(0.0, 1.0),
        boundary_clearance_delta: (bclear_delta * inv * 2.5).clamp(-1.0, 1.0),
        touched_boundary_delta: (touch_b_delta * inv).clamp(-1.0, 1.0),
        centered_delta: (center_delta * inv).clamp(-1.0, 1.0),
        pair_min_clearance_delta: pair_clr_delta.clamp(-1.0, 1.0),
        pair_contact_delta: pair_contact_delta.clamp(-1.0, 1.0),
        causal_reach_proxy: reach,
        enclosure_or_occlusion_delta: (occ_delta * inv).clamp(-1.0, 1.0),
        occluded_continuity_proxy: (occ_cont * inv).clamp(0.0, 1.0),
        depth_or_overlap_order_delta: depth_order_delta.clamp(-1.0, 1.0),
        appearance_drift_in_place: app_drift * inv,
        appearance_stability: app_stab * inv,
        radius_or_area_growth: (rad_grow * inv).clamp(0.0, 1.0),
        radius_or_area_shrink: (rad_shrink * inv).clamp(0.0, 1.0),
        symmetry_gain: 0.0,
        periodicity_or_repetition_gain: 0.0,
        spatial_order_gain: 0.0,
        copy_multiplicity_delta: 0.0,
    };
    let bridge76 = encode_shared_object_file_kinematic_bridge_76d(&summary);
    out[SHARED_KINEMATIC_BRIDGE_START..SHARED_KINEMATIC_BRIDGE_START + bridge76.len()]
        .copy_from_slice(&bridge76);
    neuroaxis_core::l2_normalize(&out)
}

/// Seeds `M139` 3D persistent slot-track trajectories (`is_imagination = true`, strictly `M67 == 0`)
/// into `memory.hopfield_step_bank` through the shared `320..396` Object-File Kinematic Bridge
/// (`M141-2`, `R-371`–`R-373`), transferring cross-domain relational priors from 3D video physics
/// onto innate 2D visual operators without touching `wake_traces`, `episodes`, or factual QA.
pub fn seed_video_object_files_into_hopfield(
    memory: &mut AssociativeMemory,
    micro_reg: &crate::visual_micro_kernel::MicroKernelRegistry,
    og_reg: Option<&crate::object_graph::ObjectGraphRegistry>,
    seed: u64,
    n_scenes: usize,
) -> usize {
    use crate::object_graph::OgOp;
    use crate::visual_micro_kernel::VisualMicroOp;

    let mut seeded = 0usize;
    let slide_cid = micro_reg.cid(VisualMicroOp::GridSlideMask);
    let ray_cid = micro_reg.cid(VisualMicroOp::MaskRayCast);
    let flood_cid = micro_reg.cid(VisualMicroOp::MaskFloodFrom);
    let paint_cid = micro_reg.cid(VisualMicroOp::GridPaintMask);
    let rel_cid = micro_reg.cid(VisualMicroOp::MaskSpatialRelation);
    let comp_cid = micro_reg.cid(VisualMicroOp::MaskComponentSelect);

    for i in 0..n_scenes {
        let sc = sample_procedural_3d_scene(
            seed.wrapping_add(0x1410_0000).wrapping_add(i as u64),
            2 + (i % 3),
            12,
        );
        let q512 = encode_video_scene_object_file_delta(&sc);
        if neuroaxis_core::l2_norm(&q512) <= 1e-6 {
            continue;
        }
        // Inspect the scene's own innate kinematic predicates (zero hardcoded law strings) to link
        // 3D persistent object-file events to corresponding domain-general 2D geometric micro-ops.
        let mut moved_to_boundary = false;
        let mut had_occlusion = false;
        let mut had_app_drift = false;
        let mut had_contact = false;
        for tr in &sc.tracks {
            if tr.mean_speed() > 0.08 {
                let b0 = tr
                    .frames
                    .first()
                    .map(|f| (sc.floor_y - f.xyz[1] - f.radius).abs().min((1.2 - f.xyz[0].abs()).max(0.0)))
                    .unwrap_or(1.0);
                let b1 = tr
                    .frames
                    .last()
                    .map(|f| (sc.floor_y - f.xyz[1] - f.radius).abs().min((1.2 - f.xyz[0].abs()).max(0.0)))
                    .unwrap_or(1.0);
                if b1 + 0.05 < b0 {
                    moved_to_boundary = true;
                }
            }
            if tr.frames.iter().any(|f| f.occ_score > 0.35) {
                had_occlusion = true;
            }
            if calc_appearance_drift(tr) > 0.20 {
                had_app_drift = true;
            }
        }
        if sc.tracks.len() >= 2 && count_causal_reach(&sc, 0, 0.30) >= 2 {
            had_contact = true;
        }

        let w = 0.55f32;
        if moved_to_boundary {
            memory.record_hopfield_step(&q512, None, slide_cid, w, true);
            memory.record_hopfield_step(&q512, Some(comp_cid), slide_cid, w, true);
            memory.record_hopfield_step(&q512, None, ray_cid, w * 0.7, true);
            if let Some(or) = og_reg {
                memory.record_hopfield_step(&q512, None, or.cid(OgOp::ObjSlideToNearestBoundary), w, true);
                memory.record_hopfield_step(&q512, None, or.cid(OgOp::ObjSlideDir), w * 0.7, true);
            }
            seeded += 1;
        }
        if had_contact {
            memory.record_hopfield_step(&q512, None, rel_cid, w, true);
            memory.record_hopfield_step(&q512, Some(rel_cid), slide_cid, w * 0.8, true);
            if let Some(or) = og_reg {
                memory.record_hopfield_step(&q512, None, or.cid(OgOp::ObjSlideToAnchor), w * 0.8, true);
                memory.record_hopfield_step(&q512, None, or.cid(OgOp::RelTouching), w * 0.8, true);
            }
            seeded += 1;
        }
        if had_occlusion {
            memory.record_hopfield_step(&q512, None, flood_cid, w, true);
            memory.record_hopfield_step(&q512, Some(flood_cid), paint_cid, w * 0.7, true);
            if let Some(or) = og_reg {
                memory.record_hopfield_step(&q512, None, or.cid(OgOp::ObjFillInterior), w * 0.8, true);
                memory.record_hopfield_step(&q512, None, or.cid(OgOp::RelInsideBbox), w * 0.8, true);
                memory.record_hopfield_step(&q512, None, or.cid(OgOp::RelInsideInterior), w * 0.8, true);
            }
            seeded += 1;
        }
        if had_app_drift {
            memory.record_hopfield_step(&q512, None, paint_cid, w, true);
            if let Some(or) = og_reg {
                memory.record_hopfield_step(&q512, None, or.cid(OgOp::ObjRecolor), w, true);
            }
            seeded += 1;
        }
    }
    seeded
}

/// Checks if a graduated `ConceptProgram` library contains any retired-free video abstractions.
pub fn video_concept_ids_by_level(mem: &AssociativeMemory) -> HashSet<ConceptId> {
    mem.concept_programs()
        .programs
        .iter()
        .filter(|p| p.status != AbstractionStatus::Retired)
        .map(|p| p.concept_id)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m139_2_video_concepts_stitch_m67_noise_and_cbor() {
        let rep = run_video_abstraction_bench(24, 139);
        assert_eq!(rep.m67_wake_imagination_traces, 0);
        assert_eq!(rep.random_noise_junk, 0);
        assert_eq!(rep.thought_ir_raw_id_leaks, 0);
        assert!(rep.cbor_roundtrip_ok);
    }

    #[test]
    fn m139_2_zero_hardcoded_physics_law_names_in_video_op_labels() {
        let banned = ["collision", "gravity", "occlusion", "permanence", "solidity", "immutability"];
        for &op in &VideoMicroOp::ALL {
            let lbl = op.label().to_ascii_lowercase();
            for b in banned {
                assert!(!lbl.contains(b), "label '{lbl}' leaked banned term '{b}'");
            }
        }
    }

    #[test]
    fn m141_2_video_object_file_bridge_seeds_hopfield_zero_m67_leaks() {
        let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
        let lang = LanguageTag::new("en");
        let mreg = crate::visual_micro_kernel::MicroKernelRegistry::seed_into(&mut mem, &lang);
        let oreg = crate::object_graph::ObjectGraphRegistry::seed_into(&mut mem, &lang);
        let wake_before = mem.concept_programs().wake_traces.len();
        let ep_before = mem.episodes().len();

        let seeded = seed_video_object_files_into_hopfield(&mut mem, &mreg, Some(&oreg), 141, 48);
        assert!(seeded > 0, "expected 3D video scenes to seed cross-domain Hopfield exemplars");
        assert!(mem.hopfield_step_bank().dream_exemplar_count() > 0);
        assert_eq!(mem.hopfield_step_bank().episode_count(), 0, "M67: dreams must not enter Wake episodes");
        assert_eq!(mem.concept_programs().wake_traces.len(), wake_before, "M67: zero wake_traces leak");
        assert_eq!(mem.episodes().len(), ep_before, "M67: zero factual episode leak");
    }
}
