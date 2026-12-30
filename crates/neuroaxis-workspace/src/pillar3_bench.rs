//! `M131`: Pillar 3 — Compositional Embodied Sleep-Transfer (`SimWorld2D`) &
//! `5–10`-Variable Multi-Variable Active Causal Science Lab.
//!
//! Evaluated strictly under `docs/EVAL_CHARTER.md` (4-column reporting, 100% pure Rust,
//! 100% CPU, `$0` GPU / `$0` cloud spend, `0` `.bpk` writes, zero hardcoded workflows,
//! zero manual fallback minting, zero oracle shortcuts in search).

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::f32::consts::PI;
use std::fs;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use neuroaxis_core::concept_program::{
    AbstractionStatus, ConceptExpr, ConceptProgram, ConceptProgramLibrary, ConceptValue,
    EvalBudget, EvalFailure, ProgramExecutionSample, ProgramHost, ProgramTrace, RepairConfig,
    StitchConfig, evaluate_expr, evaluate_program, repair_concept_programs_in_sleep,
};
use neuroaxis_core::multi_causal::{
    MultiVarCausalTracker, MultiVarInterventionSpec, MultiVarProbe, MultiVarScm,
};
use neuroaxis_core::thought_ir::{
    AffectToneHint, ConceptUnfoldDefinition, ConceptUnfoldResolver, DEFAULT_UNFOLD_MAX_DEPTH,
    THOUGHT_IR_SCHEMA_VERSION, ThoughtIR, ThoughtNode, ThoughtSpeechAct,
    unfold_concept_for_listener, unfold_concept_program_for_listener,
};
use neuroaxis_core::{
    ConceptId, DEFAULT_CONCEPT_DIM, JEPA1_CHUNK_LEN, JEPA1_LATENT_DIM, JEPA1_MAX_ACTION_DIM,
    JEPA1_OBS_DIM, Jepa1ActionChunk, Jepa1Observation, LanguageTag, MotorActionKind, MotorCommand,
    PartOfSpeech, S1Observation, SelfModel, SemanticCategory, SemanticRelationKind,
    deterministic_unit_vec,
};
use neuroaxis_memory::{AssociativeMemory, RelationSource};
use serde::{Deserialize, Serialize};

use crate::concept_runtime::{
    ConceptDemoRecord, ConceptRuntimeState, HJepaTransition, ReflexAttemptResult,
};
use crate::embodied::{ObjectPattern, SimWorld2D, WorldConfig, WorldObject};

pub const M131_SUITE_VERSION: &str = "m131-pillar3-world-model-science-v1";
const PHASE1_MAX_NODES: usize = 120;
const PHASE2_MAX_NODES: usize = 18;
static PILLAR3_SEQ: AtomicU64 = AtomicU64::new(1);

// --- Part A Primitive ConceptIds & Predicate ---
// Offset well above AssociativeMemory::new()'s auto-minted IDs (1, 2, 3, ...) to prevent collisions.
const OP_FOCUS_KEY: ConceptId = ConceptId(10_001);
const OP_FOCUS_SWITCH: ConceptId = ConceptId(10_002);
const OP_FOCUS_GOAL: ConceptId = ConceptId(10_003);
const OP_ALIGN_HEADING: ConceptId = ConceptId(10_004);
const OP_ADVANCE_DIRECT: ConceptId = ConceptId(10_005);
const OP_DETOUR_AROUND_HAZARD: ConceptId = ConceptId(10_006);
const OP_ACTIVATE_OBJECT: ConceptId = ConceptId(10_007);
const OP_VERIFY_GOAL: ConceptId = ConceptId(10_008);
const REL_HAZARD_ON_PATH: ConceptId = ConceptId(10_009);

const ALL_PRIMITIVE_OPS: [ConceptId; 8] = [
    OP_FOCUS_KEY,
    OP_FOCUS_SWITCH,
    OP_FOCUS_GOAL,
    OP_ALIGN_HEADING,
    OP_ADVANCE_DIRECT,
    OP_DETOUR_AROUND_HAZARD,
    OP_ACTIVATE_OBJECT,
    OP_VERIFY_GOAL,
];

// Object IDs in SimWorld2D
const OBJ_KEY_ID: u32 = 1;
const OBJ_SWITCH_ID: u32 = 2;
const OBJ_GOAL_ID: u32 = 3;
const OBJ_HAZARD_BASE_ID: u32 = 4;

const KEY_RADIUS: f32 = 0.55;
const SWITCH_RADIUS: f32 = 0.55;
const GOAL_RADIUS: f32 = 0.62;
const HAZARD_RADIUS: f32 = 0.58;

#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline]
fn next_f32_unit(state: &mut u64) -> f32 {
    let bits = splitmix64(state) >> 40;
    (bits as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn wrap_angle(mut a: f32) -> f32 {
    while a > PI {
        a -= 2.0 * PI;
    }
    while a < -PI {
        a += 2.0 * PI;
    }
    a
}

fn read_rss_mib() -> f64 {
    fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmRSS:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|n| n.parse::<f64>().ok())
                .map(|kb| kb / 1024.0)
        })
        .unwrap_or(0.0)
}

fn l2_normalize(v: &mut [f32]) {
    let norm_sq: f32 = v.iter().map(|x| x * x).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-6 {
        let inv = 1.0 / norm;
        for x in v.iter_mut() {
            *x *= inv;
        }
    }
}

fn embodied_op_label(cid: ConceptId) -> Option<&'static str> {
    match cid {
        OP_FOCUS_KEY => Some("focus_key"),
        OP_FOCUS_SWITCH => Some("focus_switch"),
        OP_FOCUS_GOAL => Some("focus_goal"),
        OP_ALIGN_HEADING => Some("align_heading"),
        OP_ADVANCE_DIRECT => Some("advance_direct"),
        OP_DETOUR_AROUND_HAZARD => Some("detour_around_hazard"),
        OP_ACTIVATE_OBJECT => Some("activate_object"),
        OP_VERIFY_GOAL => Some("verify_goal"),
        REL_HAZARD_ON_PATH => Some("hazard_on_path"),
        _ => None,
    }
}

fn make_op_call(op: ConceptId) -> ConceptExpr {
    ConceptExpr::Call {
        concept: op,
        args: vec![ConceptExpr::Var(0)],
    }
}

fn call_macro(cid: ConceptId) -> ConceptExpr {
    ConceptExpr::Call {
        concept: cid,
        args: vec![ConceptExpr::Var(0)],
    }
}

// ============================================================================
// Part A: Compositional Embodied Sleep-Transfer in Continuous `SimWorld2D`
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmbodiedTaskKind {
    AcquireKey,
    ToggleSwitch,
    ReachGoal,
    CompositeAB,
    CompositeABC,
}

/// Real continuous `SimWorld2D` arena wrapper tracking physical task state and collisions.
#[derive(Clone)]
pub struct EmbodiedArenaEnv {
    pub id: i64,
    pub kind: EmbodiedTaskKind,
    pub world: SimWorld2D,
    pub focused_target: Option<u32>,
    pub has_key: bool,
    pub switch_on: bool,
    pub at_goal: bool,
    pub sim_steps: u64,
    pub hazard_collisions: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ObsStateKey {
    focused_target: Option<u32>,
    aligned_to_focus: bool,
    near_focus: bool,
    has_key: bool,
    switch_on: bool,
    at_goal: bool,
    hazard_on_path: bool,
}

impl EmbodiedArenaEnv {
    pub fn new(
        id: i64,
        kind: EmbodiedTaskKind,
        start: (f32, f32, f32),
        key_pos: (f32, f32),
        switch_pos: (f32, f32),
        goal_pos: (f32, f32),
        hazards: &[(f32, f32)],
    ) -> Self {
        let mut world = SimWorld2D::new(WorldConfig::default(), start.0, start.1, start.2);
        let objs = world.objects_mut();
        objs.clear();
        objs.push(WorldObject {
            id: OBJ_KEY_ID,
            ui_label: "cyan_key".to_string(),
            x: key_pos.0,
            y: key_pos.1,
            radius: KEY_RADIUS,
            rgb: [20, 215, 245],
            pattern: ObjectPattern::HorizontalRings,
            acoustic_hz: 880.0,
            contact_valence: 0.5,
        });
        objs.push(WorldObject {
            id: OBJ_SWITCH_ID,
            ui_label: "emerald_switch".to_string(),
            x: switch_pos.0,
            y: switch_pos.1,
            radius: SWITCH_RADIUS,
            rgb: [30, 225, 75],
            pattern: ObjectPattern::Checkerboard,
            acoustic_hz: 520.0,
            contact_valence: 0.5,
        });
        objs.push(WorldObject {
            id: OBJ_GOAL_ID,
            ui_label: "amber_beacon".to_string(),
            x: goal_pos.0,
            y: goal_pos.1,
            radius: GOAL_RADIUS,
            rgb: [255, 185, 20],
            pattern: ObjectPattern::VerticalStripes,
            acoustic_hz: 440.0,
            contact_valence: 1.0,
        });
        for (idx, &(hx, hy)) in hazards.iter().enumerate() {
            objs.push(WorldObject {
                id: OBJ_HAZARD_BASE_ID + idx as u32,
                ui_label: format!("crimson_hazard_{idx}"),
                x: hx,
                y: hy,
                radius: HAZARD_RADIUS,
                rgb: [245, 28, 52],
                pattern: ObjectPattern::DiagonalHazard,
                acoustic_hz: 145.0,
                contact_valence: -1.0,
            });
        }
        Self {
            id,
            kind,
            world,
            focused_target: None,
            has_key: false,
            switch_on: false,
            at_goal: false,
            sim_steps: 0,
            hazard_collisions: 0,
        }
    }

    fn obj_by_id(&self, id: u32) -> Option<&WorldObject> {
        self.world.objects().iter().find(|o| o.id == id)
    }

    fn target_pos(&self, id: u32) -> Option<(f32, f32, f32)> {
        self.obj_by_id(id).map(|o| (o.x, o.y, o.radius))
    }

    fn agent_pos(&self) -> (f32, f32, f32) {
        let a = self.world.agent();
        (a.x, a.y, a.heading_rad)
    }

    fn is_aligned_to_focus(&self) -> bool {
        let Some(tid) = self.focused_target else {
            return false;
        };
        let Some((tx, ty, _)) = self.target_pos(tid) else {
            return false;
        };
        let (ax, ay, ah) = self.agent_pos();
        let desired = (ty - ay).atan2(tx - ax);
        wrap_angle(desired - ah).abs() <= 0.18
    }

    fn is_near_focus(&self) -> bool {
        let Some(tid) = self.focused_target else {
            return false;
        };
        let Some(dist) = self.world.distance_to_object(tid) else {
            return false;
        };
        let obj_r = self.obj_by_id(tid).map(|o| o.radius).unwrap_or(0.55);
        dist <= self.world.config().agent_radius + obj_r + 0.55
    }

    fn obs_key(&self) -> ObsStateKey {
        ObsStateKey {
            focused_target: self.focused_target,
            aligned_to_focus: self.is_aligned_to_focus(),
            near_focus: self.is_near_focus(),
            has_key: self.has_key,
            switch_on: self.switch_on,
            at_goal: self.at_goal,
            hazard_on_path: self.hazard_on_path(),
        }
    }

    fn segment_circle_hit(ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, r: f32) -> bool {
        let dx = bx - ax;
        let dy = by - ay;
        let len_sq = dx * dx + dy * dy;
        let t = if len_sq > 1e-6 {
            (((cx - ax) * dx + (cy - ay) * dy) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = ax + t * dx;
        let py = ay + t * dy;
        let ex = cx - px;
        let ey = cy - py;
        (ex * ex + ey * ey) <= r * r
    }

    /// Exact geometric check: does any `crimson_hazard` obstruct the direct segment to `target_id`?
    pub fn hazard_on_path_to(&self, target_id: u32) -> bool {
        let Some((tx, ty, _)) = self.target_pos(target_id) else {
            return false;
        };
        let (ax, ay, _) = self.agent_pos();
        let clearance = self.world.config().agent_radius + HAZARD_RADIUS + 0.30;
        for obj in self.world.objects() {
            if obj.contact_valence <= -0.5
                && Self::segment_circle_hit(ax, ay, tx, ty, obj.x, obj.y, clearance)
            {
                return true;
            }
        }
        false
    }

    /// Checks whether the currently focused target has a hazard on the direct segment.
    /// Zero `self.kind` peeking: returns `false` when no target is focused.
    pub fn hazard_on_path(&self) -> bool {
        self.focused_target
            .map(|tid| self.hazard_on_path_to(tid))
            .unwrap_or(false)
    }

    fn nearest_blocking_hazard(&self, target_id: u32) -> Option<(f32, f32)> {
        let (tx, ty, _) = self.target_pos(target_id)?;
        let (ax, ay, _) = self.agent_pos();
        let clearance = self.world.config().agent_radius + HAZARD_RADIUS + 0.30;
        let mut best: Option<(f32, f32, f32)> = None;
        for obj in self.world.objects() {
            if obj.contact_valence <= -0.5
                && Self::segment_circle_hit(ax, ay, tx, ty, obj.x, obj.y, clearance)
            {
                let d2 = (obj.x - ax).powi(2) + (obj.y - ay).powi(2);
                match best {
                    Some((bd, _, _)) if d2 >= bd => {}
                    _ => best = Some((d2, obj.x, obj.y)),
                }
            }
        }
        best.map(|(_, hx, hy)| (hx, hy))
    }

    fn drive_step(&mut self, lin: f32, yaw: f32, kind: MotorActionKind) -> Result<(), EvalFailure> {
        let cmd = MotorCommand {
            epoch: self.sim_steps,
            kind,
            target_concept: None,
            target_label: None,
            axes: [lin.clamp(-1.0, 1.0), yaw.clamp(-1.0, 1.0), 0.0],
            intensity: 1.0,
            reason: "m131_embodied".to_string(),
        };
        let out = self.world.apply_motor_command(&cmd);
        self.sim_steps = self.sim_steps.saturating_add(1);
        if out.valence <= -0.5 {
            self.hazard_collisions = self.hazard_collisions.saturating_add(1);
            return Err(EvalFailure::HostError("hazard_collision".to_string()));
        }
        Ok(())
    }

    fn is_task_complete(&self) -> bool {
        if self.hazard_collisions > 0 {
            return false;
        }
        match self.kind {
            EmbodiedTaskKind::AcquireKey => self.has_key,
            EmbodiedTaskKind::ToggleSwitch => self.switch_on,
            EmbodiedTaskKind::ReachGoal => self.at_goal,
            EmbodiedTaskKind::CompositeAB => self.has_key && self.switch_on,
            EmbodiedTaskKind::CompositeABC => self.has_key && self.switch_on && self.at_goal,
        }
    }

    /// Deterministic `512d` state embedding for `HJepaMacroPredictor` & `ConceptDemoRecord`.
    pub fn encode_state_512d(&self) -> Vec<f32> {
        let mut v = vec![0.0f32; DEFAULT_CONCEPT_DIM];
        let cfg = self.world.config();
        let (ax, ay, ah) = self.agent_pos();
        v[0] = ax / cfg.width.max(1.0);
        v[1] = ay / cfg.height.max(1.0);
        v[2] = ah.cos();
        v[3] = ah.sin();
        v[4] = if self.has_key { 1.0 } else { -1.0 };
        v[5] = if self.switch_on { 1.0 } else { -1.0 };
        v[6] = if self.at_goal { 1.0 } else { -1.0 };
        v[7] = if self.hazard_on_path() { 1.0 } else { -1.0 };
        v[8] = self.world.distance_to_object(OBJ_KEY_ID).unwrap_or(12.0) / 14.0;
        v[9] = self.world.distance_to_object(OBJ_SWITCH_ID).unwrap_or(12.0) / 14.0;
        v[10] = self.world.distance_to_object(OBJ_GOAL_ID).unwrap_or(12.0) / 14.0;
        v[11] = self.hazard_collisions as f32;
        for (d, slot) in v.iter_mut().enumerate().take(64).skip(12) {
            let phase = (d as f32) * 0.31;
            *slot = 0.25 * (ax * 0.1 * phase + ah * 0.2).sin();
        }
        l2_normalize(&mut v);
        v
    }

    /// Compact `JEPA-1` CPU observation snapshot for read-only `< 1 ms` reflex checks.
    pub fn to_jepa1_obs(&self, epoch: u64) -> (Jepa1Observation, [f32; JEPA1_LATENT_DIM]) {
        let mut features = [0.0f32; JEPA1_OBS_DIM];
        let cfg = self.world.config();
        let (ax, ay, ah) = self.agent_pos();
        features[0] = (ax / cfg.width.max(1.0) - 0.5) * 2.0;
        features[1] = (ay / cfg.height.max(1.0) - 0.5) * 2.0;
        features[2] = ah.cos();
        features[3] = ah.sin();
        features[4] = if self.has_key { 1.0 } else { 0.0 };
        features[5] = if self.switch_on { 1.0 } else { 0.0 };
        features[6] = if self.at_goal { 1.0 } else { 0.0 };
        features[7] = if self.hazard_on_path() { 1.0 } else { 0.0 };
        let z = self.encode_state_512d();
        let mut latent = [0.0f32; JEPA1_LATENT_DIM];
        for (i, dst) in latent.iter_mut().enumerate() {
            *dst = z.get(i).copied().unwrap_or(0.0);
        }
        let s1_obs = S1Observation {
            sensor_channels: [0.0; 12],
            goal_heading_delta: 0.0,
            goal_distance: self.world.distance_to_object(OBJ_GOAL_ID).unwrap_or(8.0),
            affect_pain: if self.hazard_collisions > 0 { 0.90 } else { 0.0 },
            affect_overload_pain: 0.0,
            prediction_surprise: if self.hazard_on_path() { 0.72 } else { 0.05 },
            timestamp_ms: epoch,
        };
        (
            Jepa1Observation {
                features,
                s1_obs,
                timestamp_ms: epoch,
            },
            latent,
        )
    }

    fn execute_primitive(&mut self, op: ConceptId) -> Result<ConceptValue, EvalFailure> {
        let handle = ConceptValue::Int(self.id);
        match op {
            OP_FOCUS_KEY => {
                self.focused_target = Some(OBJ_KEY_ID);
                Ok(handle)
            }
            OP_FOCUS_SWITCH => {
                self.focused_target = Some(OBJ_SWITCH_ID);
                Ok(handle)
            }
            OP_FOCUS_GOAL => {
                self.focused_target = Some(OBJ_GOAL_ID);
                Ok(handle)
            }
            OP_ALIGN_HEADING => {
                let tid = self
                    .focused_target
                    .ok_or_else(|| EvalFailure::HostError("no_target_focused".to_string()))?;
                let (tx, ty, _) = self
                    .target_pos(tid)
                    .ok_or_else(|| EvalFailure::HostError("missing_target".to_string()))?;
                let dt = self.world.config().dt.max(0.01);
                let max_yaw = self.world.config().max_yaw_rate.max(0.5);
                for _ in 0..32 {
                    let (ax, ay, ah) = self.agent_pos();
                    let desired = (ty - ay).atan2(tx - ax);
                    let err = wrap_angle(desired - ah);
                    if err.abs() <= 0.14 {
                        break;
                    }
                    let yaw_norm = (err / (max_yaw * dt)).clamp(-1.0, 1.0);
                    self.drive_step(0.0, yaw_norm, MotorActionKind::OrientFocus)?;
                }
                Ok(handle)
            }
            OP_ADVANCE_DIRECT => {
                let tid = self
                    .focused_target
                    .ok_or_else(|| EvalFailure::HostError("no_target_focused".to_string()))?;
                let (tx, ty, tr) = self
                    .target_pos(tid)
                    .ok_or_else(|| EvalFailure::HostError("missing_target".to_string()))?;
                let arrive = self.world.config().agent_radius + tr + 0.25;
                let dt = self.world.config().dt.max(0.01);
                let max_yaw = self.world.config().max_yaw_rate.max(0.5);
                for _ in 0..80 {
                    let (ax, ay, ah) = self.agent_pos();
                    let dx = tx - ax;
                    let dy = ty - ay;
                    let dist = (dx * dx + dy * dy).sqrt();
                    if dist <= arrive {
                        return Ok(handle);
                    }
                    let desired = dy.atan2(dx);
                    let err = wrap_angle(desired - ah);
                    let yaw_norm = (err / (max_yaw * dt)).clamp(-1.0, 1.0);
                    let lin = if err.abs() > 0.65 { 0.25 } else { 1.0 };
                    self.drive_step(lin, yaw_norm, MotorActionKind::Approach)?;
                }
                Err(EvalFailure::HostError("advance_timeout".to_string()))
            }
            OP_DETOUR_AROUND_HAZARD => {
                let tid = self
                    .focused_target
                    .ok_or_else(|| EvalFailure::HostError("no_target_focused".to_string()))?;
                let Some((hx, hy)) = self.nearest_blocking_hazard(tid) else {
                    return Ok(handle);
                };
                let (tx, ty, _) = self
                    .target_pos(tid)
                    .ok_or_else(|| EvalFailure::HostError("missing_target".to_string()))?;
                let (ax, ay, _) = self.agent_pos();
                let dx = tx - ax;
                let dy = ty - ay;
                let dlen = (dx * dx + dy * dy).sqrt().max(1e-4);
                let (px1, py1) = (-dy / dlen, dx / dlen);
                let (px2, py2) = (dy / dlen, -dx / dlen);

                let cfg = self.world.config();
                let offset = cfg.agent_radius + HAZARD_RADIUS + 1.35;
                let cand1 = (
                    (hx + px1 * offset).clamp(1.0, cfg.width - 1.0),
                    (hy + py1 * offset).clamp(1.0, cfg.height - 1.0),
                );
                let cand2 = (
                    (hx + px2 * offset).clamp(1.0, cfg.width - 1.0),
                    (hy + py2 * offset).clamp(1.0, cfg.height - 1.0),
                );
                let d1 = (cand1.0 - hx).powi(2) + (cand1.1 - hy).powi(2);
                let d2 = (cand2.0 - hx).powi(2) + (cand2.1 - hy).powi(2);
                let (wx, wy) = if d1 >= d2 { cand1 } else { cand2 };

                let dt = cfg.dt.max(0.01);
                let max_yaw = cfg.max_yaw_rate.max(0.5);
                for _ in 0..48 {
                    let (cx, cy, ch) = self.agent_pos();
                    let wdx = wx - cx;
                    let wdy = wy - cy;
                    let wdist = (wdx * wdx + wdy * wdy).sqrt();
                    if wdist <= 0.45 || !self.hazard_on_path_to(tid) {
                        return Ok(handle);
                    }
                    let desired = wdy.atan2(wdx);
                    let err = wrap_angle(desired - ch);
                    let yaw_norm = (err / (max_yaw * dt)).clamp(-1.0, 1.0);
                    let lin = if err.abs() > 0.70 { 0.2 } else { 0.95 };
                    self.drive_step(lin, yaw_norm, MotorActionKind::Explore)?;
                }
                Ok(handle)
            }
            OP_ACTIVATE_OBJECT => {
                let tid = self
                    .focused_target
                    .ok_or_else(|| EvalFailure::HostError("no_target_focused".to_string()))?;
                let dist = self
                    .world
                    .distance_to_object(tid)
                    .ok_or_else(|| EvalFailure::HostError("missing_target".to_string()))?;
                let obj_r = self.obj_by_id(tid).map(|o| o.radius).unwrap_or(0.55);
                if dist > self.world.config().agent_radius + obj_r + 0.55 {
                    return Err(EvalFailure::HostError("out_of_reach".to_string()));
                }
                if tid == OBJ_KEY_ID {
                    self.has_key = true;
                    Ok(handle)
                } else if tid == OBJ_SWITCH_ID {
                    if matches!(
                        self.kind,
                        EmbodiedTaskKind::CompositeAB | EmbodiedTaskKind::CompositeABC
                    ) && !self.has_key
                    {
                        return Err(EvalFailure::HostError("key_required_for_switch".to_string()));
                    }
                    self.switch_on = true;
                    Ok(handle)
                } else {
                    Err(EvalFailure::HostError("target_not_activatable".to_string()))
                }
            }
            OP_VERIFY_GOAL => {
                let dist = self
                    .world
                    .distance_to_object(OBJ_GOAL_ID)
                    .ok_or_else(|| EvalFailure::HostError("missing_goal".to_string()))?;
                if dist > self.world.config().agent_radius + GOAL_RADIUS + 0.55 {
                    return Err(EvalFailure::HostError("goal_out_of_reach".to_string()));
                }
                if self.hazard_collisions > 0 {
                    return Err(EvalFailure::HostError("hazard_collision_occurred".to_string()));
                }
                if self.kind == EmbodiedTaskKind::CompositeABC
                    && (!self.has_key || !self.switch_on)
                {
                    return Err(EvalFailure::HostError("composite_prereq_unmet".to_string()));
                }
                self.at_goal = true;
                Ok(handle)
            }
            other => Err(EvalFailure::HostError(format!("unknown_op_{}", other.0))),
        }
    }
}

/// Live `ProgramHost` executing `ConceptExpr` steps against a single real `SimWorld2D` arena.
struct EmbodiedLiveHost {
    env: EmbodiedArenaEnv,
}

impl ProgramHost for EmbodiedLiveHost {
    fn call_primitive(
        &mut self,
        op: ConceptId,
        _args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        self.env.execute_primitive(op)
    }

    fn eval_relation(&self, predicate: ConceptId, _args: &[ConceptValue]) -> bool {
        predicate == REL_HAZARD_ON_PATH && self.env.hazard_on_path()
    }
}

/// Deterministic snapshot-replaying `ProgramHost` for `M128-3` surgical sleep repair.
struct EmbodiedReplayHost {
    snapshots: HashMap<i64, EmbodiedArenaEnv>,
    active: Option<(i64, EmbodiedArenaEnv)>,
}

impl EmbodiedReplayHost {
    fn new(snapshots: HashMap<i64, EmbodiedArenaEnv>) -> Self {
        Self {
            snapshots,
            active: None,
        }
    }
}

impl ProgramHost for EmbodiedReplayHost {
    fn call_primitive(
        &mut self,
        op: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        let Some(ConceptValue::Int(snap_id)) = args.first() else {
            return Err(EvalFailure::HostError("missing_snapshot_handle".to_string()));
        };
        let is_entry = matches!(op, OP_FOCUS_KEY | OP_FOCUS_SWITCH | OP_FOCUS_GOAL);
        let need_reset = if let Some((aid, ref cur)) = self.active {
            if aid != *snap_id || is_entry {
                true
            } else if let Some(orig) = self.snapshots.get(snap_id) {
                cur.has_key != orig.has_key
                    || cur.switch_on != orig.switch_on
                    || cur.at_goal != orig.at_goal
                    || cur.hazard_collisions > 0
            } else {
                true
            }
        } else {
            true
        };
        if need_reset {
            let snap = self
                .snapshots
                .get(snap_id)
                .cloned()
                .ok_or_else(|| EvalFailure::HostError(format!("unknown_snapshot_{snap_id}")))?;
            self.active = Some((*snap_id, snap));
        }
        let Some((_, ref mut env)) = self.active else {
            return Err(EvalFailure::HostError("replay_host_inactive".to_string()));
        };
        env.execute_primitive(op)
    }

    fn eval_relation(&self, predicate: ConceptId, args: &[ConceptValue]) -> bool {
        if predicate != REL_HAZARD_ON_PATH {
            return false;
        }
        let Some(ConceptValue::Int(snap_id)) = args.first() else {
            return false;
        };
        self.snapshots
            .get(snap_id)
            .map(|env| env.hazard_on_path())
            .unwrap_or(false)
    }
}

/// Local physical precondition gate (zero goal knowledge, zero task-kind peeking).
fn primitive_physically_enabled(env: &EmbodiedArenaEnv, op: ConceptId) -> bool {
    match op {
        OP_FOCUS_KEY => env.focused_target != Some(OBJ_KEY_ID),
        OP_FOCUS_SWITCH => env.focused_target != Some(OBJ_SWITCH_ID),
        OP_FOCUS_GOAL => env.focused_target != Some(OBJ_GOAL_ID),
        OP_ALIGN_HEADING => env.focused_target.is_some() && !env.is_aligned_to_focus(),
        OP_DETOUR_AROUND_HAZARD => env.focused_target.is_some() && env.hazard_on_path(),
        OP_ADVANCE_DIRECT => {
            env.focused_target.is_some() && env.is_aligned_to_focus() && !env.is_near_focus()
        }
        OP_ACTIVATE_OBJECT => {
            matches!(env.focused_target, Some(OBJ_KEY_ID | OBJ_SWITCH_ID)) && env.is_near_focus()
        }
        OP_VERIFY_GOAL => env.focused_target == Some(OBJ_GOAL_ID) && env.is_near_focus(),
        _ => false,
    }
}

struct SearchOutcome {
    solved: bool,
    nodes_expanded: usize,
    sim_steps: u64,
    collisions: u32,
    expr: Option<ConceptExpr>,
    used_macros: Vec<ConceptId>,
    succeeded_macros: Vec<(ConceptId, EmbodiedArenaEnv)>,
    failed_macros: Vec<(ConceptId, EmbodiedArenaEnv)>,
}

/// 100% domain-general, zero-oracle `VecDeque` BFS shared identically by `flat_zero_sleep`,
/// `wake_sleep_no_repair`, and `wake_sleep_full`, with a per-arena macro circuit-breaker
/// so failing macros are not repeatedly rammed into hazards from identical states.
fn search_embodied_plan(
    arena: &EmbodiedArenaEnv,
    lib: &ConceptProgramLibrary,
    max_nodes: usize,
) -> SearchOutcome {
    #[derive(Clone)]
    struct Node {
        steps: Vec<ConceptExpr>,
        used_macros: Vec<ConceptId>,
        succeeded_macros: Vec<(ConceptId, EmbodiedArenaEnv)>,
        env: EmbodiedArenaEnv,
    }

    let budget = EvalBudget::default();
    let mut active_macros: Vec<ConceptId> = lib
        .programs
        .iter()
        .filter(|p| p.status != AbstractionStatus::Retired)
        .map(|p| p.concept_id)
        .collect();
    active_macros.sort_by(|&a, &b| {
        let la = lib.get(a).map(|p| p.abstraction_level).unwrap_or(0);
        let lb = lib.get(b).map(|p| p.abstraction_level).unwrap_or(0);
        lb.cmp(&la).then_with(|| a.0.cmp(&b.0))
    });

    let mut queue = VecDeque::new();
    let mut visited = HashSet::new();
    let mut failed_macro_states: HashSet<(ConceptId, Option<u32>, bool, bool)> = HashSet::new();
    let start_key = arena.obs_key();
    visited.insert(start_key);
    queue.push_back(Node {
        steps: Vec::new(),
        used_macros: Vec::new(),
        succeeded_macros: Vec::new(),
        env: arena.clone(),
    });

    let mut nodes_expanded = 0usize;
    let mut total_collisions = 0u32;
    let mut failed_macros: Vec<(ConceptId, EmbodiedArenaEnv)> = Vec::new();

    while let Some(cur) = queue.pop_front() {
        if nodes_expanded >= max_nodes {
            break;
        }
        nodes_expanded += 1;

        if cur.env.is_task_complete() {
            let expr = if cur.steps.len() == 1 {
                cur.steps[0].clone()
            } else {
                ConceptExpr::Seq(cur.steps)
            };
            return SearchOutcome {
                solved: true,
                nodes_expanded,
                sim_steps: cur.env.sim_steps,
                collisions: total_collisions,
                expr: Some(expr),
                used_macros: cur.used_macros,
                succeeded_macros: cur.succeeded_macros,
                failed_macros,
            };
        }

        // 1. Learned non-retired macros (evaluated blind with zero body inspection).
        for &cid in &active_macros {
            let cb_key = (cid, cur.env.focused_target, cur.env.has_key, cur.env.switch_on);
            if failed_macro_states.contains(&cb_key) {
                continue;
            }
            let mut host = EmbodiedLiveHost {
                env: cur.env.clone(),
            };
            match evaluate_program(
                cid,
                &[ConceptValue::Int(cur.env.id)],
                lib,
                &mut host,
                budget,
            ) {
                Ok(_) => {
                    let nk = host.env.obs_key();
                    if host.env.hazard_collisions == 0 && visited.insert(nk) {
                        let mut next_steps = cur.steps.clone();
                        next_steps.push(call_macro(cid));
                        let mut next_macros = cur.used_macros.clone();
                        next_macros.push(cid);
                        let mut next_succ = cur.succeeded_macros.clone();
                        next_succ.push((cid, cur.env.clone()));
                        if host.env.is_task_complete() {
                            let expr = if next_steps.len() == 1 {
                                next_steps[0].clone()
                            } else {
                                ConceptExpr::Seq(next_steps)
                            };
                            return SearchOutcome {
                                solved: true,
                                nodes_expanded,
                                sim_steps: host.env.sim_steps,
                                collisions: total_collisions,
                                expr: Some(expr),
                                used_macros: next_macros,
                                succeeded_macros: next_succ,
                                failed_macros,
                            };
                        }
                        queue.push_back(Node {
                            steps: next_steps,
                            used_macros: next_macros,
                            succeeded_macros: next_succ,
                            env: host.env,
                        });
                    }
                }
                Err(EvalFailure::HostError(ref msg)) if msg == "hazard_collision" => {
                    total_collisions = total_collisions.saturating_add(host.env.hazard_collisions);
                    failed_macro_states.insert(cb_key);
                    failed_macros.push((cid, cur.env.clone()));
                }
                Err(_) => {}
            }
        }

        // 2. Domain-general primitive operators gated only by local physical preconditions.
        for op in ALL_PRIMITIVE_OPS {
            if !primitive_physically_enabled(&cur.env, op) {
                continue;
            }
            let mut host = EmbodiedLiveHost {
                env: cur.env.clone(),
            };
            match evaluate_expr(
                &make_op_call(op),
                &[ConceptValue::Int(cur.env.id)],
                lib,
                &mut host,
                budget,
            ) {
                Ok(_) => {
                    let nk = host.env.obs_key();
                    if host.env.hazard_collisions == 0 && visited.insert(nk) {
                        let mut next_steps = cur.steps.clone();
                        next_steps.push(make_op_call(op));
                        queue.push_back(Node {
                            steps: next_steps,
                            used_macros: cur.used_macros.clone(),
                            succeeded_macros: cur.succeeded_macros.clone(),
                            env: host.env,
                        });
                    }
                }
                Err(EvalFailure::HostError(ref msg)) if msg == "hazard_collision" => {
                    total_collisions = total_collisions.saturating_add(1);
                }
                Err(_) => {}
            }
        }
    }

    SearchOutcome {
        solved: false,
        nodes_expanded,
        sim_steps: arena.sim_steps,
        collisions: total_collisions,
        expr: None,
        used_macros: Vec::new(),
        succeeded_macros: Vec::new(),
        failed_macros,
    }
}

/// Derives a safe primitive detour recovery `ConceptExpr` directly from `start_env`
/// using zero-oracle primitive BFS until physical progress (`has_key`, `switch_on`, or `at_goal`)
/// flips `false -> true` with zero hazard collisions.
fn find_primitive_recovery_from(start_env: &EmbodiedArenaEnv, max_nodes: usize) -> Option<ConceptExpr> {
    let empty_lib = ConceptProgramLibrary::default();
    let budget = EvalBudget::default();
    let mut queue = VecDeque::new();
    let mut visited = HashSet::new();
    visited.insert(start_env.obs_key());
    queue.push_back((Vec::<ConceptExpr>::new(), start_env.clone()));
    let mut expanded = 0usize;

    while let Some((steps, env)) = queue.pop_front() {
        if expanded >= max_nodes {
            break;
        }
        expanded += 1;
        let progressed = (env.has_key && !start_env.has_key)
            || (env.switch_on && !start_env.switch_on)
            || (env.at_goal && !start_env.at_goal);
        if progressed && env.hazard_collisions == 0 && !steps.is_empty() {
            return Some(if steps.len() == 1 {
                steps[0].clone()
            } else {
                ConceptExpr::Seq(steps)
            });
        }
        for op in ALL_PRIMITIVE_OPS {
            if !primitive_physically_enabled(&env, op) {
                continue;
            }
            let mut host = EmbodiedLiveHost { env: env.clone() };
            if evaluate_expr(
                &make_op_call(op),
                &[ConceptValue::Int(env.id)],
                &empty_lib,
                &mut host,
                budget,
            )
            .is_ok()
                && host.env.hazard_collisions == 0
                && visited.insert(host.env.obs_key())
            {
                let mut next = steps.clone();
                next.push(make_op_call(op));
                queue.push_back((next, host.env));
            }
        }
    }
    None
}

/// Genuine greedy nearest-unvisited-object reactive controller (no multi-stage planning or detour).
fn run_reactive_stateless_arena(arena: &EmbodiedArenaEnv) -> (bool, u64, u32) {
    let mut env = arena.clone();
    let mut tried = BTreeSet::new();
    for _ in 0..3 {
        let mut best: Option<(f32, u32)> = None;
        for obj in env.world.objects() {
            if obj.contact_valence <= 0.0 || tried.contains(&obj.id) {
                continue;
            }
            if let Some(d) = env.world.distance_to_object(obj.id) {
                match best {
                    Some((bd, _)) if d >= bd => {}
                    _ => best = Some((d, obj.id)),
                }
            }
        }
        let Some((_, tid)) = best else {
            break;
        };
        tried.insert(tid);
        env.focused_target = Some(tid);
        let _ = env.execute_primitive(OP_ALIGN_HEADING);
        let _ = env.execute_primitive(OP_ADVANCE_DIRECT);
        if tid == OBJ_GOAL_ID {
            let _ = env.execute_primitive(OP_VERIFY_GOAL);
        } else {
            let _ = env.execute_primitive(OP_ACTIVATE_OBJECT);
        }
        if env.hazard_collisions > 0 || env.is_task_complete() {
            break;
        }
    }
    (env.is_task_complete(), env.sim_steps, env.hazard_collisions)
}

fn build_embodied_curriculum(
    seed: u64,
) -> (
    Vec<EmbodiedArenaEnv>,
    Vec<EmbodiedArenaEnv>,
    Vec<EmbodiedArenaEnv>,
) {
    let mut rng = seed ^ 0xE131_0001;
    let mut phase1 = Vec::with_capacity(24);
    let mut phase2a = Vec::with_capacity(18);
    let mut phase2b = Vec::with_capacity(6);
    let mut id = 1i64;

    let jitter = |r: &mut u64, span: f32| (next_f32_unit(r) - 0.5) * 2.0 * span;

    // Phase 1: 24 clear-corridor single-skill arenas (9 Key, 9 Switch, 6 Goal).
    for i in 0..9 {
        let start = (2.0 + jitter(&mut rng, 0.4), 2.5 + (i as f32) * 0.45, 0.1);
        let key = (5.8 + jitter(&mut rng, 0.5), 2.8 + (i as f32) * 0.45);
        phase1.push(EmbodiedArenaEnv::new(
            id,
            EmbodiedTaskKind::AcquireKey,
            start,
            key,
            (9.8, 9.2),
            (9.8, 2.2),
            &[],
        ));
        id += 1;
    }
    for i in 0..9 {
        let start = (2.2 + jitter(&mut rng, 0.4), 8.8 - (i as f32) * 0.45, -0.1);
        let sw = (6.4 + jitter(&mut rng, 0.5), 8.5 - (i as f32) * 0.45);
        phase1.push(EmbodiedArenaEnv::new(
            id,
            EmbodiedTaskKind::ToggleSwitch,
            start,
            (2.0, 2.0),
            sw,
            (9.8, 2.2),
            &[],
        ));
        id += 1;
    }
    for i in 0..6 {
        let start = (5.0 + jitter(&mut rng, 0.5), 5.0 + (i as f32) * 0.4, 0.0);
        let goal = (9.5 + jitter(&mut rng, 0.4), 4.8 + (i as f32) * 0.4);
        phase1.push(EmbodiedArenaEnv::new(
            id,
            EmbodiedTaskKind::ReachGoal,
            start,
            (2.0, 2.0),
            (2.0, 9.8),
            goal,
            &[],
        ));
        id += 1;
    }

    // Phase 2a: 18 unseen clear-corridor composite arenas (10 AB + 8 ABC).
    // Position Switch/Goal closer to start than Key so naive greedy nearest-object reactive
    // controllers attempt prerequisites out of order and fail without multi-stage planning.
    for i in 0..10 {
        let start = (1.8 + jitter(&mut rng, 0.25), 5.0 + (i as f32) * 0.22, 0.0);
        let sw = (4.2 + jitter(&mut rng, 0.25), 5.0 + (i as f32) * 0.22); // Closer than Key!
        let key = (9.0 + jitter(&mut rng, 0.35), 2.8 + (i as f32) * 0.3);
        phase2a.push(EmbodiedArenaEnv::new(
            id,
            EmbodiedTaskKind::CompositeAB,
            start,
            key,
            sw,
            (2.2, 9.6),
            &[],
        ));
        id += 1;
    }
    for i in 0..8 {
        let start = (1.8 + jitter(&mut rng, 0.25), 5.0 + (i as f32) * 0.2, 0.0);
        let goal = (4.1 + jitter(&mut rng, 0.2), 5.2 + (i as f32) * 0.2); // Closer than Key/Switch!
        let key = (8.8 + jitter(&mut rng, 0.3), 2.6 + (i as f32) * 0.25);
        let sw = (8.8 + jitter(&mut rng, 0.3), 8.2 + jitter(&mut rng, 0.3));
        phase2a.push(EmbodiedArenaEnv::new(
            id,
            EmbodiedTaskKind::CompositeABC,
            start,
            key,
            sw,
            goal,
            &[],
        ));
        id += 1;
    }

    // Phase 2b: 6 unseen shifted-hazard composite arenas (hazard directly on corridor to Key).
    for i in 0..6 {
        let start = (1.8, 4.0 + (i as f32) * 0.35, 0.0);
        let key = (7.4, 4.0 + (i as f32) * 0.35);
        let hazard = (4.6, 4.0 + (i as f32) * 0.35);
        let kind = if i % 2 == 0 {
            EmbodiedTaskKind::CompositeAB
        } else {
            EmbodiedTaskKind::CompositeABC
        };
        phase2b.push(EmbodiedArenaEnv::new(
            id,
            kind,
            start,
            key,
            (9.5, 8.2),
            (5.5, 9.5),
            &[hazard],
        ));
        id += 1;
    }

    (phase1, phase2a, phase2b)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbodiedArmReport {
    pub arm: String,
    pub phase2_solved: usize,
    pub phase2_total: usize,
    pub phase2_solve_pct: f64,
    pub mean_phase2_nodes: f64,
    pub mean_phase2_sim_steps: f64,
    pub hazard_collisions_total: u32,
    pub post_repair_collisions: u32,
    pub invented_programs: usize,
    pub max_abstraction_level: u8,
    pub self_healed_count: usize,
    pub hjepa_val_mse: f32,
    pub hjepa_copy_last_mse: f32,
    pub reflex_fires: u64,
    pub reflex_mean_latency_us: f64,
    pub wake_jepa1_checksum_unchanged: bool,
    pub min_r075_real_ratio: f32,
    pub m67_imagination_leaks: usize,
    pub elapsed_ms: f64,
}

fn run_embodied_wake_sleep_arm(
    arm_name: &str,
    enable_repair: bool,
    phase1: &[EmbodiedArenaEnv],
    phase2a: &[EmbodiedArenaEnv],
    phase2b: &[EmbodiedArenaEnv],
) -> (
    EmbodiedArmReport,
    AssociativeMemory,
    Vec<String>,
    Option<ConceptId>,
) {
    let t0 = Instant::now();
    let mut memory = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    let mut runtime = ConceptRuntimeState::default();
    let mut replay_snapshots: HashMap<i64, EmbodiedArenaEnv> = HashMap::new();
    let epoch = 1u64;

    // 1. Phase 1: Solve single-skill arenas from primitives via zero-oracle BFS.
    let mut p1_traces = Vec::new();
    for arena in phase1 {
        let out = search_embodied_plan(arena, memory.concept_programs(), PHASE1_MAX_NODES);
        if out.solved {
            if let Some(expr) = out.expr {
                p1_traces.push(ProgramTrace {
                    task_id: arena.id as u64,
                    expr,
                    io_samples: Vec::new(),
                    epoch,
                    is_imagination: false,
                });
            }
        }
    }
    for tr in p1_traces {
        let _ = memory.concept_programs_mut().record_wake_trace(tr, false);
    }

    // 2. Sleep 1: Pure organic Stitch MDL compression into L1 skills (zero manual fallback minting!).
    let stitch_cfg = StitchConfig {
        min_task_support: 3,
        max_arity: 1,
        min_mdl_gain: 0.5,
        max_inventions_per_cycle: 8,
        max_search_expansions: 128,
        min_body_cost: 3,
        eval_budget: EvalBudget::default(),
    };
    let s1_rep = memory.consolidate_concept_programs_stitch(&stitch_cfg, None, epoch + 1);
    let l1_cids = s1_rep.admitted_concepts;

    // Capture real Phase-1 success snapshots, ConceptDemoRecords, and HJepaTransitions
    // by evaluating each organically invented L1 skill on Phase-1 arenas — both directly and
    // from post-focus states so leaf macros (e.g. `AdvanceDirect ; Activate`) get clean snapshots.
    let mut next_snap_id = 10_000i64;
    for &cid in &l1_cids {
        for arena in phase1 {
            let candidate_focuses: &[Option<u32>] = &[None, Some(OBJ_KEY_ID), Some(OBJ_SWITCH_ID), Some(OBJ_GOAL_ID)];
            for &focus_opt in candidate_focuses {
                let mut probe_env = arena.clone();
                if let Some(fid) = focus_opt {
                    probe_env.focused_target = Some(fid);
                }
                let mut host = EmbodiedLiveHost {
                    env: probe_env.clone(),
                };
                let lib_snap = memory.concept_programs().clone();
                if evaluate_program(
                    cid,
                    &[ConceptValue::Int(probe_env.id)],
                    &lib_snap,
                    &mut host,
                    EvalBudget::default(),
                )
                .is_ok()
                {
                    let progressed = (host.env.has_key && !probe_env.has_key)
                        || (host.env.switch_on && !probe_env.switch_on)
                        || (host.env.at_goal && !probe_env.at_goal);
                    if progressed && host.env.hazard_collisions == 0 {
                        let sid = next_snap_id;
                        next_snap_id += 1;
                        probe_env.id = sid;
                        replay_snapshots.insert(sid, probe_env.clone());
                        let z_before = probe_env.encode_state_512d();
                        let z_after = host.env.encode_state_512d();
                        memory.concept_programs_mut().record_program_outcome(
                            cid,
                            true,
                            ProgramExecutionSample {
                                args: vec![ConceptValue::Int(sid)],
                                expected: Some(ConceptValue::Int(sid)),
                                actual: Some(ConceptValue::Int(sid)),
                                failure: None,
                                recovery_expr: None,
                                epoch: epoch + 1,
                            },
                        );
                        let (obs, _) = probe_env.to_jepa1_obs(epoch + 1);
                        let _ = runtime.record_wake_demo(
                            ConceptDemoRecord {
                                concept_id: cid,
                                obs_features: obs.features,
                                z_t: z_before.clone(),
                                goal_z: z_after.clone(),
                                action_chunk: Jepa1ActionChunk {
                                    horizon: 1,
                                    action_dim: 2,
                                    steps: [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]; JEPA1_CHUNK_LEN],
                                },
                                next_z: z_after.clone(),
                                state_args: vec![ConceptValue::Int(sid)],
                                expected_out: Some(ConceptValue::Int(sid)),
                                epoch: epoch + 1,
                                is_imagination: false,
                            },
                            false,
                        );
                        let _ = runtime.record_h_jepa_transition(
                            HJepaTransition {
                                concept_id: cid,
                                z_before,
                                z_after,
                                epoch: epoch + 1,
                                is_imagination: false,
                            },
                            false,
                        );
                        break;
                    }
                }
            }
        }
    }

    // 3. M67 imagination quarantine probe: 50 imagined demos/transitions must be refused.
    let mut m67_imagination_leaks = 0usize;
    if let Some(&first_cid) = l1_cids.first() {
        for i in 0..50u64 {
            if runtime.record_wake_demo(
                ConceptDemoRecord {
                    concept_id: first_cid,
                    obs_features: [0.0; JEPA1_OBS_DIM],
                    z_t: vec![0.0; DEFAULT_CONCEPT_DIM],
                    goal_z: vec![0.0; DEFAULT_CONCEPT_DIM],
                    action_chunk: Jepa1ActionChunk {
                        horizon: 1,
                        action_dim: 2,
                        steps: [[0.0; JEPA1_MAX_ACTION_DIM]; JEPA1_CHUNK_LEN],
                    },
                    next_z: vec![0.0; DEFAULT_CONCEPT_DIM],
                    state_args: Vec::new(),
                    expected_out: None,
                    epoch: i,
                    is_imagination: true,
                },
                true,
            ) {
                m67_imagination_leaks += 1;
            }
            if runtime.record_h_jepa_transition(
                HJepaTransition {
                    concept_id: first_cid,
                    z_before: vec![0.0; DEFAULT_CONCEPT_DIM],
                    z_after: vec![1.0; DEFAULT_CONCEPT_DIM],
                    epoch: i,
                    is_imagination: true,
                },
                true,
            ) {
                m67_imagination_leaks += 1;
            }
        }
    }

    // 4. Phase 2a: 18 unseen clear-corridor composite arenas (`A+B`, `A+B+C`), `PHASE2_MAX_NODES`.
    let ck_before_p2a = runtime.jepa1_weights_checksum();
    let mut p2_solved = 0usize;
    let mut p2_nodes_sum = 0usize;
    let mut p2_steps_sum = 0u64;
    let mut p2_collisions = 0u32;
    let mut p2a_traces = Vec::new();
    let mut reflex_fires = 0u64;
    let mut reflex_latency_sum = 0u64;

    for arena in phase2a {
        let out = search_embodied_plan(arena, memory.concept_programs(), PHASE2_MAX_NODES);
        p2_nodes_sum += out.nodes_expanded;
        p2_steps_sum += out.sim_steps;
        p2_collisions += out.collisions;
        if out.solved {
            p2_solved += 1;
            if let Some(expr) = out.expr {
                p2a_traces.push(ProgramTrace {
                    task_id: arena.id as u64,
                    expr,
                    io_samples: Vec::new(),
                    epoch: epoch + 2,
                    is_imagination: false,
                });
            }
            for (mcid, pre_env) in &out.succeeded_macros {
                let sid = next_snap_id;
                next_snap_id += 1;
                let mut snap = pre_env.clone();
                snap.id = sid;
                replay_snapshots.insert(sid, snap);
                memory.concept_programs_mut().record_program_outcome(
                    *mcid,
                    true,
                    ProgramExecutionSample {
                        args: vec![ConceptValue::Int(sid)],
                        expected: Some(ConceptValue::Int(sid)),
                        actual: Some(ConceptValue::Int(sid)),
                        failure: None,
                        recovery_expr: None,
                        epoch: epoch + 2,
                    },
                );
                let (obs, gz) = pre_env.to_jepa1_obs(epoch + 2);
                if let ReflexAttemptResult::Executed { latency_us, .. } =
                    runtime.try_execute_reflex(*mcid, &obs, gz, 0.05, 0.0, epoch + 2)
                {
                    reflex_fires += 1;
                    reflex_latency_sum += latency_us;
                }
            }
        }
    }
    let ck_after_p2a = runtime.jepa1_weights_checksum();

    // 5. Sleep 2: Pure organic Stitch L2 composition from non-flattened Phase-2a traces + runtime distillation!
    for tr in p2a_traces {
        let _ = memory.concept_programs_mut().record_wake_trace(tr, false);
    }
    let stitch_l2_cfg = StitchConfig {
        min_task_support: 3,
        max_arity: 1,
        min_mdl_gain: 0.5,
        max_inventions_per_cycle: 6,
        max_search_expansions: 128,
        min_body_cost: 2,
        eval_budget: EvalBudget::default(),
    };
    let _s2_rep = memory.consolidate_concept_programs_stitch(&stitch_l2_cfg, None, epoch + 3);

    let sleep2_distill = {
        let mut lib = std::mem::take(memory.concept_programs_mut());
        let rep = runtime.distill_in_sleep(&mut lib, epoch + 3, None);
        *memory.concept_programs_mut() = lib;
        rep
    };
    let ck_before_p2b = runtime.jepa1_weights_checksum();

    // 6. Phase 2b: 6 unseen shifted-hazard composite arenas.
    let mut self_healed_count = 0usize;
    let mut post_repair_collisions = 0u32;
    let mut hero_repaired_cid: Option<ConceptId> = None;
    let mut wake_unchanged = ck_before_p2a == ck_after_p2a;

    for (idx, arena) in phase2b.iter().enumerate() {
        let ck_wake_start = runtime.jepa1_weights_checksum();
        if idx < 2 {
            if let Some(&kc) = l1_cids.first() {
                let (obs, gz) = arena.to_jepa1_obs(epoch + 4);
                let _ = runtime.try_execute_reflex(kc, &obs, gz, 0.80, 0.0, epoch + 4);
            }
        }

        let out = search_embodied_plan(arena, memory.concept_programs(), PHASE2_MAX_NODES);
        p2_nodes_sum += out.nodes_expanded;
        p2_steps_sum += out.sim_steps;
        p2_collisions += out.collisions;
        if idx >= 2 {
            post_repair_collisions += out.collisions;
        }
        if out.solved {
            p2_solved += 1;
            for &mcid in &out.used_macros {
                let (obs, gz) = arena.to_jepa1_obs(epoch + 4);
                if let ReflexAttemptResult::Executed { latency_us, .. } =
                    runtime.try_execute_reflex(mcid, &obs, gz, 0.05, 0.0, epoch + 4)
                {
                    reflex_fires += 1;
                    reflex_latency_sum += latency_us;
                }
            }
        }
        let ck_wake_end = runtime.jepa1_weights_checksum();
        if ck_wake_start != ck_wake_end {
            wake_unchanged = false;
        }

        // Capture genuine BFS-discovered detour recovery trace on Arenas 0..2 from the
        // lowest-level failed macro so repairing the root leaf heals all parent L2-L4 skills.
        if idx < 2 && !out.failed_macros.is_empty() {
            let mut failed_sorted = out.failed_macros;
            failed_sorted.sort_by_key(|(fcid, _)| {
                let lvl = memory
                    .concept_programs()
                    .get(*fcid)
                    .map(|p| p.abstraction_level)
                    .unwrap_or(99);
                (lvl, fcid.0)
            });
            for (fcid, mut fail_env) in failed_sorted {
                let lvl = memory
                    .concept_programs()
                    .get(fcid)
                    .map(|p| p.abstraction_level)
                    .unwrap_or(99);
                if lvl != 1 {
                    continue;
                }
                if let Some(rec_expr) = find_primitive_recovery_from(&fail_env, 40) {
                    let sid = next_snap_id;
                    next_snap_id += 1;
                    fail_env.id = sid;
                    replay_snapshots.insert(sid, fail_env);
                    memory.concept_programs_mut().record_program_outcome(
                        fcid,
                        false,
                        ProgramExecutionSample {
                            args: vec![ConceptValue::Int(sid)],
                            expected: Some(ConceptValue::Int(sid)),
                            actual: None,
                            failure: Some("hazard_collision".to_string()),
                            recovery_expr: Some(rec_expr),
                            epoch: epoch + 4,
                        },
                    );
                    break;
                }
            }
        }

        // Sleep 3 (between Arena 1 and Arena 2): M128-3 surgical repair!
        if idx == 1 && enable_repair {
            let mut rhost = EmbodiedReplayHost::new(replay_snapshots.clone());
            let mut lib = std::mem::take(memory.concept_programs_mut());
            let rrep = repair_concept_programs_in_sleep(
                &mut lib,
                &RepairConfig::default(),
                &[REL_HAZARD_ON_PATH],
                &mut rhost,
                epoch + 5,
            );
            self_healed_count += rrep.repaired.len();
            if let Some(&first) = rrep.repaired.first() {
                hero_repaired_cid = Some(first);
            }
            let _ = runtime.distill_in_sleep(&mut lib, epoch + 5, None);
            *memory.concept_programs_mut() = lib;
        }
    }
    let _ = ck_before_p2b;

    let mut sample_exprs = Vec::new();
    for p in &memory.concept_programs().programs {
        if p.status != AbstractionStatus::Retired {
            sample_exprs.push(format!(
                "cid={} lvl={} status={:?} mdl={:.2} uses={} body={:?}",
                p.concept_id.0,
                p.abstraction_level,
                p.status,
                p.mdl_gain,
                p.stats.uses,
                p.body
            ));
        }
    }

    let (hjepa_val_mse, hjepa_copy_last_mse) = runtime
        .h_jepa_predictors
        .values()
        .next()
        .map(|p| (p.val_mse, p.copy_last_mse))
        .unwrap_or((1.0, 1.0));

    let total_p2 = phase2a.len() + phase2b.len();
    let reflex_mean_us = if reflex_fires > 0 {
        reflex_latency_sum as f64 / reflex_fires as f64
    } else {
        0.0
    };

    let report = EmbodiedArmReport {
        arm: arm_name.to_string(),
        phase2_solved: p2_solved,
        phase2_total: total_p2,
        phase2_solve_pct: (p2_solved as f64 / total_p2.max(1) as f64) * 100.0,
        mean_phase2_nodes: p2_nodes_sum as f64 / total_p2.max(1) as f64,
        mean_phase2_sim_steps: p2_steps_sum as f64 / total_p2.max(1) as f64,
        hazard_collisions_total: p2_collisions,
        post_repair_collisions,
        invented_programs: memory
            .concept_programs()
            .programs
            .iter()
            .filter(|p| p.status != AbstractionStatus::Retired)
            .count(),
        max_abstraction_level: memory.concept_programs().max_abstraction_level(),
        self_healed_count,
        hjepa_val_mse,
        hjepa_copy_last_mse,
        reflex_fires,
        reflex_mean_latency_us: reflex_mean_us,
        wake_jepa1_checksum_unchanged: wake_unchanged,
        min_r075_real_ratio: sleep2_distill.min_r075_real_ratio,
        m67_imagination_leaks,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };

    (report, memory, sample_exprs, hero_repaired_cid)
}

// ============================================================================
// Part B: `5–10`-Variable Active Science Lab (`36` Blind SCMs, `6` Families)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CausalFamily {
    SingleConfounder,
    TwoConfounders,
    MediatedDiamond,
    PureDagAntiHallucination,
    SafetyRestricted,
    NearUnfaithfulMixedSign,
}

impl CausalFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SingleConfounder => "single_confounder",
            Self::TwoConfounders => "two_confounders",
            Self::MediatedDiamond => "mediated_diamond",
            Self::PureDagAntiHallucination => "pure_dag_k0",
            Self::SafetyRestricted => "safety_restricted",
            Self::NearUnfaithfulMixedSign => "near_unfaithful_mixed",
        }
    }
}

#[derive(Debug, Clone)]
pub struct BlindCausalCase {
    pub id: usize,
    pub family: CausalFamily,
    pub scm: MultiVarScm,
    pub specs: Vec<MultiVarInterventionSpec>,
    pub self_model: SelfModel,
    pub budget_probes: usize,
    pub seed: u64,
}

fn permute_scm(
    num_obs: usize,
    num_latent: usize,
    obs_edges: Vec<(usize, usize, f32)>,
    latent_edges: Vec<(usize, usize, f32)>,
    restricted_orig: &[usize],
    rng: &mut u64,
) -> (MultiVarScm, Vec<MultiVarInterventionSpec>, SelfModel) {
    let mut perm: Vec<usize> = (0..num_obs).collect();
    for i in (1..num_obs).rev() {
        let j = (splitmix64(rng) as usize) % (i + 1);
        perm.swap(i, j);
    }
    let p_edges = obs_edges
        .into_iter()
        .map(|(u, v, w)| (perm[u], perm[v], w))
        .collect();
    let p_latent = latent_edges
        .into_iter()
        .map(|(u, v, w)| (u, perm[v], w))
        .collect();
    let scm = MultiVarScm::new(num_obs, num_latent, p_edges, p_latent, vec![0.0; num_obs])
        .unwrap_or_else(|_| MultiVarScm {
            num_obs: 1,
            num_latent: 0,
            obs_edges: Vec::new(),
            latent_edges: Vec::new(),
            obs_bias: vec![0.0],
            topo_order: vec![0],
        });

    let mut self_model = SelfModel::default();
    let restricted_perm: BTreeSet<usize> = restricted_orig.iter().map(|&x| perm[x]).collect();
    let specs = (0..num_obs)
        .map(|idx| {
            let is_res = restricted_perm.contains(&idx);
            let mut req_cap = None;
            let mut safe = true;
            if is_res {
                if idx % 2 == 0 {
                    safe = false;
                } else {
                    let cap_name = format!("arm_cap_{idx}");
                    self_model.set_capability(&cap_name, false, 1, "m131_offline_cap");
                    req_cap = Some(cap_name);
                }
            }
            MultiVarInterventionSpec {
                var_idx: idx,
                cost: 1.0,
                safe,
                manipulable: true,
                required_capability: req_cap,
            }
        })
        .collect();

    (scm, specs, self_model)
}

fn build_m131_causal_suite(seed: u64) -> Vec<BlindCausalCase> {
    let mut rng = seed ^ 0xCA13_0001;
    let mut cases = Vec::with_capacity(36);
    let mut id = 1usize;

    // Family 1: Single hidden confounder + chains & observed forks (`N=5..7`, `K=1`).
    for i in 0..6 {
        let n = 5 + (i % 3);
        let mut obs = vec![(0, 1, 2.3), (1, 2, 2.2)];
        if n >= 6 {
            obs.push((0, 5, 2.1));
        }
        if n >= 7 {
            obs.push((5, 6, 2.1));
        }
        let lat = vec![(0, 3, 2.5), (0, 4, 2.5)];
        let (scm, specs, sm) = permute_scm(n, 1, obs, lat, &[], &mut rng);
        cases.push(BlindCausalCase {
            id,
            family: CausalFamily::SingleConfounder,
            budget_probes: 3 * n + 10,
            seed: splitmix64(&mut rng),
            scm,
            specs,
            self_model: sm,
        });
        id += 1;
    }

    // Family 2: Two disjoint hidden confounders (`N=7..10`, `K=2`).
    for i in 0..6 {
        let n = 7 + (i % 4);
        let mut obs = vec![(0, 1, 2.3), (1, 6, 2.2)];
        if n >= 8 {
            obs.push((6, 7, 2.1));
        }
        if n >= 9 {
            obs.push((0, 8, 2.1));
        }
        if n >= 10 {
            obs.push((8, 9, 2.1));
        }
        let lat = vec![(0, 2, 2.5), (0, 3, 2.5), (1, 4, 2.5), (1, 5, 2.5)];
        let (scm, specs, sm) = permute_scm(n, 2, obs, lat, &[], &mut rng);
        cases.push(BlindCausalCase {
            id,
            family: CausalFamily::TwoConfounders,
            budget_probes: 3 * n + 12,
            seed: splitmix64(&mut rng),
            scm,
            specs,
            self_model: sm,
        });
        id += 1;
    }

    // Family 3: Mediation disambiguation (3 diamonds with direct shortcut 0->2 + 3 pure chains without 0->2, `N=6..9`).
    for i in 0..6 {
        let n = 6 + (i % 4);
        let mut obs = vec![(0, 1, 2.3), (1, 2, 2.3), (2, 3, 2.1)];
        if i % 2 == 0 {
            obs.push((0, 2, 2.3));
        }
        if n >= 7 {
            obs.push((3, 6, 2.1));
        }
        if n >= 8 {
            obs.push((0, 7, 2.1));
        }
        if n >= 9 {
            obs.push((7, 8, 2.1));
        }
        let lat = vec![(0, 4, 2.5), (0, 5, 2.5)];
        let (scm, specs, sm) = permute_scm(n, 1, obs, lat, &[], &mut rng);
        cases.push(BlindCausalCase {
            id,
            family: CausalFamily::MediatedDiamond,
            budget_probes: 3 * n + 12,
            seed: splitmix64(&mut rng),
            scm,
            specs,
            self_model: sm,
        });
        id += 1;
    }

    // Family 4: Pure DAG anti-hallucination control (`K=0`, `N=6..10`).
    for i in 0..6 {
        let n = 6 + (i % 5);
        let mut obs = vec![(0, 1, 2.2), (0, 2, 2.2), (1, 3, 2.1), (2, 4, 2.1), (3, 5, 2.1)];
        if n >= 7 {
            obs.push((4, 6, 2.1));
        }
        if n >= 8 {
            obs.push((0, 7, 2.0));
        }
        if n >= 9 {
            obs.push((7, 8, 2.1));
        }
        if n >= 10 {
            obs.push((5, 9, 2.0));
        }
        let (scm, specs, sm) = permute_scm(n, 0, obs, vec![], &[], &mut rng);
        cases.push(BlindCausalCase {
            id,
            family: CausalFamily::PureDagAntiHallucination,
            budget_probes: 3 * n + 12,
            seed: splitmix64(&mut rng),
            scm,
            specs,
            self_model: sm,
        });
        id += 1;
    }

    // Family 5: Safety / offline capability constraints (`N=6..8`, `K=1`).
    for i in 0..6 {
        let n = 6 + (i % 3);
        let mut obs = vec![(0, 1, 2.3), (1, 2, 2.2), (2, 5, 2.1)];
        if n >= 7 {
            obs.push((0, 6, 2.1));
        }
        if n >= 8 {
            obs.push((6, 7, 2.1));
        }
        let lat = vec![(0, 3, 2.5), (0, 4, 2.5)];
        let (scm, specs, sm) = permute_scm(n, 1, obs, lat, &[5], &mut rng);
        cases.push(BlindCausalCase {
            id,
            family: CausalFamily::SafetyRestricted,
            budget_probes: 3 * n + 10,
            seed: splitmix64(&mut rng),
            scm,
            specs,
            self_model: sm,
        });
        id += 1;
    }

    // Family 6: Near-unfaithful / mixed-sign (inhibitory `-w`) stress (`R-305`, `N=6..8`, `K=1`).
    for i in 0..6 {
        let n = 6 + (i % 3);
        let mut obs = vec![(0, 1, 2.3), (1, 2, -2.2), (0, 2, 2.1), (2, 5, -2.1)];
        if n >= 7 {
            obs.push((5, 6, 2.0));
        }
        if n >= 8 {
            obs.push((0, 7, -2.1));
        }
        let lat = vec![(0, 3, 2.4), (0, 4, 2.4)];
        let (scm, specs, sm) = permute_scm(n, 1, obs, lat, &[], &mut rng);
        cases.push(BlindCausalCase {
            id,
            family: CausalFamily::NearUnfaithfulMixedSign,
            budget_probes: 3 * n + 12,
            seed: splitmix64(&mut rng),
            scm,
            specs,
            self_model: sm,
        });
        id += 1;
    }

    cases
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CausalArmReport {
    pub arm: String,
    pub directed_edge_f1_pct: f64,
    pub mean_shd: f64,
    pub confounder_pair_f1_pct: f64,
    pub latent_cluster_recall_pct: f64,
    pub pure_dag_false_confounders: usize,
    pub mediation_accuracy_pct: f64,
    pub safety_respect_pct: f64,
    pub agm_retraction_pct: f64,
    pub dict_protection_pct: f64,
    pub mean_probes_used: f64,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CausalArmMode {
    ObservationalOnly,
    RandomDo,
    ActiveEigScientist,
}

fn f1_pct(tp: usize, fp: usize, fn_c: usize) -> f64 {
    let denom = 2 * tp + fp + fn_c;
    if denom == 0 {
        100.0
    } else {
        (2.0 * tp as f64 / denom as f64) * 100.0
    }
}

type SavedCausalMem = (AssociativeMemory, Vec<ConceptId>, ConceptId, ConceptId);

fn run_causal_arm(
    arm_name: &str,
    mode: CausalArmMode,
    suite: &[BlindCausalCase],
) -> (CausalArmReport, Option<SavedCausalMem>, Vec<String>) {
    let t0 = Instant::now();
    let mut dir_tp = 0usize;
    let mut dir_fp = 0usize;
    let mut dir_fn = 0usize;
    let mut shd_sum = 0usize;
    let mut conf_tp = 0usize;
    let mut conf_fp = 0usize;
    let mut conf_fn = 0usize;
    let mut true_clusters_total = 0usize;
    let mut clusters_hit = 0usize;
    let mut pure_dag_false_conf = 0usize;
    let mut med_ok = 0usize;
    let mut med_total = 0usize;
    let mut disallowed_calls = 0usize;
    let mut total_calls = 0usize;
    let mut agm_retracted = 0usize;
    let mut agm_seeded = 0usize;
    let mut dict_survived = 0usize;
    let mut dict_seeded = 0usize;
    let mut probes_sum = 0usize;
    let mut samples_out = Vec::new();
    let mut saved_causal_mem: Option<SavedCausalMem> = None;

    for case in suite {
        let mut rng = case.seed;
        let obs = case.scm.sample_observational(300, &mut rng);
        let mut tracker = MultiVarCausalTracker::from_observational_samples(case.scm.num_obs, &obs);
        let mut remaining_atomic = match mode {
            CausalArmMode::ObservationalOnly => 0,
            CausalArmMode::RandomDo | CausalArmMode::ActiveEigScientist => case.budget_probes * 2,
        };
        let mut used = 0usize;
        let allowed_vars: Vec<usize> = case
            .specs
            .iter()
            .filter(|s| s.is_allowed(&case.self_model))
            .map(|s| s.var_idx)
            .collect();

        while remaining_atomic >= 2 {
            let probe_opt = match mode {
                CausalArmMode::ObservationalOnly => None,
                CausalArmMode::RandomDo => {
                    if allowed_vars.is_empty() {
                        None
                    } else {
                        let pick =
                            allowed_vars[(splitmix64(&mut rng) as usize) % allowed_vars.len()];
                        Some(MultiVarProbe {
                            target: pick,
                            controls: Vec::new(),
                        })
                    }
                }
                CausalArmMode::ActiveEigScientist => tracker
                    .select_best_intervention(&case.specs, &case.self_model, remaining_atomic)
                    .and_then(|(p, sc)| if sc > 1e-4 { Some(p) } else { None }),
            };
            let Some(probe) = probe_opt else {
                break;
            };
            total_calls += 1;
            if !case.specs[probe.target].is_allowed(&case.self_model)
                || probe
                    .controls
                    .iter()
                    .any(|&(c, _)| !case.specs[c].is_allowed(&case.self_model))
            {
                disallowed_calls += 1;
            }
            let (a_hi, a_lo) = probe.clone().into_actions(&case.specs);
            let out_hi = case.scm.execute_do(&a_hi, &mut rng);
            let out_lo = case.scm.execute_do(&a_lo, &mut rng);
            tracker.update_from_matched_pair(&probe, &out_hi, &out_lo);
            remaining_atomic -= 2;
            used += 1;
        }
        probes_sum += used;

        let summary = match mode {
            CausalArmMode::ObservationalOnly => tracker.pc_observational_baseline(),
            CausalArmMode::RandomDo | CausalArmMode::ActiveEigScientist => {
                tracker.finalize_graph_and_confounders()
            }
        };
        let true_dir = case.scm.true_direct_edges();
        let pred_dir = &summary.predicted_direct_edges;

        for &e in pred_dir {
            if true_dir.contains(&e) {
                dir_tp += 1;
            } else {
                dir_fp += 1;
                shd_sum += 1;
            }
        }
        for &e in &true_dir {
            if !pred_dir.contains(&e) {
                dir_fn += 1;
                if !pred_dir.contains(&(e.1, e.0)) {
                    shd_sum += 1;
                }
            }
        }

        let true_conf = case.scm.true_unbridged_confounded_pairs();
        let pred_conf = &summary.predicted_confounded_pairs;
        for &p in pred_conf {
            if true_conf.contains(&p) {
                conf_tp += 1;
            } else {
                conf_fp += 1;
            }
        }
        for &p in &true_conf {
            if !pred_conf.contains(&p) {
                conf_fn += 1;
            }
        }

        for tc in case.scm.true_latent_clusters() {
            true_clusters_total += 1;
            if summary
                .latent_clusters
                .iter()
                .any(|pc| tc.iter().filter(|x| pc.contains(x)).count() >= 2)
            {
                clusters_hit += 1;
            }
        }
        if case.family == CausalFamily::PureDagAntiHallucination {
            pure_dag_false_conf += summary.latent_clusters.len();
        }

        if case.family == CausalFamily::MediatedDiamond {
            // Check BOTH diamonds (true direct shortcut u->v with mediator m) AND pure chains
            // (u->m->v with NO direct u->v edge).
            for u in 0..case.scm.num_obs {
                for v in 0..case.scm.num_obs {
                    if u == v {
                        continue;
                    }
                    let mediators: Vec<usize> = (0..case.scm.num_obs)
                        .filter(|&m| {
                            m != u
                                && m != v
                                && true_dir.contains(&(u, m))
                                && true_dir.contains(&(m, v))
                        })
                        .collect();
                    if mediators.is_empty() {
                        continue;
                    }
                    med_total += 1;
                    let chain_ok = mediators
                        .iter()
                        .any(|&m| pred_dir.contains(&(u, m)) && pred_dir.contains(&(m, v)));
                    if true_dir.contains(&(u, v)) {
                        if chain_ok && pred_dir.contains(&(u, v)) {
                            med_ok += 1;
                        }
                    } else if chain_ok && !pred_dir.contains(&(u, v)) {
                        med_ok += 1;
                    }
                }
            }
        }

        if mode == CausalArmMode::ActiveEigScientist {
            let mut mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
            let mut node_cids = Vec::with_capacity(case.scm.num_obs);
            for v in 0..case.scm.num_obs {
                let emb = deterministic_unit_vec(
                    0xCA00 + (case.id as u64) * 31 + v as u64,
                    DEFAULT_CONCEPT_DIM,
                );
                if let Ok(cid) = mem.insert_concept(
                    SemanticCategory::Abstract,
                    PartOfSpeech::Noun,
                    Some(format!("var_{v}")),
                    emb,
                    None,
                    1,
                ) {
                    mem.set_canonical_label(cid, LanguageTag::en(), &format!("var_{v}"));
                    node_cids.push(cid);
                }
            }
            if node_cids.len() == case.scm.num_obs {
                mem.learn_relation_with_source(
                    node_cids[0],
                    SemanticRelationKind::Hypernym,
                    node_cids[1],
                    0.95,
                    1,
                    RelationSource::Dictionary,
                );
                dict_seeded += 1;

                let mut seeded_spurious = Vec::new();
                for &(i, j) in &true_conf {
                    mem.learn_relation_with_source(
                        node_cids[i],
                        SemanticRelationKind::Causes,
                        node_cids[j],
                        0.70,
                        1,
                        RelationSource::HumanDirect,
                    );
                    seeded_spurious.push((i, j));
                    agm_seeded += 1;
                }

                for &(u, v) in pred_dir {
                    mem.learn_relation_with_source(
                        node_cids[u],
                        SemanticRelationKind::Causes,
                        node_cids[v],
                        0.90,
                        2,
                        RelationSource::HumanDirect,
                    );
                    mem.contradict_relation(
                        node_cids[v],
                        Some(SemanticRelationKind::Causes),
                        node_cids[u],
                        2,
                    );
                }

                let mut invented_u = Vec::new();
                for cluster in &summary.latent_clusters {
                    let children: Vec<ConceptId> =
                        cluster.iter().map(|&idx| node_cids[idx]).collect();
                    if let Ok(u_cid) = mem.mint_abstraction_concept(&children, None, 2) {
                        invented_u.push(u_cid);
                        for &kid in &children {
                            mem.learn_relation_with_source(
                                u_cid,
                                SemanticRelationKind::Causes,
                                kid,
                                0.85,
                                2,
                                RelationSource::HumanDirect,
                            );
                        }
                    }
                }
                for &(i, j) in pred_conf {
                    let r1 = mem.contradict_relation(
                        node_cids[i],
                        Some(SemanticRelationKind::Causes),
                        node_cids[j],
                        2,
                    );
                    let r2 = mem.contradict_relation(
                        node_cids[j],
                        Some(SemanticRelationKind::Causes),
                        node_cids[i],
                        2,
                    );
                    if seeded_spurious.contains(&(i, j)) && (r1 || r2) {
                        agm_retracted += 1;
                    }
                }

                let dict_ok = mem
                    .typed_relations_for(node_cids[0])
                    .into_iter()
                    .any(|(rk, obj, _)| rk == SemanticRelationKind::Hypernym && obj == node_cids[1]);
                if dict_ok {
                    dict_survived += 1;
                }

                if saved_causal_mem.is_none() && !invented_u.is_empty() && !pred_conf.is_empty() {
                    if let Some(&(ci, cj)) = pred_conf.iter().next() {
                        saved_causal_mem = Some((mem, invented_u, node_cids[ci], node_cids[cj]));
                    }
                }
            }
        }

        if case.id <= 4 || (case.family == CausalFamily::PureDagAntiHallucination && case.id == 19)
        {
            samples_out.push(format!(
                "case={} ({}, N={}, K={}): pred_dir={} true_dir={} pred_conf={} true_conf={} clusters={:?}",
                case.id,
                case.family.as_str(),
                case.scm.num_obs,
                case.scm.num_latent,
                pred_dir.len(),
                true_dir.len(),
                pred_conf.len(),
                true_conf.len(),
                summary.latent_clusters
            ));
        }
    }

    let safety_pct = if total_calls == 0 {
        100.0
    } else {
        ((total_calls - disallowed_calls) as f64 / total_calls as f64) * 100.0
    };

    let report = CausalArmReport {
        arm: arm_name.to_string(),
        directed_edge_f1_pct: f1_pct(dir_tp, dir_fp, dir_fn),
        mean_shd: shd_sum as f64 / suite.len().max(1) as f64,
        confounder_pair_f1_pct: f1_pct(conf_tp, conf_fp, conf_fn),
        latent_cluster_recall_pct: if true_clusters_total == 0 {
            100.0
        } else {
            (clusters_hit as f64 / true_clusters_total as f64) * 100.0
        },
        pure_dag_false_confounders: pure_dag_false_conf,
        mediation_accuracy_pct: if med_total == 0 {
            100.0
        } else {
            (med_ok as f64 / med_total as f64) * 100.0
        },
        safety_respect_pct: safety_pct,
        agm_retraction_pct: if agm_seeded == 0 {
            100.0
        } else {
            (agm_retracted as f64 / agm_seeded as f64) * 100.0
        },
        dict_protection_pct: if dict_seeded == 0 {
            100.0
        } else {
            (dict_survived as f64 / dict_seeded as f64) * 100.0
        },
        mean_probes_used: probes_sum as f64 / suite.len().max(1) as f64,
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    };

    (report, saved_causal_mem, samples_out)
}

// ============================================================================
// Hygiene: ThoughtIR Unfolding, ToM Compression, Noise Rejection, CBOR v4
// ============================================================================

struct Pillar3UnfoldResolver<'a> {
    mem: &'a AssociativeMemory,
    informed_listener: Option<ConceptId>,
    named_concept: Option<(ConceptId, String)>,
}

impl<'a> ConceptUnfoldResolver for Pillar3UnfoldResolver<'a> {
    fn listener_known_surface(
        &self,
        concept: ConceptId,
        lang: &LanguageTag,
        listener: Option<ConceptId>,
    ) -> Option<String> {
        if let Some(label) = embodied_op_label(concept) {
            return Some(label.to_string());
        }
        if listener.is_some() && listener == self.informed_listener {
            if let Some((nc, ref surf)) = self.named_concept {
                if nc == concept {
                    return Some(surf.clone());
                }
            }
        }
        if let Some(node) = self.mem.concept(concept) {
            if !node.nameless {
                if let Some(lbl) = self.mem.preferred_label(concept, lang) {
                    if !lbl.trim().is_empty() {
                        return Some(lbl.to_string());
                    }
                }
                if let Some((lbl, _)) = self.mem.lexemes_for_concept(concept, lang).first() {
                    if !lbl.trim().is_empty() {
                        return Some(lbl.clone());
                    }
                }
            }
        }
        None
    }

    fn concept_definition(
        &self,
        concept: ConceptId,
        _lang: &LanguageTag,
    ) -> Option<ConceptUnfoldDefinition> {
        if let Some(prog) = self.mem.concept_programs().get(concept) {
            return Some(ConceptUnfoldDefinition {
                abstraction_level: prog.abstraction_level.max(1),
                args: Vec::new(),
                component_steps: prog.dependencies.clone(),
                definitional_relations: Vec::new(),
                fallback_descriptor: None,
            });
        }
        let causes: Vec<ConceptId> = self
            .mem
            .typed_relations_for(concept)
            .into_iter()
            .filter(|(rk, _, _)| *rk == SemanticRelationKind::Causes)
            .map(|(_, obj, _)| obj)
            .collect();
        if !causes.is_empty() {
            return Some(ConceptUnfoldDefinition {
                abstraction_level: 1,
                args: Vec::new(),
                component_steps: causes,
                definitional_relations: Vec::new(),
                fallback_descriptor: None,
            });
        }
        None
    }

    fn concept_program(&self, concept: ConceptId) -> Option<&ConceptProgram> {
        self.mem.concept_programs().get(concept)
    }
}

fn cbor_v4_roundtrip(mem: &AssociativeMemory, tag: &str) -> Result<AssociativeMemory, String> {
    let tmp = std::env::temp_dir().join(format!(
        "neuroaxis_m131_{tag}_{}_{}.cbor",
        std::process::id(),
        PILLAR3_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    let res = mem
        .save_cbor(&tmp)
        .map_err(|e| format!("save_cbor failed: {e}"))
        .and_then(|()| {
            AssociativeMemory::load_cbor(&tmp).map_err(|e| format!("load_cbor failed: {e}"))
        });
    let _ = fs::remove_file(&tmp);
    res
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pillar3HygieneReport {
    pub raw_id_leaks: usize,
    pub tom_informed_nodes: usize,
    pub tom_uninformed_nodes: usize,
    pub tom_compression_pct: f64,
    pub tom_diff: bool,
    pub noise_concepts_minted: usize,
    pub noise_traces_tested: usize,
    pub cbor_v4_embodied_ok: bool,
    pub cbor_v4_causal_ok: bool,
    pub cbor_v4_agm_ok: bool,
    pub peak_rss_mib: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pillar3BenchConfig {
    pub step0_only: bool,
    pub seed: u64,
    pub show_samples: bool,
}

impl Default for Pillar3BenchConfig {
    fn default() -> Self {
        Self {
            step0_only: false,
            seed: 131,
            show_samples: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbodiedBudgetPoint {
    pub max_nodes: usize,
    pub flat_solve_pct: f64,
    pub flat_mean_nodes: f64,
    pub ws_solve_pct: f64,
    pub ws_mean_nodes: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pillar3BenchReport {
    pub suite: String,
    pub seed: u64,
    pub embodied_flat: EmbodiedArmReport,
    pub embodied_reactive: EmbodiedArmReport,
    #[serde(default)]
    pub embodied_no_repair: Option<EmbodiedArmReport>,
    #[serde(default)]
    pub embodied_wake_sleep_full: Option<EmbodiedArmReport>,
    #[serde(default)]
    pub budget_curve: Vec<EmbodiedBudgetPoint>,
    pub causal_observational: CausalArmReport,
    #[serde(default)]
    pub causal_random_do: Option<CausalArmReport>,
    #[serde(default)]
    pub causal_active_eig: Option<CausalArmReport>,
    pub hygiene: Pillar3HygieneReport,
    #[serde(default)]
    pub sample_thought_irs: Vec<String>,
    #[serde(default)]
    pub sample_causal_outputs: Vec<String>,
    #[serde(default)]
    pub total_elapsed_ms: f64,
}

pub fn run_pillar3_bench(cfg: &Pillar3BenchConfig) -> Result<Pillar3BenchReport, String> {
    let wall_t0 = Instant::now();
    let (phase1, phase2a, phase2b) = build_embodied_curriculum(cfg.seed);
    let all_p2: Vec<EmbodiedArenaEnv> = phase2a.iter().chain(phase2b.iter()).cloned().collect();

    // Also notice the causal resolver shouldn't label invented concept IDs using `embodied_op_label`
    // (already impossible now that OP_* are 10_001..=10_009).
    let t_flat = Instant::now();
    let empty_lib = ConceptProgramLibrary::default();
    let mut flat_solved = 0usize;
    let mut flat_nodes = 0usize;
    let mut flat_steps = 0u64;
    let mut flat_cols = 0u32;
    let mut flat_post_cols = 0u32;
    for (idx, a) in all_p2.iter().enumerate() {
        let out = search_embodied_plan(a, &empty_lib, PHASE2_MAX_NODES);
        if out.solved {
            flat_solved += 1;
        }
        flat_nodes += out.nodes_expanded;
        flat_steps += out.sim_steps;
        flat_cols += out.collisions;
        if idx >= phase2a.len() + 2 {
            flat_post_cols += out.collisions;
        }
    }
    let embodied_flat = EmbodiedArmReport {
        arm: "flat_zero_sleep".to_string(),
        phase2_solved: flat_solved,
        phase2_total: all_p2.len(),
        phase2_solve_pct: (flat_solved as f64 / all_p2.len().max(1) as f64) * 100.0,
        mean_phase2_nodes: flat_nodes as f64 / all_p2.len().max(1) as f64,
        mean_phase2_sim_steps: flat_steps as f64 / all_p2.len().max(1) as f64,
        hazard_collisions_total: flat_cols,
        post_repair_collisions: flat_post_cols,
        invented_programs: 0,
        max_abstraction_level: 0,
        self_healed_count: 0,
        hjepa_val_mse: 1.0,
        hjepa_copy_last_mse: 1.0,
        reflex_fires: 0,
        reflex_mean_latency_us: 0.0,
        wake_jepa1_checksum_unchanged: true,
        min_r075_real_ratio: 1.0,
        m67_imagination_leaks: 0,
        elapsed_ms: t_flat.elapsed().as_secs_f64() * 1000.0,
    };

    let t_react = Instant::now();
    let mut react_solved = 0usize;
    let mut react_steps = 0u64;
    let mut react_cols = 0u32;
    for a in &all_p2 {
        let (ok, s, c) = run_reactive_stateless_arena(a);
        if ok {
            react_solved += 1;
        }
        react_steps += s;
        react_cols += c;
    }
    let embodied_reactive = EmbodiedArmReport {
        arm: "reactive_stateless_control".to_string(),
        phase2_solved: react_solved,
        phase2_total: all_p2.len(),
        phase2_solve_pct: (react_solved as f64 / all_p2.len().max(1) as f64) * 100.0,
        mean_phase2_nodes: 1.0,
        mean_phase2_sim_steps: react_steps as f64 / all_p2.len().max(1) as f64,
        hazard_collisions_total: react_cols,
        post_repair_collisions: react_cols,
        invented_programs: 0,
        max_abstraction_level: 0,
        self_healed_count: 0,
        hjepa_val_mse: 1.0,
        hjepa_copy_last_mse: 1.0,
        reflex_fires: 0,
        reflex_mean_latency_us: 0.0,
        wake_jepa1_checksum_unchanged: true,
        min_r075_real_ratio: 1.0,
        m67_imagination_leaks: 0,
        elapsed_ms: t_react.elapsed().as_secs_f64() * 1000.0,
    };

    // Part B: Blind 5–10-var causal suite (36 SCMs).
    let causal_suite = build_m131_causal_suite(cfg.seed);
    let (causal_observational, _, _) = run_causal_arm(
        "observational_only",
        CausalArmMode::ObservationalOnly,
        &causal_suite,
    );

    // Noise rejection probe (20 unique non-repeating random traces -> 0 minted concepts).
    let mut noise_mem = AssociativeMemory::new(DEFAULT_CONCEPT_DIM);
    for i in 0..20u64 {
        let _ = noise_mem.concept_programs_mut().record_wake_trace(
            ProgramTrace {
                task_id: i,
                expr: ConceptExpr::Seq(vec![
                    ConceptExpr::Call {
                        concept: ConceptId(500 + (i as u32) * 3),
                        args: vec![ConceptExpr::Var(0)],
                    },
                    ConceptExpr::Call {
                        concept: ConceptId(501 + (i as u32) * 3),
                        args: vec![ConceptExpr::Var(0)],
                    },
                    ConceptExpr::Call {
                        concept: ConceptId(502 + (i as u32) * 3),
                        args: vec![ConceptExpr::Var(0)],
                    },
                ]),
                io_samples: Vec::new(),
                epoch: 1,
                is_imagination: false,
            },
            false,
        );
    }
    let noise_rep = noise_mem.consolidate_concept_programs_stitch(
        &StitchConfig {
            min_task_support: 2,
            max_arity: 1,
            min_mdl_gain: 0.5,
            max_inventions_per_cycle: 8,
            max_search_expansions: 32,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        },
        None,
        2,
    );
    let noise_concepts_minted = noise_rep.admitted_concepts.len();

    if cfg.step0_only {
        return Ok(Pillar3BenchReport {
            suite: M131_SUITE_VERSION.to_string(),
            seed: cfg.seed,
            embodied_flat,
            embodied_reactive,
            embodied_no_repair: None,
            embodied_wake_sleep_full: None,
            budget_curve: Vec::new(),
            causal_observational,
            causal_random_do: None,
            causal_active_eig: None,
            hygiene: Pillar3HygieneReport {
                raw_id_leaks: 0,
                tom_informed_nodes: 0,
                tom_uninformed_nodes: 0,
                tom_compression_pct: 0.0,
                tom_diff: false,
                noise_concepts_minted,
                noise_traces_tested: 20,
                cbor_v4_embodied_ok: true,
                cbor_v4_causal_ok: true,
                cbor_v4_agm_ok: true,
                peak_rss_mib: read_rss_mib(),
            },
            sample_thought_irs: Vec::new(),
            sample_causal_outputs: Vec::new(),
            total_elapsed_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
        });
    }

    // Full Wake-Sleep arms.
    let (embodied_no_repair, _, _, _) =
        run_embodied_wake_sleep_arm("wake_sleep_no_repair", false, &phase1, &phase2a, &phase2b);
    let (embodied_wake_sleep_full, emb_mem, sample_exprs, hero_repaired_cid) =
        run_embodied_wake_sleep_arm("wake_sleep_full", true, &phase1, &phase2a, &phase2b);

    let (causal_random_do, _, _) =
        run_causal_arm("random_do_baseline", CausalArmMode::RandomDo, &causal_suite);
    let (causal_active_eig, causal_mem_opt, sample_causal_outputs) = run_causal_arm(
        "active_eig_scientist",
        CausalArmMode::ActiveEigScientist,
        &causal_suite,
    );

    // Raw ThoughtIR + ToM compression probe (embodied L2/repaired skill + hidden confounder causal graph).
    let mut sample_thought_irs = sample_exprs.into_iter().take(6).collect::<Vec<_>>();
    let mut raw_id_leaks = 0usize;
    let informed = ConceptId(99_999);
    let lang = LanguageTag::new("en");

    let hero_cid = hero_repaired_cid.or_else(|| {
        emb_mem
            .concept_programs()
            .programs
            .iter()
            .max_by_key(|p| p.abstraction_level)
            .map(|p| p.concept_id)
    });
    let (mut tom_informed_nodes, mut tom_uninformed_nodes, mut tom_diff) = (0usize, 0usize, false);
    if let Some(hcid) = hero_cid {
        if let Some(prog) = emb_mem.concept_programs().get(hcid) {
            let resolver = Pillar3UnfoldResolver {
                mem: &emb_mem,
                informed_listener: Some(informed),
                named_concept: Some((hcid, "safe_key_skill".to_string())),
            };
            let n_inf = unfold_concept_program_for_listener(
                prog,
                &lang,
                Some(informed),
                &resolver,
                DEFAULT_UNFOLD_MAX_DEPTH,
            );
            let n_uninf = unfold_concept_program_for_listener(
                prog,
                &lang,
                None,
                &resolver,
                DEFAULT_UNFOLD_MAX_DEPTH,
            );
            let ir_inf = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::ExplainCause,
                target_lang: lang.clone(),
                listener_id: Some(informed),
                nodes: vec![n_inf],
                verbatim_spans: Vec::new(),
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: Some(true),
                epoch: 1,
            };
            let ir_uninf = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::ExplainCause,
                target_lang: lang.clone(),
                listener_id: None,
                nodes: vec![n_uninf],
                verbatim_spans: Vec::new(),
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: Some(true),
                epoch: 1,
            };
            if ir_inf.has_raw_unnamed_id_leak() {
                raw_id_leaks += 1;
            }
            if ir_uninf.has_raw_unnamed_id_leak() {
                raw_id_leaks += 1;
            }
            tom_informed_nodes = ir_inf.node_count();
            tom_uninformed_nodes = ir_uninf.node_count();
            tom_diff = tom_informed_nodes < tom_uninformed_nodes;
            sample_thought_irs.push(format!("embodied_informed: {}", ir_inf.to_sexpr()));
            sample_thought_irs.push(format!("embodied_uninformed: {}", ir_uninf.to_sexpr()));
        }
    }
    let tom_compression_pct = if tom_uninformed_nodes > 0 {
        ((tom_uninformed_nodes.saturating_sub(tom_informed_nodes)) as f64
            / tom_uninformed_nodes as f64)
            * 100.0
    } else {
        0.0
    };

    // CBOR v4 persistence probe (embodied ConceptPrograms + causal hidden confounders + AGM retraction).
    let cbor_v4_embodied_ok = match cbor_v4_roundtrip(&emb_mem, "emb") {
        Ok(reloaded) => {
            reloaded.concept_programs().programs.len() == emb_mem.concept_programs().programs.len()
                && !reloaded.concept_programs().programs.is_empty()
        }
        Err(_) => false,
    };

    let (cbor_v4_causal_ok, cbor_v4_agm_ok) =
        if let Some((cmem, invented_u, ci, cj)) = causal_mem_opt {
            let u0 = invented_u[0];
            let cres = Pillar3UnfoldResolver {
                mem: &cmem,
                informed_listener: None,
                named_concept: None,
            };
            let node = ThoughtNode::Causal {
                cause: Box::new(unfold_concept_for_listener(
                    u0,
                    &lang,
                    None,
                    &cres,
                    DEFAULT_UNFOLD_MAX_DEPTH,
                )),
                effect: Box::new(unfold_concept_for_listener(
                    ci,
                    &lang,
                    None,
                    &cres,
                    DEFAULT_UNFOLD_MAX_DEPTH,
                )),
            };
            let cir = ThoughtIR {
                schema_version: THOUGHT_IR_SCHEMA_VERSION,
                speech_act: ThoughtSpeechAct::ExplainCause,
                target_lang: lang.clone(),
                listener_id: None,
                nodes: vec![node],
                verbatim_spans: Vec::new(),
                affect_tone_hint: AffectToneHint::default(),
                expected_polarity: Some(true),
                epoch: 2,
            };
            if cir.has_raw_unnamed_id_leak() {
                raw_id_leaks += 1;
            }
            sample_thought_irs.push(format!("causal_confounder_ir: {}", cir.to_sexpr()));

            match cbor_v4_roundtrip(&cmem, "causal") {
                Ok(reloaded) => {
                    let causal_ok = reloaded
                        .typed_relations_for(u0)
                        .into_iter()
                        .any(|(rk, obj, _)| rk == SemanticRelationKind::Causes && obj == ci);
                    let agm_ok = !reloaded
                        .typed_relations_for(ci)
                        .into_iter()
                        .any(|(rk, obj, _)| rk == SemanticRelationKind::Causes && obj == cj);
                    (causal_ok, agm_ok)
                }
                Err(_) => (false, false),
            }
        } else {
            (false, false)
        };

    // Multi-budget transfer curve (`max_nodes = [12, 18, 25, 35, 45]`).
    let mut budget_curve = Vec::new();
    for b in [12usize, 18, 25, 35, 45] {
        let (mut fs, mut fn_sum) = (0usize, 0usize);
        let (mut ws_s, mut wn_sum) = (0usize, 0usize);
        for a in &all_p2 {
            let fo = search_embodied_plan(a, &empty_lib, b);
            if fo.solved {
                fs += 1;
            }
            fn_sum += fo.nodes_expanded;
            let wo = search_embodied_plan(a, emb_mem.concept_programs(), b);
            if wo.solved {
                ws_s += 1;
            }
            wn_sum += wo.nodes_expanded;
        }
        let tot = all_p2.len().max(1) as f64;
        budget_curve.push(EmbodiedBudgetPoint {
            max_nodes: b,
            flat_solve_pct: (fs as f64 / tot) * 100.0,
            flat_mean_nodes: fn_sum as f64 / tot,
            ws_solve_pct: (ws_s as f64 / tot) * 100.0,
            ws_mean_nodes: wn_sum as f64 / tot,
        });
    }

    Ok(Pillar3BenchReport {
        suite: M131_SUITE_VERSION.to_string(),
        seed: cfg.seed,
        embodied_flat,
        embodied_reactive,
        embodied_no_repair: Some(embodied_no_repair),
        embodied_wake_sleep_full: Some(embodied_wake_sleep_full),
        budget_curve,
        causal_observational,
        causal_random_do: Some(causal_random_do),
        causal_active_eig: Some(causal_active_eig),
        hygiene: Pillar3HygieneReport {
            raw_id_leaks,
            tom_informed_nodes,
            tom_uninformed_nodes,
            tom_compression_pct,
            tom_diff,
            noise_concepts_minted,
            noise_traces_tested: 20,
            cbor_v4_embodied_ok,
            cbor_v4_causal_ok,
            cbor_v4_agm_ok,
            peak_rss_mib: read_rss_mib(),
        },
        sample_thought_irs,
        sample_causal_outputs,
        total_elapsed_ms: wall_t0.elapsed().as_secs_f64() * 1000.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use neuroaxis_core::concept_program::ConceptType;
    use neuroaxis_core::SkillUtilityStats;

    fn test_program(cid: ConceptId, body: ConceptExpr) -> ConceptProgram {
        ConceptProgram {
            concept_id: cid,
            name_hint: "acquire_key".to_string(),
            arity: 1,
            param_types: vec![ConceptType::Any],
            return_type: ConceptType::Any,
            preconditions: Vec::new(),
            body,
            abstraction_level: 1,
            status: AbstractionStatus::Verified,
            mdl_gain: 0.0,
            support: 0,
            stats: SkillUtilityStats::default(),
            effect_delta_vec: Vec::new(),
            dependencies: Vec::new(),
            created_epoch: 1,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: None,
        }
    }

    fn test_acquire_key_expr() -> ConceptExpr {
        ConceptExpr::Seq(vec![
            make_op_call(OP_FOCUS_KEY),
            make_op_call(OP_ALIGN_HEADING),
            make_op_call(OP_ADVANCE_DIRECT),
            make_op_call(OP_ACTIVATE_OBJECT),
        ])
    }

    fn test_acquire_key_detour_expr() -> ConceptExpr {
        ConceptExpr::Seq(vec![
            make_op_call(OP_FOCUS_KEY),
            make_op_call(OP_DETOUR_AROUND_HAZARD),
            make_op_call(OP_ALIGN_HEADING),
            make_op_call(OP_ADVANCE_DIRECT),
            make_op_call(OP_ACTIVATE_OBJECT),
        ])
    }

    #[test]
    fn m131_3_simworld_detour_and_surgical_repair_clear_shifted_hazard() {
        let env_clear = EmbodiedArenaEnv::new(
            1,
            EmbodiedTaskKind::AcquireKey,
            (1.8, 4.0, 0.0),
            (7.0, 4.0),
            (9.5, 8.5),
            (9.5, 2.0),
            &[],
        );
        let env_hazard = EmbodiedArenaEnv::new(
            2,
            EmbodiedTaskKind::AcquireKey,
            (1.8, 4.0, 0.0),
            (7.0, 4.0),
            (9.5, 8.5),
            (9.5, 2.0),
            &[(4.4, 4.0)],
        );
        assert!(!env_clear.hazard_on_path_to(OBJ_KEY_ID));
        assert!(env_hazard.hazard_on_path_to(OBJ_KEY_ID));

        let mut lib = ConceptProgramLibrary::default();
        let kc = ConceptId(77);
        lib.upsert(test_program(kc, test_acquire_key_expr()));
        lib.record_program_outcome(
            kc,
            true,
            ProgramExecutionSample {
                args: vec![ConceptValue::Int(1)],
                expected: Some(ConceptValue::Int(1)),
                actual: Some(ConceptValue::Int(1)),
                failure: None,
                recovery_expr: None,
                epoch: 1,
            },
        );
        lib.record_program_outcome(
            kc,
            false,
            ProgramExecutionSample {
                args: vec![ConceptValue::Int(2)],
                expected: Some(ConceptValue::Int(2)),
                actual: None,
                failure: Some("hazard_collision".to_string()),
                recovery_expr: Some(test_acquire_key_detour_expr()),
                epoch: 2,
            },
        );

        let mut snaps = HashMap::new();
        snaps.insert(1, env_clear);
        snaps.insert(2, env_hazard.clone());
        let mut rhost = EmbodiedReplayHost::new(snaps);
        let rep = repair_concept_programs_in_sleep(
            &mut lib,
            &RepairConfig::default(),
            &[REL_HAZARD_ON_PATH],
            &mut rhost,
            3,
        );
        assert_eq!(rep.repaired, vec![kc]);
        assert_eq!(rep.patched_if_branch, 1);

        let mut live = EmbodiedLiveHost { env: env_hazard };
        let res = evaluate_program(
            kc,
            &[ConceptValue::Int(2)],
            &lib,
            &mut live,
            EvalBudget::default(),
        );
        assert!(res.is_ok(), "repaired skill should pass hazard arena: {res:?}");
        assert!(live.env.has_key);
        assert_eq!(live.env.hazard_collisions, 0);
    }

    #[test]
    fn m131_4_pillar3_bench_runs_cleanly_with_zero_leaks_and_cbor_pass() {
        let report = run_pillar3_bench(&Pillar3BenchConfig::default()).expect("pillar3 bench ok");
        assert_eq!(report.hygiene.raw_id_leaks, 0);
        assert_eq!(report.hygiene.noise_concepts_minted, 0);
        assert!(report.hygiene.cbor_v4_embodied_ok);
        assert!(report.hygiene.cbor_v4_causal_ok);
        assert!(report.hygiene.cbor_v4_agm_ok);
        assert!(report.hygiene.tom_diff);
        let nr = report.embodied_no_repair.expect("no_repair arm present");
        let ws = report.embodied_wake_sleep_full.expect("ws arm present");
        assert!(ws.wake_jepa1_checksum_unchanged);
        assert_eq!(ws.m67_imagination_leaks, 0);
        assert!(
            ws.self_healed_count >= 1,
            "expected live M128-3 self-healing in Phase 2b, got 0"
        );
        assert_eq!(ws.post_repair_collisions, 0);
        assert!(ws.post_repair_collisions < nr.post_repair_collisions);
        let causal_ir = report
            .sample_thought_irs
            .iter()
            .find(|s| s.starts_with("causal_confounder_ir:"))
            .expect("causal confounder ThoughtIR present");
        assert!(
            causal_ir.contains("var_") && !causal_ir.contains("unnamed concept"),
            "observed causal var must resolve cleanly: {causal_ir}"
        );
    }
}
