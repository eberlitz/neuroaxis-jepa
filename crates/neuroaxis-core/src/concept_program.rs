//! Unified neuro-symbolic `ConceptExpr` thought-program AST, bounded typed evaluator,
//! `ProgramHost` trait, lossless `M125` adapters, `ConceptProgramLibrary`, and pure-Rust
//! **Stitch-style** top-down subtree anti-unification MDL compressor (`M128-1`, `M128-2`).
//!
//! Pure Rust, zero `burn`/`image` dependencies, zero panics in production.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet, VecDeque};
use std::error::Error;
use std::fmt::{self, Write as _};

use serde::{Deserialize, Serialize};

use crate::scientist::{
    CodeProceduralSkill, GroundedActionStep, ProceduralSkill, RelationalMotif, SkillArg,
    SkillStep, SkillUtilityStats,
};
use crate::{ConceptId, SemanticRelationKind};

/// Default upper bound on execution snapshots / counterexamples retained per program.
pub const MAX_PROGRAM_SAMPLES: usize = 16;
/// Default upper bound on verified wake program traces retained for Sleep Stitch compression.
pub const MAX_WAKE_PROGRAM_TRACES: usize = 512;
/// Default upper bound on refuted abstraction structural signatures (LRU-style FIFO).
pub const MAX_REFUTED_TOMBSTONES: usize = 512;
/// Default upper bound on active/stored `ConceptProgram` entries in a unified library (`M148-2`).
pub const DEFAULT_MAX_CONCEPT_PROGRAMS: usize = 512;

fn default_max_concept_programs() -> usize {
    DEFAULT_MAX_CONCEPT_PROGRAMS
}

fn default_abstraction_level() -> u8 {
    1
}

/// Bounded runtime value manipulated by `ConceptExpr` programs (zero `burn` deps).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConceptValue {
    Unit,
    Bool(bool),
    Int(i64),
    Str(String),
    Concept(ConceptId),
    List(Vec<ConceptValue>),
    /// Opaque domain handle (e.g., Grid, Object, FileSpan, WorldState) referenced by host runtime.
    Handle {
        domain: String,
        id: u64,
    },
    /// First-class lexical closure produced by evaluating `ConceptExpr::Lambda`.
    Closure {
        params: u8,
        body: Box<ConceptExpr>,
        #[serde(default)]
        captured_env: Vec<ConceptValue>,
    },
}

impl ConceptValue {
    /// Coarse runtime type of this value for diagnostics and admission checks.
    pub fn value_type(&self) -> ConceptType {
        match self {
            Self::Unit => ConceptType::Unit,
            Self::Bool(_) => ConceptType::Bool,
            Self::Int(_) => ConceptType::Int,
            Self::Str(_) => ConceptType::Str,
            Self::Concept(_) => ConceptType::Concept,
            Self::List(items) => {
                let elem = items
                    .first()
                    .map(Self::value_type)
                    .unwrap_or(ConceptType::Any);
                ConceptType::List(Box::new(elem))
            }
            Self::Handle { domain, .. } => ConceptType::Handle(domain.clone()),
            Self::Closure { params, .. } => ConceptType::Fn {
                params: vec![ConceptType::Any; *params as usize],
                ret: Box::new(ConceptType::Any),
            },
        }
    }

    /// Returns `true` if this value is a canonically empty / zero / unit constant.
    pub fn is_empty_constant(&self) -> bool {
        match self {
            Self::Unit => true,
            Self::Int(0) => true,
            Self::Str(s) => s.is_empty(),
            Self::List(items) => items.is_empty(),
            _ => false,
        }
    }

    /// Remaps every `ConceptId` equal to `from` inside this value to `to` (used on sleep unification).
    pub fn remap_concept_id(&mut self, from: ConceptId, to: ConceptId) {
        if from == to {
            return;
        }
        match self {
            Self::Concept(c) if *c == from => *c = to,
            Self::List(items) => {
                for item in items {
                    item.remap_concept_id(from, to);
                }
            }
            Self::Closure { body, captured_env, .. } => {
                body.remap_concept_id(from, to);
                for v in captured_env {
                    v.remap_concept_id(from, to);
                }
            }
            _ => {}
        }
    }

    /// Short deterministic descriptor for `ThoughtIR` unfolding (never leaks raw unnamed IDs).
    pub fn display_compact(&self) -> String {
        match self {
            Self::Unit => "unit".to_string(),
            Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            Self::Int(i) => i.to_string(),
            Self::Str(s) => s.clone(),
            Self::Concept(_) => "concept".to_string(),
            Self::List(items) => format!("list({})", items.len()),
            Self::Handle { domain, .. } => format!("{domain} handle"),
            Self::Closure { params, .. } => format!("fn({params})"),
        }
    }

    /// Canonical structural key used for deduplication and Stitch signatures.
    pub fn canonical_key(&self, out: &mut String) {
        match self {
            Self::Unit => out.push('U'),
            Self::Bool(b) => out.push(if *b { 'T' } else { 'F' }),
            Self::Int(i) => {
                let _ = write!(out, "I({i})");
            }
            Self::Str(s) => {
                let _ = write!(out, "S({}:{})", s.len(), s);
            }
            Self::Concept(c) => {
                let _ = write!(out, "C({})", c.0);
            }
            Self::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.canonical_key(out);
                }
                out.push(']');
            }
            Self::Handle { domain, id } => {
                let _ = write!(out, "H({domain}:{id})");
            }
            Self::Closure {
                params,
                body,
                captured_env,
            } => {
                let _ = write!(out, "Cl({params},");
                body.write_signature(out);
                let _ = write!(out, ",env={})", captured_env.len());
            }
        }
    }
}

/// Static coarse type used to prune invalid AST compositions during synthesis & anti-unification.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConceptType {
    Any,
    Unit,
    Bool,
    Int,
    Str,
    Concept,
    List(Box<ConceptType>),
    Handle(String),
    Fn {
        params: Vec<ConceptType>,
        ret: Box<ConceptType>,
    },
}

/// Comparison operator for `ConceptExpr::Cmp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

impl CmpOp {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
        }
    }

    pub fn eval(self, left: &ConceptValue, right: &ConceptValue) -> Result<bool, EvalFailure> {
        match self {
            Self::Eq => Ok(left == right),
            Self::Ne => Ok(left != right),
            Self::Lt | Self::Le | Self::Gt | Self::Ge => match (left, right) {
                (ConceptValue::Int(a), ConceptValue::Int(b)) => Ok(match self {
                    Self::Lt => a < b,
                    Self::Le => a <= b,
                    Self::Gt => a > b,
                    Self::Ge => a >= b,
                    _ => false,
                }),
                (ConceptValue::Str(a), ConceptValue::Str(b)) => Ok(match self {
                    Self::Lt => a < b,
                    Self::Le => a <= b,
                    Self::Gt => a > b,
                    Self::Ge => a >= b,
                    _ => false,
                }),
                _ => Err(EvalFailure::TypeMismatch {
                    expected: "matching Int or Str for ordered comparison".to_string(),
                    got: format!("{:?} {} {:?}", left.value_type(), self.as_str(), right.value_type()),
                }),
            },
        }
    }
}

/// Lifecycle state of an invented `ConceptProgram` (`M128-1`, `M128-3`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum AbstractionStatus {
    /// Newly invented or parent-demoted; requires verification before full trust.
    #[default]
    Provisional,
    /// Passed semantic + counterexample + transfer checks.
    Verified,
    /// Surgically refined from counterexamples and regression-verified.
    Patched,
    /// Evicted/tombstoned (never re-invented with identical signature).
    Retired,
}

/// Unified neuro-symbolic thought-program AST (`M128-1`).
///
/// Subsumes:
/// - `M125` straight-line STRIPS macros -> `Seq([Call(...), ...])`
/// - `M125-6` `Chain2Hop` / `PropertyBundle` / `ComposedChain` -> `And([RelMatch(...), ...])` (arbitrary depth)
/// - `ConceptARC` visual/object transforms -> `Map` / `Filter` / `Fold` / `Lambda`
/// - Personal-agent tool & robotics workflows -> `Seq` / `If` / `RepeatUntil` / `Fallback`
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ConceptExpr {
    // 1. Typed Functional Core (DreamCoder / Stitch)
    Var(u8),
    Const(ConceptValue),
    Call {
        concept: ConceptId,
        args: Vec<ConceptExpr>,
    },
    Lambda {
        params: u8,
        body: Box<ConceptExpr>,
    },
    Map {
        list: Box<ConceptExpr>,
        func: Box<ConceptExpr>,
    },
    Filter {
        list: Box<ConceptExpr>,
        pred: Box<ConceptExpr>,
    },
    Fold {
        list: Box<ConceptExpr>,
        init: Box<ConceptExpr>,
        func: Box<ConceptExpr>,
    },

    // 2. Control Flow & Recovery (Behavior Trees / Personal Agents / Robotics)
    /// Functional 2-stage composition (`let mid = first in second`), binding `first`'s result at
    /// De Bruijn index `0` inside `second` and shifting outer bindings by `+1` (like `Lambda { params: 1 }`).
    Compose {
        first: Box<ConceptExpr>,
        second: Box<ConceptExpr>,
    },
    Seq(Vec<ConceptExpr>),
    If {
        cond: Box<ConceptExpr>,
        then_br: Box<ConceptExpr>,
        else_br: Box<ConceptExpr>,
    },
    RepeatUntil {
        cond: Box<ConceptExpr>,
        body: Box<ConceptExpr>,
        /// Hard bounded totality: prevents infinite loops.
        max_iters: u8,
    },
    Fallback(Vec<ConceptExpr>),

    // 3. General Relational Logic (Unbounded Datalog / Predicate Invention)
    RelMatch {
        predicate: ConceptId,
        args: Vec<ConceptExpr>,
    },
    And(Vec<ConceptExpr>),
    Not(Box<ConceptExpr>),
    Cmp {
        op: CmpOp,
        left: Box<ConceptExpr>,
        right: Box<ConceptExpr>,
    },
}

impl ConceptExpr {
    /// Total AST node count used as the MDL description cost.
    pub fn ast_cost(&self) -> usize {
        match self {
            Self::Var(_) | Self::Const(_) => 1,
            Self::Call { args, .. } | Self::RelMatch { args, .. } => {
                1 + args.iter().map(Self::ast_cost).sum::<usize>()
            }
            Self::Lambda { body, .. } | Self::Not(body) => 1 + body.ast_cost(),
            Self::Map { list, func } => 1 + list.ast_cost() + func.ast_cost(),
            Self::Filter { list, pred } => 1 + list.ast_cost() + pred.ast_cost(),
            Self::Fold { list, init, func } => {
                1 + list.ast_cost() + init.ast_cost() + func.ast_cost()
            }
            Self::Compose { first, second } => 1 + first.ast_cost() + second.ast_cost(),
            Self::Seq(items) | Self::Fallback(items) | Self::And(items) => {
                1 + items.iter().map(Self::ast_cost).sum::<usize>()
            }
            Self::If {
                cond,
                then_br,
                else_br,
            } => 1 + cond.ast_cost() + then_br.ast_cost() + else_br.ast_cost(),
            Self::RepeatUntil { cond, body, .. } => 1 + cond.ast_cost() + body.ast_cost(),
            Self::Cmp { left, right, .. } => 1 + left.ast_cost() + right.ast_cost(),
        }
    }

    /// Maximum variable index directly referenced anywhere inside this expression.
    pub fn max_var_index(&self) -> Option<u8> {
        self.max_var_index_inner(0)
    }

    fn max_var_index_inner(&self, bound_offset: u8) -> Option<u8> {
        match self {
            Self::Var(i) => {
                if *i >= bound_offset {
                    Some(*i - bound_offset)
                } else {
                    None
                }
            }
            Self::Const(_) => None,
            Self::Call { args, .. } | Self::RelMatch { args, .. } => args
                .iter()
                .filter_map(|a| a.max_var_index_inner(bound_offset))
                .max(),
            Self::Lambda { params, body } => {
                body.max_var_index_inner(bound_offset.saturating_add(*params))
            }
            Self::Not(inner) => inner.max_var_index_inner(bound_offset),
            Self::Map { list, func } => list
                .max_var_index_inner(bound_offset)
                .max(func.max_var_index_inner(bound_offset)),
            Self::Filter { list, pred } => list
                .max_var_index_inner(bound_offset)
                .max(pred.max_var_index_inner(bound_offset)),
            Self::Fold { list, init, func } => list
                .max_var_index_inner(bound_offset)
                .max(init.max_var_index_inner(bound_offset))
                .max(func.max_var_index_inner(bound_offset)),
            Self::Compose { first, second } => first
                .max_var_index_inner(bound_offset)
                .max(second.max_var_index_inner(bound_offset.saturating_add(1))),
            Self::Seq(items) | Self::Fallback(items) | Self::And(items) => items
                .iter()
                .filter_map(|i| i.max_var_index_inner(bound_offset))
                .max(),
            Self::If {
                cond,
                then_br,
                else_br,
            } => cond
                .max_var_index_inner(bound_offset)
                .max(then_br.max_var_index_inner(bound_offset))
                .max(else_br.max_var_index_inner(bound_offset)),
            Self::RepeatUntil { cond, body, .. } => cond
                .max_var_index_inner(bound_offset)
                .max(body.max_var_index_inner(bound_offset)),
            Self::Cmp { left, right, .. } => left
                .max_var_index_inner(bound_offset)
                .max(right.max_var_index_inner(bound_offset)),
        }
    }

    /// Returns `true` if any free variable in `self` refers to a binder in `0..bound`
    /// outside `self` (accounting for inner `Lambda` binders via De Bruijn offsets).
    pub fn has_free_var_below(&self, bound: u8) -> bool {
        bound > 0 && self.has_free_var_below_inner(0, bound)
    }

    fn has_free_var_below_inner(&self, local_binders: u8, bound: u8) -> bool {
        match self {
            Self::Var(v) => *v >= local_binders && (*v - local_binders) < bound,
            Self::Const(_) => false,
            Self::Lambda { params, body } => {
                body.has_free_var_below_inner(local_binders.saturating_add(*params), bound)
            }
            Self::Call { args, .. } | Self::RelMatch { args, .. } => args
                .iter()
                .any(|a| a.has_free_var_below_inner(local_binders, bound)),
            Self::Map { list, func } => {
                list.has_free_var_below_inner(local_binders, bound)
                    || func.has_free_var_below_inner(local_binders, bound)
            }
            Self::Filter { list, pred } => {
                list.has_free_var_below_inner(local_binders, bound)
                    || pred.has_free_var_below_inner(local_binders, bound)
            }
            Self::Fold { list, init, func } => {
                list.has_free_var_below_inner(local_binders, bound)
                    || init.has_free_var_below_inner(local_binders, bound)
                    || func.has_free_var_below_inner(local_binders, bound)
            }
            Self::Compose { first, second } => {
                first.has_free_var_below_inner(local_binders, bound)
                    || second.has_free_var_below_inner(local_binders.saturating_add(1), bound)
            }
            Self::Seq(items) | Self::Fallback(items) | Self::And(items) => items
                .iter()
                .any(|i| i.has_free_var_below_inner(local_binders, bound)),
            Self::If {
                cond,
                then_br,
                else_br,
            } => {
                cond.has_free_var_below_inner(local_binders, bound)
                    || then_br.has_free_var_below_inner(local_binders, bound)
                    || else_br.has_free_var_below_inner(local_binders, bound)
            }
            Self::RepeatUntil { cond, body, .. } => {
                cond.has_free_var_below_inner(local_binders, bound)
                    || body.has_free_var_below_inner(local_binders, bound)
            }
            Self::Not(inner) => inner.has_free_var_below_inner(local_binders, bound),
            Self::Cmp { left, right, .. } => {
                left.has_free_var_below_inner(local_binders, bound)
                    || right.has_free_var_below_inner(local_binders, bound)
            }
        }
    }

    /// Decrements free variable indices that lie at or above `delta` (outside any inner
    /// `Lambda` binders), lifting a sub-expression out of `delta` enclosing binders.
    pub fn unshift_free_vars(&self, delta: u8) -> Self {
        if delta == 0 {
            return self.clone();
        }
        self.unshift_free_vars_inner(0, delta)
    }

    fn unshift_free_vars_inner(&self, local_binders: u8, delta: u8) -> Self {
        match self {
            Self::Var(v) => {
                let threshold = local_binders.saturating_add(delta);
                if *v >= threshold {
                    Self::Var(*v - delta)
                } else {
                    Self::Var(*v)
                }
            }
            Self::Const(c) => Self::Const(c.clone()),
            Self::Lambda { params, body } => Self::Lambda {
                params: *params,
                body: Box::new(
                    body.unshift_free_vars_inner(local_binders.saturating_add(*params), delta),
                ),
            },
            Self::Call { concept, args } => Self::Call {
                concept: *concept,
                args: args
                    .iter()
                    .map(|a| a.unshift_free_vars_inner(local_binders, delta))
                    .collect(),
            },
            Self::RelMatch { predicate, args } => Self::RelMatch {
                predicate: *predicate,
                args: args
                    .iter()
                    .map(|a| a.unshift_free_vars_inner(local_binders, delta))
                    .collect(),
            },
            Self::Map { list, func } => Self::Map {
                list: Box::new(list.unshift_free_vars_inner(local_binders, delta)),
                func: Box::new(func.unshift_free_vars_inner(local_binders, delta)),
            },
            Self::Filter { list, pred } => Self::Filter {
                list: Box::new(list.unshift_free_vars_inner(local_binders, delta)),
                pred: Box::new(pred.unshift_free_vars_inner(local_binders, delta)),
            },
            Self::Fold { list, init, func } => Self::Fold {
                list: Box::new(list.unshift_free_vars_inner(local_binders, delta)),
                init: Box::new(init.unshift_free_vars_inner(local_binders, delta)),
                func: Box::new(func.unshift_free_vars_inner(local_binders, delta)),
            },
            Self::Compose { first, second } => Self::Compose {
                first: Box::new(first.unshift_free_vars_inner(local_binders, delta)),
                second: Box::new(
                    second.unshift_free_vars_inner(local_binders.saturating_add(1), delta),
                ),
            },
            Self::Seq(items) => Self::Seq(
                items
                    .iter()
                    .map(|i| i.unshift_free_vars_inner(local_binders, delta))
                    .collect(),
            ),
            Self::Fallback(items) => Self::Fallback(
                items
                    .iter()
                    .map(|i| i.unshift_free_vars_inner(local_binders, delta))
                    .collect(),
            ),
            Self::And(items) => Self::And(
                items
                    .iter()
                    .map(|i| i.unshift_free_vars_inner(local_binders, delta))
                    .collect(),
            ),
            Self::If {
                cond,
                then_br,
                else_br,
            } => Self::If {
                cond: Box::new(cond.unshift_free_vars_inner(local_binders, delta)),
                then_br: Box::new(then_br.unshift_free_vars_inner(local_binders, delta)),
                else_br: Box::new(else_br.unshift_free_vars_inner(local_binders, delta)),
            },
            Self::RepeatUntil {
                cond,
                body,
                max_iters,
            } => Self::RepeatUntil {
                cond: Box::new(cond.unshift_free_vars_inner(local_binders, delta)),
                body: Box::new(body.unshift_free_vars_inner(local_binders, delta)),
                max_iters: *max_iters,
            },
            Self::Not(inner) => Self::Not(Box::new(inner.unshift_free_vars_inner(local_binders, delta))),
            Self::Cmp { op, left, right } => Self::Cmp {
                op: *op,
                left: Box::new(left.unshift_free_vars_inner(local_binders, delta)),
                right: Box::new(right.unshift_free_vars_inner(local_binders, delta)),
            },
        }
    }

    /// Deduped deterministic list of referenced `ConceptId`s (calls, relations, constants).
    pub fn referenced_concepts(&self) -> Vec<ConceptId> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        self.collect_concepts(&mut out, &mut seen);
        out
    }

    fn collect_concepts(&self, out: &mut Vec<ConceptId>, seen: &mut HashSet<ConceptId>) {
        match self {
            Self::Var(_) => {}
            Self::Const(v) => collect_value_concepts(v, out, seen),
            Self::Call { concept, args } => {
                if seen.insert(*concept) {
                    out.push(*concept);
                }
                for a in args {
                    a.collect_concepts(out, seen);
                }
            }
            Self::RelMatch { predicate, args } => {
                if seen.insert(*predicate) {
                    out.push(*predicate);
                }
                for a in args {
                    a.collect_concepts(out, seen);
                }
            }
            Self::Lambda { body, .. } | Self::Not(body) => body.collect_concepts(out, seen),
            Self::Map { list, func } => {
                list.collect_concepts(out, seen);
                func.collect_concepts(out, seen);
            }
            Self::Filter { list, pred } => {
                list.collect_concepts(out, seen);
                pred.collect_concepts(out, seen);
            }
            Self::Fold { list, init, func } => {
                list.collect_concepts(out, seen);
                init.collect_concepts(out, seen);
                func.collect_concepts(out, seen);
            }
            Self::Compose { first, second } => {
                first.collect_concepts(out, seen);
                second.collect_concepts(out, seen);
            }
            Self::Seq(items) | Self::Fallback(items) | Self::And(items) => {
                for item in items {
                    item.collect_concepts(out, seen);
                }
            }
            Self::If {
                cond,
                then_br,
                else_br,
            } => {
                cond.collect_concepts(out, seen);
                then_br.collect_concepts(out, seen);
                else_br.collect_concepts(out, seen);
            }
            Self::RepeatUntil { cond, body, .. } => {
                cond.collect_concepts(out, seen);
                body.collect_concepts(out, seen);
            }
            Self::Cmp { left, right, .. } => {
                left.collect_concepts(out, seen);
                right.collect_concepts(out, seen);
            }
        }
    }

    /// Remaps every `ConceptId` equal to `from` inside this expression AST to `to`.
    pub fn remap_concept_id(&mut self, from: ConceptId, to: ConceptId) {
        if from == to {
            return;
        }
        match self {
            Self::Var(_) => {}
            Self::Const(v) => v.remap_concept_id(from, to),
            Self::Call { concept, args } => {
                if *concept == from {
                    *concept = to;
                }
                for a in args {
                    a.remap_concept_id(from, to);
                }
            }
            Self::RelMatch { predicate, args } => {
                if *predicate == from {
                    *predicate = to;
                }
                for a in args {
                    a.remap_concept_id(from, to);
                }
            }
            Self::Lambda { body, .. } | Self::Not(body) => body.remap_concept_id(from, to),
            Self::Map { list, func } => {
                list.remap_concept_id(from, to);
                func.remap_concept_id(from, to);
            }
            Self::Filter { list, pred } => {
                list.remap_concept_id(from, to);
                pred.remap_concept_id(from, to);
            }
            Self::Fold { list, init, func } => {
                list.remap_concept_id(from, to);
                init.remap_concept_id(from, to);
                func.remap_concept_id(from, to);
            }
            Self::Compose { first, second } => {
                first.remap_concept_id(from, to);
                second.remap_concept_id(from, to);
            }
            Self::Seq(items) | Self::Fallback(items) | Self::And(items) => {
                for item in items {
                    item.remap_concept_id(from, to);
                }
            }
            Self::If {
                cond,
                then_br,
                else_br,
            } => {
                cond.remap_concept_id(from, to);
                then_br.remap_concept_id(from, to);
                else_br.remap_concept_id(from, to);
            }
            Self::RepeatUntil { cond, body, .. } => {
                cond.remap_concept_id(from, to);
                body.remap_concept_id(from, to);
            }
            Self::Cmp { left, right, .. } => {
                left.remap_concept_id(from, to);
                right.remap_concept_id(from, to);
            }
        }
    }

    /// Deterministic structural fingerprint used for deduplication and `refuted_tombstones`.
    pub fn canonical_signature(&self, arity: u8) -> String {
        let mut out = String::with_capacity(64);
        let _ = write!(out, "fn/{arity}:");
        self.write_signature(&mut out);
        out
    }

    fn write_signature(&self, out: &mut String) {
        match self {
            Self::Var(i) => {
                let _ = write!(out, "?{i}");
            }
            Self::Const(v) => {
                out.push('#');
                v.canonical_key(out);
            }
            Self::Call { concept, args } => {
                let _ = write!(out, "call({}", concept.0);
                for a in args {
                    out.push(',');
                    a.write_signature(out);
                }
                out.push(')');
            }
            Self::Lambda { params, body } => {
                let _ = write!(out, "lam({params},");
                body.write_signature(out);
                out.push(')');
            }
            Self::Map { list, func } => {
                out.push_str("map(");
                list.write_signature(out);
                out.push(',');
                func.write_signature(out);
                out.push(')');
            }
            Self::Filter { list, pred } => {
                out.push_str("filter(");
                list.write_signature(out);
                out.push(',');
                pred.write_signature(out);
                out.push(')');
            }
            Self::Fold { list, init, func } => {
                out.push_str("fold(");
                list.write_signature(out);
                out.push(',');
                init.write_signature(out);
                out.push(',');
                func.write_signature(out);
                out.push(')');
            }
            Self::Compose { first, second } => {
                out.push_str("compose(");
                first.write_signature(out);
                out.push(',');
                second.write_signature(out);
                out.push(')');
            }
            Self::Seq(items) => {
                out.push_str("seq(");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_signature(out);
                }
                out.push(')');
            }
            Self::If {
                cond,
                then_br,
                else_br,
            } => {
                out.push_str("if(");
                cond.write_signature(out);
                out.push(',');
                then_br.write_signature(out);
                out.push(',');
                else_br.write_signature(out);
                out.push(')');
            }
            Self::RepeatUntil {
                cond,
                body,
                max_iters,
            } => {
                let _ = write!(out, "rep({max_iters},");
                cond.write_signature(out);
                out.push(',');
                body.write_signature(out);
                out.push(')');
            }
            Self::Fallback(items) => {
                out.push_str("fb(");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_signature(out);
                }
                out.push(')');
            }
            Self::RelMatch { predicate, args } => {
                let _ = write!(out, "rel({}", predicate.0);
                for a in args {
                    out.push(',');
                    a.write_signature(out);
                }
                out.push(')');
            }
            Self::And(items) => {
                out.push_str("and(");
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_signature(out);
                }
                out.push(')');
            }
            Self::Not(inner) => {
                out.push_str("not(");
                inner.write_signature(out);
                out.push(')');
            }
            Self::Cmp { op, left, right } => {
                let _ = write!(out, "cmp({},", op.as_str());
                left.write_signature(out);
                out.push(',');
                right.write_signature(out);
                out.push(')');
            }
        }
    }

    /// Returns `true` if the expression is a trivial wrapper (`Var`, `Const`, empty/1-item `Seq`/`And`/`Fallback`).
    pub fn is_trivial_wrapper(&self) -> bool {
        match self {
            Self::Var(_) | Self::Const(_) => true,
            Self::Seq(items) | Self::And(items) | Self::Fallback(items) => items.len() <= 1,
            _ => false,
        }
    }
}

fn collect_value_concepts(
    v: &ConceptValue,
    out: &mut Vec<ConceptId>,
    seen: &mut HashSet<ConceptId>,
) {
    match v {
        ConceptValue::Concept(cid) => {
            if seen.insert(*cid) {
                out.push(*cid);
            }
        }
        ConceptValue::List(items) => {
            for item in items {
                collect_value_concepts(item, out, seen);
            }
        }
        ConceptValue::Closure {
            body, captured_env, ..
        } => {
            body.collect_concepts(out, seen);
            for item in captured_env {
                collect_value_concepts(item, out, seen);
            }
        }
        _ => {}
    }
}

/// Hard execution bounds enforcing totality (no infinite loops, stack overflows, or OOMs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EvalBudget {
    pub max_eval_steps: usize,
    pub max_call_depth: usize,
    pub max_list_len: usize,
}

impl Default for EvalBudget {
    fn default() -> Self {
        Self {
            max_eval_steps: 1024,
            max_call_depth: 8,
            max_list_len: 256,
        }
    }
}

/// Structured, panic-free evaluation failure returned by the bounded evaluator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EvalFailure {
    StepBudgetExceeded { max_steps: usize },
    CallDepthExceeded { max_depth: usize },
    MaxItersExceeded { max_iters: u8 },
    ListSizeExceeded { len: usize, max_len: usize },
    UnboundVar(u8),
    ArityMismatch { expected: usize, got: usize },
    TypeMismatch { expected: String, got: String },
    PreconditionFailed(ConceptId),
    RetiredProgram(ConceptId),
    EmptyFallback,
    HostError(String),
}

impl EvalFailure {
    /// Hard resource-safety failures are never swallowed by `Fallback`.
    pub fn is_hard_limit(&self) -> bool {
        matches!(
            self,
            Self::StepBudgetExceeded { .. }
                | Self::CallDepthExceeded { .. }
                | Self::ListSizeExceeded { .. }
        )
    }
}

impl fmt::Display for EvalFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StepBudgetExceeded { max_steps } => {
                write!(f, "eval step budget exceeded (max {max_steps})")
            }
            Self::CallDepthExceeded { max_depth } => {
                write!(f, "eval call depth exceeded (max {max_depth})")
            }
            Self::MaxItersExceeded { max_iters } => {
                write!(f, "repeat_until exceeded max_iters={max_iters}")
            }
            Self::ListSizeExceeded { len, max_len } => {
                write!(f, "list size {len} exceeded max {max_len}")
            }
            Self::UnboundVar(i) => write!(f, "unbound variable ?{i}"),
            Self::ArityMismatch { expected, got } => {
                write!(f, "arity mismatch: expected {expected}, got {got}")
            }
            Self::TypeMismatch { expected, got } => {
                write!(f, "type mismatch: expected {expected}, got {got}")
            }
            Self::PreconditionFailed(cid) => {
                write!(f, "precondition failed for concept {}", cid.0)
            }
            Self::RetiredProgram(cid) => write!(f, "program {} is retired", cid.0),
            Self::EmptyFallback => write!(f, "empty fallback expression"),
            Self::HostError(msg) => write!(f, "host error: {msg}"),
        }
    }
}

impl Error for EvalFailure {}

/// Domain-agnostic runtime host executing L0 primitive operations and ground relations.
pub trait ProgramHost {
    fn call_primitive(
        &mut self,
        op: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure>;

    fn eval_relation(&self, predicate: ConceptId, args: &[ConceptValue]) -> bool {
        let _ = (predicate, args);
        false
    }

    /// Optional hook allowing domains (e.g. `ConceptARC` empty grids) to flag degenerate outputs.
    fn is_degenerate_output(&self, value: &ConceptValue) -> bool {
        value.is_empty_constant()
    }

    /// Structural semantic equality for host-owned values (overrides opaque `Handle` ID comparison).
    fn values_equal(&self, a: &ConceptValue, b: &ConceptValue) -> bool {
        a == b
    }

    /// Semantic canonical key for host-owned values (used by `Stitch` Check 2 deduplication).
    fn value_semantic_key(&self, v: &ConceptValue, out: &mut String) {
        v.canonical_key(out);
    }

    /// Optional domain-specific abstraction filter consulted inside `Stitch` branch-and-bound
    /// before selecting a completed abstraction candidate, preventing dead wrappers (e.g., bare
    /// closures) or bloated low-support subtrees from consuming invention slots.
    fn reject_stitch_abstraction(
        &self,
        _body: &ConceptExpr,
        _arity: u8,
        _support: usize,
        _mdl_gain: f32,
    ) -> bool {
        false
    }

    /// Optional counterfactual twin-episode admission gate (`M148-2`, `R-386`) invoked by `Stitch`
    /// after Check 3 (zero-contradiction replay) and before Check 4 (minting).
    fn passes_counterfactual_twin_gate(
        &mut self,
        _candidate: &ConceptProgram,
        _library: &ConceptProgramLibrary,
        _budget: EvalBudget,
    ) -> bool {
        true
    }
}

/// Null host used for pure relational/structural evaluation and testing.
#[derive(Debug, Default)]
pub struct NullProgramHost;

impl ProgramHost for NullProgramHost {
    fn call_primitive(
        &mut self,
        op: ConceptId,
        _args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        Err(EvalFailure::HostError(format!(
            "no primitive registered for concept {}",
            op.0
        )))
    }
}

struct EvalCtx<'a> {
    library: &'a ConceptProgramLibrary,
    host: &'a mut dyn ProgramHost,
    budget: EvalBudget,
    steps: usize,
    depth: usize,
}

impl<'a> EvalCtx<'a> {
    fn tick(&mut self) -> Result<(), EvalFailure> {
        self.steps = self.steps.saturating_add(1);
        if self.steps > self.budget.max_eval_steps {
            Err(EvalFailure::StepBudgetExceeded {
                max_steps: self.budget.max_eval_steps,
            })
        } else {
            Ok(())
        }
    }

    fn eval_expr(
        &mut self,
        expr: &ConceptExpr,
        env: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        self.tick()?;
        match expr {
            ConceptExpr::Var(idx) => env
                .get(*idx as usize)
                .cloned()
                .ok_or(EvalFailure::UnboundVar(*idx)),
            ConceptExpr::Const(v) => Ok(v.clone()),
            ConceptExpr::Lambda { params, body } => Ok(ConceptValue::Closure {
                params: *params,
                body: body.clone(),
                captured_env: env.to_vec(),
            }),
            ConceptExpr::Call { concept, args } => {
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    eval_args.push(self.eval_expr(a, env)?);
                }
                self.apply_concept(*concept, &eval_args)
            }
            ConceptExpr::RelMatch { predicate, args } => {
                let mut eval_args = Vec::with_capacity(args.len());
                for a in args {
                    eval_args.push(self.eval_expr(a, env)?);
                }
                if let Some(prog) = self.library.get(*predicate) {
                    if prog.status == AbstractionStatus::Retired {
                        return Err(EvalFailure::RetiredProgram(*predicate));
                    }
                    let res = self.eval_program_def(prog, &eval_args)?;
                    match res {
                        ConceptValue::Bool(b) => Ok(ConceptValue::Bool(b)),
                        other => Err(EvalFailure::TypeMismatch {
                            expected: "Bool".to_string(),
                            got: format!("{:?}", other.value_type()),
                        }),
                    }
                } else {
                    Ok(ConceptValue::Bool(
                        self.host.eval_relation(*predicate, &eval_args),
                    ))
                }
            }
            ConceptExpr::Map { list, func } => {
                let list_val = self.eval_expr(list, env)?;
                let func_val = self.eval_expr(func, env)?;
                let ConceptValue::List(items) = list_val else {
                    return Err(EvalFailure::TypeMismatch {
                        expected: "List".to_string(),
                        got: format!("{:?}", list_val.value_type()),
                    });
                };
                if items.len() > self.budget.max_list_len {
                    return Err(EvalFailure::ListSizeExceeded {
                        len: items.len(),
                        max_len: self.budget.max_list_len,
                    });
                }
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(self.apply_callable(&func_val, &[item])?);
                }
                Ok(ConceptValue::List(out))
            }
            ConceptExpr::Filter { list, pred } => {
                let list_val = self.eval_expr(list, env)?;
                let pred_val = self.eval_expr(pred, env)?;
                let ConceptValue::List(items) = list_val else {
                    return Err(EvalFailure::TypeMismatch {
                        expected: "List".to_string(),
                        got: format!("{:?}", list_val.value_type()),
                    });
                };
                if items.len() > self.budget.max_list_len {
                    return Err(EvalFailure::ListSizeExceeded {
                        len: items.len(),
                        max_len: self.budget.max_list_len,
                    });
                }
                let mut out = Vec::new();
                for item in items {
                    let keep = self.apply_callable(&pred_val, std::slice::from_ref(&item))?;
                    match keep {
                        ConceptValue::Bool(true) => out.push(item),
                        ConceptValue::Bool(false) => {}
                        other => {
                            return Err(EvalFailure::TypeMismatch {
                                expected: "Bool".to_string(),
                                got: format!("{:?}", other.value_type()),
                            });
                        }
                    }
                }
                Ok(ConceptValue::List(out))
            }
            ConceptExpr::Fold { list, init, func } => {
                let list_val = self.eval_expr(list, env)?;
                let mut acc = self.eval_expr(init, env)?;
                let func_val = self.eval_expr(func, env)?;
                let ConceptValue::List(items) = list_val else {
                    return Err(EvalFailure::TypeMismatch {
                        expected: "List".to_string(),
                        got: format!("{:?}", list_val.value_type()),
                    });
                };
                if items.len() > self.budget.max_list_len {
                    return Err(EvalFailure::ListSizeExceeded {
                        len: items.len(),
                        max_len: self.budget.max_list_len,
                    });
                }
                for item in items {
                    acc = self.apply_callable(&func_val, &[acc, item])?;
                }
                Ok(acc)
            }
            ConceptExpr::Compose { first, second } => {
                let mid = self.eval_expr(first, env)?;
                let mut next_env = Vec::with_capacity(env.len() + 1);
                next_env.push(mid);
                next_env.extend_from_slice(env);
                self.eval_expr(second, &next_env)
            }
            ConceptExpr::Seq(items) => {
                let mut last = ConceptValue::Unit;
                for item in items {
                    last = self.eval_expr(item, env)?;
                }
                Ok(last)
            }
            ConceptExpr::If {
                cond,
                then_br,
                else_br,
            } => {
                let cond_val = self.eval_expr(cond, env)?;
                match cond_val {
                    ConceptValue::Bool(true) => self.eval_expr(then_br, env),
                    ConceptValue::Bool(false) => self.eval_expr(else_br, env),
                    other => Err(EvalFailure::TypeMismatch {
                        expected: "Bool".to_string(),
                        got: format!("{:?}", other.value_type()),
                    }),
                }
            }
            ConceptExpr::RepeatUntil {
                cond,
                body,
                max_iters,
            } => {
                let mut last = ConceptValue::Unit;
                for _ in 0..*max_iters {
                    let cond_val = self.eval_expr(cond, env)?;
                    match cond_val {
                        ConceptValue::Bool(true) => return Ok(last),
                        ConceptValue::Bool(false) => {
                            last = self.eval_expr(body, env)?;
                        }
                        other => {
                            return Err(EvalFailure::TypeMismatch {
                                expected: "Bool".to_string(),
                                got: format!("{:?}", other.value_type()),
                            });
                        }
                    }
                }
                // One final check after the last iteration body completes.
                let final_cond = self.eval_expr(cond, env)?;
                if matches!(final_cond, ConceptValue::Bool(true)) {
                    Ok(last)
                } else {
                    Err(EvalFailure::MaxItersExceeded {
                        max_iters: *max_iters,
                    })
                }
            }
            ConceptExpr::Fallback(branches) => {
                if branches.is_empty() {
                    return Err(EvalFailure::EmptyFallback);
                }
                let mut last_err = EvalFailure::EmptyFallback;
                for branch in branches {
                    match self.eval_expr(branch, env) {
                        Ok(v) => return Ok(v),
                        Err(e) if e.is_hard_limit() => return Err(e),
                        Err(e) => last_err = e,
                    }
                }
                Err(last_err)
            }
            ConceptExpr::And(items) => {
                for item in items {
                    let v = self.eval_expr(item, env)?;
                    match v {
                        ConceptValue::Bool(true) => {}
                        ConceptValue::Bool(false) => return Ok(ConceptValue::Bool(false)),
                        other => {
                            return Err(EvalFailure::TypeMismatch {
                                expected: "Bool".to_string(),
                                got: format!("{:?}", other.value_type()),
                            });
                        }
                    }
                }
                Ok(ConceptValue::Bool(true))
            }
            ConceptExpr::Not(inner) => {
                let v = self.eval_expr(inner, env)?;
                match v {
                    ConceptValue::Bool(b) => Ok(ConceptValue::Bool(!b)),
                    other => Err(EvalFailure::TypeMismatch {
                        expected: "Bool".to_string(),
                        got: format!("{:?}", other.value_type()),
                    }),
                }
            }
            ConceptExpr::Cmp { op, left, right } => {
                let l = self.eval_expr(left, env)?;
                let r = self.eval_expr(right, env)?;
                Ok(ConceptValue::Bool(op.eval(&l, &r)?))
            }
        }
    }

    fn apply_concept(
        &mut self,
        concept: ConceptId,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        if let Some(prog) = self.library.get(concept) {
            if prog.status == AbstractionStatus::Retired {
                return Err(EvalFailure::RetiredProgram(concept));
            }
            self.eval_program_def(prog, args)
        } else {
            self.host.call_primitive(concept, args)
        }
    }

    fn eval_program_def(
        &mut self,
        prog: &ConceptProgram,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        if self.depth >= self.budget.max_call_depth {
            return Err(EvalFailure::CallDepthExceeded {
                max_depth: self.budget.max_call_depth,
            });
        }
        if prog.arity as usize != args.len() {
            return Err(EvalFailure::ArityMismatch {
                expected: prog.arity as usize,
                got: args.len(),
            });
        }
        self.depth += 1;
        let res = (|| {
            for pre in &prog.preconditions {
                match self.eval_expr(pre, args)? {
                    ConceptValue::Bool(true) => {}
                    ConceptValue::Bool(false) => {
                        return Err(EvalFailure::PreconditionFailed(prog.concept_id));
                    }
                    other => {
                        return Err(EvalFailure::TypeMismatch {
                            expected: "Bool".to_string(),
                            got: format!("{:?}", other.value_type()),
                        });
                    }
                }
            }
            self.eval_expr(&prog.body, args)
        })();
        self.depth -= 1;
        res
    }

    fn apply_callable(
        &mut self,
        callable: &ConceptValue,
        args: &[ConceptValue],
    ) -> Result<ConceptValue, EvalFailure> {
        match callable {
            ConceptValue::Closure {
                params,
                body,
                captured_env,
            } => {
                if self.depth >= self.budget.max_call_depth {
                    return Err(EvalFailure::CallDepthExceeded {
                        max_depth: self.budget.max_call_depth,
                    });
                }
                if *params as usize != args.len() {
                    return Err(EvalFailure::ArityMismatch {
                        expected: *params as usize,
                        got: args.len(),
                    });
                }
                let mut new_env = Vec::with_capacity(args.len() + captured_env.len());
                new_env.extend_from_slice(args);
                new_env.extend_from_slice(captured_env);
                self.depth += 1;
                let res = self.eval_expr(body, &new_env);
                self.depth -= 1;
                res
            }
            ConceptValue::Concept(cid) => self.apply_concept(*cid, args),
            other => Err(EvalFailure::TypeMismatch {
                expected: "Closure or Concept callable".to_string(),
                got: format!("{:?}", other.value_type()),
            }),
        }
    }
}

/// Evaluate a `ConceptExpr` under hard step/depth/list bounds.
pub fn evaluate_expr(
    expr: &ConceptExpr,
    env: &[ConceptValue],
    library: &ConceptProgramLibrary,
    host: &mut dyn ProgramHost,
    budget: EvalBudget,
) -> Result<ConceptValue, EvalFailure> {
    let mut ctx = EvalCtx {
        library,
        host,
        budget,
        steps: 0,
        depth: 0,
    };
    ctx.eval_expr(expr, env)
}

/// Evaluate a named/reified `ConceptProgram` in `library` (or fallback primitive on `host`).
pub fn evaluate_program(
    concept: ConceptId,
    args: &[ConceptValue],
    library: &ConceptProgramLibrary,
    host: &mut dyn ProgramHost,
    budget: EvalBudget,
) -> Result<ConceptValue, EvalFailure> {
    let mut ctx = EvalCtx {
        library,
        host,
        budget,
        steps: 0,
        depth: 0,
    };
    ctx.apply_concept(concept, args)
}

/// Bounded snapshot of a program execution (for regression verification & surgical repair in `M128-3`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramExecutionSample {
    #[serde(default)]
    pub args: Vec<ConceptValue>,
    #[serde(default)]
    pub expected: Option<ConceptValue>,
    #[serde(default)]
    pub actual: Option<ConceptValue>,
    #[serde(default)]
    pub failure: Option<String>,
    /// Optional verified recovery trace captured on runtime failure / `Fallback` / NMI (`M128-3`).
    #[serde(default)]
    pub recovery_expr: Option<ConceptExpr>,
    #[serde(default)]
    pub epoch: u64,
}

/// A verified wake-time `ConceptExpr` trace fed into Sleep **Stitch** MDL compression (`M128-2`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProgramTrace {
    pub task_id: u64,
    pub expr: ConceptExpr,
    #[serde(default)]
    pub io_samples: Vec<(Vec<ConceptValue>, ConceptValue)>,
    #[serde(default)]
    pub epoch: u64,
    /// Strict `M67` quarantine flag: imagined traces are refused by `record_wake_trace`.
    #[serde(default)]
    pub is_imagination: bool,
}

/// Dual-faced neuro-symbolic abstraction reified as a first-class `ConceptId` (`M128-1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptProgram {
    pub concept_id: ConceptId,
    #[serde(default)]
    pub name_hint: String,
    #[serde(default)]
    pub arity: u8,
    #[serde(default)]
    pub param_types: Vec<ConceptType>,
    #[serde(default = "default_any_type")]
    pub return_type: ConceptType,
    #[serde(default)]
    pub preconditions: Vec<ConceptExpr>,
    pub body: ConceptExpr,
    #[serde(default = "default_abstraction_level")]
    pub abstraction_level: u8,
    #[serde(default)]
    pub status: AbstractionStatus,
    #[serde(default)]
    pub mdl_gain: f32,
    #[serde(default)]
    pub support: usize,
    #[serde(default)]
    pub stats: SkillUtilityStats,
    /// Synchronized neural face (`512d` effect-delta embedding for `JEPA-2` / recognition ranking).
    #[serde(default)]
    pub effect_delta_vec: Vec<f32>,
    #[serde(default)]
    pub dependencies: Vec<ConceptId>,
    #[serde(default)]
    pub created_epoch: u64,
    #[serde(default)]
    pub success_snapshots: Vec<ProgramExecutionSample>,
    #[serde(default)]
    pub counterexamples: Vec<ProgramExecutionSample>,
    /// Optional folded STRIPS procedural option metadata (`M148-2` unified store).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub procedural_skill: Option<ProceduralSkill>,
    /// Optional folded relational motif metadata (`M148-2` unified store).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relational_motif: Option<RelationalMotif>,
}

fn default_any_type() -> ConceptType {
    ConceptType::Any
}

impl ConceptProgram {
    /// Deterministic structural signature matching `body` and `arity`.
    pub fn canonical_signature(&self) -> String {
        self.body.canonical_signature(self.arity)
    }

    /// Record a verified success snapshot (bounded ring cap `MAX_PROGRAM_SAMPLES`).
    pub fn record_success(&mut self, sample: ProgramExecutionSample) {
        self.stats.uses = self.stats.uses.saturating_add(1);
        self.stats.successes = self.stats.successes.saturating_add(1);
        self.stats.last_used_epoch = self.stats.last_used_epoch.max(sample.epoch);
        if self.success_snapshots.len() >= MAX_PROGRAM_SAMPLES {
            self.success_snapshots.remove(0);
        }
        self.success_snapshots.push(sample);
    }

    /// Record a runtime failure / NMI counterexample (bounded ring cap `MAX_PROGRAM_SAMPLES`).
    pub fn record_counterexample(&mut self, sample: ProgramExecutionSample) {
        self.stats.uses = self.stats.uses.saturating_add(1);
        self.stats.last_used_epoch = self.stats.last_used_epoch.max(sample.epoch);
        if self.counterexamples.len() >= MAX_PROGRAM_SAMPLES {
            self.counterexamples.remove(0);
        }
        self.counterexamples.push(sample);
    }

    /// Observed success rate in `[0.0, 1.0]`.
    pub fn success_rate(&self) -> f32 {
        if self.stats.uses == 0 {
            1.0
        } else {
            (self.stats.successes as f32 / self.stats.uses as f32).clamp(0.0, 1.0)
        }
    }

    /// Net utility score combining MDL compression gain, success rate, and open counterexamples (`M128-3`).
    /// Retired programs always return a strictly negative utility.
    pub fn net_utility_score(&self) -> f32 {
        if self.status == AbstractionStatus::Retired {
            return -1.0;
        }
        let sr = self.success_rate();
        let failures = self.stats.uses.saturating_sub(self.stats.successes) as f32;
        let open_cx = self.counterexamples.len() as f32;
        let level_bonus = (self.abstraction_level as f32) * 0.15;
        let base = self.mdl_gain.max(0.0) * 0.5 + level_bonus;
        (base * sr) - (0.35 * failures) - (0.5 * open_cx)
    }

    /// True if this active program has recorded counterexamples suggesting surgical repair (`M128-3`).
    pub fn needs_repair(&self) -> bool {
        if self.status == AbstractionStatus::Retired || self.counterexamples.is_empty() {
            return false;
        }
        let sr = self.success_rate();
        (sr > 0.20 && sr < 0.95) || (!self.success_snapshots.is_empty() && !self.counterexamples.is_empty())
    }

    /// True if this program is below the retirement threshold after enough real uses (`M128-3`).
    pub fn is_unrepairable(&self, cfg: &RepairConfig) -> bool {
        if self.status == AbstractionStatus::Retired {
            return false;
        }
        self.stats.uses >= cfg.min_uses_for_retire && self.success_rate() < cfg.retire_success_threshold
    }

    /// Lossless adapter converting an `M125` `ProceduralSkill` into a `ConceptProgram`.
    pub fn from_procedural_skill(skill: &ProceduralSkill, fallback_cid: ConceptId) -> Self {
        let concept_id = skill.concept_id.unwrap_or(fallback_cid);
        let preconditions = skill
            .preconditions
            .iter()
            .map(|atom| ConceptExpr::RelMatch {
                predicate: atom.predicate,
                args: atom
                    .args
                    .iter()
                    .map(|a| match a {
                        SkillArg::Var(i) => ConceptExpr::Var(*i),
                        SkillArg::Const(c) => ConceptExpr::Const(ConceptValue::Concept(*c)),
                    })
                    .collect(),
            })
            .collect();
        let steps: Vec<ConceptExpr> = skill
            .steps
            .iter()
            .map(|st| ConceptExpr::Call {
                concept: st.action_kind,
                args: st
                    .args
                    .iter()
                    .map(|a| match a {
                        SkillArg::Var(i) => ConceptExpr::Var(*i),
                        SkillArg::Const(c) => ConceptExpr::Const(ConceptValue::Concept(*c)),
                    })
                    .collect(),
            })
            .collect();
        let body = ConceptExpr::Seq(steps);
        let dependencies = body.referenced_concepts();
        Self {
            concept_id,
            name_hint: skill.name.clone(),
            arity: skill.num_params,
            param_types: vec![ConceptType::Concept; skill.num_params as usize],
            return_type: ConceptType::Any,
            preconditions,
            body,
            abstraction_level: skill.abstraction_level.max(1),
            status: if skill.rehearsed {
                AbstractionStatus::Provisional
            } else {
                AbstractionStatus::Verified
            },
            mdl_gain: skill.mdl_gain,
            support: skill.stats.uses as usize,
            stats: skill.stats.clone(),
            effect_delta_vec: skill.effect_delta_vec.clone(),
            dependencies,
            created_epoch: skill.created_epoch,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: Some(skill.clone()),
            relational_motif: None,
        }
    }

    /// Extract flat straight-line `SkillStep`s if this program is a pure `Seq([Call(...)])` macro.
    pub fn to_procedural_skill_steps(&self) -> Option<Vec<SkillStep>> {
        let ConceptExpr::Seq(items) = &self.body else {
            return None;
        };
        let mut steps = Vec::with_capacity(items.len());
        for item in items {
            let ConceptExpr::Call { concept, args } = item else {
                return None;
            };
            let mut skill_args = Vec::with_capacity(args.len());
            for a in args {
                match a {
                    ConceptExpr::Var(i) => skill_args.push(SkillArg::Var(*i)),
                    ConceptExpr::Const(ConceptValue::Concept(c)) => {
                        skill_args.push(SkillArg::Const(*c))
                    }
                    _ => return None,
                }
            }
            steps.push(SkillStep {
                action_kind: *concept,
                args: skill_args,
            });
        }
        Some(steps)
    }

    /// Lossless constructor wrapping a [`RelationalMotif`] inside a unified `ConceptProgram` (`M148-2`).
    pub fn from_relational_motif(
        concept_id: ConceptId,
        motif: RelationalMotif,
        abstraction_level: u8,
        support: usize,
        mdl_gain: f32,
        created_epoch: u64,
        rel_kind_to_concept: impl Fn(SemanticRelationKind) -> ConceptId,
    ) -> Self {
        let (arity, body, name_hint) = match &motif {
            RelationalMotif::Chain2Hop { rel1, rel2 } => (
                2u8,
                ConceptExpr::And(vec![
                    ConceptExpr::RelMatch {
                        predicate: rel_kind_to_concept(*rel1),
                        args: vec![ConceptExpr::Var(0), ConceptExpr::Var(2)],
                    },
                    ConceptExpr::RelMatch {
                        predicate: rel_kind_to_concept(*rel2),
                        args: vec![ConceptExpr::Var(2), ConceptExpr::Var(1)],
                    },
                ]),
                format!("{}_{}", rel1.label_en(), rel2.label_en()),
            ),
            RelationalMotif::PropertyBundle { properties } => (
                1u8,
                ConceptExpr::And(
                    properties
                        .iter()
                        .map(|(rk, target)| ConceptExpr::RelMatch {
                            predicate: rel_kind_to_concept(*rk),
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Const(ConceptValue::Concept(*target)),
                            ],
                        })
                        .collect(),
                ),
                "property_bundle".to_string(),
            ),
            RelationalMotif::ComposedChain {
                first_predicate,
                second_predicate,
            } => (
                2u8,
                ConceptExpr::And(vec![
                    ConceptExpr::RelMatch {
                        predicate: *first_predicate,
                        args: vec![ConceptExpr::Var(0), ConceptExpr::Var(2)],
                    },
                    ConceptExpr::RelMatch {
                        predicate: *second_predicate,
                        args: vec![ConceptExpr::Var(2), ConceptExpr::Var(1)],
                    },
                ]),
                "composed_chain".to_string(),
            ),
            RelationalMotif::RoleGraphSchema { relations } => (
                1u8,
                ConceptExpr::And(
                    relations
                        .iter()
                        .map(|rk| ConceptExpr::RelMatch {
                            predicate: rel_kind_to_concept(*rk),
                            args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
                        })
                        .collect(),
                ),
                "role_graph_schema".to_string(),
            ),
        };
        let dependencies = body.referenced_concepts();
        Self {
            concept_id,
            name_hint,
            arity,
            param_types: vec![ConceptType::Concept; arity as usize],
            return_type: ConceptType::Bool,
            preconditions: Vec::new(),
            body,
            abstraction_level: abstraction_level.max(1),
            status: AbstractionStatus::Verified,
            mdl_gain,
            support,
            stats: SkillUtilityStats::default(),
            effect_delta_vec: Vec::new(),
            dependencies,
            created_epoch,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: Some(motif),
        }
    }
}

fn default_next_skill_id() -> u64 {
    1
}

fn default_max_skills() -> usize {
    64
}

fn default_deliberation_cost_eta() -> f32 {
    0.45
}

/// Persistent unified library of dual-faced `ConceptProgram`s (procedural STRIPS skills,
/// relational motifs, epistemic/social programs, visual/code transforms), wake traces,
/// oracle-verified code skills, and refuted tombstones (`M128-1`, `M148-2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConceptProgramLibrary {
    #[serde(default)]
    pub programs: Vec<ConceptProgram>,
    #[serde(default)]
    pub wake_traces: VecDeque<ProgramTrace>,
    #[serde(default)]
    pub refuted_tombstones: VecDeque<String>,
    #[serde(default = "default_max_concept_programs")]
    pub max_programs: usize,
    /// Oracle-verified alpha-normalized code skills (`M116`, `CODE-5`, folded in `M148-2`).
    #[serde(default)]
    pub code_skills: Vec<CodeProceduralSkill>,
    #[serde(default = "default_next_skill_id")]
    pub next_skill_id: u64,
    #[serde(default = "default_max_skills")]
    pub max_skills: usize,
    /// Explicit deliberation cost `η > 0` per decision step (`Harb et al. 2018`, `R-131`).
    #[serde(default = "default_deliberation_cost_eta")]
    pub deliberation_cost_eta: f32,
    /// Bounded buffer of real verified wake action traces awaiting sleep MDL compression (`M125-5`).
    /// Never stores imagined traces (`is_imagination == true`, `M67`).
    #[serde(default)]
    pub wake_action_traces: VecDeque<Vec<GroundedActionStep>>,
}

impl Default for ConceptProgramLibrary {
    fn default() -> Self {
        Self {
            programs: Vec::new(),
            wake_traces: VecDeque::new(),
            refuted_tombstones: VecDeque::new(),
            max_programs: DEFAULT_MAX_CONCEPT_PROGRAMS,
            code_skills: Vec::new(),
            next_skill_id: default_next_skill_id(),
            max_skills: default_max_skills(),
            deliberation_cost_eta: default_deliberation_cost_eta(),
            wake_action_traces: VecDeque::new(),
        }
    }
}

impl ConceptProgramLibrary {
    pub fn is_empty(&self) -> bool {
        self.programs.is_empty()
            && self.wake_traces.is_empty()
            && self.refuted_tombstones.is_empty()
            && self.code_skills.is_empty()
            && self.wake_action_traces.is_empty()
    }

    pub fn relational_programs(&self) -> impl Iterator<Item = &ConceptProgram> {
        self.programs
            .iter()
            .filter(|p| p.relational_motif.is_some() && p.status != AbstractionStatus::Retired)
    }

    pub fn relational_program_by_concept_id(&self, cid: ConceptId) -> Option<&ConceptProgram> {
        self.programs.iter().find(|p| {
            p.concept_id == cid
                && p.relational_motif.is_some()
                && p.status != AbstractionStatus::Retired
        })
    }

    pub fn register_relational_program(&mut self, program: ConceptProgram) -> bool {
        let Some(ref motif) = program.relational_motif else {
            return false;
        };
        let dup = self.programs.iter().any(|existing| {
            existing.status != AbstractionStatus::Retired
                && (existing.concept_id == program.concept_id
                    || existing.relational_motif.as_ref() == Some(motif))
        });
        if dup {
            return false;
        }
        let cid = program.concept_id;
        self.upsert(program);
        self.get(cid).is_some()
    }
    pub fn get(&self, concept_id: ConceptId) -> Option<&ConceptProgram> {
        self.programs.iter().find(|p| p.concept_id == concept_id)
    }

    pub fn get_mut(&mut self, concept_id: ConceptId) -> Option<&mut ConceptProgram> {
        self.programs
            .iter_mut()
            .find(|p| p.concept_id == concept_id)
    }

    pub fn upsert(&mut self, program: ConceptProgram) {
        if let Some(existing) = self.get_mut(program.concept_id) {
            *existing = program;
        } else {
            if self.programs.len() >= self.max_programs {
                if let Some(idx) = self
                    .programs
                    .iter()
                    .position(|p| p.status == AbstractionStatus::Retired)
                {
                    self.programs.remove(idx);
                } else {
                    return;
                }
            }
            self.programs.push(program);
        }
    }

    /// Record a verified wake trace for Sleep Stitch compression.
    /// Strictly enforces `M67` quarantine: imagined traces (`is_imagination == true`) are refused.
    pub fn record_wake_trace(&mut self, trace: ProgramTrace, is_imagination: bool) -> bool {
        if is_imagination || trace.is_imagination {
            return false;
        }
        if self.wake_traces.len() >= MAX_WAKE_PROGRAM_TRACES {
            self.wake_traces.pop_front();
        }
        self.wake_traces.push_back(trace);
        true
    }

    pub fn is_tombstoned(&self, signature: &str) -> bool {
        self.refuted_tombstones.iter().any(|s| s == signature)
    }

    pub fn add_tombstone(&mut self, signature: String) {
        if self.is_tombstoned(&signature) {
            return;
        }
        if self.refuted_tombstones.len() >= MAX_REFUTED_TOMBSTONES {
            self.refuted_tombstones.pop_front();
        }
        self.refuted_tombstones.push_back(signature);
    }

    pub fn max_abstraction_level(&self) -> u8 {
        self.programs
            .iter()
            .filter(|p| p.status != AbstractionStatus::Retired)
            .map(|p| p.abstraction_level)
            .max()
            .unwrap_or(0)
    }

    pub fn active_count(&self) -> usize {
        self.programs
            .iter()
            .filter(|p| p.status != AbstractionStatus::Retired)
            .count()
    }

    /// Remaps every occurrence of `from` to `to` across all programs, dependencies, ASTs,
    /// snapshots, counterexamples, and buffered wake traces (used during sleep unification).
    pub fn remap_concept_id(&mut self, from: ConceptId, to: ConceptId) {
        if from == to {
            return;
        }
        for trace in &mut self.wake_traces {
            trace.expr.remap_concept_id(from, to);
            for (args, out) in &mut trace.io_samples {
                for a in args {
                    a.remap_concept_id(from, to);
                }
                out.remap_concept_id(from, to);
            }
        }
        for trace in &mut self.wake_action_traces {
            for step in trace {
                step.remap_concept_id(from, to);
            }
        }

        let mut from_idx = None;
        let mut to_idx = None;
        for (idx, prog) in self.programs.iter_mut().enumerate() {
            if prog.concept_id == from {
                from_idx = Some(idx);
            } else if prog.concept_id == to {
                to_idx = Some(idx);
            }
            for pre in &mut prog.preconditions {
                pre.remap_concept_id(from, to);
            }
            prog.body.remap_concept_id(from, to);
            if let Some(ref mut sk) = prog.procedural_skill {
                if sk.concept_id == Some(from) {
                    sk.concept_id = Some(to);
                }
                for pre in &mut sk.preconditions {
                    if pre.predicate == from {
                        pre.predicate = to;
                    }
                }
                for add in &mut sk.add_effects {
                    if add.predicate == from {
                        add.predicate = to;
                    }
                }
                for del in &mut sk.del_effects {
                    if del.predicate == from {
                        del.predicate = to;
                    }
                }
                for step in &mut sk.steps {
                    step.remap_concept_id(from, to);
                }
            }
            if let Some(ref mut motif) = prog.relational_motif {
                motif.remap_concept_id(from, to);
            }
            let mut new_deps = Vec::with_capacity(prog.dependencies.len());
            for &dep in &prog.dependencies {
                let mapped = if dep == from { to } else { dep };
                let is_self = (prog.concept_id == from && mapped == to)
                    || (prog.concept_id != from && mapped == prog.concept_id);
                if !is_self && !new_deps.contains(&mapped) {
                    new_deps.push(mapped);
                }
            }
            prog.dependencies = new_deps;
            for snap in &mut prog.success_snapshots {
                for a in &mut snap.args {
                    a.remap_concept_id(from, to);
                }
                if let Some(ref mut e) = snap.expected {
                    e.remap_concept_id(from, to);
                }
                if let Some(ref mut a) = snap.actual {
                    a.remap_concept_id(from, to);
                }
                if let Some(ref mut r) = snap.recovery_expr {
                    r.remap_concept_id(from, to);
                }
            }
            for cx in &mut prog.counterexamples {
                for a in &mut cx.args {
                    a.remap_concept_id(from, to);
                }
                if let Some(ref mut e) = cx.expected {
                    e.remap_concept_id(from, to);
                }
                if let Some(ref mut a) = cx.actual {
                    a.remap_concept_id(from, to);
                }
                if let Some(ref mut r) = cx.recovery_expr {
                    r.remap_concept_id(from, to);
                }
            }
        }

        match (from_idx, to_idx) {
            (Some(fi), Some(ti)) => {
                let removed = self.programs.remove(fi);
                let target_idx = if fi < ti { ti - 1 } else { ti };
                if let Some(dst) = self.programs.get_mut(target_idx) {
                    dst.support = dst.support.saturating_add(removed.support);
                    dst.stats.uses = dst.stats.uses.saturating_add(removed.stats.uses);
                    dst.stats.successes =
                        dst.stats.successes.saturating_add(removed.stats.successes);
                    dst.stats.total_steps_saved = dst
                        .stats
                        .total_steps_saved
                        .saturating_add(removed.stats.total_steps_saved);
                    dst.stats.match_attempts = dst
                        .stats
                        .match_attempts
                        .saturating_add(removed.stats.match_attempts);
                    dst.stats.last_used_epoch =
                        dst.stats.last_used_epoch.max(removed.stats.last_used_epoch);
                    for dep in removed.dependencies {
                        if dep != to && !dst.dependencies.contains(&dep) {
                            dst.dependencies.push(dep);
                        }
                    }
                    if dst.name_hint.is_empty() && !removed.name_hint.is_empty() {
                        dst.name_hint = removed.name_hint;
                    }
                    if dst.effect_delta_vec.is_empty() && !removed.effect_delta_vec.is_empty() {
                        dst.effect_delta_vec = removed.effect_delta_vec;
                    }
                }
            }
            (Some(fi), None) => {
                if let Some(prog) = self.programs.get_mut(fi) {
                    prog.concept_id = to;
                    prog.dependencies.retain(|&d| d != to);
                }
            }
            _ => {}
        }
    }

    /// Returns all active `ConceptId`s that directly depend on `cid` (for `M128-3` cascade safety).
    pub fn dependents(&self, cid: ConceptId) -> Vec<ConceptId> {
        self.programs
            .iter()
            .filter(|p| {
                p.status != AbstractionStatus::Retired
                    && p.concept_id != cid
                    && p.dependencies.contains(&cid)
            })
            .map(|p| p.concept_id)
            .collect()
    }

    /// Records a runtime execution outcome and auto-promotes `Provisional -> Verified` once stable (`M128-3`).
    pub fn record_program_outcome(
        &mut self,
        cid: ConceptId,
        ok: bool,
        sample: ProgramExecutionSample,
    ) -> bool {
        let Some(prog) = self.get_mut(cid) else {
            return false;
        };
        if ok {
            prog.record_success(sample);
            if prog.status == AbstractionStatus::Provisional
                && prog.stats.uses >= 2
                && prog.success_rate() >= 0.95
                && prog.counterexamples.is_empty()
            {
                prog.status = AbstractionStatus::Verified;
            }
        } else {
            prog.record_counterexample(sample);
        }
        true
    }

    /// Returns every `(parent_cid, retired_child_cid)` pair where an active parent is orphaned or
    /// still marked `Verified`/`Patched` despite depending on a `Retired` child (`M128-3`).
    pub fn orphaned_active_parents(&self) -> Vec<(ConceptId, ConceptId)> {
        let retired: HashSet<ConceptId> = self
            .programs
            .iter()
            .filter(|p| p.status == AbstractionStatus::Retired)
            .map(|p| p.concept_id)
            .collect();
        let mut out = Vec::new();
        for p in &self.programs {
            if p.status == AbstractionStatus::Retired {
                continue;
            }
            for &dep in &p.dependencies {
                if retired.contains(&dep) {
                    let guarded = expr_guards_concept_with_fallback(&p.body, dep);
                    if !guarded || p.status != AbstractionStatus::Provisional {
                        out.push((p.concept_id, dep));
                    }
                }
            }
        }
        out
    }

    /// Retires `cid`, optionally tombstones its canonical signature, and performs dependency-safe
    /// cascade demotion/retirement on all transitive `L2`/`L3+` dependents (`M128-3`).
    ///
    /// Returns `(retired_target, cascade_demoted, cascade_retired)`.
    pub fn retire_program_with_cascade(
        &mut self,
        cid: ConceptId,
        tombstone: bool,
        mut host: Option<&mut dyn ProgramHost>,
        budget: EvalBudget,
    ) -> (bool, Vec<ConceptId>, Vec<ConceptId>) {
        let Some(sig) = self.get(cid).map(|p| p.canonical_signature()) else {
            return (false, Vec::new(), Vec::new());
        };
        if let Some(prog) = self.get_mut(cid) {
            prog.status = AbstractionStatus::Retired;
        }
        if tombstone {
            self.add_tombstone(sig);
        }

        let mut cascade_demoted = Vec::new();
        let mut cascade_retired = Vec::new();
        let mut demoted_set = HashSet::new();
        let mut retired_set = HashSet::new();
        let mut worklist = VecDeque::new();
        worklist.push_back(cid);

        while let Some(broken_cid) = worklist.pop_front() {
            let deps = self.dependents(broken_cid);
            for parent_cid in deps {
                if let Some(parent) = self.get_mut(parent_cid) {
                    if parent.status != AbstractionStatus::Provisional {
                        parent.status = AbstractionStatus::Provisional;
                    }
                }
                if demoted_set.insert(parent_cid) {
                    cascade_demoted.push(parent_cid);
                }

                // A parent survives only if the retired child is guarded by a `Fallback` branch
                // AND (when a host + success snapshots are supplied) still passes cleanly.
                let mut survives = self
                    .get(parent_cid)
                    .map(|p| expr_guards_concept_with_fallback(&p.body, broken_cid))
                    .unwrap_or(false);

                if survives {
                    if let Some(h) = host.as_deref_mut() {
                        if let Some(parent) = self.get(parent_cid).cloned() {
                            for snap in &parent.success_snapshots {
                                match evaluate_program(parent_cid, &snap.args, self, h, budget) {
                                    Ok(got) => {
                                        if let Some(exp) = snap.expected.as_ref().or(snap.actual.as_ref()) {
                                            if &got != exp {
                                                survives = false;
                                                break;
                                            }
                                        }
                                    }
                                    Err(_) => {
                                        survives = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }

                if !survives {
                    if let Some(parent) = self.get_mut(parent_cid) {
                        parent.status = AbstractionStatus::Retired;
                    }
                    if retired_set.insert(parent_cid) {
                        cascade_retired.push(parent_cid);
                    }
                    worklist.push_back(parent_cid);
                }
            }
        }

        (true, cascade_demoted, cascade_retired)
    }

    /// Applies an explicit `HumanDirect` correction (`M128-3` Layer 5) to a `ConceptProgram`.
    pub fn apply_human_correction(
        &mut self,
        cid: ConceptId,
        correction: HumanProgramCorrection,
        host: Option<&mut dyn ProgramHost>,
        budget: EvalBudget,
    ) -> Result<HumanCorrectionReport, String> {
        if self.get(cid).is_none() {
            return Err(format!("ConceptProgram {cid} not found"));
        }
        match correction {
            HumanProgramCorrection::AddGuard { predicate } => {
                if let Some(prog) = self.get_mut(cid) {
                    if !prog.preconditions.contains(&predicate) {
                        prog.preconditions.push(predicate);
                    }
                    let mut deps = prog.body.referenced_concepts();
                    for pre in &prog.preconditions {
                        for d in pre.referenced_concepts() {
                            if !deps.contains(&d) {
                                deps.push(d);
                            }
                        }
                    }
                    prog.dependencies = deps;
                    prog.status = AbstractionStatus::Patched;
                }
                Ok(HumanCorrectionReport {
                    concept_id: cid,
                    new_status: AbstractionStatus::Patched,
                    tombstoned: false,
                    cascade_demoted: Vec::new(),
                    cascade_retired: Vec::new(),
                })
            }
            HumanProgramCorrection::PatchBranch {
                cond,
                recovery_body,
            } => {
                if let Some(prog) = self.get_mut(cid) {
                    let old_body = prog.body.clone();
                    prog.body = ConceptExpr::If {
                        cond: Box::new(cond),
                        then_br: Box::new(old_body),
                        else_br: Box::new(recovery_body),
                    };
                    let mut deps = prog.body.referenced_concepts();
                    for pre in &prog.preconditions {
                        for d in pre.referenced_concepts() {
                            if !deps.contains(&d) {
                                deps.push(d);
                            }
                        }
                    }
                    prog.dependencies = deps;
                    prog.status = AbstractionStatus::Patched;
                }
                Ok(HumanCorrectionReport {
                    concept_id: cid,
                    new_status: AbstractionStatus::Patched,
                    tombstoned: false,
                    cascade_demoted: Vec::new(),
                    cascade_retired: Vec::new(),
                })
            }
            HumanProgramCorrection::Retract { tombstone } => {
                let (_, demoted, retired) =
                    self.retire_program_with_cascade(cid, tombstone, host, budget);
                Ok(HumanCorrectionReport {
                    concept_id: cid,
                    new_status: AbstractionStatus::Retired,
                    tombstoned: tombstone,
                    cascade_demoted: demoted,
                    cascade_retired: retired,
                })
            }
        }
    }
}

// ============================================================================
// M128-3: 5-Layer Self-Healing Repair, Tombstones, Cascade Eviction & Human API
// ============================================================================

/// Configuration for Sleep self-healing repair & retirement (`M128-3`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepairConfig {
    pub min_uses_for_retire: u32,
    pub retire_success_threshold: f32,
    pub eval_budget: EvalBudget,
}

impl Default for RepairConfig {
    fn default() -> Self {
        Self {
            min_uses_for_retire: 2,
            retire_success_threshold: 0.50,
            eval_budget: EvalBudget::default(),
        }
    }
}

/// Summary report emitted by one Sleep self-healing pass (`M128-3`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairReport {
    pub repaired: Vec<ConceptId>,
    pub patched_precondition: usize,
    pub patched_if_branch: usize,
    pub retired: Vec<ConceptId>,
    pub tombstoned_signatures: usize,
    pub cascade_demoted: Vec<ConceptId>,
    pub cascade_retired: Vec<ConceptId>,
    pub regression_verified: usize,
    pub prior_success_regressions: usize,
}

/// Explicit user-supplied correction via `ThoughtIR` inspection (`M128-3` Layer 5).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HumanProgramCorrection {
    AddGuard { predicate: ConceptExpr },
    PatchBranch { cond: ConceptExpr, recovery_body: ConceptExpr },
    Retract { tombstone: bool },
}

/// Outcome of applying a [`HumanProgramCorrection`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HumanCorrectionReport {
    pub concept_id: ConceptId,
    pub new_status: AbstractionStatus,
    pub tombstoned: bool,
    pub cascade_demoted: Vec<ConceptId>,
    pub cascade_retired: Vec<ConceptId>,
}

/// Returns `true` if every reference to `target` inside `expr` occurs inside a `Fallback` branch
/// that has at least one alternative branch not referencing `target`.
pub fn expr_guards_concept_with_fallback(expr: &ConceptExpr, target: ConceptId) -> bool {
    fn contains_concept(e: &ConceptExpr, target: ConceptId) -> bool {
        e.referenced_concepts().contains(&target)
    }

    if !contains_concept(expr, target) {
        return true;
    }

    match expr {
        ConceptExpr::Fallback(branches) => {
            let has_safe_alternative = branches.iter().any(|b| !contains_concept(b, target));
            has_safe_alternative
        }
        ConceptExpr::Call { concept, args } => {
            *concept != target && args.iter().all(|a| expr_guards_concept_with_fallback(a, target))
        }
        ConceptExpr::RelMatch { predicate, args } => {
            *predicate != target && args.iter().all(|a| expr_guards_concept_with_fallback(a, target))
        }
        ConceptExpr::Compose { first, second } => {
            expr_guards_concept_with_fallback(first, target)
                && expr_guards_concept_with_fallback(second, target)
        }
        ConceptExpr::Seq(items) => items.iter().all(|it| expr_guards_concept_with_fallback(it, target)),
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            !contains_concept(cond, target)
                && expr_guards_concept_with_fallback(then_br, target)
                && expr_guards_concept_with_fallback(else_br, target)
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            !contains_concept(cond, target) && expr_guards_concept_with_fallback(body, target)
        }
        ConceptExpr::Map { list, func } => {
            !contains_concept(list, target) && expr_guards_concept_with_fallback(func, target)
        }
        ConceptExpr::Filter { list, pred } => {
            !contains_concept(list, target) && !contains_concept(pred, target)
        }
        ConceptExpr::Fold { list, init, func } => {
            !contains_concept(list, target)
                && !contains_concept(init, target)
                && expr_guards_concept_with_fallback(func, target)
        }
        ConceptExpr::Lambda { body, .. } => expr_guards_concept_with_fallback(body, target),
        _ => false,
    }
}

fn eval_predicate_bool(
    pred: &ConceptExpr,
    args: &[ConceptValue],
    library: &ConceptProgramLibrary,
    host: &mut dyn ProgramHost,
    budget: EvalBudget,
) -> Option<bool> {
    match evaluate_expr(pred, args, library, host, budget) {
        Ok(ConceptValue::Bool(b)) => Some(b),
        _ => None,
    }
}

fn pred_separates_all(
    pred: &ConceptExpr,
    successes: &[ProgramExecutionSample],
    counterexamples: &[ProgramExecutionSample],
    library: &ConceptProgramLibrary,
    host: &mut dyn ProgramHost,
    budget: EvalBudget,
) -> bool {
    if successes.is_empty() || counterexamples.is_empty() {
        return false;
    }
    for s in successes {
        if eval_predicate_bool(pred, &s.args, library, host, budget) != Some(true) {
            return false;
        }
    }
    for cx in counterexamples {
        if eval_predicate_bool(pred, &cx.args, library, host, budget) != Some(false) {
            return false;
        }
    }
    true
}

/// Synthesizes a concise discriminating boolean `ConceptExpr` holding (`true`) on all
/// `success_snapshots` and failing (`false`) on all `counterexamples` (`M128-3`).
pub fn synthesize_discriminating_predicate(
    prog: &ConceptProgram,
    library: &ConceptProgramLibrary,
    host: &mut dyn ProgramHost,
    candidate_predicates: &[ConceptId],
    budget: EvalBudget,
) -> Option<ConceptExpr> {
    if prog.success_snapshots.is_empty() || prog.counterexamples.is_empty() {
        return None;
    }

    let mut candidates: Vec<ConceptExpr> = Vec::new();
    let max_arity = prog.arity as usize;

    // 1. Domain predicates (RelMatch / Call and their negations).
    for &pred_cid in candidate_predicates {
        for i in 0..max_arity {
            let rm = ConceptExpr::RelMatch {
                predicate: pred_cid,
                args: vec![ConceptExpr::Var(i as u8)],
            };
            candidates.push(ConceptExpr::Not(Box::new(rm.clone())));
            candidates.push(rm);
            let cl = ConceptExpr::Call {
                concept: pred_cid,
                args: vec![ConceptExpr::Var(i as u8)],
            };
            candidates.push(cl.clone());
            candidates.push(ConceptExpr::Not(Box::new(cl)));
        }
    }

    // 2. Value-based comparisons derived from success vs counterexample arguments.
    for i in 0..max_arity {
        let var = ConceptExpr::Var(i as u8);
        let ok_vals: Vec<&ConceptValue> = prog
            .success_snapshots
            .iter()
            .filter_map(|s| s.args.get(i))
            .collect();
        let bad_vals: Vec<&ConceptValue> = prog
            .counterexamples
            .iter()
            .filter_map(|s| s.args.get(i))
            .collect();
        if ok_vals.is_empty() || bad_vals.is_empty() {
            continue;
        }

        // Int threshold & equality/inequality checks.
        let ok_ints: Vec<i64> = ok_vals
            .iter()
            .filter_map(|v| match v {
                ConceptValue::Int(x) => Some(*x),
                _ => None,
            })
            .collect();
        let bad_ints: Vec<i64> = bad_vals
            .iter()
            .filter_map(|v| match v {
                ConceptValue::Int(x) => Some(*x),
                _ => None,
            })
            .collect();
        if ok_ints.len() == ok_vals.len() && bad_ints.len() == bad_vals.len() {
            if let (Some(&min_ok), Some(&max_ok), Some(&min_bad), Some(&max_bad)) = (
                ok_ints.iter().min(),
                ok_ints.iter().max(),
                bad_ints.iter().min(),
                bad_ints.iter().max(),
            ) {
                if min_ok > 0 && max_bad <= 0 {
                    candidates.push(ConceptExpr::Cmp {
                        op: CmpOp::Gt,
                        left: Box::new(var.clone()),
                        right: Box::new(ConceptExpr::Const(ConceptValue::Int(0))),
                    });
                }
                if min_ok >= 0 && max_bad < 0 {
                    candidates.push(ConceptExpr::Cmp {
                        op: CmpOp::Ge,
                        left: Box::new(var.clone()),
                        right: Box::new(ConceptExpr::Const(ConceptValue::Int(0))),
                    });
                }
                if min_ok > max_bad {
                    candidates.push(ConceptExpr::Cmp {
                        op: CmpOp::Ge,
                        left: Box::new(var.clone()),
                        right: Box::new(ConceptExpr::Const(ConceptValue::Int(min_ok))),
                    });
                }
                if max_ok < min_bad {
                    candidates.push(ConceptExpr::Cmp {
                        op: CmpOp::Le,
                        left: Box::new(var.clone()),
                        right: Box::new(ConceptExpr::Const(ConceptValue::Int(max_ok))),
                    });
                }
                if max_ok < 0 && min_bad >= 0 {
                    candidates.push(ConceptExpr::Cmp {
                        op: CmpOp::Lt,
                        left: Box::new(var.clone()),
                        right: Box::new(ConceptExpr::Const(ConceptValue::Int(0))),
                    });
                }
            }
            for &bv in &bad_ints {
                if !ok_ints.contains(&bv) {
                    candidates.push(ConceptExpr::Cmp {
                        op: CmpOp::Ne,
                        left: Box::new(var.clone()),
                        right: Box::new(ConceptExpr::Const(ConceptValue::Int(bv))),
                    });
                }
            }
        }

        // Bool checks.
        if ok_vals.iter().all(|v| matches!(v, ConceptValue::Bool(_))) {
            let first = (*ok_vals[0]).clone();
            candidates.push(ConceptExpr::Cmp {
                op: CmpOp::Eq,
                left: Box::new(var.clone()),
                right: Box::new(ConceptExpr::Const(first)),
            });
        }

        // List non-empty check.
        if ok_vals.iter().all(|v| matches!(v, ConceptValue::List(_))) {
            candidates.push(ConceptExpr::Cmp {
                op: CmpOp::Ne,
                left: Box::new(var.clone()),
                right: Box::new(ConceptExpr::Const(ConceptValue::List(Vec::new()))),
            });
        }

        // Str / Concept / Handle exact exclusion or equality checks.
        if bad_vals.len() <= 4 {
            for &bv in &bad_vals {
                if matches!(
                    bv,
                    ConceptValue::Str(_) | ConceptValue::Concept(_) | ConceptValue::Handle { .. }
                ) {
                    candidates.push(ConceptExpr::Cmp {
                        op: CmpOp::Ne,
                        left: Box::new(var.clone()),
                        right: Box::new(ConceptExpr::Const((*bv).clone())),
                    });
                }
            }
        }
        if ok_vals.iter().all(|v| *v == ok_vals[0])
            && matches!(
                ok_vals[0],
                ConceptValue::Str(_) | ConceptValue::Concept(_) | ConceptValue::Handle { .. }
            )
        {
            candidates.push(ConceptExpr::Cmp {
                op: CmpOp::Eq,
                left: Box::new(var),
                right: Box::new(ConceptExpr::Const((*ok_vals[0]).clone())),
            });
        }
    }

    // 3. Single-predicate fast pass.
    let mut partial_ok: Vec<(ConceptExpr, usize)> = Vec::new();
    for cand in candidates {
        if pred_separates_all(
            &cand,
            &prog.success_snapshots,
            &prog.counterexamples,
            library,
            host,
            budget,
        ) {
            return Some(cand);
        }
        // Keep predicates that hold on 100% of successes and reject >= 1 counterexample.
        let ok_all = prog
            .success_snapshots
            .iter()
            .all(|s| eval_predicate_bool(&cand, &s.args, library, host, budget) == Some(true));
        if ok_all {
            let rejected = prog
                .counterexamples
                .iter()
                .filter(|cx| {
                    eval_predicate_bool(&cand, &cx.args, library, host, budget) == Some(false)
                })
                .count();
            if rejected > 0 {
                partial_ok.push((cand, rejected));
            }
        }
    }

    // 4. Greedy 2-predicate conjunction fallback.
    partial_ok.sort_by_key(|a| std::cmp::Reverse(a.1));
    let top_n = partial_ok.len().min(12);
    for a in 0..top_n {
        for b in (a + 1)..top_n {
            let conj = ConceptExpr::And(vec![partial_ok[a].0.clone(), partial_ok[b].0.clone()]);
            if pred_separates_all(
                &conj,
                &prog.success_snapshots,
                &prog.counterexamples,
                library,
                host,
                budget,
            ) {
                return Some(conj);
            }
        }
    }

    None
}

fn collect_all_deps(prog: &ConceptProgram) -> Vec<ConceptId> {
    let mut deps = prog.body.referenced_concepts();
    for pre in &prog.preconditions {
        for d in pre.referenced_concepts() {
            if !deps.contains(&d) {
                deps.push(d);
            }
        }
    }
    deps
}

/// Runs Sleep self-healing repair (`M128-3`):
/// - Ascending `(abstraction_level, concept_id)` order so `L1` fixes precede `L2`/`L3` checks.
/// - Mode A: `If`-branch patching when counterexamples include a verified `recovery_expr`.
/// - Mode B: Contrastive precondition specialization when no recovery trace is available.
/// - Mandatory regression re-verification (`0` prior-success regressions).
/// - Unrepairable programs are retired, tombstoned, and cascade-demoted/retired safely.
pub fn repair_concept_programs_in_sleep(
    library: &mut ConceptProgramLibrary,
    cfg: &RepairConfig,
    candidate_predicates: &[ConceptId],
    host: &mut dyn ProgramHost,
    _epoch: u64,
) -> RepairReport {
    let mut report = RepairReport::default();

    let mut ordered_ids: Vec<(u8, ConceptId)> = library
        .programs
        .iter()
        .filter(|p| p.status != AbstractionStatus::Retired)
        .map(|p| (p.abstraction_level, p.concept_id))
        .collect();
    ordered_ids.sort_by_key(|&(lvl, cid)| (lvl, cid.0));

    for (_, cid) in ordered_ids {
        let Some(prog_snapshot) = library.get(cid).cloned() else {
            continue;
        };
        if prog_snapshot.status == AbstractionStatus::Retired {
            continue;
        }

        let mut repaired_this = false;
        if prog_snapshot.needs_repair() {
            if let Some(pred) = synthesize_discriminating_predicate(
                &prog_snapshot,
                library,
                host,
                candidate_predicates,
                cfg.eval_budget,
            ) {
                // Mode A: If-branch patch if a verified recovery_expr exists on counterexamples.
                let recovery_opt = prog_snapshot
                    .counterexamples
                    .iter()
                    .find_map(|cx| cx.recovery_expr.clone());

                if let Some(recovery_expr) = recovery_opt {
                    let mut candidate_prog = prog_snapshot.clone();
                    let old_body = candidate_prog.body.clone();
                    candidate_prog.body = ConceptExpr::If {
                        cond: Box::new(pred.clone()),
                        then_br: Box::new(old_body),
                        else_br: Box::new(recovery_expr),
                    };
                    candidate_prog.dependencies = collect_all_deps(&candidate_prog);
                    candidate_prog.status = AbstractionStatus::Patched;

                    let mut tmp_lib = library.clone();
                    tmp_lib.upsert(candidate_prog.clone());

                    let mut prior_ok = true;
                    for snap in &prog_snapshot.success_snapshots {
                        let exp = snap.expected.as_ref().or(snap.actual.as_ref());
                        match evaluate_program(cid, &snap.args, &tmp_lib, host, cfg.eval_budget) {
                            Ok(got) => {
                                if let Some(e) = exp {
                                    if &got != e {
                                        prior_ok = false;
                                        break;
                                    }
                                }
                            }
                            Err(_) => {
                                prior_ok = false;
                                break;
                            }
                        }
                    }

                    let mut cx_fixed = true;
                    for cx in &prog_snapshot.counterexamples {
                        match evaluate_program(cid, &cx.args, &tmp_lib, host, cfg.eval_budget) {
                            Ok(got) => {
                                if let Some(e) = cx.expected.as_ref() {
                                    if &got != e {
                                        cx_fixed = false;
                                        break;
                                    }
                                }
                            }
                            Err(_) => {
                                cx_fixed = false;
                                break;
                            }
                        }
                    }

                    if prior_ok && cx_fixed {
                        if let Some(live) = library.get_mut(cid) {
                            live.body = candidate_prog.body;
                            live.dependencies = candidate_prog.dependencies;
                            live.status = AbstractionStatus::Patched;
                            let resolved = std::mem::take(&mut live.counterexamples);
                            for mut r in resolved {
                                r.failure = None;
                                r.actual = r.expected.clone();
                                if live.success_snapshots.len() >= MAX_PROGRAM_SAMPLES {
                                    live.success_snapshots.remove(0);
                                }
                                live.success_snapshots.push(r);
                            }
                        }
                        report.repaired.push(cid);
                        report.patched_if_branch += 1;
                        report.regression_verified += 1;
                        repaired_this = true;
                    } else if !prior_ok {
                        report.prior_success_regressions += 1;
                    }
                }

                // Mode B: Contrastive precondition specialization.
                if !repaired_this {
                    let mut candidate_prog = prog_snapshot.clone();
                    if !candidate_prog.preconditions.contains(&pred) {
                        candidate_prog.preconditions.push(pred);
                    }
                    candidate_prog.dependencies = collect_all_deps(&candidate_prog);
                    candidate_prog.status = AbstractionStatus::Patched;

                    let mut tmp_lib = library.clone();
                    tmp_lib.upsert(candidate_prog.clone());

                    let mut prior_ok = true;
                    for snap in &prog_snapshot.success_snapshots {
                        let exp = snap.expected.as_ref().or(snap.actual.as_ref());
                        match evaluate_program(cid, &snap.args, &tmp_lib, host, cfg.eval_budget) {
                            Ok(got) => {
                                if let Some(e) = exp {
                                    if &got != e {
                                        prior_ok = false;
                                        break;
                                    }
                                }
                            }
                            Err(_) => {
                                prior_ok = false;
                                break;
                            }
                        }
                    }

                    let cx_guarded = prog_snapshot.counterexamples.iter().all(|cx| {
                        matches!(
                            evaluate_program(cid, &cx.args, &tmp_lib, host, cfg.eval_budget),
                            Err(EvalFailure::PreconditionFailed(fc)) if fc == cid
                        )
                    });

                    if prior_ok && cx_guarded {
                        if let Some(live) = library.get_mut(cid) {
                            live.preconditions = candidate_prog.preconditions;
                            live.dependencies = candidate_prog.dependencies;
                            live.status = AbstractionStatus::Patched;
                            live.counterexamples.clear();
                        }
                        report.repaired.push(cid);
                        report.patched_precondition += 1;
                        report.regression_verified += 1;
                        repaired_this = true;
                    } else if !prior_ok {
                        report.prior_success_regressions += 1;
                    }
                }
            }
        }

        if !repaired_this {
            let unrepairable = library
                .get(cid)
                .map(|p| {
                    p.is_unrepairable(cfg)
                        || (p.success_snapshots.is_empty() && p.counterexamples.len() >= 2)
                })
                .unwrap_or(false);
            if unrepairable {
                let (retired_ok, demoted, casc_retired) =
                    library.retire_program_with_cascade(cid, true, Some(host), cfg.eval_budget);
                if retired_ok {
                    report.retired.push(cid);
                    report.tombstoned_signatures += 1;
                    report.cascade_demoted.extend(demoted);
                    report.cascade_retired.extend(casc_retired);
                }
            }
        }
    }

    report
}

// ============================================================================
// M128-2: Pure-Rust Stitch-Style Top-Down Subtree MDL Compressor & 4-Check Guard
// ============================================================================

/// Configuration for the pure-Rust Stitch-style top-down branch-and-bound compressor (`M128-2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchConfig {
    pub min_task_support: usize,
    pub max_arity: u8,
    pub min_mdl_gain: f32,
    pub max_inventions_per_cycle: usize,
    pub max_search_expansions: usize,
    pub min_body_cost: usize,
    pub eval_budget: EvalBudget,
}

impl Default for StitchConfig {
    fn default() -> Self {
        Self {
            min_task_support: 2,
            max_arity: 3,
            min_mdl_gain: 1.0,
            max_inventions_per_cycle: 8,
            max_search_expansions: 4096,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        }
    }
}

/// Summary report emitted by one Sleep Stitch compression pass (`M128-2`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StitchConsolidationReport {
    pub admitted_concepts: Vec<ConceptId>,
    pub rejected_tombstone: usize,
    pub rejected_degenerate: usize,
    pub rejected_contradiction: usize,
    pub rejected_counterfactual: usize,
    pub max_abstraction_level: u8,
    pub nodes_explored: usize,
    pub total_mdl_gain: f32,
}

/// Partial AST template used internally by Stitch top-down branch-and-bound search.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum TemplateExpr {
    /// Unexpanded search hole identified by DFS index.
    Hole(u8),
    /// Abstraction parameter `?i`.
    Param(u8),
    /// Concrete variable reference inside the corpus AST.
    Var(u8),
    Const(ConceptValue),
    Call {
        concept: ConceptId,
        args: Vec<TemplateExpr>,
    },
    Lambda {
        params: u8,
        body: Box<TemplateExpr>,
    },
    Map {
        list: Box<TemplateExpr>,
        func: Box<TemplateExpr>,
    },
    Filter {
        list: Box<TemplateExpr>,
        pred: Box<TemplateExpr>,
    },
    Fold {
        list: Box<TemplateExpr>,
        init: Box<TemplateExpr>,
        func: Box<TemplateExpr>,
    },
    Compose {
        first: Box<TemplateExpr>,
        second: Box<TemplateExpr>,
    },
    Seq(Vec<TemplateExpr>),
    If {
        cond: Box<TemplateExpr>,
        then_br: Box<TemplateExpr>,
        else_br: Box<TemplateExpr>,
    },
    RepeatUntil {
        cond: Box<TemplateExpr>,
        body: Box<TemplateExpr>,
        max_iters: u8,
    },
    Fallback(Vec<TemplateExpr>),
    RelMatch {
        predicate: ConceptId,
        args: Vec<TemplateExpr>,
    },
    And(Vec<TemplateExpr>),
    Not(Box<TemplateExpr>),
    Cmp {
        op: CmpOp,
        left: Box<TemplateExpr>,
        right: Box<TemplateExpr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum HeadKey {
    Var(u8),
    Const(ConceptValue),
    Call(ConceptId, usize),
    Lambda(u8),
    Map,
    Filter,
    Fold,
    Compose,
    Seq(usize),
    If,
    RepeatUntil(u8),
    Fallback(usize),
    RelMatch(ConceptId, usize),
    And(usize),
    Not,
    Cmp(CmpOp),
}

fn head_key_of(expr: &ConceptExpr) -> HeadKey {
    match expr {
        ConceptExpr::Var(i) => HeadKey::Var(*i),
        ConceptExpr::Const(v) => HeadKey::Const(v.clone()),
        ConceptExpr::Call { concept, args } => HeadKey::Call(*concept, args.len()),
        ConceptExpr::Lambda { params, .. } => HeadKey::Lambda(*params),
        ConceptExpr::Map { .. } => HeadKey::Map,
        ConceptExpr::Filter { .. } => HeadKey::Filter,
        ConceptExpr::Fold { .. } => HeadKey::Fold,
        ConceptExpr::Compose { .. } => HeadKey::Compose,
        ConceptExpr::Seq(items) => HeadKey::Seq(items.len()),
        ConceptExpr::If { .. } => HeadKey::If,
        ConceptExpr::RepeatUntil { max_iters, .. } => HeadKey::RepeatUntil(*max_iters),
        ConceptExpr::Fallback(items) => HeadKey::Fallback(items.len()),
        ConceptExpr::RelMatch { predicate, args } => HeadKey::RelMatch(*predicate, args.len()),
        ConceptExpr::And(items) => HeadKey::And(items.len()),
        ConceptExpr::Not(_) => HeadKey::Not,
        ConceptExpr::Cmp { op, .. } => HeadKey::Cmp(*op),
    }
}

fn children_of(expr: &ConceptExpr) -> Vec<&ConceptExpr> {
    match expr {
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => Vec::new(),
        ConceptExpr::Call { args, .. } | ConceptExpr::RelMatch { args, .. } => {
            args.iter().collect()
        }
        ConceptExpr::Lambda { body, .. } | ConceptExpr::Not(body) => vec![body.as_ref()],
        ConceptExpr::Map { list, func } => vec![list.as_ref(), func.as_ref()],
        ConceptExpr::Filter { list, pred } => vec![list.as_ref(), pred.as_ref()],
        ConceptExpr::Fold { list, init, func } => {
            vec![list.as_ref(), init.as_ref(), func.as_ref()]
        }
        ConceptExpr::Compose { first, second } => vec![first.as_ref(), second.as_ref()],
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) | ConceptExpr::And(items) => {
            items.iter().collect()
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => vec![cond.as_ref(), then_br.as_ref(), else_br.as_ref()],
        ConceptExpr::RepeatUntil { cond, body, .. } => vec![cond.as_ref(), body.as_ref()],
        ConceptExpr::Cmp { left, right, .. } => vec![left.as_ref(), right.as_ref()],
    }
}

fn template_from_head(head: &HeadKey, next_hole: &mut u8) -> (TemplateExpr, Vec<u8>) {
    let mut holes = Vec::new();
    let mut mk = || {
        let h = *next_hole;
        *next_hole = next_hole.saturating_add(1);
        holes.push(h);
        TemplateExpr::Hole(h)
    };
    let expr = match head {
        HeadKey::Var(i) => TemplateExpr::Var(*i),
        HeadKey::Const(v) => TemplateExpr::Const(v.clone()),
        HeadKey::Call(cid, n) => TemplateExpr::Call {
            concept: *cid,
            args: (0..*n).map(|_| mk()).collect(),
        },
        HeadKey::Lambda(p) => TemplateExpr::Lambda {
            params: *p,
            body: Box::new(mk()),
        },
        HeadKey::Map => TemplateExpr::Map {
            list: Box::new(mk()),
            func: Box::new(mk()),
        },
        HeadKey::Filter => TemplateExpr::Filter {
            list: Box::new(mk()),
            pred: Box::new(mk()),
        },
        HeadKey::Fold => TemplateExpr::Fold {
            list: Box::new(mk()),
            init: Box::new(mk()),
            func: Box::new(mk()),
        },
        HeadKey::Compose => TemplateExpr::Compose {
            first: Box::new(mk()),
            second: Box::new(mk()),
        },
        HeadKey::Seq(n) => TemplateExpr::Seq((0..*n).map(|_| mk()).collect()),
        HeadKey::If => TemplateExpr::If {
            cond: Box::new(mk()),
            then_br: Box::new(mk()),
            else_br: Box::new(mk()),
        },
        HeadKey::RepeatUntil(m) => TemplateExpr::RepeatUntil {
            cond: Box::new(mk()),
            body: Box::new(mk()),
            max_iters: *m,
        },
        HeadKey::Fallback(n) => TemplateExpr::Fallback((0..*n).map(|_| mk()).collect()),
        HeadKey::RelMatch(p, n) => TemplateExpr::RelMatch {
            predicate: *p,
            args: (0..*n).map(|_| mk()).collect(),
        },
        HeadKey::And(n) => TemplateExpr::And((0..*n).map(|_| mk()).collect()),
        HeadKey::Not => TemplateExpr::Not(Box::new(mk())),
        HeadKey::Cmp(op) => TemplateExpr::Cmp {
            op: *op,
            left: Box::new(mk()),
            right: Box::new(mk()),
        },
    };
    (expr, holes)
}

impl TemplateExpr {
    fn first_hole(&self) -> Option<u8> {
        match self {
            Self::Hole(h) => Some(*h),
            Self::Param(_) | Self::Var(_) | Self::Const(_) => None,
            Self::Call { args, .. } | Self::RelMatch { args, .. } => {
                args.iter().find_map(Self::first_hole)
            }
            Self::Lambda { body, .. } | Self::Not(body) => body.first_hole(),
            Self::Map { list, func } => list.first_hole().or_else(|| func.first_hole()),
            Self::Filter { list, pred } => list.first_hole().or_else(|| pred.first_hole()),
            Self::Fold { list, init, func } => list
                .first_hole()
                .or_else(|| init.first_hole())
                .or_else(|| func.first_hole()),
            Self::Compose { first, second } => first.first_hole().or_else(|| second.first_hole()),
            Self::Seq(items) | Self::Fallback(items) | Self::And(items) => {
                items.iter().find_map(Self::first_hole)
            }
            Self::If {
                cond,
                then_br,
                else_br,
            } => cond
                .first_hole()
                .or_else(|| then_br.first_hole())
                .or_else(|| else_br.first_hole()),
            Self::RepeatUntil { cond, body, .. } => {
                cond.first_hole().or_else(|| body.first_hole())
            }
            Self::Cmp { left, right, .. } => left.first_hole().or_else(|| right.first_hole()),
        }
    }

    fn replace_hole(&self, target: u8, replacement: &TemplateExpr) -> TemplateExpr {
        match self {
            Self::Hole(h) if *h == target => replacement.clone(),
            Self::Hole(h) => Self::Hole(*h),
            Self::Param(p) => Self::Param(*p),
            Self::Var(v) => Self::Var(*v),
            Self::Const(v) => Self::Const(v.clone()),
            Self::Call { concept, args } => Self::Call {
                concept: *concept,
                args: args
                    .iter()
                    .map(|a| a.replace_hole(target, replacement))
                    .collect(),
            },
            Self::Lambda { params, body } => Self::Lambda {
                params: *params,
                body: Box::new(body.replace_hole(target, replacement)),
            },
            Self::Map { list, func } => Self::Map {
                list: Box::new(list.replace_hole(target, replacement)),
                func: Box::new(func.replace_hole(target, replacement)),
            },
            Self::Filter { list, pred } => Self::Filter {
                list: Box::new(list.replace_hole(target, replacement)),
                pred: Box::new(pred.replace_hole(target, replacement)),
            },
            Self::Fold { list, init, func } => Self::Fold {
                list: Box::new(list.replace_hole(target, replacement)),
                init: Box::new(init.replace_hole(target, replacement)),
                func: Box::new(func.replace_hole(target, replacement)),
            },
            Self::Compose { first, second } => Self::Compose {
                first: Box::new(first.replace_hole(target, replacement)),
                second: Box::new(second.replace_hole(target, replacement)),
            },
            Self::Seq(items) => Self::Seq(
                items
                    .iter()
                    .map(|i| i.replace_hole(target, replacement))
                    .collect(),
            ),
            Self::If {
                cond,
                then_br,
                else_br,
            } => Self::If {
                cond: Box::new(cond.replace_hole(target, replacement)),
                then_br: Box::new(then_br.replace_hole(target, replacement)),
                else_br: Box::new(else_br.replace_hole(target, replacement)),
            },
            Self::RepeatUntil {
                cond,
                body,
                max_iters,
            } => Self::RepeatUntil {
                cond: Box::new(cond.replace_hole(target, replacement)),
                body: Box::new(body.replace_hole(target, replacement)),
                max_iters: *max_iters,
            },
            Self::Fallback(items) => Self::Fallback(
                items
                    .iter()
                    .map(|i| i.replace_hole(target, replacement))
                    .collect(),
            ),
            Self::RelMatch { predicate, args } => Self::RelMatch {
                predicate: *predicate,
                args: args
                    .iter()
                    .map(|a| a.replace_hole(target, replacement))
                    .collect(),
            },
            Self::And(items) => Self::And(
                items
                    .iter()
                    .map(|i| i.replace_hole(target, replacement))
                    .collect(),
            ),
            Self::Not(inner) => Self::Not(Box::new(inner.replace_hole(target, replacement))),
            Self::Cmp { op, left, right } => Self::Cmp {
                op: *op,
                left: Box::new(left.replace_hole(target, replacement)),
                right: Box::new(right.replace_hole(target, replacement)),
            },
        }
    }

    fn ast_cost(&self) -> usize {
        match self {
            Self::Hole(_) | Self::Param(_) | Self::Var(_) | Self::Const(_) => 1,
            Self::Call { args, .. } | Self::RelMatch { args, .. } => {
                1 + args.iter().map(Self::ast_cost).sum::<usize>()
            }
            Self::Lambda { body, .. } | Self::Not(body) => 1 + body.ast_cost(),
            Self::Map { list, func } => 1 + list.ast_cost() + func.ast_cost(),
            Self::Filter { list, pred } => 1 + list.ast_cost() + pred.ast_cost(),
            Self::Fold { list, init, func } => {
                1 + list.ast_cost() + init.ast_cost() + func.ast_cost()
            }
            Self::Compose { first, second } => 1 + first.ast_cost() + second.ast_cost(),
            Self::Seq(items) | Self::Fallback(items) | Self::And(items) => {
                1 + items.iter().map(Self::ast_cost).sum::<usize>()
            }
            Self::If {
                cond,
                then_br,
                else_br,
            } => 1 + cond.ast_cost() + then_br.ast_cost() + else_br.ast_cost(),
            Self::RepeatUntil { cond, body, .. } => 1 + cond.ast_cost() + body.ast_cost(),
            Self::Cmp { left, right, .. } => 1 + left.ast_cost() + right.ast_cost(),
        }
    }

    /// Convert a fully concrete (hole-free) template into a closed `ConceptExpr`.
    /// Bound `Lambda` variables remain `< bound_offset`; abstraction `Param(p)` becomes
    /// `Var(bound_offset + p)` so parameters never collide with inner lambda bindings.
    fn to_concept_expr(&self) -> Option<ConceptExpr> {
        self.to_concept_expr_inner(0)
    }

    fn to_concept_expr_inner(&self, bound_offset: u8) -> Option<ConceptExpr> {
        match self {
            Self::Hole(_) => None,
            Self::Param(p) => Some(ConceptExpr::Var(bound_offset.saturating_add(*p))),
            Self::Var(v) => Some(ConceptExpr::Var(*v)),
            Self::Const(v) => Some(ConceptExpr::Const(v.clone())),
            Self::Call { concept, args } => Some(ConceptExpr::Call {
                concept: *concept,
                args: args
                    .iter()
                    .map(|a| a.to_concept_expr_inner(bound_offset))
                    .collect::<Option<Vec<_>>>()?,
            }),
            Self::Lambda { params, body } => Some(ConceptExpr::Lambda {
                params: *params,
                body: Box::new(body.to_concept_expr_inner(bound_offset.saturating_add(*params))?),
            }),
            Self::Map { list, func } => Some(ConceptExpr::Map {
                list: Box::new(list.to_concept_expr_inner(bound_offset)?),
                func: Box::new(func.to_concept_expr_inner(bound_offset)?),
            }),
            Self::Filter { list, pred } => Some(ConceptExpr::Filter {
                list: Box::new(list.to_concept_expr_inner(bound_offset)?),
                pred: Box::new(pred.to_concept_expr_inner(bound_offset)?),
            }),
            Self::Fold { list, init, func } => Some(ConceptExpr::Fold {
                list: Box::new(list.to_concept_expr_inner(bound_offset)?),
                init: Box::new(init.to_concept_expr_inner(bound_offset)?),
                func: Box::new(func.to_concept_expr_inner(bound_offset)?),
            }),
            Self::Compose { first, second } => Some(ConceptExpr::Compose {
                first: Box::new(first.to_concept_expr_inner(bound_offset)?),
                second: Box::new(second.to_concept_expr_inner(bound_offset.saturating_add(1))?),
            }),
            Self::Seq(items) => Some(ConceptExpr::Seq(
                items
                    .iter()
                    .map(|i| i.to_concept_expr_inner(bound_offset))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::If {
                cond,
                then_br,
                else_br,
            } => Some(ConceptExpr::If {
                cond: Box::new(cond.to_concept_expr_inner(bound_offset)?),
                then_br: Box::new(then_br.to_concept_expr_inner(bound_offset)?),
                else_br: Box::new(else_br.to_concept_expr_inner(bound_offset)?),
            }),
            Self::RepeatUntil {
                cond,
                body,
                max_iters,
            } => Some(ConceptExpr::RepeatUntil {
                cond: Box::new(cond.to_concept_expr_inner(bound_offset)?),
                body: Box::new(body.to_concept_expr_inner(bound_offset)?),
                max_iters: *max_iters,
            }),
            Self::Fallback(items) => Some(ConceptExpr::Fallback(
                items
                    .iter()
                    .map(|i| i.to_concept_expr_inner(bound_offset))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::RelMatch { predicate, args } => Some(ConceptExpr::RelMatch {
                predicate: *predicate,
                args: args
                    .iter()
                    .map(|a| a.to_concept_expr_inner(bound_offset))
                    .collect::<Option<Vec<_>>>()?,
            }),
            Self::And(items) => Some(ConceptExpr::And(
                items
                    .iter()
                    .map(|i| i.to_concept_expr_inner(bound_offset))
                    .collect::<Option<Vec<_>>>()?,
            )),
            Self::Not(inner) => Some(ConceptExpr::Not(Box::new(
                inner.to_concept_expr_inner(bound_offset)?,
            ))),
            Self::Cmp { op, left, right } => Some(ConceptExpr::Cmp {
                op: *op,
                left: Box::new(left.to_concept_expr_inner(bound_offset)?),
                right: Box::new(right.to_concept_expr_inner(bound_offset)?),
            }),
        }
    }

    fn is_pure_relational(&self) -> bool {
        matches!(
            self,
            Self::RelMatch { .. } | Self::And(_) | Self::Not(_) | Self::Cmp { .. }
        )
    }
}

/// Arena-indexed occurrence of a subtree (or contiguous `Seq`/`And` slice) across the corpus.
#[derive(Debug, Clone)]
struct SubtreeOcc {
    trace_idx: usize,
    task_id: u64,
    /// Span identifier used to prevent overlapping double-counting inside the same trace.
    node_id: usize,
    ancestor_ids: Vec<usize>,
    expr: ConceptExpr,
    expr_cost: usize,
}

/// One active match of a partial `TemplateExpr` against a corpus occurrence.
#[derive(Debug, Clone)]
struct StitchMatch {
    occ_idx: usize,
    hole_nodes: BTreeMap<u8, ConceptExpr>,
    param_bindings: Vec<ConceptExpr>,
}

fn head_key_sort_key(hk: &HeadKey) -> String {
    match hk {
        HeadKey::Var(v) => format!("00:var:{v}"),
        HeadKey::Const(val) => {
            let mut s = String::from("01:const:");
            val.canonical_key(&mut s);
            s
        }
        HeadKey::Call(cid, arity) => format!("02:call:{:010}:{arity}", cid.0),
        HeadKey::Lambda(p) => format!("03:lam:{p}"),
        HeadKey::Map => "04:map".to_string(),
        HeadKey::Filter => "05:filter".to_string(),
        HeadKey::Fold => "06:fold".to_string(),
        HeadKey::Compose => "07:compose".to_string(),
        HeadKey::Seq(n) => format!("08:seq:{n}"),
        HeadKey::If => "09:if".to_string(),
        HeadKey::RepeatUntil(n) => format!("10:repeat:{n}"),
        HeadKey::Fallback(n) => format!("11:fallback:{n}"),
        HeadKey::RelMatch(cid, arity) => format!("12:rel:{:010}:{arity}", cid.0),
        HeadKey::And(n) => format!("13:and:{n}"),
        HeadKey::Not => "14:not".to_string(),
        HeadKey::Cmp(op) => format!("15:cmp:{}", op.as_str()),
    }
}

#[derive(Debug, Clone)]
struct SearchState {
    upper_bound: f32,
    template: TemplateExpr,
    next_hole: u8,
    next_param: u8,
    seq_id: u64,
    /// Number of enclosing `Lambda`-bound variables in scope at each open hole.
    hole_bound_vars: BTreeMap<u8, u8>,
    matches: Vec<StitchMatch>,
}

impl PartialEq for SearchState {
    fn eq(&self, other: &Self) -> bool {
        self.upper_bound.to_bits() == other.upper_bound.to_bits()
            && self.next_param == other.next_param
            && self.seq_id == other.seq_id
    }
}

impl Eq for SearchState {}

impl PartialOrd for SearchState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SearchState {
    fn cmp(&self, other: &Self) -> Ordering {
        self.upper_bound
            .total_cmp(&other.upper_bound)
            .then_with(|| other.next_param.cmp(&self.next_param))
            .then_with(|| other.seq_id.cmp(&self.seq_id))
    }
}

#[derive(Debug, Clone)]
struct FoundCandidate {
    body: ConceptExpr,
    arity: u8,
    mdl_gain: f32,
    support: usize,
    is_relational: bool,
}

fn collect_occurrences(
    traces: &[ProgramTrace],
    min_body_cost: usize,
) -> Vec<SubtreeOcc> {
    let mut occs = Vec::new();
    let mut next_node_id = 1usize;
    for (trace_idx, tr) in traces.iter().enumerate() {
        let mut ancestors = Vec::new();
        collect_occ_rec(
            trace_idx,
            tr.task_id,
            &tr.expr,
            min_body_cost,
            &mut next_node_id,
            &mut ancestors,
            &mut occs,
        );
    }
    occs
}

fn collect_occ_rec(
    trace_idx: usize,
    task_id: u64,
    expr: &ConceptExpr,
    min_body_cost: usize,
    next_node_id: &mut usize,
    ancestors: &mut Vec<usize>,
    occs: &mut Vec<SubtreeOcc>,
) {
    let my_id = *next_node_id;
    *next_node_id += 1;
    let cost = expr.ast_cost();
    if cost >= min_body_cost {
        occs.push(SubtreeOcc {
            trace_idx,
            task_id,
            node_id: my_id,
            ancestor_ids: ancestors.clone(),
            expr: expr.clone(),
            expr_cost: cost,
        });
    }
    // Also expose contiguous 2..=4 slices of `Seq`/`And` for multi-step macro discovery.
    match expr {
        ConceptExpr::Seq(items) if items.len() > 2 => {
            for len in 2..=items.len().min(4) {
                if len == items.len() {
                    continue;
                }
                for start in 0..=items.len() - len {
                    let slice = ConceptExpr::Seq(items[start..start + len].to_vec());
                    let sc = slice.ast_cost();
                    if sc >= min_body_cost {
                        let sid = *next_node_id;
                        *next_node_id += 1;
                        occs.push(SubtreeOcc {
                            trace_idx,
                            task_id,
                            node_id: sid,
                            ancestor_ids: ancestors.clone(),
                            expr: slice,
                            expr_cost: sc,
                        });
                    }
                }
            }
        }
        ConceptExpr::And(items) if items.len() > 2 => {
            for len in 2..=items.len().min(4) {
                if len == items.len() {
                    continue;
                }
                for start in 0..=items.len() - len {
                    let slice = ConceptExpr::And(items[start..start + len].to_vec());
                    let sc = slice.ast_cost();
                    if sc >= min_body_cost {
                        let sid = *next_node_id;
                        *next_node_id += 1;
                        occs.push(SubtreeOcc {
                            trace_idx,
                            task_id,
                            node_id: sid,
                            ancestor_ids: ancestors.clone(),
                            expr: slice,
                            expr_cost: sc,
                        });
                    }
                }
            }
        }
        _ => {}
    }
    ancestors.push(my_id);
    for child in children_of(expr) {
        collect_occ_rec(
            trace_idx,
            task_id,
            child,
            min_body_cost,
            next_node_id,
            ancestors,
            occs,
        );
    }
    ancestors.pop();
}

fn distinct_task_count(matches: &[StitchMatch], occs: &[SubtreeOcc]) -> usize {
    let mut seen = HashSet::new();
    for m in matches {
        seen.insert(occs[m.occ_idx].task_id);
    }
    seen.len()
}

/// Greedy non-overlapping selection (largest savings first) used for admissible UB and exact ΔMDL.
fn select_non_overlapping(
    matches: &[StitchMatch],
    occs: &[SubtreeOcc],
    _arity: usize,
) -> (Vec<usize>, f32) {
    let mut scored: Vec<(usize, f32)> = matches
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let occ = &occs[m.occ_idx];
            let param_cost: usize = m.param_bindings.iter().map(ConceptExpr::ast_cost).sum();
            let saving = (occ.expr_cost as f32) - (1.0 + param_cost as f32);
            (idx, saving.max(0.0))
        })
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut chosen = Vec::new();
    let mut used_nodes_by_trace: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut total_saving = 0.0f32;
    for (m_idx, saving) in scored {
        if saving <= 0.0 {
            continue;
        }
        let occ = &occs[matches[m_idx].occ_idx];
        let used = used_nodes_by_trace.entry(occ.trace_idx).or_default();
        if used.contains(&occ.node_id) || occ.ancestor_ids.iter().any(|a| used.contains(a)) {
            continue;
        }
        used.insert(occ.node_id);
        chosen.push(m_idx);
        total_saving += saving;
    }
    (chosen, total_saving)
}

fn compute_upper_bound(
    template: &TemplateExpr,
    matches: &[StitchMatch],
    occs: &[SubtreeOcc],
    next_param: u8,
) -> f32 {
    let mut saving_by_trace: Vec<(usize, f32)> = matches
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let occ = &occs[m.occ_idx];
            let committed_arg_cost: usize =
                m.param_bindings.iter().map(ConceptExpr::ast_cost).sum();
            let max_s = (occ.expr_cost as f32) - 1.0 - (committed_arg_cost as f32);
            (idx, max_s.max(0.0))
        })
        .collect();
    saving_by_trace.sort_by(|a, b| b.1.total_cmp(&a.1));

    let mut used_by_trace: HashMap<usize, HashSet<usize>> = HashMap::new();
    let mut total_ub = 0.0f32;
    for (m_idx, s) in saving_by_trace {
        if s <= 0.0 {
            continue;
        }
        let occ = &occs[matches[m_idx].occ_idx];
        let used = used_by_trace.entry(occ.trace_idx).or_default();
        if used.contains(&occ.node_id) || occ.ancestor_ids.iter().any(|a| used.contains(a)) {
            continue;
        }
        used.insert(occ.node_id);
        total_ub += s;
    }
    // Definition cost lower bound: at least current template cost (minus 0 for holes since each hole >= 1 node).
    let def_cost_lb = (template.ast_cost() as f32) * 0.5 + (next_param as f32) * 0.25;
    total_ub - def_cost_lb
}

/// Pure-Rust top-down branch-and-bound Stitch search returning the best MDL candidate
/// not yet rejected by `rejected_sigs`.
fn find_best_stitch_candidate(
    traces: &[ProgramTrace],
    cfg: &StitchConfig,
    rejected_sigs: &HashSet<String>,
    tombstones: &VecDeque<String>,
    host: Option<&dyn ProgramHost>,
) -> (Option<FoundCandidate>, usize, usize) {
    let occs = collect_occurrences(traces, cfg.min_body_cost);
    if occs.is_empty() {
        return (None, 0, 0);
    }

    let mut heap: BinaryHeap<SearchState> = BinaryHeap::new();
    let initial_matches: Vec<StitchMatch> = (0..occs.len())
        .map(|i| {
            let mut hole_nodes = BTreeMap::new();
            hole_nodes.insert(0u8, occs[i].expr.clone());
            StitchMatch {
                occ_idx: i,
                hole_nodes,
                param_bindings: Vec::new(),
            }
        })
        .collect();
    if distinct_task_count(&initial_matches, &occs) < cfg.min_task_support {
        return (None, 0, 0);
    }

    let root = TemplateExpr::Hole(0);
    let root_ub = compute_upper_bound(&root, &initial_matches, &occs, 0);
    let mut root_bounds = BTreeMap::new();
    root_bounds.insert(0u8, 0u8);
    let mut next_seq: u64 = 0;
    heap.push(SearchState {
        upper_bound: root_ub,
        template: root,
        next_hole: 1,
        next_param: 0,
        seq_id: next_seq,
        hole_bound_vars: root_bounds,
        matches: initial_matches,
    });

    let mut best: Option<FoundCandidate> = None;
    let mut best_gain = cfg.min_mdl_gain - 1e-6;
    let mut expanded = 0usize;
    let mut tombstone_hits = 0usize;

    while let Some(state) = heap.pop() {
        if state.upper_bound <= best_gain || expanded >= cfg.max_search_expansions {
            break;
        }
        expanded += 1;

        let Some(hole_id) = state.template.first_hole() else {
            // Complete abstraction candidate! Compute exact non-overlapping ΔMDL.
            let Some(body) = state.template.to_concept_expr() else {
                continue;
            };
            if body.is_trivial_wrapper() || body.ast_cost() < cfg.min_body_cost {
                continue;
            }
            let sig = body.canonical_signature(state.next_param);
            if tombstones.iter().any(|t| t == &sig) {
                tombstone_hits += 1;
                continue;
            }
            if rejected_sigs.contains(&sig) {
                continue;
            }
            let (chosen, total_saving) =
                select_non_overlapping(&state.matches, &occs, state.next_param as usize);
            let support = {
                let mut tasks = HashSet::new();
                for &idx in &chosen {
                    tasks.insert(occs[state.matches[idx].occ_idx].task_id);
                }
                tasks.len()
            };
            if support < cfg.min_task_support {
                continue;
            }
            // Definition cost: AST cost of body (compactly amortized by reuse).
            let def_cost = (body.ast_cost() as f32) * 0.5 + (state.next_param as f32) * 0.25;
            let mdl_gain = total_saving - def_cost;
            if host.is_some_and(|h| {
                h.reject_stitch_abstraction(&body, state.next_param, support, mdl_gain)
            }) {
                continue;
            }
            let is_better = match &best {
                None => mdl_gain >= cfg.min_mdl_gain,
                Some(prev) => {
                    if mdl_gain > best_gain + 1e-5 {
                        true
                    } else if (mdl_gain - best_gain).abs() <= 1e-5 {
                        state.next_param > prev.arity
                            || (state.next_param == prev.arity
                                && sig < prev.body.canonical_signature(prev.arity))
                    } else {
                        false
                    }
                }
            };
            if is_better && mdl_gain >= cfg.min_mdl_gain {
                best_gain = mdl_gain;
                let _ = chosen;
                best = Some(FoundCandidate {
                    body,
                    arity: state.next_param,
                    mdl_gain,
                    support,
                    is_relational: state.template.is_pure_relational(),
                });
            }
            continue;
        };

        // Branch 1: Specialize `hole_id` by concrete AST head constructor.
        // Free variables (idx >= bound_at_hole) must be abstracted via Branch 2/3, never left unbound.
        let bound_at_hole = state.hole_bound_vars.get(&hole_id).copied().unwrap_or(0);
        let mut by_head: BTreeMap<String, (HeadKey, Vec<usize>)> = BTreeMap::new();
        for (m_idx, m) in state.matches.iter().enumerate() {
            if let Some(sub) = m.hole_nodes.get(&hole_id) {
                let hk = head_key_of(sub);
                if matches!(hk, HeadKey::Var(v) if v >= bound_at_hole) {
                    continue;
                }
                let sort_k = head_key_sort_key(&hk);
                by_head
                    .entry(sort_k)
                    .or_insert_with(|| (hk, Vec::new()))
                    .1
                    .push(m_idx);
            }
        }
        for (_k, (head, group_indices)) in by_head {
            let mut next_hole = state.next_hole;
            let (head_tpl, new_holes) = template_from_head(&head, &mut next_hole);
            let new_tpl = state.template.replace_hole(hole_id, &head_tpl);
            let mut child_bounds = state.hole_bound_vars.clone();
            child_bounds.remove(&hole_id);
            match head {
                HeadKey::Lambda(p) => {
                    let child_bound = bound_at_hole.saturating_add(p);
                    for &h in &new_holes {
                        child_bounds.insert(h, child_bound);
                    }
                }
                HeadKey::Compose => {
                    // `Compose`'s `first` sees `bound_at_hole`; `second` sees `mid` at Var(0).
                    if let Some(&h_first) = new_holes.first() {
                        child_bounds.insert(h_first, bound_at_hole);
                    }
                    if let Some(&h_second) = new_holes.get(1) {
                        child_bounds.insert(h_second, bound_at_hole.saturating_add(1));
                    }
                }
                _ => {
                    for &h in &new_holes {
                        child_bounds.insert(h, bound_at_hole);
                    }
                }
            }
            let mut child_matches = Vec::with_capacity(group_indices.len());
            for m_idx in group_indices {
                let mut cm = state.matches[m_idx].clone();
                if let Some(sub) = cm.hole_nodes.remove(&hole_id) {
                    let sub_children = children_of(&sub);
                    for (h, ch) in new_holes.iter().zip(sub_children) {
                        cm.hole_nodes.insert(*h, ch.clone());
                    }
                    child_matches.push(cm);
                }
            }
            if distinct_task_count(&child_matches, &occs) < cfg.min_task_support {
                continue;
            }
            let ub = compute_upper_bound(&new_tpl, &child_matches, &occs, state.next_param);
            if ub > best_gain {
                next_seq += 1;
                heap.push(SearchState {
                    upper_bound: ub,
                    template: new_tpl,
                    next_hole,
                    next_param: state.next_param,
                    seq_id: next_seq,
                    hole_bound_vars: child_bounds,
                    matches: child_matches,
                });
            }
        }

        // Branch 2: Abstract `hole_id` into a fresh parameter `?next_param` (never at root).
        if hole_id != 0 && state.next_param < cfg.max_arity {
            let new_tpl = state
                .template
                .replace_hole(hole_id, &TemplateExpr::Param(state.next_param));
            let mut child_bounds = state.hole_bound_vars.clone();
            child_bounds.remove(&hole_id);
            let mut child_matches = Vec::with_capacity(state.matches.len());
            for m in &state.matches {
                let mut cm = m.clone();
                if let Some(sub) = cm.hole_nodes.remove(&hole_id) {
                    // Do not capture lambda-bound inner vars into outer abstraction arguments.
                    if sub.has_free_var_below(bound_at_hole) {
                        continue;
                    }
                    cm.param_bindings
                        .push(sub.unshift_free_vars(bound_at_hole));
                    child_matches.push(cm);
                }
            }
            if distinct_task_count(&child_matches, &occs) >= cfg.min_task_support {
                let ub =
                    compute_upper_bound(&new_tpl, &child_matches, &occs, state.next_param + 1);
                if ub > best_gain {
                    next_seq += 1;
                    heap.push(SearchState {
                        upper_bound: ub,
                        template: new_tpl,
                        next_hole: state.next_hole,
                        next_param: state.next_param + 1,
                        seq_id: next_seq,
                        hole_bound_vars: child_bounds,
                        matches: child_matches,
                    });
                }
            }
        }

        // Branch 3: Reuse an existing parameter `?p` (discovers relational joins / repeated guards).
        if hole_id != 0 {
            for p in 0..state.next_param {
                let child_matches: Vec<StitchMatch> = state
                    .matches
                    .iter()
                    .filter_map(|m| {
                        let sub = m.hole_nodes.get(&hole_id)?;
                        if sub.has_free_var_below(bound_at_hole) {
                            return None;
                        }
                        let bound = m.param_bindings.get(p as usize)?;
                        let unshifted = sub.unshift_free_vars(bound_at_hole);
                        if &unshifted == bound {
                            let mut cm = m.clone();
                            cm.hole_nodes.remove(&hole_id);
                            Some(cm)
                        } else {
                            None
                        }
                    })
                    .collect();
                if distinct_task_count(&child_matches, &occs) < cfg.min_task_support {
                    continue;
                }
                let new_tpl = state
                    .template
                    .replace_hole(hole_id, &TemplateExpr::Param(p));
                let mut child_bounds = state.hole_bound_vars.clone();
                child_bounds.remove(&hole_id);
                let ub = compute_upper_bound(&new_tpl, &child_matches, &occs, state.next_param);
                if ub > best_gain {
                    next_seq += 1;
                    heap.push(SearchState {
                        upper_bound: ub,
                        template: new_tpl,
                        next_hole: state.next_hole,
                        next_param: state.next_param,
                        seq_id: next_seq,
                        hole_bound_vars: child_bounds,
                        matches: child_matches,
                    });
                }
            }
        }
    }

    (best, expanded, tombstone_hits)
}

/// Match `pattern` (where `Var(bound_offset..bound_offset+arity)` act as parameter slots)
/// against `expr`.
pub fn match_pattern(
    pattern: &ConceptExpr,
    expr: &ConceptExpr,
    arity: u8,
) -> Option<Vec<ConceptExpr>> {
    let mut bindings: Vec<Option<ConceptExpr>> = vec![None; arity as usize];
    if match_pattern_rec(pattern, expr, 0, &mut bindings) {
        bindings.into_iter().collect()
    } else {
        None
    }
}

fn match_pattern_rec(
    pattern: &ConceptExpr,
    expr: &ConceptExpr,
    bound_offset: u8,
    bindings: &mut [Option<ConceptExpr>],
) -> bool {
    if let ConceptExpr::Var(idx) = pattern {
        if *idx >= bound_offset {
            let slot = (*idx - bound_offset) as usize;
            if slot < bindings.len() {
                if expr.has_free_var_below(bound_offset) {
                    return false;
                }
                let unshifted = expr.unshift_free_vars(bound_offset);
                if let Some(existing) = &bindings[slot] {
                    return existing == &unshifted;
                }
                bindings[slot] = Some(unshifted);
                return true;
            }
        } else {
            return matches!(expr, ConceptExpr::Var(b) if b == idx);
        }
    }
    match (pattern, expr) {
        (ConceptExpr::Var(a), ConceptExpr::Var(b)) => a == b,
        (ConceptExpr::Const(a), ConceptExpr::Const(b)) => a == b,
        (
            ConceptExpr::Call {
                concept: ca,
                args: aa,
            },
            ConceptExpr::Call {
                concept: cb,
                args: ab,
            },
        ) => {
            ca == cb
                && aa.len() == ab.len()
                && aa
                    .iter()
                    .zip(ab.iter())
                    .all(|(x, y)| match_pattern_rec(x, y, bound_offset, bindings))
        }
        (
            ConceptExpr::Lambda {
                params: pa,
                body: ba,
            },
            ConceptExpr::Lambda {
                params: pb,
                body: bb,
            },
        ) => {
            pa == pb
                && match_pattern_rec(ba, bb, bound_offset.saturating_add(*pa), bindings)
        }
        (
            ConceptExpr::Map { list: la, func: fa },
            ConceptExpr::Map { list: lb, func: fb },
        ) => {
            match_pattern_rec(la, lb, bound_offset, bindings)
                && match_pattern_rec(fa, fb, bound_offset, bindings)
        }
        (
            ConceptExpr::Filter { list: la, pred: pa },
            ConceptExpr::Filter { list: lb, pred: pb },
        ) => {
            match_pattern_rec(la, lb, bound_offset, bindings)
                && match_pattern_rec(pa, pb, bound_offset, bindings)
        }
        (
            ConceptExpr::Fold {
                list: la,
                init: ia,
                func: fa,
            },
            ConceptExpr::Fold {
                list: lb,
                init: ib,
                func: fb,
            },
        ) => {
            match_pattern_rec(la, lb, bound_offset, bindings)
                && match_pattern_rec(ia, ib, bound_offset, bindings)
                && match_pattern_rec(fa, fb, bound_offset, bindings)
        }
        (
            ConceptExpr::Compose {
                first: fa,
                second: sa,
            },
            ConceptExpr::Compose {
                first: fb,
                second: sb,
            },
        ) => {
            match_pattern_rec(fa, fb, bound_offset, bindings)
                && match_pattern_rec(sa, sb, bound_offset.saturating_add(1), bindings)
        }
        (ConceptExpr::Seq(a), ConceptExpr::Seq(b))
        | (ConceptExpr::Fallback(a), ConceptExpr::Fallback(b))
        | (ConceptExpr::And(a), ConceptExpr::And(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| match_pattern_rec(x, y, bound_offset, bindings))
        }
        (
            ConceptExpr::If {
                cond: ca,
                then_br: ta,
                else_br: ea,
            },
            ConceptExpr::If {
                cond: cb,
                then_br: tb,
                else_br: eb,
            },
        ) => {
            match_pattern_rec(ca, cb, bound_offset, bindings)
                && match_pattern_rec(ta, tb, bound_offset, bindings)
                && match_pattern_rec(ea, eb, bound_offset, bindings)
        }
        (
            ConceptExpr::RepeatUntil {
                cond: ca,
                body: ba,
                max_iters: ma,
            },
            ConceptExpr::RepeatUntil {
                cond: cb,
                body: bb,
                max_iters: mb,
            },
        ) => {
            ma == mb
                && match_pattern_rec(ca, cb, bound_offset, bindings)
                && match_pattern_rec(ba, bb, bound_offset, bindings)
        }
        (
            ConceptExpr::RelMatch {
                predicate: pa,
                args: aa,
            },
            ConceptExpr::RelMatch {
                predicate: pb,
                args: ab,
            },
        ) => {
            pa == pb
                && aa.len() == ab.len()
                && aa
                    .iter()
                    .zip(ab.iter())
                    .all(|(x, y)| match_pattern_rec(x, y, bound_offset, bindings))
        }
        (ConceptExpr::Not(a), ConceptExpr::Not(b)) => {
            match_pattern_rec(a, b, bound_offset, bindings)
        }
        (
            ConceptExpr::Cmp {
                op: oa,
                left: la,
                right: ra,
            },
            ConceptExpr::Cmp {
                op: ob,
                left: lb,
                right: rb,
            },
        ) => {
            oa == ob
                && match_pattern_rec(la, lb, bound_offset, bindings)
                && match_pattern_rec(ra, rb, bound_offset, bindings)
        }
        _ => false,
    }
}

/// Rewrite all occurrences of `pattern` in `expr` with `Call` (or `RelMatch` if relational).
pub fn rewrite_expr_with_concept(
    expr: &ConceptExpr,
    pattern: &ConceptExpr,
    arity: u8,
    new_concept: ConceptId,
    is_relational: bool,
) -> ConceptExpr {
    if let Some(args) = match_pattern(pattern, expr, arity) {
        let rewritten_args: Vec<ConceptExpr> = args
            .iter()
            .map(|a| rewrite_expr_with_concept(a, pattern, arity, new_concept, is_relational))
            .collect();
        return if is_relational {
            ConceptExpr::RelMatch {
                predicate: new_concept,
                args: rewritten_args,
            }
        } else {
            ConceptExpr::Call {
                concept: new_concept,
                args: rewritten_args,
            }
        };
    }

    let mk_call = |args: Vec<ConceptExpr>| {
        if is_relational {
            ConceptExpr::RelMatch {
                predicate: new_concept,
                args,
            }
        } else {
            ConceptExpr::Call {
                concept: new_concept,
                args,
            }
        }
    };

    match expr {
        ConceptExpr::Var(_) | ConceptExpr::Const(_) => expr.clone(),
        ConceptExpr::Call { concept, args } => ConceptExpr::Call {
            concept: *concept,
            args: args
                .iter()
                .map(|a| rewrite_expr_with_concept(a, pattern, arity, new_concept, is_relational))
                .collect(),
        },
        ConceptExpr::Lambda { params, body } => ConceptExpr::Lambda {
            params: *params,
            body: Box::new(rewrite_expr_with_concept(
                body,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
        },
        ConceptExpr::Map { list, func } => ConceptExpr::Map {
            list: Box::new(rewrite_expr_with_concept(
                list,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            func: Box::new(rewrite_expr_with_concept(
                func,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
        },
        ConceptExpr::Filter { list, pred } => ConceptExpr::Filter {
            list: Box::new(rewrite_expr_with_concept(
                list,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            pred: Box::new(rewrite_expr_with_concept(
                pred,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
        },
        ConceptExpr::Fold { list, init, func } => ConceptExpr::Fold {
            list: Box::new(rewrite_expr_with_concept(
                list,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            init: Box::new(rewrite_expr_with_concept(
                init,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            func: Box::new(rewrite_expr_with_concept(
                func,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
        },
        ConceptExpr::Compose { first, second } => ConceptExpr::Compose {
            first: Box::new(rewrite_expr_with_concept(
                first,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            second: Box::new(rewrite_expr_with_concept(
                second,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
        },
        ConceptExpr::Seq(items) => {
            let rewritten: Vec<ConceptExpr> = items
                .iter()
                .map(|i| rewrite_expr_with_concept(i, pattern, arity, new_concept, is_relational))
                .collect();
            if let ConceptExpr::Seq(pat_items) = pattern {
                let mut out = Vec::new();
                let mut i = 0;
                while i < rewritten.len() {
                    if i + pat_items.len() <= rewritten.len() {
                        let slice = ConceptExpr::Seq(rewritten[i..i + pat_items.len()].to_vec());
                        if let Some(args) = match_pattern(pattern, &slice, arity) {
                            out.push(mk_call(args));
                            i += pat_items.len();
                            continue;
                        }
                    }
                    out.push(rewritten[i].clone());
                    i += 1;
                }
                if out.len() == 1 {
                    out.remove(0)
                } else {
                    ConceptExpr::Seq(out)
                }
            } else {
                ConceptExpr::Seq(rewritten)
            }
        }
        ConceptExpr::And(items) => {
            let rewritten: Vec<ConceptExpr> = items
                .iter()
                .map(|i| rewrite_expr_with_concept(i, pattern, arity, new_concept, is_relational))
                .collect();
            if let ConceptExpr::And(pat_items) = pattern {
                let mut out = Vec::new();
                let mut i = 0;
                while i < rewritten.len() {
                    if i + pat_items.len() <= rewritten.len() {
                        let slice = ConceptExpr::And(rewritten[i..i + pat_items.len()].to_vec());
                        if let Some(args) = match_pattern(pattern, &slice, arity) {
                            out.push(mk_call(args));
                            i += pat_items.len();
                            continue;
                        }
                    }
                    out.push(rewritten[i].clone());
                    i += 1;
                }
                if out.len() == 1 {
                    out.remove(0)
                } else {
                    ConceptExpr::And(out)
                }
            } else {
                ConceptExpr::And(rewritten)
            }
        }
        ConceptExpr::Fallback(items) => ConceptExpr::Fallback(
            items
                .iter()
                .map(|i| rewrite_expr_with_concept(i, pattern, arity, new_concept, is_relational))
                .collect(),
        ),
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => ConceptExpr::If {
            cond: Box::new(rewrite_expr_with_concept(
                cond,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            then_br: Box::new(rewrite_expr_with_concept(
                then_br,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            else_br: Box::new(rewrite_expr_with_concept(
                else_br,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
        },
        ConceptExpr::RepeatUntil {
            cond,
            body,
            max_iters,
        } => ConceptExpr::RepeatUntil {
            cond: Box::new(rewrite_expr_with_concept(
                cond,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            body: Box::new(rewrite_expr_with_concept(
                body,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            max_iters: *max_iters,
        },
        ConceptExpr::RelMatch { predicate, args } => ConceptExpr::RelMatch {
            predicate: *predicate,
            args: args
                .iter()
                .map(|a| rewrite_expr_with_concept(a, pattern, arity, new_concept, is_relational))
                .collect(),
        },
        ConceptExpr::Not(inner) => ConceptExpr::Not(Box::new(rewrite_expr_with_concept(
            inner,
            pattern,
            arity,
            new_concept,
            is_relational,
        ))),
        ConceptExpr::Cmp { op, left, right } => ConceptExpr::Cmp {
            op: *op,
            left: Box::new(rewrite_expr_with_concept(
                left,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
            right: Box::new(rewrite_expr_with_concept(
                right,
                pattern,
                arity,
                new_concept,
                is_relational,
            )),
        },
    }
}

/// Collects argument lists for every top-level match of `pattern` in `expr` without
/// descending into `Lambda` bodies (so extracted arguments evaluate in `expr`'s outer env).
fn collect_top_level_pattern_matches(
    expr: &ConceptExpr,
    pattern: &ConceptExpr,
    arity: u8,
    out: &mut Vec<Vec<ConceptExpr>>,
) {
    if let Some(args) = match_pattern(pattern, expr, arity) {
        out.push(args);
        return;
    }
    match expr {
        ConceptExpr::Var(_) | ConceptExpr::Const(_) | ConceptExpr::Lambda { .. } => {}
        ConceptExpr::Call { args, .. } | ConceptExpr::RelMatch { args, .. } => {
            for a in args {
                collect_top_level_pattern_matches(a, pattern, arity, out);
            }
        }
        ConceptExpr::Map { list, func } => {
            collect_top_level_pattern_matches(list, pattern, arity, out);
            collect_top_level_pattern_matches(func, pattern, arity, out);
        }
        ConceptExpr::Filter { list, pred } => {
            collect_top_level_pattern_matches(list, pattern, arity, out);
            collect_top_level_pattern_matches(pred, pattern, arity, out);
        }
        ConceptExpr::Fold { list, init, func } => {
            collect_top_level_pattern_matches(list, pattern, arity, out);
            collect_top_level_pattern_matches(init, pattern, arity, out);
            collect_top_level_pattern_matches(func, pattern, arity, out);
        }
        ConceptExpr::Compose { first, .. } => {
            // Do not descend into `second`: it executes under `Compose`'s bound `mid` at Var(0).
            collect_top_level_pattern_matches(first, pattern, arity, out);
        }
        ConceptExpr::Seq(items) | ConceptExpr::Fallback(items) | ConceptExpr::And(items) => {
            for i in items {
                collect_top_level_pattern_matches(i, pattern, arity, out);
            }
        }
        ConceptExpr::If {
            cond,
            then_br,
            else_br,
        } => {
            collect_top_level_pattern_matches(cond, pattern, arity, out);
            collect_top_level_pattern_matches(then_br, pattern, arity, out);
            collect_top_level_pattern_matches(else_br, pattern, arity, out);
        }
        ConceptExpr::RepeatUntil { cond, body, .. } => {
            collect_top_level_pattern_matches(cond, pattern, arity, out);
            collect_top_level_pattern_matches(body, pattern, arity, out);
        }
        ConceptExpr::Not(inner) => collect_top_level_pattern_matches(inner, pattern, arity, out),
        ConceptExpr::Cmp { left, right, .. } => {
            collect_top_level_pattern_matches(left, pattern, arity, out);
            collect_top_level_pattern_matches(right, pattern, arity, out);
        }
    }
}

/// Pure-Rust **Stitch-style** Wake-Sleep MDL compressor with the **4-Check Semantic Admission Guard**
/// (`M128-2`). Rewrites `traces` in place so iterative passes organically compose `L1 -> L2 -> L3+`.
pub fn stitch_compress_traces(
    library: &mut ConceptProgramLibrary,
    traces: &mut [ProgramTrace],
    cfg: &StitchConfig,
    epoch: u64,
    mut host: Option<&mut dyn ProgramHost>,
    mut mint_concept: impl FnMut(&[ConceptId]) -> Option<ConceptId>,
) -> StitchConsolidationReport {
    let mut report = StitchConsolidationReport {
        max_abstraction_level: library.max_abstraction_level(),
        ..Default::default()
    };
    let mut rejected_sigs: HashSet<String> =
        library.refuted_tombstones.iter().cloned().collect();
    for p in &library.programs {
        rejected_sigs.insert(p.canonical_signature());
    }

    let max_attempts = cfg.max_inventions_per_cycle.saturating_mul(8).max(32);
    let mut attempts = 0usize;
    while report.admitted_concepts.len() < cfg.max_inventions_per_cycle && attempts < max_attempts {
        attempts += 1;
        let (cand_opt, expanded, tomb_hits) = find_best_stitch_candidate(
            traces,
            cfg,
            &rejected_sigs,
            &library.refuted_tombstones,
            host.as_deref(),
        );
        report.nodes_explored += expanded;
        report.rejected_tombstone += tomb_hits;
        let Some(cand) = cand_opt else {
            break;
        };
        let sig = cand.body.canonical_signature(cand.arity);

        // Check 1: Refuted tombstones & duplicate signature guard.
        if library.is_tombstoned(&sig) {
            report.rejected_tombstone += 1;
            rejected_sigs.insert(sig);
            continue;
        }

        // Check 2: Semantic non-degeneracy guard (blocks M127 empty-grid / no-op junk macros).
        if cand.body.is_trivial_wrapper() {
            report.rejected_degenerate += 1;
            rejected_sigs.insert(sig);
            continue;
        }
        if let Some(h) = host.as_deref_mut() {
            let mut eval_ok = 0usize;
            let mut attempted_evals = 0usize;
            let mut degenerate_count = 0usize;
            let mut distinct_inputs: HashSet<String> = HashSet::new();
            let mut distinct_outputs: HashSet<String> = HashSet::new();
            let mut all_identity = true;
            let mut saw_samples = false;
            let mut saw_top_level_match = false;

            let needed_env = cand
                .body
                .max_var_index()
                .map(|m| (m as usize) + 1)
                .unwrap_or(0)
                .max(cand.arity as usize);

            // Preferred path (`M129-1`): evaluate at matched top-level call sites by evaluating
            // each bound argument expression in the trace's real outer environment first.
            for tr in traces.iter() {
                if tr.io_samples.is_empty() {
                    continue;
                }
                saw_samples = true;
                let mut sites = Vec::new();
                collect_top_level_pattern_matches(&tr.expr, &cand.body, cand.arity, &mut sites);
                if sites.is_empty() {
                    continue;
                }
                saw_top_level_match = true;
                for arg_exprs in &sites {
                    for (inputs, _) in &tr.io_samples {
                        let mut arg_vals = Vec::with_capacity(arg_exprs.len());
                        let mut args_ok = true;
                        for ae in arg_exprs {
                            match evaluate_expr(ae, inputs, library, h, cfg.eval_budget) {
                                Ok(v) => arg_vals.push(v),
                                Err(_) => {
                                    args_ok = false;
                                    break;
                                }
                            }
                        }
                        if !args_ok {
                            continue;
                        }
                        attempted_evals += 1;
                        if let Ok(out) =
                            evaluate_expr(&cand.body, &arg_vals, library, h, cfg.eval_budget)
                        {
                            eval_ok += 1;
                            let mut ik = String::new();
                            for inp in &arg_vals {
                                h.value_semantic_key(inp, &mut ik);
                                ik.push('|');
                            }
                            distinct_inputs.insert(ik);
                            let mut ok = String::new();
                            h.value_semantic_key(&out, &mut ok);
                            distinct_outputs.insert(ok);
                            if h.is_degenerate_output(&out) {
                                degenerate_count += 1;
                            }
                            if arg_vals.len() != 1 || !h.values_equal(&out, &arg_vals[0]) {
                                all_identity = false;
                            }
                        }
                    }
                }
            }

            // Fallback path when no top-level match sites exist (e.g. matches strictly inside a Lambda).
            if !saw_top_level_match {
                for tr in traces.iter() {
                    for (inputs, _) in &tr.io_samples {
                        if needed_env <= inputs.len() {
                            let slice = &inputs[..needed_env];
                            attempted_evals += 1;
                            if let Ok(out) =
                                evaluate_expr(&cand.body, slice, library, h, cfg.eval_budget)
                            {
                                eval_ok += 1;
                                let mut ik = String::new();
                                for inp in slice {
                                    h.value_semantic_key(inp, &mut ik);
                                    ik.push('|');
                                }
                                distinct_inputs.insert(ik);
                                let mut ok = String::new();
                                h.value_semantic_key(&out, &mut ok);
                                distinct_outputs.insert(ok);
                                if h.is_degenerate_output(&out) {
                                    degenerate_count += 1;
                                }
                                if slice.len() != 1 || !h.values_equal(&out, &slice[0]) {
                                    all_identity = false;
                                }
                            }
                        }
                    }
                }
            }

            if saw_samples && !cand.is_relational {
                let collapsed_constant = distinct_inputs.len() >= 2
                    && distinct_outputs.len() == 1
                    && degenerate_count > 0;
                let all_degenerate = eval_ok >= 1 && degenerate_count == eval_ok;
                let failed_all = attempted_evals > 0 && eval_ok == 0;
                let pure_identity = eval_ok >= 1 && all_identity && cand.arity == 1;
                if collapsed_constant || all_degenerate || failed_all || pure_identity {
                    report.rejected_degenerate += 1;
                    rejected_sigs.insert(sig);
                    continue;
                }
            }
        }

        // Check 3: Zero-contradiction trace replay after tentative rewrite.
        let deps = cand.body.referenced_concepts();
        let max_child_level = deps
            .iter()
            .filter_map(|c| library.get(*c))
            .map(|p| p.abstraction_level)
            .max()
            .unwrap_or(0);
        let new_level = max_child_level.saturating_add(1).max(1);

        let tentative_cid = ConceptId(u32::MAX - (report.admitted_concepts.len() as u32));
        let tentative_prog = ConceptProgram {
            concept_id: tentative_cid,
            name_hint: format!("stitch_l{new_level}"),
            arity: cand.arity,
            param_types: vec![ConceptType::Any; cand.arity as usize],
            return_type: if cand.is_relational {
                ConceptType::Bool
            } else {
                ConceptType::Any
            },
            preconditions: Vec::new(),
            body: cand.body.clone(),
            abstraction_level: new_level,
            status: AbstractionStatus::Provisional,
            mdl_gain: cand.mdl_gain,
            support: cand.support,
            stats: SkillUtilityStats::default(),
            effect_delta_vec: Vec::new(),
            dependencies: deps.clone(),
            created_epoch: epoch,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: None,
        };

        if let Some(h) = host.as_deref_mut() {
            let mut tmp_lib = library.clone();
            tmp_lib.upsert(tentative_prog.clone());
            let mut contradiction = false;
            let mut saw_rewritten_sample = false;
            for tr in traces.iter() {
                if tr.io_samples.is_empty() {
                    continue;
                }
                let rewritten = rewrite_expr_with_concept(
                    &tr.expr,
                    &cand.body,
                    cand.arity,
                    tentative_cid,
                    cand.is_relational,
                );
                if rewritten == tr.expr {
                    continue;
                }
                for (inputs, expected) in &tr.io_samples {
                    saw_rewritten_sample = true;
                    match evaluate_expr(&rewritten, inputs, &tmp_lib, h, cfg.eval_budget) {
                        Ok(actual) if h.values_equal(&actual, expected) => {}
                        _ => {
                            contradiction = true;
                            break;
                        }
                    }
                }
                if contradiction {
                    break;
                }
            }
            if saw_rewritten_sample && contradiction {
                report.rejected_contradiction += 1;
                rejected_sigs.insert(sig);
                continue;
            }
            // Check 3b: Counterfactual twin-episode admission gate (`M148-2`, `R-386`).
            if !h.passes_counterfactual_twin_gate(&tentative_prog, &tmp_lib, cfg.eval_budget) {
                report.rejected_counterfactual += 1;
                rejected_sigs.insert(sig);
                continue;
            }
        }

        // Check 4: Dual-faced minting + rewrite corpus so next pass composes L_{k+1}.
        let Some(new_cid) = mint_concept(&deps) else {
            break;
        };
        let mut final_prog = tentative_prog;
        final_prog.concept_id = new_cid;
        library.upsert(final_prog);

        for tr in traces.iter_mut() {
            tr.expr = rewrite_expr_with_concept(
                &tr.expr,
                &cand.body,
                cand.arity,
                new_cid,
                cand.is_relational,
            );
        }

        rejected_sigs.insert(sig);
        report.admitted_concepts.push(new_cid);
        report.total_mdl_gain += cand.mdl_gain;
        report.max_abstraction_level = report.max_abstraction_level.max(new_level);
    }

    report
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestMathHost;
    const OP_INC: ConceptId = ConceptId(1);
    const OP_DOUBLE: ConceptId = ConceptId(2);
    const OP_IS_POS: ConceptId = ConceptId(3);
    const OP_ADD: ConceptId = ConceptId(4);
    const OP_EMPTY_HANDLE: ConceptId = ConceptId(5);
    const REL_PARENT: ConceptId = ConceptId(10);
    const REL_SIBLING: ConceptId = ConceptId(11);

    impl ProgramHost for TestMathHost {
        fn call_primitive(
            &mut self,
            op: ConceptId,
            args: &[ConceptValue],
        ) -> Result<ConceptValue, EvalFailure> {
            match (op, args) {
                (OP_INC, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x + 1)),
                (OP_DOUBLE, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x * 2)),
                (OP_IS_POS, [ConceptValue::Int(x)]) => Ok(ConceptValue::Bool(*x > 0)),
                (OP_ADD, [ConceptValue::Int(a), ConceptValue::Int(b)]) => {
                    Ok(ConceptValue::Int(a + b))
                }
                (OP_EMPTY_HANDLE, [_]) => Ok(ConceptValue::Handle {
                    domain: "grid".to_string(),
                    id: 0,
                }),
                _ => Err(EvalFailure::HostError("unsupported test op".to_string())),
            }
        }

        fn eval_relation(&self, predicate: ConceptId, args: &[ConceptValue]) -> bool {
            matches!(
                (predicate, args),
                (REL_PARENT, [ConceptValue::Int(1), ConceptValue::Int(2)])
                    | (REL_PARENT, [ConceptValue::Int(2), ConceptValue::Int(3)])
                    | (REL_SIBLING, [ConceptValue::Int(2), ConceptValue::Int(4)])
            )
        }

        fn is_degenerate_output(&self, value: &ConceptValue) -> bool {
            matches!(
                value,
                ConceptValue::Handle { domain, id: 0 } if domain == "grid"
            ) || value.is_empty_constant()
        }
    }

    #[test]
    fn m128_1_bounded_evaluator_terminates_and_fallback_recovers() {
        let mut lib = ConceptProgramLibrary::default();
        let mut host = TestMathHost;
        let budget = EvalBudget {
            max_eval_steps: 200,
            max_call_depth: 4,
            max_list_len: 16,
        };

        // Infinite RepeatUntil must return MaxItersExceeded cleanly.
        let inf_loop = ConceptExpr::RepeatUntil {
            cond: Box::new(ConceptExpr::Const(ConceptValue::Bool(false))),
            body: Box::new(ConceptExpr::Const(ConceptValue::Int(1))),
            max_iters: 5,
        };
        assert_eq!(
            evaluate_expr(&inf_loop, &[], &lib, &mut host, budget),
            Err(EvalFailure::MaxItersExceeded { max_iters: 5 })
        );

        // Self-recursion must hit CallDepthExceeded cleanly.
        let rec_cid = ConceptId(90);
        lib.upsert(ConceptProgram {
            concept_id: rec_cid,
            name_hint: "self_rec".to_string(),
            arity: 1,
            param_types: vec![ConceptType::Int],
            return_type: ConceptType::Int,
            preconditions: Vec::new(),
            body: ConceptExpr::Call {
                concept: rec_cid,
                args: vec![ConceptExpr::Var(0)],
            },
            abstraction_level: 1,
            status: AbstractionStatus::Provisional,
            mdl_gain: 0.0,
            support: 0,
            stats: SkillUtilityStats::default(),
            effect_delta_vec: Vec::new(),
            dependencies: vec![rec_cid],
            created_epoch: 0,
            success_snapshots: Vec::new(),
            counterexamples: Vec::new(),
            procedural_skill: None,
            relational_motif: None,
        });
        assert_eq!(
            evaluate_program(rec_cid, &[ConceptValue::Int(7)], &lib, &mut host, budget),
            Err(EvalFailure::CallDepthExceeded { max_depth: 4 })
        );

        // Fallback recovers from host failure without swallowing hard limits.
        let fb = ConceptExpr::Fallback(vec![
            ConceptExpr::Call {
                concept: ConceptId(999),
                args: vec![],
            },
            ConceptExpr::Call {
                concept: OP_INC,
                args: vec![ConceptExpr::Const(ConceptValue::Int(41))],
            },
        ]);
        assert_eq!(
            evaluate_expr(&fb, &[], &lib, &mut host, budget),
            Ok(ConceptValue::Int(42))
        );

        // Map -> Filter -> Fold pipeline works with lexical closures.
        let pipeline = ConceptExpr::Fold {
            list: Box::new(ConceptExpr::Map {
                list: Box::new(ConceptExpr::Filter {
                    list: Box::new(ConceptExpr::Var(0)),
                    pred: Box::new(ConceptExpr::Const(ConceptValue::Concept(OP_IS_POS))),
                }),
                func: Box::new(ConceptExpr::Lambda {
                    params: 1,
                    body: Box::new(ConceptExpr::Call {
                        concept: OP_DOUBLE,
                        args: vec![ConceptExpr::Call {
                            concept: OP_INC,
                            args: vec![ConceptExpr::Var(0)],
                        }],
                    }),
                }),
            }),
            init: Box::new(ConceptExpr::Const(ConceptValue::Int(0))),
            func: Box::new(ConceptExpr::Const(ConceptValue::Concept(OP_ADD))),
        };
        let input = ConceptValue::List(vec![
            ConceptValue::Int(-2),
            ConceptValue::Int(1),
            ConceptValue::Int(3),
        ]);
        // Positive: [1, 3] -> (x+1)*2 = [4, 8] -> sum = 12
        assert_eq!(
            evaluate_expr(&pipeline, &[input], &lib, &mut host, budget),
            Ok(ConceptValue::Int(12))
        );

        // M67 quarantine: imagined traces are strictly rejected.
        let tr = ProgramTrace {
            task_id: 1,
            expr: fb,
            io_samples: Vec::new(),
            epoch: 1,
            is_imagination: false,
        };
        assert!(!lib.record_wake_trace(tr.clone(), true));
        assert!(lib.wake_traces.is_empty());
        assert!(lib.record_wake_trace(tr, false));
        assert_eq!(lib.wake_traces.len(), 1);
    }

    #[test]
    fn m128_1_lossless_adapters_for_m125_skills_and_relations() {
        let skill = ProceduralSkill {
            id: 7,
            name: "fetch_clean".to_string(),
            num_params: 2,
            preconditions: Vec::new(),
            steps: vec![
                SkillStep {
                    action_kind: ConceptId(10),
                    args: vec![SkillArg::Var(0)],
                },
                SkillStep {
                    action_kind: ConceptId(11),
                    args: vec![SkillArg::Var(1)],
                },
            ],
            add_effects: Vec::new(),
            del_effects: Vec::new(),
            stats: SkillUtilityStats::default(),
            created_epoch: 3,
            rehearsed: false,
            concept_id: Some(ConceptId(50)),
            abstraction_level: 2,
            mdl_gain: 3.5,
            effect_delta_vec: vec![0.1; 4],
        };
        let prog = ConceptProgram::from_procedural_skill(&skill, ConceptId(99));
        assert_eq!(prog.concept_id, ConceptId(50));
        assert_eq!(prog.abstraction_level, 2);
        assert_eq!(prog.to_procedural_skill_steps(), Some(skill.steps.clone()));

        let rel_prog = ConceptProgram::from_relational_motif(
            ConceptId(60),
            RelationalMotif::ComposedChain {
                first_predicate: REL_PARENT,
                second_predicate: REL_SIBLING,
            },
            3,
            5,
            2.0,
            4,
            |_| ConceptId(100),
        );
        assert_eq!(rel_prog.abstraction_level, 3);
        assert_eq!(rel_prog.return_type, ConceptType::Bool);
        assert!(rel_prog.relational_motif.is_some());
        assert!(matches!(rel_prog.body, ConceptExpr::And(ref xs) if xs.len() == 2));
    }

    #[test]
    fn m128_2_stitch_invents_three_levels_l1_l2_l3() {
        let mut next_id = 200u32;
        let mut lib = ConceptProgramLibrary::default();
        let mut host = TestMathHost;

        let l1_expr = |x: ConceptExpr| ConceptExpr::Call {
            concept: OP_DOUBLE,
            args: vec![ConceptExpr::Call {
                concept: OP_INC,
                args: vec![ConceptExpr::Call {
                    concept: OP_INC,
                    args: vec![x],
                }],
            }],
        };
        let l2_expr = |xs: ConceptExpr| ConceptExpr::Map {
            list: Box::new(ConceptExpr::Filter {
                list: Box::new(xs),
                pred: Box::new(ConceptExpr::Const(ConceptValue::Concept(OP_IS_POS))),
            }),
            func: Box::new(ConceptExpr::Lambda {
                params: 1,
                body: Box::new(l1_expr(ConceptExpr::Var(0))),
            }),
        };
        let l3_expr = |xs: ConceptExpr| ConceptExpr::Fold {
            list: Box::new(l2_expr(xs)),
            init: Box::new(ConceptExpr::Const(ConceptValue::Int(0))),
            func: Box::new(ConceptExpr::Const(ConceptValue::Concept(OP_ADD))),
        };

        let sample_list = ConceptValue::List(vec![
            ConceptValue::Int(-2),
            ConceptValue::Int(1),
            ConceptValue::Int(3),
        ]);
        let mut traces = vec![
            // Tasks 1-4: L1 only (highest standalone support across corpus so Pass 1 extracts L1)
            ProgramTrace {
                task_id: 1,
                expr: l1_expr(ConceptExpr::Var(0)),
                io_samples: vec![(vec![ConceptValue::Int(3)], ConceptValue::Int(10))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 2,
                expr: l1_expr(ConceptExpr::Var(0)),
                io_samples: vec![(vec![ConceptValue::Int(5)], ConceptValue::Int(14))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 7,
                expr: l1_expr(ConceptExpr::Var(0)),
                io_samples: vec![(vec![ConceptValue::Int(1)], ConceptValue::Int(6))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 8,
                expr: l1_expr(ConceptExpr::Var(0)),
                io_samples: vec![(vec![ConceptValue::Int(2)], ConceptValue::Int(8))],
                epoch: 1,
                is_imagination: false,
            },
            // Tasks 3-4: L2 wrapping L1
            ProgramTrace {
                task_id: 3,
                expr: l2_expr(ConceptExpr::Var(0)),
                io_samples: vec![(
                    vec![sample_list.clone()],
                    ConceptValue::List(vec![ConceptValue::Int(6), ConceptValue::Int(10)]),
                )],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 4,
                expr: l2_expr(ConceptExpr::Var(0)),
                io_samples: vec![(
                    vec![sample_list.clone()],
                    ConceptValue::List(vec![ConceptValue::Int(6), ConceptValue::Int(10)]),
                )],
                epoch: 1,
                is_imagination: false,
            },
            // Tasks 5-6: L3 wrapping L2 wrapping L1
            ProgramTrace {
                task_id: 5,
                expr: l3_expr(ConceptExpr::Var(0)),
                io_samples: vec![(vec![sample_list.clone()], ConceptValue::Int(16))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 6,
                expr: l3_expr(ConceptExpr::Var(0)),
                io_samples: vec![(vec![sample_list.clone()], ConceptValue::Int(16))],
                epoch: 1,
                is_imagination: false,
            },
        ];
        // Ensure L1 has higher initial MDL than L2 by giving it standalone occurrences in Tasks 9..=20.
        for tid in 9..=20u64 {
            traces.push(ProgramTrace {
                task_id: tid,
                expr: l1_expr(ConceptExpr::Var(0)),
                io_samples: vec![(vec![ConceptValue::Int(tid as i64)], ConceptValue::Int((tid as i64 + 2) * 2))],
                epoch: 1,
                is_imagination: false,
            });
        }
        let cfg = StitchConfig {
            min_task_support: 2,
            max_arity: 2,
            min_mdl_gain: 0.5,
            max_inventions_per_cycle: 8,
            max_search_expansions: 2048,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        };
        let report =
            stitch_compress_traces(&mut lib, &mut traces, &cfg, 1, Some(&mut host), |_| {
                let cid = ConceptId(next_id);
                next_id += 1;
                Some(cid)
            });
        assert!(
            report.max_abstraction_level >= 3,
            "expected max_abstraction_level >= 3, got {} (admitted={})",
            report.max_abstraction_level,
            report.admitted_concepts.len()
        );
        assert!(report.total_mdl_gain > 0.0);
        // Re-evaluating the rewritten L3 trace (task_id=5) must match the exact expected value.
        let l3_rewritten = traces
            .iter()
            .find(|t| t.task_id == 5)
            .expect("task_id=5 trace");
        assert_eq!(
            evaluate_expr(&l3_rewritten.expr, &[sample_list], &lib, &mut host, cfg.eval_budget),
            Ok(ConceptValue::Int(16))
        );
    }

    #[test]
    fn m128_2_guard_rejects_tombstone_degenerate_contradiction_and_noise() {
        let mut next_id = 300u32;
        let mut host = TestMathHost;
        let cfg = StitchConfig {
            min_task_support: 2,
            max_arity: 2,
            min_mdl_gain: 0.5,
            max_inventions_per_cycle: 6,
            max_search_expansions: 2048,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        };

        // Check 1: Tombstoned signature must be rejected.
        let mut tomb_lib = ConceptProgramLibrary::default();
        let good_body = ConceptExpr::Call {
            concept: OP_DOUBLE,
            args: vec![ConceptExpr::Call {
                concept: OP_INC,
                args: vec![ConceptExpr::Var(0)],
            }],
        };
        tomb_lib.add_tombstone(good_body.canonical_signature(1));
        let mut tomb_traces = vec![
            ProgramTrace {
                task_id: 1,
                expr: good_body.clone(),
                io_samples: vec![(vec![ConceptValue::Int(2)], ConceptValue::Int(6))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 2,
                expr: good_body.clone(),
                io_samples: vec![(vec![ConceptValue::Int(4)], ConceptValue::Int(10))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 3,
                expr: good_body.clone(),
                io_samples: vec![(vec![ConceptValue::Int(6)], ConceptValue::Int(14))],
                epoch: 1,
                is_imagination: false,
            },
        ];
        let tomb_rep =
            stitch_compress_traces(&mut tomb_lib, &mut tomb_traces, &cfg, 1, None, |_| {
                let cid = ConceptId(next_id);
                next_id += 1;
                Some(cid)
            });
        assert_eq!(tomb_rep.admitted_concepts.len(), 0);
        assert!(tomb_rep.rejected_tombstone >= 1);

        // Check 2: Degenerate empty-grid macro must be rejected.
        let mut deg_lib = ConceptProgramLibrary::default();
        let make_deg = |task_id: u64, x: i64| ProgramTrace {
            task_id,
            expr: ConceptExpr::Call {
                concept: OP_EMPTY_HANDLE,
                args: vec![ConceptExpr::Call {
                    concept: OP_INC,
                    args: vec![ConceptExpr::Var(0)],
                }],
            },
            io_samples: vec![(
                vec![ConceptValue::Int(x)],
                ConceptValue::Handle {
                    domain: "grid".to_string(),
                    id: 0,
                },
            )],
            epoch: 1,
            is_imagination: false,
        };
        let mut deg_traces = vec![make_deg(1, 1), make_deg(2, 5), make_deg(3, 9)];
        let deg_report =
            stitch_compress_traces(&mut deg_lib, &mut deg_traces, &cfg, 1, Some(&mut host), |_| {
                let cid = ConceptId(next_id);
                next_id += 1;
                Some(cid)
            });
        assert!(deg_report.admitted_concepts.is_empty());
        assert!(deg_report.rejected_degenerate >= 1);

        // Check 3: Contradictory io_samples must be rejected.
        let mut contra_lib = ConceptProgramLibrary::default();
        let mut contra_traces = vec![
            ProgramTrace {
                task_id: 1,
                expr: good_body.clone(),
                io_samples: vec![(vec![ConceptValue::Int(2)], ConceptValue::Int(999))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 2,
                expr: good_body.clone(),
                io_samples: vec![(vec![ConceptValue::Int(4)], ConceptValue::Int(888))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 3,
                expr: good_body,
                io_samples: vec![(vec![ConceptValue::Int(6)], ConceptValue::Int(777))],
                epoch: 1,
                is_imagination: false,
            },
        ];
        let contra_rep = stitch_compress_traces(
            &mut contra_lib,
            &mut contra_traces,
            &cfg,
            1,
            Some(&mut host),
            |_| {
                let cid = ConceptId(next_id);
                next_id += 1;
                Some(cid)
            },
        );
        assert!(contra_rep.admitted_concepts.is_empty());
        assert!(contra_rep.rejected_contradiction >= 1);

        // Noise resistance: 20 random non-repeating AST traces must mint 0 junk concepts.
        let mut noise_lib = ConceptProgramLibrary::default();
        let mut noise_traces: Vec<ProgramTrace> = (0..20u64)
            .map(|i| ProgramTrace {
                task_id: i,
                expr: ConceptExpr::Call {
                    concept: ConceptId(1000 + i as u32),
                    args: vec![ConceptExpr::Const(ConceptValue::Int(i as i64))],
                },
                io_samples: Vec::new(),
                epoch: 1,
                is_imagination: false,
            })
            .collect();
        let noise_report =
            stitch_compress_traces(&mut noise_lib, &mut noise_traces, &cfg, 1, None, |_| {
                let cid = ConceptId(next_id);
                next_id += 1;
                Some(cid)
            });
        assert_eq!(noise_report.admitted_concepts.len(), 0);
    }

    #[test]
    fn m128_2_stitch_speedup_20x_vs_naive_on_200_asts() {
        let mut traces = Vec::new();
        for i in 0..200u64 {
            traces.push(ProgramTrace {
                task_id: i,
                expr: ConceptExpr::If {
                    cond: Box::new(ConceptExpr::Call {
                        concept: OP_IS_POS,
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    then_br: Box::new(ConceptExpr::Call {
                        concept: OP_DOUBLE,
                        args: vec![ConceptExpr::Call {
                            concept: OP_INC,
                            args: vec![ConceptExpr::Var(0)],
                        }],
                    }),
                    else_br: Box::new(ConceptExpr::Const(ConceptValue::Int((i % 7) as i64))),
                },
                io_samples: Vec::new(),
                epoch: 1,
                is_imagination: false,
            });
        }
        // Count naive exhaustive (subtree_occ * 2^internal_nodes) template candidates without pruning.
        let occs = collect_occurrences(&traces, 2);
        let naive_candidates: usize = occs
            .iter()
            .map(|o| 1usize << o.expr_cost.min(10))
            .sum();

        let mut lib = ConceptProgramLibrary::default();
        let mut next_id = 500u32;
        let cfg = StitchConfig {
            min_task_support: 2,
            max_arity: 2,
            min_mdl_gain: 1.0,
            max_inventions_per_cycle: 3,
            max_search_expansions: 512,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        };
        let t0 = std::time::Instant::now();
        let report = stitch_compress_traces(&mut lib, &mut traces, &cfg, 1, None, |_| {
            let cid = ConceptId(next_id);
            next_id += 1;
            Some(cid)
        });
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(!report.admitted_concepts.is_empty());
        assert!(report.total_mdl_gain > 50.0);
        assert!(
            naive_candidates >= 20 * report.nodes_explored.max(1),
            "expected >=20x pruning speedup: naive={naive_candidates} vs stitch={}",
            report.nodes_explored
        );
        assert!(
            elapsed_ms < 1000,
            "Stitch on 200 ASTs took too long: {elapsed_ms}ms"
        );
    }

    #[test]
    fn m129_1_stitch_multi_arg_lambda_capture_and_unshift() {
        struct MultiArgHost;
        const RENDER: ConceptId = ConceptId(900);
        const OBJS: ConceptId = ConceptId(901);
        const SCALE_ADD: ConceptId = ConceptId(902);
        impl ProgramHost for MultiArgHost {
            fn call_primitive(
                &mut self,
                op: ConceptId,
                args: &[ConceptValue],
            ) -> Result<ConceptValue, EvalFailure> {
                match (op, args) {
                    (OBJS, [ConceptValue::Int(x)]) => {
                        Ok(ConceptValue::List(vec![ConceptValue::Int(*x), ConceptValue::Int(*x + 1)]))
                    }
                    (SCALE_ADD, [ConceptValue::Int(item), ConceptValue::Int(ctx), ConceptValue::Int(c)]) => {
                        Ok(ConceptValue::Int(item + ctx + c))
                    }
                    (RENDER, [ConceptValue::Int(ctx), ConceptValue::List(xs)]) => {
                        let sum: i64 = xs
                            .iter()
                            .filter_map(|v| match v {
                                ConceptValue::Int(n) => Some(*n),
                                _ => None,
                            })
                            .sum();
                        Ok(ConceptValue::Int(sum + ctx))
                    }
                    _ => Err(EvalFailure::HostError("bad op".to_string())),
                }
            }
            fn eval_relation(&self, _predicate: ConceptId, _args: &[ConceptValue]) -> bool {
                false
            }
        }

        let mk_expr = |c: i64| ConceptExpr::Call {
            concept: RENDER,
            args: vec![
                ConceptExpr::Var(0),
                ConceptExpr::Map {
                    list: Box::new(ConceptExpr::Call {
                        concept: OBJS,
                        args: vec![ConceptExpr::Var(0)],
                    }),
                    func: Box::new(ConceptExpr::Lambda {
                        params: 1,
                        body: Box::new(ConceptExpr::Call {
                            concept: SCALE_ADD,
                            args: vec![
                                ConceptExpr::Var(0),
                                ConceptExpr::Var(1),
                                ConceptExpr::Const(ConceptValue::Int(c)),
                            ],
                        }),
                    }),
                },
            ],
        };

        let mut host = MultiArgHost;
        let mut lib = ConceptProgramLibrary::default();
        let e1 = mk_expr(3);
        let e2 = mk_expr(7);
        let o1 = evaluate_expr(&e1, &[ConceptValue::Int(10)], &lib, &mut host, EvalBudget::default()).unwrap();
        let o2 = evaluate_expr(&e2, &[ConceptValue::Int(10)], &lib, &mut host, EvalBudget::default()).unwrap();
        let mut traces = vec![
            ProgramTrace {
                task_id: 1,
                expr: e1,
                io_samples: vec![(vec![ConceptValue::Int(10)], o1.clone())],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 2,
                expr: e2,
                io_samples: vec![(vec![ConceptValue::Int(10)], o2.clone())],
                epoch: 1,
                is_imagination: false,
            },
        ];

        let mut next_id = 950u32;
        let cfg = StitchConfig {
            min_task_support: 2,
            max_arity: 3,
            min_mdl_gain: 0.75,
            max_inventions_per_cycle: 4,
            max_search_expansions: 1024,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        };
        let rep = stitch_compress_traces(&mut lib, &mut traces, &cfg, 1, Some(&mut host), |_| {
            let cid = ConceptId(next_id);
            next_id += 1;
            Some(cid)
        });
        assert!(!rep.admitted_concepts.is_empty(), "expected multi-arg lambda abstraction");
        let prog = lib.get(rep.admitted_concepts[0]).unwrap();
        assert_eq!(prog.arity, 2, "Var(0) outside & Var(1) inside Lambda must unify into 1 param");
        // Verify exact replay equivalence of rewritten traces.
        let r1 = evaluate_expr(&traces[0].expr, &[ConceptValue::Int(10)], &lib, &mut host, EvalBudget::default()).unwrap();
        let r2 = evaluate_expr(&traces[1].expr, &[ConceptValue::Int(10)], &lib, &mut host, EvalBudget::default()).unwrap();
        assert_eq!(r1, o1);
        assert_eq!(r2, o2);
    }

    #[test]
    fn m129_1_stitch_check2_admits_multi_arg_and_rejects_all_degenerate() {
        struct DegHost;
        const ADD3: ConceptId = ConceptId(910);
        const EMPTY_OP: ConceptId = ConceptId(911);
        impl ProgramHost for DegHost {
            fn call_primitive(
                &mut self,
                op: ConceptId,
                args: &[ConceptValue],
            ) -> Result<ConceptValue, EvalFailure> {
                match (op, args) {
                    (ADD3, [ConceptValue::Int(a), ConceptValue::Int(b), ConceptValue::Int(c)]) => {
                        Ok(ConceptValue::Int(a + b + c))
                    }
                    // Returns distinct empty-tagged lists on distinct inputs!
                    (EMPTY_OP, [ConceptValue::Int(_)]) => Ok(ConceptValue::List(Vec::new())),
                    _ => Err(EvalFailure::HostError("bad op".to_string())),
                }
            }
            fn eval_relation(&self, _predicate: ConceptId, _args: &[ConceptValue]) -> bool {
                false
            }
            fn is_degenerate_output(&self, value: &ConceptValue) -> bool {
                matches!(value, ConceptValue::List(v) if v.is_empty())
            }
        }

        let mut host = DegHost;
        let mut lib = ConceptProgramLibrary::default();
        // 1) Multi-arg ADD3(Var(0), Const(1), Const(c)) on 1-input traces should be admitted!
        let mut good_traces = vec![
            ProgramTrace {
                task_id: 1,
                expr: ConceptExpr::Call {
                    concept: ADD3,
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(1)),
                        ConceptExpr::Const(ConceptValue::Int(2)),
                    ],
                },
                io_samples: vec![(vec![ConceptValue::Int(5)], ConceptValue::Int(8))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 2,
                expr: ConceptExpr::Call {
                    concept: ADD3,
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(1)),
                        ConceptExpr::Const(ConceptValue::Int(9)),
                    ],
                },
                io_samples: vec![(vec![ConceptValue::Int(5)], ConceptValue::Int(15))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 3,
                expr: ConceptExpr::Call {
                    concept: ADD3,
                    args: vec![
                        ConceptExpr::Var(0),
                        ConceptExpr::Const(ConceptValue::Int(1)),
                        ConceptExpr::Const(ConceptValue::Int(4)),
                    ],
                },
                io_samples: vec![(vec![ConceptValue::Int(5)], ConceptValue::Int(10))],
                epoch: 1,
                is_imagination: false,
            },
        ];
        let mut next_id = 960u32;
        let cfg = StitchConfig {
            min_task_support: 2,
            max_arity: 3,
            min_mdl_gain: 0.5,
            max_inventions_per_cycle: 2,
            max_search_expansions: 512,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        };
        let good_rep = stitch_compress_traces(&mut lib, &mut good_traces, &cfg, 1, Some(&mut host), |_| {
            let cid = ConceptId(next_id);
            next_id += 1;
            Some(cid)
        });
        assert!(!good_rep.admitted_concepts.is_empty());

        // 2) All-degenerate empty-output macro must be rejected.
        let mut bad_traces = vec![
            ProgramTrace {
                task_id: 10,
                expr: ConceptExpr::Call {
                    concept: EMPTY_OP,
                    args: vec![ConceptExpr::Call {
                        concept: EMPTY_OP,
                        args: vec![ConceptExpr::Var(0)],
                    }],
                },
                io_samples: vec![(vec![ConceptValue::Int(1)], ConceptValue::List(Vec::new()))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 11,
                expr: ConceptExpr::Call {
                    concept: EMPTY_OP,
                    args: vec![ConceptExpr::Call {
                        concept: EMPTY_OP,
                        args: vec![ConceptExpr::Var(0)],
                    }],
                },
                io_samples: vec![(vec![ConceptValue::Int(2)], ConceptValue::List(Vec::new()))],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 12,
                expr: ConceptExpr::Call {
                    concept: EMPTY_OP,
                    args: vec![ConceptExpr::Call {
                        concept: EMPTY_OP,
                        args: vec![ConceptExpr::Var(0)],
                    }],
                },
                io_samples: vec![(vec![ConceptValue::Int(3)], ConceptValue::List(Vec::new()))],
                epoch: 1,
                is_imagination: false,
            },
        ];
        let bad_rep = stitch_compress_traces(&mut lib, &mut bad_traces, &cfg, 1, Some(&mut host), |_| {
            let cid = ConceptId(next_id);
            next_id += 1;
            Some(cid)
        });
        assert!(bad_rep.admitted_concepts.is_empty());
        assert!(bad_rep.rejected_degenerate >= 1);
    }

    #[test]
    fn m129_1_stitch_handle_semantic_equality_admits_and_replays() {
        #[derive(Default)]
        struct FreshHandleHost {
            arena: Vec<i64>,
        }
        const H_INC: ConceptId = ConceptId(920);
        const H_DBL: ConceptId = ConceptId(921);
        impl FreshHandleHost {
            fn alloc(&mut self, v: i64) -> ConceptValue {
                let id = self.arena.len() as u64;
                self.arena.push(v);
                ConceptValue::Handle {
                    domain: "box".to_string(),
                    id,
                }
            }
            fn get(&self, v: &ConceptValue) -> Option<i64> {
                match v {
                    ConceptValue::Handle { domain, id } if domain == "box" => {
                        self.arena.get(*id as usize).copied()
                    }
                    _ => None,
                }
            }
        }
        impl ProgramHost for FreshHandleHost {
            fn call_primitive(
                &mut self,
                op: ConceptId,
                args: &[ConceptValue],
            ) -> Result<ConceptValue, EvalFailure> {
                let [a] = args else {
                    return Err(EvalFailure::ArityMismatch {
                        expected: 1,
                        got: args.len(),
                    });
                };
                let x = self
                    .get(a)
                    .ok_or_else(|| EvalFailure::HostError("bad handle".to_string()))?;
                match op {
                    H_INC => Ok(self.alloc(x + 1)),
                    H_DBL => Ok(self.alloc(x * 2)),
                    _ => Err(EvalFailure::HostError("unknown op".to_string())),
                }
            }
            fn eval_relation(&self, _predicate: ConceptId, _args: &[ConceptValue]) -> bool {
                false
            }
            fn values_equal(&self, a: &ConceptValue, b: &ConceptValue) -> bool {
                match (self.get(a), self.get(b)) {
                    (Some(x), Some(y)) => x == y,
                    _ => a == b,
                }
            }
            fn value_semantic_key(&self, v: &ConceptValue, out: &mut String) {
                use std::fmt::Write;
                if let Some(x) = self.get(v) {
                    let _ = write!(out, "box:{x}");
                } else {
                    v.canonical_key(out);
                }
            }
        }

        let mut host = FreshHandleHost::default();
        let mut lib = ConceptProgramLibrary::default();
        let mk = || ConceptExpr::Call {
            concept: H_DBL,
            args: vec![ConceptExpr::Call {
                concept: H_INC,
                args: vec![ConceptExpr::Var(0)],
            }],
        };
        let i1 = host.alloc(3);
        let o1 = host.alloc(8);
        let i2 = host.alloc(5);
        let o2 = host.alloc(12);
        let i3 = host.alloc(7);
        let o3 = host.alloc(16);
        let mut traces = vec![
            ProgramTrace {
                task_id: 1,
                expr: mk(),
                io_samples: vec![(vec![i1.clone()], o1.clone())],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 2,
                expr: mk(),
                io_samples: vec![(vec![i2.clone()], o2.clone())],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 3,
                expr: mk(),
                io_samples: vec![(vec![i3], o3)],
                epoch: 1,
                is_imagination: false,
            },
        ];
        let mut next_id = 980u32;
        let cfg = StitchConfig {
            min_task_support: 2,
            max_arity: 2,
            min_mdl_gain: 0.5,
            max_inventions_per_cycle: 2,
            max_search_expansions: 512,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        };
        let rep = stitch_compress_traces(&mut lib, &mut traces, &cfg, 1, Some(&mut host), |_| {
            let cid = ConceptId(next_id);
            next_id += 1;
            Some(cid)
        });
        assert_eq!(rep.rejected_contradiction, 0);
        assert!(!rep.admitted_concepts.is_empty(), "must admit with fresh handle IDs");
        let r1 = evaluate_expr(&traces[0].expr, &[i1], &lib, &mut host, EvalBudget::default()).unwrap();
        assert!(host.values_equal(&r1, &o1));

        // Actual semantic contradiction (expected 999 instead of 8) MUST be rejected.
        let mut bad_lib = ConceptProgramLibrary::default();
        let bad_out = host.alloc(999);
        let mut bad_traces = vec![
            ProgramTrace {
                task_id: 1,
                expr: mk(),
                io_samples: vec![(vec![host.alloc(3)], bad_out.clone())],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 2,
                expr: mk(),
                io_samples: vec![(vec![host.alloc(5)], bad_out.clone())],
                epoch: 1,
                is_imagination: false,
            },
            ProgramTrace {
                task_id: 3,
                expr: mk(),
                io_samples: vec![(vec![host.alloc(7)], bad_out)],
                epoch: 1,
                is_imagination: false,
            },
        ];
        let bad_rep = stitch_compress_traces(&mut bad_lib, &mut bad_traces, &cfg, 1, Some(&mut host), |_| {
            let cid = ConceptId(next_id);
            next_id += 1;
            Some(cid)
        });
        assert!(bad_rep.admitted_concepts.is_empty());
        assert!(bad_rep.rejected_contradiction >= 1);
    }

    #[test]
    fn m129b_1_compose_de_bruijn_eval_stitch_and_thought_ir() {
        #[derive(Default)]
        struct MathHost;
        impl ProgramHost for MathHost {
            fn call_primitive(
                &mut self,
                op: ConceptId,
                args: &[ConceptValue],
            ) -> Result<ConceptValue, EvalFailure> {
                match (op.0, args) {
                    (10, [ConceptValue::Int(x)]) => Ok(ConceptValue::Int(x + 1)),
                    (11, [ConceptValue::Int(x), ConceptValue::Int(y)]) => {
                        Ok(ConceptValue::Int(x * y))
                    }
                    _ => Err(EvalFailure::HostError("bad op".to_string())),
                }
            }
            fn eval_relation(&self, _: ConceptId, _: &[ConceptValue]) -> bool {
                false
            }
        }

        let mut host = MathHost;
        let lib = ConceptProgramLibrary::default();
        // compose(inc(?0), mul(?0, ?1)) => (x + 1) * x
        let expr = ConceptExpr::Compose {
            first: Box::new(ConceptExpr::Call {
                concept: ConceptId(10),
                args: vec![ConceptExpr::Var(0)],
            }),
            second: Box::new(ConceptExpr::Call {
                concept: ConceptId(11),
                args: vec![ConceptExpr::Var(0), ConceptExpr::Var(1)],
            }),
        };
        let res = evaluate_expr(
            &expr,
            &[ConceptValue::Int(4)],
            &lib,
            &mut host,
            EvalBudget::default(),
        )
        .unwrap();
        assert_eq!(res, ConceptValue::Int(20));

        // Verify De Bruijn shifting inside Stitch across two traces using Compose.
        let mk_trace = |task_id: u64, k: i64| ProgramTrace {
            task_id,
            expr: ConceptExpr::Compose {
                first: Box::new(ConceptExpr::Call {
                    concept: ConceptId(10),
                    args: vec![ConceptExpr::Var(0)],
                }),
                second: Box::new(ConceptExpr::Call {
                    concept: ConceptId(11),
                    args: vec![ConceptExpr::Var(0), ConceptExpr::Const(ConceptValue::Int(k))],
                }),
            },
            io_samples: vec![
                (vec![ConceptValue::Int(2)], ConceptValue::Int(3 * k)),
                (vec![ConceptValue::Int(5)], ConceptValue::Int(6 * k)),
            ],
            epoch: 1,
            is_imagination: false,
        };
        let mut traces = vec![mk_trace(1, 3), mk_trace(2, 7)];
        let mut slib = ConceptProgramLibrary::default();
        let mut next_id = 50u32;
        let cfg = StitchConfig {
            min_task_support: 2,
            max_arity: 3,
            min_mdl_gain: 0.25,
            max_inventions_per_cycle: 3,
            max_search_expansions: 1024,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        };
        let rep = stitch_compress_traces(&mut slib, &mut traces, &cfg, 1, Some(&mut host), |_| {
            let cid = ConceptId(next_id);
            next_id += 1;
            Some(cid)
        });
        assert_eq!(rep.rejected_contradiction, 0);
        assert!(!rep.admitted_concepts.is_empty());
        let r0 = evaluate_expr(
            &traces[0].expr,
            &[ConceptValue::Int(4)],
            &slib,
            &mut host,
            EvalBudget::default(),
        )
        .unwrap();
        assert_eq!(r0, ConceptValue::Int(15));
        let r1 = evaluate_expr(
            &traces[1].expr,
            &[ConceptValue::Int(4)],
            &slib,
            &mut host,
            EvalBudget::default(),
        )
        .unwrap();
        assert_eq!(r1, ConceptValue::Int(35));

        // Verify ThoughtIR unfolding has zero raw unnamed ID leaks.
        struct TestResolver;
        impl crate::ConceptUnfoldResolver for TestResolver {
            fn listener_known_surface(
                &self,
                cid: ConceptId,
                _: &crate::LanguageTag,
                _: Option<ConceptId>,
            ) -> Option<String> {
                match cid.0 {
                    10 => Some("increment".to_string()),
                    11 => Some("multiply".to_string()),
                    _ => None,
                }
            }
            fn concept_definition(
                &self,
                _: ConceptId,
                _: &crate::LanguageTag,
            ) -> Option<crate::ConceptUnfoldDefinition> {
                None
            }
        }
        let lang = crate::LanguageTag::new("en");
        let node = crate::unfold_concept_expr_for_listener(&expr, &lang, None, &TestResolver, 8);
        let ir = crate::ThoughtIR {
            schema_version: crate::THOUGHT_IR_SCHEMA_VERSION,
            speech_act: crate::ThoughtSpeechAct::DescribePlan,
            target_lang: lang,
            listener_id: None,
            nodes: vec![node],
            verbatim_spans: Vec::new(),
            affect_tone_hint: crate::AffectToneHint::default(),
            expected_polarity: None,
            epoch: 1,
        };
        assert!(!ir.has_raw_unnamed_id_leak());
    }

    #[test]
    fn m129f_0_stitch_deterministic_across_runs() {
        let make_traces = || -> Vec<ProgramTrace> {
            let wrap = |outer: u32, inner: u32, leaf: u32, k: i64| ConceptExpr::Call {
                concept: ConceptId(outer),
                args: vec![ConceptExpr::Call {
                    concept: ConceptId(inner),
                    args: vec![
                        ConceptExpr::Call {
                            concept: ConceptId(leaf),
                            args: vec![ConceptExpr::Var(0)],
                        },
                        ConceptExpr::Const(ConceptValue::Int(k)),
                    ],
                }],
            };
            vec![
                ProgramTrace {
                    task_id: 1,
                    expr: wrap(1, 2, 5, 1),
                    io_samples: Vec::new(),
                    epoch: 1,
                    is_imagination: false,
                },
                ProgramTrace {
                    task_id: 2,
                    expr: wrap(1, 2, 5, 2),
                    io_samples: Vec::new(),
                    epoch: 1,
                    is_imagination: false,
                },
                ProgramTrace {
                    task_id: 3,
                    expr: wrap(3, 4, 6, 1),
                    io_samples: Vec::new(),
                    epoch: 1,
                    is_imagination: false,
                },
                ProgramTrace {
                    task_id: 4,
                    expr: wrap(3, 4, 6, 2),
                    io_samples: Vec::new(),
                    epoch: 1,
                    is_imagination: false,
                },
            ]
        };
        let cfg = StitchConfig {
            min_task_support: 2,
            max_arity: 3,
            min_mdl_gain: 0.5,
            max_inventions_per_cycle: 6,
            max_search_expansions: 2048,
            min_body_cost: 2,
            eval_budget: EvalBudget::default(),
        };
        let run_once = || -> Vec<(String, u8, u32)> {
            let mut lib = ConceptProgramLibrary::default();
            let mut traces = make_traces();
            let mut next_cid = 100u32;
            let _ = stitch_compress_traces(&mut lib, &mut traces, &cfg, 1, None, |_| {
                let c = ConceptId(next_cid);
                next_cid += 1;
                Some(c)
            });
            lib.programs
                .into_iter()
                .map(|p| (p.canonical_signature(), p.arity, p.mdl_gain.to_bits()))
                .collect()
        };
        let r1 = run_once();
        let r2 = run_once();
        let r3 = run_once();
        assert!(!r1.is_empty());
        assert_eq!(r1, r2);
        assert_eq!(r2, r3);
    }
}
