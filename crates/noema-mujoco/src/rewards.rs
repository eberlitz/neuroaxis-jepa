//! Exact DeepMind Control Suite (`dm_control/utils/rewards.py`) tolerance and per-step reward
//! functions in pure Rust (zero external dependencies, zero panics).

use std::f64::consts::PI;

/// Default output of [`tolerance`] when distance from `bounds` equals `margin`.
pub const DEFAULT_VALUE_AT_MARGIN: f64 = 0.1;

/// Sigmoid shaping kernels matching `dm_control.utils.rewards._sigmoids`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SigmoidKind {
    Gaussian,
    Hyperbolic,
    LongTail,
    Reciprocal,
    Cosine,
    Linear,
    Quadratic,
    TanhSquared,
}

fn eval_sigmoid(x: f64, value_at_1: f64, kind: SigmoidKind) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let v1 = value_at_1.clamp(0.0, 1.0 - 1e-12);
    match kind {
        SigmoidKind::Gaussian => {
            let v = v1.max(1e-12);
            let scale = (-2.0 * v.ln()).sqrt();
            (-0.5 * (x * scale).powi(2)).exp()
        }
        SigmoidKind::Hyperbolic => {
            let v = v1.max(1e-12);
            let scale = (1.0 / v).acosh();
            1.0 / (x * scale).cosh()
        }
        SigmoidKind::LongTail => {
            let v = v1.max(1e-12);
            let scale = (1.0 / v - 1.0).sqrt();
            1.0 / ((x * scale).powi(2) + 1.0)
        }
        SigmoidKind::Reciprocal => {
            let v = v1.max(1e-12);
            let scale = 1.0 / v - 1.0;
            1.0 / (x.abs() * scale + 1.0)
        }
        SigmoidKind::Cosine => {
            let scale = (2.0 * v1 - 1.0).clamp(-1.0, 1.0).acos() / PI;
            let sx = x * scale;
            if sx.abs() < 1.0 {
                0.5 * (1.0 + (PI * sx).cos())
            } else {
                0.0
            }
        }
        SigmoidKind::Linear => {
            let scale = 1.0 - v1;
            let sx = x.abs() * scale;
            if sx < 1.0 { 1.0 - sx } else { 0.0 }
        }
        SigmoidKind::Quadratic => {
            let scale = (1.0 - v1).sqrt();
            let sx = x.abs() * scale;
            if sx < 1.0 { 1.0 - sx * sx } else { 0.0 }
        }
        SigmoidKind::TanhSquared => {
            let v = v1.max(1e-12);
            let scale = (1.0 - v).sqrt().atanh();
            let t = (x * scale).tanh();
            1.0 - t * t
        }
    }
}

/// Exact Rust port of `dm_control.utils.rewards.tolerance`.
///
/// Returns `1.0` when `x` is inside `[bounds.0, bounds.1]`, and decreases sigmoidally from `1.0`
/// to `value_at_margin` at distance `margin` outside the interval (or `0.0` if `margin <= 0.0`).
pub fn tolerance(
    x: f64,
    bounds: (f64, f64),
    margin: f64,
    sigmoid: SigmoidKind,
    value_at_margin: f64,
) -> f64 {
    if !x.is_finite() {
        return 0.0;
    }
    let (lower, upper) = if bounds.0 <= bounds.1 {
        bounds
    } else {
        (bounds.1, bounds.0)
    };
    if lower <= x && x <= upper {
        return 1.0;
    }
    if margin <= 0.0 || !margin.is_finite() {
        return 0.0;
    }
    let d = if x < lower {
        (lower - x) / margin
    } else {
        (x - upper) / margin
    };
    eval_sigmoid(d, value_at_margin, sigmoid).clamp(0.0, 1.0)
}

/// Official `dm_control/suite/point_mass.py` (`point_mass-easy`) per-step reward in `[0, 1]`.
pub fn reward_point_mass_easy(dist: f64, target_size: f64, ctrls: &[f64]) -> f64 {
    let near_target = tolerance(
        dist,
        (0.0, target_size),
        target_size,
        SigmoidKind::Gaussian,
        DEFAULT_VALUE_AT_MARGIN,
    );
    let control_reward = if ctrls.is_empty() {
        1.0
    } else {
        let sum: f64 = ctrls
            .iter()
            .map(|&c| tolerance(c, (0.0, 0.0), 1.0, SigmoidKind::Quadratic, 0.0))
            .sum();
        sum / (ctrls.len() as f64)
    };
    let small_control = (control_reward + 4.0) / 5.0;
    (near_target * small_control).clamp(0.0, 1.0)
}

/// Official `dm_control/suite/reacher.py` (`reacher-easy`) per-step reward (`1.0` inside `radii`, `0.0` outside).
pub fn reward_reacher_easy(dist: f64, target_radius: f64, finger_radius: f64) -> f64 {
    let radii = (target_radius + finger_radius).max(1e-4);
    tolerance(
        dist,
        (0.0, radii),
        0.0,
        SigmoidKind::Gaussian,
        DEFAULT_VALUE_AT_MARGIN,
    )
}

/// Official `dm_control/suite/cartpole.py` (`cartpole-swingup`) per-step reward in `[0, 1]`.
pub fn reward_cartpole_swingup(cart_x: f64, pole_cos: f64, ctrl0: f64, ang_vel: f64) -> f64 {
    let upright = ((pole_cos.clamp(-1.0, 1.0)) + 1.0) * 0.5;
    let centered = (1.0
        + tolerance(
            cart_x,
            (0.0, 0.0),
            2.0,
            SigmoidKind::Gaussian,
            DEFAULT_VALUE_AT_MARGIN,
        ))
        * 0.5;
    let small_control = (4.0 + tolerance(ctrl0, (0.0, 0.0), 1.0, SigmoidKind::Quadratic, 0.0)) / 5.0;
    let small_velocity = (1.0
        + tolerance(
            ang_vel,
            (0.0, 0.0),
            5.0,
            SigmoidKind::Gaussian,
            DEFAULT_VALUE_AT_MARGIN,
        ))
        * 0.5;
    (upright * small_control * small_velocity * centered).clamp(0.0, 1.0)
}

/// Official `dm_control/suite/walker.py` (`walker-walk`) per-step reward in `[0, 1]`.
pub fn reward_walker_walk(torso_height: f64, torso_upright: f64, horiz_vel: f64) -> f64 {
    const STAND_HEIGHT: f64 = 1.2;
    const WALK_SPEED: f64 = 1.0;

    let standing = tolerance(
        torso_height,
        (STAND_HEIGHT, f64::INFINITY),
        STAND_HEIGHT * 0.5,
        SigmoidKind::Gaussian,
        DEFAULT_VALUE_AT_MARGIN,
    );
    let upright = (1.0 + torso_upright.clamp(-1.0, 1.0)) * 0.5;
    let stand_reward = (3.0 * standing + upright) / 4.0;
    let move_reward = tolerance(
        horiz_vel,
        (WALK_SPEED, f64::INFINITY),
        WALK_SPEED * 0.5,
        SigmoidKind::Linear,
        0.5,
    );
    (stand_reward * (5.0 * move_reward + 1.0) / 6.0).clamp(0.0, 1.0)
}

/// Official `dm_control/suite/cheetah.py` (`cheetah-run`) per-step reward in `[0, 1]`.
pub fn reward_cheetah_run(horiz_vel: f64) -> f64 {
    const RUN_SPEED: f64 = 10.0;
    tolerance(
        horiz_vel,
        (RUN_SPEED, f64::INFINITY),
        RUN_SPEED,
        SigmoidKind::Linear,
        0.0,
    )
    .clamp(0.0, 1.0)
}

/// Official `dm_control/suite/hopper.py` (`hopper-hop`) per-step reward in `[0, 1]`.
pub fn reward_hopper_hop(torso_height: f64, foot_height: f64, horiz_vel: f64) -> f64 {
    const STAND_HEIGHT: f64 = 0.6;
    const HOP_SPEED: f64 = 2.0;

    let height = torso_height - foot_height;
    let standing = tolerance(
        height,
        (STAND_HEIGHT, 2.0),
        STAND_HEIGHT * 0.5,
        SigmoidKind::Gaussian,
        DEFAULT_VALUE_AT_MARGIN,
    );
    let hopping = tolerance(
        horiz_vel,
        (HOP_SPEED, f64::INFINITY),
        HOP_SPEED * 0.5,
        SigmoidKind::Linear,
        0.5,
    );
    (standing * hopping).clamp(0.0, 1.0)
}

/// Official `dm_control/suite/quadruped.py` (`quadruped-walk`) per-step reward in `[0, 1]`.
pub fn reward_quadruped_walk(torso_upright: f64, forward_vel: f64) -> f64 {
    const WALK_SPEED: f64 = 0.5;
    let upright = tolerance(
        torso_upright,
        (1.0, f64::INFINITY),
        2.0,
        SigmoidKind::Linear,
        0.0,
    );
    let move_reward = tolerance(
        forward_vel,
        (WALK_SPEED, f64::INFINITY),
        WALK_SPEED,
        SigmoidKind::Linear,
        0.5,
    );
    (upright * move_reward).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tolerance_matches_dmcontrol_reference_values() {
        assert!((tolerance(0.0, (0.0, 0.05), 0.05, SigmoidKind::Gaussian, 0.1) - 1.0).abs() < 1e-12);
        assert!((tolerance(0.05, (0.0, 0.05), 0.05, SigmoidKind::Gaussian, 0.1) - 1.0).abs() < 1e-12);
        assert!((tolerance(0.10, (0.0, 0.05), 0.05, SigmoidKind::Gaussian, 0.1) - 0.1).abs() < 1e-9);
        assert!((tolerance(0.5, (1.0, f64::INFINITY), 0.5, SigmoidKind::Linear, 0.5) - 0.5).abs() < 1e-9);
        assert!((tolerance(0.0, (1.0, f64::INFINITY), 0.5, SigmoidKind::Linear, 0.5) - 0.0).abs() < 1e-9);
        assert!((tolerance(1.0, (0.0, 0.0), 1.0, SigmoidKind::Quadratic, 0.0) - 0.0).abs() < 1e-9);
        assert_eq!(tolerance(0.07, (0.0, 0.06), 0.0, SigmoidKind::Gaussian, 0.1), 0.0);
        assert_eq!(tolerance(0.05, (0.0, 0.06), 0.0, SigmoidKind::Gaussian, 0.1), 1.0);
    }

    #[test]
    fn dmcontrol_task_rewards_behave_monotonically() {
        let pm_near = reward_point_mass_easy(0.01, 0.015, &[0.0, 0.0]);
        let pm_far = reward_point_mass_easy(0.20, 0.015, &[0.0, 0.0]);
        assert!((pm_near - 1.0).abs() < 1e-9);
        assert!(pm_far < 0.01);

        assert_eq!(reward_reacher_easy(0.03, 0.05, 0.01), 1.0);
        assert_eq!(reward_reacher_easy(0.08, 0.05, 0.01), 0.0);

        let cp_up = reward_cartpole_swingup(0.0, 1.0, 0.0, 0.0);
        let cp_down = reward_cartpole_swingup(0.0, -1.0, 0.0, 0.0);
        assert!((cp_up - 1.0).abs() < 1e-9);
        assert!(cp_down.abs() < 1e-9);

        let wk_walk = reward_walker_walk(1.3, 1.0, 1.1);
        let wk_stand = reward_walker_walk(1.3, 1.0, 0.0);
        let wk_fallen = reward_walker_walk(0.2, 0.0, 0.0);
        assert!((wk_walk - 1.0).abs() < 1e-9);
        assert!((wk_stand - (1.0 / 6.0)).abs() < 1e-6);
        assert!(wk_fallen < wk_stand);

        assert!(reward_cheetah_run(8.0) > reward_cheetah_run(0.5));
        assert!(reward_hopper_hop(1.2, 0.1, 2.0) > reward_hopper_hop(0.3, 0.1, 0.0));
        assert!(reward_quadruped_walk(0.98, 0.6) > reward_quadruped_walk(0.1, 0.0));
        assert!(reward_quadruped_walk(1.0, 0.6) > reward_quadruped_walk(1.0, -0.6));
    }
}
