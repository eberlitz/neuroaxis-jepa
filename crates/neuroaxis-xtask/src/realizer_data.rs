//! `M126` (`D-155`): Thin `xtask` entrypoint helper for auditing & verifying the
//! `data/checkpoints_m126_realizer/` staging directory.

use std::path::Path;

use crate::{XtaskError, run_audit_licenses};

/// Verifies `data/checkpoints_m126_realizer/ATTRIBUTION.json` exists and passes the
/// full workspace license audit with `0` violations.
pub fn audit_m126_realizer_staging(data_root: &Path) -> Result<(), XtaskError> {
    let stage = data_root.join("checkpoints_m126_realizer");
    let attr = stage.join("ATTRIBUTION.json");
    if !attr.is_file() {
        return Err(XtaskError::Cli(format!(
            "missing '{}' — run `neuroaxis-cli train realizer --build-sft` first",
            attr.display()
        )));
    }
    let raw = std::fs::read_to_string(&attr)?;
    let parsed: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| XtaskError::Cli(format!("invalid JSON in '{}': {e}", attr.display())))?;
    let license = parsed
        .get("license")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    let tier = parsed
        .get("tier")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown");
    println!(
        "M126 staging ATTRIBUTION OK: license={license} tier={tier} ({})",
        attr.display()
    );
    run_audit_licenses(data_root)
}
