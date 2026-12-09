//! The library's error type. Every refusal names what was refused and why, so
//! a bench log reads without the source at hand.

use std::path::PathBuf;

/// What the generator or a metric refused.
#[derive(Debug, thiserror::Error)]
pub enum SynthError {
    /// A description (sensor, scene, layout, region) refused whole.
    #[error("invalid {what}: {why}")]
    Invalid { what: &'static str, why: String },
    /// The correlated-noise model could not reach its measured targets.
    #[error("correlated-noise fit: {0}")]
    Fit(String),
    /// A metric's input has no usable sample, or its premise does not hold.
    #[error("metric {metric}: {why}")]
    Metric { metric: &'static str, why: String },
    /// A frame, truth plane or sidecar could not be written.
    #[error("writing {path}: {source}")]
    Write {
        path: PathBuf,
        source: std::io::Error,
    },
    /// A sidecar could not be serialised.
    #[error("sidecar JSON: {0}")]
    Json(#[from] serde_json::Error),
}

/// Shorthand for an [`SynthError::Invalid`].
pub(crate) fn invalid(what: &'static str, why: impl Into<String>) -> SynthError {
    SynthError::Invalid {
        what,
        why: why.into(),
    }
}

/// Shorthand for a [`SynthError::Metric`].
pub(crate) fn metric_error(metric: &'static str, why: impl Into<String>) -> SynthError {
    SynthError::Metric {
        metric,
        why: why.into(),
    }
}
