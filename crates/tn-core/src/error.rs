//! Error type shared across tn-core operations.

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TnError {
    ShapeMismatch {
        expected: Vec<usize>,
        got: Vec<usize>,
    },
    InvalidAxes {
        axes: Vec<usize>,
        ndim: usize,
    },
    LengthMismatch {
        expected: usize,
        got: usize,
    },
    NotContiguous,
    /// A backend solver (e.g. faer decomposition) failed.
    Backend(String),
    /// Malformed einsum subscripts.
    Parse(String),
}

impl std::fmt::Display for TnError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TnError::ShapeMismatch { expected, got } => {
                write!(f, "shape mismatch: expected {expected:?}, got {got:?}")
            }
            TnError::InvalidAxes { axes, ndim } => {
                write!(f, "invalid axes {axes:?} for tensor of rank {ndim}")
            }
            TnError::LengthMismatch { expected, got } => {
                write!(f, "length mismatch: expected {expected}, got {got}")
            }
            TnError::NotContiguous => write!(f, "operation requires a contiguous tensor"),
            TnError::Backend(msg) => write!(f, "backend solver error: {msg}"),
            TnError::Parse(msg) => write!(f, "einsum parse error: {msg}"),
        }
    }
}

impl std::error::Error for TnError {}
