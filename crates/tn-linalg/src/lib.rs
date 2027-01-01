//! Decompositions (SVD/QR/eigh) and iterative solvers.
pub mod facade;
pub use facade::{EigResult, EighResult, LinalgScalar, QrResult, SvdResult, eig, eigh, qr, svd};
mod scale;
pub mod truncate;
pub use facade::{TruncatedSvd, svd_truncated};
pub use truncate::{Truncation, TruncationSpec, truncate_spectrum};
pub mod iterative;
pub use iterative::{
    EigResultIter, GroundResult, KrylovVector, LinearOp, arnoldi_dominant, gmres, lanczos_expm,
    lanczos_ground,
};
