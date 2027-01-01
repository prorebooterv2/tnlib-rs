//! Dense tensor core: scalars, storage, views, einsum.
pub mod scalar;
pub use scalar::Scalar;
pub mod error;
pub mod storage;
pub mod tensor;
pub use error::TnError;
pub use tensor::Tensor;
pub mod contract;
pub use contract::{GemmScalar, matmul, tensordot};
pub mod einsum;
pub use einsum::{einsum, einsum_cache_contains, einsum_cache_len, einsum_path, path_cost};
