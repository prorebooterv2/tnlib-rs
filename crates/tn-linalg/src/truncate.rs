//! Spectrum truncation mirroring tenax exactly (docs/refs/m03-truncation.md).

#[derive(Debug, Clone, Default)]
pub struct TruncationSpec {
    /// Hard cap on the kept bond dimension (tenax `max_singular_values`).
    pub max_singular_values: Option<usize>,
    /// Relative 2-norm budget for the DISCARDED weight (tenax `max_truncation_err`).
    pub max_truncation_err: Option<f64>,
    /// Divide kept values by their sum (sum-to-1, tenax `normalize`).
    pub normalize: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Truncation {
    pub n_keep: usize,
    /// sqrt(Σ_discarded σ² / Σ_all σ²); 0 when nothing is discarded.
    pub truncation_err: f64,
}

/// Decide how many of the descending singular values to keep.
///
/// Mirrors tenax linalg.py:440-455 verbatim, including the keep-all quirk
/// when the error budget is never exceeded — see docs/refs/m03-truncation.md.
pub fn truncate_spectrum(s_desc: &[f64], spec: &TruncationSpec) -> Truncation {
    let n_total = s_desc.len();
    if n_total == 0 {
        return Truncation {
            n_keep: 0,
            truncation_err: 0.0,
        };
    }
    let total_sq: f64 = s_desc.iter().map(|x| x * x).sum();
    let mut n_keep = n_total;
    if let Some(err) = spec.max_truncation_err
        && total_sq > 0.0
    {
        let mut trunc_sq = 0.0;
        let mut broke = false;
        for i in (1..n_total).rev() {
            trunc_sq += s_desc[i] * s_desc[i];
            if trunc_sq / total_sq > err * err {
                n_keep = i + 1;
                broke = true;
                break;
            }
        }
        if !broke {
            n_keep = n_total; // tenax for-else: budget never exceeded → keep all
        }
    }
    if let Some(chi) = spec.max_singular_values {
        n_keep = n_keep.min(chi);
    }
    n_keep = n_keep.clamp(1, n_total);
    let truncation_err = if total_sq > 0.0 && n_keep < n_total {
        let disc: f64 = s_desc[n_keep..].iter().map(|x| x * x).sum();
        (disc / total_sq).sqrt()
    } else {
        0.0
    };
    Truncation {
        n_keep,
        truncation_err,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::svd_truncated;
    use tn_core::{Tensor, matmul};

    fn spec(chi: Option<usize>, err: Option<f64>, normalize: bool) -> TruncationSpec {
        TruncationSpec {
            max_singular_values: chi,
            max_truncation_err: err,
            normalize,
        }
    }

    #[test]
    fn chi_cap_alone() {
        let t = truncate_spectrum(&[4.0, 3.0, 2.0, 1.0], &spec(Some(2), None, false));
        assert_eq!(t.n_keep, 2);
        // discarded = sqrt((4+1)/30)
        assert!((t.truncation_err - (5.0f64 / 30.0).sqrt()).abs() < 1e-15);
    }

    #[test]
    fn err_budget_walk_hand_computed() {
        // spectrum [2, 1, 0.5, 0.1]; total_sq = 5.26
        // tail walk: +0.1²=0.01 (ratio 0.0019, ok), +0.5²=0.26 (ratio 0.0494 > 0.3²=0.09? no)
        // +1²=1.26 (ratio 0.2395 > 0.09 → break at i=1, n_keep=2)
        let t = truncate_spectrum(&[2.0, 1.0, 0.5, 0.1], &spec(None, Some(0.3), false));
        assert_eq!(t.n_keep, 2);
    }

    #[test]
    fn keep_all_quirk_when_budget_never_exceeded() {
        // err so large the whole tail fits the budget → tenax keeps EVERYTHING
        let t = truncate_spectrum(&[2.0, 1.0, 0.5, 0.1], &spec(None, Some(10.0), false));
        assert_eq!(t.n_keep, 4);
        assert_eq!(t.truncation_err, 0.0);
    }

    #[test]
    fn clamp_to_at_least_one() {
        let t = truncate_spectrum(&[1.0, 0.5], &spec(Some(0), None, false));
        assert_eq!(t.n_keep, 1);
    }

    #[test]
    fn combined_chi_and_err_take_min() {
        let t = truncate_spectrum(&[2.0, 1.0, 0.5, 0.1], &spec(Some(1), Some(0.3), false));
        assert_eq!(t.n_keep, 1);
    }

    #[test]
    fn svd_truncated_slices_consistently_and_reports_err() {
        let a = Tensor::<f64>::rand_normal(&[8, 8], 61);
        let r = svd_truncated(&a, &spec(Some(3), None, false)).unwrap();
        assert_eq!(r.u.shape(), &[8, 3]);
        assert_eq!(r.s.shape(), &[3]);
        assert_eq!(r.vh.shape(), &[3, 8]);
        assert_eq!(r.s_full.shape(), &[8]);
        let mut d = Tensor::<f64>::zeros(&[3, 3]);
        for i in 0..3 {
            d.set(&[i, i], r.s.get(&[i]).unwrap()).unwrap();
        }
        let recon = matmul(&matmul(&r.u, &d).unwrap(), &r.vh).unwrap();
        let rel = (&recon - &a).norm() / a.norm();
        assert!((rel - r.truncation_err).abs() < 1e-10);
    }

    #[test]
    fn normalize_sums_kept_to_one() {
        let a = Tensor::<f64>::rand_normal(&[6, 6], 62);
        let r = svd_truncated(&a, &spec(Some(4), None, true)).unwrap();
        let sum: f64 = r.s.iter_logical().sum();
        assert!((sum - 1.0).abs() < 1e-12);
        // s_full stays unnormalized
        let full0 = r.s_full.get(&[0]).unwrap();
        assert!(full0 > r.s.get(&[0]).unwrap());
    }
}
