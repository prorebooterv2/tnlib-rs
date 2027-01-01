//! String-labeled tensors and tenax-style automatic contraction.

use std::collections::HashMap;

use tn_core::{GemmScalar, Tensor, TnError, einsum};

/// A tensor whose axes carry unique string labels (multi-char allowed).
#[derive(Debug, Clone)]
pub struct LabeledTensor<T: GemmScalar> {
    tensor: Tensor<T>,
    labels: Vec<String>,
}

impl<T: GemmScalar> LabeledTensor<T> {
    pub fn new(tensor: Tensor<T>, labels: &[&str]) -> Result<Self, TnError> {
        if labels.len() != tensor.ndim() {
            return Err(TnError::Parse(format!(
                "{} labels for a rank-{} tensor",
                labels.len(),
                tensor.ndim()
            )));
        }
        for (i, l) in labels.iter().enumerate() {
            if labels[..i].contains(l) {
                return Err(TnError::Parse(format!(
                    "duplicate label '{l}' on one tensor"
                )));
            }
        }
        Ok(LabeledTensor {
            tensor,
            labels: labels.iter().map(|s| s.to_string()).collect(),
        })
    }

    pub fn tensor(&self) -> &Tensor<T> {
        &self.tensor
    }

    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Rename labels via `(old, new)` pairs, all at once, so
    /// `[("i", "j"), ("j", "i")]` exchanges two labels. Every `old` must be a
    /// label of this tensor, and only once in the map. A chain such as
    /// `[("i", "k"), ("k", "l")]` is therefore an error, unless the tensor has
    /// a label `k` of its own.
    pub fn relabel(&self, map: &[(&str, &str)]) -> Result<Self, TnError> {
        let mut labels = self.labels.clone();
        for (i, &(old, new)) in map.iter().enumerate() {
            if map[..i].iter().any(|&(earlier, _)| earlier == old) {
                return Err(TnError::Parse(format!("label '{old}' renamed twice")));
            }
            let pos = self
                .labels
                .iter()
                .position(|l| l == old)
                .ok_or_else(|| TnError::Parse(format!("no label '{old}' to rename")))?;
            labels[pos] = new.to_string();
        }
        let refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
        Self::new(self.tensor.clone(), &refs)
    }
}

/// Map distinct string labels to einsum subscript characters
/// (first-appearance order; at most 62 distinct labels).
pub(crate) fn subscript_map<'a, I>(label_lists: I) -> Result<HashMap<String, char>, TnError>
where
    I: IntoIterator<Item = &'a [String]>,
{
    const POOL: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let mut map = HashMap::new();
    for list in label_lists {
        for l in list {
            if !map.contains_key(l) {
                if map.len() == POOL.len() {
                    return Err(TnError::Parse(
                        "more than 62 distinct labels in one network".into(),
                    ));
                }
                map.insert(l.clone(), POOL[map.len()] as char);
            }
        }
    }
    Ok(map)
}

/// Contract by matching shared labels (tenax `contract` semantics): shared
/// labels sum, unique labels become output in first-appearance order unless
/// `output_labels` overrides it.
pub fn contract<T: GemmScalar>(
    ops: &[&LabeledTensor<T>],
    output_labels: Option<&[&str]>,
) -> Result<LabeledTensor<T>, TnError> {
    if ops.is_empty() {
        return Err(TnError::Parse("contract needs at least one tensor".into()));
    }
    let map = subscript_map(ops.iter().map(|o| o.labels.as_slice()))?;

    let mut counts: HashMap<&String, usize> = HashMap::new();
    let mut first_appearance: Vec<&String> = Vec::new();
    for o in ops {
        for l in &o.labels {
            let c = counts.entry(l).or_insert(0);
            *c += 1;
            if *c == 1 {
                first_appearance.push(l);
            }
        }
    }
    let out: Vec<String> = match output_labels {
        Some(req) => {
            for l in req {
                if !counts.contains_key(&l.to_string()) {
                    return Err(TnError::Parse(format!("output label '{l}' not in inputs")));
                }
            }
            req.iter().map(|s| s.to_string()).collect()
        }
        None => first_appearance
            .iter()
            .filter(|l| counts[**l] == 1)
            .map(|l| (*l).clone())
            .collect(),
    };

    let mut subs = String::new();
    for (i, o) in ops.iter().enumerate() {
        if i > 0 {
            subs.push(',');
        }
        for l in &o.labels {
            subs.push(map[l]);
        }
    }
    subs.push_str("->");
    for l in &out {
        subs.push(map[l]);
    }

    let tensors: Vec<&Tensor<T>> = ops.iter().map(|o| &o.tensor).collect();
    let result = einsum(&subs, &tensors)?;
    let refs: Vec<&str> = out.iter().map(|s| s.as_str()).collect();
    LabeledTensor::new(result, &refs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tn_core::{Tensor, matmul};

    fn lt(data: Vec<f64>, shape: &[usize], labels: &[&str]) -> LabeledTensor<f64> {
        LabeledTensor::new(Tensor::from_vec(data, shape).unwrap(), labels).unwrap()
    }

    #[test]
    fn contract_shared_label_is_matmul() {
        let a = lt(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], &["i", "j"]);
        let b = lt((0..12).map(|x| x as f64).collect(), &[3, 4], &["j", "k"]);
        let c = contract(&[&a, &b], None).unwrap();
        assert_eq!(c.labels(), &["i".to_string(), "k".to_string()]);
        let m = matmul(a.tensor(), b.tensor()).unwrap();
        assert!((&m - c.tensor()).norm() < 1e-12);
    }

    #[test]
    fn output_order_is_first_appearance_and_overridable() {
        let a = lt(vec![0.0; 6], &[2, 3], &["x", "s"]);
        let b = lt(vec![0.0; 12], &[3, 4], &["s", "y"]);
        let c = contract(&[&a, &b], None).unwrap();
        assert_eq!(c.labels(), &["x".to_string(), "y".to_string()]);
        let c2 = contract(&[&a, &b], Some(&["y", "x"])).unwrap();
        assert_eq!(c2.labels(), &["y".to_string(), "x".to_string()]);
        assert_eq!(c2.tensor().shape(), &[4, 2]);
    }

    #[test]
    fn hyper_label_and_outer_product() {
        // label "i" on three tensors: einsum hyperedge semantics
        let p = lt(vec![1.0, 2.0], &[2], &["i"]);
        let q = lt(vec![3.0, 4.0], &[2], &["i"]);
        let r = lt(vec![5.0, 6.0], &[2], &["i"]);
        let s = contract(&[&p, &q, &r], None).unwrap();
        assert_eq!(s.tensor().ndim(), 0);
        // Σ_i p_i q_i r_i = 1·3·5 + 2·4·6 = 63
        assert_eq!(s.tensor().get(&[]), Some(63.0));

        // no shared labels → outer product
        let u = lt(vec![1.0, 2.0], &[2], &["a"]);
        let v = lt(vec![10.0, 20.0, 30.0], &[3], &["b"]);
        let o = contract(&[&u, &v], None).unwrap();
        assert_eq!(o.tensor().shape(), &[2, 3]);
        assert_eq!(o.tensor().get(&[1, 2]), Some(60.0));
    }

    #[test]
    fn relabel_and_multichar_labels() {
        let a = lt(vec![0.0; 6], &[2, 3], &["left", "phys"]);
        let b = a.relabel(&[("phys", "sigma")]).unwrap();
        assert_eq!(b.labels(), &["left".to_string(), "sigma".to_string()]);
        assert!(a.relabel(&[("nope", "x")]).is_err());
    }

    #[test]
    fn construction_and_output_errors() {
        let t = Tensor::<f64>::zeros(&[2, 3]);
        assert!(LabeledTensor::new(t.clone(), &["i"]).is_err()); // rank mismatch
        assert!(LabeledTensor::new(t.clone(), &["i", "i"]).is_err()); // dup label
        let a = LabeledTensor::new(t, &["i", "j"]).unwrap();
        assert!(contract(&[&a], Some(&["z"])).is_err()); // unknown output label
    }
}
