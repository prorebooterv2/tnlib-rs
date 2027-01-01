//! .net file parser and NetworkBlueprint (tenax dialect, Cytnx-tolerant).
//! Format spec distilled in docs/refs/m06-netfile.md.

use std::collections::HashMap;

use tn_core::{GemmScalar, Tensor, TnError};

use crate::labeled::{LabeledTensor, contract};

/// Parsed `.net` topology.
#[derive(Debug, Clone)]
pub struct NetSpec {
    /// Tensor name → ordered labels, in declaration order.
    pub tensors: Vec<(String, Vec<String>)>,
    /// `None` if no TOUT line; `Some(vec![])` for an explicit scalar output.
    pub tout: Option<Vec<String>>,
    /// Raw ORDER string, name-validated (execution ignores it — see launch()).
    pub order: Option<String>,
}

fn err(msg: impl Into<String>) -> TnError {
    TnError::Parse(msg.into())
}

/// Parse the tenax `.net` dialect. Cytnx tolerance: `;` in TOUT reads as `,`.
pub fn parse_netfile(source: &str) -> Result<NetSpec, TnError> {
    let mut tensors: Vec<(String, Vec<String>)> = Vec::new();
    let mut tout: Option<Vec<String>> = None;
    let mut order: Option<String> = None;

    for raw in source.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (head, rest) = line
            .split_once(':')
            .ok_or_else(|| err(format!("expected 'Name: labels' line, got {line:?}")))?;
        let head = head.trim();
        let split_labels = |s: &str| -> Vec<String> {
            s.split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect()
        };
        match head {
            "TOUT" => {
                if tout.is_some() {
                    return Err(err("duplicate TOUT line"));
                }
                tout = Some(split_labels(&rest.replace(';', ",")));
            }
            "ORDER" => {
                if order.is_some() {
                    return Err(err("duplicate ORDER line"));
                }
                order = Some(rest.trim().to_string());
            }
            name => {
                if name.is_empty() {
                    return Err(err(format!("empty tensor name in {line:?}")));
                }
                if tensors.iter().any(|(n, _)| n == name) {
                    return Err(err(format!("duplicate tensor name {name:?}")));
                }
                tensors.push((name.to_string(), split_labels(rest)));
            }
        }
    }

    // netfile-level rule: a label may appear on at most two tensors
    let mut counts: HashMap<&String, usize> = HashMap::new();
    for (_, labels) in &tensors {
        for l in labels {
            *counts.entry(l).or_insert(0) += 1;
        }
    }
    if let Some((l, c)) = counts.iter().find(|&(_, &c)| c > 2) {
        return Err(err(format!("label {l:?} appears on {c} tensors (max 2)")));
    }
    // TOUT labels must exist
    if let Some(out) = &tout {
        for l in out {
            if !counts.contains_key(l) {
                return Err(err(format!("TOUT label {l:?} not on any tensor")));
            }
        }
    }
    // ORDER: validate mentioned names (execution order itself is ignored)
    if let Some(o) = &order {
        for name in o
            .split(['(', ')', ','])
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if !tensors.iter().any(|(n, _)| n == name) {
                return Err(err(format!("ORDER references unknown tensor {name:?}")));
            }
        }
    }
    Ok(NetSpec {
        tensors,
        tout,
        order,
    })
}

/// Reusable network template: parse once, fill slots, launch repeatedly.
///
/// Compatibility note: `ORDER` lines are parsed and validated, but `launch()`
/// always chooses the contraction order via the DP-optimal path planner
/// (never worse than a manual order under our cost model).
#[derive(Debug, Clone)]
pub struct NetworkBlueprint<T: GemmScalar> {
    spec: NetSpec,
    slots: HashMap<String, Tensor<T>>,
}

impl<T: GemmScalar> NetworkBlueprint<T> {
    pub fn new(source: &str) -> Result<Self, TnError> {
        Ok(NetworkBlueprint {
            spec: parse_netfile(source)?,
            slots: HashMap::new(),
        })
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.spec.tensors.iter().map(|(n, _)| n.as_str()).collect()
    }

    pub fn put_tensor(&mut self, name: &str, t: Tensor<T>) -> Result<(), TnError> {
        let labels = self
            .spec
            .tensors
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, l)| l)
            .ok_or_else(|| err(format!("unknown tensor name {name:?}")))?;
        if t.ndim() != labels.len() {
            return Err(err(format!(
                "tensor {name:?} has rank {} but blueprint expects {}",
                t.ndim(),
                labels.len()
            )));
        }
        self.slots.insert(name.to_string(), t);
        Ok(())
    }

    pub fn launch(&self) -> Result<LabeledTensor<T>, TnError> {
        let mut labeled: Vec<LabeledTensor<T>> = Vec::with_capacity(self.spec.tensors.len());
        for (name, labels) in &self.spec.tensors {
            let t = self
                .slots
                .get(name)
                .ok_or_else(|| err(format!("slot {name:?} not filled")))?;
            let refs: Vec<&str> = labels.iter().map(|s| s.as_str()).collect();
            labeled.push(LabeledTensor::new(t.clone(), &refs)?);
        }
        let refs: Vec<&LabeledTensor<T>> = labeled.iter().collect();
        match &self.spec.tout {
            Some(out) => {
                let out_refs: Vec<&str> = out.iter().map(|s| s.as_str()).collect();
                contract(&refs, Some(&out_refs))
            }
            None => contract(&refs, None),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tn_core::{Tensor, matmul};

    const CHAIN: &str = "\n# a comment\nA: i, j\nB: j, k\nTOUT: i, k\n";

    #[test]
    fn parse_basic_topology() {
        let spec = parse_netfile(CHAIN).unwrap();
        assert_eq!(spec.tensors.len(), 2);
        assert_eq!(spec.tensors[0].0, "A");
        assert_eq!(spec.tensors[0].1, vec!["i".to_string(), "j".to_string()]);
        assert_eq!(spec.tout, Some(vec!["i".to_string(), "k".to_string()]));
        assert!(spec.order.is_none());
    }

    #[test]
    fn parse_tout_variants_and_cytnx_semicolon() {
        // absent TOUT → None
        assert_eq!(parse_netfile("A: i, j\nB: j, k").unwrap().tout, None);
        // present but empty → Some(empty) = scalar output
        assert_eq!(
            parse_netfile("A: i\nB: i\nTOUT:").unwrap().tout,
            Some(vec![])
        );
        // Cytnx row/col separator ';' tolerated as ','
        assert_eq!(
            parse_netfile("A: i, j\nB: j, k\nTOUT: i; k").unwrap().tout,
            Some(vec!["i".to_string(), "k".to_string()])
        );
    }

    #[test]
    fn parse_order_and_errors() {
        let spec = parse_netfile("A: i, j\nB: j, k\nORDER: (A, B)").unwrap();
        assert_eq!(spec.order.as_deref(), Some("(A, B)"));
        // unknown name inside ORDER
        assert!(parse_netfile("A: i, j\nB: j, k\nORDER: (A, C)").is_err());
        // duplicate tensor name
        assert!(parse_netfile("A: i\nA: j").is_err());
        // label on three tensors is a netfile-level error
        assert!(parse_netfile("A: x\nB: x\nC: x").is_err());
        // garbage line
        assert!(parse_netfile("A i j").is_err());
    }

    #[test]
    fn blueprint_end_to_end_matmul_with_tout_permutation() {
        let a = Tensor::from_vec(vec![1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]).unwrap();
        let b = Tensor::from_vec((0..12).map(|x| x as f64).collect(), &[3, 4]).unwrap();

        let mut bp = NetworkBlueprint::new(CHAIN).unwrap();
        assert_eq!(bp.tensor_names(), vec!["A", "B"]);
        bp.put_tensor("A", a.clone()).unwrap();
        bp.put_tensor("B", b.clone()).unwrap();
        let out = bp.launch().unwrap();
        let m = matmul(&a, &b).unwrap();
        assert!((&m - out.tensor()).norm() < 1e-12);

        // TOUT permutation respected
        let mut bp2 = NetworkBlueprint::new("A: i, j\nB: j, k\nTOUT: k, i").unwrap();
        bp2.put_tensor("A", a.clone()).unwrap();
        bp2.put_tensor("B", b.clone()).unwrap();
        let out2 = bp2.launch().unwrap();
        assert_eq!(out2.tensor().shape(), &[4, 2]);
        assert!((&m.t().contiguous() - out2.tensor()).norm() < 1e-12);

        // ORDER present: parsed, validated, and result identical
        let mut bp3 = NetworkBlueprint::new("A: i, j\nB: j, k\nTOUT: i, k\nORDER: (A, B)").unwrap();
        bp3.put_tensor("A", a.clone()).unwrap();
        bp3.put_tensor("B", b).unwrap();
        assert!((out.tensor() - bp3.launch().unwrap().tensor()).norm() < 1e-12);
    }

    #[test]
    fn blueprint_scalar_output_and_slot_errors() {
        let v = Tensor::from_vec(vec![1.0f64, 2.0], &[2]).unwrap();
        let w = Tensor::from_vec(vec![10.0f64, 20.0], &[2]).unwrap();
        let mut bp = NetworkBlueprint::new("V: i\nW: i\nTOUT:").unwrap();
        bp.put_tensor("V", v.clone()).unwrap();
        // launch with a missing slot fails
        assert!(bp.launch().is_err());
        bp.put_tensor("W", w).unwrap();
        let out = bp.launch().unwrap();
        assert_eq!(out.tensor().get(&[]), Some(50.0));

        // unknown slot name / rank mismatch
        assert!(bp.put_tensor("X", v.clone()).is_err());
        let mut bp2 = NetworkBlueprint::new("V: i, j\nW: j\nTOUT: i").unwrap();
        assert!(bp2.put_tensor("V", v).is_err());
    }
}
