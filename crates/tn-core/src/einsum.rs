//! Einsum: subscript parsing, pairwise batch-aware execution, and
//! contraction-path optimization (DP-optimal ≤14 operands, greedy above).

use std::collections::{HashMap, HashSet};

use crate::contract::{GemmScalar, tensordot};
use crate::error::TnError;
use crate::scalar::Scalar;
use crate::tensor::{Tensor, count, new_len};

/// Parse "ab,bc->ac" against operand shapes: returns (per-operand labels,
/// output labels). Implicit output = labels occurring exactly once, sorted.
fn parse_terms(subscripts: &str, shapes: &[&[usize]]) -> Result<(Vec<Vec<u8>>, Vec<u8>), TnError> {
    let s: String = subscripts.chars().filter(|c| !c.is_whitespace()).collect();
    let mut parts = s.split("->");
    let lhs = parts.next().unwrap_or("");
    let rhs = parts.next();
    if parts.next().is_some() {
        return Err(TnError::Parse("more than one '->'".into()));
    }
    let inputs: Vec<Vec<u8>> = lhs.split(',').map(|t| t.bytes().collect()).collect();
    if inputs.len() != shapes.len() {
        return Err(TnError::Parse(format!(
            "{} operand terms but {} tensors",
            inputs.len(),
            shapes.len()
        )));
    }
    let mut counts: HashMap<u8, usize> = HashMap::new();
    let mut dims: HashMap<u8, usize> = HashMap::new();
    for (labels, op_shape) in inputs.iter().zip(shapes) {
        if labels.len() != op_shape.len() {
            return Err(TnError::Parse(format!(
                "term has {} labels but tensor has rank {}",
                labels.len(),
                op_shape.len()
            )));
        }
        let mut seen = HashSet::new();
        for (l, &d) in labels.iter().zip(*op_shape) {
            if !l.is_ascii_alphanumeric() {
                return Err(TnError::Parse(format!("bad label '{}'", *l as char)));
            }
            if !seen.insert(*l) {
                return Err(TnError::Parse(format!(
                    "repeated label '{}' within one operand (traces unsupported)",
                    *l as char
                )));
            }
            *counts.entry(*l).or_insert(0) += 1;
            match dims.entry(*l) {
                std::collections::hash_map::Entry::Occupied(e) if *e.get() != d => {
                    return Err(TnError::Parse(format!(
                        "label '{}' bound to both {} and {}",
                        *l as char,
                        e.get(),
                        d
                    )));
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(d);
                }
                _ => {}
            }
        }
    }
    let output: Vec<u8> = match rhs {
        Some(r) => {
            let out: Vec<u8> = r.bytes().collect();
            let mut seen = HashSet::new();
            for l in &out {
                if !counts.contains_key(l) {
                    return Err(TnError::Parse(format!(
                        "output label '{}' not in inputs",
                        *l as char
                    )));
                }
                if !seen.insert(*l) {
                    return Err(TnError::Parse("repeated output label".into()));
                }
            }
            out
        }
        None => {
            let mut once: Vec<u8> = counts
                .iter()
                .filter(|&(_, &c)| c == 1)
                .map(|(&l, _)| l)
                .collect();
            once.sort_unstable();
            once
        }
    };
    Ok((inputs, output))
}

/// Tensor-facing wrapper over [`parse_terms`].
fn parse_subscripts<T: Scalar>(
    subscripts: &str,
    ops: &[&Tensor<T>],
) -> Result<(Vec<Vec<u8>>, Vec<u8>), TnError> {
    let shapes: Vec<&[usize]> = ops.iter().map(|t| t.shape()).collect();
    parse_terms(subscripts, &shapes)
}

/// Sum out `axes` of `t` by contracting with an all-ones tensor.
fn sum_axes<T: GemmScalar>(t: &Tensor<T>, axes: &[usize]) -> Result<Tensor<T>, TnError> {
    if t.is_empty() {
        // The sums are zero, and the tensor of ones could be huge.
        let kept: Vec<usize> = (0..t.ndim())
            .filter(|i| !axes.contains(i))
            .map(|i| t.shape()[i])
            .collect();
        return Tensor::from_vec(vec![T::zero(); new_len::<T>(&kept)?], &kept);
    }
    let dims: Vec<usize> = axes.iter().map(|&a| t.shape()[a]).collect();
    let ones = Tensor::<T>::ones(&dims);
    let ones_axes: Vec<usize> = (0..axes.len()).collect();
    tensordot(t, &ones, axes, &ones_axes)
}

/// Contract one pair. `keep` = labels needed by other operands or the output.
/// Returns the result tensor and its labels.
fn pair_contract<T: GemmScalar>(
    a: &Tensor<T>,
    la: &[u8],
    b: &Tensor<T>,
    lb: &[u8],
    keep: &HashSet<u8>,
) -> Result<(Tensor<T>, Vec<u8>), TnError> {
    let set_a: HashSet<u8> = la.iter().copied().collect();
    let set_b: HashSet<u8> = lb.iter().copied().collect();
    let batch: Vec<u8> = la
        .iter()
        .copied()
        .filter(|l| set_b.contains(l) && keep.contains(l))
        .collect();
    let contracted: Vec<u8> = la
        .iter()
        .copied()
        .filter(|l| set_b.contains(l) && !keep.contains(l))
        .collect();
    let free_a: Vec<u8> = la.iter().copied().filter(|l| !set_b.contains(l)).collect();
    let free_b: Vec<u8> = lb.iter().copied().filter(|l| !set_a.contains(l)).collect();
    let pos = |labels: &[u8], l: u8| labels.iter().position(|&x| x == l).expect("label present");

    if batch.is_empty() {
        let axes_a: Vec<usize> = contracted.iter().map(|&l| pos(la, l)).collect();
        let axes_b: Vec<usize> = contracted.iter().map(|&l| pos(lb, l)).collect();
        let out = tensordot(a, b, &axes_a, &axes_b)?;
        let labels: Vec<u8> = free_a.into_iter().chain(free_b).collect();
        return Ok((out, labels));
    }

    // Batched GEMM: [batch, m, k] · [batch, k, n] → [batch, m, n].
    let perm_a: Vec<usize> = batch
        .iter()
        .chain(&free_a)
        .chain(&contracted)
        .map(|&l| pos(la, l))
        .collect();
    let perm_b: Vec<usize> = batch
        .iter()
        .chain(&contracted)
        .chain(&free_b)
        .map(|&l| pos(lb, l))
        .collect();
    let ac = a.permute(&perm_a)?.contiguous();
    let bc = b.permute(&perm_b)?.contiguous();
    let bdims: Vec<usize> = ac.shape()[..batch.len()].to_vec();
    let bsz = count(&bdims);
    let m = count(&ac.shape()[batch.len()..batch.len() + free_a.len()]);
    let k = count(&ac.shape()[batch.len() + free_a.len()..]);
    let n = count(&bc.shape()[batch.len() + contracted.len()..]);
    let av = ac.contiguous_slice().expect("contiguous() is canonical");
    let bv = bc.contiguous_slice().expect("contiguous() is canonical");
    let mut out = vec![T::zero(); new_len::<T>(&[bsz, m, n])?];
    // If one of the sizes stopped at `usize::MAX`, the result is empty.
    let batches = if out.is_empty() { 0 } else { bsz };
    for i in 0..batches {
        // SAFETY: each slice window is exactly m·k / k·n / m·n elements of
        // contiguous row-major data. The result isn't empty, so none of the
        // sizes is larger than its tensor.
        unsafe {
            T::gemm_raw(
                m,
                k,
                n,
                T::one(),
                av[i * m * k..].as_ptr(),
                k as isize,
                1,
                bv[i * k * n..].as_ptr(),
                n as isize,
                1,
                T::zero(),
                out[i * m * n..].as_mut_ptr(),
                n as isize,
                1,
            );
        }
    }
    let mut shape = bdims;
    shape.extend(free_a.iter().map(|&l| a.shape()[pos(la, l)]));
    shape.extend(free_b.iter().map(|&l| b.shape()[pos(lb, l)]));
    let labels: Vec<u8> = batch.into_iter().chain(free_a).chain(free_b).collect();
    Ok((Tensor::from_vec(out, &shape)?, labels))
}

/// Sum out any label of `t` that no other operand needs and the output
/// doesn't mention; returns updated (tensor, labels).
fn shed_dead_labels<T: GemmScalar>(
    t: Tensor<T>,
    labels: Vec<u8>,
    needed: &HashSet<u8>,
) -> Result<(Tensor<T>, Vec<u8>), TnError> {
    let dead: Vec<usize> = labels
        .iter()
        .enumerate()
        .filter(|(_, l)| !needed.contains(l))
        .map(|(i, _)| i)
        .collect();
    if dead.is_empty() {
        return Ok((t, labels));
    }
    let kept: Vec<u8> = labels
        .iter()
        .copied()
        .filter(|l| needed.contains(l))
        .collect();
    Ok((sum_axes(&t, &dead)?, kept))
}

// ---------- Path optimization ----------

/// Bitmask model of a network: one bit per distinct label (≤ 64).
struct Net {
    masks: Vec<u64>,
    bit_dims: Vec<u128>,
    out_mask: u64,
}

fn build_net(inputs: &[Vec<u8>], output: &[u8], shapes: &[&[usize]]) -> Result<Net, TnError> {
    let mut bit_of: HashMap<u8, usize> = HashMap::new();
    let mut bit_dims: Vec<u128> = Vec::new();
    for (labels, shape) in inputs.iter().zip(shapes) {
        for (l, &d) in labels.iter().zip(*shape) {
            if !bit_of.contains_key(l) {
                if bit_dims.len() == 64 {
                    return Err(TnError::Parse("more than 64 distinct labels".into()));
                }
                bit_of.insert(*l, bit_dims.len());
                bit_dims.push(d as u128);
            }
        }
    }
    let mask_of =
        |labels: &[u8]| -> u64 { labels.iter().fold(0u64, |m, l| m | (1u64 << bit_of[l])) };
    Ok(Net {
        masks: inputs.iter().map(|l| mask_of(l)).collect(),
        bit_dims,
        out_mask: mask_of(output),
    })
}

fn size_of_mask(mask: u64, bit_dims: &[u128]) -> u128 {
    let mut p: u128 = 1;
    let mut m = mask;
    while m != 0 {
        let b = m.trailing_zeros() as usize;
        p = p.saturating_mul(bit_dims[b]);
        m &= m - 1;
    }
    p
}

/// Path convention (opt_einsum): each step contracts positions (i, j) of the
/// evolving operand list (i < j); both are removed, the result is appended.
fn dp_path(net: &Net) -> Vec<(usize, usize)> {
    let n = net.masks.len();
    let full: u64 = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let labels_in = |s: u64| -> u64 {
        (0..n)
            .filter(|i| s & (1 << i) != 0)
            .fold(0, |m, i| m | net.masks[i])
    };
    // result(S) = labels(S) ∩ (labels(complement) ∪ output)
    let result_of = |s: u64| -> u64 { labels_in(s) & (labels_in(full & !s) | net.out_mask) };
    let mut best: Vec<Option<(u128, u64)>> = vec![None; 1 << n]; // (cost, split T)
    for i in 0..n {
        best[1 << i] = Some((0, 0));
    }
    let mut subsets: Vec<u64> = (1..=full).filter(|s| s.count_ones() >= 2).collect();
    subsets.sort_by_key(|s| s.count_ones());
    for &s in &subsets {
        let low = 1u64 << s.trailing_zeros();
        let mut t = (s - 1) & s;
        let mut best_here: Option<(u128, u64)> = None;
        while t > 0 {
            if t & low != 0 {
                // T contains the lowest bit → each split visited once
                let u = s & !t;
                if let (Some((ct, _)), Some((cu, _))) = (best[t as usize], best[u as usize]) {
                    let step = size_of_mask(result_of(t) | result_of(u), &net.bit_dims);
                    let cost = ct.saturating_add(cu).saturating_add(step);
                    if best_here.is_none_or(|(c, _)| cost < c) {
                        best_here = Some((cost, t));
                    }
                }
            }
            t = (t - 1) & s;
        }
        best[s as usize] = best_here;
    }
    // Reconstruct tree post-order into subset pairs.
    let mut pairs: Vec<(u64, u64)> = Vec::new();
    fn emit(s: u64, best: &[Option<(u128, u64)>], pairs: &mut Vec<(u64, u64)>) {
        if s.count_ones() <= 1 {
            return;
        }
        let (_, t) = best[s as usize].expect("dp table complete");
        let u = s & !t;
        emit(t, best, pairs);
        emit(u, best, pairs);
        pairs.push((t, u));
    }
    emit(full, &best, &mut pairs);
    subset_pairs_to_positions(n, &pairs)
}

fn subset_pairs_to_positions(n: usize, pairs: &[(u64, u64)]) -> Vec<(usize, usize)> {
    let mut active: Vec<u64> = (0..n).map(|i| 1u64 << i).collect();
    let mut out = Vec::with_capacity(pairs.len());
    for &(ta, tb) in pairs {
        let i = active.iter().position(|&m| m == ta).expect("subset active");
        let j = active.iter().position(|&m| m == tb).expect("subset active");
        let (i, j) = (i.min(j), i.max(j));
        out.push((i, j));
        active.remove(j);
        active.remove(i);
        active.push(ta | tb);
    }
    out
}

fn greedy_path(net: &Net) -> Vec<(usize, usize)> {
    let mut active: Vec<u64> = net.masks.clone();
    let mut out = Vec::new();
    while active.len() > 1 {
        let mut pick: Option<(u128, u128, usize, usize)> = None;
        for i in 0..active.len() {
            for j in i + 1..active.len() {
                let others: u64 = active
                    .iter()
                    .enumerate()
                    .filter(|&(k, _)| k != i && k != j)
                    .fold(net.out_mask, |m, (_, &x)| m | x);
                let cost = size_of_mask(active[i] | active[j], &net.bit_dims);
                let rsize = size_of_mask((active[i] | active[j]) & others, &net.bit_dims);
                if pick.is_none_or(|(c, r, _, _)| (cost, rsize) < (c, r)) {
                    pick = Some((cost, rsize, i, j));
                }
            }
        }
        let (_, _, i, j) = pick.expect("at least one pair");
        let others: u64 = active
            .iter()
            .enumerate()
            .filter(|&(k, _)| k != i && k != j)
            .fold(net.out_mask, |m, (_, &x)| m | x);
        let merged = (active[i] | active[j]) & others;
        out.push((i, j));
        active.remove(j);
        active.remove(i);
        active.push(merged);
    }
    out
}

const DP_MAX_OPERANDS: usize = 14;

/// Contraction path for the given signature (positions convention above).
pub fn einsum_path(subscripts: &str, shapes: &[&[usize]]) -> Result<Vec<(usize, usize)>, TnError> {
    let (inputs, output) = parse_terms(subscripts, shapes)?;
    let net = build_net(&inputs, &output, shapes)?;
    Ok(if net.masks.len() <= DP_MAX_OPERANDS {
        dp_path(&net)
    } else {
        greedy_path(&net)
    })
}

/// Evaluate a path's total cost under our model (Σ per-step
/// prod-of-union-dims). Exposed for tests and fixtures.
#[doc(hidden)]
pub fn path_cost(
    subscripts: &str,
    shapes: &[&[usize]],
    path: &[(usize, usize)],
) -> Result<u128, TnError> {
    let (inputs, output) = parse_terms(subscripts, shapes)?;
    let net = build_net(&inputs, &output, shapes)?;
    let mut active = net.masks.clone();
    let mut total: u128 = 0;
    for &(i, j) in path {
        if i >= j || j >= active.len() {
            return Err(TnError::Parse(format!("bad path step ({i}, {j})")));
        }
        let others: u64 = active
            .iter()
            .enumerate()
            .filter(|&(k, _)| k != i && k != j)
            .fold(net.out_mask, |m, (_, &x)| m | x);
        total = total.saturating_add(size_of_mask(active[i] | active[j], &net.bit_dims));
        let merged = (active[i] | active[j]) & others;
        active.remove(j);
        active.remove(i);
        active.push(merged);
    }
    Ok(total)
}

// ---------- Path cache ----------

use std::sync::{Mutex, OnceLock};

type PathMap = HashMap<String, Vec<(usize, usize)>>;

static PATH_CACHE: OnceLock<Mutex<PathMap>> = OnceLock::new();

fn cache() -> &'static Mutex<PathMap> {
    PATH_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

#[doc(hidden)]
pub fn einsum_cache_len() -> usize {
    cache().lock().expect("cache lock").len()
}

fn cache_key(subscripts: &str, shapes: &[&[usize]]) -> String {
    let mut key = String::from(subscripts);
    for s in shapes {
        key.push(';');
        for d in *s {
            key.push_str(&d.to_string());
            key.push('x');
        }
    }
    key
}

#[doc(hidden)]
pub fn einsum_cache_contains(subscripts: &str, shapes: &[&[usize]]) -> bool {
    cache()
        .lock()
        .expect("cache lock")
        .contains_key(&cache_key(subscripts, shapes))
}

fn cached_path(subscripts: &str, shapes: &[&[usize]]) -> Result<Vec<(usize, usize)>, TnError> {
    let key = cache_key(subscripts, shapes);
    if let Some(p) = cache().lock().expect("cache lock").get(&key) {
        return Ok(p.clone());
    }
    let p = einsum_path(subscripts, shapes)?;
    cache().lock().expect("cache lock").insert(key, p.clone());
    Ok(p)
}

/// Einsum over our closed scalar set. See module docs for scope limits
/// (no ellipsis, no intra-operand repeats).
pub fn einsum<T: GemmScalar>(
    subscripts: &str,
    operands: &[&Tensor<T>],
) -> Result<Tensor<T>, TnError> {
    let (labels, output) = parse_subscripts(subscripts, operands)?;
    if operands.is_empty() {
        return Err(TnError::Parse("no operands".into()));
    }
    let shapes: Vec<&[usize]> = operands.iter().map(|t| t.shape()).collect();
    let path = cached_path(subscripts, &shapes)?;
    let mut items: Vec<(Tensor<T>, Vec<u8>)> = operands
        .iter()
        .zip(labels)
        .map(|(t, l)| ((*t).clone(), l))
        .collect();

    // Labels needed by operands other than `skip`, plus the output.
    let needed_except = |items: &[(Tensor<T>, Vec<u8>)], skip: &[usize], output: &[u8]| {
        let mut s: HashSet<u8> = output.iter().copied().collect();
        for (i, (_, ls)) in items.iter().enumerate() {
            if !skip.contains(&i) {
                s.extend(ls.iter().copied());
            }
        }
        s
    };

    // Pre-shed labels nobody else needs (e.g. "ij->i" sums j immediately).
    for i in 0..items.len() {
        let needed = needed_except(&items, &[i], &output);
        let (t, l) = items[i].clone();
        items[i] = shed_dead_labels(t, l, &needed)?;
    }

    // Contract along the optimized path (result appended, opt_einsum style).
    for &(i, j) in &path {
        let keep = needed_except(&items, &[i, j], &output);
        let (b, lb) = items.remove(j);
        let (a, la) = items.remove(i);
        let (r, lr) = pair_contract(&a, &la, &b, &lb, &keep)?;
        let (r, lr) = shed_dead_labels(r, lr, &keep)?;
        items.push((r, lr));
    }

    let (t, cur) = items.pop().expect("one item remains");
    if cur == output {
        return Ok(t);
    }
    let perm: Vec<usize> = output
        .iter()
        .map(|l| {
            cur.iter()
                .position(|x| x == l)
                .expect("label accounted for")
        })
        .collect();
    t.permute(&perm).map(|p| p.contiguous())
}

#[cfg(test)]
mod exec_tests {
    use super::*;
    use crate::contract::matmul;
    use crate::tensor::Tensor;
    use proptest::prelude::*;
    use std::collections::HashMap;

    /// Naive reference: loop over every assignment of every label.
    fn naive_einsum(subscripts: &str, ops: &[&Tensor<f64>]) -> Tensor<f64> {
        let (inputs, output) = parse_subscripts(subscripts, ops).unwrap();
        let mut dims: HashMap<u8, usize> = HashMap::new();
        for (labels, op) in inputs.iter().zip(ops) {
            for (l, d) in labels.iter().zip(op.shape()) {
                dims.insert(*l, *d);
            }
        }
        let summed: Vec<u8> = {
            let mut all: Vec<u8> = dims.keys().copied().collect();
            all.sort_unstable();
            all.into_iter().filter(|l| !output.contains(l)).collect()
        };
        let out_shape: Vec<usize> = output.iter().map(|l| dims[l]).collect();
        let mut out = Tensor::<f64>::zeros(&out_shape);
        let n_out: usize = out_shape.iter().product();
        let n_sum: usize = summed.iter().map(|l| dims[l]).product();
        for fo in 0..n_out {
            let mut assign: HashMap<u8, usize> = HashMap::new();
            let mut rem = fo;
            for l in output.iter().rev() {
                assign.insert(*l, rem % dims[l]);
                rem /= dims[l];
            }
            let mut acc = 0.0;
            for fs in 0..n_sum {
                let mut rem = fs;
                for l in summed.iter().rev() {
                    assign.insert(*l, rem % dims[l]);
                    rem /= dims[l];
                }
                let mut term = 1.0;
                for (labels, op) in inputs.iter().zip(ops) {
                    let idx: Vec<usize> = labels.iter().map(|l| assign[l]).collect();
                    term *= op.get(&idx).unwrap();
                }
                acc += term;
            }
            let oidx: Vec<usize> = output.iter().map(|l| assign[l]).collect();
            out.set(&oidx, acc).unwrap();
        }
        out
    }

    fn close(a: &Tensor<f64>, b: &Tensor<f64>) -> bool {
        a.shape() == b.shape() && (a - b).norm() < 1e-10 * (1.0 + b.norm())
    }

    #[test]
    fn einsum_matmul_equivalence() {
        let a = Tensor::<f64>::rand_normal(&[3, 4], 1);
        let b = Tensor::<f64>::rand_normal(&[4, 5], 2);
        let e = einsum("ij,jk->ik", &[&a, &b]).unwrap();
        assert!(close(&e, &matmul(&a, &b).unwrap()));
    }

    #[test]
    fn einsum_batch_matmul() {
        let a = Tensor::<f64>::rand_normal(&[3, 2, 4], 3);
        let b = Tensor::<f64>::rand_normal(&[3, 4, 5], 4);
        let e = einsum("bij,bjk->bik", &[&a, &b]).unwrap();
        assert!(close(&e, &naive_einsum("bij,bjk->bik", &[&a, &b])));
    }

    #[test]
    fn einsum_outer_sum_permuted_chain_hyper() {
        let x = Tensor::<f64>::rand_normal(&[3], 5);
        let y = Tensor::<f64>::rand_normal(&[4], 6);
        assert!(close(
            &einsum("i,j->ij", &[&x, &y]).unwrap(),
            &naive_einsum("i,j->ij", &[&x, &y])
        ));
        let a = Tensor::<f64>::rand_normal(&[2, 3], 7);
        assert!(close(
            &einsum("ij->i", &[&a]).unwrap(),
            &naive_einsum("ij->i", &[&a])
        ));
        let b = Tensor::<f64>::rand_normal(&[3, 4], 8);
        let c = Tensor::<f64>::rand_normal(&[4, 2], 9);
        assert!(close(
            &einsum("ij,jk,kl->il", &[&a, &b, &c]).unwrap(),
            &naive_einsum("ij,jk,kl->il", &[&a, &b, &c])
        ));
        assert!(close(
            &einsum("ij,jk->ki", &[&a, &b]).unwrap(),
            &naive_einsum("ij,jk->ki", &[&a, &b])
        ));
        let p = Tensor::<f64>::rand_normal(&[2, 3], 10);
        let q = Tensor::<f64>::rand_normal(&[2, 4], 11);
        let r = Tensor::<f64>::rand_normal(&[2, 5], 12);
        assert!(close(
            &einsum("ij,ik,il->jkl", &[&p, &q, &r]).unwrap(),
            &naive_einsum("ij,ik,il->jkl", &[&p, &q, &r])
        ));
    }

    #[test]
    fn einsum_implicit_output() {
        let a = Tensor::<f64>::rand_normal(&[2, 3], 13);
        let b = Tensor::<f64>::rand_normal(&[3, 4], 14);
        assert!(close(
            &einsum("ab,bc", &[&a, &b]).unwrap(),
            &einsum("ab,bc->ac", &[&a, &b]).unwrap()
        ));
    }

    #[test]
    fn einsum_errors() {
        let a = Tensor::<f64>::rand_normal(&[2, 3], 15);
        let b = Tensor::<f64>::rand_normal(&[4, 5], 16);
        assert!(einsum("ij,jk->ik", &[&a, &b]).is_err()); // dim mismatch j: 3 vs 4
        assert!(einsum("ii->i", &[&a]).is_err()); // intra-operand repeat
        assert!(einsum("ij->ik", &[&a]).is_err()); // unknown output label
        assert!(einsum("ij,jk->ik", &[&a]).is_err()); // operand count mismatch
        assert!(einsum("ij", &[&b, &a]).is_err()); // operand count mismatch
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(48))]
        #[test]
        fn einsum_matches_naive(seed in 0u64..500) {
            // 3 operands over a pool of 5 labels with fixed dims
            let pool = *b"abcde";
            let dims = [2usize, 3, 2, 3, 2];
            let mut st = seed.wrapping_mul(0x9E3779B97F4A7C15).wrapping_add(1);
            let mut next = move || { st ^= st << 13; st ^= st >> 7; st ^= st << 17; st };
            let mut specs: Vec<Vec<usize>> = Vec::new(); // label-pool indices per operand
            for _ in 0..3 {
                let rank = (next() as usize % 3) + 1;
                let mut used: Vec<usize> = Vec::new();
                while used.len() < rank {
                    let l = next() as usize % pool.len();
                    if !used.contains(&l) { used.push(l); }
                }
                specs.push(used);
            }
            let mut sub_in: Vec<String> = Vec::new();
            let mut tensors: Vec<Tensor<f64>> = Vec::new();
            for (i, spec) in specs.iter().enumerate() {
                sub_in.push(spec.iter().map(|&l| pool[l] as char).collect());
                let shape: Vec<usize> = spec.iter().map(|&l| dims[l]).collect();
                tensors.push(Tensor::<f64>::rand_normal(&shape, seed + i as u64));
            }
            let subscripts = sub_in.join(",");
            let refs: Vec<&Tensor<f64>> = tensors.iter().collect();
            let fast = einsum(&subscripts, &refs).unwrap();
            let slow = naive_einsum(&subscripts, &refs);
            prop_assert!(close(&fast, &slow));
        }
    }
}

#[cfg(test)]
mod path_tests {
    use super::*;
    use crate::tensor::Tensor;

    #[test]
    fn dp_orders_matrix_chain_correctly() {
        // ab,bc,cd->ad with a=2,b=100,c=2,d=100:
        // (ab·bc) costs 2*100*2=400 → (ac)·(cd) costs 2*2*100=400; total 800.
        // (bc·cd) costs 100*2*100=20000 first — must not be chosen.
        let shapes: Vec<Vec<usize>> = vec![vec![2, 100], vec![100, 2], vec![2, 100]];
        let refs: Vec<&[usize]> = shapes.iter().map(|s| s.as_slice()).collect();
        let path = einsum_path("ab,bc,cd->ad", &refs).unwrap();
        assert_eq!(path[0], (0, 1)); // contract ab,bc first
        let cost = path_cost("ab,bc,cd->ad", &refs, &path).unwrap();
        let naive = vec![(0, 1), (0, 1)];
        let cost_naive = path_cost("ab,bc,cd->ad", &refs, &naive).unwrap();
        assert!(cost <= cost_naive);
    }

    #[test]
    fn dp_beats_or_ties_left_to_right_on_random_nets() {
        for seed in 0..20u64 {
            let mut st = seed.wrapping_mul(0x2545F4914F6CDD1D).wrapping_add(11);
            let mut next = move || {
                st ^= st << 13;
                st ^= st >> 7;
                st ^= st << 17;
                st
            };
            let n_ops = 4 + (next() as usize % 4); // 4..=7
            let pool: Vec<u8> = (b'a'..=b'j').collect();
            let dims: Vec<usize> = pool.iter().map(|_| 2 + (next() as usize % 7)).collect();
            let mut terms: Vec<String> = Vec::new();
            let mut shapes: Vec<Vec<usize>> = Vec::new();
            for _ in 0..n_ops {
                let rank = 1 + (next() as usize % 3);
                let mut used = Vec::new();
                while used.len() < rank {
                    let l = next() as usize % pool.len();
                    if !used.contains(&l) {
                        used.push(l);
                    }
                }
                terms.push(used.iter().map(|&l| pool[l] as char).collect());
                shapes.push(used.iter().map(|&l| dims[l]).collect());
            }
            let subscripts = terms.join(",");
            let refs: Vec<&[usize]> = shapes.iter().map(|s| s.as_slice()).collect();
            let path = einsum_path(&subscripts, &refs).unwrap();
            let ltr: Vec<(usize, usize)> = (0..n_ops - 1).map(|_| (0, 1)).collect();
            let c_dp = path_cost(&subscripts, &refs, &path).unwrap();
            let c_ltr = path_cost(&subscripts, &refs, &ltr).unwrap();
            assert!(c_dp <= c_ltr, "seed {seed}: dp {c_dp} > ltr {c_ltr}");
        }
    }

    #[test]
    fn cache_stores_signature_once() {
        // contains-based assertions: immune to concurrent tests sharing the
        // process-wide cache
        let a = Tensor::<f64>::rand_normal(&[2, 3], 71);
        let b = Tensor::<f64>::rand_normal(&[3, 4], 72);
        let c = Tensor::<f64>::rand_normal(&[4, 2], 73);
        let shapes: [&[usize]; 3] = [&[2, 3], &[3, 4], &[4, 2]];
        assert!(!einsum_cache_contains("xy,yz,zw->xw", &shapes));
        einsum("xy,yz,zw->xw", &[&a, &b, &c]).unwrap();
        assert!(einsum_cache_contains("xy,yz,zw->xw", &shapes));
        let len_after = einsum_cache_len();
        einsum("xy,yz,zw->xw", &[&a, &b, &c]).unwrap();
        // re-running the same signature must not evict or duplicate it
        assert!(einsum_cache_contains("xy,yz,zw->xw", &shapes));
        assert!(einsum_cache_len() >= len_after);
    }

    #[test]
    fn optimized_einsum_still_correct() {
        // chain with an optimizer-visible better order; compare against matmul chain
        let a = Tensor::<f64>::rand_normal(&[2, 9], 81);
        let b = Tensor::<f64>::rand_normal(&[9, 2], 82);
        let c = Tensor::<f64>::rand_normal(&[2, 9], 83);
        let d = Tensor::<f64>::rand_normal(&[9, 3], 84);
        let e = einsum("ab,bc,cd,de->ae", &[&a, &b, &c, &d]).unwrap();
        let m = crate::contract::matmul(
            &crate::contract::matmul(&crate::contract::matmul(&a, &b).unwrap(), &c).unwrap(),
            &d,
        )
        .unwrap();
        assert!((&e - &m).norm() < 1e-10);
    }
}
