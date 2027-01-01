//! Prints what symmetric tensors and networks give for many inputs. Cargo builds this with the Rust crates and Bazel with
//! the Rattle ones, and `compare.sh` compares what they print.
//!
//! A line that starts with `same` has to be the same in both. It has the legs, the keys and shapes of the blocks in their
//! order, and a hash of the bits of all elements, or an error. A line `close WHAT VALUE` has a value that the two standard
//! libraries round differently.
//!
//! For a decomposition there is a line `errors WHAT TYPE NAME M N FIRST SECOND THIRD`, relative to the type's unit of
//! rounding, 2^-52 or 2^-23, and a line `values WHAT TYPE NAME M N ..` with its singular values. M and N are the sizes of
//! the matrix that the tensor is. The errors are those of the product, and of the one or two unitary factors.

use num_complex::{Complex32, Complex64};
use std::collections::BTreeMap;
use tn_core::{Tensor, TnError, matmul};
use tn_linalg::{KrylovVector, LinalgScalar, LinearOp, TruncationSpec, lanczos_ground};
use tn_net::{LabeledTensor, NetworkBlueprint, ncon, parse_netfile};
use tn_sym::tensor::valid_block_keys;
use tn_sym::{Flow, SymmetricTensor, Symmetry, TensorIndex, contract, fuse_indices, qr_sym, split_index, svd_sym};
use tn_sym::tensordot_sym;

/// The generator SplitMix64.
struct Numbers {
    state: u64,
}

impl Numbers {
    fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    /// In [-1, 1), with 53 random bits.
    fn next_f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 4503599627370496.0 - 1.0
    }
}

trait Element: LinalgScalar {
    const UNIT: f64;
    /// Without the imaginary part, for a real type.
    fn from_parts_f64(re: f64, im: f64) -> Self;
    fn to_complex(self) -> Complex64;
    fn bits(self) -> (u64, u64);
    /// The two crates have different bounds here.
    fn fuse(t: &SymmetricTensor<Self>, a: usize, b: usize, flow: Flow) -> Result<SymmetricTensor<Self>, TnError>;
    fn split(t: &SymmetricTensor<Self>, axis: usize) -> Result<SymmetricTensor<Self>, TnError>;
}

macro_rules! impl_element {
    ($($T:ty, $Real:ty, |$re:ident, $im:ident| $from:expr, |$x:ident| $to:expr, |$y:ident| $bits:expr;)*) => {$(
        impl Element for $T {
            const UNIT: f64 = <$Real>::EPSILON as f64;
            fn from_parts_f64($re: f64, $im: f64) -> $T {
                $from
            }
            fn to_complex(self) -> Complex64 {
                let $x = self;
                $to
            }
            fn bits(self) -> (u64, u64) {
                let $y = self;
                $bits
            }
            fn fuse(t: &SymmetricTensor<$T>, a: usize, b: usize, flow: Flow) -> Result<SymmetricTensor<$T>, TnError> {
                fuse_indices(t, a, b, "fused", flow)
            }
            fn split(t: &SymmetricTensor<$T>, axis: usize) -> Result<SymmetricTensor<$T>, TnError> {
                split_index(t, axis)
            }
        }
    )*};
}

impl_element! {
    f32, f32, |re, _im| re as f32, |x| Complex64::new(x as f64, 0.0), |x| (x.to_bits() as u64, 0);
    f64, f64, |re, _im| re, |x| Complex64::new(x, 0.0), |x| (x.to_bits(), 0);
    Complex32, f32, |re, im| Complex32::new(re as f32, im as f32), |x| Complex64::new(x.re as f64, x.im as f64),
        |x| (x.re.to_bits() as u64, x.im.to_bits() as u64);
    Complex64, f64, |re, im| Complex64::new(re, im), |x| x, |x| (x.re.to_bits(), x.im.to_bits());
}

fn random_tensor<T: Element>(shape: &[usize], numbers: &mut Numbers) -> Tensor<T> {
    let mut data = Vec::new();
    for _ in 0..shape.iter().product::<usize>() {
        let re = numbers.next_f64();
        data.push(T::from_parts_f64(re, numbers.next_f64()));
    }
    Tensor::from_vec(data, shape).unwrap()
}

// ---- Symmetries and legs

fn symmetries() -> Vec<(&'static str, Symmetry)> {
    let product = |a: Symmetry, b: Symmetry| Symmetry::product(a, b).unwrap();
    vec![
        ("U1", Symmetry::U1),
        ("Z2", Symmetry::Zn(2)),
        ("Z3", Symmetry::Zn(3)),
        ("Z5", Symmetry::Zn(5)),
        ("Z2xU1", product(Symmetry::Zn(2), Symmetry::U1)),
        ("U1xU1", product(Symmetry::U1, Symmetry::U1)),
        ("parity", Symmetry::FermionParity),
        ("fU1", Symmetry::FermionicU1),
        ("parityxU1", product(Symmetry::FermionParity, Symmetry::U1)),
    ]
}

fn show_symmetries() {
    for (name, s) in symmetries() {
        let charges = [-70000i64, -7, -2, -1, 0, 1, 2, 3, 65535, 65537, 131071, -65536, -131073];
        for a in charges {
            println!(
                "same symmetry {name} {a}: {} {} {} {} {} {}",
                s.dual(a),
                s.canonicalize(a),
                s.parity(a),
                s.twist_phase(a),
                s.flow_charge(Flow::Out, a),
                s.net_charge(&[(a, Flow::Out)]),
            );
            for b in charges {
                let legs = [(a, Flow::In), (b, Flow::Out)];
                let net = (s.net_charge(&legs), s.is_conserved(&legs, None), s.is_conserved(&legs, Some(1)));
                println!("same symmetry {name} {a} {b}: {} {} {net:?}", s.fuse(a, b), s.exchange_sign(a, b));
            }
        }
        println!("same symmetry {name}: {} {:?} {:?} {s:?}", s.identity(), s.n_values(), s.braiding_style());
    }
}

/// `count` states with charges of a few sectors, in no order.
fn random_leg(s: &Symmetry, count: usize, flow: Flow, label: &str, numbers: &mut Numbers) -> TensorIndex {
    let mut charges = Vec::new();
    for _ in 0..count {
        let (first, second) = (numbers.below(4) as i64 - 1, numbers.below(3) as i64 - 1);
        let q = if let Symmetry::Product(..) = s { Symmetry::product_encode(first, second) } else { first };
        charges.push(q);
    }
    TensorIndex::from_charges(s.clone(), &charges, flow, label).unwrap()
}

fn random_flow(numbers: &mut Numbers) -> Flow {
    if numbers.below(2) == 0 { Flow::In } else { Flow::Out }
}

/// Legs `l0`, `l1` and so on.
fn random_legs(s: &Symmetry, dims: &[usize], numbers: &mut Numbers) -> Vec<TensorIndex> {
    let mut legs = Vec::new();
    for i in 0..dims.len() {
        let flow = random_flow(numbers);
        legs.push(random_leg(s, dims[i], flow, &format!("l{i}"), numbers));
    }
    legs
}

fn leg_text(leg: &TensorIndex) -> String {
    let parents = match leg.fuse_info() {
        Some(info) => format!("{:?} of {}", info.fused_flow, info.parents.len()),
        None => "none".to_string(),
    };
    format!("{} {:?} {:?} {:?} {:?} {parents}", leg.label(), leg.flow(), leg.sectors(), leg.multiplicities(), leg.charges())
}

fn show_legs(name: &str, s: &Symmetry, numbers: &mut Numbers) {
    let mut legs = random_legs(s, &[0, 1, 4, 9, 30], numbers);
    let table = TensorIndex::new(s.clone(), vec![3, -1, 1, 0, 3], vec![1, 2, 0, 3, 2], Flow::Out, "table").unwrap();
    legs.push(table.dual());
    legs.push(table);
    legs.push(legs[3].dual());
    legs.push(legs[3].flip_flow().relabel("flipped"));
    for leg in &legs {
        println!("same leg {name}: {} {} {}", leg_text(leg), leg.dim(), leg.n_sectors());
        for q in -2..4 {
            println!("same leg {name} {q}: {} {} {:?}", leg.multiplicity(q), leg.has_sector(q), leg.sector_offset(q));
        }
        for other in &legs {
            let relations = (leg == other, leg.is_dual_of(other), leg.compatible_with(other));
            println!("same legs {name}: {relations:?}");
        }
    }
    println!("same leg {name}: {:?}", TensorIndex::new(s.clone(), vec![1], vec![], Flow::In, "x").is_err());
}

// ---- Tensors

fn hash<T: Element>(hash: u64, block: &Tensor<T>) -> u64 {
    let mut hash = hash;
    for x in block.iter_logical() {
        let (first, second) = x.bits();
        hash = (hash ^ first).wrapping_mul(0x0000_0100_0000_01b3);
        hash = (hash ^ second).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

const EMPTY: u64 = 0xcbf2_9ce4_8422_2325;

fn show_dense<T: Element>(what: &str, result: Result<Tensor<T>, TnError>) {
    match result {
        Ok(t) => println!("same {} {what}: {:?} {:016x}", T::NAME, t.shape(), hash(EMPTY, &t)),
        Err(why) => println!("same {} {what}: {why}", T::NAME),
    }
}

fn show<T: Element>(what: &str, result: &Result<SymmetricTensor<T>, TnError>) {
    let t = match result {
        Ok(t) => t,
        Err(why) => {
            println!("same {} {what}: {why}", T::NAME);
            return;
        }
    };
    for leg in t.indices() {
        println!("same {} {what} leg: {}", T::NAME, leg_text(leg));
    }
    let mut bits = EMPTY;
    for (key, block) in t.blocks() {
        println!("same {} {what} block: {key:?} {:?}", T::NAME, block.shape());
        bits = hash(bits, block);
    }
    println!("same {} {what}: {} blocks {bits:016x}", T::NAME, t.n_blocks());
    show_dense(what, Ok(t.todense()));
}

/// Random numbers in every valid block, but for each `skip`th one.
fn random_blocks<T: Element>(legs: Vec<TensorIndex>, skip: usize, numbers: &mut Numbers) -> SymmetricTensor<T> {
    let mut blocks = BTreeMap::new();
    let mut i = 0;
    for key in valid_block_keys(&legs, None) {
        let shape: Vec<usize> = (0..key.len()).map(|j| legs[j].multiplicity(key[j]) as usize).collect();
        i += 1;
        if i % skip != 0 && !shape.contains(&0) {
            blocks.insert(key, random_tensor(&shape, numbers));
        }
    }
    SymmetricTensor::new(blocks, legs).unwrap()
}

/// All but the last can be fused or contracted.
const DIMS: [&[usize]; 9] =
    [&[], &[5], &[4, 6], &[1, 7], &[3, 4, 5], &[6, 2, 9], &[3, 2, 4, 5], &[2, 3, 2, 3, 2], &[40, 3, 30]];

fn show_operations<T: Element>(name: &str, s: &Symmetry, numbers: &mut Numbers) {
    for dims in DIMS {
        let name = format!("{name} {dims:?}");
        let legs = random_legs(s, dims, numbers);
        println!("same {} {name} keys: {:?}", T::NAME, valid_block_keys(&legs, Some(1)));
        let t: SymmetricTensor<T> = random_blocks(legs.clone(), 1000, numbers);
        show(&format!("{name} new"), &Ok(t.clone()));
        show(&format!("{name} zeros"), &SymmetricTensor::<T>::zeros(legs.clone()));
        show(&format!("{name} from_dense"), &SymmetricTensor::from_dense(&t.todense(), legs.clone(), 1e-10));
        let full: Tensor<T> = random_tensor(&t.dense_shape(), numbers);
        show(&format!("{name} from_dense, all"), &SymmetricTensor::from_dense(&full, legs.clone(), f64::INFINITY));
        show(&format!("{name} from_dense, bad"), &SymmetricTensor::from_dense(&full, legs.clone(), 1e-10));

        let holes: SymmetricTensor<T> = random_blocks(legs.clone(), 3, numbers);
        show(&format!("{name} conj"), &Ok(t.conj()));
        show(&format!("{name} bar"), &Ok(t.bar()));
        show(&format!("{name} dagger"), &t.dagger());
        show(&format!("{name} add"), &t.add(&holes));
        show(&format!("{name} sub"), &holes.sub(&t));
        show(&format!("{name} scale"), &Ok(t.scale(T::from_parts_f64(0.3, -1.7))));
        show(&format!("{name} axpy"), &Ok(holes.axpy(T::from_parts_f64(0.3, -1.7), &t)));
        show_dense(&format!("{name} dot"), Ok(Tensor::scalar(KrylovVector::dot(&holes, &t))));
        // Without blocks, the Rust crate's norm is -0.
        println!("same {} {name} norm: {:016x}", T::NAME, (SymmetricTensor::norm(&t) + 0.0).to_bits());
        println!("close {}~{}~max_abs {:e}", T::NAME, name.replace(' ', ""), t.max_abs());

        let rank = dims.len();
        let reversed: Vec<usize> = (0..rank).rev().collect();
        let rotated: Vec<usize> = (0..rank).map(|i| (i + 1) % rank).collect();
        show(&format!("{name} reversed"), &t.transpose(&reversed));
        show(&format!("{name} rotated"), &t.transpose(&rotated));
        show(&format!("{name} bad axes"), &t.transpose(&[rank]));
        for a in 0..=rank {
            for b in 0..=rank {
                for flow in [Flow::In, Flow::Out] {
                    let name = format!("{name} fuse {a} {b} {flow:?}");
                    let fused = T::fuse(&holes, a, b, flow);
                    show(&name, &fused);
                    if let Ok(fused) = fused {
                        for axis in 0..rank {
                            show(&format!("{name} split {axis}"), &T::split(&fused, axis));
                        }
                        show(&format!("{name} bar split"), &T::split(&fused.bar(), a.min(b)));
                    }
                }
            }
        }
    }
}

/// Every way to contract the first legs of one tensor with the last of another, and orders of the result.
fn show_contractions<T: Element>(name: &str, s: &Symmetry, numbers: &mut Numbers) {
    for dims in &DIMS[..8] {
        for shared in 0..=dims.len() {
            let name = format!("{name} {dims:?} over {shared}");
            let a: SymmetricTensor<T> = random_blocks(random_legs(s, dims, numbers), 5, numbers);
            let mut legs = vec![random_leg(s, 4, random_flow(numbers), "x", numbers)];
            for i in (0..shared).rev() {
                legs.push(a.indices()[i].flip_flow());
            }
            legs.push(random_leg(s, 3, random_flow(numbers), "y", numbers));
            let b: SymmetricTensor<T> = random_blocks(legs, 7, numbers);
            let result = contract(&a, &b, None);
            show(&format!("contract {name}"), &result);
            show(&format!("contract back {name}"), &contract(&b, &a, None));
            if let Ok(t) = &result {
                let labels: Vec<&str> = t.indices().iter().rev().map(|i| i.label()).collect();
                show(&format!("contract reversed {name}"), &contract(&a, &b, Some(&labels)));
                show(&format!("contract some {name}"), &contract(&a, &b, Some(&labels[1..])));
            }
            show(&format!("contract unknown {name}"), &contract(&a, &b, Some(&["x", "nowhere"])));
            let axes: Vec<usize> = (0..shared).collect();
            let others: Vec<usize> = (0..shared).map(|i| shared - i).collect();
            show(&format!("tensordot {name}"), &tensordot_sym(&a, &b, &axes, &others));
            let axes: Vec<usize> = (0..shared).rev().collect();
            let others: Vec<usize> = (0..shared).map(|i| i + 1).collect();
            show(&format!("tensordot reversed {name}"), &tensordot_sym(&a, &b, &axes, &others));
            show(&format!("tensordot uneven {name}"), &tensordot_sym(&a, &b, &axes, &[]));
        }
    }
}

/// Inputs that both refuse, with the same words.
fn show_refusals<T: Element>(name: &str, s: &Symmetry, numbers: &mut Numbers) {
    let a = random_leg(s, 6, Flow::In, "a", numbers);
    let b = random_leg(s, 5, Flow::Out, "b", numbers);
    let t: SymmetricTensor<T> = random_blocks(vec![a.clone(), b.clone()], 1000, numbers);
    let mut with = |what: &str, other: Vec<TensorIndex>| {
        let other: SymmetricTensor<T> = random_blocks(other, 1000, numbers);
        show(&format!("refuses {name} {what}"), &contract(&t, &other, None));
        show(&format!("refuses {name} {what}, tensordot"), &tensordot_sym(&t, &other, &[1], &[0]));
        show(&format!("refuses {name} {what}, add"), &t.add(&other));
    };
    with("equal flow", vec![b.clone(), a.relabel("c")]);
    with("dual", vec![b.dual(), a.relabel("c")]);
    let mut sorted = b.charges();
    sorted.sort();
    with("sorted", vec![TensorIndex::from_charges(s.clone(), &sorted, Flow::In, "b").unwrap(), a.relabel("c")]);
    let group = Symmetry::Zn(7);
    with("group", vec![TensorIndex::from_charges(group.clone(), &[0, 1, 2, 3, 4], Flow::In, "b").unwrap()]);
    with("twice", vec![b.flip_flow(), a.relabel("c"), a.relabel("c")]);

    let q = a.sectors()[0];
    let shape = [a.multiplicity(q) as usize, 1];
    let one = |what: &str, key: Vec<i64>, shape: &[usize]| {
        let mut blocks: BTreeMap<Vec<i64>, Tensor<T>> = BTreeMap::new();
        blocks.insert(key, Tensor::zeros(shape));
        show(&format!("refuses {name} {what}"), &SymmetricTensor::new(blocks, vec![a.clone(), b.clone()]));
    };
    one("a short key", vec![q], &shape);
    one("a wrong charge", vec![q, s.fuse(q, Symmetry::product_encode(1, 0))], &shape);
    one("a wrong shape", vec![q, q], &[17, 4]);
    let mut blocks: BTreeMap<Vec<i64>, Tensor<T>> = BTreeMap::new();
    for more in [0, 30, 60] {
        blocks.insert(vec![q, q + more], Tensor::zeros(&shape));
    }
    show(&format!("refuses {name} many"), &SymmetricTensor::new(blocks, vec![a.clone(), b.clone()]));
    let zeros = Tensor::<T>::zeros(&[5, 5]);
    show(&format!("refuses {name} a shape"), &SymmetricTensor::from_dense(&zeros, vec![a.clone(), b.clone()], 0.0));

    // A charge that no leg has, with a block that has no elements.
    let far = s.fuse(1_000_000, q);
    if a.multiplicity(far) == 0 {
        one("an absent charge", vec![far, far], &[0, 0]);
    }
    let mixed = TensorIndex::from_charges(group, &[0, 1], Flow::Out, "g").unwrap();
    show(&format!("refuses {name} two groups"), &SymmetricTensor::<T>::new(BTreeMap::new(), vec![a.clone(), mixed]));
    let mut dense = t.todense();
    dense.set(&[1, 2], T::from_parts_f64(f64::NAN, 0.0)).unwrap();
    show(&format!("refuses {name} NaN"), &SymmetricTensor::from_dense(&dense, vec![a.clone(), b.clone()], 1e-9));
    let axes: [(&[usize], &[usize]); 4] = [(&[0, 1], &[0]), (&[2], &[0]), (&[1], &[5]), (&[1, 1], &[0, 0])];
    // From numbers of its own, so that what follows doesn't depend on it.
    let dual: SymmetricTensor<T> = random_blocks(vec![b.flip_flow(), a.flip_flow()], 1000, &mut Numbers { state: 3 });
    for (left, right) in axes {
        show(&format!("refuses {name} axes {left:?} {right:?}"), &tensordot_sym(&t, &dual, left, right));
    }
    let empty = SymmetricTensor::<T>::new(BTreeMap::new(), vec![a.clone(), b.clone()]).unwrap();
    for axes in [vec![0usize], vec![0, 0], vec![1, 2]] {
        show(&format!("refuses {name} transpose {axes:?}"), &t.transpose(&axes));
        show(&format!("refuses {name} transpose {axes:?}, no blocks"), &empty.transpose(&axes));
    }
    let mut blocks: BTreeMap<Vec<i64>, Tensor<T>> = BTreeMap::new();
    blocks.insert(vec![0], Tensor::zeros(&[]));
    show(&format!("refuses {name} a key of rank 0"), &SymmetricTensor::new(blocks, vec![]));
    let point = SymmetricTensor::<T>::new(BTreeMap::new(), vec![]).unwrap();
    println!("same refuses {name} rank 0: {:?}", svd_sym(&point, &[], &[], "k", &TruncationSpec::default()).err());
    println!("same refuses {name} rank 0: {:?}", qr_sym(&point, &[], &[], "k").err());

    let spec = TruncationSpec::default();
    let lists: [(&[&str], &[&str]); 5] =
        [(&["a"], &[]), (&["a", "a"], &["b"]), (&["a"], &["b", "c"]), (&["b"], &["b", "a"]), (&["d", "a"], &["b"])];
    for (left, right) in lists {
        println!("same refuses {name} {left:?} {right:?}: {:?}", svd_sym(&t, left, right, "k", &spec).err());
        println!("same refuses {name} {left:?} {right:?}: {:?}", qr_sym(&t, left, right, "k").err());
    }
}

// ---- Decompositions

/// The tensor's elements in double precision, as a matrix whose rows are the first `rows` legs.
fn matrix<T: Element>(t: &SymmetricTensor<T>, rows: usize) -> Tensor<Complex64> {
    let shape = t.dense_shape();
    let (m, n): (usize, usize) = (shape[..rows].iter().product(), shape[rows..].iter().product());
    Tensor::from_vec(t.todense().iter_logical().map(|x| x.to_complex()).collect(), &[m, n]).unwrap()
}

/// The largest number in `rows rowsᴴ - 1`.
fn deviation(rows: &Tensor<Complex64>) -> f64 {
    let gram = matmul(rows, &rows.conj().t()).unwrap();
    let r = gram.shape()[0];
    let mut worst = 0.0f64;
    let mut at = 0;
    for value in gram.iter_logical() {
        let want = if at % (r + 1) == 0 { 1.0 } else { 0.0 };
        worst = worst.max((value - Complex64::new(want, 0.0)).norm());
        at += 1;
    }
    worst
}

/// The relative error of `u · diag(s) · vh`, or of `u · vh` with no values.
fn error(a: &Tensor<Complex64>, u: &Tensor<Complex64>, s: Option<&[f64]>, vh: &Tensor<Complex64>) -> f64 {
    let mut us: Vec<Complex64> = u.iter_logical().collect();
    if let Some(s) = s {
        for i in 0..us.len() {
            us[i] = us[i] * Complex64::new(s[i % s.len()], 0.0);
        }
    }
    let us = Tensor::from_vec(us, u.shape()).unwrap();
    let (rest, size) = ((&matmul(&us, vh).unwrap() - a).norm(), a.norm());
    if size > 0.0 { rest / size } else { rest }
}

fn show_structure<T: Element>(what: &str, t: &SymmetricTensor<T>) {
    for leg in t.indices() {
        println!("same {what} leg: {}", leg_text(leg));
    }
    for (key, block) in t.blocks() {
        println!("same {what} block: {key:?} {:?}", block.shape());
    }
}

fn show_values(what: &str, s: &[f64]) {
    let list: Vec<String> = s.iter().map(|x| format!("{x:e}")).collect();
    println!("values {what} {}", list.join(" "));
}

/// Decomposes the tensor between its first `rows` legs and the others, after `t` was permuted so that they are the first.
fn show_decompositions<T: Element>(name: &str, t: &SymmetricTensor<T>, order: &[usize], rows: usize) {
    let permuted = t.transpose(order).unwrap();
    let labels: Vec<&str> = permuted.indices().iter().map(|i| i.label()).collect();
    let (left, right) = (&labels[..rows], &labels[rows..]);
    let whole = matrix(&permuted, rows);
    let what = format!("{} {}~{order:?}~{rows} {} {}", T::NAME, name, whole.shape()[0], whole.shape()[1]).replace(", ", ",");

    let limits = [(None, None), (Some(7), None), (None, Some(0.3)), (Some(1), Some(0.1))];
    for (most, error_allowed) in limits {
        for normalize in [false, true] {
            let spec = TruncationSpec { max_singular_values: most, max_truncation_err: error_allowed, normalize };
            let found = svd_sym(t, left, right, "bond", &spec).unwrap();
            let is_all = most.is_none() && error_allowed.is_none();
            let what = format!("svd {what}");
            println!("same {what} {spec:?} {} of {}", found.s.len(), found.s_full.len());
            show_structure(&what, &found.u);
            show_structure(&what, &found.vh);
            show_values(&what, &found.s);
            show_values(&what, &found.s_full);
            show_values(&what, &[1.0, found.truncation_err]);
            if !normalize {
                let (u, vh) = (matrix(&found.u, rows), matrix(&found.vh, 1));
                // What a truncation leaves out isn't an error.
                let rest = error(&whole, &u, Some(&found.s), &vh);
                let rest = if is_all { rest } else { (rest - found.truncation_err).abs() };
                let (u_error, v_error) = (deviation(&u.conj().t()), deviation(&vh));
                println!("errors {what} {:.2} {:.2} {:.2}", rest / T::UNIT, u_error / T::UNIT, v_error / T::UNIT);
            }
        }
    }

    let found = qr_sym(t, left, right, "bond").unwrap();
    let what = format!("qr {what}");
    show_structure(&what, &found.q);
    show_structure(&what, &found.r);
    let (q, r) = (matrix(&found.q, rows), matrix(&found.r, 1));
    println!("errors {what} {:.2} {:.2} 0", error(&whole, &q, None, &r) / T::UNIT, deviation(&q.conj().t()) / T::UNIT);
    let is_upper = found.r.blocks().all(|(_, block)| {
        // Only a sector with a single block on the right is upper trapezoidal by itself.
        let columns: usize = block.shape()[1..].iter().product();
        let is_alone = found.r.blocks().filter(|(key, _)| key[0] == found.r.indices()[0].sectors()[0]).count() == 1;
        let flat = block.reshape(&[block.shape()[0], columns]).unwrap();
        !is_alone || (0..flat.shape()[0]).all(|i| (0..i.min(columns)).all(|j| flat.get(&[i, j]) == Some(T::zero())))
    });
    println!("same {what} upper: {}", is_upper || found.r.indices()[0].n_sectors() > 1);
}

fn decompositions<T: Element>(name: &str, s: &Symmetry, numbers: &mut Numbers) {
    let cases: [(&[usize], &[usize], usize); 9] = [
        (&[6, 9], &[0, 1], 1),
        (&[40, 3, 30], &[0, 1, 2], 2),
        (&[40, 3, 30], &[2, 1, 0], 1),
        (&[40, 3, 30], &[2, 0, 1], 1),
        (&[5, 4, 6, 3], &[0, 1, 2, 3], 2),
        (&[5, 4, 6, 3], &[3, 1, 0, 2], 2),
        (&[5, 4, 6, 3], &[2, 0, 3, 1], 3),
        (&[100, 90], &[0, 1], 1),
        (&[24, 2, 2, 24], &[0, 1, 2, 3], 2),
    ];
    for (dims, order, rows) in cases {
        for skip in [1000, 3] {
            // Two legs that go in and the rest that go out have the most blocks.
            let mut legs = Vec::new();
            for i in 0..dims.len() {
                let flow = if 2 * i < dims.len() { Flow::In } else { Flow::Out };
                legs.push(random_leg(s, dims[i], flow, &format!("l{i}"), numbers));
            }
            let t: SymmetricTensor<T> = random_blocks(legs, skip, numbers);
            show_decompositions(&format!("{name}~{dims:?}~{skip}"), &t, order, rows);
        }
    }
}

/// The product with a symmetric matrix, on vectors with one leg.
struct Matrix {
    m: SymmetricTensor<f64>,
}

impl LinearOp<f64> for Matrix {
    type V = SymmetricTensor<f64>;
    fn matvec(&self, v: &SymmetricTensor<f64>) -> SymmetricTensor<f64> {
        contract(&self.m, v, None).unwrap().relabeled(&["column", "other"]).unwrap()
    }
}

/// The lowest eigenvalue of a symmetric matrix. The vectors have a second leg, so that they have every sector.
fn show_lanczos(name: &str, s: &Symmetry, numbers: &mut Numbers) {
    let row = random_leg(s, 24, Flow::In, "row", numbers);
    let column = row.flip_flow().relabel("column");
    let half: SymmetricTensor<f64> = random_blocks(vec![row.clone(), column.clone()], 1000, numbers);
    let whole = half.todense();
    let m = SymmetricTensor::from_dense(&(&whole + &whole.t().contiguous()), vec![row, column.clone()], 1e-12).unwrap();
    let start = random_blocks(vec![column.flip_flow(), column.relabel("other")], 1000, numbers);
    let found = lanczos_ground(&Matrix { m }, &start, 60, 1e-13).unwrap();
    show_values(&format!("lanczos f64 {name} 24 24"), &[found.eigenvalue]);
}

// ---- Networks

fn show_networks<T: Element>(numbers: &mut Numbers) {
    let left: Tensor<T> = random_tensor(&[6, 5, 6], numbers);
    let site: Tensor<T> = random_tensor(&[6, 2, 7], numbers);
    let middle: Tensor<T> = random_tensor(&[5, 2, 2, 4], numbers);
    let right: Tensor<T> = random_tensor(&[7, 4, 7], numbers);
    let end: Tensor<T> = random_tensor(&[7, 6], numbers);

    let all = [&left, &site, &middle, &site, &right];
    let run =|what: &str, tensors: &[&Tensor<T>], connects: &[&[i64]]| {
        show_dense(&format!("ncon {what}"), ncon(tensors, connects));
    };
    run("environment", &all[..4], &[&[1, 2, 3], &[1, 4, -1], &[2, 4, 5, -2], &[3, 5, -3]]);
    run("energy", &all, &[&[1, 2, 3], &[1, 4, 6], &[2, 4, 5, 7], &[3, 5, 8], &[6, 7, 8]]);
    run("open", &all[..3], &[&[-7, -2, 3], &[3, -5, -1], &[-3, -4, -6, -8]]);
    run("one", &[&left], &[&[-3, -1, -2]]);
    run("a sum", &[&site, &site], &[&[1, 2, -1], &[1, 2, -2]]);
    run("no tensors", &[], &[]);
    run("too few lists", &[&left], &[]);
    run("a short list", &[&left], &[&[1, 2]]);
    run("zero", &[&left], &[&[-1, 0, -2]]);
    run("a trace", &[&left], &[&[1, -1, 1]]);
    run("a bond on one tensor", &[&left], &[&[-1, 9, -2]]);
    run("a bond on three", &[&left, &left, &left], &[&[1, -1, -2], &[1, -3, -4], &[1, -5, -6]]);
    run("an open leg twice", &[&left, &left], &[&[-1, -2, -3], &[-3, -4, -5]]);
    run("a gap", &[&left], &[&[-1, -2, -4]]);
    run("other dimensions", &[&left, &right], &[&[1, -1, -2], &[1, -3, -4]]);

    let l = LabeledTensor::new(left.clone(), &["up", "w", "down"]).unwrap();
    let a = LabeledTensor::new(site.clone(), &["up", "s", "next"]).unwrap();
    let e = LabeledTensor::new(end.clone(), &["next", "down"]).unwrap();
    let join =|what: &str, ops: &[&LabeledTensor<T>], output: Option<&[&str]>| match tn_net::contract(ops, output) {
        Ok(t) => show_dense(&format!("labels {what} {:?}", t.labels()), Ok(t.tensor().clone())),
        Err(why) => println!("same {} labels {what}: {why}", T::NAME),
    };
    join("three", &[&l, &a, &e], None);
    join("turned", &[&e, &l, &a], Some(&["s", "w"]));
    join("kept", &[&l, &a], Some(&["next", "up", "s"]));
    join("one", &[&l], None);
    join("none", &[], None);
    join("unknown", &[&l, &a], Some(&["up", "nowhere"]));
    join("repeated", &[&l, &a], Some(&["s", "s"]));
    println!("same relabel: {:?}", l.relabel(&[("w", "v"), ("up", "x")]).unwrap().labels());
    println!("same relabel: {:?}", l.relabel(&[("nowhere", "x")]).err());
    println!("same relabel: {:?}", l.relabel(&[("up", "w")]).err());
    println!("same relabel: {:?}", l.relabel(&[("up", "w"), ("w", "up")]).unwrap().labels());
    println!("same relabel: {:?}", l.relabel(&[("up", "w"), ("w", "down"), ("down", "x")]).unwrap().labels());
    println!("same relabel: {:?}", l.relabel(&[("up", "x"), ("x", "y")]).err());
    println!("same relabel: {:?}", l.relabel(&[("up", "x"), ("up", "y")]).err());
    println!("same new: {:?}", LabeledTensor::new(end.clone(), &["x"]).err());
    println!("same new: {:?}", LabeledTensor::new(end.clone(), &["x", "x"]).err());

    for tout in ["", "TOUT: s; w", "TOUT: w, s\nORDER: ((L, A), E)", "TOUT:"] {
        let mut net: NetworkBlueprint<T> =
            NetworkBlueprint::new(&format!("L: up, w, down\nA: up , s,next\n\n # E\nE: next, down\n{tout}")).unwrap();
        println!("same net {:?} {:?}", net.tensor_names(), net.launch().err());
        println!("same net {:?} {:?}", net.put_tensor("L", end.clone()), net.put_tensor("X", end.clone()));
        net.put_tensor("L", left.clone()).unwrap();
        net.put_tensor("A", site.clone()).unwrap();
        net.put_tensor("E", end.clone()).unwrap();
        let out = net.launch().unwrap();
        show_dense(&format!("net {tout:?} {:?}", out.labels()), Ok(out.tensor().clone()));
    }
}

fn show_netfiles() {
    let sources = [
        "",
        "# only this",
        "A: i, j\nB: j, k",
        "  A :i,,j,\r\n\tB: j;k \n",
        "A: i\nTOUT: i;i",
        "A: a:b\nTOUT: a:b",
        "A i",
        ": i",
        "A: i\nA: j",
        "A: i\nTOUT: i\nTOUT: i",
        "A: i\nORDER: A\nORDER: A",
        "A: i\nTOUT: j",
        "A: i\nB: i\nC: i",
        "A: i\nORDER: ((A), B)",
        "A: i\nORDER:",
        "A: i\nORDER: ( A ,, A )",
        "TOUT: i\nORDER: A\nA: i",
        "Ü: α, β\nTOUT: β",
    ];
    for source in sources {
        match parse_netfile(source) {
            Ok(spec) => println!("same netfile {source:?}: {:?} {:?} {:?}", spec.tensors, spec.tout, spec.order),
            Err(why) => println!("same netfile {source:?}: {why}"),
        }
    }
}

fn all<T: Element>() {
    let mut numbers = Numbers { state: 1 };
    for (name, s) in symmetries() {
        show_operations::<T>(name, &s, &mut numbers);
        show_contractions::<T>(name, &s, &mut numbers);
        show_refusals::<T>(name, &s, &mut numbers);
        if !s.is_fermionic() {
            decompositions::<T>(name, &s, &mut numbers);
        }
    }
    show_networks::<T>(&mut numbers);
}

fn main() {
    show_symmetries();
    let mut numbers = Numbers { state: 2 };
    for (name, s) in symmetries() {
        show_legs(name, &s, &mut numbers);
        if !s.is_fermionic() {
            show_lanczos(name, &s, &mut numbers);
        }
    }
    show_netfiles();
    all::<f32>();
    all::<f64>();
    all::<Complex32>();
    all::<Complex64>();
}
