//! Prints a hash of the bits of many results, and the values of some functions. Cargo builds this with the Rust crates and Bazel with the Rattle ones,
//! and `compare.sh` compares what they print.

use num_complex::{Complex32, Complex64};
use tn_core::{GemmScalar, Tensor, TnError, einsum, matmul, tensordot};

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

    /// In [-1, 1), with 53 random bits.
    fn next_f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / 4503599627370496.0 - 1.0
    }
}

trait Element: GemmScalar {
    fn draw(numbers: &mut Numbers) -> Self;
    fn bits(self) -> (u64, u64);
}

impl Element for f64 {
    fn draw(numbers: &mut Numbers) -> f64 {
        numbers.next_f64()
    }
    fn bits(self) -> (u64, u64) {
        (self.to_bits(), 0)
    }
}

impl Element for f32 {
    fn draw(numbers: &mut Numbers) -> f32 {
        numbers.next_f64() as f32
    }
    fn bits(self) -> (u64, u64) {
        (self.to_bits() as u64, 0)
    }
}

impl Element for Complex64 {
    fn draw(numbers: &mut Numbers) -> Complex64 {
        let re = numbers.next_f64();
        Complex64::new(re, numbers.next_f64())
    }
    fn bits(self) -> (u64, u64) {
        (self.re.to_bits(), self.im.to_bits())
    }
}

impl Element for Complex32 {
    fn draw(numbers: &mut Numbers) -> Complex32 {
        let re = numbers.next_f64() as f32;
        Complex32::new(re, numbers.next_f64() as f32)
    }
    fn bits(self) -> (u64, u64) {
        (self.re.to_bits() as u64, self.im.to_bits() as u64)
    }
}

fn tensor<T: Element>(shape: &[usize], seed: u64) -> Tensor<T> {
    let mut numbers = Numbers { state: seed };
    let mut data = Vec::new();
    for _ in 0..shape.iter().product::<usize>() {
        data.push(T::draw(&mut numbers));
    }
    Tensor::from_vec(data, shape).unwrap()
}

fn show<T: Element>(what: &str, result: &Tensor<T>) {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for x in result.iter_logical() {
        let (first, second) = x.bits();
        hash = (hash ^ first).wrapping_mul(0x0000_0100_0000_01b3);
        hash = (hash ^ second).wrapping_mul(0x0000_0100_0000_01b3);
    }
    println!("{} {what} {:?} {hash:016x}", T::NAME, result.shape());
}

fn products<T: Element>() {
    let mut sizes = Vec::new();
    for m in [1, 2, 3, 4, 5, 7, 8, 9] {
        for k in [1, 2, 3, 4, 5, 9] {
            for n in [1, 3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 23, 24, 25] {
                sizes.push((m, k, n));
            }
        }
    }
    sizes.extend_from_slice(&[(0, 3, 3), (3, 0, 3), (3, 3, 0), (1, 1000, 1), (1000, 1, 1000)]);
    sizes.extend_from_slice(&[(63, 255, 12), (64, 256, 1024), (65, 257, 1025), (95, 255, 23), (96, 256, 1020)]);
    sizes.extend_from_slice(&[(97, 257, 1021), (99, 511, 1033), (193, 513, 2051), (2, 600, 2041)]);
    sizes.extend_from_slice(&[(256, 256, 256), (512, 512, 512), (1024, 1024, 1024)]);
    for (m, k, n) in sizes {
        let (a, b) = (tensor::<T>(&[m, k], 1), tensor::<T>(&[k, n], 2));
        show(&format!("matmul {k}"), &matmul(&a, &b).unwrap());
    }
}

fn contractions<T: Element>() {
    let (a, b) = (tensor::<T>(&[5, 6, 7, 3], 3), tensor::<T>(&[7, 4, 5, 6], 4));
    show("tensordot 2,0", &tensordot(&a, &b, &[2], &[0]).unwrap());
    show("tensordot 02,20", &tensordot(&a, &b, &[0, 2], &[2, 0]).unwrap());
    show("tensordot 012,230", &tensordot(&a, &b, &[0, 1, 2], &[2, 3, 0]).unwrap());
    show("tensordot none", &tensordot(&a, &b, &[], &[]).unwrap());

    let (c, d) = (tensor::<T>(&[7, 3, 300], 5), tensor::<T>(&[300, 7], 6));
    for subscripts in ["abcd,cefg,cdh,hi", "abcd,cefg,cdh,hc->eha", "abcd,ceab,cdh,hc->cb", "abcd,caab,cdh,hc->a"] {
        match einsum(subscripts, &[&a, &b, &c, &d]) {
            Ok(result) => show(subscripts, &result),
            Err(error) => println!("{} {subscripts} {error}", T::NAME),
        }
    }
    show("abcd->db", &einsum("abcd->db", &[&a]).unwrap());

    // Results whose length doesn't fit in a `usize`, and one that needs more bytes than there can be.
    let show_refusal = |what: &str, result: Result<Tensor<T>, TnError>| match result {
        Ok(t) => println!("{} {what} {:?}", T::NAME, t.shape()),
        Err(error) => println!("{} {what} {error}", T::NAME),
    };
    for rows in [1usize << 32, 1 << 31] {
        let (tall, wide) = (Tensor::<T>::zeros(&[rows, 0]), Tensor::<T>::zeros(&[0, rows]));
        show_refusal("large matmul", matmul(&tall, &wide));
        show_refusal("large tensordot", tensordot(&tall, &wide, &[1], &[0]));
        show_refusal("large einsum", einsum("ab,bc->ac", &[&tall, &wide]));
    }
    let empty = Tensor::<T>::zeros(&[1 << 32, 1 << 32, 0]);
    show("sum over none", &einsum("abc->", &[&empty]).unwrap());
}

fn elementwise<T: Element>() {
    let (a, b) = (tensor::<T>(&[13, 9, 11], 7), tensor::<T>(&[11, 13, 9], 8));
    let b = b.permute(&[1, 2, 0]).unwrap();
    show("contiguous", &b.contiguous());
    show("+", &(&a + &b));
    show("-", &(&a - &b));
    show("*", &(&a * &b));
    show("/", &a.zip_map(&b, |x, y| x / y).unwrap());
    show("neg", &-&b);
    show("conj", &b.conj());
    show("scale", &b.scale(a.get(&[0, 0, 0]).unwrap()));
    show("sum", &Tensor::scalar(b.sum()));
    show("norm", &Tensor::scalar(T::from_real(b.norm())));
}

/// The two standard libraries round `exp`, `hypot` and the like differently, so this prints values.
fn functions<T: Element>() {
    let a = tensor::<T>(&[10000], 9);
    show_values("abs", &a.map(|x| T::from_real(x.abs())));
    show_values("exp", &a.map(|x| x.exp()));
    show_values("sqrt", &a.map(|x| (x * x).sqrt()));
}

fn show_values<T: Element>(what: &str, result: &Tensor<T>) {
    for x in result.iter_logical() {
        println!("value {} {what} {:?} {:?}", T::NAME, x.real(), x.imag());
    }
}

fn all<T: Element>() {
    products::<T>();
    contractions::<T>();
    elementwise::<T>();
    functions::<T>();
}

fn main() {
    all::<f32>();
    all::<f64>();
    all::<Complex32>();
    all::<Complex64>();
}
