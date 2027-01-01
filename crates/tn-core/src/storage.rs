//! Device-tagged element buffer. CPU-only until the CUDA milestone (M20).

#[derive(Debug, Clone, PartialEq)]
pub enum Buffer<T> {
    Cpu(Vec<T>),
}

impl<T: Clone> Buffer<T> {
    pub fn as_slice(&self) -> &[T] {
        match self {
            Buffer::Cpu(v) => v,
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Buffer::Cpu(v) => v,
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Buffer::Cpu(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
