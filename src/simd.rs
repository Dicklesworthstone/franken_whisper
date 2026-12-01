//! Eight independent frames or samples per vector in the audio and engine kernels.
//! Both backends keep the same lane order and use separate multiply and add operations.

#[cfg(feature = "nightly-simd")]
pub(crate) use std::simd::{f32x8 as F32x8, f64x8 as F64x8};
#[cfg(not(feature = "nightly-simd"))]
pub(crate) use wide::{f32x8 as F32x8, f64x8 as F64x8};
