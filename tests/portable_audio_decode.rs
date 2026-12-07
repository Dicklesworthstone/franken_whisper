//! Run the browser/Apple import decoder against real codecs on the host.
//! Audio is generated during each test; no recordings enter the repository.

mod error {
    pub use franken_whisper::error::{FwError, FwResult};
}

#[path = "../fw-wasm/src/audio_decode.rs"]
mod audio_decode;
