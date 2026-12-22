use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::error::{FwError, FwResult};
use crate::native_engine::decode::LoadedModel;
use crate::native_engine::encoder_state::hex_lower;
use crate::native_engine::ggml::GgmlModel;

const TINY_BYTES: usize = 77_691_713;
const TINY_SHA256: &str = "be07e048e1e599ad46341c8d2a135645097a538221678b7acdd1b1919c6e1b21";

/// Parse exactly the bytes authenticated for this run. Replacing the file
/// during a download or import cannot substitute a different ASR model.
pub(super) fn load(
    path: &Path,
    check: &(dyn Fn() -> FwResult<()> + Sync),
) -> FwResult<LoadedModel> {
    check()?;
    let file = std::fs::File::open(path)?;
    if file.metadata()?.len() != TINY_BYTES as u64 {
        return Err(FwError::InvalidRequest(
            "English translation requires the complete multilingual Whisper tiny package".into(),
        ));
    }
    let bytes = verified_bytes(file, TINY_BYTES, TINY_SHA256, check)?;
    let ggml = GgmlModel::from_bytes(bytes)?;
    LoadedModel::from_ggml_with_checkpoint(ggml, check)
}

fn verified_bytes(
    mut reader: impl Read,
    length: usize,
    expected_hash: &str,
    check: &dyn Fn() -> FwResult<()>,
) -> FwResult<Vec<u8>> {
    check()?;
    let mut bytes = vec![0; length];
    let mut digest = Sha256::new();
    for chunk in bytes.chunks_mut(256 * 1024) {
        check()?;
        reader.read_exact(chunk)?;
        digest.update(&*chunk);
    }
    check()?;
    if reader.read(&mut [0])? != 0 || hex_lower(&digest.finalize()) != expected_hash {
        return Err(FwError::InvalidRequest(
            "Translation model digest or length does not match the pinned multilingual Whisper tiny package".into(),
        ));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn translation_uses_the_catalogued_multilingual_weight_bytes() {
        let manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../models/whisper-tiny-manifest-v1.json"
        )).unwrap();
        assert_eq!(manifest["files"][0]["size"], TINY_BYTES as u64);
        assert_eq!(manifest["files"][0]["sha256"], TINY_SHA256);
    }

    #[test]
    fn authentication_rejects_substituted_truncated_extended_and_cancelled_input() {
        let data = b"abc";
        let hash = hex_lower(&Sha256::digest(data));
        let check = || Ok(());
        assert_eq!(verified_bytes(&data[..], 3, &hash, &check).unwrap(), data);
        for wrong in [&b"abd"[..], &b"ab"[..], &b"abcd"[..]] {
            assert!(verified_bytes(wrong, 3, &hash, &check).is_err());
        }
        let calls = std::cell::Cell::new(0);
        let cancel = || {
            calls.set(calls.get() + 1);
            if calls.get() == 3 { Err(FwError::Cancelled("stopped".into())) } else { Ok(()) }
        };
        let large = vec![0; 256 * 1024 + 1];
        assert!(matches!(
            verified_bytes(&large[..], large.len(), &hash, &cancel), Err(FwError::Cancelled(_))
        ));
    }
}
