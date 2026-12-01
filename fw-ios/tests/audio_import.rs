//! Exercise the Apple importer's shared packet loop on the host.
use fw_ios::error;
#[allow(dead_code)]
#[path = "../../fw-wasm/src/audio_decode.rs"]
mod audio_decode;

#[test]
fn cancel_in_the_middle_of_import_returns_no_partial_audio() {
    let wav = include_bytes!("../../tests/fixtures/native/jfk2_tiled.bin");
    let mut checkpoints = 0;
    let err = audio_decode::decode_to_16k_mono_with_checkpoint(wav.to_vec(), "wav", || {
        checkpoints += 1;
        if checkpoints == 5 {
            Err(error::FwError::Cancelled("import cancelled".into()))
        } else {
            Ok(())
        }
    })
    .unwrap_err();
    assert!(matches!(err, error::FwError::Cancelled(reason) if reason == "import cancelled"));
    assert_eq!(checkpoints, 5);
    let pcm = audio_decode::decode_to_16k_mono(wav.to_vec(), "wav").unwrap();
    assert_eq!(pcm.len(), 22 * 16_000);
}
