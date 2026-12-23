//! Marks the mounted franken_whisper sources as compiled into an embedding, so
//! the few tests of theirs that need franken_whisper's own modules are left out
//! here; they still run in franken_whisper (bd-jg7s).

fn main() {
    println!("cargo::rustc-check-cfg=cfg(fw_embedding)");
    println!("cargo::rustc-cfg=fw_embedding");
    println!("cargo::rerun-if-changed=build.rs");
}
