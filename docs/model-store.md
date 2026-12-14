# Caller-owned model-store integration

`native_engine::model_store` lets an embedding host run the native CPU decoder
against an immutable model generation admitted by that host. It accepts
`Arc<[u8]>` and an explicit `ModelAdmission`, authenticates the bytes, and loads
the ordinary GGML parser and encoder/decoder weights. It does not use model
resolution, downloads, `NativeWhisperModel`'s global cache or its resident slot.

This is a usable CPU integration boundary for `bd-fos-ucr-18-171` (GitHub #22).
Full FrankenOS qualification remains open; the limitations below are part of
the interface contract.

## Identity and request state

`ModelStoreIdentity` binds the store ID, model ID, sharing authority, generation,
expected SHA-256 and upstream preprocessing revision. The hash is checked on
the same immutable allocation used for every subsequent tensor read. A digest
mismatch, denial, malformed model or cancellation returns an error directly.

`AdmittedModel::transcribe` accepts canonical mono 16 kHz f32 samples. It rejects
non-finite samples, another sample rate or a preprocessing revision that differs
from the admission. The returned `AdmittedTranscript` includes the model
identity, native frontend revision, sample count and SHA-256 of the exact
little-endian f32 sample bits. The model digest also binds its mel filterbank.
The host owns resampling and identifies that recipe with its revision string.

Each transcription has private decoder continuation. Both the transcription
cache and tokenizer's custom-vocabulary cache are bypassed: request audio,
transcripts and vocabulary tries are not retained by the model. Returned
transcripts are owned by the caller. Process-global transcript hooks are also
suppressed, including their effect on parallel-window scheduling; another
embedded consumer's hook cannot receive this request's text. Raw token dumps
and token-attention diagnostics are suppressed as well. Caller-returned
attention taps remain available. The normal non-admitted API keeps its existing
cache, hook and diagnostic behavior.

Cloning an `AdmittedModel` deliberately shares its weights and authority. To
separate authorities or preprocessing revisions, create separate admissions.
There is no ambient identity lookup that could turn a changed authority into
a cache hit.

## Limits and accounting

| Limit or counter | Enforced scope |
| --- | --- |
| `max_source_bytes` | Driver-held immutable sources under this grant, checked before hashing or parsing. |
| `max_resident_bytes` | Loaded immutable buffer capacity, checked **after construction and before publishing a model handle**. |
| `max_workers` | Sum of worker reservations for simultaneous loads/transcriptions on the grant. A competing operation that cannot reserve its workers fails. |
| `max_read_bytes` | Maximum source-read callback slice, including short-read retries. This does not cap a full tensor destination allocation. |
| `resident_memory()` | Encoder/decoder vector capacities, retained fused/quantized copies, mel-filter capacity and immutable tokenizer buffers. |

Resident accounting excludes allocator bookkeeping, hash-table buckets, model
structs, construction intermediates, inference scratch/results, thread stacks
and kernel workspaces. **It is not a hard whole-process or peak-memory budget.**
In particular, a rejected resident admission can have temporarily allocated its
weights during construction. A host requiring a strict construction/inference
memory ceiling still needs additional allocation admission support.

`SourceChargePolicy::PerLoad` charges each load independently.
`SharedAllocation` charges clones of the same source allocation once within a
grant; equal bytes in distinct allocations are charged separately. A weak
allocation owner prevents address reuse until the registration is removed under
the grant lock. Model-handle clones share one resident charge; separately loaded
weight copies are charged separately.

The driver uses CPU-only compute pools and bounds their width even when called
inside a wider native pool. It does not change floating-point kernels or select
new arithmetic defaults. Process-global experimental numeric options remain
outside the identity contract; real-model parity for those routes needs its own
qualification.

## Revocation and completion

Call `admission.revoke()` to withdraw the grant irreversibly. Loading and
transcription check it before and after caller checkpoints, during bounded
reads and before publishing successful results. The generic `HostReader`
preserves typed cancellation and deadline errors through directory parsing and
tensor reads. An external synchronous read callback must itself return promptly;
the adapter cannot forcibly interrupt a blocked callback.

Revocation is a logical event. Existing handles and in-flight operations keep
their charges. Drop every model clone, then use `wait_for_quiescence(timeout)`
as a host-side completion fence. Buffers and driver-held source references are
dropped before their final accounting release. Caller-held original source Arcs
can independently keep an allocation alive; those references belong to the host.
Revoke before waiting when retirement must prevent future admissions.

## Reproducible consumer

The example reads source bytes in the host and passes only the immutable
allocation to the driver. Supply a digest from trusted artifact metadata:

```sh
cargo run --example admitted_model -- \
  /path/to/ggml-tiny.en.bin EXPECTED_64_DIGIT_SHA256 /path/to/mono-16k-pcm16.wav
```

The optional fourth argument is the retained-buffer budget in MiB. The example
prints segments, decoder omissions and retained-buffer counts, then withdraws
admission and verifies release of driver-owned resources.

Focused tests exercise the real parser and native weight construction using the
repository's complete synthetic GGML fixture, with explicit failing controls:

```sh
cargo test --locked --lib native_engine::ggml::tests::bounded_host
cargo test --locked --lib native_engine::model_store::tests
cargo test --locked --lib resident_memory
cargo test --locked --lib resident_bytes
cargo test --locked --lib compiled_vocabulary
```

An explicit real-speech parity gate uses the checked-in eight-second JFK WAV
and the independently pinned `tiny.en` SHA-256 below. It compares ordinary
private CPU decoding with admitted decoding at requested worker widths 1, 2
and 4, repeats a warm decode, and requires real encoder work on every call.
The test fails if explicitly run without its model; it never treats a missing
artifact as a successful comparison.

```sh
# Expected model SHA-256:
# 921e4cf8686fdd993dcd081a5da5b6c365bfde1162e72b08d75ac75289920b1f
FW_MODEL_STORE_TINY_EN=/path/to/ggml-tiny.en.bin \
  cargo test --locked --lib real_tiny_en_admission -- --ignored --test-threads=1
```

Synthetic silence and lifecycle checks establish API behavior, not recognition
accuracy. Remaining qualification includes strict construction/scratch
admission, caller-provided OS mappings, real-model private/shared transcription
parity across worker grants, and separate cold/warm default/int8 measurements.
The versioned reusable encoder-frame/page interface in `bd-fos-ucr-38-avo`
(GitHub #23) is separate work and is not implemented by this driver.
