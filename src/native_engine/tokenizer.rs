//! Whisper token decoding and special-token map (pure Rust).
//!
//! This is a faithful port of whisper.cpp's vocabulary handling. The most
//! safety-critical part is the *derivation of the special-token ids* from the
//! vocabulary size: whisper.cpp hard-codes a set of base ids for the
//! English-only layout and then shifts them by a vocab-size-dependent delta for
//! multilingual models. We replicate that arithmetic exactly rather than
//! guessing ids, so the map agrees bit-for-bit with whisper.cpp for every model
//! family (see [`Tokenizer::from_vocab`] for the cited line numbers).
//!
//! ## Decoding
//!
//! Whisper tokens are raw byte strings (GPT-2 byte-level BPE pieces). A single
//! UTF-8 character can be split across two tokens, so [`Tokenizer::decode`]
//! concatenates the raw bytes of every token first and performs a *single*
//! lossy UTF-8 conversion at the end. Converting per-token would mangle
//! multi-byte characters that straddle a token boundary.
//!
//! ## Timestamps
//!
//! Token ids `>= timestamp_begin` encode a time offset of `0.02 s` per step
//! from the start of the current 30-second window
//! (`time = (id - timestamp_begin) * 0.02`).

use super::WhisperHParams;
use crate::error::{FwError, FwResult};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

/// Language list ported verbatim from whisper.cpp's `g_lang` map
/// (`whisper.cpp` lines 280-381). Each entry is `(code, id, english_name)`.
///
/// The language *id* is the index used in the prompt token layout: the model's
/// language token for id `n` is `sot + 1 + n`. The codes appear here in `id`
/// order, which is the order whisper expects.
#[rustfmt::skip]
pub const LANGUAGES: &[(&str, i32, &str)] = &[
    ("en",  0,  "english"),        ("zh",  1,  "chinese"),
    ("de",  2,  "german"),         ("es",  3,  "spanish"),
    ("ru",  4,  "russian"),        ("ko",  5,  "korean"),
    ("fr",  6,  "french"),         ("ja",  7,  "japanese"),
    ("pt",  8,  "portuguese"),     ("tr",  9,  "turkish"),
    ("pl",  10, "polish"),         ("ca",  11, "catalan"),
    ("nl",  12, "dutch"),          ("ar",  13, "arabic"),
    ("sv",  14, "swedish"),        ("it",  15, "italian"),
    ("id",  16, "indonesian"),     ("hi",  17, "hindi"),
    ("fi",  18, "finnish"),        ("vi",  19, "vietnamese"),
    ("he",  20, "hebrew"),         ("uk",  21, "ukrainian"),
    ("el",  22, "greek"),          ("ms",  23, "malay"),
    ("cs",  24, "czech"),          ("ro",  25, "romanian"),
    ("da",  26, "danish"),         ("hu",  27, "hungarian"),
    ("ta",  28, "tamil"),          ("no",  29, "norwegian"),
    ("th",  30, "thai"),           ("ur",  31, "urdu"),
    ("hr",  32, "croatian"),       ("bg",  33, "bulgarian"),
    ("lt",  34, "lithuanian"),     ("la",  35, "latin"),
    ("mi",  36, "maori"),          ("ml",  37, "malayalam"),
    ("cy",  38, "welsh"),          ("sk",  39, "slovak"),
    ("te",  40, "telugu"),         ("fa",  41, "persian"),
    ("lv",  42, "latvian"),        ("bn",  43, "bengali"),
    ("sr",  44, "serbian"),        ("az",  45, "azerbaijani"),
    ("sl",  46, "slovenian"),      ("kn",  47, "kannada"),
    ("et",  48, "estonian"),       ("mk",  49, "macedonian"),
    ("br",  50, "breton"),         ("eu",  51, "basque"),
    ("is",  52, "icelandic"),      ("hy",  53, "armenian"),
    ("ne",  54, "nepali"),         ("mn",  55, "mongolian"),
    ("bs",  56, "bosnian"),        ("kk",  57, "kazakh"),
    ("sq",  58, "albanian"),       ("sw",  59, "swahili"),
    ("gl",  60, "galician"),       ("mr",  61, "marathi"),
    ("pa",  62, "punjabi"),        ("si",  63, "sinhala"),
    ("km",  64, "khmer"),          ("sn",  65, "shona"),
    ("yo",  66, "yoruba"),         ("so",  67, "somali"),
    ("af",  68, "afrikaans"),      ("oc",  69, "occitan"),
    ("ka",  70, "georgian"),       ("be",  71, "belarusian"),
    ("tg",  72, "tajik"),          ("sd",  73, "sindhi"),
    ("gu",  74, "gujarati"),       ("am",  75, "amharic"),
    ("yi",  76, "yiddish"),        ("lo",  77, "lao"),
    ("uz",  78, "uzbek"),          ("fo",  79, "faroese"),
    ("ht",  80, "haitian creole"), ("ps",  81, "pashto"),
    ("tk",  82, "turkmen"),        ("nn",  83, "nynorsk"),
    ("mt",  84, "maltese"),        ("sa",  85, "sanskrit"),
    ("lb",  86, "luxembourgish"),  ("my",  87, "myanmar"),
    ("bo",  88, "tibetan"),        ("tl",  89, "tagalog"),
    ("mg",  90, "malagasy"),       ("as",  91, "assamese"),
    ("tt",  92, "tatar"),          ("haw", 93, "hawaiian"),
    ("ln",  94, "lingala"),        ("ha",  95, "hausa"),
    ("ba",  96, "bashkir"),        ("jw",  97, "javanese"),
    ("su",  98, "sundanese"),      ("yue", 99, "cantonese"),
];

/// Parse a caller's language hint independently of the model vocabulary.
pub(crate) fn requested_language_code(language: Option<&str>) -> FwResult<Option<&'static str>> {
    let Some(requested) = language.filter(|&code| code != "auto") else {
        return Ok(None);
    };
    LANGUAGES
        .iter()
        .find(|(code, _, _)| *code == requested)
        .map(|(code, _, _)| Some(*code))
        .ok_or_else(|| {
            FwError::InvalidRequest(format!(
                "unknown native source-language code {requested:?}; use a supported language code or auto"
            ))
        })
}

/// Non-speech symbol strings, ported verbatim from whisper.cpp's
/// `non_speech_tokens` const (`whisper.cpp` lines 6131-6136). These are matched
/// against the vocabulary (both bare and `' '`-prefixed) to build the suppress
/// set; see [`Tokenizer::build_non_speech`].
#[rustfmt::skip]
const NON_SPEECH_SYMBOLS: &[&str] = &[
    "\"", "#", "(", ")", "*", "+", "/", ":", ";", "<", "=", ">", "@", "[", "\\", "]", "^",
    "_", "`", "{", "|", "}", "~", "「", "」", "『", "』", "<<", ">>", "<<<", ">>>", "--",
    "---", "-(", "-[", "('", "(\"", "((", "))", "(((", ")))", "[[", "]]", "{{", "}}", "♪♪",
    "♪♪♪", "♩", "♪", "♫", "♬", "♭", "♮", "♯",
];

/// Seconds of audio represented by one timestamp-token step (whisper uses
/// `0.02 s`, i.e. 20 ms, per timestamp granularity).
pub const TIMESTAMP_STEP_SEC: f32 = 0.02;

/// Bounded, per-request vocabulary continuations. This is separate from the
/// decoder prompt: no vocabulary phrase consumes text-context capacity.
///
/// The first text token of a phrase is always selected without this bias.
/// Only an already-emitted BPE prefix can favor its remaining tokens, and
/// decoder speech/timestamp/suppression rules still take precedence. A whole phrase
/// emitted in one token receives no boost. Matching is case-sensitive.
#[derive(Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "CustomVocabularyConfig", into = "CustomVocabularyConfig")]
pub struct CustomVocabulary {
    phrases: Vec<String>,
    // Preserve exact finite f32 values while keeping DecodeParams Eq + Hash
    // for the transcription cache. Both signed zeros canonicalize to +0.
    bias_bits: u32,
}

impl std::fmt::Debug for CustomVocabulary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CustomVocabulary")
            .field("phrase_count", &self.phrases.len())
            .field("bias", &self.bias())
            .finish()
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CustomVocabularyConfig {
    phrases: Vec<String>,
    #[serde(default = "default_custom_vocab_bias")]
    bias: f32,
}

fn default_custom_vocab_bias() -> f32 {
    CustomVocabulary::DEFAULT_BIAS
}

impl TryFrom<CustomVocabularyConfig> for CustomVocabulary {
    type Error = FwError;

    fn try_from(config: CustomVocabularyConfig) -> FwResult<Self> {
        Self::new(config.phrases, config.bias)
    }
}

impl From<CustomVocabulary> for CustomVocabularyConfig {
    fn from(config: CustomVocabulary) -> Self {
        let bias = config.bias();
        Self {
            phrases: config.phrases,
            bias,
        }
    }
}

impl CustomVocabulary {
    pub const DEFAULT_BIAS: f32 = 2.0;
    pub const MAX_BIAS: f32 = 5.0;
    pub const MAX_PHRASES: usize = 512;
    pub const MAX_PHRASE_BYTES: usize = 256;
    pub const MAX_TOTAL_BYTES: usize = 64 * 1024;

    /// Validate and canonicalize the request before model work. Duplicate
    /// phrases and their ordering cannot stack bias or split cache identity.
    /// Tokenizer coverage is checked separately against the loaded model.
    ///
    /// # Errors
    ///
    /// Rejects non-finite/negative/excessive bias, an empty vocabulary, blank
    /// or control-character phrases, and requests over the bounded limits.
    pub fn new(phrases: Vec<String>, bias: f32) -> FwResult<Self> {
        if !bias.is_finite() || !(0.0..=Self::MAX_BIAS).contains(&bias) {
            return Err(FwError::InvalidRequest(format!(
                "custom vocabulary bias must be finite and between 0 and {}",
                Self::MAX_BIAS
            )));
        }
        if phrases.is_empty() || phrases.len() > Self::MAX_PHRASES {
            return Err(FwError::InvalidRequest(format!(
                "custom vocabulary requires 1..={} phrases",
                Self::MAX_PHRASES
            )));
        }
        let mut normalized = Vec::with_capacity(phrases.len());
        let mut total_bytes = 0usize;
        for (index, phrase) in phrases.into_iter().enumerate() {
            if phrase.len() > Self::MAX_PHRASE_BYTES
                || phrase.chars().any(char::is_control)
                || phrase.trim().is_empty()
            {
                return Err(FwError::InvalidRequest(format!(
                    "custom vocabulary phrase {} must contain 1..={} UTF-8 bytes and no control characters",
                    index + 1,
                    Self::MAX_PHRASE_BYTES
                )));
            }
            total_bytes += phrase.len();
            if total_bytes > Self::MAX_TOTAL_BYTES {
                return Err(FwError::InvalidRequest(format!(
                    "custom vocabulary exceeds {} phrase bytes",
                    Self::MAX_TOTAL_BYTES
                )));
            }
            normalized.push(phrase.trim().to_owned());
        }
        normalized.sort_unstable();
        normalized.dedup();
        Ok(Self {
            phrases: normalized,
            bias_bits: if bias == 0.0 {
                0.0f32.to_bits()
            } else {
                bias.to_bits()
            },
        })
    }

    #[must_use]
    pub fn phrases(&self) -> &[String] {
        &self.phrases
    }

    #[must_use]
    pub fn bias(&self) -> f32 {
        f32::from_bits(self.bias_bits)
    }

    /// Compile the validated text against this model.
    /// The ordinary prompt encoder intentionally skips unknown bytes; custom
    /// vocabulary must instead fail closed rather than bias a different word.
    pub(crate) fn compile(
        &self,
        tokenizer: &Tokenizer,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<CompiledVocabulary> {
        let mut compiled = CompiledVocabulary {
            nodes: vec![VocabularyNode::default()],
            max_prefix_bytes: 0,
            bias: self.bias(),
        };
        for (index, phrase) in self.phrases.iter().enumerate() {
            checkpoint()?;
            // Whisper has distinct BPE pieces at a text origin and after a
            // space. Both variants share the trie and never stack bonuses.
            for text in [phrase.clone(), format!(" {phrase}")] {
                let tokens = tokenizer.encode(&text);
                let complete = !tokens.is_empty()
                    && tokens.iter().all(|&token| !tokenizer.is_special(token))
                    && tokens
                        .iter()
                        .flat_map(|&token| {
                            tokenizer.token_bytes(token).into_iter().flatten().copied()
                        })
                        .eq(text.bytes());
                if !complete {
                    return Err(FwError::InvalidRequest(format!(
                        "custom vocabulary phrase {} cannot be fully encoded by this model",
                        index + 1
                    )));
                }
                compiled.insert(&text, tokenizer);
            }
        }
        for node in &mut compiled.nodes {
            node.continuations.sort_unstable();
            node.continuations.dedup();
        }
        checkpoint()?;
        Ok(compiled)
    }
}

#[derive(Default)]
struct VocabularyNode {
    next: BTreeMap<u8, usize>,
    continuations: Vec<i32>,
}

/// Immutable model-specific trie; each beam/candidate supplies its own emitted
/// history. There is no mutable match state to leak between hypotheses,
/// windows, retries, or concurrent independent-window workers.
pub(crate) struct CompiledVocabulary {
    nodes: Vec<VocabularyNode>,
    max_prefix_bytes: usize,
    bias: f32,
}

impl CompiledVocabulary {
    // Index emitted bytes to accept alternate BPE segmentations. A matched
    // prefix still proposes just the tokenizer's preferred next piece for
    // each phrase, subject to its ordinary pre-tokenization word boundaries.
    fn insert(&mut self, text: &str, tokenizer: &Tokenizer) {
        let mut node = 0usize;
        let mut depth = 0;
        let mut has_text = false;
        for word in gpt2_split_words(text) {
            let mut continuations = vec![None; word.len()];
            for offset in (0..word.len()).rev() {
                if let Some((id, length)) = tokenizer.longest_piece(&word[offset..]) {
                    let end = offset + length;
                    if end == word.len() || continuations[end].is_some() {
                        continuations[offset] = Some(id);
                    }
                }
            }
            for (&byte, continuation) in word.iter().zip(continuations) {
                if has_text && let Some(id) = continuation {
                    self.nodes[node].continuations.push(id);
                    self.max_prefix_bytes = self.max_prefix_bytes.max(depth);
                }
                node = match self.nodes[node].next.get(&byte).copied() {
                    Some(next) => next,
                    None => {
                        let next = self.nodes.len();
                        self.nodes.push(VocabularyNode::default());
                        self.nodes[node].next.insert(byte, next);
                        next
                    }
                };
                depth += 1;
                has_text |= !byte.is_ascii_whitespace();
            }
        }
    }

    pub(super) fn can_bias(&self) -> bool {
        self.bias > 0.0 && self.max_prefix_bytes > 0
    }

    /// Apply at most one bounded bonus to each already-permitted continuation.
    /// Returns true only if a finite text logit changed, so the caller can
    /// preserve the original probability bits whenever this is a no-op.
    pub(super) fn apply(
        &self,
        tokenizer: &Tokenizer,
        previous: &[i32],
        logits: &mut [f32],
    ) -> bool {
        if !self.can_bias()
            || previous.is_empty()
            || previous
                .last()
                .is_some_and(|&token| tokenizer.is_special(token))
        {
            return false;
        }
        let mut continuations = Vec::new();
        let mut byte_count = 0;
        'suffix: for start in (0..previous.len()).rev() {
            let token = previous[start];
            let Some(bytes) = tokenizer.token_bytes(token) else {
                break;
            };
            if tokenizer.is_special(token) || bytes.is_empty() {
                break;
            }
            byte_count += bytes.len();
            if byte_count > self.max_prefix_bytes {
                break;
            }
            if !vocabulary_prefix_boundary(tokenizer, previous, start) {
                continue;
            }
            let mut node = 0usize;
            for &token in &previous[start..] {
                // Every token in this bounded suffix was checked above.
                for byte in tokenizer.token_bytes(token).unwrap() {
                    let Some(&next) = self.nodes[node].next.get(byte) else {
                        continue 'suffix;
                    };
                    node = next;
                }
            }
            continuations.extend_from_slice(&self.nodes[node].continuations);
        }
        continuations.sort_unstable();
        continuations.dedup();
        let mut changed = false;
        for token in continuations {
            if tokenizer.is_special(token) {
                continue;
            }
            if let Ok(index) = usize::try_from(token)
                && let Some(logit) = logits.get_mut(index)
                && logit.is_finite()
            {
                let biased = *logit + self.bias;
                if biased.is_finite() && biased != *logit {
                    *logit = biased;
                    changed = true;
                }
            }
        }
        changed
    }
}

/// A bare first piece must start at a text boundary, not inside an unrelated
/// word that happens to share its suffix. Space-prefixed tokens carry their
/// own boundary. Timestamp/control tokens break the match and reset origin.
fn vocabulary_prefix_boundary(tokenizer: &Tokenizer, tokens: &[i32], start: usize) -> bool {
    if tokenizer
        .token_bytes(tokens[start])
        .is_some_and(|bytes| bytes.first().is_some_and(u8::is_ascii_whitespace))
        || start == 0
    {
        return true;
    }
    let previous = tokens[start - 1];
    if tokenizer.is_special(previous) {
        return true;
    }
    tokenizer.token_bytes(previous).is_some_and(|bytes| {
        bytes
            .last()
            .is_some_and(|byte| byte.is_ascii_whitespace() || byte.is_ascii_punctuation())
            || std::str::from_utf8(bytes)
                .ok()
                .and_then(|text| text.chars().next_back())
                .is_some_and(char::is_whitespace)
    })
}

/// One successful compilation for this tokenizer's token table. The request
/// and token paths are private, including in debug output.
struct CachedVocabulary {
    request: CustomVocabulary,
    eot: i32,
    compiled: Arc<CompiledVocabulary>,
}

impl std::fmt::Debug for CachedVocabulary {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("CachedVocabulary")
    }
}

/// Whisper tokenizer: raw-byte vocabulary plus the derived special-token map.
///
/// Construct with [`Tokenizer::from_vocab`]. All special-id fields are derived
/// from `hparams.n_vocab` following whisper.cpp's arithmetic and exposed both as
/// public fields and (for ergonomics) via getter methods.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// Raw byte string for every token id, indexed by id.
    tokens: Vec<Vec<u8>>,
    /// `n_vocab` as declared in the model header (may exceed `tokens.len()`
    /// when the file omits the trailing special tokens; whisper.cpp synthesises
    /// the remainder).
    n_vocab: i32,
    /// Whether this is a multilingual model (`n_vocab >= 51865`).
    multilingual: bool,
    /// Number of language tokens for this model family.
    n_langs: i32,

    /// End-of-transcript token.
    pub eot: i32,
    /// Start-of-transcript token.
    pub sot: i32,
    /// Translate task token (multilingual only).
    pub translate: i32,
    /// Transcribe task token (multilingual only).
    pub transcribe: i32,
    /// `[TDRZ]` speaker-turn token used by tinydiarize models.
    pub solm: i32,
    /// Start-of-previous-context token (`sot_prev`).
    pub sot_prev: i32,
    /// No-speech token (`nosp`).
    pub no_speech: i32,
    /// No-timestamps token (`not`).
    pub no_timestamps: i32,
    /// First timestamp token (`beg`); timestamp ids are `>= this`.
    pub timestamp_begin: i32,

    /// Suppress set: ids of non-speech symbol tokens present in this vocab.
    non_speech: Vec<i32>,

    /// Reverse map (raw token bytes → id) for BPE `encode`. First id wins on the
    /// (vocab-absent) chance of a duplicate byte string, matching `decode`'s
    /// first-id semantics. Only the base vocab is indexed — special tokens are
    /// never produced by text encoding.
    token_to_id: HashMap<Vec<u8>, i32>,
    // Clones have the same private token table, but their public EOT can differ.
    vocabulary_cache: Arc<Mutex<Option<CachedVocabulary>>>,
}

/// Split raw text into GPT-2 pre-tokenization "words", a faithful port of the
/// byte-wise semantics of whisper.cpp's tokenizer regex
/// `'s|'t|'re|'ve|'m|'ll|'d| ?[[:alpha:]]+| ?[[:digit:]]+| ?[^\s[:alpha:][:digit:]]+|\s+(?!\S)|\s+`.
/// whisper.cpp runs `std::regex` over the narrow (byte) string in the C locale,
/// so the character classes are ASCII; this scans bytes with the same classes.
/// Non-ASCII bytes fall into the `[^\s…]` "other" class, exactly as they do
/// byte-wise there. Returned slices borrow `text` and, concatenated in order,
/// reconstruct it.
fn gpt2_split_words(text: &str) -> Vec<&[u8]> {
    let b = text.as_bytes();
    let n = b.len();
    let is_space = |x: u8| matches!(x, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
    let is_alpha = |x: u8| x.is_ascii_alphabetic();
    let is_digit = |x: u8| x.is_ascii_digit();
    let is_other = |x: u8| !is_space(x) && !is_alpha(x) && !is_digit(x);
    // 1=alpha, 2=digit, 3=other, 0=whitespace (handled separately).
    let class = |x: u8| {
        if is_alpha(x) {
            1
        } else if is_digit(x) {
            2
        } else if is_other(x) {
            3
        } else {
            0
        }
    };
    const CONTRACTIONS: [&[u8]; 7] = [b"'s", b"'t", b"'re", b"'ve", b"'m", b"'ll", b"'d"];

    let mut words: Vec<&[u8]> = Vec::new();
    let mut p = 0;
    while p < n {
        // 1. Contractions: '<s|t|re|ve|m|ll|d> (longest wins).
        if b[p] == b'\''
            && let Some(ct) = CONTRACTIONS
                .iter()
                .copied()
                .filter(|ct| b[p..].starts_with(ct))
                .max_by_key(|ct| ct.len())
        {
            words.push(&b[p..p + ct.len()]);
            p += ct.len();
            continue;
        }

        // 2-4. Optional single leading space (0x20), then a run of one class.
        let has_space = b[p] == b' ';
        let q = if has_space { p + 1 } else { p };
        if q < n {
            let cls = class(b[q]);
            if cls != 0 {
                let mut r = q + 1;
                while r < n && class(b[r]) == cls {
                    r += 1;
                }
                words.push(&b[p..r]);
                p = r;
                continue;
            }
        }

        // 5-6. Whitespace run. `\s+(?!\S)` matches a run only up to the last
        // space before a non-space, leaving that space for the next word's ` ?`
        // prefix; `\s+` (or the trailing-to-EOS case) takes the whole run.
        let mut r = p;
        while r < n && is_space(b[r]) {
            r += 1;
        }
        if r < n && r - p >= 2 {
            words.push(&b[p..r - 1]);
            p = r - 1;
        } else {
            words.push(&b[p..r]);
            p = r;
        }
    }
    words
}

impl Tokenizer {
    /// Capacity of the immutable vocabulary buffers, token-vector storage,
    /// reverse-map key copies, and non-speech-token list. Hash-table buckets,
    /// allocator metadata, and the request-specific vocabulary cache are not
    /// included.
    pub(super) fn resident_bytes(&self) -> usize {
        let fixed = super::nn::buffer_capacity_bytes(&self.tokens)
            .saturating_add(super::nn::buffer_capacity_bytes(&self.non_speech));
        self.tokens
            .iter()
            .chain(self.token_to_id.keys())
            .map(super::nn::buffer_capacity_bytes)
            .fold(fixed, usize::saturating_add)
    }

    /// Reuse the model-specific trie across streaming previews of new audio.
    /// A private request can bypass both lookup and retention so its phrase
    /// list and compiled trie never enter the shared model's cache.
    pub(super) fn compiled_vocabulary(
        &self,
        request: &CustomVocabulary,
        bypass_cache: bool,
        checkpoint: &(dyn Fn() -> FwResult<()> + Sync),
    ) -> FwResult<Arc<CompiledVocabulary>> {
        checkpoint()?;
        if bypass_cache {
            return request.compile(self, checkpoint).map(Arc::new);
        }
        {
            let cache = self
                .vocabulary_cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(hit) = cache.as_ref()
                && hit.eot == self.eot
                && &hit.request == request
            {
                return Ok(Arc::clone(&hit.compiled));
            }
        }

        // Encoding can be expensive and calls user checkpoints. Hold no cache
        // lock while compiling, and publish only a fully successful result.
        let compiled = Arc::new(request.compile(self, checkpoint)?);
        let entry = CachedVocabulary {
            request: request.clone(),
            eot: self.eot,
            compiled: Arc::clone(&compiled),
        };
        *self
            .vocabulary_cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(entry);
        Ok(compiled)
    }

    /// Build a tokenizer from the model hyper-parameters and the raw per-id
    /// token byte strings (as read from the ggml vocab section).
    ///
    /// ## Special-id derivation (ported from whisper.cpp)
    ///
    /// whisper.cpp declares the English-only base ids in the `whisper_vocab`
    /// struct (`whisper.cpp` lines 439-449):
    ///
    /// ```text
    /// token_eot        = 50256;
    /// token_sot        = 50257;
    /// token_translate  = 50357;
    /// token_transcribe = 50358;
    /// token_solm       = 50359;
    /// token_prev       = 50360;
    /// token_nosp       = 50361;
    /// token_not        = 50362;
    /// token_beg        = 50363;
    /// ```
    ///
    /// For multilingual models it then applies (`whisper.cpp` lines 1624-1639):
    ///
    /// ```text
    /// if (is_multilingual()) {            // n_vocab >= 51865
    ///     token_eot++;                    // +1
    ///     token_sot++;                    // +1
    ///     int dt = num_languages() - 98;  // num_languages = n_vocab - 51765 - 1
    ///     token_translate  += dt;
    ///     token_transcribe += dt;
    ///     token_solm       += dt;
    ///     token_prev       += dt;
    ///     token_nosp       += dt;
    ///     token_not        += dt;
    ///     token_beg        += dt;
    /// }
    /// ```
    ///
    /// The language token for language id `n` is `sot + 1 + n`
    /// (`whisper.cpp` `whisper_token_lang`, line 4247-4248).
    #[must_use]
    pub fn from_vocab(hparams: &WhisperHParams, vocab_tokens: Vec<Vec<u8>>) -> Self {
        let n_vocab = hparams.n_vocab;
        let multilingual = hparams.is_multilingual();

        // whisper.cpp lines 439-449: English-only base ids.
        let mut eot = 50256;
        let mut sot = 50257;
        let mut translate = 50357;
        let mut transcribe = 50358;
        let mut solm = 50359;
        let mut sot_prev = 50360;
        let mut no_speech = 50361;
        let mut no_timestamps = 50362;
        let mut timestamp_begin = 50363;

        // whisper.cpp line 456: num_languages() = n_vocab - 51765 - (multilingual ? 1 : 0).
        let n_langs = n_vocab - 51765 - i32::from(multilingual);

        if multilingual {
            // whisper.cpp lines 1626-1638.
            eot += 1;
            sot += 1;
            let dt = n_langs - 98;
            translate += dt;
            transcribe += dt;
            solm += dt;
            sot_prev += dt;
            no_speech += dt;
            no_timestamps += dt;
            timestamp_begin += dt;
        }

        let mut tk = Self {
            tokens: vocab_tokens,
            n_vocab,
            multilingual,
            n_langs,
            eot,
            sot,
            translate,
            transcribe,
            solm,
            sot_prev,
            no_speech,
            no_timestamps,
            timestamp_begin,
            non_speech: Vec::new(),
            token_to_id: HashMap::new(),
            vocabulary_cache: Arc::default(),
        };
        tk.non_speech = tk.build_non_speech();
        // Reverse index for encode(); first id wins on duplicates.
        let mut token_to_id = HashMap::with_capacity(tk.tokens.len());
        for (id, token) in tk.tokens.iter().enumerate() {
            if let Ok(id) = i32::try_from(id) {
                token_to_id.entry(token.clone()).or_insert(id);
            }
        }
        tk.token_to_id = token_to_id;
        tk
    }

    /// Build the non-speech suppress set by scanning the vocab for each symbol
    /// in [`NON_SPEECH_SYMBOLS`], both bare and `' '`-prefixed, plus the special
    /// `" -"` and `" '"` cases. Ported from whisper.cpp lines 6279-6295.
    fn build_non_speech(&self) -> Vec<i32> {
        // Index the small suppress-pattern side once, then walk the large
        // vocabulary once.  The previous pattern-major search restarted a
        // linear 50k-token scan for every bare/prefixed symbol (~130 scans).
        let mut remaining = HashSet::with_capacity(NON_SPEECH_SYMBOLS.len() * 2 + 2);
        for sym in NON_SPEECH_SYMBOLS {
            // whisper.cpp line 6281: { token, " " + token }.
            remaining.insert(sym.as_bytes().to_vec());
            let mut prefixed = Vec::with_capacity(sym.len() + 1);
            prefixed.push(b' ');
            prefixed.extend_from_slice(sym.as_bytes());
            remaining.insert(prefixed);
        }
        // whisper.cpp lines 6290-6294: also suppress " -" and " '".
        remaining.insert(b" -".to_vec());
        remaining.insert(b" '".to_vec());

        // Most vocabulary entries begin with letters/digits and cannot equal
        // any suppress pattern. For space-prefixed patterns, the byte after
        // the single prefix space is the useful discriminator. Avoid hashing
        // an entire token unless that byte occurs in at least one pattern.
        let mut candidate_discriminants = [false; 256];
        for pattern in &remaining {
            let discriminant = match pattern.as_slice() {
                [b' ', byte, ..] => *byte,
                [byte, ..] => *byte,
                [] => continue,
            };
            candidate_discriminants[usize::from(discriminant)] = true;
        }

        let mut ids = Vec::with_capacity(remaining.len());
        for (id, token) in self.tokens.iter().enumerate() {
            let discriminant = match token.as_slice() {
                [b' ', byte, ..] => *byte,
                [byte, ..] => *byte,
                [] => continue,
            };
            if !candidate_discriminants[usize::from(discriminant)] {
                continue;
            }
            // Removing a match preserves the old first-id semantics when a
            // malformed vocabulary contains duplicate byte strings.
            if remaining.remove(token.as_slice())
                && let Ok(id) = i32::try_from(id)
            {
                ids.push(id);
            }
            if remaining.is_empty() {
                break;
            }
        }
        ids
    }

    /// Declared vocabulary size (`n_vocab` from the model header).
    #[must_use]
    pub fn vocab_size(&self) -> i32 {
        self.n_vocab
    }

    /// Whether this is a multilingual model.
    #[must_use]
    pub fn is_multilingual(&self) -> bool {
        self.multilingual
    }

    /// Number of language tokens for this model family (0 for English-only in
    /// practice, since English-only models carry no language tokens; the value
    /// still follows whisper.cpp's formula).
    #[must_use]
    pub fn num_languages(&self) -> i32 {
        self.n_langs
    }

    /// Raw bytes of token `id`, or `None` if out of range.
    #[must_use]
    pub fn token_bytes(&self, id: i32) -> Option<&[u8]> {
        usize::try_from(id)
            .ok()
            .and_then(|i| self.tokens.get(i))
            .map(Vec::as_slice)
    }

    /// Whether `id` is a special (non-text) token: `eot`, `sot`, any language
    /// token, the task/control tokens, or a timestamp token.
    #[must_use]
    pub fn is_special(&self, id: i32) -> bool {
        id >= self.eot
    }

    /// Whether `id` is a timestamp token (`id >= timestamp_begin`).
    #[must_use]
    pub fn is_timestamp(&self, id: i32) -> bool {
        id >= self.timestamp_begin
    }

    /// Time offset in seconds encoded by timestamp token `id`
    /// (`(id - timestamp_begin) * 0.02`). For non-timestamp ids this returns a
    /// negative value; callers should gate on [`Tokenizer::is_timestamp`].
    #[must_use]
    pub fn timestamp_sec(&self, id: i32) -> f32 {
        (id - self.timestamp_begin) as f32 * TIMESTAMP_STEP_SEC
    }

    /// Language token id for a code (e.g. `"en"`), or `None` if the code is
    /// unknown or this model has no language tokens (English-only).
    ///
    /// Per whisper.cpp `whisper_token_lang` (line 4247): `sot + 1 + lang_id`.
    #[must_use]
    pub fn language_token(&self, lang_code: &str) -> Option<i32> {
        if !self.multilingual {
            return None;
        }
        let lang_id = LANGUAGES
            .iter()
            .find(|(code, _, _)| *code == lang_code)
            .map(|(_, id, _)| *id)?;
        if lang_id >= self.n_langs {
            return None;
        }
        Some(self.sot + 1 + lang_id)
    }

    /// Resolve a transcription request's source-language policy before model
    /// execution. `None` and `"auto"` defer multilingual language detection to
    /// the first encoded window. Explicit requests must name an exact language
    /// code from [`LANGUAGES`] that the model actually supports.
    ///
    /// English-only models retain their established behavior: valid language
    /// hints are ignored and their working language is English. Their decoder
    /// omits language/task tokens and does not report a detected language.
    ///
    /// This validates requests separately from [`Self::sot_sequence`], whose
    /// low-level prompt API assumes its language has already been resolved.
    pub(crate) fn resolve_decode_language(
        &self,
        language: Option<&str>,
    ) -> FwResult<Option<&'static str>> {
        let language = requested_language_code(language)?;
        if !self.is_multilingual() {
            return Ok(Some("en"));
        }
        if let Some(code) = language
            && self.language_token(code).is_none()
        {
            return Err(FwError::Unsupported(format!(
                "native model does not support source-language code {code:?} ({} language tokens)",
                self.num_languages()
            )));
        }
        Ok(language)
    }

    /// The non-speech suppress set (sorted token ids).
    #[must_use]
    pub fn non_speech_tokens(&self) -> &[i32] {
        &self.non_speech
    }

    /// Build the start-of-transcript prompt sequence.
    ///
    /// Ported from whisper.cpp `prompt_init` construction (lines 6975-6999):
    /// - always starts with `sot`;
    /// - multilingual models append the language token then the task token
    ///   (`translate` or `transcribe`);
    /// - English-only models carry NO language/task tokens;
    /// - if `timestamps` is false, the `no_timestamps` token is appended.
    ///
    /// `language` defaults to `"en"` when `None`. Unknown language codes fall
    /// back to `"en"` (mirroring whisper.cpp's `whisper_lang_id` default).
    #[must_use]
    pub fn sot_sequence(
        &self,
        language: Option<&str>,
        translate: bool,
        timestamps: bool,
    ) -> Vec<i32> {
        let mut seq = vec![self.sot];
        if self.multilingual {
            let lang = language.unwrap_or("en");
            let lang_tok = self.language_token(lang).unwrap_or_else(|| {
                // whisper.cpp's whisper_lang_id falls back to english on miss.
                self.language_token("en").unwrap_or(self.sot + 1)
            });
            seq.push(lang_tok);
            seq.push(if translate {
                self.translate
            } else {
                self.transcribe
            });
        }
        if !timestamps {
            seq.push(self.no_timestamps);
        }
        seq
    }

    /// Byte-level BPE **encode** (text → token ids): a faithful port of
    /// whisper.cpp's `tokenize` (whisper.cpp 3272). The text is split into GPT-2
    /// "words" (contractions, then optional-space-prefixed alpha / digit / symbol
    /// runs, then whitespace) and each word is greedily matched against the vocab,
    /// taking the LONGEST token at each position. The whisper ggml vocabulary is
    /// raw bytes (a leading space is `0x20`, not the GPT-2 `Ġ`), so the match runs
    /// directly over the UTF-8 text. Bytes with no covering token are skipped
    /// (whisper.cpp logs "unknown token" and advances one byte). Only base-vocab
    /// ids are produced — never special/timestamp tokens.
    ///
    /// This powers an optional initial decode prompt (whisper `--prompt`); the
    /// decode path is unchanged.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<i32> {
        let mut out = Vec::new();
        for wb in gpt2_split_words(text) {
            let mut offset = 0;
            while offset < wb.len() {
                if let Some((id, length)) = self.longest_piece(&wb[offset..]) {
                    out.push(id);
                    offset += length;
                } else {
                    // whisper.cpp skips a byte when no base token covers it.
                    offset += 1;
                }
            }
        }
        out
    }

    fn longest_piece(&self, bytes: &[u8]) -> Option<(i32, usize)> {
        (1..=bytes.len()).rev().find_map(|length| {
            self.token_to_id
                .get(&bytes[..length])
                .map(|&id| (id, length))
        })
    }

    /// Decode token ids to text by concatenating their raw bytes and applying a
    /// single lossy UTF-8 conversion at the end. Special tokens (`>= eot`)
    /// contribute no text. This matches whisper.cpp, where text tokens hold raw
    /// byte-level BPE pieces that may split a UTF-8 character across a boundary.
    #[must_use]
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if self.is_special(id) {
                continue;
            }
            if let Some(b) = self.token_bytes(id) {
                bytes.extend_from_slice(b);
            }
        }
        // The byte vector is already owned, so the normal valid-UTF-8 path can
        // hand its allocation straight to `String`. `from_utf8_lossy` on a
        // borrowed slice would allocate and copy the complete transcript even
        // when validation succeeds. Preserve its exact replacement semantics
        // only for malformed/orphan byte sequences.
        match String::from_utf8(bytes) {
            Ok(text) => text,
            Err(error) => String::from_utf8_lossy(error.as_bytes()).into_owned(),
        }
    }

    /// Like [`Tokenizer::decode`] but renders special tokens as the bracketed
    /// debug forms whisper.cpp stores in `id_to_token` (`whisper.cpp` lines
    /// 1644-1668): `[_SOT_]`, `[_EOT_]`, `[_TRANSLATE_]`, `[_TRANSCRIBE_]`,
    /// `[_SOLM_]`, `[_PREV_]`, `[_NOSP_]`, `[_NOT_]`, `[_BEG_]`, `[_TT_n]` for
    /// timestamps, and `[_LANG_xx]` for language tokens.
    #[must_use]
    pub fn decode_with_special(&self, ids: &[i32]) -> String {
        let mut out = String::new();
        let mut text_buf: Vec<u8> = Vec::new();
        let flush = |buf: &mut Vec<u8>, out: &mut String| {
            if !buf.is_empty() {
                out.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };
        for &id in ids {
            if self.is_special(id) {
                flush(&mut text_buf, &mut out);
                out.push_str(&self.special_label(id));
            } else if let Some(b) = self.token_bytes(id) {
                text_buf.extend_from_slice(b);
            }
        }
        flush(&mut text_buf, &mut out);
        out
    }

    /// Bracketed debug label for a special token id. Order mirrors
    /// whisper.cpp's synthesis loop (lines 1644-1668): the `[_TT_n]` branch is
    /// checked first (`i > token_beg`), so `token_beg` itself renders `[_BEG_]`.
    fn special_label(&self, id: i32) -> String {
        if id > self.timestamp_begin {
            return format!("[_TT_{}]", id - self.timestamp_begin);
        }
        if id == self.eot {
            return "[_EOT_]".to_string();
        }
        if id == self.sot {
            return "[_SOT_]".to_string();
        }
        if id == self.translate {
            return "[_TRANSLATE_]".to_string();
        }
        if id == self.transcribe {
            return "[_TRANSCRIBE_]".to_string();
        }
        if id == self.solm {
            return "[_SOLM_]".to_string();
        }
        if id == self.sot_prev {
            return "[_PREV_]".to_string();
        }
        if id == self.no_speech {
            return "[_NOSP_]".to_string();
        }
        if id == self.no_timestamps {
            return "[_NOT_]".to_string();
        }
        if id == self.timestamp_begin {
            return "[_BEG_]".to_string();
        }
        // Language tokens: sot < id <= sot + num_languages (line 1664).
        if id > self.sot && id <= self.sot + self.n_langs {
            let lang_id = id - self.sot - 1;
            if let Some((code, _, _)) = LANGUAGES.iter().find(|(_, lid, _)| *lid == lang_id) {
                return format!("[_LANG_{code}]");
            }
        }
        format!("[_extra_token_{id}]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_split_words_matches_reference_semantics() {
        let split = |s: &str| {
            gpt2_split_words(s)
                .iter()
                .map(|w| std::str::from_utf8(w).unwrap().to_string())
                .collect::<Vec<_>>()
        };
        // Space attaches to the FOLLOWING word (GPT-2 pre-tokenization).
        assert_eq!(split("the country"), vec!["the", " country"]);
        assert_eq!(split(" the"), vec![" the"]);
        // Contractions split off.
        assert_eq!(split("don't"), vec!["don", "'t"]);
        // Runs of spaces: all but the last are their own word; the last attaches.
        assert_eq!(split("a  b"), vec!["a", " ", " b"]);
        // Digits and symbols are their own classes.
        assert_eq!(split("123 abc"), vec!["123", " abc"]);
        assert_eq!(split("hello!"), vec!["hello", "!"]);
        // Trailing whitespace to end-of-string stays whole.
        assert_eq!(split("hi  "), vec!["hi", "  "]);
        assert_eq!(split(""), Vec::<String>::new());
    }

    #[test]
    fn gated_encode_matches_whisper_cpp_token_ids() {
        // Exact ids verified against the real tiny.en vocab (raw-byte greedy
        // longest-match, whisper.cpp `tokenize`). Needs ggml-tiny.en.bin.
        let Some(model) = crate::native_engine::find_model_file("tiny.en") else {
            eprintln!("SKIP gated_encode: ggml-tiny.en.bin not found");
            return;
        };
        let g = crate::native_engine::ggml::GgmlModel::load(&model).expect("load tiny.en");
        let tk = Tokenizer::from_vocab(&g.hparams, g.vocab_tokens.clone());

        assert_eq!(tk.encode("the"), vec![1169]);
        assert_eq!(tk.encode(" the"), vec![262]);
        assert_eq!(tk.encode(" Americans"), vec![3399]);
        assert_eq!(tk.encode(" country"), vec![1499]);
        // Two whole-word tokens, split on the word boundary.
        assert_eq!(tk.encode("the country"), vec![1169, 1499]);

        // A full sentence encodes and decodes back to itself (all bytes covered),
        // and never emits a special/timestamp id.
        let text = "And so my fellow Americans ask not what your country can do for you";
        let ids = tk.encode(text);
        assert_eq!(tk.decode(&ids), text, "encode -> decode must round-trip");
        assert!(
            ids.iter().all(|&id| id >= 0 && id < tk.eot),
            "encode must only produce base-vocab ids"
        );
        // Greedy really tokenizes (a sentence is many tokens, not one).
        assert!(
            ids.len() > 10,
            "sentence should be many tokens, got {}",
            ids.len()
        );
    }
    use std::io::Read;

    fn hp(n_vocab: i32, n_audio_layer: i32) -> WhisperHParams {
        WhisperHParams {
            n_vocab,
            n_audio_ctx: 1500,
            n_audio_state: 384,
            n_audio_head: 6,
            n_audio_layer,
            n_text_ctx: 448,
            n_text_state: 384,
            n_text_head: 6,
            n_text_layer: 4,
            n_mels: 80,
            ftype: 1,
        }
    }

    /// Build a tiny synthetic vocab that exercises byte concatenation and a
    /// multi-byte UTF-8 character split across two tokens.
    fn synthetic_vocab(n_vocab: i32) -> Vec<Vec<u8>> {
        // "😀" is U+1F600 = bytes F0 9F 98 80. Split across tokens 3 and 4.
        let emoji = [0xF0u8, 0x9F, 0x98, 0x80];
        let mut v: Vec<Vec<u8>> = vec![
            b"Hel".to_vec(),     // 0
            b"lo".to_vec(),      // 1
            b" world".to_vec(),  // 2
            emoji[..2].to_vec(), // 3: first half of emoji
            emoji[2..].to_vec(), // 4: second half of emoji
            vec![0xFFu8],        // 5: orphan invalid byte
            b"!".to_vec(),       // 6
        ];
        // Pad with placeholder byte tokens up to n_vocab so ids are in range.
        while (v.len() as i32) < n_vocab {
            v.push(vec![b'.']);
        }
        v
    }

    fn vocabulary_tokenizer() -> Tokenizer {
        let mut vocab = vec![
            b" ".to_vec(),
            b"ZB".to_vec(),
            b"45".to_vec(),
            b"KCE".to_vec(),
            b" ZB".to_vec(),
            b"MTR".to_vec(),
            b" MTR".to_vec(),
            b"-".to_vec(),
            b"4482".to_vec(),
            b"alpha".to_vec(),
            b" alpha".to_vec(),
            b"beta".to_vec(),
            b" beta".to_vec(),
            b"noise".to_vec(),
            b" noise".to_vec(),
            b"care".to_vec(),
            b"free".to_vec(),
            b"zer".to_vec(),
            b" free".to_vec(),
            b"caf".to_vec(),
            vec![0xc3],
            vec![0xa9],
            b" caf".to_vec(),
            b".".to_vec(),
        ];
        vocab.resize(51864, Vec::new());
        Tokenizer::from_vocab(&hp(51864, 4), vocab)
    }

    fn vocabulary(phrases: &[&str], bias: f32) -> CustomVocabulary {
        CustomVocabulary::new(
            phrases.iter().map(|text| (*text).to_owned()).collect(),
            bias,
        )
        .expect("valid vocabulary")
    }

    #[test]
    fn custom_vocabulary_validation_is_bounded_and_rejects_controls_before_trimming() {
        for bias in [-0.1, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 5.01] {
            assert!(CustomVocabulary::new(vec!["ZB45KCE".into()], bias).is_err());
        }
        for phrases in [
            Vec::new(),
            vec![String::new()],
            vec!["   ".into()],
            vec!["\tZB45KCE".into()],
            vec!["ZB45KCE\n".into()],
            vec!["ZB\0KCE".into()],
            vec!["x".repeat(CustomVocabulary::MAX_PHRASE_BYTES + 1)],
            vec!["x".into(); CustomVocabulary::MAX_PHRASES + 1],
            vec!["x".repeat(CustomVocabulary::MAX_PHRASE_BYTES); 257],
        ] {
            assert!(CustomVocabulary::new(phrases, 2.0).is_err());
        }
        assert!(CustomVocabulary::new(vec!["x".into()], CustomVocabulary::MAX_BIAS).is_ok());
        assert_eq!(vocabulary(&["x"], -0.0), vocabulary(&["x"], 0.0));
    }

    #[test]
    fn custom_vocabulary_serde_and_cache_identity_are_canonical() {
        let first = vocabulary(&[" ZB45KCE ", "MTR-4482", "ZB45KCE"], 0.125);
        let reordered = vocabulary(&["MTR-4482", "ZB45KCE"], 0.125);
        assert_eq!(first, reordered);
        assert_eq!(first.phrases(), &["MTR-4482", "ZB45KCE"]);
        let encoded = serde_json::to_value(&first).unwrap();
        assert_eq!(encoded["bias"], 0.125);
        assert_eq!(
            serde_json::from_value::<CustomVocabulary>(encoded).unwrap(),
            first
        );
        let defaulted: CustomVocabulary =
            serde_json::from_str(r#"{"phrases":["ZB45KCE"]}"#).unwrap();
        assert_eq!(defaulted.bias(), CustomVocabulary::DEFAULT_BIAS);
        assert!(
            serde_json::from_str::<CustomVocabulary>(r#"{"phrases":["ZB45KCE"],"strength":2}"#)
                .is_err()
        );
        assert!(
            serde_json::from_str::<CustomVocabulary>(r#"{"phrases":["ZB45KCE"],"bias":6}"#)
                .is_err()
        );
        assert!(!format!("{first:?}").contains("ZB45KCE"));
        let identities: HashSet<_> = [first, reordered, vocabulary(&["MTR-4482", "ZB45KCE"], 0.25)]
            .into_iter()
            .collect();
        assert_eq!(identities.len(), 2);
    }

    #[test]
    fn custom_vocabulary_compilation_rejects_lossy_tokenization_and_checks_cancellation() {
        let tk = vocabulary_tokenizer();
        assert!(
            vocabulary(&["ZB45KCE💡"], 2.0)
                .compile(&tk, &|| Ok(()))
                .is_err()
        );
        let checks = std::sync::atomic::AtomicUsize::new(0);
        let config = vocabulary(&["MTR-4482", "ZB45KCE"], 2.0);
        let result = config.compile(&tk, &|| {
            if checks.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 1 {
                Err(FwError::Cancelled("stop vocabulary compilation".into()))
            } else {
                Ok(())
            }
        });
        assert!(matches!(result, Err(FwError::Cancelled(_))));
        assert_eq!(checks.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    #[test]
    fn compiled_vocabulary_reuses_one_entry_and_keys_on_phrases_and_bias() {
        let tk = vocabulary_tokenizer();
        let first = vocabulary(&["ZB45KCE"], 2.0);
        let get = |request: &CustomVocabulary| {
            tk.compiled_vocabulary(request, false, &|| Ok(())).unwrap()
        };
        let compiled = get(&first);
        let canonical = vocabulary(&[" ZB45KCE ", "ZB45KCE"], 2.0);
        let from_clone = tk
            .clone()
            .compiled_vocabulary(&canonical, false, &|| Ok(()))
            .unwrap();
        assert!(Arc::ptr_eq(&compiled, &from_clone));

        let changed_bias = get(&vocabulary(&["ZB45KCE"], 3.0));
        assert!(!Arc::ptr_eq(&compiled, &changed_bias));
        let changed_phrases = get(&vocabulary(&["MTR-4482"], 3.0));
        assert!(!Arc::ptr_eq(&changed_bias, &changed_phrases));
        assert!(!Arc::ptr_eq(&compiled, &get(&first)));
    }

    #[test]
    fn resident_bytes_count_spare_token_and_reverse_key_capacity() {
        let mut tk = Tokenizer::from_vocab(
            &hp(51864, 4),
            vec![b"a".to_vec(), b"a".to_vec(), b"b".to_vec()],
        );
        assert_eq!(
            tk.token_to_id.len(),
            2,
            "duplicate tokens share one reverse key"
        );
        assert!(tk.non_speech.is_empty());
        let expected = tk.tokens.capacity() * std::mem::size_of::<Vec<u8>>()
            + 3
            + 2
            + tk.non_speech.capacity() * std::mem::size_of::<i32>();
        assert_eq!(tk.resident_bytes(), expected);

        let original = tk.tokens[0].capacity();
        tk.tokens[0].reserve_exact(31);
        let token_growth = tk.tokens[0].capacity() - original;
        assert_eq!(tk.resident_bytes(), expected + token_growth);
        let (mut key, id) = tk.token_to_id.remove_entry(b"a".as_slice()).unwrap();
        let original = key.capacity();
        key.reserve_exact(47);
        let key_growth = key.capacity() - original;
        tk.token_to_id.insert(key, id);
        assert_eq!(tk.resident_bytes(), expected + token_growth + key_growth);
        assert_eq!(tk.encode("ab"), vec![0, 2]);
    }

    #[test]
    fn compiled_vocabulary_bypass_neither_reuses_nor_replaces_model_cache() {
        let tk = vocabulary_tokenizer();
        let first = vocabulary(&["ZB45KCE"], 2.0);
        let private = tk.compiled_vocabulary(&first, true, &|| Ok(())).unwrap();
        assert_eq!(Arc::strong_count(&private), 1);
        assert!(tk.vocabulary_cache.lock().unwrap().is_none());
        let cached = tk.compiled_vocabulary(&first, false, &|| Ok(())).unwrap();
        let private_again = tk.compiled_vocabulary(&first, true, &|| Ok(())).unwrap();
        assert!(!Arc::ptr_eq(&private_again, &cached));
        assert!(!Arc::ptr_eq(&private, &private_again));
        let second = vocabulary(&["MTR-4482"], 3.0);
        let private_other = tk.compiled_vocabulary(&second, true, &|| Ok(())).unwrap();
        let weak = Arc::downgrade(&private_other);
        drop(private_other);
        assert!(
            weak.upgrade().is_none(),
            "no private trie retained by the model"
        );
        assert!(Arc::ptr_eq(
            &cached,
            &tk.compiled_vocabulary(&first, false, &|| Ok(())).unwrap()
        ));
        assert!(matches!(
            tk.compiled_vocabulary(&second, true, &|| {
                Err(FwError::Cancelled("private request stopped".into()))
            }),
            Err(FwError::Cancelled(_))
        ));

        // Exercise the actual transcription entry point, which must pass its
        // per-request cache policy through to vocabulary compilation too.
        let ggml = crate::native_engine::ggml::GgmlModel::from_bytes(
            crate::native_engine::tests::synthetic_model_bytes().to_vec(),
        )
        .unwrap();
        let mut model = crate::native_engine::decode::LoadedModel::from_ggml(ggml).unwrap();
        model.tokenizer = tk;
        let params = crate::native_engine::decode::DecodeParams {
            n_threads: 1,
            no_gpu: true,
            bypass_transcript_cache: true,
            custom_vocab: Some(second),
            ..Default::default()
        };
        let output = crate::native_engine::decode::transcribe_samples(
            &model,
            &[0.0; 1600],
            &params,
            &|| Ok(()),
        )
        .expect("digitally silent input has no transcript");
        assert!(output.segments.is_empty());
        assert!(Arc::ptr_eq(
            &cached,
            &model
                .tokenizer
                .compiled_vocabulary(&first, false, &|| Ok(()))
                .unwrap()
        ));
    }

    #[test]
    fn compiled_vocabulary_honors_model_eot_and_cancellation_on_hits() {
        let tk = vocabulary_tokenizer();
        let request = vocabulary(&["ZB45KCE"], 2.0);
        let ok = || Ok(());
        let first = tk.compiled_vocabulary(&request, false, &ok).unwrap();
        let cancel = || Err(FwError::Cancelled("stop preview".into()));
        assert!(matches!(
            tk.compiled_vocabulary(&request, false, &cancel),
            Err(FwError::Cancelled(_))
        ));

        // Cancelling a different request mid-compile preserves the successful entry.
        let different = vocabulary(&["MTR-4482"], 2.0);
        let checks = std::sync::atomic::AtomicUsize::new(0);
        let cancel_during_compile = || {
            if checks.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 1 {
                cancel()
            } else {
                Ok(())
            }
        };
        assert!(matches!(
            tk.compiled_vocabulary(&different, false, &cancel_during_compile),
            Err(FwError::Cancelled(_))
        ));

        // Same EOT, different token bytes. The phrase cannot be encoded.
        let other_model = Tokenizer::from_vocab(&hp(51864, 4), vec![b"!".to_vec()]);
        assert_eq!(other_model.eot, tk.eot);
        assert!(matches!(
            other_model.compiled_vocabulary(&request, false, &ok),
            Err(FwError::InvalidRequest(_))
        ));

        // Same token table, different EOT. A required text token is now special.
        let mut changed = tk.clone();
        changed.eot = 2;
        assert!(matches!(
            changed.compiled_vocabulary(&request, false, &ok),
            Err(FwError::InvalidRequest(_))
        ));
        assert!(Arc::ptr_eq(
            &first,
            &tk.compiled_vocabulary(&request, false, &ok).unwrap()
        ));
    }

    #[test]
    fn custom_vocabulary_bias_requires_an_emitted_text_prefix() {
        let tk = vocabulary_tokenizer();
        let trie = vocabulary(&["ZB45KCE", "carefreezer", "noise"], 2.0)
            .compile(&tk, &|| Ok(()))
            .unwrap();
        for history in [
            vec![],
            vec![0],
            vec![13],
            vec![tk.sot_prev],
            vec![4, tk.timestamp_begin],
        ] {
            let mut logits = vec![0.0; tk.vocab_size() as usize];
            assert!(
                !trie.apply(&tk, &history, &mut logits),
                "history {history:?}"
            );
            assert!(
                logits
                    .iter()
                    .all(|value| value.to_bits() == 0.0f32.to_bits())
            );
        }
        for prefix in [vec![1], vec![4], vec![tk.timestamp_begin, 1]] {
            let mut logits = vec![0.0; tk.vocab_size() as usize];
            assert!(trie.apply(&tk, &prefix, &mut logits));
            assert_eq!(logits[2], 2.0);
            assert_eq!(logits[3], 0.0);
            assert_eq!(logits[tk.eot as usize], 0.0);
        }
        let mut logits = vec![0.0; tk.vocab_size() as usize];
        assert!(trie.apply(&tk, &[4, 2], &mut logits));
        assert_eq!(logits[3], 2.0);
        let mut completed = vec![0.0; logits.len()];
        assert!(!trie.apply(&tk, &[4, 2, 3], &mut completed));
    }

    #[test]
    fn custom_vocabulary_does_not_match_inside_an_unrelated_word() {
        let tk = vocabulary_tokenizer();
        let trie = vocabulary(&["freezer"], 2.0)
            .compile(&tk, &|| Ok(()))
            .unwrap();
        let mut logits = vec![0.0; tk.vocab_size() as usize];
        assert!(!trie.apply(&tk, &[15, 16], &mut logits)); // "carefree", not "free" at a boundary
        assert!(trie.apply(&tk, &[15, 18], &mut logits)); // "care free"
        assert_eq!(logits[17], 2.0);
        let mut after_punctuation = vec![0.0; logits.len()];
        assert!(trie.apply(&tk, &[23, 16], &mut after_punctuation));
        assert_eq!(after_punctuation[17], 2.0);
    }

    #[test]
    fn custom_vocabulary_accepts_alternate_english_model_pieces_at_text_boundaries() {
        // Real tiny.en / GPT-2 token ids. " Emerson" normally occupies a
        // single token, but the model can also emit " Em" then "erson".
        let mut pieces = vec![Vec::new(); 51864];
        for (id, bytes) in [
            (12, "-"),
            (17, "2"),
            (19, "4"),
            (49, "R"),
            (220, " "),
            (795, " em"),
            (882, "erson"),
            (1559, "son"),
            (2295, " Em"),
            (9634, " Tech"),
            (13752, "MT"),
            (19308, " MT"),
            (21943, "foo"),
            (31115, "448"),
            (32779, "Emer"),
            (40149, "482"),
            (41886, " Emerson"),
        ] {
            pieces[id] = bytes.as_bytes().to_vec();
        }
        let tk = Tokenizer::from_vocab(&hp(51864, 4), pieces);
        assert_eq!(tk.encode(" Emerson"), [41886]);
        assert_eq!(tk.encode(" MTR-4482"), [19308, 49, 12, 31115, 17]);
        let trie = vocabulary(&["Emerson", "Emerson Tech", "MTR-4482"], 2.0)
            .compile(&tk, &|| Ok(()))
            .unwrap();
        let boosted = |history: &[i32]| {
            let mut logits = vec![0.0; 51864];
            trie.apply(&tk, history, &mut logits);
            logits
                .iter()
                .enumerate()
                .filter_map(|(id, &score)| {
                    assert!(score == 0.0 || score == 2.0);
                    (score > 0.0).then_some(id)
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(boosted(&[2295]), [882]); // Em -> erson (two phrases, one bonus)
        assert_eq!(boosted(&[2295, 882]), [9634]); // same bytes as the single model token
        assert_eq!(boosted(&[41886]), [9634]); // canonical path stays intact
        assert_eq!(boosted(&[19308, 49, 12, 19]), [40149]); // MTR-4 -> 482
        assert_eq!(boosted(&[19308, 49, 12, 31115]), [17]); // MTR-448 -> 2
        for history in [
            &[][..],
            &[220],
            &[795],
            &[21943, 13752],
            &[2295, tk.timestamp_begin],
        ] {
            assert!(boosted(history).is_empty(), "{history:?}");
        }
    }

    #[test]
    fn custom_vocabulary_overlap_and_duplicate_phrases_never_stack_bias() {
        let tk = vocabulary_tokenizer();
        let trie = vocabulary(&["alpha beta", "alpha alpha beta", "alpha beta"], 2.0)
            .compile(&tk, &|| Ok(()))
            .unwrap();
        let mut logits = vec![0.0; tk.vocab_size() as usize];
        assert!(trie.apply(&tk, &[10, 10], &mut logits));
        assert_eq!(
            logits[12], 2.0,
            "two overlapping prefixes still add only one bonus"
        );
        let mut completed = vec![0.0; logits.len()];
        assert!(!trie.apply(&tk, &[10, 10, 12], &mut completed));
    }

    #[test]
    fn custom_vocabulary_handles_utf8_fragments_and_never_revives_masked_logits() {
        let tk = vocabulary_tokenizer();
        let trie = vocabulary(&["café"], 2.0).compile(&tk, &|| Ok(())).unwrap();
        assert_eq!(tk.encode(" café"), vec![22, 20, 21]);
        let mut logits = vec![0.0; tk.vocab_size() as usize];
        assert!(trie.apply(&tk, &[22, 20], &mut logits));
        assert_eq!(logits[21], 2.0);
        for blocked in [f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
            let mut masked = vec![0.0; logits.len()];
            masked[21] = blocked;
            assert!(!trie.apply(&tk, &[22, 20], &mut masked));
            assert_eq!(masked[21].to_bits(), blocked.to_bits());
        }
        let zero = vocabulary(&["café"], 0.0).compile(&tk, &|| Ok(())).unwrap();
        let before: Vec<_> = logits.iter().map(|value| value.to_bits()).collect();
        assert!(!zero.apply(&tk, &[22, 20], &mut logits));
        assert_eq!(
            logits
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            before
        );
    }

    #[test]
    fn decode_joins_bytes_and_handles_split_utf8() {
        let tk = Tokenizer::from_vocab(&hp(51864, 4), synthetic_vocab(51864));
        // Tokens 3+4 reassemble the emoji that was split mid-character.
        assert_eq!(tk.decode(&[0, 1, 2, 3, 4, 6]), "Hello world😀!");
    }

    #[test]
    fn decode_lossy_replaces_orphan_byte() {
        let tk = Tokenizer::from_vocab(&hp(51864, 4), synthetic_vocab(51864));
        // Token 5 is a lone 0xFF, which is invalid UTF-8 -> U+FFFD.
        let out = tk.decode(&[0, 1, 5]);
        assert_eq!(out, "Hello\u{FFFD}");
    }

    #[test]
    fn decode_skips_special_tokens() {
        let tk = Tokenizer::from_vocab(&hp(51864, 4), synthetic_vocab(51864));
        // eot/sot contribute nothing to decoded text.
        assert_eq!(tk.decode(&[tk.sot, 0, 1, tk.eot]), "Hello");
    }

    // ----- Special-id derivation, both model families -----
    //
    // English-only (n_vocab = 51864): NOT multilingual (< 51865), so no shift
    // is applied; ids equal whisper.cpp's struct defaults (whisper.cpp 439-449).
    #[test]
    fn special_ids_english_only_51864() {
        let tk = Tokenizer::from_vocab(&hp(51864, 4), synthetic_vocab(51864));
        assert_eq!(tk.eot, 50256, "whisper.cpp:439 token_eot base");
        assert_eq!(tk.sot, 50257, "whisper.cpp:440 token_sot base");
        assert_eq!(tk.translate, 50357, "whisper.cpp:442");
        assert_eq!(tk.transcribe, 50358, "whisper.cpp:443");
        assert_eq!(tk.solm, 50359, "whisper.cpp:445");
        assert_eq!(tk.sot_prev, 50360, "whisper.cpp:446 token_prev");
        assert_eq!(tk.no_speech, 50361, "whisper.cpp:447 token_nosp");
        assert_eq!(tk.no_timestamps, 50362, "whisper.cpp:448 token_not");
        assert_eq!(tk.timestamp_begin, 50363, "whisper.cpp:449 token_beg");
        assert!(!tk.is_multilingual());
    }

    // Multilingual v3 (n_vocab = 51866): multilingual (>= 51865).
    //   num_languages = 51866 - 51765 - 1 = 100   (whisper.cpp:456)
    //   dt = num_languages - 98 = 2               (whisper.cpp:1630)
    //   eot = 50256 + 1 = 50257                   (whisper.cpp:1626)
    //   sot = 50257 + 1 = 50258                   (whisper.cpp:1627)
    //   translate  = 50357 + 2 = 50359            (whisper.cpp:1632)
    //   transcribe = 50358 + 2 = 50360            (whisper.cpp:1633)
    //   solm       = 50359 + 2 = 50361            (whisper.cpp:1634)
    //   prev       = 50360 + 2 = 50362            (whisper.cpp:1635)
    //   nosp       = 50361 + 2 = 50363            (whisper.cpp:1636)
    //   not        = 50362 + 2 = 50364            (whisper.cpp:1637)
    //   beg        = 50363 + 2 = 50365            (whisper.cpp:1638)
    //   lang base  = sot + 1 = 50259              (whisper.cpp:4248)
    #[test]
    fn special_ids_multilingual_v3_51866() {
        let tk = Tokenizer::from_vocab(&hp(51866, 32), synthetic_vocab(51866));
        assert_eq!(tk.num_languages(), 100);
        assert_eq!(tk.eot, 50257);
        assert_eq!(tk.sot, 50258);
        assert_eq!(tk.translate, 50359);
        assert_eq!(tk.transcribe, 50360);
        assert_eq!(tk.solm, 50361);
        assert_eq!(tk.sot_prev, 50362);
        assert_eq!(tk.no_speech, 50363);
        assert_eq!(tk.no_timestamps, 50364);
        assert_eq!(tk.timestamp_begin, 50365);
        // Language layout: en is sot+1, the base of the language block.
        assert_eq!(tk.language_token("en"), Some(50259));
        assert_eq!(tk.language_token("zh"), Some(50260));
        assert_eq!(tk.language_token("yue"), Some(50259 + 99));
        assert!(tk.is_multilingual());
    }

    #[test]
    fn native_language_request_resolves_auto_and_all_supported_codes() {
        for (n_vocab, n_languages) in [(51865, 99), (51866, 100)] {
            let tk = Tokenizer::from_vocab(&hp(n_vocab, 4), synthetic_vocab(n_vocab));
            assert_eq!(tk.resolve_decode_language(None).unwrap(), None);
            assert_eq!(tk.resolve_decode_language(Some("auto")).unwrap(), None);
            for &(code, id, _) in LANGUAGES {
                if id < n_languages {
                    let resolved = tk.resolve_decode_language(Some(code)).unwrap();
                    assert_eq!(resolved, Some(code));
                    assert_eq!(tk.language_token(resolved.unwrap()), Some(tk.sot + 1 + id));
                } else {
                    assert!(matches!(
                        tk.resolve_decode_language(Some(code)),
                        Err(FwError::Unsupported(_))
                    ));
                }
            }
        }
    }

    #[test]
    fn native_language_request_rejects_unknown_codes_without_english_fallback() {
        for n_vocab in [51864, 51865, 51866] {
            let tk = Tokenizer::from_vocab(&hp(n_vocab, 4), synthetic_vocab(n_vocab));
            // The request contract takes codes, not names, locale tags, or
            // implicit normalization rules. Reject them deterministically.
            for language in ["", "xx", "english", "EN", " en", "en-US", "en\n", "日本語"] {
                assert!(
                    matches!(
                        tk.resolve_decode_language(Some(language)),
                        Err(FwError::InvalidRequest(_))
                    ),
                    "{language:?} must not become an English decode"
                );
            }
        }
    }

    #[test]
    fn native_language_request_preserves_english_only_model_semantics() {
        let tk = Tokenizer::from_vocab(&hp(51864, 4), synthetic_vocab(51864));
        for language in [None, Some("auto"), Some("en"), Some("es"), Some("yue")] {
            let resolved = tk.resolve_decode_language(language).unwrap();
            assert_eq!(resolved, Some("en"));
            assert_eq!(tk.sot_sequence(resolved, false, true), vec![tk.sot]);
            assert_eq!(
                tk.sot_sequence(resolved, true, false),
                vec![tk.sot, tk.no_timestamps]
            );
        }
    }

    #[test]
    fn timestamp_helpers() {
        let tk = Tokenizer::from_vocab(&hp(51866, 32), synthetic_vocab(51866));
        assert!(!tk.is_timestamp(tk.timestamp_begin - 1));
        assert!(tk.is_timestamp(tk.timestamp_begin));
        assert!((tk.timestamp_sec(tk.timestamp_begin) - 0.0).abs() < 1e-6);
        assert!((tk.timestamp_sec(tk.timestamp_begin + 100) - 2.0).abs() < 1e-6);
        assert!((tk.timestamp_sec(tk.timestamp_begin + 1) - 0.02).abs() < 1e-6);
    }

    #[test]
    fn sot_sequence_english_only_has_no_lang_or_task() {
        let tk = Tokenizer::from_vocab(&hp(51864, 4), synthetic_vocab(51864));
        // No language/task tokens for English-only models.
        assert_eq!(tk.sot_sequence(None, false, true), vec![tk.sot]);
        assert_eq!(
            tk.sot_sequence(None, false, false),
            vec![tk.sot, tk.no_timestamps]
        );
        // language/translate flags are ignored for english-only.
        assert_eq!(tk.sot_sequence(Some("fr"), true, true), vec![tk.sot]);
        assert_eq!(tk.language_token("en"), None);
    }

    #[test]
    fn sot_sequence_multilingual_layout() {
        let tk = Tokenizer::from_vocab(&hp(51866, 32), synthetic_vocab(51866));
        let en = tk.language_token("en").unwrap();
        assert_eq!(
            tk.sot_sequence(Some("en"), false, true),
            vec![tk.sot, en, tk.transcribe]
        );
        assert_eq!(
            tk.sot_sequence(Some("en"), true, false),
            vec![tk.sot, en, tk.translate, tk.no_timestamps]
        );
        // None defaults to english.
        assert_eq!(
            tk.sot_sequence(None, false, true),
            vec![tk.sot, en, tk.transcribe]
        );
        // Unknown language falls back to english (whisper_lang_id default).
        assert_eq!(
            tk.sot_sequence(Some("xx"), false, true),
            vec![tk.sot, en, tk.transcribe]
        );
    }

    #[test]
    fn decode_with_special_renders_bracketed_forms() {
        let tk = Tokenizer::from_vocab(&hp(51866, 32), synthetic_vocab(51866));
        let s = tk.decode_with_special(&[
            tk.sot,
            tk.language_token("en").unwrap(),
            tk.transcribe,
            0,
            1,
            tk.timestamp_begin,
            tk.timestamp_begin + 50,
            tk.eot,
        ]);
        assert_eq!(
            s,
            "[_SOT_][_LANG_en][_TRANSCRIBE_]Hello[_BEG_][_TT_50][_EOT_]"
        );
    }

    #[test]
    fn non_speech_set_matches_symbols() {
        // Build a vocab where a couple of non-speech symbols are present.
        let mut v = synthetic_vocab(51864);
        v[10] = b"\"".to_vec(); // bare quote
        v[11] = b" (".to_vec(); // space-prefixed paren
        v[12] = b" -".to_vec(); // special hyphen case
        v[13] = b"\"".to_vec(); // duplicate: first matching id wins
        v[14] = Vec::new(); // empty entries cannot match a suppress pattern
        let tk = Tokenizer::from_vocab(&hp(51864, 4), v);
        let ns = tk.non_speech_tokens();
        assert!(ns.contains(&10), "bare quote suppressed");
        assert!(ns.contains(&11), "space-prefixed paren suppressed");
        assert!(ns.contains(&12), "space-hyphen suppressed");
        assert!(!ns.contains(&13), "duplicate token id is not added");
        // Sorted and de-duplicated.
        let mut sorted = ns.to_vec();
        sorted.sort_unstable();
        assert_eq!(ns, sorted.as_slice());
    }

    // ----- Gated test against a real tiny.en model -----

    /// Minimal self-contained ggml reader: magic + 11 hparams + filterbank
    /// (skipped) + vocab. Independent of the `ggml` module being written in
    /// parallel. Returns `(hparams, vocab_tokens)`.
    fn read_tiny_en_vocab(path: &std::path::Path) -> Option<(WhisperHParams, Vec<Vec<u8>>)> {
        let mut f = std::fs::File::open(path).ok()?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).ok()?;
        let mut pos = 0usize;
        let read_u32 = |pos: &mut usize| -> Option<u32> {
            let b = buf.get(*pos..*pos + 4)?;
            *pos += 4;
            Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        };
        let magic = read_u32(&mut pos)?;
        assert_eq!(magic, 0x6767_6d6c, "ggml magic");
        let n_vocab = read_u32(&mut pos)? as i32;
        let n_audio_ctx = read_u32(&mut pos)? as i32;
        let n_audio_state = read_u32(&mut pos)? as i32;
        let n_audio_head = read_u32(&mut pos)? as i32;
        let n_audio_layer = read_u32(&mut pos)? as i32;
        let n_text_ctx = read_u32(&mut pos)? as i32;
        let n_text_state = read_u32(&mut pos)? as i32;
        let n_text_head = read_u32(&mut pos)? as i32;
        let n_text_layer = read_u32(&mut pos)? as i32;
        let n_mels = read_u32(&mut pos)? as i32;
        let ftype = read_u32(&mut pos)? as i32;
        // mel filters: n_mel, n_fft, then n_mel*n_fft f32 values (skipped).
        let f_n_mel = read_u32(&mut pos)? as usize;
        let f_n_fft = read_u32(&mut pos)? as usize;
        pos += f_n_mel * f_n_fft * 4;
        // vocab
        let vsize = read_u32(&mut pos)? as usize;
        let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(vsize);
        for _ in 0..vsize {
            let len = read_u32(&mut pos)? as usize;
            let bytes = buf.get(pos..pos + len)?.to_vec();
            pos += len;
            tokens.push(bytes);
        }
        let hparams = WhisperHParams {
            n_vocab,
            n_audio_ctx,
            n_audio_state,
            n_audio_head,
            n_audio_layer,
            n_text_ctx,
            n_text_state,
            n_text_head,
            n_text_layer,
            n_mels,
            ftype,
        };
        Some((hparams, tokens))
    }

    #[test]
    fn gated_tiny_en_vocab() {
        let Some(path) = super::super::find_model_file("tiny.en") else {
            eprintln!("skipping gated_tiny_en_vocab: tiny.en model not found");
            return;
        };
        let Some((hparams, tokens)) = read_tiny_en_vocab(&path) else {
            panic!("failed to read tiny.en vocab from {}", path.display());
        };
        let tk = Tokenizer::from_vocab(&hparams, tokens);

        // English-only model.
        assert!(!tk.is_multilingual(), "tiny.en is English-only");
        assert_eq!(tk.eot, 50256);
        assert_eq!(tk.sot, 50257);
        assert_eq!(tk.timestamp_begin, 50363);

        // A common token " the" exists in the GPT-2 byte-level vocab.
        let has_the = (0..tk.vocab_size()).any(|id| tk.token_bytes(id) == Some(b" the".as_slice()));
        assert!(has_the, "vocab should contain a ' the' token");

        // Timestamp arithmetic on the real model.
        assert!((tk.timestamp_sec(tk.timestamp_begin) - 0.0).abs() < 1e-6);
        assert!((tk.timestamp_sec(tk.timestamp_begin + 100) - 2.0).abs() < 1e-6);

        // English-only sot sequence is just [sot] (no lang/task tokens).
        assert_eq!(tk.sot_sequence(None, false, true), vec![tk.sot]);

        // language_token returns None for English-only models.
        assert_eq!(tk.language_token("en"), None);
    }
}
