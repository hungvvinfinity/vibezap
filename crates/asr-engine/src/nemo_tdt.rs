//! NVIDIA NeMo Parakeet TDT (Token-and-Duration Transducer) ONNX engine.
//!
//! Implements the `sherpa-onnx` `nemo_transducer` format for models such as
//! Parakeet TDT 110M INT8 (`encoder.int8.onnx`, `decoder.int8.onnx`,
//! `joiner.int8.onnx`, and `tokens.txt`), including stateful LSTM prediction
//! decoding and `DecodeOneTDT` greedy search with duration frame skipping.

use anyhow::{anyhow, bail, Context, Result};
use ndarray::{s, Array2, Array3, ArrayD, ArrayView2};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::{DynValue, Tensor, TensorElementType, TensorRef, ValueType};
use std::fs;
use std::path::Path;

use crate::decoder::MIN_ENCODER_FRAMES;
use crate::models::ModelPaths;

const DEFAULT_VOCAB_SIZE: usize = 1025;
const DEFAULT_PRED_RNN_LAYERS: usize = 2;
const DEFAULT_PRED_HIDDEN: usize = 640;
const DEFAULT_DECODER_STATE_DIM: usize = 640;
const DEFAULT_SUBSAMPLING_FACTOR: usize = 8;
const DEFAULT_FEAT_DIM: usize = 80;
const MAX_TOKENS_PER_FRAME: usize = 5;

/// Vocabulary loader and SentencePiece detokenizer for NeMo TDT `tokens.txt`.
///
/// Unlike Zipformer vocabularies (which reserve IDs `0..=2` for blank/sos/unk),
/// NeMo `tokens.txt` places `<unk>` at `0`, real subwords at `1..`, and `<blk>`
/// at `vocab_size - 1`. Only `blank_id`, out-of-range IDs, and `<...>` special
/// tags (excluding `<0xXX>` byte fallback tokens) are skipped during detokenization.
#[derive(Debug, Clone)]
pub struct NemoTokenVocab {
    tokens: Vec<String>,
}

impl NemoTokenVocab {
    /// Parses a sherpa-onnx `tokens.txt` (`<piece> <id>` per line) from disk.
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed to read tokens file {}", path.display()))?;
        Self::from_str(&content)
    }

    /// Parses `<piece> <id>` lines from in-memory text.
    pub fn from_str(content: &str) -> Result<Self> {
        let mut entries: Vec<(usize, String)> = Vec::new();
        let mut max_id = 0usize;

        for (line_no, raw_line) in content.lines().enumerate() {
            let line = raw_line.trim_end_matches('\r');
            if line.is_empty() {
                continue;
            }
            let (piece, id_str) = line.rsplit_once(' ').with_context(|| {
                format!("malformed line {} in tokens.txt: {:?}", line_no + 1, line)
            })?;
            let id: usize = id_str.trim().parse().with_context(|| {
                format!("invalid token id on line {}: {:?}", line_no + 1, id_str)
            })?;
            max_id = max_id.max(id);
            entries.push((id, piece.to_string()));
        }

        if entries.is_empty() {
            bail!("tokens.txt is empty");
        }

        let mut tokens = vec![String::new(); max_id + 1];
        for (id, piece) in entries {
            tokens[id] = piece;
        }
        Ok(Self { tokens })
    }

    /// Returns the number of token slots in the vocabulary.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Returns `true` if the vocabulary has no entries.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Decodes emitted TDT token IDs into UTF-8 text, resolving `▁` and `<0xXX>` bytes.
    pub fn decode_ids(&self, ids: &[i64], blank_id: i64) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 || id == blank_id {
                continue;
            }
            let Some(piece) = self.tokens.get(id as usize) else {
                continue;
            };
            if piece.is_empty() || is_special_tag(piece) {
                continue;
            }
            if let Some(byte_val) = parse_byte_token(piece) {
                bytes.push(byte_val);
                continue;
            }
            for ch in piece.chars() {
                if ch == '\u{2581}' {
                    bytes.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }
}

fn is_special_tag(piece: &str) -> bool {
    piece.starts_with('<') && piece.ends_with('>') && parse_byte_token(piece).is_none()
}

fn parse_byte_token(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Metadata parsed from a NeMo TDT encoder ONNX model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NemoEncoderMetadata {
    /// Total token vocabulary size including blank (`metadata.vocab_size + 1`, default `1025`).
    pub vocab_size: usize,
    /// Number of LSTM layers in the prediction network (default `2`).
    pub pred_rnn_layers: usize,
    /// Prediction network hidden dimension (default `640`).
    pub pred_hidden: usize,
    /// Decoder LSTM state hidden dimension (default `640`, or `pred_hidden` when omitted).
    pub decoder_state_dim: usize,
    /// Feature normalization mode (`"per_feature"` or `""`).
    pub normalize_type: String,
    /// Encoder temporal subsampling factor (default `8`).
    pub subsampling_factor: usize,
    /// Expected acoustic feature dimension (default `80`).
    pub feat_dim: usize,
}

impl Default for NemoEncoderMetadata {
    fn default() -> Self {
        Self {
            vocab_size: DEFAULT_VOCAB_SIZE,
            pred_rnn_layers: DEFAULT_PRED_RNN_LAYERS,
            pred_hidden: DEFAULT_PRED_HIDDEN,
            decoder_state_dim: DEFAULT_DECODER_STATE_DIM,
            normalize_type: String::new(),
            subsampling_factor: DEFAULT_SUBSAMPLING_FACTOR,
            feat_dim: DEFAULT_FEAT_DIM,
        }
    }
}

impl NemoEncoderMetadata {
    fn from_session(encoder: &Session) -> Self {
        let Ok(meta) = encoder.metadata() else {
            return Self::default();
        };
        Self::from_lookup(|key| meta.custom(key))
    }

    #[cfg(test)]
    fn from_map(map: &std::collections::HashMap<String, String>) -> Self {
        Self::from_lookup(|key| map.get(key).cloned())
    }

    fn from_lookup(mut get: impl FnMut(&str) -> Option<String>) -> Self {
        // NeMo stores vocab_size without the blank symbol; sherpa-onnx increments by 1.
        let vocab_size = parse_positive_usize(get("vocab_size").as_deref())
            .map(|v| v + 1)
            .unwrap_or(DEFAULT_VOCAB_SIZE);
        let pred_rnn_layers = parse_positive_usize(get("pred_rnn_layers").as_deref())
            .unwrap_or(DEFAULT_PRED_RNN_LAYERS);
        let pred_hidden =
            parse_positive_usize(get("pred_hidden").as_deref()).unwrap_or(DEFAULT_PRED_HIDDEN);
        let decoder_state_dim = parse_positive_usize(get("decoder_state_dim").as_deref())
            .unwrap_or(pred_hidden);
        let normalize_type = match get("normalize_type").as_deref().map(str::trim) {
            Some("NA") | None => String::new(),
            Some(s) => s.to_string(),
        };
        let subsampling_factor = parse_positive_usize(get("subsampling_factor").as_deref())
            .unwrap_or(DEFAULT_SUBSAMPLING_FACTOR);
        let feat_dim =
            parse_positive_usize(get("feat_dim").as_deref()).unwrap_or(DEFAULT_FEAT_DIM);

        Self {
            vocab_size,
            pred_rnn_layers,
            pred_hidden,
            decoder_state_dim,
            normalize_type,
            subsampling_factor,
            feat_dim,
        }
    }

    /// Returns the blank token ID (`vocab_size - 1`).
    pub fn blank_id(&self) -> i64 {
        self.vocab_size.saturating_sub(1) as i64
    }
}

fn parse_positive_usize(raw: Option<&str>) -> Option<usize> {
    raw.and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
}

/// Loaded NVIDIA NeMo Parakeet TDT ONNX model (`encoder`, `decoder`, `joiner`, `tokens.txt`).
pub struct NemoTdtModel {
    encoder: Session,
    decoder: Session,
    joiner: Session,
    vocab: NemoTokenVocab,
    meta: NemoEncoderMetadata,
    encoder_len_is_i32: bool,
    decoder_targets_is_i32: bool,
    decoder_len_is_i32: bool,
    expected_enc_dim: Option<usize>,
    encoder_static_channel_first: Option<bool>,
}

impl NemoTdtModel {
    /// Loads encoder, decoder, joiner ONNX sessions and `tokens.txt` from `paths`.
    pub fn load(env: &Environment, paths: &ModelPaths, intra_threads: usize) -> Result<Self> {
        let encoder = build_session(env, &paths.encoder, intra_threads)
            .with_context(|| format!("failed to load encoder {}", paths.encoder.display()))?;
        let decoder = build_session(env, &paths.decoder, intra_threads)
            .with_context(|| format!("failed to load decoder {}", paths.decoder.display()))?;
        let joiner = build_session(env, &paths.joiner, intra_threads)
            .with_context(|| format!("failed to load joiner {}", paths.joiner.display()))?;
        let vocab = NemoTokenVocab::from_file(&paths.tokens)?;

        let meta = NemoEncoderMetadata::from_session(&encoder);
        if meta.vocab_size < 2 {
            bail!("invalid NeMo TDT vocab_size: {}", meta.vocab_size);
        }

        let encoder_len_is_i32 = input_is_i32(&encoder, 1)?;
        let decoder_targets_is_i32 = input_is_i32(&decoder, 0)?;
        let decoder_len_is_i32 = input_is_i32(&decoder, 1)?;

        let encoder_static_channel_first = detect_static_channel_first(&encoder);
        let expected_enc_dim = detect_expected_enc_dim(&joiner, &encoder);

        if let Some(out_dim) = detect_joiner_output_dim(&joiner) {
            if out_dim <= meta.vocab_size {
                bail!(
                    "joiner output dim {} must exceed vocab_size {} for TDT duration logits",
                    out_dim,
                    meta.vocab_size
                );
            }
        }

        Ok(Self {
            encoder,
            decoder,
            joiner,
            vocab,
            meta,
            encoder_len_is_i32,
            decoder_targets_is_i32,
            decoder_len_is_i32,
            expected_enc_dim,
            encoder_static_channel_first,
        })
    }

    /// Convenience loader for a directory containing `encoder.int8.onnx`,
    /// `decoder.int8.onnx`, `joiner.int8.onnx`, and `tokens.txt`.
    pub fn load_from_dir(env: &Environment, dir: &Path, intra_threads: usize) -> Result<Self> {
        let paths = ModelPaths {
            encoder: dir.join("encoder.int8.onnx"),
            decoder: dir.join("decoder.int8.onnx"),
            joiner: dir.join("joiner.int8.onnx"),
            tokens: dir.join("tokens.txt"),
        };
        Self::load(env, &paths, intra_threads)
    }

    /// Returns the parsed encoder metadata for this model.
    pub fn metadata(&self) -> &NemoEncoderMetadata {
        &self.meta
    }

    /// Returns the loaded token vocabulary.
    pub fn vocab(&self) -> &NemoTokenVocab {
        &self.vocab
    }

    /// Runs encoder + `DecodeOneTDT` greedy search on `[T, feat_dim]` fbank features.
    ///
    /// Applies per-feature normalization when `normalize_type == "per_feature"`,
    /// transposes `[T, C]` to `[1, C, T]` for the NeMo encoder, executes the
    /// stateful LSTM decoder and TDT joiner loop, and detokenizes emitted IDs.
    pub fn transcribe_features(&mut self, features: ArrayView2<f32>) -> Result<String> {
        let num_frames = features.nrows();
        let feat_dim = features.ncols();
        if num_frames < MIN_ENCODER_FRAMES || feat_dim == 0 {
            return Ok(String::new());
        }

        // NeMo FastConformer encoder expects audio_signal of shape [1, C, T].
        let audio_signal: Array3<f32> = if self.meta.normalize_type == "per_feature" {
            let normalized = normalize_per_feature(features);
            normalized
                .t()
                .as_standard_layout()
                .into_owned()
                .into_shape_with_order((1, feat_dim, num_frames))
                .context("failed to reshape transposed features to [1, C, T]")?
        } else {
            features
                .t()
                .as_standard_layout()
                .into_owned()
                .into_shape_with_order((1, feat_dim, num_frames))
                .context("failed to reshape transposed features to [1, C, T]")?
        };

        let (encoder_out, encoded_len_hint) = {
            let audio_val = TensorRef::from_array_view(audio_signal.view())?;
            let len_val = make_int_tensor(&[num_frames as i64], &[1], self.encoder_len_is_i32)?;
            let enc_outputs = self.encoder.run(ort::inputs![audio_val, len_val])?;
            if enc_outputs.len() < 2 {
                bail!("encoder returned {} outputs, expected 2", enc_outputs.len());
            }

            let enc_out = enc_outputs[0]
                .try_extract_array::<f32>()
                .context("failed to extract encoder_out")?
                .to_owned();
            let len_hint =
                extract_first_int(&enc_outputs[1]).map(|v| v.max(0) as usize);
            (enc_out, len_hint)
        };

        let layout = resolve_encoder_layout(
            encoder_out.shape(),
            encoded_len_hint,
            self.expected_enc_dim,
            self.encoder_static_channel_first,
        )?;
        if layout.t_out == 0 {
            return Ok(String::new());
        }

        let blank_id = self.meta.blank_id();
        let init_s1 = Array3::<f32>::zeros((
            self.meta.pred_rnn_layers,
            1,
            self.meta.decoder_state_dim,
        ))
        .into_dyn();
        let init_s2 = Array3::<f32>::zeros((
            self.meta.pred_rnn_layers,
            1,
            self.meta.decoder_state_dim,
        ))
        .into_dyn();

        let decoder_state = run_nemo_decoder(
            &mut self.decoder,
            blank_id,
            &init_s1,
            &init_s2,
            self.decoder_targets_is_i32,
            self.decoder_len_is_i32,
        )?;

        let mut stepper = OrtTdtStepper {
            decoder: &mut self.decoder,
            joiner: &mut self.joiner,
            encoder_out: &encoder_out,
            layout,
            enc_frame: Array3::<f32>::zeros((1, layout.enc_dim, 1)),
            state: decoder_state,
            decoder_targets_is_i32: self.decoder_targets_is_i32,
            decoder_len_is_i32: self.decoder_len_is_i32,
        };

        let token_ids = decode_one_tdt(layout.t_out, self.meta.vocab_size, &mut stepper)?;
        Ok(self.vocab.decode_ids(&token_ids, blank_id))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EncoderLayout {
    is_channel_first: bool,
    enc_dim: usize,
    t_out: usize,
}

fn resolve_encoder_layout(
    enc_shape: &[usize],
    encoded_len_hint: Option<usize>,
    expected_enc_dim: Option<usize>,
    static_channel_first: Option<bool>,
) -> Result<EncoderLayout> {
    if enc_shape.len() != 3 || enc_shape[0] == 0 {
        bail!("unexpected encoder_out shape {enc_shape:?}, expected rank-3 [1, D, T] or [1, T, D]");
    }

    let is_channel_first = if let Some(cf) = static_channel_first {
        cf
    } else if let Some(d) = expected_enc_dim {
        if enc_shape[1] == d && enc_shape[2] != d {
            true
        } else if enc_shape[2] == d && enc_shape[1] != d {
            false
        } else {
            infer_channel_first_from_len(enc_shape, encoded_len_hint)
        }
    } else {
        infer_channel_first_from_len(enc_shape, encoded_len_hint)
    };

    let (enc_dim, raw_t_out) = if is_channel_first {
        (enc_shape[1], enc_shape[2])
    } else {
        (enc_shape[2], enc_shape[1])
    };

    if enc_dim == 0 {
        bail!("encoder_out has zero feature dimension: {enc_shape:?}");
    }

    let t_out = encoded_len_hint.unwrap_or(raw_t_out).min(raw_t_out);
    Ok(EncoderLayout {
        is_channel_first,
        enc_dim,
        t_out,
    })
}

fn infer_channel_first_from_len(enc_shape: &[usize], encoded_len_hint: Option<usize>) -> bool {
    if let Some(len) = encoded_len_hint {
        if enc_shape[2] >= len && enc_shape[1] != len {
            return true;
        }
        if enc_shape[1] >= len && enc_shape[2] != len {
            return false;
        }
    }
    true
}

struct DecoderState {
    decoder_out: ArrayD<f32>,
    states_1: ArrayD<f32>,
    states_2: ArrayD<f32>,
}

fn run_nemo_decoder(
    decoder: &mut Session,
    token: i64,
    states_1: &ArrayD<f32>,
    states_2: &ArrayD<f32>,
    targets_is_i32: bool,
    len_is_i32: bool,
) -> Result<DecoderState> {
    let targets = make_int_tensor(&[token], &[1, 1], targets_is_i32)?;
    let target_length = make_int_tensor(&[1], &[1], len_is_i32)?;
    let s1_ref = TensorRef::from_array_view(states_1.view())?;
    let s2_ref = TensorRef::from_array_view(states_2.view())?;

    let outputs = decoder.run(ort::inputs![targets, target_length, s1_ref, s2_ref])?;
    if outputs.len() < 4 {
        bail!(
            "NeMo decoder returned {} outputs, expected 4 (decoder_out, prednet_len, next_states_1, next_states_2)",
            outputs.len()
        );
    }

    let decoder_out = outputs[0]
        .try_extract_array::<f32>()
        .context("failed to extract decoder_out")?
        .to_owned();
    // outputs[1] is prednet_len (unused by greedy search)
    let next_states_1 = outputs[2]
        .try_extract_array::<f32>()
        .context("failed to extract next_states_1")?
        .to_owned();
    let next_states_2 = outputs[3]
        .try_extract_array::<f32>()
        .context("failed to extract next_states_2")?
        .to_owned();

    Ok(DecoderState {
        decoder_out,
        states_1: next_states_1,
        states_2: next_states_2,
    })
}

trait TdtStepper {
    fn run_joiner(&mut self, frame_idx: usize, logits_out: &mut Vec<f32>) -> Result<()>;
    fn step_decoder(&mut self, token: i64) -> Result<()>;
}

struct OrtTdtStepper<'a> {
    decoder: &'a mut Session,
    joiner: &'a mut Session,
    encoder_out: &'a ArrayD<f32>,
    layout: EncoderLayout,
    enc_frame: Array3<f32>,
    state: DecoderState,
    decoder_targets_is_i32: bool,
    decoder_len_is_i32: bool,
}

impl OrtTdtStepper<'_> {
    fn fill_encoder_frame(&mut self, frame_idx: usize) {
        let dest = self
            .enc_frame
            .as_slice_mut()
            .expect("contiguous [1, D, 1] buffer");
        if self.layout.is_channel_first {
            let col = self.encoder_out.slice(s![0, .., frame_idx]);
            for (d, &val) in dest.iter_mut().zip(col.iter()) {
                *d = val;
            }
        } else {
            let row = self.encoder_out.slice(s![0, frame_idx, ..]);
            for (d, &val) in dest.iter_mut().zip(row.iter()) {
                *d = val;
            }
        }
    }
}

impl TdtStepper for OrtTdtStepper<'_> {
    fn run_joiner(&mut self, frame_idx: usize, logits_out: &mut Vec<f32>) -> Result<()> {
        self.fill_encoder_frame(frame_idx);
        let enc_ref = TensorRef::from_array_view(self.enc_frame.view())?;
        let dec_ref = TensorRef::from_array_view(self.state.decoder_out.view())?;
        let outputs = self.joiner.run(ort::inputs![enc_ref, dec_ref])?;
        if outputs.len() == 0 {
            bail!("joiner returned 0 outputs");
        }
        let logits = outputs[0]
            .try_extract_array::<f32>()
            .context("failed to extract joiner logits")?;
        logits_out.clear();
        if let Some(slice) = logits.as_slice() {
            logits_out.extend_from_slice(slice);
        } else {
            logits_out.extend(logits.iter().copied());
        }
        Ok(())
    }

    fn step_decoder(&mut self, token: i64) -> Result<()> {
        self.state = run_nemo_decoder(
            self.decoder,
            token,
            &self.state.states_1,
            &self.state.states_2,
            self.decoder_targets_is_i32,
            self.decoder_len_is_i32,
        )?;
        Ok(())
    }
}

/// Executes `DecodeOneTDT` greedy search over `t_out` encoder frames.
fn decode_one_tdt<S: TdtStepper>(
    t_out: usize,
    vocab_size: usize,
    stepper: &mut S,
) -> Result<Vec<i64>> {
    if t_out == 0 || vocab_size == 0 {
        return Ok(Vec::new());
    }

    let blank_id = (vocab_size - 1) as i64;
    let mut tokens = Vec::new();
    let mut tokens_this_frame: usize = 0;
    let mut logits_buf = Vec::new();
    let mut t: usize = 0;

    while t < t_out {
        stepper.run_joiner(t, &mut logits_buf)?;

        if logits_buf.len() <= vocab_size {
            bail!(
                "TDT joiner output length {} must exceed vocab_size {} (missing duration logits)",
                logits_buf.len(),
                vocab_size
            );
        }

        let token_logits = &logits_buf[..vocab_size];
        let duration_logits = &logits_buf[vocab_size..];

        let y = argmax(token_logits) as i64;
        let mut skip = argmax(duration_logits);

        if y != blank_id {
            tokens.push(y);
            stepper.step_decoder(y)?;
            tokens_this_frame += 1;
        }

        if skip > 0 {
            tokens_this_frame = 0;
        }

        if tokens_this_frame >= MAX_TOKENS_PER_FRAME {
            tokens_this_frame = 0;
            skip = 1;
        }

        if y == blank_id && skip == 0 {
            tokens_this_frame = 0;
            skip = 1;
        }

        t += skip;
    }

    Ok(tokens)
}

fn argmax(values: &[f32]) -> usize {
    let mut best_idx = 0;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in values.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    best_idx
}

/// Applies NeMo `per_feature` mean/variance normalization along the time axis (`[T, C]`).
pub(crate) fn normalize_per_feature(features: ArrayView2<f32>) -> Array2<f32> {
    let num_frames = features.nrows();
    let feat_dim = features.ncols();
    let mut out = features.to_owned();
    if num_frames == 0 || feat_dim == 0 {
        return out;
    }

    let inv_n = 1.0_f64 / num_frames as f64;
    for col in 0..feat_dim {
        let mut sum = 0.0_f64;
        for row in 0..num_frames {
            sum += features[(row, col)] as f64;
        }
        let mean = sum * inv_n;

        let mut var_sum = 0.0_f64;
        for row in 0..num_frames {
            let diff = features[(row, col)] as f64 - mean;
            var_sum += diff * diff;
        }
        let std = (var_sum * inv_n).sqrt() as f32 + 1e-5_f32;
        let inv_std = 1.0_f32 / std;
        let mean_f32 = mean as f32;

        for row in 0..num_frames {
            out[(row, col)] = (features[(row, col)] - mean_f32) * inv_std;
        }
    }
    out
}

fn build_session(env: &Environment, model_path: &Path, intra_threads: usize) -> Result<Session> {
    let session = Session::builder(env)?
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| anyhow!("failed to set optimization level: {e}"))?
        .with_intra_threads(intra_threads.max(1))
        .map_err(|e| anyhow!("failed to set intra_threads: {e}"))?
        .commit_from_file(model_path)?;
    Ok(session)
}

fn input_is_i32(session: &Session, idx: usize) -> Result<bool> {
    let input = session
        .inputs()
        .get(idx)
        .ok_or_else(|| anyhow!("session missing input at index {idx}"))?;
    match input.dtype() {
        ValueType::Tensor {
            ty: TensorElementType::Int32,
            ..
        } => Ok(true),
        ValueType::Tensor {
            ty: TensorElementType::Int64,
            ..
        } => Ok(false),
        other => bail!("expected int32/int64 tensor for input {idx}, got {other:?}"),
    }
}

fn detect_static_channel_first(encoder: &Session) -> Option<bool> {
    let out = encoder.outputs().first()?;
    if let ValueType::Tensor { shape, .. } = out.dtype() {
        if shape.len() == 3 {
            if shape[1] > 0 && shape[2] <= 0 {
                return Some(true);
            }
            if shape[2] > 0 && shape[1] <= 0 {
                return Some(false);
            }
        }
    }
    None
}

fn detect_expected_enc_dim(joiner: &Session, encoder: &Session) -> Option<usize> {
    if let Some(inp) = joiner.inputs().first() {
        if let ValueType::Tensor { shape, .. } = inp.dtype() {
            if shape.len() == 3 && shape[1] > 0 {
                return Some(shape[1] as usize);
            }
        }
    }
    if let Some(out) = encoder.outputs().first() {
        if let ValueType::Tensor { shape, .. } = out.dtype() {
            if shape.len() == 3 {
                if shape[1] > 0 && shape[2] <= 0 {
                    return Some(shape[1] as usize);
                }
                if shape[2] > 0 && shape[1] <= 0 {
                    return Some(shape[2] as usize);
                }
            }
        }
    }
    None
}

fn detect_joiner_output_dim(joiner: &Session) -> Option<usize> {
    let out = joiner.outputs().first()?;
    if let ValueType::Tensor { shape, .. } = out.dtype() {
        if let Some(&last) = shape.last() {
            if last > 0 {
                return Some(last as usize);
            }
        }
    }
    None
}

fn make_int_tensor(values: &[i64], shape: &[usize], as_i32: bool) -> Result<DynValue> {
    if as_i32 {
        let data: Vec<i32> = values.iter().map(|&v| v as i32).collect();
        Ok(Tensor::from_array((shape.to_vec(), data))?.into_dyn())
    } else {
        Ok(Tensor::from_array((shape.to_vec(), values.to_vec()))?.into_dyn())
    }
}

fn extract_first_int(value: &DynValue) -> Option<i64> {
    if let Ok(arr) = value.try_extract_array::<i64>() {
        return arr.iter().next().copied();
    }
    if let Ok(arr) = value.try_extract_array::<i32>() {
        return arr.iter().next().map(|&v| v as i64);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct MockStepper {
        vocab_size: usize,
        num_durations: usize,
        /// Sequence of `(expected_frame_idx, token_id, skip_idx)` responses.
        script: Vec<(usize, usize, usize)>,
        cursor: usize,
        decoder_calls: Vec<i64>,
    }

    impl MockStepper {
        fn new(vocab_size: usize, num_durations: usize, script: Vec<(usize, usize, usize)>) -> Self {
            Self {
                vocab_size,
                num_durations,
                script,
                cursor: 0,
                decoder_calls: Vec::new(),
            }
        }
    }

    impl TdtStepper for MockStepper {
        fn run_joiner(&mut self, frame_idx: usize, logits_out: &mut Vec<f32>) -> Result<()> {
            let (expected_t, token_id, dur_idx) = self.script[self.cursor];
            assert_eq!(
                frame_idx, expected_t,
                "step {}: expected frame {expected_t}, got {frame_idx}",
                self.cursor
            );
            self.cursor += 1;

            logits_out.clear();
            logits_out.resize(self.vocab_size + self.num_durations, -10.0);
            logits_out[token_id] = 10.0;
            logits_out[self.vocab_size + dur_idx] = 10.0;
            Ok(())
        }

        fn step_decoder(&mut self, token: i64) -> Result<()> {
            self.decoder_calls.push(token);
            Ok(())
        }
    }

    #[test]
    fn metadata_defaults_and_custom_parsing() {
        let empty = HashMap::new();
        let defaults = NemoEncoderMetadata::from_map(&empty);
        assert_eq!(defaults.vocab_size, 1025);
        assert_eq!(defaults.pred_rnn_layers, 2);
        assert_eq!(defaults.pred_hidden, 640);
        assert_eq!(defaults.decoder_state_dim, 640);
        assert_eq!(defaults.blank_id(), 1024);

        let mut custom = HashMap::new();
        custom.insert("vocab_size".into(), "1024".into());
        custom.insert("pred_rnn_layers".into(), "3".into());
        custom.insert("pred_hidden".into(), "512".into());
        custom.insert("normalize_type".into(), "per_feature".into());
        let parsed = NemoEncoderMetadata::from_map(&custom);
        assert_eq!(parsed.vocab_size, 1025);
        assert_eq!(parsed.pred_rnn_layers, 3);
        assert_eq!(parsed.pred_hidden, 512);
        // decoder_state_dim falls back to pred_hidden when omitted
        assert_eq!(parsed.decoder_state_dim, 512);
        assert_eq!(parsed.normalize_type, "per_feature");

        custom.insert("decoder_state_dim".into(), "256".into());
        custom.insert("normalize_type".into(), "NA".into());
        let explicit = NemoEncoderMetadata::from_map(&custom);
        assert_eq!(explicit.decoder_state_dim, 256);
        assert_eq!(explicit.normalize_type, "");
    }

    #[test]
    fn vocab_decodes_ids_1_and_2_and_skips_blank_and_unk() {
        let sample = "\
<unk> 0
▁t 1
▁th 2
e 3
▁world 4
<0x21> 5
<blk> 6
";
        let vocab = NemoTokenVocab::from_str(sample).unwrap();
        assert_eq!(vocab.len(), 7);
        // Must NOT drop IDs 1 and 2 (unlike Zipformer's sos/unk IDs).
        let text = vocab.decode_ids(&[0, 2, 3, 6, 1, 4, 5, 6], 6);
        assert_eq!(text, "the t world!");
    }

    #[test]
    fn decode_one_tdt_handles_skips_blanks_and_max_tokens_per_frame() {
        let vocab_size = 10;
        let blank_id = 9;
        let num_durations = 5;
        let mut stepper = MockStepper::new(
            vocab_size,
            num_durations,
            vec![
                // t=0: emit 1 with skip=0, then emit 2 with skip=2 -> jumps to t=2
                (0, 1, 0),
                (0, 2, 2),
                // t=2: blank with skip=0 -> forced skip=1 -> t=3
                (2, blank_id, 0),
                // t=3: 5 emissions with skip=0 -> forced skip=1 on 5th -> t=4
                (3, 4, 0),
                (3, 5, 0),
                (3, 6, 0),
                (3, 7, 0),
                (3, 8, 0),
                // t=4: blank with skip=2 -> jumps past t_out=6
                (4, blank_id, 2),
            ],
        );

        let emitted = decode_one_tdt(6, vocab_size, &mut stepper).unwrap();
        assert_eq!(emitted, vec![1, 2, 4, 5, 6, 7, 8]);
        assert_eq!(stepper.decoder_calls, vec![1, 2, 4, 5, 6, 7, 8]);
        assert_eq!(stepper.cursor, 9);
    }

    #[test]
    fn decode_one_tdt_resets_frame_counter_on_nonzero_skip() {
        let vocab_size = 6;
        let mut stepper = MockStepper::new(
            vocab_size,
            5,
            vec![
                // 3 tokens at t=0, last has skip=1 -> resets tokens_this_frame before t=1
                (0, 1, 0),
                (0, 2, 0),
                (0, 3, 1),
                // Should still allow 5 tokens at t=1 (not prematurely capped at 2)
                (1, 1, 0),
                (1, 2, 0),
                (1, 3, 0),
                (1, 4, 0),
                (1, 0, 0),
                // t=2: blank skip=1 -> done
                (2, 5, 1),
            ],
        );

        let emitted = decode_one_tdt(3, vocab_size, &mut stepper).unwrap();
        assert_eq!(emitted, vec![1, 2, 3, 1, 2, 3, 4, 0]);
        assert_eq!(stepper.cursor, 9);
    }

    #[test]
    fn decode_one_tdt_rejects_missing_duration_logits() {
        struct ShortStepper(usize);
        impl TdtStepper for ShortStepper {
            fn run_joiner(&mut self, _t: usize, out: &mut Vec<f32>) -> Result<()> {
                out.clear();
                out.resize(self.0, 0.0);
                Ok(())
            }
            fn step_decoder(&mut self, _token: i64) -> Result<()> {
                Ok(())
            }
        }

        let mut short = ShortStepper(1025);
        assert!(decode_one_tdt(2, 1025, &mut short).is_err());
        assert!(decode_one_tdt(0, 1025, &mut short).unwrap().is_empty());
    }

    #[test]
    fn resolve_encoder_layout_handles_channel_first_and_time_first() {
        // Standard NeMo [1, D=512, T_out=38]
        let cf = resolve_encoder_layout(&[1, 512, 38], Some(35), Some(512), Some(true)).unwrap();
        assert_eq!(
            cf,
            EncoderLayout {
                is_channel_first: true,
                enc_dim: 512,
                t_out: 35,
            }
        );

        // Alternative [1, T_out=38, D=512]
        let tf = resolve_encoder_layout(&[1, 38, 512], Some(35), Some(512), None).unwrap();
        assert_eq!(
            tf,
            EncoderLayout {
                is_channel_first: false,
                enc_dim: 512,
                t_out: 35,
            }
        );

        // Disambiguates using encoded_lengths when expected_enc_dim is unknown
        let inferred = resolve_encoder_layout(&[1, 20, 512], Some(20), None, None).unwrap();
        assert!(!inferred.is_channel_first);
        assert_eq!(inferred.enc_dim, 512);
        assert_eq!(inferred.t_out, 20);
    }

    #[test]
    fn normalize_per_feature_zero_mean_unit_variance() {
        let feats = ndarray::arr2(&[[1.0_f32, 10.0], [3.0, 10.0], [5.0, 10.0]]);
        let norm = normalize_per_feature(feats.view());
        // Column 0: mean=3, std=sqrt(8/3) ≈ 1.63299 -> [-1.2247, 0, +1.2247]
        assert!(norm[(1, 0)].abs() < 1e-5);
        assert!((norm[(0, 0)] + norm[(2, 0)]).abs() < 1e-5);
        assert!((norm[(2, 0)] - 1.224737).abs() < 1e-4);
        // Constant column 1 stays zero
        assert!(norm.column(1).iter().all(|&v| v.abs() < 1e-6));
    }

    #[test]
    fn feature_transpose_produces_channel_first_1_c_t() {
        let feats = ndarray::arr2(&[[1.0_f32, 2.0, 3.0], [4.0, 5.0, 6.0]]); // [T=2, C=3]
        let transposed = feats
            .t()
            .as_standard_layout()
            .into_owned()
            .into_shape_with_order((1, 3, 2))
            .unwrap();
        assert_eq!(transposed.shape(), &[1, 3, 2]);
        assert_eq!(transposed[[0, 0, 0]], 1.0);
        assert_eq!(transposed[[0, 0, 1]], 4.0);
        assert_eq!(transposed[[0, 2, 0]], 3.0);
        assert_eq!(transposed[[0, 2, 1]], 6.0);
    }
}
