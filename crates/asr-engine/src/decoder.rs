//! Zipformer RNN-T ONNX session management, greedy search decoding, and BPE detokenizer.

use anyhow::{anyhow, bail, Context, Result};
use ndarray::{s, Array2, Array3, ArrayD, ArrayView2};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session};
use ort::value::{DynValue, Tensor, TensorElementType, TensorRef, ValueType};
use std::fs;
use std::path::Path;

use crate::models::ModelPaths;

const BLANK_ID: i64 = 0;
const SOS_EOS_ID: i64 = 1;
const UNK_ID: i64 = 2;
pub(crate) const MIN_ENCODER_FRAMES: usize = 13;

/// Loaded token vocabulary mapping token IDs to BPE pieces.
#[derive(Debug, Clone)]
pub struct TokenVocab {
    tokens: Vec<String>,
}

impl TokenVocab {
    /// Parses a sherpa-onnx/icefall `tokens.txt` (`<piece> <id>` per line).
    pub fn from_file(path: &Path) -> Result<Self> {
        let content = fs::read_to_string(path)
            .with_context(|| format!("failed to read tokens file {}", path.display()))?;
        Self::from_str(&content)
    }

    /// Parses token definitions from in-memory text.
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

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Decodes emitted token IDs into UTF-8 text, resolving SentencePiece `▁` and `<0xXX>` bytes.
    pub fn decode_ids(&self, ids: &[i64]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id == BLANK_ID || id == SOS_EOS_ID || id == UNK_ID || id < 0 {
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

/// Loaded Zipformer RNN-T ONNX model (`encoder`, `decoder`, `joiner` + `tokens.txt`).
pub struct TransducerModel {
    encoder: Session,
    decoder: Session,
    joiner: Session,
    vocab: TokenVocab,
    context_size: usize,
    encoder_len_is_i32: bool,
    decoder_input_is_i32: bool,
}

impl TransducerModel {
    /// Loads the ONNX sessions and token vocabulary from `paths` using CPU execution.
    pub fn load(env: &Environment, paths: &ModelPaths, intra_threads: usize) -> Result<Self> {
        let encoder = build_session(env, &paths.encoder, intra_threads)
            .with_context(|| format!("failed to load encoder {}", paths.encoder.display()))?;
        let decoder = build_session(env, &paths.decoder, intra_threads)
            .with_context(|| format!("failed to load decoder {}", paths.decoder.display()))?;
        let joiner = build_session(env, &paths.joiner, intra_threads)
            .with_context(|| format!("failed to load joiner {}", paths.joiner.display()))?;
        let vocab = TokenVocab::from_file(&paths.tokens)?;

        let encoder_len_is_i32 = input_is_i32(&encoder, 1)?;
        let decoder_input_is_i32 = input_is_i32(&decoder, 0)?;

        let context_size = read_context_size(&decoder).unwrap_or(2);

        Ok(Self {
            encoder,
            decoder,
            joiner,
            vocab,
            context_size,
            encoder_len_is_i32,
            decoder_input_is_i32,
        })
    }

    /// Runs encoder + greedy RNN-T decoding on `[num_frames, 80]` fbank features.
    pub fn transcribe_features(&mut self, features: ArrayView2<f32>) -> Result<String> {
        let num_frames = features.nrows();
        let feat_dim = features.ncols();
        if num_frames < MIN_ENCODER_FRAMES || feat_dim == 0 {
            return Ok(String::new());
        }

        let x: Array3<f32> = features
            .to_owned()
            .into_shape_with_order((1, num_frames, feat_dim))
            .context("failed to reshape features to [1, T, 80]")?;
        let x_val = TensorRef::from_array_view(x.view())?;
        let x_len_val = make_int_tensor(&[num_frames as i64], &[1], self.encoder_len_is_i32)?;

        let (encoder_out, t_out) = {
            let enc_outputs = self.encoder.run(ort::inputs![x_val, x_len_val])?;
            if enc_outputs.len() < 2 {
                bail!("encoder returned {} outputs, expected 2", enc_outputs.len());
            }

            let encoder_out = enc_outputs[0]
                .try_extract_array::<f32>()
                .context("failed to extract encoder_out")?
                .to_owned();
            let t_out = extract_first_int(&enc_outputs[1])
                .unwrap_or_else(|| encoder_out.shape()[1] as i64)
                .max(0) as usize;
            (encoder_out, t_out)
        };
        let t_out = t_out.min(encoder_out.shape()[1]);
        if t_out == 0 {
            return Ok(String::new());
        }

        let mut tokens: Vec<i64> = vec![-1; self.context_size];
        if let Some(last) = tokens.last_mut() {
            *last = BLANK_ID;
        }

        let mut decoder_out = self.run_decoder(&tokens)?;

        for t in 0..t_out {
            let enc_frame: Array2<f32> = encoder_out
                .slice(s![0..1, t, ..])
                .to_owned()
                .into_dimensionality()
                .context("unexpected encoder_out rank")?;

            let best_idx = {
                let enc_ref = TensorRef::from_array_view(enc_frame.view())?;
                let dec_ref = TensorRef::from_array_view(decoder_out.view())?;
                let joiner_outputs = self.joiner.run(ort::inputs![enc_ref, dec_ref])?;
                let logits = joiner_outputs[0]
                    .try_extract_array::<f32>()
                    .context("failed to extract joiner logits")?;

                logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(idx, _)| idx)
                    .ok_or_else(|| anyhow!("joiner produced empty logits"))?
            };

            let y = best_idx as i64;
            if y != BLANK_ID && y != UNK_ID {
                tokens.push(y);
                decoder_out = self.run_decoder(&tokens)?;
            }
        }

        Ok(self.vocab.decode_ids(&tokens[self.context_size..]))
    }

    fn run_decoder(&mut self, history: &[i64]) -> Result<ArrayD<f32>> {
        let start = history.len() - self.context_size;
        let ctx = &history[start..];
        let dec_in = make_int_tensor(ctx, &[1, self.context_size], self.decoder_input_is_i32)?;
        let outputs = self.decoder.run(ort::inputs![dec_in])?;
        let arr = outputs[0]
            .try_extract_array::<f32>()
            .context("failed to extract decoder_out")?
            .to_owned();
        Ok(arr)
    }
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

fn read_context_size(decoder: &Session) -> Option<usize> {
    if let Ok(meta) = decoder.metadata() {
        if let Some(val) = meta.custom("context_size") {
            if let Ok(parsed) = val.trim().parse::<usize>() {
                if parsed > 0 {
                    return Some(parsed);
                }
            }
        }
    }
    if let Some(input) = decoder.inputs().first() {
        if let ValueType::Tensor { shape, .. } = input.dtype() {
            if shape.len() == 2 && shape[1] > 0 {
                return Some(shape[1] as usize);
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

    #[test]
    fn token_vocab_decodes_sentencepiece_and_byte_fallback() {
        let sample = "\
<blk> 0
<sos/eos> 1
<unk> 2
▁Xin 3
▁chào 4
<0xE1> 5
<0xBA> 6
<0xA1> 7
";
        let vocab = TokenVocab::from_str(sample).unwrap();
        assert_eq!(vocab.len(), 8);
        // 0xE1 0xBA 0xA1 = 'ạ'
        let text = vocab.decode_ids(&[0, 3, 4, 2, 5, 6, 7, 1]);
        assert_eq!(text, "Xin chàoạ");
        assert_eq!(MIN_ENCODER_FRAMES, 13);
    }
}
