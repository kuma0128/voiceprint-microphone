//! End-to-end smoke for the overlap-driven adaptive TSE / DFN3 chain.
//!
//! Builds a three-segment 16 kHz signal — 4 s solo voice, 4 s of a
//! two-speaker mix, 4 s solo voice again — pushes it through the
//! streaming engine with the overlap detector wired in, and checks
//! that:
//!
//! * the chain emits finite samples throughout (no NaN / Inf from the
//!   chain-mode swap),
//! * the run produces output (the engine doesn't deadlock on the swap),
//! * the chain mode actually transitions Solo → Overlap → Solo when
//!   it's fed the matching audio segments.
//!
//! Gated on the full ONNX env-var set
//! (`MELLONELLA_ECAPA_ONNX`, `MELLONELLA_VAD_ONNX`,
//! `MELLONELLA_DFN3_ONNX`, `MELLONELLA_TSE_PROD_48K_ONNX`,
//! `MELLONELLA_OVERLAP_SEG_ONNX`, `ORT_DYLIB_PATH`) **and** on two
//! caller-supplied WAV paths so the test can use real audio instead
//! of synthetic tones (which the pyannote model classifies as silence):
//!
//! * `MELLONELLA_OVERLAP_TEST_SOLO_WAV` — 16-bit signed mono solo voice
//! * `MELLONELLA_OVERLAP_TEST_MIX_WAV` — 16-bit signed mono two-speaker mix
//!
//! When anything is missing the test skips quietly.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::path::PathBuf;

use mellonella_core::embedding::EcapaTdnn;
use mellonella_core::enrollment::EmbeddingPoolConfig;
use mellonella_core::features::Fbank;
use mellonella_core::gating::GateConfig;
use mellonella_core::pipeline::{enroll_from_recording, PipelineComponents, PipelineConfig};
use mellonella_core::resample::resample_to;
use mellonella_core::streaming::{ChainMode, StreamingConfig, StreamingPipeline};
use mellonella_core::tse_stage::TseStageConfig;
use mellonella_core::vad::SileroVad;

fn env_path(name: &str) -> Option<PathBuf> {
    let p = std::env::var_os(name).map(PathBuf::from)?;
    if !p.exists() {
        eprintln!("[skip] {name} → {} not found", p.display());
        return None;
    }
    Some(p)
}

fn skip_if_missing() -> Option<(
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
    PathBuf,
)> {
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        eprintln!("[skip] ORT_DYLIB_PATH not set");
        return None;
    }
    Some((
        env_path("MELLONELLA_ECAPA_ONNX")?,
        env_path("MELLONELLA_VAD_ONNX")?,
        env_path("MELLONELLA_DFN3_ONNX")?,
        env_path("MELLONELLA_TSE_PROD_48K_ONNX")?,
        env_path("MELLONELLA_OVERLAP_SEG_ONNX")?,
        env_path("MELLONELLA_OVERLAP_TEST_SOLO_WAV")?,
        env_path("MELLONELLA_OVERLAP_TEST_MIX_WAV")?,
    ))
}

fn read_pcm16_mono_wav(path: &PathBuf) -> (Vec<f32>, u32) {
    let bytes = std::fs::read(path).expect("read WAV");
    let mut i = 12_usize;
    let mut fmt_off: Option<usize> = None;
    let mut data_off: Option<(usize, usize)> = None;
    while i + 8 <= bytes.len() {
        let sz =
            u32::from_le_bytes([bytes[i + 4], bytes[i + 5], bytes[i + 6], bytes[i + 7]]) as usize;
        match &bytes[i..i + 4] {
            b"fmt " => fmt_off = Some(i + 8),
            b"data" => data_off = Some((i + 8, sz)),
            _ => {}
        }
        i += 8 + sz;
    }
    let fmt = fmt_off.expect("fmt chunk");
    let (data, dlen) = data_off.expect("data chunk");
    let sr = u32::from_le_bytes([
        bytes[fmt + 4],
        bytes[fmt + 5],
        bytes[fmt + 6],
        bytes[fmt + 7],
    ]);
    let scale = 1.0_f32 / f32::from(i16::MAX);
    let samples: Vec<f32> = bytes[data..data + dlen]
        .chunks_exact(2)
        .map(|c| f32::from(i16::from_le_bytes([c[0], c[1]])) * scale)
        .collect();
    (samples, sr)
}

fn to_16k(samples: Vec<f32>, sr: u32) -> Vec<f32> {
    if sr == 16_000 {
        samples
    } else {
        resample_to(&samples, sr, 16_000).expect("resample")
    }
}

/// Build a 3-segment audio sequence by concatenating
/// solo→mix→solo. Each segment is padded / truncated to roughly
/// 4 s so the overlap detector's hysteresis hold timers have room
/// to fire.
fn build_three_segment_16k(solo: &[f32], mix: &[f32]) -> Vec<f32> {
    let seg = 4 * 16_000;
    let take = |x: &[f32]| -> Vec<f32> {
        if x.len() >= seg {
            x[..seg].to_vec()
        } else {
            let mut out = x.to_vec();
            out.resize(seg, 0.0);
            out
        }
    };
    let mut combined = Vec::with_capacity(seg * 3);
    combined.extend(take(solo));
    combined.extend(take(mix));
    combined.extend(take(solo));
    combined
}

#[test]
fn adaptive_chain_swaps_solo_overlap_solo_on_three_segment_input() {
    let Some((ecapa, vad, dfn3, tse, seg_onnx, solo_wav, mix_wav)) = skip_if_missing() else {
        return;
    };

    let (solo_raw, solo_sr) = read_pcm16_mono_wav(&solo_wav);
    let (mix_raw, mix_sr) = read_pcm16_mono_wav(&mix_wav);
    let solo_16k = to_16k(solo_raw, solo_sr);
    let mix_16k = to_16k(mix_raw, mix_sr);
    let three_16k = build_three_segment_16k(&solo_16k, &mix_16k);
    let three_48k = resample_to(&three_16k, 16_000, 48_000).expect("16k → 48k");
    eprintln!(
        "[adapt] sequence: {:.1} s @ 48 kHz (4 s solo + 4 s mix + 4 s solo)",
        three_48k.len() as f32 / 48_000.0
    );

    // Enrol on the solo voice so the pool's anchor matches the
    // outer segments. TSE's cond embedding then targets that same
    // voice and should re-extract it from the mix.
    let mut comp = PipelineComponents {
        vad: SileroVad::from_onnx_path(&vad, 16_000).expect("VAD"),
        fbank: Fbank::with_speechbrain_filterbank().expect("fbank"),
        ecapa: EcapaTdnn::from_onnx_path(&ecapa).expect("ECAPA"),
        cohort: Vec::new(),
        tse: None,
    };
    let pool =
        enroll_from_recording(&solo_16k, &mut comp, EmbeddingPoolConfig::default()).expect("enrol");
    eprintln!("[adapt] enrolled pool: {} anchors", pool.anchors().len());

    let pipeline_cfg = PipelineConfig {
        tse: Some(TseStageConfig::new_prod_48k(tse)),
        ..PipelineConfig::default()
    };
    let cfg = StreamingConfig {
        pipeline: pipeline_cfg,
        gate: GateConfig::default(),
        audio_sample_rate: 48_000,
        diagnostics: false,
        dfn3_onnx_path: Some(dfn3),
        overlap_onnx_path: Some(seg_onnx),
        overlap_threshold: 0.10,
        overlap_hold_on_ms: 500.0,
        overlap_hold_off_ms: 2_000.0,
        ..StreamingConfig::default()
    };
    let mut pipeline = StreamingPipeline::new(pool, cfg, comp).expect("build");

    // Sample the public mode after each chunk so a silent detector
    // cannot make this transition regression pass accidentally.
    let mut all_output: Vec<f32> = Vec::with_capacity(three_48k.len());
    let mut nan = 0_usize;
    let mut inf = 0_usize;
    let mut chunks = 0_u64;
    let mut saw_overlap = false;
    for c in three_48k.chunks(480) {
        let o = pipeline.push_samples(c).expect("push");
        saw_overlap |= pipeline.chain_mode() == ChainMode::Overlap;
        for &s in &o.audio {
            if s.is_nan() {
                nan += 1;
            } else if !s.is_finite() {
                inf += 1;
            }
        }
        all_output.extend_from_slice(&o.audio);
        chunks += 1;
    }
    let tail = pipeline.flush().expect("flush");
    all_output.extend_from_slice(&tail.audio);

    let in_rms = (three_48k.iter().map(|s| s * s).sum::<f32>() / three_48k.len() as f32).sqrt();
    let out_rms =
        (all_output.iter().map(|s| s * s).sum::<f32>() / all_output.len().max(1) as f32).sqrt();
    eprintln!(
        "[adapt] chunks={chunks}, output samples={}, RMS in={in_rms:.4} out={out_rms:.4} ({:+.1} dB)",
        all_output.len(),
        20.0 * (out_rms.max(1e-12) / in_rms.max(1e-12)).log10()
    );
    eprintln!("[adapt] chain mode at end: {:?}", pipeline.chain_mode());

    assert_eq!(nan, 0, "chain emitted {nan} NaN samples");
    assert_eq!(inf, 0, "chain emitted {inf} Inf samples");
    assert!(
        saw_overlap,
        "the mixed voices must actually activate extraction"
    );
    assert_eq!(
        pipeline.chain_mode(),
        ChainMode::Solo,
        "must return to solo after the mixture"
    );
    assert!(
        !all_output.is_empty(),
        "chain produced no output for {} input samples",
        three_48k.len()
    );

    // Optional WAV dump for ear-checking.
    if std::env::var_os("MELLONELLA_DUMP_ADAPTIVE_WAV").is_some() {
        let in_path = "/tmp/mellonella_adaptive_input_48k.wav";
        let out_path = "/tmp/mellonella_adaptive_output_48k.wav";
        write_pcm16_mono_wav(in_path, &three_48k, 48_000);
        write_pcm16_mono_wav(out_path, &all_output, 48_000);
        eprintln!("[adapt] wrote {in_path} and {out_path}");
    }
}

fn write_pcm16_mono_wav(path: &str, samples: &[f32], sample_rate: u32) {
    use std::io::Write;
    let bits = 16_u16;
    let byte_rate = sample_rate * u32::from(bits / 8);
    let data_bytes = samples.len() as u32 * u32::from(bits / 8);
    let mut f = std::fs::File::create(path).expect("create wav");
    f.write_all(b"RIFF").unwrap();
    f.write_all(&(36 + data_bytes).to_le_bytes()).unwrap();
    f.write_all(b"WAVE").unwrap();
    f.write_all(b"fmt ").unwrap();
    f.write_all(&16_u32.to_le_bytes()).unwrap();
    f.write_all(&1_u16.to_le_bytes()).unwrap();
    f.write_all(&1_u16.to_le_bytes()).unwrap();
    f.write_all(&sample_rate.to_le_bytes()).unwrap();
    f.write_all(&byte_rate.to_le_bytes()).unwrap();
    f.write_all(&(bits / 8).to_le_bytes()).unwrap();
    f.write_all(&bits.to_le_bytes()).unwrap();
    f.write_all(b"data").unwrap();
    f.write_all(&data_bytes.to_le_bytes()).unwrap();
    for &s in samples {
        let q = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)) as i16;
        f.write_all(&q.to_le_bytes()).unwrap();
    }
}

#[allow(dead_code)]
fn keep_chain_mode_in_scope(_: ChainMode) {}

/// Changing overlap policy must not restart DFN3 or lose its buffered tail.
/// Compare every emitted sample with a continuously running DFN3 control,
/// once ending inside overlap and once after returning to solo speech.
#[test]
fn continuity_route_preserves_dfn3_across_transitions_and_flush() {
    let required = || {
        Some((
            env_path("MELLONELLA_ECAPA_ONNX")?,
            env_path("MELLONELLA_VAD_ONNX")?,
            env_path("MELLONELLA_DFN3_ONNX")?,
            env_path("MELLONELLA_OVERLAP_SEG_ONNX")?,
            env_path("MELLONELLA_OVERLAP_TEST_SOLO_WAV")?,
            env_path("MELLONELLA_OVERLAP_TEST_MIX_WAV")?,
        ))
    };
    let Some((ecapa, vad, dfn3, detector, solo_path, mix_path)) = required() else {
        return;
    };
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        return;
    }
    let (solo, sr) = read_pcm16_mono_wav(&solo_path);
    let solo = to_16k(solo, sr);
    let (mix, sr) = read_pcm16_mono_wav(&mix_path);
    let mix = to_16k(mix, sr);
    let audio = resample_to(&build_three_segment_16k(&solo, &mix), 16_000, 48_000).unwrap();
    let components = || PipelineComponents {
        vad: SileroVad::from_onnx_path(&vad, 16_000).unwrap(),
        fbank: Fbank::with_speechbrain_filterbank().unwrap(),
        ecapa: EcapaTdnn::from_onnx_path(&ecapa).unwrap(),
        cohort: Vec::new(),
        tse: None,
    };
    let pool =
        enroll_from_recording(&solo, &mut components(), EmbeddingPoolConfig::default()).unwrap();
    for seconds in [8, 12] {
        let mut control_audio: Vec<f32> = Vec::new();
        for preserve_mix in [false, true] {
            let cfg = StreamingConfig {
                pipeline: PipelineConfig {
                    enable_auto_learn: false,
                    ..PipelineConfig::default()
                },
                dfn3_onnx_path: Some(dfn3.clone()),
                overlap_onnx_path: preserve_mix.then(|| detector.clone()),
                overlap_preserve_mix: preserve_mix,
                // Keep the same score gate in both runs to isolate the
                // audio route. The live policy is checked by voice_filter_probe.
                overlap_bypass_speaker_gate: false,
                overlap_rms_match: false,
                overlap_hold_off_ms: 1_250.0,
                ..StreamingConfig::default()
            };
            let mut pipeline = StreamingPipeline::new(pool.clone(), cfg, components()).unwrap();
            let mut out: Vec<f32> = Vec::new();
            let mut saw_overlap = false;
            // The resampler trims its filter delay from the final samples.
            let end = (seconds * 48_000).min(audio.len());
            for chunk in audio[..end].chunks(480) {
                out.extend(pipeline.push_samples(chunk).unwrap().audio);
                saw_overlap |= pipeline.chain_mode() == ChainMode::Overlap;
            }
            out.extend(pipeline.flush().unwrap().audio);
            assert!(out.iter().all(|x| x.is_finite()));
            if preserve_mix {
                assert!(saw_overlap, "real male mixture must activate the detector");
                assert_eq!(
                    pipeline.chain_mode(),
                    if seconds == 8 {
                        ChainMode::Overlap
                    } else {
                        ChainMode::Solo
                    }
                );
                assert_eq!(
                    out.len(),
                    control_audio.len(),
                    "no samples lost on a transition or flush"
                );
                let maximum_error = out
                    .iter()
                    .zip(&control_audio)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f32, f32::max);
                assert!(
                    maximum_error < 1e-6,
                    "DFN3 restarted or changed gain: max error {maximum_error}"
                );
                eprintln!(
                    "continuity: {seconds}s, {} samples match uninterrupted DFN3",
                    out.len()
                );
            } else {
                control_audio = out;
            }
        }
    }
}
