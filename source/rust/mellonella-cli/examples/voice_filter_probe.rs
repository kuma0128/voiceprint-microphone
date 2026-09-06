//! Reproducible real-speech probe of the GUI's 48 kHz streaming path.
//! Usage: voice_filter_probe <repo> <fixture-dir> <output-dir> [gate|chain|continuity] [async]
//! Generate synthetic male fixtures with scripts/New-MaleVoiceFixtures.ps1.
//! No microphone, saved user enrollment, or output device is touched.
#![allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::path::Path;
use std::time::{Duration, Instant};

use mellonella_core::embedding::EcapaTdnn;
use mellonella_core::enrollment::EmbeddingPoolConfig;
use mellonella_core::features::Fbank;
use mellonella_core::gating::GateConfig;
use mellonella_core::pipeline::{enroll_from_recording, PipelineComponents, PipelineConfig};
use mellonella_core::resample::resample_to;
use mellonella_core::streaming::{ChainMode, StreamingConfig, StreamingPipeline};
use mellonella_core::tse_stage::TseStageConfig;
use mellonella_core::vad::SileroVad;
use serde_json::{json, Value};

const SR: u32 = 48_000;

fn read_wav(path: &Path, rate: u32) -> Vec<f32> {
    let mut reader = hound::WavReader::open(path).expect("open PCM16 WAV");
    let spec = reader.spec();
    assert_eq!(spec.channels, 1, "mono fixture required");
    assert_eq!(spec.bits_per_sample, 16, "PCM16 fixture required");
    assert_eq!(spec.sample_format, hound::SampleFormat::Int);
    let samples: Vec<_> = reader
        .samples::<i16>()
        .map(|s| f32::from(s.unwrap()) / 32768.0)
        .collect();
    resample_to(&samples, spec.sample_rate, rate).expect("resample fixture")
}

fn write_wav(path: &Path, samples: &[f32]) {
    let mut writer = hound::WavWriter::create(
        path,
        hound::WavSpec {
            channels: 1,
            sample_rate: SR,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        },
    )
    .expect("create WAV");
    for &sample in samples {
        writer
            .write_sample((sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .unwrap();
    }
    writer.finalize().unwrap();
}

fn components(repo: &Path) -> PipelineComponents {
    PipelineComponents {
        vad: SileroVad::from_onnx_path(repo.join("models/vad/model.onnx"), 16_000).expect("VAD"),
        fbank: Fbank::with_speechbrain_filterbank().expect("filterbank"),
        ecapa: EcapaTdnn::from_onnx_path(repo.join("models/ecapa/ecapa_tdnn.onnx")).expect("ECAPA"),
        cohort: Vec::new(),
        tse: None,
    }
}

fn normalize(samples: &mut [f32]) {
    let rms = (samples.iter().map(|x| x * x).sum::<f32>() / samples.len() as f32).sqrt();
    assert!(rms > 0.001, "fixture contains no audible speech");
    for x in samples {
        *x *= 0.065 / rms;
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    assert!(
        args.len() >= 3,
        "<repo> <fixtures> <outputs> [gate|chain|continuity] [async]"
    );
    let repo = Path::new(&args[0]);
    let fixtures = Path::new(&args[1]);
    let outputs = Path::new(&args[2]);
    let chain = args.get(3).map_or(true, |s| s != "gate");
    let preserve_mix = args.get(3).is_some_and(|s| s == "continuity");
    let asynchronous = args.get(4).is_some_and(|s| s == "async");
    std::fs::create_dir_all(outputs).unwrap();
    let enrollment = read_wav(&fixtures.join("target_enrollment.wav"), 16_000);
    assert!(
        enrollment.len() >= 320_000,
        "20 seconds of enrollment required"
    );
    let mut comp = components(repo);
    let pool = enroll_from_recording(
        &enrollment[..320_000],
        &mut comp,
        EmbeddingPoolConfig::default(),
    )
    .expect("enroll");
    assert!(pool.anchors().len() >= 6, "insufficient enrollment anchors");
    pool.save(outputs.join("test_enrollment.json")).unwrap();
    drop(comp);
    let mut target = read_wav(&fixtures.join("target_heldout.wav"), SR);
    let mut impostor = read_wav(&fixtures.join("impostor.wav"), SR);
    normalize(&mut target);
    normalize(&mut impostor);
    assert!(target.len().min(impostor.len()) >= SR as usize * 25);

    // (label, seconds, target gain, other gain). Gaps intentionally include
    // first-time turn changes and an owner leaving a sustained overlap.
    let scenarios: &[(&str, &[(&str, f32, f32, f32)])] = &[
        ("target_only", &[("target", 10.0, 1.0, 0.0)]),
        ("impostor_only", &[("impostor", 10.0, 0.0, 1.0)]),
        (
            "turns",
            &[
                ("target", 5.0, 1.0, 0.0),
                ("gap", 0.5, 0.0, 0.0),
                ("impostor", 5.0, 0.0, 1.0),
                ("gap", 0.5, 0.0, 0.0),
                ("target", 5.0, 1.0, 0.0),
                ("gap", 0.5, 0.0, 0.0),
                ("impostor", 5.0, 0.0, 1.0),
            ],
        ),
        (
            "overlap",
            &[
                ("target", 6.0, 1.0, 0.0),
                ("mixture", 12.0, 1.0, 1.0),
                ("impostor", 6.0, 0.0, 1.0),
                ("gap", 2.0, 0.0, 0.0),
                ("target", 6.0, 1.0, 0.0),
            ],
        ),
    ];
    for &(name, sections) in scenarios {
        let mut target_ref = Vec::new();
        let mut impostor_ref = Vec::new();
        let mut segments = Vec::new();
        for &(label, seconds, tg, ig) in sections {
            let start = target_ref.len();
            let count = (seconds * SR as f32) as usize;
            for i in start..start + count {
                target_ref.push(tg * target[i % target.len()]);
                impostor_ref.push(ig * impostor[(i + SR as usize * 3) % impostor.len()]);
            }
            segments.push(json!({"label":label,"start":start,"end":start+count}));
            if label == "mixture" {
                let mixture: Vec<_> = target_ref[start..]
                    .iter()
                    .zip(&impostor_ref[start..])
                    .map(|(t, i)| t + i)
                    .collect();
                write_wav(&outputs.join("detector_mix.wav"), &mixture);
            }
        }
        let input: Vec<f32> = target_ref
            .iter()
            .zip(&impostor_ref)
            .map(|(t, i)| t + i)
            .collect();
        assert!(input.iter().all(|x| x.abs() < 0.99), "fixture clips");
        let cfg = StreamingConfig {
            pipeline: PipelineConfig {
                sample_rate: 16_000,
                silence_force_off_ms: 700.0,
                sv_window_samples: 16_000,
                sv_update_samples: 4_000,
                score_ema_alpha: 0.90,
                async_refresh: asynchronous,
                sv_min_new_samples_after_silence: 1_600,
                enable_auto_learn: false,
                turn_boundary_silence_ms: 250.0,
                sv_reopen_window_samples: 8_000,
                tse: (chain && !preserve_mix).then(|| {
                    TseStageConfig::new_prod_48k(repo.join("models/tse/tse_prod_48k.onnx"))
                }),
                ..PipelineConfig::default()
            },
            gate: GateConfig {
                theta_pass: 0.45,
                adaptive_theta: false,
                hangover_ms: 500.0,
                release_ms: 120.0,
                other_speaker_margin: 0.08,
                hangover_floor_frac: 0.6,
                ..GateConfig::default()
            },
            audio_sample_rate: SR,
            diagnostics: true,
            dfn3_onnx_path: chain.then(|| repo.join("models/dfn3/dfn3.onnx")),
            overlap_onnx_path: chain.then(|| repo.join("models/overlap/model.onnx")),
            overlap_bypass_speaker_gate: true,
            overlap_wet_dry_alpha: 1.0,
            overlap_preserve_mix: preserve_mix,
            overlap_hold_on_ms: 750.0,
            overlap_hold_off_ms: 1_250.0,
            ..StreamingConfig::default()
        };
        let mut pipeline = StreamingPipeline::new(pool.clone(), cfg, components(repo))
            .expect("streaming pipeline");
        let started = Instant::now();
        let mut audio = Vec::new();
        let mut scores = Vec::new();
        let mut gates = Vec::new();
        let mut transitions: Vec<Value> = Vec::new();
        let mut previous = ChainMode::Solo;
        for (index, chunk) in input.chunks(480).enumerate() {
            if asynchronous {
                if let Some(wait) =
                    Duration::from_secs_f64(index as f64 * 0.01).checked_sub(started.elapsed())
                {
                    std::thread::sleep(wait);
                }
            }
            let out = pipeline.push_samples(chunk).expect("push speech");
            audio.extend(out.audio);
            scores.extend(out.score_per_frame);
            gates.extend(out.gate_per_frame);
            if pipeline.chain_mode() != previous {
                previous = pipeline.chain_mode();
                transitions
                    .push(json!({"seconds":(index+1) as f64*0.01,"mode":format!("{previous:?}")}));
            }
        }
        let tail = pipeline.flush().expect("flush");
        audio.extend(tail.audio);
        scores.extend(tail.score_per_frame);
        gates.extend(tail.gate_per_frame);
        assert!(audio.iter().all(|x| x.is_finite()), "non-finite output");
        let run = json!({"scenario":name,"chain":chain,"async":asynchronous,"preserve_mix":preserve_mix,
            "sample_rate":SR,"input_samples":input.len(),"output_samples":audio.len(),
            "wall_seconds":started.elapsed().as_secs_f64(),"segments":segments,
            "transitions":transitions,"scores":scores,"gates":gates});
        std::fs::write(
            outputs.join(format!("{name}.json")),
            serde_json::to_vec_pretty(&run).unwrap(),
        )
        .unwrap();
        write_wav(&outputs.join(format!("{name}_input.wav")), &input);
        write_wav(&outputs.join(format!("{name}_output.wav")), &audio);
        write_wav(&outputs.join(format!("{name}_target.wav")), &target_ref);
        write_wav(&outputs.join(format!("{name}_impostor.wav")), &impostor_ref);
        println!(
            "{name}: {} -> {} samples, {:.2} seconds, {} transitions",
            input.len(),
            audio.len(),
            started.elapsed().as_secs_f64(),
            transitions.len()
        );
    }
}
