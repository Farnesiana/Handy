use super::{AudioFrameCallback, CaptureSink, CaptureVad, LevelCallback, VadPolicy};
use crate::audio_toolkit::vad::{VadFrame, VoiceActivityDetector};
use handy_recorder::{AudioChunk, Sink};
use std::sync::{mpsc, Arc, Mutex};

/// Keeps frames whose first sample is non-zero, and records how the sink
/// configured it.
#[derive(Default)]
struct ScriptedVad {
    frame_samples: usize,
    hangover: Arc<Mutex<Option<usize>>>,
    resets: Arc<Mutex<usize>>,
}

impl VoiceActivityDetector for ScriptedVad {
    fn push_frame<'a>(&'a mut self, frame: &'a [f32]) -> anyhow::Result<VadFrame<'a>> {
        Ok(if frame[0] != 0.0 {
            VadFrame::Speech(frame)
        } else {
            VadFrame::Noise
        })
    }

    fn frame_samples(&self) -> usize {
        self.frame_samples
    }

    fn set_hangover_frames(&mut self, frames: usize) {
        *self.hangover.lock().unwrap() = Some(frames);
    }

    fn reset(&mut self) {
        *self.resets.lock().unwrap() += 1;
    }
}

const FRAME: usize = 4;

struct Harness {
    sink: CaptureSink,
    ready: mpsc::Receiver<()>,
    fed: Arc<Mutex<Vec<f32>>>,
    hangover: Arc<Mutex<Option<usize>>>,
    resets: Arc<Mutex<usize>>,
}

fn harness(policy: VadPolicy) -> Harness {
    let vad = ScriptedVad {
        frame_samples: FRAME,
        ..Default::default()
    };
    let hangover = Arc::clone(&vad.hangover);
    let resets = Arc::clone(&vad.resets);
    let fed = Arc::new(Mutex::new(Vec::new()));
    let on_audio: AudioFrameCallback = {
        let fed = Arc::clone(&fed);
        Arc::new(move |frame: &[f32]| fed.lock().unwrap().extend_from_slice(frame))
    };
    let on_levels: LevelCallback = Arc::new(|_| {});
    let (ready_tx, ready) = mpsc::channel();
    let sink = CaptureSink::new(
        CaptureVad::new(Box::new(vad), 10, 20),
        policy,
        on_levels,
        on_audio,
        ready_tx,
    );
    Harness {
        sink,
        ready,
        fed,
        hangover,
        resets,
    }
}

fn chunk(samples: &[f32], valid_frames: usize) -> AudioChunk<'_> {
    AudioChunk {
        samples,
        sample_rate: 16_000,
        channels: 1,
        valid_frames,
    }
}

#[test]
fn readiness_fires_once_on_the_first_chunk() {
    let mut h = harness(VadPolicy::Disabled);
    assert!(h.ready.try_recv().is_err());

    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));

    assert!(h.ready.try_recv().is_ok());
    // The sender is gone after the first chunk, so a second signal can't come.
    assert_eq!(h.ready.try_recv(), Err(mpsc::TryRecvError::Disconnected));
}

#[test]
fn readiness_waiter_wakes_when_a_recording_ends_without_audio() {
    let h = harness(VadPolicy::Offline);
    let _ = h.sink.finish();
    assert!(h.ready.recv().is_err());
}

#[test]
fn disabled_vad_keeps_every_real_sample_and_drops_padding() {
    let mut h = harness(VadPolicy::Disabled);
    h.sink.process_chunk(chunk(&[1.0, 0.0, 2.0, 0.0], FRAME));
    // Final chunk: one real frame, three of zero padding.
    h.sink.process_chunk(chunk(&[3.0, 0.0, 0.0, 0.0], 1));

    let expected = vec![1.0, 0.0, 2.0, 0.0, 3.0];
    assert_eq!(*h.fed.lock().unwrap(), expected);
    assert_eq!(h.sink.finish().samples, expected);
    assert_eq!(
        *h.resets.lock().unwrap(),
        0,
        "a disabled policy leaves VAD alone"
    );
}

#[test]
fn a_recording_of_only_zeros_is_silent_input() {
    let mut h = harness(VadPolicy::Offline);
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    assert!(h.sink.finish().input_silent);
}

#[test]
fn a_recording_stopped_before_any_audio_is_not_silent_input() {
    // A quick tap that ends before the device delivers its first chunk says
    // nothing about the microphone.
    let h = harness(VadPolicy::Offline);
    assert!(!h.sink.finish().input_silent);
}

#[test]
fn sound_counts_even_when_vad_drops_it() {
    let mut h = harness(VadPolicy::Offline);
    // Noise to the detector (its first sample is zero), but not silence.
    h.sink.process_chunk(chunk(&[0.0, 0.01, 0.0, 0.0], FRAME));
    let captured = h.sink.finish();
    assert!(captured.samples.is_empty());
    assert!(!captured.input_silent);
}

#[test]
fn vad_keeps_speech_frames_only() {
    let mut h = harness(VadPolicy::Offline);
    h.sink.process_chunk(chunk(&[1.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[0.0; FRAME], FRAME));
    h.sink.process_chunk(chunk(&[2.0; FRAME], FRAME));

    let expected = [[1.0; FRAME], [2.0; FRAME]].concat();
    assert_eq!(*h.fed.lock().unwrap(), expected);
    assert_eq!(h.sink.finish().samples, expected);
}

#[test]
fn each_recording_resets_the_detector_with_its_policys_hangover() {
    let offline = harness(VadPolicy::Offline);
    assert_eq!(*offline.hangover.lock().unwrap(), Some(10));
    assert_eq!(*offline.resets.lock().unwrap(), 1);

    let streaming = harness(VadPolicy::Streaming);
    assert_eq!(*streaming.hangover.lock().unwrap(), Some(20));
    assert_eq!(*streaming.resets.lock().unwrap(), 1);
}

#[test]
fn finish_returns_the_detector_for_the_next_recording() {
    let h = harness(VadPolicy::Offline);
    let captured = h.sink.finish();
    assert_eq!(captured.vad.frame_samples(), FRAME);
    assert_eq!(captured.vad.hangover_for(VadPolicy::Streaming), 20);
}

#[test]
fn continuous_vad_ignores_silence_and_short_noise_and_splits_two_utterances() {
    use crate::audio_toolkit::vad::{
        frames_for_duration_ms, SmoothedVad, VAD_ONSET_MS, VAD_PREFILL_MS,
    };

    const SILERO_FRAME: usize = 512; // 32 ms at 16 kHz
    let inner = ScriptedVad {
        frame_samples: SILERO_FRAME,
        ..Default::default()
    };
    let smoothed = SmoothedVad::new(
        Box::new(inner),
        frames_for_duration_ms(VAD_PREFILL_MS, SILERO_FRAME),
        frames_for_duration_ms(1200, SILERO_FRAME),
        frames_for_duration_ms(VAD_ONSET_MS, SILERO_FRAME),
    );
    let capture_vad = CaptureVad::new(Box::new(smoothed), 15, 52);

    let (ready_tx, _ready_rx) = mpsc::channel();
    let (utt_tx, utt_rx) = mpsc::channel();
    let last_activity = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let mut sink = CaptureSink::new_continuous(
        capture_vad,
        1200,
        400,
        Arc::new(|_| {}),
        Arc::new(|_| {}),
        ready_tx,
        utt_tx,
        Some(Arc::clone(&last_activity)),
    );

    let silence = [0.0_f32; SILERO_FRAME];
    let speech1 = [0.5_f32; SILERO_FRAME];
    let speech2 = [0.8_f32; SILERO_FRAME];

    // 1. Pure silence (2s) -> no utterances and last_activity stays 0
    for _ in 0..64 {
        sink.process_chunk(chunk(&silence, SILERO_FRAME));
    }
    assert!(utt_rx.try_recv().is_err());
    assert_eq!(last_activity.load(std::sync::atomic::Ordering::Acquire), 0);

    // 2. Short noise burst (~160 ms = 5 frames < 400 ms min_speech) + 1.5s silence
    //    -> filtered out AND must NOT update last_activity (so keystrokes/coughs don't reset 5m idle timer)
    for _ in 0..5 {
        sink.process_chunk(chunk(&speech1, SILERO_FRAME));
    }
    for _ in 0..48 {
        sink.process_chunk(chunk(&silence, SILERO_FRAME));
    }
    assert!(utt_rx.try_recv().is_err());
    assert_eq!(
        last_activity.load(std::sync::atomic::Ordering::Acquire),
        0,
        "short noise burst must not reset idle activity timestamp"
    );

    // 3. Utterance 1 (~800 ms = 25 frames) + 1.5s pause (48 frames > 1.2s threshold)
    for _ in 0..25 {
        sink.process_chunk(chunk(&speech1, SILERO_FRAME));
    }
    assert!(last_activity.load(std::sync::atomic::Ordering::Acquire) > 0);
    for _ in 0..48 {
        sink.process_chunk(chunk(&silence, SILERO_FRAME));
    }

    // 4. Utterance 2 (~800 ms = 25 frames) + 1.5s pause (48 frames > 1.2s threshold)
    for _ in 0..25 {
        sink.process_chunk(chunk(&speech2, SILERO_FRAME));
    }
    for _ in 0..48 {
        sink.process_chunk(chunk(&silence, SILERO_FRAME));
    }

    let first = utt_rx.try_recv().expect("first utterance should be emitted");
    let second = utt_rx
        .try_recv()
        .expect("second utterance should be emitted");
    assert!(utt_rx.try_recv().is_err(), "no extra utterances");
    assert!(first.iter().any(|&s| (s - 0.5).abs() < 1e-6));
    assert!(second.iter().any(|&s| (s - 0.8).abs() < 1e-6));

    let _ = sink.finish();
}

#[test]
fn continuous_vad_force_cuts_when_max_utterance_duration_exceeded() {
    use crate::audio_toolkit::vad::{
        frames_for_duration_ms, SmoothedVad, VAD_ONSET_MS, VAD_PREFILL_MS,
    };

    const SILERO_FRAME: usize = 512; // 32 ms at 16 kHz
    let inner = ScriptedVad {
        frame_samples: SILERO_FRAME,
        ..Default::default()
    };
    let smoothed = SmoothedVad::new(
        Box::new(inner),
        frames_for_duration_ms(VAD_PREFILL_MS, SILERO_FRAME),
        frames_for_duration_ms(1500, SILERO_FRAME),
        frames_for_duration_ms(VAD_ONSET_MS, SILERO_FRAME),
    );
    let capture_vad = CaptureVad::new(Box::new(smoothed), 15, 52);

    let (ready_tx, _ready_rx) = mpsc::channel();
    let (utt_tx, utt_rx) = mpsc::channel();
    // Use a 2-second cap in the test to verify force-cut behavior quickly
    let mut sink = CaptureSink::new_continuous_with_max(
        capture_vad,
        1500,
        300,
        2000,
        Arc::new(|_| {}),
        Arc::new(|_| {}),
        ready_tx,
        utt_tx,
        None,
    );

    let speech = [0.6_f32; SILERO_FRAME];
    // Feed 3 seconds of uninterrupted speech (96 frames, no silence pause at all)
    for _ in 0..96 {
        sink.process_chunk(chunk(&speech, SILERO_FRAME));
    }

    let cut = utt_rx
        .try_recv()
        .expect("uninterrupted speech exceeding max duration should force-cut");
    assert!(cut.len() >= 16_000 * 2);

    let _ = sink.finish();
}
