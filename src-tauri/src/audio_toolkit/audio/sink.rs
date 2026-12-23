use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{SystemTime, UNIX_EPOCH};

use handy_recorder::{AudioChunk, Sink};

use crate::audio_toolkit::{
    audio::AudioVisualiser,
    constants,
    vad::{frames_for_duration_ms, VadFrame, VoiceActivityDetector, VAD_PREFILL_MS},
};

/// How 16 kHz mono frames should be filtered for one recording session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VadPolicy {
    /// Bypass VAD and forward every frame.
    Disabled,
    /// Current offline-tuned VAD profile.
    Offline,
    /// VAD profile with a longer post-speech tail for streaming-capable models.
    Streaming,
    /// Continuous VAD mode: stays listening across pauses, automatically
    /// cutting each utterance after `silence_timeout_ms` of silence and
    /// discarding bursts shorter than `min_speech_ms`.
    Continuous {
        silence_timeout_ms: u64,
        min_speech_ms: u64,
    },
}

/// A single VAD engine plus the two hangover-tail lengths its smoothing wrapper
/// should use. The offline and streaming policies are never active
/// concurrently, so one detector is reconfigured per recording rather than
/// kept as two resident engines.
pub struct CaptureVad {
    detector: Box<dyn VoiceActivityDetector>,
    offline_hangover_frames: usize,
    streaming_hangover_frames: usize,
}

impl CaptureVad {
    pub fn new(
        detector: Box<dyn VoiceActivityDetector>,
        offline_hangover_frames: usize,
        streaming_hangover_frames: usize,
    ) -> Self {
        assert!(
            detector.frame_samples() > 0,
            "VAD frame size must be non-zero"
        );
        Self {
            detector,
            offline_hangover_frames,
            streaming_hangover_frames,
        }
    }

    /// Samples per detector frame; the recorder delivers chunks of this size.
    pub fn frame_samples(&self) -> usize {
        self.detector.frame_samples()
    }

    /// Post-speech hangover tail (in detector frames) for the given policy.
    /// `Disabled` never reaches the detector, so it maps to the offline value.
    fn hangover_for(&self, policy: VadPolicy) -> usize {
        match policy {
            VadPolicy::Streaming => self.streaming_hangover_frames,
            VadPolicy::Continuous {
                silence_timeout_ms, ..
            } => frames_for_duration_ms(silence_timeout_ms, self.detector.frame_samples()),
            VadPolicy::Offline | VadPolicy::Disabled => self.offline_hangover_frames,
        }
    }
}

/// Receives spectrum levels for the recording overlay.
pub type LevelCallback = Arc<dyn Fn(Vec<f32>) + Send + Sync + 'static>;
/// Receives each 16 kHz mono frame that passes the recording's VAD policy, in
/// order. Used to feed live streaming transcription as audio arrives.
pub type AudioFrameCallback = Arc<dyn Fn(&[f32]) + Send + Sync + 'static>;

/// What a finished recording hands back.
pub struct CapturedAudio {
    /// 16 kHz mono samples that passed the VAD policy.
    pub samples: Vec<f32>,
    /// Every sample received (pre-VAD) was exactly zero, e.g. a muted mic.
    /// False when no audio arrived at all.
    pub input_silent: bool,
    /// The detector the recording borrowed, for the next one.
    pub vad: CaptureVad,
}

/// Trailing silence (ms) kept at the end of a cut continuous-VAD utterance so
/// ASR models don't clip the final syllable while avoiding decoding seconds of
/// silence.
const CONTINUOUS_KEEP_TAIL_MS: u64 = 200;

/// Maximum duration (ms) of a single Continuous VAD utterance before force-cutting
/// so uninterrupted background audio (e.g. music/video) cannot grow RAM unbounded.
const CONTINUOUS_MAX_UTTERANCE_MS: u64 = 60_000;

struct ContinuousVadState {
    utterance_tx: mpsc::Sender<Vec<f32>>,
    last_activity_ms: Option<Arc<AtomicU64>>,
    prefill_samples: usize,
    hangover_frames: usize,
    hangover_samples: usize,
    min_speech_samples: usize,
    keep_tail_samples: usize,
    max_utterance_samples: usize,
    in_utterance: bool,
    voiced_samples: usize,
}

fn current_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// One recording's consumer of 16 kHz mono audio from handy-recorder. Runs on
/// the recorder's delivery thread, never the real-time audio thread, so it
/// can run VAD inline. Chunks are exactly one VAD frame long.
pub struct CaptureSink {
    vad: CaptureVad,
    policy: VadPolicy,
    visualizer: AudioVisualiser,
    on_levels: LevelCallback,
    on_audio: AudioFrameCallback,
    /// Signalled on the first chunk: the device is delivering audio. Silence
    /// counts; readiness is not speech.
    ready: Option<mpsc::Sender<()>>,
    samples: Vec<f32>,
    heard_sound: bool,
    continuous: Option<ContinuousVadState>,
}

/// Spectrum window at 16 kHz: 32 ms, near the overlay's ~30 Hz refresh.
const VISUALIZER_WINDOW: usize = 512;
const VISUALIZER_BUCKETS: usize = 16;

impl CaptureSink {
    /// A sink for one recording. Resets the detector and applies the policy's
    /// hangover tail, so no state carries over from the previous recording.
    pub fn new(
        mut vad: CaptureVad,
        policy: VadPolicy,
        on_levels: LevelCallback,
        on_audio: AudioFrameCallback,
        ready: mpsc::Sender<()>,
    ) -> Self {
        if policy != VadPolicy::Disabled {
            let hangover = vad.hangover_for(policy);
            vad.detector.set_hangover_frames(hangover);
            vad.detector.reset();
        }
        Self {
            vad,
            policy,
            visualizer: AudioVisualiser::new(
                constants::WHISPER_SAMPLE_RATE,
                VISUALIZER_WINDOW,
                VISUALIZER_BUCKETS,
                400.0,
                4000.0,
            ),
            on_levels,
            on_audio,
            ready: Some(ready),
            samples: Vec::new(),
            heard_sound: false,
            continuous: None,
        }
    }

    /// A sink for Continuous VAD mode: reuses the same microphone stream and
    /// `SmoothedVad` (with its 450 ms pre-roll ring buffer), automatically
    /// cutting utterances once silence exceeds `silence_timeout_ms` and
    /// discarding bursts shorter than `min_speech_ms`.
    pub fn new_continuous(
        vad: CaptureVad,
        silence_timeout_ms: u64,
        min_speech_ms: u64,
        on_levels: LevelCallback,
        on_audio: AudioFrameCallback,
        ready: mpsc::Sender<()>,
        utterance_tx: mpsc::Sender<Vec<f32>>,
        last_activity_ms: Option<Arc<AtomicU64>>,
    ) -> Self {
        Self::new_continuous_with_max(
            vad,
            silence_timeout_ms,
            min_speech_ms,
            CONTINUOUS_MAX_UTTERANCE_MS,
            on_levels,
            on_audio,
            ready,
            utterance_tx,
            last_activity_ms,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_continuous_with_max(
        mut vad: CaptureVad,
        silence_timeout_ms: u64,
        min_speech_ms: u64,
        max_utterance_ms: u64,
        on_levels: LevelCallback,
        on_audio: AudioFrameCallback,
        ready: mpsc::Sender<()>,
        utterance_tx: mpsc::Sender<Vec<f32>>,
        last_activity_ms: Option<Arc<AtomicU64>>,
    ) -> Self {
        let silence_timeout_ms = silence_timeout_ms.clamp(500, 3000);
        let min_speech_ms = min_speech_ms.clamp(100, 2000);
        let max_utterance_ms = max_utterance_ms.max(1000);
        let policy = VadPolicy::Continuous {
            silence_timeout_ms,
            min_speech_ms,
        };
        let frame_samples = vad.frame_samples();
        let hangover_frames = vad.hangover_for(policy);
        let prefill_frames = frames_for_duration_ms(VAD_PREFILL_MS, frame_samples);
        vad.detector.set_hangover_frames(hangover_frames);
        vad.detector.reset();

        let sample_rate = constants::WHISPER_SAMPLE_RATE as usize;
        let continuous = ContinuousVadState {
            utterance_tx,
            last_activity_ms,
            prefill_samples: prefill_frames * frame_samples,
            hangover_frames,
            hangover_samples: hangover_frames * frame_samples,
            min_speech_samples: (min_speech_ms as usize * sample_rate) / 1000,
            keep_tail_samples: (CONTINUOUS_KEEP_TAIL_MS as usize * sample_rate) / 1000,
            max_utterance_samples: (max_utterance_ms as usize * sample_rate) / 1000,
            in_utterance: false,
            voiced_samples: 0,
        };

        Self {
            vad,
            policy,
            visualizer: AudioVisualiser::new(
                constants::WHISPER_SAMPLE_RATE,
                VISUALIZER_WINDOW,
                VISUALIZER_BUCKETS,
                400.0,
                4000.0,
            ),
            on_levels,
            on_audio,
            ready: Some(ready),
            samples: Vec::new(),
            heard_sound: false,
            continuous: Some(continuous),
        }
    }

    /// The detector, from a sink that never recorded (its start failed).
    pub fn into_vad(self) -> CaptureVad {
        self.vad
    }

    /// Hands back the recording and the detector. Logs what VAD still held
    /// back when the recording stopped.
    pub fn finish(mut self) -> CapturedAudio {
        // In Continuous VAD mode, flush any in-progress utterance that already
        // meets `min_speech_samples` before dropping `utterance_tx` so the FIFO
        // worker transcribes the final sentence cleanly.
        if let Some(cont) = self.continuous.take() {
            if cont.in_utterance && !self.samples.is_empty() {
                if cont.voiced_samples >= cont.min_speech_samples {
                    let mut seg = std::mem::take(&mut self.samples);
                    let sr = constants::WHISPER_SAMPLE_RATE as usize;
                    if seg.len() < sr {
                        seg.resize(sr * 5 / 4, 0.0);
                    }
                    let _ = cont.utterance_tx.send(seg);
                } else {
                    self.samples.clear();
                }
            }
        }

        // Diagnostic for audio still withheld when capture stopped; it is not
        // conclusive in either direction.
        if self.policy != VadPolicy::Disabled {
            if let Some(report) = self.vad.detector.tail_report() {
                log::debug!(
                    "VAD at stop: withheld tail {} frames (~{}ms, {} voiced), in_speech={}, onset_counter={}, hangover_counter={}",
                    report.withheld_frames,
                    report.withheld_frames * self.vad.frame_samples() * 1000
                        / constants::WHISPER_SAMPLE_RATE as usize,
                    report.withheld_voiced_frames,
                    report.in_speech,
                    report.onset_counter,
                    report.hangover_counter
                );
            }
        }
        CapturedAudio {
            samples: self.samples,
            // `ready` is spent on the first chunk, so `None` means audio came.
            input_silent: self.ready.is_none() && !self.heard_sound,
            vad: self.vad,
        }
    }

    fn emit(samples: &mut Vec<f32>, on_audio: &AudioFrameCallback, frame: &[f32]) {
        samples.extend_from_slice(frame);
        on_audio(frame);
    }
}

impl Sink for CaptureSink {
    fn process_chunk(&mut self, chunk: AudioChunk<'_>) {
        if let Some(ready) = self.ready.take() {
            let _ = ready.send(());
        }
        if !self.heard_sound && !chunk.is_digital_silence() {
            self.heard_sound = true;
        }

        // Mono by construction: the recorder mixes down or picks one channel.
        let real = &chunk.samples[..chunk.valid_frames];
        if let Some(levels) = self.visualizer.feed(real) {
            (self.on_levels)(levels);
        }

        if self.policy == VadPolicy::Disabled {
            Self::emit(&mut self.samples, &self.on_audio, real);
            return;
        }

        // Continuous VAD segmentation path: never blocks on transcription;
        // sends completed utterances through `utterance_tx` and immediately
        // stays ready for the next utterance while SmoothedVad buffers pre-roll.
        if let Some(cont) = self.continuous.as_mut() {
            let mut force_cut_reset = false;
            match self
                .vad
                .detector
                .push_frame(chunk.samples)
                .unwrap_or(VadFrame::Noise)
            {
                VadFrame::Speech(frame) => {
                    let was_in_utterance = cont.in_utterance;
                    cont.in_utterance = true;
                    let frame_len = frame.len();
                    self.samples.extend_from_slice(frame);

                    // Only count actual voiced frames (not trailing hangover silence).
                    // SmoothedVad sets `hangover_counter == hangover_frames` on voiced
                    // frames and decrements it on trailing silence frames.
                    let is_active_voice = self
                        .vad
                        .detector
                        .tail_report()
                        .is_none_or(|r| r.hangover_counter == cont.hangover_frames);
                    if is_active_voice {
                        let added_voice = if !was_in_utterance {
                            frame_len.saturating_sub(cont.prefill_samples).max(chunk.samples.len())
                        } else {
                            frame_len
                        };
                        cont.voiced_samples = cont.voiced_samples.saturating_add(added_voice);
                        if cont.voiced_samples >= cont.min_speech_samples {
                            if let Some(ts) = &cont.last_activity_ms {
                                ts.store(current_epoch_ms(), Ordering::Release);
                            }
                        }
                    }

                    // Safeguard: force-cut if uninterrupted audio exceeds max duration
                    // (e.g. background music/video keeping VAD active continuously).
                    if self.samples.len() >= cont.max_utterance_samples {
                        let mut seg = std::mem::take(&mut self.samples);
                        let voiced = cont.voiced_samples;
                        cont.in_utterance = false;
                        cont.voiced_samples = 0;
                        force_cut_reset = true;
                        if voiced >= cont.min_speech_samples {
                            let sr = constants::WHISPER_SAMPLE_RATE as usize;
                            if seg.len() < sr {
                                seg.resize(sr * 5 / 4, 0.0);
                            }
                            log::info!(
                                "Continuous VAD reached max utterance duration ({:.1}s); force-cutting segment",
                                seg.len() as f32 / sr as f32
                            );
                            let _ = cont.utterance_tx.send(seg);
                        }
                    }
                }
                VadFrame::Noise => {
                    if cont.in_utterance {
                        cont.in_utterance = false;
                        let voiced = cont.voiced_samples;
                        cont.voiced_samples = 0;
                        let mut seg = std::mem::take(&mut self.samples);
                        if voiced >= cont.min_speech_samples {
                            let trim_tail =
                                cont.hangover_samples.saturating_sub(cont.keep_tail_samples);
                            let new_len = seg.len().saturating_sub(trim_tail);
                            seg.truncate(new_len);
                            let sr = constants::WHISPER_SAMPLE_RATE as usize;
                            if seg.len() < sr {
                                seg.resize(sr * 5 / 4, 0.0);
                            }
                            log::debug!(
                                "Continuous VAD cut utterance: {} samples (~{:.2}s, voiced ~{:.2}s)",
                                seg.len(),
                                seg.len() as f32 / sr as f32,
                                voiced as f32 / sr as f32
                            );
                            let _ = cont.utterance_tx.send(seg);
                        } else {
                            log::debug!(
                                "Continuous VAD discarded short burst: voiced {} samples < min {} samples",
                                voiced,
                                cont.min_speech_samples
                            );
                        }
                    }
                }
            }
            if force_cut_reset {
                self.vad.detector.reset();
            }
            return;
        }

        // The detector needs whole frames, so the final chunk goes in with its
        // zero padding; at most one frame of silence reaches the recording.
        match self
            .vad
            .detector
            .push_frame(chunk.samples)
            .unwrap_or(VadFrame::Speech(chunk.samples))
        {
            VadFrame::Speech(frame) => Self::emit(&mut self.samples, &self.on_audio, frame),
            VadFrame::Noise => {}
        }
    }
}

#[cfg(test)]
mod tests;
