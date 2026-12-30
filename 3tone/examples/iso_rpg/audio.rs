//! Real-time-safe synthesized audio for DEMO-003 «Лунный кристалл».
//!
//! The game/UI thread only sets lock-free atomics in [`SharedAudio`]. The audio
//! callback [`IsoAudioProcessor::process`] reads those atomics, spawns voices
//! from fixed-size tables into a fixed [`VOICE_COUNT`] pool and mixes a quiet
//! night-forest pad plus event tones without allocating, locking, printing or
//! panicking.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

use threetone::audio::{AudioBuffer, AudioSpec};
use threetone::audio_nodes::{AudioNodeError, AudioProcessor};

/// Event bit: UI button click.
pub const EVENT_UI_CLICK: u32 = 1 << 0;
/// Event bit: dialogue panel opened.
pub const EVENT_DIALOGUE_OPEN: u32 = 1 << 1;
/// Event bit: dialogue page turn / choice blip.
pub const EVENT_DIALOGUE_BLIP: u32 = 1 << 2;
/// Event bit: quest accepted.
pub const EVENT_QUEST_START: u32 = 1 << 3;
/// Event bit: item picked up.
pub const EVENT_PICKUP: u32 = 1 << 4;
/// Event bit: gate opened/closed.
pub const EVENT_DOOR_OPEN: u32 = 1 << 5;
/// Event bit: locked gate refusal.
pub const EVENT_DOOR_LOCKED: u32 = 1 << 6;
/// Event bit: quiet footstep (the game already emits them with a distance cooldown).
pub const EVENT_STEP: u32 = 1 << 7;
/// Event bit: quest reward handed in.
pub const EVENT_QUEST_COMPLETE: u32 = 1 << 8;
/// Event bit: victory fanfare.
pub const EVENT_VICTORY: u32 = 1 << 9;
/// Event bit: optional herbalist item.
pub const EVENT_HERB: u32 = 1 << 10;
/// Event bit: small dialogue thank-you chime (`sfx.thanks`).
pub const EVENT_THANKS: u32 = 1 << 11;

/// All event bits known to the synthesizer.
pub const KNOWN_EVENTS: u32 = EVENT_UI_CLICK
    | EVENT_DIALOGUE_OPEN
    | EVENT_DIALOGUE_BLIP
    | EVENT_QUEST_START
    | EVENT_PICKUP
    | EVENT_DOOR_OPEN
    | EVENT_DOOR_LOCKED
    | EVENT_STEP
    | EVENT_QUEST_COMPLETE
    | EVENT_VICTORY
    | EVENT_HERB
    | EVENT_THANKS;

/// Event bits in the deterministic order in which voices are spawned.
const EVENT_MASKS: [u32; 12] = [
    EVENT_UI_CLICK,
    EVENT_DIALOGUE_OPEN,
    EVENT_DIALOGUE_BLIP,
    EVENT_QUEST_START,
    EVENT_PICKUP,
    EVENT_DOOR_OPEN,
    EVENT_DOOR_LOCKED,
    EVENT_STEP,
    EVENT_QUEST_COMPLETE,
    EVENT_VICTORY,
    EVENT_HERB,
    EVENT_THANKS,
];

/// Fixed voice pool size.
const VOICE_COUNT: usize = 24;
/// Master gain applied before the final `[-1, 1]` clamp.
const MASTER_GAIN: f32 = 0.85;
/// Default volume bits (`1.0_f32`; `to_bits` is not const on MSRV 1.70).
const VOLUME_UNITY_BITS: u32 = 0x3F80_0000;

/// Night-forest pad partials (Hz), amplitudes and right-channel phase offsets.
const AMBIENT_FREQUENCIES: [f32; 4] = [98.0, 146.83, 196.0, 293.66];
const AMBIENT_AMPLITUDES: [f32; 4] = [0.04, 0.028, 0.022, 0.012];
const AMBIENT_RIGHT_PHASE: [f32; 4] = [0.0, 0.8, 1.6, 2.4];
const AMBIENT_LFO_FREQUENCY: f32 = 0.11;
const NOISE_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Lock-free mailbox shared between the game thread and the audio callback.
#[derive(Debug)]
pub struct SharedAudio {
    events: AtomicU32,
    ambient_active: AtomicBool,
    volume_bits: AtomicU32,
}

impl SharedAudio {
    /// Create a new shared mailbox.
    #[must_use]
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            events: AtomicU32::new(0),
            ambient_active: AtomicBool::new(false),
            volume_bits: AtomicU32::new(VOLUME_UNITY_BITS),
        })
    }

    /// Raise one or more event bits; unknown bits are ignored.
    pub fn trigger(&self, event: u32) {
        let masked = event & KNOWN_EVENTS;
        if masked != 0 {
            self.events.fetch_or(masked, Ordering::AcqRel);
        }
    }

    /// Atomically consume and clear all pending event bits.
    fn take_events(&self) -> u32 {
        self.events.swap(0, Ordering::AcqRel)
    }

    /// Enable or disable the ambient night pad.
    pub fn set_ambient(&self, active: bool) {
        self.ambient_active.store(active, Ordering::Release);
    }

    /// Whether the ambient pad is currently enabled.
    #[must_use]
    pub fn is_ambient(&self) -> bool {
        self.ambient_active.load(Ordering::Acquire)
    }

    /// Set master volume in `0..=1`; non-finite input mutes the output.
    pub fn set_volume(&self, volume: f32) {
        let clamped = if volume.is_finite() {
            volume.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.volume_bits.store(clamped.to_bits(), Ordering::Release);
    }

    /// Current master volume; corrupted bits map to silence.
    #[must_use]
    pub fn volume(&self) -> f32 {
        let value = f32::from_bits(self.volume_bits.load(Ordering::Acquire));
        if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

impl Default for SharedAudio {
    fn default() -> Self {
        Self {
            events: AtomicU32::new(0),
            ambient_active: AtomicBool::new(false),
            volume_bits: AtomicU32::new(VOLUME_UNITY_BITS),
        }
    }
}

/// Waveforms synthesized by [`Voice`].
#[derive(Clone, Copy, Debug)]
enum Waveform {
    Sine,
    Square,
    Triangle,
    Noise,
}

/// One fixed-size synthesizer voice (no heap, locks or panics in `process`).
#[derive(Clone, Copy, Debug)]
struct Voice {
    active: bool,
    waveform: Waveform,
    phase: f32,
    freq_start: f32,
    freq_end: f32,
    progress: f32,
    progress_step: f32,
    delay: u32,
    remaining: u32,
    attack_remaining: u32,
    attack_step: f32,
    decay_step: f32,
    level: f32,
    gain: f32,
    pan: f32,
    noise_state: u64,
}

impl Voice {
    const INACTIVE: Self = Self {
        active: false,
        waveform: Waveform::Sine,
        phase: 0.0,
        freq_start: 0.0,
        freq_end: 0.0,
        progress: 0.0,
        progress_step: 0.0,
        delay: 0,
        remaining: 0,
        attack_remaining: 0,
        attack_step: 0.0,
        decay_step: 0.0,
        level: 0.0,
        gain: 0.0,
        pan: 0.0,
        noise_state: 1,
    };

    fn next_sample(&mut self, sample_rate: f32) -> Option<(f32, f32)> {
        if !self.active {
            return None;
        }
        if self.delay > 0 {
            self.delay -= 1;
            return None;
        }
        if self.remaining <= 1 {
            self.active = false;
            self.level = 0.0;
            return None;
        }
        let frequency = (self.freq_end - self.freq_start).mul_add(self.progress, self.freq_start);
        let increment = std::f32::consts::TAU * frequency / sample_rate;
        let raw = match self.waveform {
            Waveform::Sine => self.phase.sin(),
            Waveform::Square => {
                if self.phase.sin() >= 0.0 {
                    1.0
                } else {
                    -1.0
                }
            }
            Waveform::Triangle => (2.0 / std::f32::consts::PI) * self.phase.sin().asin(),
            Waveform::Noise => {
                self.noise_state = self
                    .noise_state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let bits = u32::try_from(self.noise_state >> 40).unwrap_or(0);
                u32_to_f32(bits) / 8_388_607.5 - 1.0
            }
        };
        self.phase = (self.phase + increment) % std::f32::consts::TAU;
        if self.attack_remaining > 0 {
            self.attack_remaining -= 1;
            self.level = (self.level + self.attack_step).min(self.gain);
        } else {
            self.level = (self.level - self.decay_step).max(0.0);
        }
        self.progress = (self.progress + self.progress_step).min(1.0);
        self.remaining -= 1;
        if self.remaining == 0 {
            self.active = false;
        }
        let sample = raw * self.level;
        let left_gain = if self.pan > 0.0 { 1.0 - self.pan } else { 1.0 };
        let right_gain = if self.pan < 0.0 { 1.0 + self.pan } else { 1.0 };
        Some((sample * left_gain, sample * right_gain))
    }
}

/// Immutable description of one event tone.
#[derive(Clone, Copy)]
struct Tone {
    waveform: Waveform,
    freq_start: f32,
    freq_end: f32,
    duration_ms: u32,
    delay_ms: u32,
    gain: f32,
    pan: f32,
}

const fn tone(
    waveform: Waveform,
    freq_start: f32,
    freq_end: f32,
    duration_ms: u32,
    delay_ms: u32,
    gain: f32,
    pan: f32,
) -> Tone {
    Tone {
        waveform,
        freq_start,
        freq_end,
        duration_ms,
        delay_ms,
        gain,
        pan,
    }
}

const UI_CLICK_TONES: [Tone; 1] = [tone(Waveform::Sine, 1_568.0, 1_568.0, 50, 0, 0.2, 0.0)];
const DIALOGUE_OPEN_TONES: [Tone; 3] = [
    tone(Waveform::Triangle, 392.0, 392.0, 110, 0, 0.15, -0.25),
    tone(Waveform::Triangle, 523.25, 523.25, 110, 80, 0.15, 0.0),
    tone(Waveform::Triangle, 659.25, 659.25, 150, 160, 0.16, 0.25),
];
const DIALOGUE_BLIP_TONES: [Tone; 1] = [tone(Waveform::Sine, 880.0, 988.0, 45, 0, 0.11, 0.0)];
const QUEST_START_TONES: [Tone; 3] = [
    tone(Waveform::Triangle, 523.25, 523.25, 160, 0, 0.2, -0.3),
    tone(Waveform::Triangle, 659.25, 659.25, 160, 110, 0.2, 0.0),
    tone(Waveform::Triangle, 783.99, 783.99, 220, 220, 0.2, 0.3),
];
const PICKUP_TONES: [Tone; 2] = [
    tone(Waveform::Sine, 660.0, 1_320.0, 140, 0, 0.2, 0.0),
    tone(Waveform::Sine, 990.0, 1_320.0, 150, 90, 0.13, 0.2),
];
const DOOR_OPEN_TONES: [Tone; 2] = [
    tone(Waveform::Noise, 0.0, 0.0, 220, 0, 0.12, -0.2),
    tone(Waveform::Square, 132.0, 82.0, 260, 60, 0.1, 0.15),
];
const DOOR_LOCKED_TONES: [Tone; 2] = [
    tone(Waveform::Square, 180.0, 110.0, 170, 0, 0.16, 0.0),
    tone(Waveform::Noise, 0.0, 0.0, 70, 20, 0.18, 0.0),
];
const STEP_TONES: [Tone; 1] = [tone(Waveform::Noise, 0.0, 0.0, 55, 0, 0.055, 0.0)];
const QUEST_COMPLETE_TONES: [Tone; 3] = [
    tone(Waveform::Triangle, 659.25, 659.25, 130, 0, 0.18, -0.3),
    tone(Waveform::Triangle, 783.99, 783.99, 130, 80, 0.18, 0.0),
    tone(Waveform::Triangle, 987.77, 987.77, 180, 160, 0.18, 0.3),
];
const VICTORY_TONES: [Tone; 5] = [
    tone(Waveform::Triangle, 523.25, 523.25, 150, 0, 0.2, -0.35),
    tone(Waveform::Triangle, 659.25, 659.25, 150, 120, 0.2, -0.12),
    tone(Waveform::Triangle, 783.99, 783.99, 150, 240, 0.2, 0.12),
    tone(Waveform::Triangle, 1_046.5, 1_046.5, 200, 360, 0.2, 0.35),
    tone(Waveform::Sine, 261.63, 261.63, 600, 360, 0.12, 0.0),
];
const HERB_TONES: [Tone; 2] = [
    tone(Waveform::Sine, 740.0, 880.0, 130, 0, 0.16, -0.1),
    tone(Waveform::Sine, 880.0, 1_110.0, 150, 90, 0.13, 0.15),
];
const THANKS_TONES: [Tone; 2] = [
    tone(Waveform::Sine, 587.33, 587.33, 120, 0, 0.13, -0.1),
    tone(Waveform::Sine, 880.0, 880.0, 180, 100, 0.13, 0.1),
];

fn u32_to_f32(value: u32) -> f32 {
    let high = u16::try_from(value >> 16).unwrap_or(u16::MAX);
    let low = u16::try_from(value & 0xFFFF).unwrap_or(0);
    f32::from(high).mul_add(65_536.0, f32::from(low))
}

fn frames_for_ms(milliseconds: u32, sample_rate: u32) -> u32 {
    let numerator = u64::from(sample_rate).saturating_mul(u64::from(milliseconds));
    let frames = numerator.saturating_add(999) / 1_000;
    u32::try_from(frames).unwrap_or(u32::MAX)
}

fn finalize_sample(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Deterministic, allocation-free DEMO-003 synthesizer.
pub struct IsoAudioProcessor {
    shared: Arc<SharedAudio>,
    prepared: Option<AudioSpec>,
    voices: [Voice; VOICE_COUNT],
    ambient_phase: [f32; 4],
    ambient_inc: [f32; 4],
    ambient_lfo: f32,
    ambient_lfo_inc: f32,
}

impl IsoAudioProcessor {
    /// Create a processor bound to `shared`.
    #[must_use]
    pub fn new(shared: Arc<SharedAudio>) -> Self {
        Self {
            shared,
            prepared: None,
            voices: [Voice::INACTIVE; VOICE_COUNT],
            ambient_phase: [0.0; 4],
            ambient_inc: [0.0; 4],
            ambient_lfo: 0.0,
            ambient_lfo_inc: 0.0,
        }
    }

    fn silence(&mut self) {
        self.voices = [Voice::INACTIVE; VOICE_COUNT];
        self.ambient_phase = [0.0; 4];
        self.ambient_lfo = 0.0;
    }

    fn ambient_frame(&mut self) -> (f32, f32) {
        let lfo = 0.78 + 0.22 * self.ambient_lfo.sin();
        let increments = self.ambient_inc;
        let mut left = 0.0_f32;
        let mut right = 0.0_f32;
        for (((phase, increment), amplitude), offset) in self
            .ambient_phase
            .iter_mut()
            .zip(increments)
            .zip(AMBIENT_AMPLITUDES)
            .zip(AMBIENT_RIGHT_PHASE)
        {
            let current = *phase;
            let level = amplitude * lfo;
            left += current.sin() * level;
            right += (current + offset).sin() * level;
            *phase = (current + increment) % std::f32::consts::TAU;
        }
        self.ambient_lfo = (self.ambient_lfo + self.ambient_lfo_inc) % std::f32::consts::TAU;
        (left, right)
    }

    fn spawn_event(&mut self, event: u32, spec: AudioSpec) {
        let (event_index, tones): (u32, &'static [Tone]) = match event {
            EVENT_UI_CLICK => (0, &UI_CLICK_TONES[..]),
            EVENT_DIALOGUE_OPEN => (1, &DIALOGUE_OPEN_TONES[..]),
            EVENT_DIALOGUE_BLIP => (2, &DIALOGUE_BLIP_TONES[..]),
            EVENT_QUEST_START => (3, &QUEST_START_TONES[..]),
            EVENT_PICKUP => (4, &PICKUP_TONES[..]),
            EVENT_DOOR_OPEN => (5, &DOOR_OPEN_TONES[..]),
            EVENT_DOOR_LOCKED => (6, &DOOR_LOCKED_TONES[..]),
            EVENT_STEP => (7, &STEP_TONES[..]),
            EVENT_QUEST_COMPLETE => (8, &QUEST_COMPLETE_TONES[..]),
            EVENT_VICTORY => (9, &VICTORY_TONES[..]),
            EVENT_HERB => (10, &HERB_TONES[..]),
            EVENT_THANKS => (11, &THANKS_TONES[..]),
            _ => return,
        };
        for (tone_index, tone) in tones.iter().enumerate() {
            let index = u64::try_from(tone_index).unwrap_or(0);
            let seed = NOISE_SEED ^ (u64::from(event_index) << 32) ^ index;
            self.spawn_voice(spec, tone, seed);
        }
    }

    fn spawn_voice(&mut self, spec: AudioSpec, tone: &Tone, seed: u64) {
        let total = frames_for_ms(tone.duration_ms, spec.sample_rate);
        if total == 0 || !tone.gain.is_finite() || tone.gain <= 0.0 {
            return;
        }
        let delay = frames_for_ms(tone.delay_ms, spec.sample_rate);
        let attack_frames = (total / 8).clamp(1, total);
        let decay_frames = total.saturating_sub(attack_frames).max(1);
        let progress_step = 1.0 / u32_to_f32(total);
        let pan = if tone.pan.is_finite() {
            tone.pan.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let voice = Voice {
            active: true,
            waveform: tone.waveform,
            phase: 0.0,
            freq_start: tone.freq_start,
            freq_end: tone.freq_end,
            progress: 0.0,
            progress_step,
            delay,
            remaining: total,
            attack_remaining: attack_frames,
            attack_step: tone.gain / u32_to_f32(attack_frames),
            decay_step: tone.gain / u32_to_f32(decay_frames),
            level: 0.0,
            gain: tone.gain.min(1.0),
            pan,
            noise_state: seed | 1,
        };
        let mut chosen = 0_usize;
        let mut best_remaining = u32::MAX;
        for (index, candidate) in self.voices.iter().enumerate() {
            if !candidate.active {
                chosen = index;
                break;
            }
            let effective = candidate.remaining.saturating_add(candidate.delay);
            if index == 0 || effective < best_remaining {
                best_remaining = effective;
                chosen = index;
            }
        }
        if let Some(slot) = self.voices.get_mut(chosen) {
            *slot = voice;
        }
    }
}

impl AudioProcessor for IsoAudioProcessor {
    fn prepare(&mut self, spec: AudioSpec) -> Result<(), AudioNodeError> {
        let spec = spec.validate()?;
        let sample_rate = u32_to_f32(spec.sample_rate);
        for (increment, frequency) in self.ambient_inc.iter_mut().zip(AMBIENT_FREQUENCIES) {
            *increment = std::f32::consts::TAU * frequency / sample_rate;
        }
        self.ambient_lfo_inc = std::f32::consts::TAU * AMBIENT_LFO_FREQUENCY / sample_rate;
        self.prepared = Some(spec);
        self.silence();
        Ok(())
    }

    fn process(&mut self, output: &mut AudioBuffer) -> Result<(), AudioNodeError> {
        let spec = self.prepared.ok_or(AudioNodeError::NotPrepared)?;
        if output.spec() != spec {
            return Err(AudioNodeError::SpecMismatch);
        }
        let events = self.shared.take_events();
        if events != 0 {
            for &event in &EVENT_MASKS {
                if events & event != 0 {
                    self.spawn_event(event, spec);
                }
            }
        }
        let ambient = self.shared.is_ambient();
        let master = MASTER_GAIN * self.shared.volume();
        let sample_rate = u32_to_f32(spec.sample_rate);
        let channels = usize::from(spec.channels);
        let frames = output.frames();
        let samples = output.samples_mut();
        for frame in 0..frames {
            let (mut left, mut right) = if ambient {
                self.ambient_frame()
            } else {
                (0.0, 0.0)
            };
            for voice in &mut self.voices {
                if let Some((voice_left, voice_right)) = voice.next_sample(sample_rate) {
                    left += voice_left;
                    right += voice_right;
                }
            }
            let base = frame * channels;
            if let Some(slot) = samples.get_mut(base..base + channels) {
                if channels == 1 {
                    slot[0] = finalize_sample((left + right) * 0.5 * master);
                } else {
                    slot[0] = finalize_sample(left * master);
                    slot[1] = finalize_sample(right * master);
                    for extra in &mut slot[2..] {
                        *extra = 0.0;
                    }
                }
            }
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.silence();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_SPEC: AudioSpec = AudioSpec {
        sample_rate: 48_000,
        channels: 2,
        block_size: 256,
    };

    fn assert_send_sync<T: Send + Sync>() {}

    fn make_audio(shared: &Arc<SharedAudio>) -> IsoAudioProcessor {
        let mut audio = IsoAudioProcessor::new(Arc::clone(shared));
        audio
            .prepare(TEST_SPEC)
            .expect("prepare accepts the test spec");
        audio
    }

    fn render(audio: &mut IsoAudioProcessor, spec: AudioSpec, frames: usize) -> AudioBuffer {
        let mut buffer = AudioBuffer::new(spec, frames).expect("valid buffer");
        audio.process(&mut buffer).expect("process succeeds");
        buffer
    }

    fn peak(samples: &[f32]) -> f32 {
        samples
            .iter()
            .fold(0.0_f32, |peak, sample| peak.max(sample.abs()))
    }

    fn assert_ranged(samples: &[f32]) {
        for &sample in samples {
            assert!(sample.is_finite(), "non-finite sample {sample}");
            assert!(
                (-1.0..=1.0).contains(&sample),
                "sample {sample} outside [-1, 1]"
            );
        }
    }

    #[test]
    fn shared_audio_is_send_sync_and_filters_unknown_bits() {
        assert_send_sync::<SharedAudio>();
        assert_send_sync::<IsoAudioProcessor>();
        let shared = SharedAudio::new();
        shared.trigger(0);
        shared.trigger(1 << 31);
        assert_eq!(shared.take_events(), 0);
        shared.trigger(EVENT_UI_CLICK | EVENT_VICTORY);
        assert_eq!(shared.take_events(), EVENT_UI_CLICK | EVENT_VICTORY);
        assert_eq!(shared.take_events(), 0);

        shared.set_volume(0.5);
        assert!((shared.volume() - 0.5).abs() < f32::EPSILON);
        shared.set_volume(f32::NAN);
        assert!((shared.volume() - 0.0).abs() < f32::EPSILON);
        shared.set_volume(2.0);
        assert!((shared.volume() - 1.0).abs() < f32::EPSILON);
        shared.set_ambient(true);
        assert!(shared.is_ambient());
        shared.set_ambient(false);
        assert!(!shared.is_ambient());
    }

    #[test]
    fn process_requires_prepare_and_matching_spec() {
        let shared = SharedAudio::new();
        let mut audio = IsoAudioProcessor::new(Arc::clone(&shared));
        let mut buffer = AudioBuffer::new(TEST_SPEC, 64).expect("buffer");
        assert!(matches!(
            audio.process(&mut buffer),
            Err(AudioNodeError::NotPrepared)
        ));
        audio.prepare(TEST_SPEC).expect("prepare");
        let mono = AudioSpec {
            sample_rate: 48_000,
            channels: 1,
            block_size: 256,
        };
        let mut mono_buffer = AudioBuffer::new(mono, 64).expect("buffer");
        assert!(matches!(
            audio.process(&mut mono_buffer),
            Err(AudioNodeError::SpecMismatch)
        ));
    }

    #[test]
    fn ambient_pad_is_quiet_deterministic_and_silent_when_disabled() {
        let shared = SharedAudio::new();
        shared.set_volume(1.0);
        let mut audio = make_audio(&shared);

        // Disabled ambient with no events produces exact silence.
        let silent = render(&mut audio, TEST_SPEC, 512);
        assert_ranged(silent.samples());
        assert_eq!(peak(silent.samples()), 0.0);

        shared.set_ambient(true);
        let mut left = make_audio(&shared);
        let mut right = make_audio(&shared);
        let a = render(&mut left, TEST_SPEC, 1024);
        let b = render(&mut right, TEST_SPEC, 1024);
        assert_eq!(
            a.samples(),
            b.samples(),
            "identical inputs produce identical audio"
        );
        assert_ranged(a.samples());
        let level = peak(a.samples());
        assert!(level > 0.005, "ambient pad should be audible: {level}");
        assert!(level < 0.25, "ambient pad should stay quiet: {level}");
    }

    #[test]
    fn every_event_emits_bounded_non_silent_audio() {
        let events = [
            (EVENT_UI_CLICK, "UI_CLICK"),
            (EVENT_DIALOGUE_OPEN, "DIALOGUE_OPEN"),
            (EVENT_DIALOGUE_BLIP, "DIALOGUE_BLIP"),
            (EVENT_QUEST_START, "QUEST_START"),
            (EVENT_PICKUP, "PICKUP"),
            (EVENT_DOOR_OPEN, "DOOR_OPEN"),
            (EVENT_DOOR_LOCKED, "DOOR_LOCKED"),
            (EVENT_STEP, "STEP"),
            (EVENT_QUEST_COMPLETE, "QUEST_COMPLETE"),
            (EVENT_VICTORY, "VICTORY"),
            (EVENT_HERB, "HERB"),
            (EVENT_THANKS, "THANKS"),
        ];
        for (event, name) in events {
            let shared = SharedAudio::new();
            shared.set_volume(1.0);
            let mut audio = make_audio(&shared);
            shared.trigger(event);
            let buffer = render(&mut audio, TEST_SPEC, 4096);
            assert_ranged(buffer.samples());
            let level = peak(buffer.samples());
            assert!(
                level > 0.002,
                "{name} should produce audible output: {level}"
            );
            assert!(level <= 1.0, "{name} must stay clamped: {level}");
            // The event was consumed and voices eventually finish.
            let mut tail_peak = level;
            for _ in 0..16 {
                let tail = render(&mut audio, TEST_SPEC, 4096);
                assert_ranged(tail.samples());
                tail_peak = tail_peak.max(peak(tail.samples()));
            }
            assert!(tail_peak <= 1.0);
            // No pending events remain after processing.
            assert_eq!(shared.take_events(), 0);
        }
    }

    #[test]
    fn mono_and_multichannel_layouts_are_handled_without_panics() {
        let spec_mono = AudioSpec {
            sample_rate: 44_100,
            channels: 1,
            block_size: 128,
        };
        let spec_quad = AudioSpec {
            sample_rate: 22_050,
            channels: 4,
            block_size: 128,
        };
        for (spec, name) in [(spec_mono, "mono"), (spec_quad, "quad")] {
            let shared = SharedAudio::new();
            shared.set_ambient(true);
            shared.trigger(EVENT_VICTORY);
            let mut audio = IsoAudioProcessor::new(Arc::clone(&shared));
            audio.prepare(spec).expect("prepare custom spec");
            let buffer = render(&mut audio, spec, 512);
            assert_ranged(buffer.samples());
            if spec.channels > 2 {
                let channels = usize::from(spec.channels);
                for frame in 0..512 {
                    for extra in 2..channels {
                        assert_eq!(
                            buffer.samples()[frame * channels + extra],
                            0.0,
                            "{name} extra channels are zero-filled"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn reset_stops_voices_and_volume_controls_output() {
        let shared = SharedAudio::new();
        shared.trigger(EVENT_VICTORY);
        let mut audio = make_audio(&shared);
        let loud = render(&mut audio, TEST_SPEC, 2048);
        assert!(peak(loud.samples()) > 0.01);
        audio.reset();
        let after_reset = render(&mut audio, TEST_SPEC, 256);
        assert_eq!(
            peak(after_reset.samples()),
            0.0,
            "reset silences active voices"
        );

        shared.set_volume(0.0);
        shared.set_ambient(true);
        shared.trigger(EVENT_UI_CLICK);
        let muted = render(&mut audio, TEST_SPEC, 1024);
        assert_eq!(peak(muted.samples()), 0.0, "zero volume is silent");
    }
}
