//! Hand-written ALSA PCM output backend for Linux. No external crates: the small subset
//! of `libasound` used here is declared locally and resolved at link time.
//!
//! Unsafe is confined to this module. Frames are produced on a dedicated worker thread
//! from a preallocated [`AudioBuffer`]; the normal render path performs no allocation,
//! locking, or panicking.

#![allow(
    unsafe_code,
    clippy::missing_safety_doc,
    clippy::upper_case_acronyms,
    clippy::unreadable_literal
)]

use std::ffi::{c_char, c_int, c_long, c_uint, c_ulong, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

use crate::audio::{AudioBuffer, AudioSpec};
use crate::audio_nodes::AudioProcessor;
use crate::platform::{AudioOutput, PlatformError};
use crate::profile::{AudioStats, AudioStatsCell};

const SND_PCM_STREAM_PLAYBACK: c_int = 0;
const SND_PCM_ACCESS_RW_INTERLEAVED: c_int = 3;
const SND_PCM_FORMAT_FLOAT_LE: c_int = 14;
const OPEN_MODE: c_int = 0;

#[link(name = "asound")]
extern "C" {
    fn snd_pcm_open(
        pcm: *mut *mut c_void,
        name: *const c_char,
        stream: c_int,
        mode: c_int,
    ) -> c_int;
    fn snd_pcm_close(pcm: *mut c_void) -> c_int;
    fn snd_pcm_set_params(
        pcm: *mut c_void,
        format: c_int,
        access: c_int,
        channels: c_uint,
        rate: c_uint,
        soft_resample: c_int,
        latency: c_uint,
    ) -> c_int;
    fn snd_pcm_writei(pcm: *mut c_void, buffer: *const c_void, frames: c_ulong) -> c_long;
    fn snd_pcm_recover(pcm: *mut c_void, err: c_int, silent: c_int) -> c_int;
    fn snd_pcm_drop(pcm: *mut c_void) -> c_int;
    fn snd_strerror(errnum: c_int) -> *const c_char;
}

fn alsa_error(code: c_int) -> String {
    // SAFETY: `snd_strerror` returns a static NUL-terminated string for any code.
    let raw = unsafe { snd_strerror(code) };
    if raw.is_null() {
        format!("ALSA error {code}")
    } else {
        // SAFETY: the pointer is a valid NUL-terminated C string owned by libasound.
        unsafe { CStr::from_ptr(raw) }
            .to_string_lossy()
            .into_owned()
    }
}

/// Owns an opened PCM handle. Dropping it stops and closes the device; all calls happen
/// on the audio worker thread that owns the value.
struct PcmHandle(*mut c_void);

// SAFETY: the handle is moved from `start` to exactly one worker thread and never shared.
unsafe impl Send for PcmHandle {}

impl Drop for PcmHandle {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` is the valid PCM handle opened by `open_pcm`.
            unsafe {
                snd_pcm_drop(self.0);
                snd_pcm_close(self.0);
            }
        }
    }
}

fn open_pcm(spec: AudioSpec) -> Result<PcmHandle, PlatformError> {
    let mut pcm = ptr::null_mut();
    // SAFETY: `name` is a valid NUL-terminated string and `pcm` is a valid out-pointer.
    let name = b"default\0";
    let result = unsafe {
        snd_pcm_open(
            &mut pcm,
            name.as_ptr().cast::<c_char>(),
            SND_PCM_STREAM_PLAYBACK,
            OPEN_MODE,
        )
    };
    if result < 0 || pcm.is_null() {
        return Err(PlatformError::Backend(format!(
            "сбой snd_pcm_open: {}",
            alsa_error(result)
        )));
    }
    let handle = PcmHandle(pcm);
    let channels = c_uint::from(spec.channels);
    let latency_us = u32::try_from(
        (u64::from(spec.block_size) * 1_000_000 / u64::from(spec.sample_rate)).max(1_000),
    )
    .unwrap_or(100_000);
    // SAFETY: `handle.0` is the open PCM handle and the requested format matches the
    // interleaved float32 `AudioBuffer` layout.
    let result = unsafe {
        snd_pcm_set_params(
            handle.0,
            SND_PCM_FORMAT_FLOAT_LE,
            SND_PCM_ACCESS_RW_INTERLEAVED,
            channels,
            spec.sample_rate,
            1,
            latency_us,
        )
    };
    if result < 0 {
        return Err(PlatformError::Backend(format!(
            "сбой snd_pcm_set_params: {}",
            alsa_error(result)
        )));
    }
    Ok(handle)
}

/// Stream one preallocated buffer repeatedly until `running` is cleared. The normal path
/// performs no allocation and no locking; errors are returned to the owner on `stop`.
fn pump_audio(
    pcm: PcmHandle,
    mut buffer: AudioBuffer,
    processor: &mut dyn AudioProcessor,
    running: &AtomicBool,
    stats: &AudioStatsCell,
) -> Result<(), String> {
    let channels = usize::from(buffer.spec().channels);
    while running.load(Ordering::Acquire) {
        let callback_start = Instant::now();
        if let Err(error) = processor.process(&mut buffer) {
            return Err(format!("сбой аудиопроцессора: {error}"));
        }
        let callback_nanos = u64::try_from(callback_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
        stats.record_callback(buffer.frames() as u64, callback_nanos);
        let frames = buffer.frames();
        let mut offset = 0;
        while offset < frames && running.load(Ordering::Acquire) {
            let remaining = frames - offset;
            let samples = &buffer.samples()[offset * channels..];
            // SAFETY: `pcm.0` is a valid open PCM handle; `samples` is `remaining *
            // channels` interleaved float32 samples matching the configured format.
            let written = unsafe {
                snd_pcm_writei(
                    pcm.0,
                    samples.as_ptr().cast::<c_void>(),
                    remaining as c_ulong,
                )
            };
            if written < 0 {
                let code = written as c_int;
                // SAFETY: `pcm.0` is a valid handle; recovery resumes after XRUN or pause.
                let recovered = unsafe { snd_pcm_recover(pcm.0, code, 1) };
                if recovered < 0 {
                    return Err(format!("сбой snd_pcm_writei: {}", alsa_error(code)));
                }
                continue;
            }
            if written == 0 {
                return Err("snd_pcm_writei made no progress".into());
            }
            offset += written as usize;
        }
    }
    Ok(())
}

type WorkerResult = (Option<Box<dyn AudioProcessor>>, Result<(), String>);

/// ALSA playback output. The processor moves to the worker thread during `start` and is
/// returned to the owner on `stop`, so the same device object can be restarted.
pub struct AlsaOutput {
    spec: AudioSpec,
    processor: Option<Box<dyn AudioProcessor>>,
    running: Arc<AtomicBool>,
    worker: Option<JoinHandle<WorkerResult>>,
    last_error: Arc<Mutex<Option<String>>>,
    stats: Arc<AudioStatsCell>,
}

impl AlsaOutput {
    pub fn new(spec: AudioSpec, processor: Box<dyn AudioProcessor>) -> Result<Self, PlatformError> {
        let spec = spec
            .validate()
            .map_err(|error| PlatformError::Backend(error.to_string()))?;
        Ok(Self {
            spec,
            processor: Some(processor),
            running: Arc::new(AtomicBool::new(false)),
            worker: None,
            last_error: Arc::new(Mutex::new(None)),
            stats: Arc::new(AudioStatsCell::new()),
        })
    }

    /// Error captured by the worker thread, if any. Cleared by a successful `start`.
    pub fn last_error(&self) -> Option<String> {
        self.last_error
            .lock()
            .map_err(|_| ())
            .ok()
            .and_then(|guard| guard.clone())
    }
}

impl AudioOutput for AlsaOutput {
    fn spec(&self) -> AudioSpec {
        self.spec
    }

    fn last_error(&self) -> Option<String> {
        self.last_error()
    }

    fn stats(&self) -> Option<AudioStats> {
        Some(self.stats.snapshot())
    }

    fn start(&mut self) -> Result<(), PlatformError> {
        if self.running.load(Ordering::Acquire) {
            return Err(PlatformError::Backend("устройство уже запущено".into()));
        }
        let mut processor = self
            .processor
            .take()
            .ok_or_else(|| PlatformError::Backend("аудиопроцессор не подключён".into()))?;
        if let Err(error) = processor.prepare(self.spec) {
            self.processor = Some(processor);
            return Err(PlatformError::Backend(error.to_string()));
        }
        if let Err(error) = self
            .last_error
            .lock()
            .map(|mut slot| *slot = None)
            .map_err(|_| PlatformError::DeviceLost)
        {
            self.processor = Some(processor);
            return Err(error);
        }
        let buffer = match AudioBuffer::new(self.spec, usize::from(self.spec.block_size)) {
            Ok(buffer) => buffer,
            Err(error) => {
                self.processor = Some(processor);
                return Err(PlatformError::Backend(error.to_string()));
            }
        };
        let pcm = match open_pcm(self.spec) {
            Ok(pcm) => pcm,
            Err(error) => {
                self.processor = Some(processor);
                return Err(error);
            }
        };

        let running = Arc::clone(&self.running);
        let worker_running = Arc::clone(&running);
        let error_slot = Arc::clone(&self.last_error);
        let stats = Arc::clone(&self.stats);
        let handoff = Arc::new(Mutex::new(Some(processor)));
        let worker_handoff = Arc::clone(&handoff);
        let spawned = thread::Builder::new()
            .name("3tone-alsa".into())
            .spawn(move || {
                let Some(mut processor) = worker_handoff
                    .lock()
                    .ok()
                    .and_then(|mut guard| guard.take())
                else {
                    worker_running.store(false, Ordering::Release);
                    if let Ok(mut slot) = error_slot.lock() {
                        *slot = Some("сбой передачи аудиопроцессора в рабочий поток".into());
                    }
                    return (
                        None,
                        Err("сбой передачи аудиопроцессора в рабочий поток".into()),
                    );
                };
                let result = pump_audio(pcm, buffer, processor.as_mut(), &worker_running, &stats);
                worker_running.store(false, Ordering::Release);
                if let Ok(mut slot) = error_slot.lock() {
                    *slot = result.as_ref().err().cloned();
                }
                (Some(processor), result)
            });
        let worker = match spawned {
            Ok(worker) => worker,
            Err(error) => {
                if let Some(processor) = handoff.lock().ok().and_then(|mut guard| guard.take()) {
                    self.processor = Some(processor);
                }
                return Err(PlatformError::Backend(format!(
                    "не удалось запустить поток аудио: {error}"
                )));
            }
        };
        running.store(true, Ordering::Release);
        self.worker = Some(worker);
        Ok(())
    }

    fn stop(&mut self) -> Result<(), PlatformError> {
        let was_running = self.running.swap(false, Ordering::AcqRel);
        if let Some(worker) = self.worker.take() {
            match worker.join() {
                Ok((Some(processor), Ok(()))) => self.processor = Some(processor),
                Ok((Some(processor), Err(error))) => {
                    if let Ok(mut slot) = self.last_error.lock() {
                        *slot = Some(error);
                    }
                    self.processor = Some(processor);
                }
                Ok((None, Err(error))) => {
                    if let Ok(mut slot) = self.last_error.lock() {
                        *slot = Some(error);
                    }
                }
                Ok((None, Ok(()))) => {}
                Err(_) => {
                    if let Ok(mut slot) = self.last_error.lock() {
                        *slot = Some("рабочий поток ALSA завершился паникой".into());
                    }
                }
            }
        }
        if !was_running && self.last_error().is_none() {
            return Err(PlatformError::Backend("устройство уже остановлено".into()));
        }
        if let Some(message) = self.last_error() {
            return Err(PlatformError::Backend(message));
        }
        Ok(())
    }
}

impl Drop for AlsaOutput {
    fn drop(&mut self) {
        if self.running.load(Ordering::Acquire) || self.worker.is_some() {
            let _ = self.stop();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_nodes::SineOscillator;

    fn processor() -> Box<dyn AudioProcessor> {
        Box::new(SineOscillator::new(440.0, 0.2).unwrap())
    }

    #[test]
    fn output_rejects_invalid_config_before_touching_alsa() {
        let spec = AudioSpec {
            sample_rate: 0,
            channels: 2,
            block_size: 256,
        };
        assert!(AlsaOutput::new(spec, processor()).is_err());
    }

    #[test]
    fn output_holds_spec_and_processor_until_started() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 256,
        };
        let output = AlsaOutput::new(spec, processor()).unwrap();
        assert_eq!(output.spec(), spec);
        assert!(!output.running.load(Ordering::Acquire));
        assert!(output.last_error().is_none());
    }

    struct FailingPrepare;
    impl AudioProcessor for FailingPrepare {
        fn prepare(&mut self, _spec: AudioSpec) -> Result<(), crate::audio_nodes::AudioNodeError> {
            Err(crate::audio_nodes::AudioNodeError::InvalidParameter)
        }
        fn process(
            &mut self,
            _buffer: &mut AudioBuffer,
        ) -> Result<(), crate::audio_nodes::AudioNodeError> {
            Ok(())
        }
        fn reset(&mut self) {}
    }

    #[test]
    fn failed_prepare_keeps_processor_for_restart() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 256,
        };
        let mut output = AlsaOutput::new(spec, Box::new(FailingPrepare)).unwrap();
        assert!(output.start().is_err());
        assert!(output.processor.is_some());
        assert!(output.last_error().is_none());
        assert!(output.start().is_err());
        assert!(output.processor.is_some());
    }
}
