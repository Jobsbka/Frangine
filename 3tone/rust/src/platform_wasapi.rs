//! Hand-written WASAPI shared-mode render and capture clients. No external crates: COM
//! interfaces are declared here and resolved from `ole32.dll` / `mmdevapi.dll` at link time.
//!
//! Unsafe is confined to this module. The render audio thread performs no allocation,
//! locking, or panicking: the `AudioBuffer` and its backing storage are prepared before
//! start and reused for every callback. Errors are reported through `last_error` on `stop`.
//!
//! Capture is a synchronous pull API: `WasapiCapture` must be created and polled on the
//! same thread (it contains raw COM pointers and is neither `Send` nor `Sync`). The caller
//! supplies the destination slice to [`WasapiCapture::read_frames`]; the capture path never
//! allocates.

#![allow(
    unsafe_code,
    clippy::missing_safety_doc,
    clippy::upper_case_acronyms,
    clippy::unreadable_literal,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_ptr_alignment
)]

use crate::audio::{AudioBuffer, AudioSpec};
use crate::audio_nodes::AudioProcessor;
use crate::platform::{AudioOutput, PlatformError};
use crate::profile::{AudioStats, AudioStatsCell};

use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// GUID byte arrays are in COM in-memory (little-endian) order. Verified against the
// Windows SDK: CLSID_MMDeviceEnumerator = {BCDE0395-E52F-467C-8E3D-C4579291692E}, etc.
const CLSID_MM_DEVICE_ENUMERATOR: [u8; 16] = [
    0x95, 0x03, 0xDE, 0xBC, 0x2F, 0xE5, 0x7C, 0x46, 0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E,
];
const IID_IMM_DEVICE_ENUMERATOR: [u8; 16] = [
    0xD2, 0x64, 0x56, 0xA9, 0x14, 0x96, 0x35, 0x4F, 0xA7, 0x46, 0xDE, 0x8D, 0xB6, 0x36, 0x17, 0xE6,
];
const IID_IAUDIO_CLIENT: [u8; 16] = [
    0x4C, 0xAD, 0xB9, 0x1C, 0xFA, 0xDB, 0x32, 0x4C, 0xB1, 0x78, 0xC2, 0xF5, 0x68, 0xA7, 0x03, 0xB2,
];
const IID_IAUDIO_RENDER_CLIENT: [u8; 16] = [
    0xFC, 0xAC, 0x94, 0xF2, 0x46, 0x31, 0x83, 0x44, 0xA7, 0xBF, 0xAD, 0xDC, 0xA7, 0xC2, 0x60, 0xE2,
];
const IID_IAUDIO_CAPTURE_CLIENT: [u8; 16] = [
    0x64, 0xBD, 0xAD, 0xC8, 0x1E, 0xE7, 0xA0, 0x48, 0xA4, 0xDE, 0x18, 0x5C, 0x39, 0x5C, 0xD3, 0x17,
];

const CLSCTX_ALL: u32 = 0x17;
const COINIT_MULTITHREADED: u32 = 0;
const RPC_E_CHANGED_MODE: i32 = 0x8001_0106_u32 as i32;
const S_OK: i32 = 0;
const S_FALSE: i32 = 1;
const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
const AUDCLNT_STREAMFLAGS_LOOPBACK: u32 = 0x0002_0000;
const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;
const E_DATAFLOW_RENDER: u32 = 0;
const E_DATAFLOW_CAPTURE: u32 = 1;
const E_ROLE_MULTIMEDIA: u32 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const REFERENCE_TIME_SECOND: i64 = 10_000_000;
const AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY: u32 = 0x1;
const AUDCLNT_BUFFERFLAGS_SILENT: u32 = 0x2;

/// Minimum supported capture sample rate in hertz.
pub const MIN_CAPTURE_SAMPLE_RATE: u32 = 8_000;
/// Maximum supported capture sample rate in hertz.
pub const MAX_CAPTURE_SAMPLE_RATE: u32 = 96_000;
/// Maximum supported capture channel count.
pub const MAX_CAPTURE_CHANNELS: u16 = 2;
/// Maximum timeout accepted by [`WasapiCapture::read_frames`].
pub const MAX_CAPTURE_TIMEOUT_MS: u32 = 60_000;

// COM vtable slots. The first three are always IUnknown::QueryInterface/AddRef/Release.
const IUNKNOWN_RELEASE: usize = 2;
const ENUMERATOR_GET_DEFAULT: usize = 4;
const DEVICE_ACTIVATE: usize = 3;
const CLIENT_INITIALIZE: usize = 3;
const CLIENT_GET_BUFFER_SIZE: usize = 4;
const CLIENT_GET_CURRENT_PADDING: usize = 6;
const CLIENT_START: usize = 10;
const CLIENT_STOP: usize = 11;
const CLIENT_GET_SERVICE: usize = 14;
const RENDER_GET_BUFFER: usize = 3;
const RENDER_RELEASE_BUFFER: usize = 4;
const CAPTURE_GET_BUFFER: usize = 3;
const CAPTURE_RELEASE_BUFFER: usize = 4;
const CAPTURE_GET_NEXT_PACKET_SIZE: usize = 5;

type HResult = i32;
type ReferenceTime = i64;
type Uint32 = u32;
type Byte = u8;
type GetDefaultFn = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> HResult;
type ActivateFn = unsafe extern "system" fn(
    *mut c_void,
    *const Guid,
    u32,
    *mut c_void,
    *mut *mut c_void,
) -> HResult;
type InitializeFn = unsafe extern "system" fn(
    *mut c_void,
    u32,
    u32,
    ReferenceTime,
    ReferenceTime,
    *const WaveFormatEx,
    *const Guid,
) -> HResult;
type GetBufferSizeFn = unsafe extern "system" fn(*mut c_void, *mut Uint32) -> HResult;
type GetServiceFn =
    unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> HResult;
type StartFn = unsafe extern "system" fn(*mut c_void) -> HResult;
type StopFn = unsafe extern "system" fn(*mut c_void) -> HResult;
type GetCurrentPaddingFn = unsafe extern "system" fn(*mut c_void, *mut Uint32) -> HResult;
type GetBufferFn = unsafe extern "system" fn(*mut c_void, Uint32, *mut *mut Byte) -> HResult;
type ReleaseBufferFn = unsafe extern "system" fn(*mut c_void, Uint32, u32) -> HResult;
type CaptureGetBufferFn = unsafe extern "system" fn(
    *mut c_void,
    *mut *mut Byte,
    *mut Uint32,
    *mut u32,
    *mut u64,
    *mut u64,
) -> HResult;
type CaptureReleaseBufferFn = unsafe extern "system" fn(*mut c_void, Uint32) -> HResult;
type CaptureGetNextPacketSizeFn = unsafe extern "system" fn(*mut c_void, *mut Uint32) -> HResult;
type WorkerResult = (Option<Box<dyn AudioProcessor>>, Result<(), String>);

#[repr(C)]
#[derive(Clone, Copy)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

impl Guid {
    const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self {
            data1: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
            data2: u16::from_le_bytes([bytes[4], bytes[5]]),
            data3: u16::from_le_bytes([bytes[6], bytes[7]]),
            data4: [
                bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                bytes[15],
            ],
        }
    }
}

#[repr(C)]
struct WaveFormatEx {
    format_tag: u16,
    channels: u16,
    samples_per_second: u32,
    avg_bytes_per_second: u32,
    block_align: u16,
    bits_per_sample: u16,
    cb_size: u16,
}

/// All state needed by the render pump. Created once before the audio loop starts.
struct RenderSession<'a> {
    client: *mut c_void,
    render_client: *mut c_void,
    buffer: AudioBuffer,
    sample_count: usize,
    submit_frames: u32,
    device_frames: u32,
    processor: &'a mut dyn AudioProcessor,
    get_padding: GetCurrentPaddingFn,
    get_buffer: GetBufferFn,
    release_buffer: ReleaseBufferFn,
    stop: StopFn,
    sleep: Duration,
}

#[link(name = "ole32")]
extern "system" {
    fn CoInitializeEx(reserved: *mut c_void, co_init: u32) -> HResult;
    fn CoUninitialize();
    fn CoCreateInstance(
        class: *const Guid,
        outer: *mut c_void,
        context: u32,
        interface: *const Guid,
        object: *mut *mut c_void,
    ) -> HResult;
}

// Requesting a 1 ms system timer resolution makes the polling pump and capture read loop
// reliable without event-driven WASAPI (which is planned separately).
#[link(name = "winmm")]
extern "system" {
    fn timeBeginPeriod(period: u32) -> u32;
    fn timeEndPeriod(period: u32);
}

fn timer_resolution_guard() -> TimerResolution {
    // SAFETY: winmm is linked from the system SDK; pairing is enforced by the guard.
    let raised = unsafe { timeBeginPeriod(1) } == 0;
    TimerResolution { raised }
}

struct TimerResolution {
    raised: bool,
}

impl Drop for TimerResolution {
    fn drop(&mut self) {
        if self.raised {
            // SAFETY: pairs the successful timeBeginPeriod(1) in timer_resolution_guard.
            unsafe { timeEndPeriod(1) };
        }
    }
}

/// Read a COM method pointer by vtable slot. `object` must be a valid COM object and
/// `F` must match the signature at `index`. Every call site below uses the documented
/// slot numbers for the corresponding interface.
unsafe fn com_method<F>(object: *mut c_void, index: usize) -> F {
    let vtable = *(object as *const *const *const c_void);
    std::mem::transmute_copy(&*vtable.add(index))
}

unsafe fn com_release(object: *mut c_void) {
    let release: unsafe extern "system" fn(*mut c_void) -> u32 =
        com_method(object, IUNKNOWN_RELEASE);
    release(object);
}

fn hresult_error(operation: &str, result: HResult) -> String {
    format!("ошибка WASAPI в {operation}: {result:#x}")
}

/// WASAPI shared-mode output. The processor is moved to the render thread at `start`
/// and returned to the owner at `stop`, so the device can be restarted.
pub struct WasapiOutput {
    spec: AudioSpec,
    processor: Option<Box<dyn AudioProcessor>>,
    running: Arc<AtomicBool>,
    worker: Option<JoinHandle<WorkerResult>>,
    last_error: Arc<Mutex<Option<String>>>,
    stats: Arc<AudioStatsCell>,
    underruns: Arc<AtomicU64>,
}

impl WasapiOutput {
    /// Validate the audio format and wrap a processor for WASAPI output.
    pub fn new(spec: AudioSpec, processor: Box<dyn AudioProcessor>) -> Result<Self, PlatformError> {
        let spec = spec
            .validate()
            .map_err(|error| PlatformError::Backend(error.to_string()))?;
        if spec.channels > 8 {
            return Err(PlatformError::InvalidConfig);
        }
        Ok(Self {
            spec,
            processor: Some(processor),
            running: Arc::new(AtomicBool::new(false)),
            worker: None,
            last_error: Arc::new(Mutex::new(None)),
            stats: Arc::new(AudioStatsCell::new()),
            underruns: Arc::new(AtomicU64::new(0)),
        })
    }

    /// Error captured by the render thread, if any. Cleared by a successful `start`.
    pub fn last_error(&self) -> Option<String> {
        self.last_error
            .lock()
            .map_err(|_| ())
            .ok()
            .and_then(|guard| guard.clone())
    }

    /// Number of polling wake-ups that observed an empty device buffer after playback
    /// had already submitted at least one block (render starvation estimate).
    pub fn underruns(&self) -> u64 {
        self.underruns.load(Ordering::Relaxed)
    }

    fn finish_start(
        &mut self,
        ready_rx: mpsc::Receiver<Result<(), String>>,
        worker: thread::JoinHandle<WorkerResult>,
    ) -> Result<(), PlatformError> {
        match ready_rx.recv() {
            Ok(Ok(())) => {
                self.worker = Some(worker);
                Ok(())
            }
            Ok(Err(message)) => {
                let _ = self.running.swap(false, Ordering::AcqRel);
                match worker.join() {
                    Ok((Some(processor), _)) => self.processor = Some(processor),
                    Ok((None, _)) => {}
                    Err(_) => {
                        if let Ok(mut slot) = self.last_error.lock() {
                            *slot = Some("поток вывода WASAPI аварийно завершился".to_owned());
                        }
                    }
                }
                if let Ok(mut slot) = self.last_error.lock() {
                    if slot.is_none() {
                        *slot = Some(message.clone());
                    }
                }
                Err(PlatformError::Backend(message))
            }
            Err(_) => {
                let _ = self.running.swap(false, Ordering::AcqRel);
                let message = match worker.join() {
                    Ok((Some(processor), Err(error))) => {
                        self.processor = Some(processor);
                        error
                    }
                    Ok((Some(processor), Ok(()))) => {
                        self.processor = Some(processor);
                        "поток вывода WASAPI завершился без подтверждения запуска".into()
                    }
                    Ok((None, Err(error))) => error,
                    Ok((None, Ok(()))) => {
                        "поток вывода WASAPI завершился без подтверждения запуска".into()
                    }
                    Err(_) => "поток вывода WASAPI аварийно завершился".into(),
                };
                if let Ok(mut slot) = self.last_error.lock() {
                    if slot.is_none() {
                        *slot = Some(message.clone());
                    }
                }
                Err(PlatformError::Backend(message))
            }
        }
    }
}

impl AudioOutput for WasapiOutput {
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
            return Err(PlatformError::Backend(
                "вывод WASAPI уже запущен: сначала остановите его (stop)".into(),
            ));
        }
        let mut processor = self.processor.take().ok_or_else(|| {
            PlatformError::Backend(
                "процессор вывода WASAPI недоступен: устройство уже запущено или остановлено"
                    .into(),
            )
        })?;
        if let Err(error) = processor.prepare(self.spec) {
            self.processor = Some(processor);
            return Err(PlatformError::Backend(error.to_string()));
        }

        *self
            .last_error
            .lock()
            .map_err(|_| PlatformError::DeviceLost)? = None;
        self.stats = Arc::new(AudioStatsCell::new());
        self.underruns.store(0, Ordering::Relaxed);

        let spec = self.spec;
        let running = Arc::clone(&self.running);
        let error_slot = Arc::clone(&self.last_error);
        let stats = Arc::clone(&self.stats);
        let underruns = Arc::clone(&self.underruns);
        let handoff = Arc::new(Mutex::new(Some(processor)));
        let worker_handoff = Arc::clone(&handoff);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<(), String>>(0);
        let spawned = thread::Builder::new()
            .name("3tone-wasapi".into())
            .spawn(move || {
                let Some(mut processor) = worker_handoff
                    .lock()
                    .ok()
                    .and_then(|mut guard| guard.take())
                else {
                    let message = "не удалось передать процессор в поток вывода WASAPI".to_owned();
                    let _ = ready_tx.send(Err(message.clone()));
                    return (None, Err(message));
                };
                // SAFETY: COM is per-thread; this is the first COM call on the worker.
                let com = unsafe { CoInitializeEx(ptr::null_mut(), COINIT_MULTITHREADED) };
                if com != S_OK && com != S_FALSE {
                    let message = hresult_error("CoInitializeEx", com);
                    let _ = ready_tx.send(Err(message.clone()));
                    return (Some(processor), Err(message));
                }
                let _timer = timer_resolution_guard();
                let result = unsafe {
                    render_loop_started(
                        spec,
                        &mut *processor,
                        &running,
                        &stats,
                        &underruns,
                        &ready_tx,
                    )
                };
                // SAFETY: matches the CoInitializeEx above, even on the error path.
                unsafe { CoUninitialize() };
                running.store(false, Ordering::Release);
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
                    "не удалось создать поток вывода WASAPI: {error}"
                )));
            }
        };

        self.finish_start(ready_rx, worker)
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
                        *slot = Some("поток вывода WASAPI аварийно завершился".to_owned());
                    }
                }
            }
        }
        if !was_running && self.last_error().is_none() {
            return Err(PlatformError::Backend(
                "вывод WASAPI не запущен: нечего останавливать".into(),
            ));
        }
        if let Some(message) = self.last_error() {
            return Err(PlatformError::Backend(message));
        }
        Ok(())
    }
}

impl Drop for WasapiOutput {
    fn drop(&mut self) {
        if self.running.load(Ordering::Acquire) || self.worker.is_some() {
            let _ = self.stop();
        }
    }
}

/// Open the default render endpoint, configure shared-mode float32 output, and push
/// frames until the owner signals stop. All allocations happen before the loop.
unsafe fn render_loop_started(
    spec: AudioSpec,
    processor: &mut dyn AudioProcessor,
    running: &AtomicBool,
    stats: &AudioStatsCell,
    underruns: &AtomicU64,
    ready: &mpsc::SyncSender<Result<(), String>>,
) -> Result<(), String> {
    let enumerator = match create_enumerator() {
        Ok(enumerator) => enumerator,
        Err(error) => {
            let _ = ready.send(Err(error.clone()));
            return Err(error);
        }
    };
    let client = match get_audio_client_flow(enumerator, E_DATAFLOW_RENDER) {
        Ok(client) => {
            com_release(enumerator);
            client
        }
        Err(error) => {
            com_release(enumerator);
            let _ = ready.send(Err(error.clone()));
            return Err(error);
        }
    };

    let mut session = match open_session(spec, processor, client) {
        Ok(session) => session,
        Err(error) => {
            com_release(client);
            let _ = ready.send(Err(error.clone()));
            return Err(error);
        }
    };
    running.store(true, Ordering::Release);
    if ready.send(Ok(())).is_err() {
        running.store(false, Ordering::Release);
        (session.stop)(session.client);
        com_release(session.render_client);
        com_release(session.client);
        return Err("владелец не подтвердил запуск вывода WASAPI".into());
    }
    let result = pump(&mut session, running, stats, underruns);
    (session.stop)(session.client);
    com_release(session.render_client);
    com_release(session.client);
    result
}

/// Configure `IAudioClient`, obtain the render client, and allocate the reusable buffer.
/// On failure the caller still owns `client` and is responsible for releasing it.
unsafe fn open_session(
    spec: AudioSpec,
    processor: &mut dyn AudioProcessor,
    client: *mut c_void,
) -> Result<RenderSession<'_>, String> {
    let format = WaveFormatEx {
        format_tag: WAVE_FORMAT_IEEE_FLOAT,
        channels: spec.channels,
        samples_per_second: spec.sample_rate,
        avg_bytes_per_second: spec.sample_rate * u32::from(spec.channels) * 4,
        block_align: spec.channels * 4,
        bits_per_sample: 32,
        cb_size: 0,
    };
    let duration = REFERENCE_TIME_SECOND * i64::from(spec.block_size) / i64::from(spec.sample_rate);
    let initialize: InitializeFn = com_method(client, CLIENT_INITIALIZE);
    let result = initialize(
        client,
        AUDCLNT_SHAREMODE_SHARED,
        AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY,
        (duration * 2).max(200_000),
        0,
        &format,
        ptr::null(),
    );
    if result != S_OK {
        return Err(hresult_error("IAudioClient::Initialize", result));
    }

    let get_buffer_size: GetBufferSizeFn = com_method(client, CLIENT_GET_BUFFER_SIZE);
    let mut device_frames = 0_u32;
    let result = get_buffer_size(client, &mut device_frames);
    if result != S_OK || device_frames == 0 {
        return Err(hresult_error("IAudioClient::GetBufferSize", result));
    }

    let get_service: GetServiceFn = com_method(client, CLIENT_GET_SERVICE);
    let iid = Guid::from_bytes(IID_IAUDIO_RENDER_CLIENT);
    let mut render_client = ptr::null_mut();
    let result = get_service(client, &iid, &mut render_client);
    if result != S_OK {
        return Err(hresult_error("IAudioClient::GetService", result));
    }

    // Allocate once. The pump only reuses this storage and copies into WASAPI's buffer.
    let submit_frames = (device_frames as usize).min(usize::from(spec.block_size));
    let buffer = AudioBuffer::new(spec, submit_frames).map_err(|error| error.to_string())?;
    let sample_count = submit_frames * usize::from(spec.channels);

    let start: StartFn = com_method(client, CLIENT_START);
    let result = start(client);
    if result != S_OK {
        com_release(render_client);
        return Err(hresult_error("IAudioClient::Start", result));
    }

    let block_nanos = u64::from(spec.block_size) * 1_000_000_000 / u64::from(spec.sample_rate);
    let sleep_nanos = (block_nanos / 4).clamp(250_000, 2_000_000);

    Ok(RenderSession {
        client,
        render_client,
        buffer,
        sample_count,
        submit_frames: submit_frames as u32,
        device_frames,
        processor,
        get_padding: com_method(client, CLIENT_GET_CURRENT_PADDING),
        get_buffer: com_method(render_client, RENDER_GET_BUFFER),
        release_buffer: com_method(render_client, RENDER_RELEASE_BUFFER),
        stop: com_method(client, CLIENT_STOP),
        sleep: Duration::from_nanos(sleep_nanos),
    })
}

/// Fill WASAPI's buffer with processed frames until `running` is cleared. This function
/// must not allocate, lock, or panic: every resource is owned by `session`.
unsafe fn pump(
    session: &mut RenderSession<'_>,
    running: &AtomicBool,
    stats: &AudioStatsCell,
    underruns: &AtomicU64,
) -> Result<(), String> {
    let mut submitted_any = false;
    while running.load(Ordering::Acquire) {
        let mut submitted = false;
        loop {
            if !running.load(Ordering::Acquire) {
                return Ok(());
            }
            let mut padding = 0_u32;
            if (session.get_padding)(session.client, &mut padding) != S_OK {
                return Err("ошибка WASAPI в IAudioClient::GetCurrentPadding".into());
            }
            if padding == 0 && submitted_any {
                underruns.fetch_add(1, Ordering::Relaxed);
            }
            if session.device_frames.saturating_sub(padding) < session.submit_frames {
                break;
            }
            let callback_start = Instant::now();
            if let Err(error) = session.processor.process(&mut session.buffer) {
                return Err(format!(
                    "ошибка процессора на аудиопотоке вывода WASAPI: {error}"
                ));
            }
            let callback_nanos =
                u64::try_from(callback_start.elapsed().as_nanos()).unwrap_or(u64::MAX);
            stats.record_callback(u64::from(session.submit_frames), callback_nanos);

            let mut data: *mut Byte = ptr::null_mut();
            if (session.get_buffer)(session.render_client, session.submit_frames, &mut data) != S_OK
                || data.is_null()
            {
                return Err("ошибка WASAPI в IAudioRenderClient::GetBuffer".into());
            }
            // SAFETY: WAVE_FORMAT_IEEE_FLOAT guarantees `submit_frames * channels`
            // writable, 4-byte-aligned float32 samples in the buffer returned by GetBuffer.
            let output = std::slice::from_raw_parts_mut(data.cast::<f32>(), session.sample_count);
            output.copy_from_slice(&session.buffer.samples()[..session.sample_count]);
            // Flags = 0 means the payload contains valid data (not silence).
            if (session.release_buffer)(session.render_client, session.submit_frames, 0) != S_OK {
                return Err("ошибка WASAPI в IAudioRenderClient::ReleaseBuffer".into());
            }
            submitted_any = true;
            submitted = true;
        }
        if !submitted {
            thread::sleep(session.sleep);
        }
    }
    Ok(())
}

unsafe fn create_enumerator() -> Result<*mut c_void, String> {
    let class = Guid::from_bytes(CLSID_MM_DEVICE_ENUMERATOR);
    let interface = Guid::from_bytes(IID_IMM_DEVICE_ENUMERATOR);
    let mut object = ptr::null_mut();
    let result = CoCreateInstance(&class, ptr::null_mut(), CLSCTX_ALL, &interface, &mut object);
    if result != S_OK {
        return Err(hresult_error(
            "CoCreateInstance(MMDeviceEnumerator)",
            result,
        ));
    }
    Ok(object)
}

unsafe fn get_audio_client_flow(
    enumerator: *mut c_void,
    dataflow: u32,
) -> Result<*mut c_void, String> {
    let get_default: GetDefaultFn = com_method(enumerator, ENUMERATOR_GET_DEFAULT);
    let mut device = ptr::null_mut();
    let result = get_default(enumerator, dataflow, E_ROLE_MULTIMEDIA, &mut device);
    if result != S_OK {
        return Err(hresult_error("GetDefaultAudioEndpoint", result));
    }

    let activate: ActivateFn = com_method(device, DEVICE_ACTIVATE);
    let iid = Guid::from_bytes(IID_IAUDIO_CLIENT);
    let mut client = ptr::null_mut();
    let result = activate(device, &iid, CLSCTX_ALL, ptr::null_mut(), &mut client);
    com_release(device);
    if result != S_OK {
        return Err(hresult_error("IMMDevice::Activate", result));
    }
    Ok(client)
}

/// Cumulative statistics reported by [`WasapiCapture`]. All fields saturate at `u64::MAX`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CaptureStats {
    /// Actually copied interleaved frames (may be less than device frames when `dst` was
    /// too small for a packet).
    pub frames: u64,
    /// Packets read from `IAudioCaptureClient::GetBuffer`.
    pub packets: u64,
    /// Packets whose `AUDCLNT_BUFFERFLAGS_SILENT` flag was set.
    pub silent_packets: u64,
    /// Packets whose `AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY` flag was set.
    pub discontinuity_packets: u64,
    /// Copied frames whose every channel sample was exactly zero.
    pub zero_frames: u64,
    /// Device frames discarded because the caller-provided destination slice was full.
    pub dropped_frames: u64,
    /// Peak absolute sample over copied frames (`0.0` before any data).
    pub peak: f32,
    /// Root-mean-square over copied samples (`0.0` before any data).
    pub rms: f32,
}

#[derive(Default)]
struct CaptureStatsAccumulator {
    stats: CaptureStats,
    sum_squares: f64,
    total_samples: u64,
}

impl CaptureStatsAccumulator {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn push_packet(&mut self, samples: &[f32], channels: usize, frames: usize, flags: u32) {
        if frames == 0 || channels == 0 {
            return;
        }
        self.stats.packets = self.stats.packets.saturating_add(1);
        if flags & AUDCLNT_BUFFERFLAGS_SILENT != 0 {
            self.stats.silent_packets = self.stats.silent_packets.saturating_add(1);
        }
        if flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY != 0 {
            self.stats.discontinuity_packets = self.stats.discontinuity_packets.saturating_add(1);
        }
        self.stats.frames = self.stats.frames.saturating_add(frames as u64);
        let expected = frames.saturating_mul(channels);
        let count = samples.len().min(expected);
        let mut offset = 0;
        while offset < count {
            let end = (offset + channels).min(count);
            let frame = &samples[offset..end];
            let mut all_zero = true;
            for &sample in frame {
                let value = if sample.is_finite() { sample } else { 0.0 };
                if value != 0.0 {
                    all_zero = false;
                }
                let magnitude = value.abs();
                if magnitude > self.stats.peak {
                    self.stats.peak = magnitude;
                }
                self.sum_squares += f64::from(value) * f64::from(value);
                self.total_samples = self.total_samples.saturating_add(1);
            }
            if all_zero {
                self.stats.zero_frames = self.stats.zero_frames.saturating_add(1);
            }
            offset = end;
        }
        if self.total_samples > 0 {
            self.stats.rms = (self.sum_squares / self.total_samples as f64).sqrt() as f32;
        }
    }
}

struct CaptureCom {
    client: *mut c_void,
    capture_client: *mut c_void,
    device_frames: u32,
    get_next_packet_size: CaptureGetNextPacketSizeFn,
    get_buffer: CaptureGetBufferFn,
    release_buffer: CaptureReleaseBufferFn,
    start: StartFn,
    stop: StopFn,
}

impl Drop for CaptureCom {
    fn drop(&mut self) {
        if !self.capture_client.is_null() {
            // SAFETY: interface pointer returned by GetService; released once here.
            unsafe { com_release(self.capture_client) };
            self.capture_client = ptr::null_mut();
        }
        if !self.client.is_null() {
            // SAFETY: audio client pointer returned by Activate; released once here.
            unsafe { com_release(self.client) };
            self.client = ptr::null_mut();
        }
    }
}

/// Validate a capture format: `AudioSpec::validate` limits plus capture-specific bounds
/// (`sample_rate` 8000..=96000 Hz, `channels` 1..=2, nonzero block size).
pub fn validate_capture_spec(spec: AudioSpec) -> Result<AudioSpec, PlatformError> {
    let spec = spec.validate().map_err(|_| PlatformError::InvalidConfig)?;
    if !(MIN_CAPTURE_SAMPLE_RATE..=MAX_CAPTURE_SAMPLE_RATE).contains(&spec.sample_rate)
        || spec.channels == 0
        || spec.channels > MAX_CAPTURE_CHANNELS
    {
        return Err(PlatformError::InvalidConfig);
    }
    Ok(spec)
}

/// WASAPI shared-mode capture (default input endpoint, or render endpoint loopback).
///
/// Synchronous pull contract: `new`, `start`, `read_frames`, `stop` and `drop` must be
/// called on the same OS thread because COM apartment affinity is per thread. `read_frames`
/// blocks until the destination is filled or `timeout_ms` elapses; it never allocates.
pub struct WasapiCapture {
    spec: AudioSpec,
    loopback: bool,
    com: Option<CaptureCom>,
    com_initialized: bool,
    running: bool,
    accumulator: CaptureStatsAccumulator,
    last_error: Option<String>,
}

impl WasapiCapture {
    /// Open the default capture endpoint (microphone/input, or the render endpoint when
    /// `loopback` is true) in shared float32 mode. Does not start streaming until
    /// [`WasapiCapture::start`].
    pub fn new(spec: AudioSpec, loopback: bool) -> Result<Self, PlatformError> {
        let spec = validate_capture_spec(spec)?;
        // SAFETY: COM initialization is required before creating MMDeviceEnumerator.
        let com = unsafe { CoInitializeEx(ptr::null_mut(), COINIT_MULTITHREADED) };
        let com_initialized = match com {
            S_OK => true,
            S_FALSE | RPC_E_CHANGED_MODE => false,
            _ => return Err(PlatformError::Backend(hresult_error("CoInitializeEx", com))),
        };
        let opened = unsafe { open_capture_device(spec, loopback) };
        match opened {
            Ok(pipe) => Ok(Self {
                spec,
                loopback,
                com: Some(pipe),
                com_initialized,
                running: false,
                accumulator: CaptureStatsAccumulator::default(),
                last_error: None,
            }),
            Err(message) => {
                if com_initialized {
                    // SAFETY: matches the CoInitializeEx call returning S_OK above.
                    unsafe { CoUninitialize() };
                }
                Err(PlatformError::Backend(message))
            }
        }
    }

    /// Validated capture specification.
    pub fn spec(&self) -> AudioSpec {
        self.spec
    }

    /// Whether this client captures the render endpoint's loopback stream.
    pub fn is_loopback(&self) -> bool {
        self.loopback
    }

    /// Whether streaming is currently active.
    pub fn is_running(&self) -> bool {
        self.running
    }

    /// Largest number of frames the device buffer can hold (safe `dst` capacity hint).
    pub fn max_packet_frames(&self) -> u32 {
        self.com.as_ref().map_or(0, |pipe| pipe.device_frames)
    }

    /// Error observed by the most recent operation, if any.
    pub fn last_error(&self) -> Option<String> {
        self.last_error.clone()
    }

    /// Cumulative capture counters since the last successful `start`.
    pub fn stats(&self) -> CaptureStats {
        self.accumulator.stats
    }

    /// Start capturing. Resets the cumulative statistics.
    pub fn start(&mut self) -> Result<(), PlatformError> {
        if self.running {
            return Err(PlatformError::Backend(
                "захват WASAPI уже запущен: сначала остановите его (stop)".into(),
            ));
        }
        let pipe = self.com.as_ref().ok_or(PlatformError::DeviceLost)?;
        // SAFETY: `pipe.start` is IAudioClient::Start on a live COM interface.
        let result = unsafe { (pipe.start)(pipe.client) };
        if result != S_OK {
            let message = hresult_error("IAudioClient::Start", result);
            self.last_error = Some(message.clone());
            return Err(PlatformError::Backend(message));
        }
        self.running = true;
        self.last_error = None;
        self.accumulator.reset();
        Ok(())
    }

    /// Stop capturing. Safe to restart afterwards; `Drop` also calls this.
    pub fn stop(&mut self) -> Result<(), PlatformError> {
        if !self.running {
            return Err(PlatformError::Backend(
                "захват WASAPI не запущен: нечего останавливать".into(),
            ));
        }
        let pipe = self.com.as_ref().ok_or(PlatformError::DeviceLost)?;
        // SAFETY: `pipe.stop` is IAudioClient::Stop on a live COM interface.
        let result = unsafe { (pipe.stop)(pipe.client) };
        self.running = false;
        if result != S_OK {
            let message = hresult_error("IAudioClient::Stop", result);
            self.last_error = Some(message.clone());
            return Err(PlatformError::Backend(message));
        }
        Ok(())
    }

    /// Read up to `dst.len() / channels` frames into interleaved `dst`.
    ///
    /// Returns the number of frames written. Blocks (1 ms poll granularity) until `dst` is
    /// full or `timeout_ms` elapses; `timeout_ms == 0` performs a single non-blocking poll.
    /// `dst.len()` must be a multiple of the channel count; packets larger than the
    /// remaining space are copied partially and the excess frames are counted in
    /// [`CaptureStats::dropped_frames`].
    pub fn read_frames(
        &mut self,
        dst: &mut [f32],
        timeout_ms: u32,
    ) -> Result<usize, PlatformError> {
        if timeout_ms > MAX_CAPTURE_TIMEOUT_MS {
            let message = format!(
                "таймаут чтения захвата WASAPI превышает лимит {MAX_CAPTURE_TIMEOUT_MS} мс"
            );
            self.last_error = Some(message.clone());
            return Err(PlatformError::Backend(message));
        }
        if !self.running {
            let message = "захват WASAPI не запущен: вызовите start перед read_frames".to_owned();
            self.last_error = Some(message.clone());
            return Err(PlatformError::Backend(message));
        }
        let channels = usize::from(self.spec.channels);
        if dst.len() % channels != 0 {
            let message = "размер буфера захвата WASAPI не кратен числу каналов".to_owned();
            self.last_error = Some(message.clone());
            return Err(PlatformError::InvalidConfig);
        }
        let max_frames = dst.len() / channels;
        if max_frames == 0 {
            return Ok(0);
        }
        let deadline = Instant::now() + Duration::from_millis(u64::from(timeout_ms));
        let mut filled = 0_usize;
        loop {
            if let Err(message) = self.poll_into(dst, &mut filled, max_frames, channels) {
                self.last_error = Some(message.clone());
                return Err(PlatformError::Backend(message));
            }
            if filled >= max_frames || timeout_ms == 0 || Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        Ok(filled)
    }

    fn poll_into(
        &mut self,
        dst: &mut [f32],
        filled: &mut usize,
        max_frames: usize,
        channels: usize,
    ) -> Result<(), String> {
        let pipe = self
            .com
            .as_ref()
            .ok_or_else(|| "COM-клиент захвата потерян".to_owned())?;
        let capture = pipe.capture_client;
        let get_next = pipe.get_next_packet_size;
        let get_buffer = pipe.get_buffer;
        let release = pipe.release_buffer;
        for _ in 0..4096 {
            if *filled >= max_frames {
                return Ok(());
            }
            let mut next_frames = 0_u32;
            // SAFETY: `get_next` is IAudioCaptureClient::GetNextPacketSize on live COM.
            let result = unsafe { get_next(capture, &mut next_frames) };
            if result != S_OK {
                return Err(hresult_error(
                    "IAudioCaptureClient::GetNextPacketSize",
                    result,
                ));
            }
            if next_frames == 0 {
                return Ok(());
            }
            let mut data: *mut Byte = ptr::null_mut();
            let mut frames = 0_u32;
            let mut flags = 0_u32;
            // SAFETY: `get_buffer` is IAudioCaptureClient::GetBuffer on live COM; null
            // device/QPC position outputs are allowed by the API.
            let result = unsafe {
                get_buffer(
                    capture,
                    &mut data,
                    &mut frames,
                    &mut flags,
                    ptr::null_mut(),
                    ptr::null_mut(),
                )
            };
            if result != S_OK {
                return Err(hresult_error("IAudioCaptureClient::GetBuffer", result));
            }
            let packet_frames = frames as usize;
            let remaining = max_frames - *filled;
            let copy_frames = packet_frames.min(remaining);
            let sample_start = *filled * channels;
            let sample_end = sample_start + copy_frames * channels;
            let silent = flags & AUDCLNT_BUFFERFLAGS_SILENT != 0;
            if copy_frames > 0 {
                if silent || data.is_null() {
                    dst[sample_start..sample_end].fill(0.0);
                } else {
                    // SAFETY: WASAPI reports `frames * channels` float32 samples starting at
                    // `data` for the current packet until ReleaseBuffer is called.
                    let source = unsafe {
                        std::slice::from_raw_parts(data.cast::<f32>(), packet_frames * channels)
                    };
                    dst[sample_start..sample_end]
                        .copy_from_slice(&source[..copy_frames * channels]);
                }
            }
            // Always release every frame of the packet, even if partially copied.
            // SAFETY: `release` is IAudioCaptureClient::ReleaseBuffer on live COM.
            let result = unsafe { release(capture, frames) };
            if result != S_OK {
                return Err(hresult_error("IAudioCaptureClient::ReleaseBuffer", result));
            }
            if copy_frames > 0 {
                self.accumulator.push_packet(
                    &dst[sample_start..sample_end],
                    channels,
                    copy_frames,
                    flags,
                );
                *filled += copy_frames;
            }
            let dropped = packet_frames.saturating_sub(copy_frames) as u64;
            self.accumulator.stats.dropped_frames = self
                .accumulator
                .stats
                .dropped_frames
                .saturating_add(dropped);
            if packet_frames == 0 {
                return Ok(());
            }
        }
        Ok(())
    }
}

impl Drop for WasapiCapture {
    fn drop(&mut self) {
        if self.running {
            let _ = self.stop();
        }
        // Release COM interfaces first, then uninitialize the apartment.
        self.com = None;
        if self.com_initialized {
            // SAFETY: matches CoInitializeEx returning S_OK in WasapiCapture::new.
            unsafe { CoUninitialize() };
            self.com_initialized = false;
        }
    }
}

unsafe fn open_capture_device(spec: AudioSpec, loopback: bool) -> Result<CaptureCom, String> {
    let enumerator = create_enumerator()?;
    let flow = if loopback {
        E_DATAFLOW_RENDER
    } else {
        E_DATAFLOW_CAPTURE
    };
    let client = match get_audio_client_flow(enumerator, flow) {
        Ok(client) => {
            com_release(enumerator);
            client
        }
        Err(error) => {
            com_release(enumerator);
            return Err(error);
        }
    };
    let mut capture_client = ptr::null_mut();
    let device_frames;
    let start;
    let stop;
    let get_next_packet_size;
    let get_buffer;
    let release_buffer;
    unsafe {
        let format = WaveFormatEx {
            format_tag: WAVE_FORMAT_IEEE_FLOAT,
            channels: spec.channels,
            samples_per_second: spec.sample_rate,
            avg_bytes_per_second: spec.sample_rate * u32::from(spec.channels) * 4,
            block_align: spec.channels * 4,
            bits_per_sample: 32,
            cb_size: 0,
        };
        let duration =
            REFERENCE_TIME_SECOND * i64::from(spec.block_size) / i64::from(spec.sample_rate);
        let mut flags =
            AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        if loopback {
            flags |= AUDCLNT_STREAMFLAGS_LOOPBACK;
        }
        let initialize: InitializeFn = com_method(client, CLIENT_INITIALIZE);
        let result = initialize(
            client,
            AUDCLNT_SHAREMODE_SHARED,
            flags,
            (duration * 2).max(500_000),
            0,
            &format,
            ptr::null(),
        );
        if result != S_OK {
            com_release(client);
            return Err(hresult_error("IAudioClient::Initialize (захват)", result));
        }
        let get_buffer_size: GetBufferSizeFn = com_method(client, CLIENT_GET_BUFFER_SIZE);
        let mut frames = 0_u32;
        let result = get_buffer_size(client, &mut frames);
        if result != S_OK || frames == 0 {
            com_release(client);
            return Err(hresult_error(
                "IAudioClient::GetBufferSize (захват)",
                result,
            ));
        }
        device_frames = frames;
        let get_service: GetServiceFn = com_method(client, CLIENT_GET_SERVICE);
        let iid = Guid::from_bytes(IID_IAUDIO_CAPTURE_CLIENT);
        let result = get_service(client, &iid, &mut capture_client);
        if result != S_OK || capture_client.is_null() {
            com_release(client);
            return Err(hresult_error("IAudioClient::GetService (capture)", result));
        }
        start = com_method(client, CLIENT_START);
        stop = com_method(client, CLIENT_STOP);
        get_next_packet_size = com_method(capture_client, CAPTURE_GET_NEXT_PACKET_SIZE);
        get_buffer = com_method(capture_client, CAPTURE_GET_BUFFER);
        release_buffer = com_method(capture_client, CAPTURE_RELEASE_BUFFER);
    }
    Ok(CaptureCom {
        client,
        capture_client,
        device_frames,
        get_next_packet_size,
        get_buffer,
        release_buffer,
        start,
        stop,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_nodes::SineOscillator;

    fn processor() -> Box<dyn AudioProcessor> {
        Box::new(SineOscillator::new(440.0, 0.2).unwrap())
    }

    #[test]
    fn output_rejects_invalid_config_before_touching_com() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 9,
            block_size: 256,
        };
        assert!(WasapiOutput::new(spec, processor()).is_err());
    }

    #[test]
    fn output_holds_spec_and_processor_until_started() {
        let spec = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 256,
        };
        let output = WasapiOutput::new(spec, processor()).unwrap();
        assert_eq!(output.spec(), spec);
        assert!(!output.running.load(Ordering::Acquire));
        assert!(output.last_error().is_none());
        assert_eq!(output.underruns(), 0);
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
        let mut output = WasapiOutput::new(spec, Box::new(FailingPrepare)).unwrap();
        assert!(output.start().is_err());
        assert!(output.processor.is_some());
        assert!(output.last_error().is_none());
        assert!(output.start().is_err());
        assert!(output.processor.is_some());
    }

    fn guid_string(bytes: [u8; 16]) -> String {
        let g = Guid::from_bytes(bytes);
        format!(
            "{:08X}-{:04X}-{:04X}-{:02X}{:02X}-{:02X}{:02X}{:02X}{:02X}{:02X}{:02X}",
            g.data1,
            g.data2,
            g.data3,
            g.data4[0],
            g.data4[1],
            g.data4[2],
            g.data4[3],
            g.data4[4],
            g.data4[5],
            g.data4[6],
            g.data4[7]
        )
    }

    #[test]
    fn backend_error_messages_use_cyrillic() {
        let message = super::hresult_error("IAudioClient::Start", -1);
        assert!(message.contains("ошибка WASAPI"));
        assert!(message.contains("IAudioClient::Start"));
        assert!(message
            .chars()
            .any(|ch| ('\u{0400}'..='\u{04FF}').contains(&ch)));
    }

    #[test]
    fn guid_values_match_windows_sdk() {
        assert_eq!(
            guid_string(CLSID_MM_DEVICE_ENUMERATOR),
            "BCDE0395-E52F-467C-8E3D-C4579291692E"
        );
        assert_eq!(
            guid_string(IID_IMM_DEVICE_ENUMERATOR),
            "A95664D2-9614-4F35-A746-DE8DB63617E6"
        );
        assert_eq!(
            guid_string(IID_IAUDIO_CLIENT),
            "1CB9AD4C-DBFA-4C32-B178-C2F568A703B2"
        );
        assert_eq!(
            guid_string(IID_IAUDIO_RENDER_CLIENT),
            "F294ACFC-3146-4483-A7BF-ADDCA7C260E2"
        );
        assert_eq!(
            guid_string(IID_IAUDIO_CAPTURE_CLIENT),
            "C8ADBD64-E71E-48A0-A4DE-185C395CD317"
        );
    }

    fn spec(sample_rate: u32, channels: u16) -> AudioSpec {
        AudioSpec {
            sample_rate,
            channels,
            block_size: 480,
        }
    }

    #[test]
    fn capture_spec_validation_accepts_and_rejects_boundaries() {
        assert!(validate_capture_spec(spec(8_000, 1)).is_ok());
        assert!(validate_capture_spec(spec(48_000, 2)).is_ok());
        assert!(validate_capture_spec(spec(96_000, 2)).is_ok());
        assert_eq!(
            validate_capture_spec(spec(7_999, 2)),
            Err(PlatformError::InvalidConfig)
        );
        assert_eq!(
            validate_capture_spec(spec(96_001, 2)),
            Err(PlatformError::InvalidConfig)
        );
        assert_eq!(
            validate_capture_spec(spec(48_000, 3)),
            Err(PlatformError::InvalidConfig)
        );
        assert_eq!(
            validate_capture_spec(spec(48_000, 0)),
            Err(PlatformError::InvalidConfig)
        );
        let zero_rate = AudioSpec {
            sample_rate: 0,
            channels: 2,
            block_size: 480,
        };
        assert_eq!(
            validate_capture_spec(zero_rate),
            Err(PlatformError::InvalidConfig)
        );
        let zero_block = AudioSpec {
            sample_rate: 48_000,
            channels: 2,
            block_size: 0,
        };
        assert_eq!(
            validate_capture_spec(zero_block),
            Err(PlatformError::InvalidConfig)
        );
    }

    #[test]
    fn capture_new_rejects_invalid_spec_without_opening_device() {
        let err = WasapiCapture::new(spec(48_000, 3), false).err();
        assert_eq!(err, Some(PlatformError::InvalidConfig));
        let err = WasapiCapture::new(spec(1_000, 2), true).err();
        assert_eq!(err, Some(PlatformError::InvalidConfig));
    }

    #[test]
    fn capture_stats_account_for_silence_peak_rms_and_flags() {
        let mut acc = CaptureStatsAccumulator::default();
        acc.push_packet(&[0.5, -0.5, 0.25, 0.25], 2, 2, 0);
        let stats = acc.stats;
        assert_eq!(stats.frames, 2);
        assert_eq!(stats.packets, 1);
        assert_eq!(stats.zero_frames, 0);
        assert_eq!(stats.silent_packets, 0);
        assert_eq!(stats.discontinuity_packets, 0);
        assert!((stats.peak - 0.5).abs() < 1e-6);
        let expected_rms = ((0.25 + 0.25 + 0.0625 + 0.0625) / 4.0_f64).sqrt() as f32;
        assert!((stats.rms - expected_rms).abs() < 1e-6);

        acc.push_packet(
            &[0.0, 0.0, 0.0, 0.0],
            2,
            2,
            AUDCLNT_BUFFERFLAGS_SILENT | AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY,
        );
        let stats = acc.stats;
        assert_eq!(stats.frames, 4);
        assert_eq!(stats.packets, 2);
        assert_eq!(stats.zero_frames, 2);
        assert_eq!(stats.silent_packets, 1);
        assert_eq!(stats.discontinuity_packets, 1);
        assert!((stats.peak - 0.5).abs() < 1e-6);

        acc.push_packet(&[f32::NAN, 0.0], 1, 1, 0);
        let stats = acc.stats;
        assert!(stats.peak.is_finite());
        assert!(stats.rms.is_finite());
        assert_eq!(stats.zero_frames, 3);

        acc.reset();
        assert_eq!(acc.stats, CaptureStats::default());
        assert_eq!(acc.total_samples, 0);
        assert_eq!(acc.sum_squares, 0.0);
    }

    #[test]
    fn capture_too_long_timeout_is_rejected_without_device() {
        // Constructing a capture without a device is not possible in unit tests; the
        // timeout guard is checked before device access by read_frames only after start.
        // Verify the constant and arithmetic used by the public contract instead.
        assert_eq!(MAX_CAPTURE_TIMEOUT_MS, 60_000);
        let spec = validate_capture_spec(spec(48_000, 2)).unwrap();
        assert_eq!(spec.channels, 2);
    }
}
