//! Native host integration: connects the portable game loop to platform-provided
//! windows, graphics contexts, and audio devices. No platform API is referenced here;
//! every backend enters through the `platform` contracts.

use std::time::Instant;

use crate::game::{GameApplication, GameHost, GameLoop, GameLoopError};
use crate::input::{InputBackend, InputEvent, InputSnapshot};
use crate::platform::{GraphicsContext, PlatformError, Window};
use crate::render::{DrawCommand, Renderer};

/// Owns a native render target and runs portable applications against it.
pub struct NativeHost {
    window: Box<dyn Window>,
    graphics: Box<dyn GraphicsContext>,
    started: Instant,
    frames: usize,
    max_frames: Option<usize>,
}

impl NativeHost {
    pub fn new(
        window: Box<dyn Window>,
        graphics: Box<dyn GraphicsContext>,
    ) -> Result<Self, PlatformError> {
        let size = window.size();
        if size[0] == 0 || size[1] == 0 {
            return Err(PlatformError::InvalidConfig);
        }
        Ok(Self {
            window,
            graphics,
            started: Instant::now(),
            frames: 0,
            max_frames: None,
        })
    }

    /// Bound the loop so smoke tests and demos cannot run forever.
    pub fn set_max_frames(&mut self, frames: usize) -> Result<(), PlatformError> {
        if frames == 0 {
            return Err(PlatformError::InvalidConfig);
        }
        self.max_frames = Some(frames);
        Ok(())
    }

    #[must_use]
    pub fn frames(&self) -> usize {
        self.frames
    }

    pub fn run<A: GameApplication>(&mut self, app: &mut A) -> Result<(), GameLoopError> {
        let Self {
            window,
            graphics,
            started,
            frames,
            max_frames,
        } = self;
        let mut host = HostView {
            window: &mut **window,
            clock: started,
            frames,
            max_frames: *max_frames,
        };
        let mut renderer = PresentingRenderer {
            inner: &mut **graphics,
        };
        GameLoop::default().run(&mut host, app, &mut renderer)
    }
}

/// Borrowed host view. `present` only counts frames; swapping belongs to the renderer so
/// `GameLoop` still owns the begin/submit/end lifecycle.
struct HostView<'a> {
    window: &'a mut dyn Window,
    clock: &'a Instant,
    frames: &'a mut usize,
    max_frames: Option<usize>,
}

impl InputBackend for HostView<'_> {
    fn poll_events(&mut self) -> Result<Vec<InputEvent>, String> {
        self.window.poll_events().map_err(|error| error.to_string())
    }
}

impl GameHost for HostView<'_> {
    fn should_close(&self) -> bool {
        !self.window.is_open()
            || self
                .max_frames
                .is_some_and(|maximum| *self.frames >= maximum)
    }

    fn time_seconds(&self) -> f64 {
        self.clock.elapsed().as_secs_f64()
    }

    fn framebuffer_size(&self) -> [u32; 2] {
        self.window.size()
    }

    fn present(&mut self) -> Result<(), String> {
        *self.frames += 1;
        Ok(())
    }
}

/// Swaps the native back buffer once `GameLoop` has ended the frame.
struct PresentingRenderer<'a> {
    inner: &'a mut dyn GraphicsContext,
}

impl Renderer for PresentingRenderer<'_> {
    fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
        self.inner.begin_frame(viewport)
    }

    fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
        self.inner.submit(commands)
    }

    fn end_frame(&mut self) -> Result<(), String> {
        self.inner.end_frame()?;
        self.inner.swap_buffers().map_err(|error| error.to_string())
    }
}

/// Minimal portable application used by native smoke runs: clears to a slowly shifting
/// colour, proving that window, context, and the command path are all alive.
#[derive(Debug, Default)]
pub struct ClearApp {
    frame: usize,
}

impl GameApplication for ClearApp {
    fn on_init(&mut self) -> Result<(), String> {
        Ok(())
    }

    fn on_update(&mut self, _delta_seconds: f32, _input: &InputSnapshot) -> Result<(), String> {
        self.frame += 1;
        Ok(())
    }

    fn on_render(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        let pulse = (self.frame as f32 * 0.05).sin() * 0.5 + 0.5;
        renderer.submit(&[DrawCommand::Clear {
            color: [0.02 + pulse * 0.10, 0.02, 0.05 + pulse * 0.18, 1.0],
            depth: 1.0,
        }])
    }

    fn on_shutdown(&mut self) -> Result<(), String> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::InputEvent;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct TestWindow {
        polls: Arc<AtomicUsize>,
        max_frames: usize,
        frames: Arc<AtomicUsize>,
    }

    impl Window for TestWindow {
        fn title(&self) -> &'static str {
            "test"
        }

        fn size(&self) -> [u32; 2] {
            [640, 480]
        }

        fn is_open(&self) -> bool {
            self.frames.load(Ordering::Acquire) < self.max_frames
        }

        fn poll_events(&mut self) -> Result<Vec<InputEvent>, PlatformError> {
            self.polls.fetch_add(1, Ordering::AcqRel);
            // The real window reports closure from its message loop; in this mock each
            // poll is one frame, so advance the same counter `is_open` observes.
            self.frames.fetch_add(1, Ordering::AcqRel);
            Ok(Vec::new())
        }
    }

    struct TestGraphics {
        swaps: Arc<AtomicUsize>,
        active: bool,
    }

    impl Renderer for TestGraphics {
        fn begin_frame(&mut self, viewport: [u32; 2]) -> Result<(), String> {
            if self.active {
                return Err("nested begin_frame".into());
            }
            if viewport[0] == 0 || viewport[1] == 0 {
                return Err("zero viewport".into());
            }
            self.active = true;
            Ok(())
        }

        fn submit(&mut self, commands: &[DrawCommand]) -> Result<(), String> {
            if !self.active || commands.is_empty() {
                return Err("invalid submit".into());
            }
            Ok(())
        }

        fn end_frame(&mut self) -> Result<(), String> {
            if !self.active {
                return Err("nested end_frame".into());
            }
            self.active = false;
            Ok(())
        }
    }

    impl GraphicsContext for TestGraphics {
        fn swap_buffers(&mut self) -> Result<(), PlatformError> {
            self.swaps.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
    }

    #[test]
    fn native_host_drives_frames_and_swaps() {
        let polls = Arc::new(AtomicUsize::new(0));
        let frames = Arc::new(AtomicUsize::new(0));
        let swaps = Arc::new(AtomicUsize::new(0));
        let window = TestWindow {
            polls: Arc::clone(&polls),
            max_frames: 3,
            frames: Arc::clone(&frames),
        };
        let graphics = TestGraphics {
            swaps: Arc::clone(&swaps),
            active: false,
        };
        let mut host = NativeHost::new(Box::new(window), Box::new(graphics)).unwrap();
        let mut app = ClearApp::default();
        host.run(&mut app).unwrap();

        assert_eq!(host.frames(), 3);
        assert_eq!(polls.load(Ordering::Acquire), 3);
        assert_eq!(swaps.load(Ordering::Acquire), 3);
    }

    #[test]
    fn max_frame_bound_is_respected_even_if_window_stays_open() {
        let polls = Arc::new(AtomicUsize::new(0));
        let frames = Arc::new(AtomicUsize::new(0));
        let swaps = Arc::new(AtomicUsize::new(0));
        let window = TestWindow {
            polls: Arc::clone(&polls),
            max_frames: usize::MAX,
            frames: Arc::clone(&frames),
        };
        let graphics = TestGraphics {
            swaps: Arc::clone(&swaps),
            active: false,
        };
        let mut host = NativeHost::new(Box::new(window), Box::new(graphics)).unwrap();
        host.set_max_frames(2).unwrap();
        let mut app = ClearApp::default();
        host.run(&mut app).unwrap();
        assert_eq!(host.frames(), 2);
        assert_eq!(swaps.load(Ordering::Acquire), 2);
    }

    #[test]
    fn zero_frame_bound_is_rejected() {
        let window = TestWindow {
            polls: Arc::new(AtomicUsize::new(0)),
            max_frames: 1,
            frames: Arc::new(AtomicUsize::new(0)),
        };
        let graphics = TestGraphics {
            swaps: Arc::new(AtomicUsize::new(0)),
            active: false,
        };
        let mut host = NativeHost::new(Box::new(window), Box::new(graphics)).unwrap();
        assert!(host.set_max_frames(0).is_err());
    }
}
