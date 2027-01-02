use std::fs;
use std::path::{Path, PathBuf};

use threetone::replay::{
    ReplayDiff, ReplayError, ReplayFrame, ReplayFrameDiffKind, ReplayRecording, Replayer,
    MAX_REPLAY_DIFF_DETAILS, MAX_REPLAY_SOURCE_BYTES,
};

/// Relative path to the primary replay recording inside a project.
pub const REPLAY_RELATIVE_PATH: &str = "saves/replay.ogon";
/// Relative path to the optional secondary replay recording for diff.
pub const REPLAY_COMPARE_B_RELATIVE_PATH: &str = "saves/replay_b.ogon";
/// Alternative relative path to the optional secondary replay recording for diff.
pub const REPLAY_COMPARE_ALT_RELATIVE_PATH: &str = "saves/replay.compare.ogon";
/// Relative path to the exported replay QA report.
pub const REPLAY_REPORT_RELATIVE_PATH: &str = "saves/replay_report.txt";
/// Maximum number of frame rows shown in the inspect list.
pub const MAX_VISIBLE_FRAME_ROWS: usize = 256;
/// Maximum number of diff detail rows shown.
pub const MAX_VISIBLE_DIFF_ROWS: usize = MAX_REPLAY_DIFF_DETAILS;
/// Maximum bytes accepted for an exported report.
pub const MAX_REPLAY_REPORT_BYTES: usize = 256 * 1024;
/// Maximum frame step per UI tick when playback is active (bounds work per frame).
pub const MAX_PLAYBACK_STEPS_PER_TICK: usize = 4;
/// Tolerance presets for dt/coord diff mode.
pub const DIFF_TOLERANCE_DT_SECONDS: f32 = 0.001;
pub const DIFF_TOLERANCE_COORD: f64 = 0.001;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DiffMode {
    Exact,
    Tolerance,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LoadedReplay {
    pub path: PathBuf,
    pub recording: ReplayRecording,
    pub verify_ok: bool,
    pub verify_message: String,
}

impl LoadedReplay {
    fn from_recording(path: PathBuf, recording: ReplayRecording) -> Self {
        let (verify_ok, verify_message) = match recording.verify_playback() {
            Ok(()) => (true, "OK".to_string()),
            Err(err) => (false, err.to_string()),
        };
        Self {
            path,
            recording,
            verify_ok,
            verify_message,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct FrameRow {
    pub index: usize,
    pub dt_seconds: f32,
    pub input_count: usize,
    pub preview: String,
}

/// Replay/QA panel state.
#[derive(Clone, Debug)]
pub struct ReplayUiState {
    primary: Option<LoadedReplay>,
    secondary: Option<LoadedReplay>,
    secondary_path: Option<PathBuf>,
    selected_frame: usize,
    frame_scroll: usize,
    diff_scroll: usize,
    playing: bool,
    diff_mode: DiffMode,
    status: String,
    last_error: Option<String>,
    last_report_path: Option<PathBuf>,
    diff: Option<ReplayDiff>,
    diff_error: Option<String>,
    replayer: Option<Replayer>,
}

impl Default for ReplayUiState {
    fn default() -> Self {
        Self::new()
    }
}

impl ReplayUiState {
    #[must_use]
    pub fn new() -> Self {
        Self {
            primary: None,
            secondary: None,
            secondary_path: None,
            selected_frame: 0,
            frame_scroll: 0,
            diff_scroll: 0,
            playing: false,
            diff_mode: DiffMode::Exact,
            status: String::new(),
            last_error: None,
            last_report_path: None,
            diff: None,
            diff_error: None,
            replayer: None,
        }
    }

    #[must_use]
    pub fn primary(&self) -> Option<&LoadedReplay> {
        self.primary.as_ref()
    }

    #[must_use]
    pub fn secondary(&self) -> Option<&LoadedReplay> {
        self.secondary.as_ref()
    }

    #[must_use]
    pub fn selected_frame(&self) -> usize {
        self.selected_frame
    }

    #[must_use]
    pub fn is_playing(&self) -> bool {
        self.playing
    }

    #[must_use]
    pub fn diff_mode(&self) -> DiffMode {
        self.diff_mode
    }

    #[must_use]
    pub fn status(&self) -> &str {
        &self.status
    }

    #[must_use]
    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    #[cfg(test)]
    #[must_use]
    pub fn last_report_path(&self) -> Option<&Path> {
        self.last_report_path.as_deref()
    }

    #[cfg(test)]
    #[must_use]
    pub fn diff(&self) -> Option<&ReplayDiff> {
        self.diff.as_ref()
    }

    #[cfg(test)]
    #[must_use]
    pub fn diff_error(&self) -> Option<&str> {
        self.diff_error.as_deref()
    }

    #[must_use]
    pub fn replayer(&self) -> Option<&Replayer> {
        self.replayer.as_ref()
    }

    pub fn set_status(&mut self, status: impl Into<String>) {
        self.status = status.into();
        self.last_error = None;
    }

    pub fn set_error(&mut self, status: impl Into<String>, err: impl Into<String>) {
        self.status = status.into();
        self.last_error = Some(err.into());
    }

    fn set_error_keep_recordings(&mut self, status: impl Into<String>, err: impl Into<String>) {
        self.status = status.into();
        self.last_error = Some(err.into());
    }

    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.primary
            .as_ref()
            .map_or(0, |loaded| loaded.recording.len())
    }

    pub fn select_frame(&mut self, index: usize) {
        let count = self.frame_count();
        if count == 0 {
            self.selected_frame = 0;
            return;
        }
        let clamped = index.min(count.saturating_sub(1));
        self.selected_frame = clamped;
        self.sync_replayer_to_selected();
    }

    pub fn select_next_frame(&mut self) {
        let count = self.frame_count();
        if count == 0 {
            self.selected_frame = 0;
            return;
        }
        let next = self
            .selected_frame
            .saturating_add(1)
            .min(count.saturating_sub(1));
        self.select_frame(next);
    }

    pub fn select_prev_frame(&mut self) {
        if self.selected_frame == 0 {
            self.sync_replayer_to_selected();
            return;
        }
        self.select_frame(self.selected_frame - 1);
    }

    pub fn toggle_play(&mut self) {
        if self.primary.is_none() {
            self.set_error("??????????????? ??????????", "?????? replay ?? ?????????");
            return;
        }
        self.playing = !self.playing;
        if self.playing {
            if self
                .replayer
                .as_ref()
                .is_some_and(threetone::replay::Replayer::is_finished)
            {
                self.reset_playback();
            }
            self.set_status("??????????????? replay");
        } else {
            self.set_status("??????????????? replay ?? ?????");
        }
    }

    pub fn reset_playback(&mut self) {
        self.playing = false;
        if let Some(replayer) = self.replayer.as_mut() {
            replayer.reset();
        }
        self.selected_frame = 0;
        self.frame_scroll = 0;
        self.set_status("??????????????? replay ????????");
    }

    pub fn step_playback(&mut self) {
        self.playing = false;
        let Some(replayer) = self.replayer.as_mut() else {
            self.set_error("??? ??????????", "?????? replay ?? ?????????");
            return;
        };
        match replayer.next_frame() {
            Ok(Some(_frame)) => {
                self.selected_frame = replayer.position().saturating_sub(1);
                self.ensure_selected_visible();
                self.set_status("??? replay ????????");
            }
            Ok(None) => {
                self.selected_frame = self.frame_count().saturating_sub(1);
                self.set_status("Replay ?????? ????? ??????");
            }
            Err(err) => {
                self.set_error("?????? ???? replay", err.to_string());
            }
        }
    }

    pub fn seek_to_selected(&mut self) {
        self.sync_replayer_to_selected();
        self.set_status("??????? replay ?????????");
    }

    fn sync_replayer_to_selected(&mut self) {
        let Some(replayer) = self.replayer.as_mut() else {
            return;
        };
        let target = self.selected_frame.min(replayer.len());
        if let Err(err) = replayer.seek(target) {
            self.set_error("?????? seek replay", err.to_string());
        } else {
            self.ensure_selected_visible();
        }
    }

    fn ensure_selected_visible(&mut self) {
        if self.selected_frame < self.frame_scroll {
            self.frame_scroll = self.selected_frame;
        } else {
            let max_visible_end = self
                .frame_scroll
                .saturating_add(MAX_VISIBLE_FRAME_ROWS.saturating_sub(1));
            if self.selected_frame > max_visible_end {
                self.frame_scroll = self
                    .selected_frame
                    .saturating_sub(MAX_VISIBLE_FRAME_ROWS.saturating_sub(1));
            }
        }
    }

    /// Advances playback by `dt_seconds` when playing (bounded number of steps).
    pub fn tick(&mut self, dt_seconds: f32) {
        if !self.playing {
            return;
        }
        if !dt_seconds.is_finite() || dt_seconds < 0.0 {
            self.playing = false;
            self.set_error("?????? ??????????????? replay", "???????????? dt ????? UI");
            return;
        }
        let Some(replayer) = self.replayer.as_mut() else {
            self.playing = false;
            return;
        };
        let mut advanced_any = false;
        let mut last_error: Option<ReplayError> = None;
        let _ = MAX_PLAYBACK_STEPS_PER_TICK;
        // Advance at most one frame per tick; the accumulator bounds catch-up work.
        match replayer.advance(f64::from(dt_seconds)) {
            Ok(Some(_frame)) => {
                advanced_any = true;
                self.selected_frame = replayer.position().saturating_sub(1);
                if replayer.is_finished() {
                    self.playing = false;
                }
            }
            Ok(None) => {
                if replayer.is_finished() {
                    self.playing = false;
                    self.selected_frame = self.frame_count().saturating_sub(1);
                    self.set_status("Replay ?????? ????? ??????");
                }
            }
            Err(err) => {
                last_error = Some(err);
                self.playing = false;
            }
        }
        if let Some(err) = last_error {
            self.set_error("?????? ??????????????? replay", err.to_string());
        } else if advanced_any {
            self.ensure_selected_visible();
        }
    }

    pub fn toggle_diff_mode(&mut self) {
        self.diff_mode = match self.diff_mode {
            DiffMode::Exact => DiffMode::Tolerance,
            DiffMode::Tolerance => DiffMode::Exact,
        };
        self.refresh_diff();
        self.set_status(match self.diff_mode {
            DiffMode::Exact => "????? diff: ??????",
            DiffMode::Tolerance => "????? diff: ? ????????",
        });
    }

    /// Loads replay recording(s) from a project directory.
    ///
    /// Primary: `<project>/saves/replay.ogon`.
    /// Secondary (optional, first existing): `<project>/saves/replay_b.ogon`,
    /// then `<project>/saves/replay.compare.ogon`. Missing secondary is not an error.
    ///
    /// Transactional: on primary load/parse error, previously loaded recordings are kept.
    pub fn load_from_project(&mut self, project_dir: Option<&Path>) {
        let Some(project_dir) = project_dir else {
            self.set_error("?? ??????? ????????? replay", "??????? ??????? ?? ?????");
            return;
        };
        let primary_path = project_dir.join(REPLAY_RELATIVE_PATH);
        let primary_recording = match read_replay_file(&primary_path) {
            Ok(recording) => recording,
            Err(err) => {
                self.set_error_keep_recordings("?? ??????? ????????? replay", err);
                return;
            }
        };
        let primary = LoadedReplay::from_recording(primary_path.clone(), primary_recording);

        let secondary_b = project_dir.join(REPLAY_COMPARE_B_RELATIVE_PATH);
        let secondary_alt = project_dir.join(REPLAY_COMPARE_ALT_RELATIVE_PATH);
        let (secondary, secondary_path, secondary_note) =
            match read_optional_replay_file(&secondary_b) {
                Ok(Some(recording)) => (
                    Some(LoadedReplay::from_recording(secondary_b.clone(), recording)),
                    Some(secondary_b),
                    None,
                ),
                Ok(None) => match read_optional_replay_file(&secondary_alt) {
                    Ok(Some(recording)) => (
                        Some(LoadedReplay::from_recording(
                            secondary_alt.clone(),
                            recording,
                        )),
                        Some(secondary_alt),
                        None,
                    ),
                    Ok(None) => (None, None, None),
                    Err(err) => (None, Some(secondary_alt), Some(err)),
                },
                Err(err) => (None, Some(secondary_b), Some(err)),
            };

        let replayer = match Replayer::new(primary.recording.clone()) {
            Ok(replayer) => replayer,
            Err(err) => {
                self.set_error_keep_recordings("?? ??????? ??????? replayer", err.to_string());
                return;
            }
        };

        self.primary = Some(primary);
        self.secondary = secondary;
        self.secondary_path = secondary_path;
        self.replayer = Some(replayer);
        self.selected_frame = 0;
        self.frame_scroll = 0;
        self.diff_scroll = 0;
        self.playing = false;
        self.last_report_path = None;
        self.diff = None;
        self.diff_error = None;
        self.refresh_diff();

        if let Some(err) = secondary_note {
            self.status = "Replay ???????? (?????? ?????? ??????)".to_string();
            self.last_error = Some(err);
        } else {
            self.status = "Replay ????????".to_string();
            self.last_error = None;
        }
    }

    /// Reloads replay files from project directory.
    pub fn reload_from_project(&mut self, project_dir: Option<&Path>) {
        self.load_from_project(project_dir);
        if self.last_error.is_none() && self.primary.is_some() {
            self.status = "Replay ????????????".to_string();
        }
    }

    /// Recomputes verify status for loaded recording(s).
    pub fn verify(&mut self) {
        let Some(primary) = self.primary.as_mut() else {
            self.set_error("???????? ??????????", "?????? replay ?? ?????????");
            return;
        };
        let (ok, msg) = match primary.recording.verify_playback() {
            Ok(()) => (true, "OK".to_string()),
            Err(err) => (false, err.to_string()),
        };
        primary.verify_ok = ok;
        primary.verify_message.clone_from(&msg);

        if let Some(secondary) = self.secondary.as_mut() {
            let (ok2, msg2) = match secondary.recording.verify_playback() {
                Ok(()) => (true, "OK".to_string()),
                Err(err) => (false, err.to_string()),
            };
            secondary.verify_ok = ok2;
            secondary.verify_message = msg2;
        }

        self.refresh_diff();
        if ok {
            self.set_status("???????? replay: OK");
        } else {
            self.set_error("???????? replay: ??????", msg);
        }
    }

    fn refresh_diff(&mut self) {
        self.diff = None;
        self.diff_error = None;
        let (Some(primary), Some(secondary)) = (self.primary.as_ref(), self.secondary.as_ref())
        else {
            return;
        };
        let result = match self.diff_mode {
            DiffMode::Exact => primary.recording.diff_exact(&secondary.recording),
            DiffMode::Tolerance => primary.recording.diff_with_tolerance(
                &secondary.recording,
                DIFF_TOLERANCE_DT_SECONDS,
                DIFF_TOLERANCE_COORD,
            ),
        };
        match result {
            Ok(diff) => self.diff = Some(diff),
            Err(err) => self.diff_error = Some(err.to_string()),
        }
    }

    /// Exports a text QA report to `<project>/saves/replay_report.txt`.
    pub fn export_report(&mut self, project_dir: Option<&Path>) -> Result<PathBuf, String> {
        let Some(project_dir) = project_dir else {
            let err = "??????? ??????? ?? ?????".to_string();
            self.set_error("??????? ?????? replay ?? ????????", err.clone());
            return Err(err);
        };
        let Some(primary) = self.primary.as_ref() else {
            let err = "?????? replay ?? ?????????".to_string();
            self.set_error("??????? ?????? replay ?? ????????", err.clone());
            return Err(err);
        };
        let report = self.build_report_text(primary);
        if report.len() > MAX_REPLAY_REPORT_BYTES {
            let err = format!(
                "????? ??????? ???????: {} ???? (????? {MAX_REPLAY_REPORT_BYTES})",
                report.len()
            );
            self.set_error("??????? ?????? replay ?? ????????", err.clone());
            return Err(err);
        }
        let out_path = project_dir.join(REPLAY_REPORT_RELATIVE_PATH);
        if let Err(err) = write_atomic_text(&out_path, &report) {
            self.set_error("??????? ?????? replay ?? ????????", err.clone());
            return Err(err);
        }
        self.last_report_path = Some(out_path.clone());
        self.status = format!("????? replay ????????: {}", out_path.display());
        self.last_error = None;
        Ok(out_path)
    }

    fn build_report_text(&self, primary: &LoadedReplay) -> String {
        use std::fmt::Write as _;
        let mut out = String::new();
        out.push_str("3Tone Replay QA Report\n");
        out.push_str("======================\n");
        let _ = writeln!(out, "primary_path: {}", primary.path.display());
        let _ = writeln!(out, "version: {}", primary.recording.version());
        let _ = writeln!(out, "title: {}", primary.recording.metadata().title);
        match primary.recording.metadata().window_size {
            Some(size) => {
                let _ = writeln!(out, "window: {}x{}", size.width, size.height);
            }
            None => out.push_str("window: none\n"),
        }
        let _ = writeln!(out, "frames: {}", primary.recording.len());
        let _ = writeln!(out, "total_inputs: {}", primary.recording.total_inputs());
        let _ = writeln!(
            out,
            "total_duration_seconds: {:.6}",
            primary.recording.total_duration_seconds()
        );
        let _ = writeln!(
            out,
            "determinism_hash: {:016x}",
            primary.recording.determinism_hash()
        );
        let _ = writeln!(out, "verify_playback: {}", primary.verify_ok);
        let _ = writeln!(out, "verify_message: {}", primary.verify_message);
        let _ = writeln!(out, "selected_frame: {}", self.selected_frame);
        match self.secondary.as_ref() {
            Some(secondary) => {
                let _ = writeln!(out, "secondary_path: {}", secondary.path.display());
                let _ = writeln!(out, "secondary_frames: {}", secondary.recording.len());
                let _ = writeln!(
                    out,
                    "secondary_hash: {:016x}",
                    secondary.recording.determinism_hash()
                );
                let _ = writeln!(out, "secondary_verify: {}", secondary.verify_ok);
                let _ = writeln!(
                    out,
                    "secondary_verify_message: {}",
                    secondary.verify_message
                );
            }
            None => {
                out.push_str("secondary_path: none\n");
            }
        }
        let _ = writeln!(
            out,
            "diff_mode: {}",
            match self.diff_mode {
                DiffMode::Exact => "exact",
                DiffMode::Tolerance => "tolerance",
            }
        );
        if let Some(err) = self.diff_error.as_ref() {
            let _ = writeln!(out, "diff_error: {err}");
        } else if let Some(diff) = self.diff.as_ref() {
            let _ = writeln!(out, "diff_identical: {}", diff.is_identical());
            let _ = writeln!(out, "diff_divergences: {}", diff.divergence_count);
            let _ = writeln!(out, "diff_summary: {}", diff.summary_string());
            if let Some(first) = diff.first_divergence() {
                let _ = writeln!(
                    out,
                    "diff_first: frame={} kind={}",
                    first.frame_index,
                    diff_kind_label(first)
                );
            }
            for item in diff.divergences.iter().take(MAX_VISIBLE_DIFF_ROWS) {
                let _ = writeln!(
                    out,
                    "diff_item: frame={} kind={}",
                    item.frame_index,
                    diff_kind_label(item)
                );
            }
        } else {
            out.push_str("diff: none\n");
        }
        out
    }

    #[must_use]
    pub fn frame_rows(&self) -> Vec<FrameRow> {
        let Some(primary) = self.primary.as_ref() else {
            return Vec::new();
        };
        let mut rows = Vec::new();
        let start = self.frame_scroll.min(primary.recording.len());
        let end = start
            .saturating_add(MAX_VISIBLE_FRAME_ROWS)
            .min(primary.recording.len());
        for index in start..end {
            let Some(frame) = primary.recording.frame(index) else {
                continue;
            };
            rows.push(FrameRow {
                index,
                dt_seconds: frame.dt_seconds,
                input_count: frame.input_count(),
                preview: frame_preview(frame),
            });
        }
        rows
    }

    #[must_use]
    pub fn selected_frame_detail_lines(&self) -> Vec<String> {
        let Some(primary) = self.primary.as_ref() else {
            return vec!["?????? ?? ?????????".to_string()];
        };
        let Some(frame) = primary.recording.frame(self.selected_frame) else {
            return vec!["???? ?? ??????".to_string()];
        };
        let snap = &frame.snapshot;
        let mut lines = Vec::new();
        lines.push(format!("frame: {}", self.selected_frame));
        lines.push(format!("dt_seconds: {:.6}", frame.dt_seconds));
        lines.push(format!("input_count: {}", frame.input_count()));
        lines.push(format!("focused: {}", snap.focused));
        lines.push(format!(
            "cursor: ({:.3}, {:.3})",
            snap.cursor.0, snap.cursor.1
        ));
        lines.push(format!(
            "scroll: ({:.3}, {:.3})",
            snap.scroll_delta.0, snap.scroll_delta.1
        ));
        lines.push(format!("keys_down: {}", format_codes(&snap.keys_down)));
        lines.push(format!(
            "keys_pressed: {}",
            format_codes(&snap.keys_pressed)
        ));
        lines.push(format!(
            "keys_released: {}",
            format_codes(&snap.keys_released)
        ));
        lines.push(format!(
            "mouse_down: {}",
            format_codes(&snap.mouse_buttons_down)
        ));
        lines.push(format!(
            "mouse_pressed: {}",
            format_codes(&snap.mouse_buttons_pressed)
        ));
        lines.push(format!(
            "mouse_released: {}",
            format_codes(&snap.mouse_buttons_released)
        ));
        lines
    }

    #[must_use]
    pub fn diff_detail_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(err) = self.diff_error.as_ref() {
            lines.push(format!("diff error: {err}"));
            return lines;
        }
        let Some(diff) = self.diff.as_ref() else {
            lines.push("diff: ??? ?????? ??????".to_string());
            return lines;
        };
        lines.push(diff.summary_string());
        if let Some(first) = diff.first_divergence() {
            lines.push(format!(
                "first divergence: frame={} {}",
                first.frame_index,
                diff_kind_label(first)
            ));
        }
        let start = self.diff_scroll.min(diff.divergences.len());
        let end = start
            .saturating_add(MAX_VISIBLE_DIFF_ROWS)
            .min(diff.divergences.len());
        for item in diff.divergences.iter().take(end).skip(start) {
            lines.push(format!(
                "frame {}: {}",
                item.frame_index,
                diff_kind_label(item)
            ));
        }
        if diff.divergences.len() > MAX_VISIBLE_DIFF_ROWS {
            lines.push(format!(
                "details shown: {} / {} (bounded)",
                end.saturating_sub(start),
                diff.divergences.len()
            ));
        }
        lines
    }
}

#[must_use]
pub fn diff_kind_label(diff: &threetone::replay::ReplayFrameDiff) -> String {
    match &diff.kind {
        ReplayFrameDiffKind::DtMismatch { left, right } => {
            format!("dt mismatch (left={left:.6}, right={right:.6})")
        }
        ReplayFrameDiffKind::InputCountMismatch { left, right } => {
            format!("input count mismatch (left={left}, right={right})")
        }
        ReplayFrameDiffKind::SnapshotMismatch { field } => {
            format!("snapshot mismatch ({field})")
        }
        ReplayFrameDiffKind::MissingFrame { missing_side } => {
            format!("missing frame on {missing_side}")
        }
    }
}

fn frame_preview(frame: &ReplayFrame) -> String {
    let snap = &frame.snapshot;
    format!(
        "cursor=({:.1},{:.1}) scroll=({:.1},{:.1}) keys={}/{}/{} focus={}",
        snap.cursor.0,
        snap.cursor.1,
        snap.scroll_delta.0,
        snap.scroll_delta.1,
        snap.keys_down.len(),
        snap.keys_pressed.len(),
        snap.keys_released.len(),
        snap.focused
    )
}

fn format_codes(codes: &[i32]) -> String {
    if codes.is_empty() {
        return "[]".to_string();
    }
    let mut out = String::from("[");
    let max = 16usize;
    for (idx, code) in codes.iter().take(max).enumerate() {
        if idx > 0 {
            out.push_str(", ");
        }
        out.push_str(&code.to_string());
    }
    if codes.len() > max {
        out.push_str(", ...");
    }
    out.push(']');
    out
}

fn read_replay_file(path: &Path) -> Result<ReplayRecording, String> {
    let meta =
        fs::metadata(path).map_err(|e| format!("?? ??????? ????????? {}: {e}", path.display()))?;
    let len = meta.len();
    let max = MAX_REPLAY_SOURCE_BYTES as u64;
    if len > max {
        return Err(format!(
            "???? replay ??????? ??????? ({} ????, ????? {MAX_REPLAY_SOURCE_BYTES}): {}",
            len,
            path.display()
        ));
    }
    let bytes =
        fs::read(path).map_err(|e| format!("?? ??????? ????????? {}: {e}", path.display()))?;
    if bytes.len() > MAX_REPLAY_SOURCE_BYTES {
        return Err(format!(
            "???? replay ??????? ??????? ({} ????, ????? {MAX_REPLAY_SOURCE_BYTES}): {}",
            bytes.len(),
            path.display()
        ));
    }
    let text = String::from_utf8(bytes)
        .map_err(|e| format!("???? replay ?? UTF-8: {}: {e}", path.display()))?;
    ReplayRecording::from_ogon_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn read_optional_replay_file(path: &Path) -> Result<Option<ReplayRecording>, String> {
    match fs::metadata(path) {
        Ok(_) => read_replay_file(path).map(Some),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(err) => Err(format!("?? ??????? ????????? {}: {err}", path.display())),
    }
}

fn write_atomic_text(path: &Path, text: &str) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| "???????????? ???? ????????".to_string())?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("?? ??????? ??????? ??????? {}: {e}", parent.display()))?;
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| "???????????? ??? ????? ??????".to_string())?;
    let tmp_name = format!(".{file_name}.tmp");
    let tmp_path = parent.join(tmp_name);
    fs::write(&tmp_path, text)
        .map_err(|e| format!("?? ??????? ???????? {}: {e}", tmp_path.display()))?;
    if path.exists() {
        fs::remove_file(path)
            .map_err(|e| format!("?? ??????? ???????? {}: {e}", path.display()))?;
    }
    fs::rename(&tmp_path, path)
        .map_err(|e| format!("?? ??????? ????????????? {}: {e}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};
    use threetone::input::InputSnapshot;
    use threetone::replay::{ReplayFrame, ReplayMetadata, ReplayRecording, ReplayWindowSize};

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("threetone_replay_ui_{name}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn sample_snapshot(pressed: i32, cursor_x: f64) -> InputSnapshot {
        InputSnapshot {
            keys_down: vec![pressed],
            keys_pressed: vec![pressed],
            keys_released: vec![],
            mouse_buttons_down: vec![1],
            mouse_buttons_pressed: vec![],
            mouse_buttons_released: vec![],
            cursor: (cursor_x, 20.0),
            scroll_delta: (0.0, 1.0),
            focused: true,
        }
    }

    fn make_recording(title: &str, frames: &[(f32, i32, f64)]) -> ReplayRecording {
        let meta = ReplayMetadata::new(title)
            .expect("meta")
            .with_window_size(ReplayWindowSize::new(1280, 800).expect("window"))
            .expect("meta window");
        let mut rec = ReplayRecording::new();
        rec.set_metadata(meta).expect("set meta");
        for (dt, key, cursor_x) in frames {
            let snap = sample_snapshot(*key, *cursor_x);
            let frame = ReplayFrame::from_snapshot(*dt, &snap).expect("frame");
            rec.push_frame(frame).expect("push");
        }
        rec
    }

    fn write_recording(dir: &Path, rel: &str, rec: &ReplayRecording) {
        let path = dir.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).expect("create parent");
        }
        let text = rec.to_ogon_string().expect("ogon");
        fs::write(path, text).expect("write");
    }

    #[test]
    fn load_valid_recording_and_inspect_fields() {
        let dir = temp_dir("load_ok");
        let rec = make_recording(
            "demo",
            &[(0.016, 10, 1.0), (0.016, 20, 2.0), (0.033, 30, 3.0)],
        );
        write_recording(&dir, REPLAY_RELATIVE_PATH, &rec);

        let mut ui = ReplayUiState::new();
        ui.load_from_project(Some(&dir));

        let primary = ui.primary().expect("primary");
        assert_eq!(primary.recording.metadata().title, "demo");
        assert_eq!(primary.recording.len(), 3);
        assert_eq!(primary.recording.total_inputs(), rec.total_inputs());
        assert!(primary.verify_ok);
        assert_eq!(ui.frame_count(), 3);
        let rows = ui.frame_rows();
        assert_eq!(rows.len(), 3);
        assert_eq!(rows[0].index, 0);
        assert!(rows[0].preview.contains("cursor="));

        ui.select_frame(1);
        let details = ui.selected_frame_detail_lines().join("\n");
        assert!(details.contains("frame: 1"));
        assert!(details.contains("keys_down: [20]"));
        assert!(details.contains("cursor: (2.000, 20.000)"));
        assert!(details.contains("focused: true"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_bad_json_and_oversized_keep_previous_recording() {
        let dir = temp_dir("errors");
        let rec = make_recording("keep", &[(0.016, 1, 0.0)]);
        write_recording(&dir, REPLAY_RELATIVE_PATH, &rec);

        let mut ui = ReplayUiState::new();
        ui.load_from_project(Some(&dir));
        assert!(ui.primary().is_some());
        let hash_before = ui.primary().expect("primary").recording.determinism_hash();

        // missing primary
        let missing_dir = temp_dir("missing");
        ui.load_from_project(Some(&missing_dir));
        assert!(ui.last_error().is_some());
        assert_eq!(
            ui.primary().expect("kept").recording.determinism_hash(),
            hash_before
        );

        // bad ogon
        let bad_path = missing_dir.join(REPLAY_RELATIVE_PATH);
        fs::create_dir_all(bad_path.parent().expect("parent")).expect("mkdir");
        fs::write(&bad_path, "not ogon").expect("write bad");
        ui.load_from_project(Some(&missing_dir));
        assert!(ui.last_error().is_some());
        assert_eq!(
            ui.primary().expect("kept").recording.determinism_hash(),
            hash_before
        );

        // json rejected
        fs::write(&bad_path, "{\n  \"a\": 1\n}").expect("write json");
        ui.load_from_project(Some(&missing_dir));
        let err = ui.last_error().unwrap_or_default().to_string();
        assert!(
            err.contains("JSON") || err.contains("OGON") || err.contains("json") || !err.is_empty()
        );
        assert_eq!(
            ui.primary().expect("kept").recording.determinism_hash(),
            hash_before
        );

        // oversized
        let big = "a".repeat(MAX_REPLAY_SOURCE_BYTES + 1);
        fs::write(&bad_path, big).expect("write big");
        ui.load_from_project(Some(&missing_dir));
        let err = ui.last_error().unwrap_or_default().to_string();
        assert!(err.contains("?????"));
        assert_eq!(
            ui.primary().expect("kept").recording.determinism_hash(),
            hash_before
        );

        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&missing_dir);
    }

    #[test]
    fn playback_step_seek_reset_and_play_pause() {
        let dir = temp_dir("playback");
        let rec = make_recording("pb", &[(0.1, 1, 1.0), (0.1, 2, 2.0), (0.1, 3, 3.0)]);
        write_recording(&dir, REPLAY_RELATIVE_PATH, &rec);
        let mut ui = ReplayUiState::new();
        ui.load_from_project(Some(&dir));
        assert_eq!(ui.selected_frame(), 0);

        ui.step_playback();
        assert_eq!(ui.selected_frame(), 0);
        assert_eq!(ui.replayer().expect("rep").position(), 1);

        ui.select_frame(2);
        ui.seek_to_selected();
        assert_eq!(ui.replayer().expect("rep").position(), 2);

        ui.reset_playback();
        assert_eq!(ui.selected_frame(), 0);
        assert_eq!(ui.replayer().expect("rep").position(), 0);
        assert!(!ui.is_playing());

        ui.toggle_play();
        assert!(ui.is_playing());
        ui.tick(0.1);
        assert_eq!(ui.replayer().expect("rep").position(), 1);
        ui.toggle_play();
        assert!(!ui.is_playing());
        let pos = ui.replayer().expect("rep").position();
        ui.tick(0.1);
        assert_eq!(ui.replayer().expect("rep").position(), pos);
    }

    #[test]
    fn diff_identical_and_divergent_and_bad_secondary() {
        let dir = temp_dir("diff");
        let rec_a = make_recording("a", &[(0.016, 1, 1.0), (0.016, 2, 2.0)]);
        let rec_b = make_recording("b", &[(0.016, 1, 1.0), (0.016, 9, 2.0)]);
        write_recording(&dir, REPLAY_RELATIVE_PATH, &rec_a);
        write_recording(&dir, REPLAY_COMPARE_B_RELATIVE_PATH, &rec_a.clone());

        let mut ui = ReplayUiState::new();
        ui.load_from_project(Some(&dir));
        let diff = ui.diff().expect("diff");
        assert!(diff.is_identical());
        assert_eq!(diff.divergence_count, 0);

        write_recording(&dir, REPLAY_COMPARE_B_RELATIVE_PATH, &rec_b);
        ui.reload_from_project(Some(&dir));
        let diff = ui.diff().expect("diff");
        assert!(!diff.is_identical());
        assert!(diff.divergence_count >= 1);
        let first = diff.first_divergence().expect("first");
        let _ = first.frame_index;
        let lines = ui.diff_detail_lines().join("\n");
        assert!(lines.contains("frame") || lines.contains("divergence"));

        // tolerance mode should not panic and should produce a diff result
        ui.toggle_diff_mode();
        assert!(ui.diff().is_some() || ui.diff_error().is_some());

        // bad secondary -> status error but primary kept
        let bad_path = dir.join(REPLAY_COMPARE_B_RELATIVE_PATH);
        fs::write(&bad_path, "{bad json").expect("bad");
        ui.reload_from_project(Some(&dir));
        assert!(ui.primary().is_some());
        assert!(ui.last_error().is_some());
        assert!(ui.secondary().is_none());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn export_report_writes_file_and_errors_without_project() {
        let dir = temp_dir("export");
        let rec = make_recording("export", &[(0.016, 7, 5.0)]);
        write_recording(&dir, REPLAY_RELATIVE_PATH, &rec);
        let mut ui = ReplayUiState::new();
        ui.load_from_project(Some(&dir));
        let path = ui.export_report(Some(&dir)).expect("export");
        assert!(path.exists());
        let text = fs::read_to_string(&path).expect("read report");
        assert!(text.contains("3Tone Replay QA Report"));
        assert!(text.contains("primary_path"));
        assert!(text.contains("determinism_hash"));

        let mut ui2 = ReplayUiState::new();
        let err = ui2.export_report(None).expect_err("must fail");
        assert!(!err.is_empty());
        assert!(ui2.last_error().is_some());

        let _ = fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod ui_tests {
    use super::*;
    use crate::app::EditorApp;
    use crate::model::Panel;
    use threetone::input::{ButtonState, InputEvent, InputSnapshot, InputState};
    const MOUSE_LEFT: i32 = 0;

    fn temp_dir(name: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("threetone_replay_ui_{name}_{nanos}"));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn sample_snapshot(pressed: i32, cursor_x: f64) -> InputSnapshot {
        InputSnapshot {
            keys_down: vec![pressed],
            keys_pressed: vec![pressed],
            keys_released: vec![],
            mouse_buttons_down: vec![],
            mouse_buttons_pressed: vec![],
            mouse_buttons_released: vec![],
            cursor: (cursor_x, 10.0),
            scroll_delta: (0.0, 0.0),
            focused: true,
        }
    }

    fn make_recording() -> threetone::replay::ReplayRecording {
        let meta = threetone::replay::ReplayMetadata::new("ui")
            .expect("meta")
            .with_window_size(threetone::replay::ReplayWindowSize::new(1280, 800).expect("w"))
            .expect("meta");
        let mut rec = threetone::replay::ReplayRecording::new();
        rec.set_metadata(meta).expect("set");
        for i in 0..5 {
            let snap = sample_snapshot(10 + i, f64::from(i) * 10.0);
            let frame = threetone::replay::ReplayFrame::from_snapshot(0.016, &snap).expect("frame");
            rec.push_frame(frame).expect("push");
        }
        rec
    }

    fn write_project_with_replay(dir: &Path) {
        fs::create_dir_all(dir.join("saves")).expect("saves");
        fs::create_dir_all(dir.join("scenes")).expect("scenes");
        fs::create_dir_all(dir.join("assets")).expect("assets");
        fs::create_dir_all(dir.join("scripts")).expect("scripts");
        let rec = make_recording();
        fs::write(
            dir.join(super::REPLAY_RELATIVE_PATH),
            rec.to_ogon_string().expect("ogon"),
        )
        .expect("write");
    }

    fn click(
        app: &mut EditorApp,
        input: &mut InputState,
        pos: threetone::ui_core::Vec2,
        size: [u32; 2],
    ) {
        let press = input.update([
            InputEvent::Cursor {
                x: f64::from(pos.x),
                y: f64::from(pos.y),
            },
            InputEvent::MouseButton {
                code: MOUSE_LEFT,
                state: ButtonState::Pressed,
            },
        ]);
        app.update(0.016, &press, size);
        let release = input.update([InputEvent::MouseButton {
            code: MOUSE_LEFT,
            state: ButtonState::Released,
        }]);
        app.update(0.016, &release, size);
    }

    #[test]
    fn replay_panel_renders_and_loads_in_ru_and_en() {
        let dir = temp_dir("ui_render");
        write_project_with_replay(&dir);
        for (lang_ru, size) in [(true, [1280u32, 800u32]), (false, [1024u32, 640u32])] {
            let mut app = EditorApp::new(dir.clone(), None, size).expect("app");
            if lang_ru {
                app.model.lang = crate::lang::Lang::Ru;
            } else {
                app.model.lang = crate::lang::Lang::En;
            }
            let _ = app.model.dock.layout_mut().open_panel(Panel::Replay.id());
            let _ = app.model.dock.layout_mut().focus_panel(Panel::Replay.id());
            app.model.replay.load_from_project(Some(dir.as_path()));
            app.update(0.016, &InputSnapshot::default(), size);
            assert!(
                app.draw_list().validate().is_ok(),
                "draw list must validate for size {:?}",
                size
            );
            assert!(app.model.replay.primary().is_some());
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn replay_panel_buttons_work_via_state_and_render_stays_valid() {
        let dir = temp_dir("ui_buttons");
        write_project_with_replay(&dir);
        let mut app = EditorApp::new(dir.clone(), None, [1280, 800]).expect("app");
        let _ = app.model.dock.layout_mut().open_panel(Panel::Replay.id());
        let _ = app.model.dock.layout_mut().focus_panel(Panel::Replay.id());
        app.model.replay.load_from_project(Some(dir.as_path()));
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.draw_list().validate().is_ok());

        app.model.replay.select_frame(2);
        app.model.replay.seek_to_selected();
        app.model.replay.step_playback();
        app.model.replay.reset_playback();
        app.model.replay.toggle_play();
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        app.model.replay.toggle_play();
        app.model.replay.verify();
        let _ = app.model.replay.export_report(Some(dir.as_path()));
        app.update(0.016, &InputSnapshot::default(), [1280, 800]);
        assert!(app.draw_list().validate().is_ok());
        assert!(app.model.replay.last_report_path().is_some());

        // basic click inside window to ensure UI remains stable
        let mut input = InputState::new();
        click(
            &mut app,
            &mut input,
            threetone::ui_core::Vec2::new(640.0, 400.0),
            [1280, 800],
        );
        assert!(app.draw_list().validate().is_ok());
        let _ = fs::remove_dir_all(&dir);
    }
}
