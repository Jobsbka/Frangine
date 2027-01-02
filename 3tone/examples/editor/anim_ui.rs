use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use threetone::animation::{
    AnimationClip, AnimationPlayer, EventMarker, Interpolation, LoopMode, MotorKey, ScalarKey,
    Track,
};
use threetone::ga::Motor;

use crate::lang::{self, Lang};

pub const ANIMATION_FILE_NAME: &str = "animation.clip.ogon";
pub const MAX_TRACKS_UI: usize = 64;
pub const MAX_KEYS_UI: usize = 4096;
pub const MAX_EVENTS_UI: usize = 1024;
pub const MAX_NAME_LEN: usize = 96;
pub const MAX_EVENT_NAME_LEN: usize = 64;

static ANIM_SAVE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq)]
pub struct EditableMotorKey {
    pub time: f64,
    pub translation: [f64; 3],
    pub angle_deg: f64,
    pub interpolation: Interpolation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EditableScalarKey {
    pub time: f64,
    pub value: f32,
    pub interpolation: Interpolation,
}

#[derive(Clone, Debug, PartialEq)]
pub enum EditableTrack {
    Motor {
        joint: u16,
        keys: Vec<EditableMotorKey>,
    },
    Scalar {
        target: u16,
        keys: Vec<EditableScalarKey>,
    },
}

impl EditableTrack {
    #[must_use]
    pub fn kind_label(&self, lang: Lang) -> &'static str {
        let s = lang.s();
        match self {
            Self::Motor { .. } => s.anim_track_motor,
            Self::Scalar { .. } => s.anim_track_scalar,
        }
    }

    #[must_use]
    pub fn target(&self) -> u16 {
        match self {
            Self::Motor { joint, .. } => *joint,
            Self::Scalar { target, .. } => *target,
        }
    }

    #[must_use]
    pub fn key_count(&self) -> usize {
        match self {
            Self::Motor { keys, .. } => keys.len(),
            Self::Scalar { keys, .. } => keys.len(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EditableEvent {
    pub time: f64,
    pub id: u32,
    pub name: String,
}

#[derive(Clone, Debug)]
pub struct AnimationWorkspaceState {
    pub path: PathBuf,
    pub clip_name: String,
    pub duration_s: f64,
    pub loop_mode: LoopMode,
    pub tracks: Vec<EditableTrack>,
    pub events: Vec<EditableEvent>,
    pub selected_track: usize,
    pub selected_key: usize,
    pub selected_event: usize,
    pub playhead_s: f64,
    pub playing: bool,
    pub speed: f64,
    pub dirty: bool,
    pub last_status: String,
    pub last_error: Option<String>,
}

impl AnimationWorkspaceState {
    #[must_use]
    pub fn new(project_dir: &Path) -> Self {
        let mut state = Self {
            path: animation_path(project_dir),
            clip_name: "clip_main".to_string(),
            duration_s: 1.0,
            loop_mode: LoopMode::Loop,
            tracks: Vec::new(),
            events: Vec::new(),
            selected_track: 0,
            selected_key: 0,
            selected_event: 0,
            playhead_s: 0.0,
            playing: false,
            speed: 1.0,
            dirty: false,
            last_status: String::new(),
            last_error: None,
        };
        state.reset_default(Lang::Ru);
        state
    }

    pub fn set_project_dir(&mut self, project_dir: &Path) {
        self.path = animation_path(project_dir);
    }

    pub fn reset_default(&mut self, lang: Lang) {
        self.clip_name = "clip_main".to_string();
        self.duration_s = 1.0;
        self.loop_mode = LoopMode::Loop;
        self.tracks = vec![EditableTrack::Motor {
            joint: 0,
            keys: vec![
                EditableMotorKey {
                    time: 0.0,
                    translation: [0.0, 0.0, 0.0],
                    angle_deg: 0.0,
                    interpolation: Interpolation::Slerp,
                },
                EditableMotorKey {
                    time: 1.0,
                    translation: [0.0, 0.0, 0.0],
                    angle_deg: 45.0,
                    interpolation: Interpolation::Slerp,
                },
            ],
        }];
        self.events = vec![EditableEvent {
            time: 0.0,
            id: 1,
            name: "start".to_string(),
        }];
        self.selected_track = 0;
        self.selected_key = 0;
        self.selected_event = 0;
        self.playhead_s = 0.0;
        self.playing = false;
        self.speed = 1.0;
        self.dirty = false;
        self.last_error = None;
        self.last_status = lang.s().anim_status_ready.to_string();
    }

    pub fn clamp_selection(&mut self) {
        if self.tracks.is_empty() {
            self.selected_track = 0;
            self.selected_key = 0;
        } else {
            if self.selected_track >= self.tracks.len() {
                self.selected_track = self.tracks.len() - 1;
            }
            let key_count = self.tracks[self.selected_track].key_count();
            if key_count == 0 {
                self.selected_key = 0;
            } else if self.selected_key >= key_count {
                self.selected_key = key_count - 1;
            }
        }
        if self.events.is_empty() {
            self.selected_event = 0;
        } else if self.selected_event >= self.events.len() {
            self.selected_event = self.events.len() - 1;
        }
        if !self.duration_s.is_finite() || self.duration_s <= 0.0 {
            self.duration_s = 1.0;
        }
        if !self.playhead_s.is_finite() {
            self.playhead_s = 0.0;
        }
        self.playhead_s = self.playhead_s.clamp(0.0, self.duration_s);
        if !self.speed.is_finite() {
            self.speed = 1.0;
        }
        self.speed = self.speed.clamp(-8.0, 8.0);
    }

    fn set_error(&mut self, msg: String) {
        self.last_error = Some(msg.clone());
        self.last_status = msg;
    }

    fn set_status(&mut self, msg: String) {
        self.last_error = None;
        self.last_status = msg;
    }

    pub fn current_track(&self) -> Option<&EditableTrack> {
        self.tracks.get(self.selected_track)
    }

    pub fn current_track_mut(&mut self) -> Option<&mut EditableTrack> {
        self.tracks.get_mut(self.selected_track)
    }

    pub fn add_motor_track(&mut self, lang: Lang) {
        if self.tracks.len() >= MAX_TRACKS_UI {
            self.set_error(lang::msg_anim_limit_tracks(lang, MAX_TRACKS_UI));
            return;
        }
        let joint = next_free_motor_joint(&self.tracks);
        self.tracks.push(EditableTrack::Motor {
            joint,
            keys: vec![EditableMotorKey {
                time: 0.0,
                translation: [0.0, 0.0, 0.0],
                angle_deg: 0.0,
                interpolation: Interpolation::Slerp,
            }],
        });
        self.selected_track = self.tracks.len() - 1;
        self.selected_key = 0;
        self.dirty = true;
        self.set_status(lang.s().anim_status_track_added.to_string());
    }

    pub fn add_scalar_track(&mut self, lang: Lang) {
        if self.tracks.len() >= MAX_TRACKS_UI {
            self.set_error(lang::msg_anim_limit_tracks(lang, MAX_TRACKS_UI));
            return;
        }
        let target = next_free_scalar_target(&self.tracks);
        self.tracks.push(EditableTrack::Scalar {
            target,
            keys: vec![EditableScalarKey {
                time: 0.0,
                value: 0.0,
                interpolation: Interpolation::Linear,
            }],
        });
        self.selected_track = self.tracks.len() - 1;
        self.selected_key = 0;
        self.dirty = true;
        self.set_status(lang.s().anim_status_track_added.to_string());
    }

    pub fn remove_track(&mut self, lang: Lang) {
        if self.tracks.is_empty() {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        }
        if self.selected_track >= self.tracks.len() {
            self.clamp_selection();
        }
        self.tracks.remove(self.selected_track);
        self.clamp_selection();
        self.dirty = true;
        self.set_status(lang.s().anim_status_track_removed.to_string());
    }
    pub fn add_key_at_playhead(&mut self, lang: Lang) {
        let playhead = self.playhead_s;
        let Some(track) = self.current_track_mut() else {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        };
        match track {
            EditableTrack::Motor { keys, .. } => {
                if keys.len() >= MAX_KEYS_UI {
                    self.set_error(lang::msg_anim_limit_keys(lang, MAX_KEYS_UI));
                    return;
                }
                if keys.iter().any(|k| (k.time - playhead).abs() < 1e-6) {
                    self.set_error(lang.s().anim_err_duplicate_key_time.to_string());
                    return;
                }
                let (translation, angle_deg, interpolation) = sample_motor_source(keys, playhead);
                keys.push(EditableMotorKey {
                    time: playhead,
                    translation,
                    angle_deg,
                    interpolation,
                });
                keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                if let Some(index) = keys.iter().position(|k| (k.time - playhead).abs() < 1e-6) {
                    self.selected_key = index;
                }
            }
            EditableTrack::Scalar { keys, .. } => {
                if keys.len() >= MAX_KEYS_UI {
                    self.set_error(lang::msg_anim_limit_keys(lang, MAX_KEYS_UI));
                    return;
                }
                if keys.iter().any(|k| (k.time - playhead).abs() < 1e-6) {
                    self.set_error(lang.s().anim_err_duplicate_key_time.to_string());
                    return;
                }
                let (value, interpolation) = sample_scalar_source(keys, playhead);
                keys.push(EditableScalarKey {
                    time: playhead,
                    value,
                    interpolation,
                });
                keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                if let Some(index) = keys.iter().position(|k| (k.time - playhead).abs() < 1e-6) {
                    self.selected_key = index;
                }
            }
        }
        self.dirty = true;
        self.set_status(lang.s().anim_status_key_added.to_string());
    }

    pub fn remove_selected_key(&mut self, lang: Lang) {
        let selected_key = self.selected_key;
        let Some(track) = self.tracks.get_mut(self.selected_track) else {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        };
        let result: Result<(), String> = match track {
            EditableTrack::Motor { keys, .. } => {
                if keys.len() <= 1 {
                    Err(lang.s().anim_err_last_key.to_string())
                } else if selected_key >= keys.len() {
                    Err(lang.s().anim_err_no_key.to_string())
                } else {
                    keys.remove(selected_key);
                    Ok(())
                }
            }
            EditableTrack::Scalar { keys, .. } => {
                if keys.len() <= 1 {
                    Err(lang.s().anim_err_last_key.to_string())
                } else if selected_key >= keys.len() {
                    Err(lang.s().anim_err_no_key.to_string())
                } else {
                    keys.remove(selected_key);
                    Ok(())
                }
            }
        };
        match result {
            Ok(()) => {
                self.clamp_selection();
                self.dirty = true;
                self.set_status(lang.s().anim_status_key_removed.to_string());
            }
            Err(msg) => self.set_error(msg),
        }
    }

    pub fn add_event_at_playhead(&mut self, lang: Lang) {
        if self.events.len() >= MAX_EVENTS_UI {
            self.set_error(lang::msg_anim_limit_events(lang, MAX_EVENTS_UI));
            return;
        }
        let id = next_event_id(&self.events);
        let name = format!("event_{id}");
        self.events.push(EditableEvent {
            time: self.playhead_s,
            id,
            name,
        });
        self.events
            .sort_by(|a, b| a.time.total_cmp(&b.time).then(a.id.cmp(&b.id)));
        self.selected_event = self.events.len().saturating_sub(1);
        self.dirty = true;
        self.set_status(lang.s().anim_status_event_added.to_string());
    }

    pub fn remove_selected_event(&mut self, lang: Lang) {
        if self.events.is_empty() {
            self.set_error(lang.s().anim_err_no_event.to_string());
            return;
        }
        if self.selected_event >= self.events.len() {
            self.clamp_selection();
        }
        self.events.remove(self.selected_event);
        self.clamp_selection();
        self.dirty = true;
        self.set_status(lang.s().anim_status_event_removed.to_string());
    }

    pub fn toggle_play(&mut self) {
        self.playing = !self.playing;
    }

    pub fn stop(&mut self) {
        self.playing = false;
        self.playhead_s = 0.0;
    }

    pub fn set_loop_mode_next(&mut self) {
        self.loop_mode = match self.loop_mode {
            LoopMode::Clamp => LoopMode::Loop,
            LoopMode::Loop => LoopMode::PingPong,
            LoopMode::PingPong => LoopMode::Clamp,
        };
        self.dirty = true;
    }

    pub fn scrub_to(&mut self, time_s: f64) {
        if !time_s.is_finite() {
            return;
        }
        self.playhead_s = time_s.clamp(0.0, self.duration_s.max(0.0));
    }

    pub fn advance(&mut self, dt_s: f64) {
        if !self.playing || !dt_s.is_finite() || !self.speed.is_finite() {
            return;
        }
        let dt = dt_s * self.speed;
        let dur = self.duration_s.max(1e-6);
        let next = self.playhead_s + dt;
        match self.loop_mode {
            LoopMode::Clamp => {
                self.playhead_s = next.clamp(0.0, dur);
                if (self.playhead_s <= 0.0 && dt < 0.0) || (self.playhead_s >= dur && dt > 0.0) {
                    self.playing = false;
                }
            }
            LoopMode::Loop => {
                let mut t = next % dur;
                if t < 0.0 {
                    t += dur;
                }
                self.playhead_s = t;
            }
            LoopMode::PingPong => {
                let period = dur * 2.0;
                let mut t = next % period;
                if t < 0.0 {
                    t += period;
                }
                if t > dur {
                    t = period - t;
                }
                self.playhead_s = t.clamp(0.0, dur);
            }
        }
    }

    /// Select a track by index (clamped/validated).
    pub fn select_track(&mut self, index: usize) {
        if self.tracks.is_empty() {
            self.selected_track = 0;
            self.selected_key = 0;
            return;
        }
        self.selected_track = index.min(self.tracks.len() - 1);
        self.clamp_selection();
    }

    /// Select a key in the current track.
    pub fn select_key(&mut self, index: usize) {
        let count = self.current_track().map_or(0, EditableTrack::key_count);
        if count == 0 {
            self.selected_key = 0;
            return;
        }
        self.selected_key = index.min(count - 1);
    }

    /// Select an event by index.
    pub fn select_event(&mut self, index: usize) {
        if self.events.is_empty() {
            self.selected_event = 0;
            return;
        }
        self.selected_event = index.min(self.events.len() - 1);
    }

    /// Pick nearest key in a track to `time_s` within `tolerance_s`.
    /// Deterministic: smallest abs delta, tie-break by smaller index.
    #[must_use]
    pub fn pick_key_nearest(
        &self,
        track_index: usize,
        time_s: f64,
        tolerance_s: f64,
    ) -> Option<usize> {
        let track = self.tracks.get(track_index)?;
        let key_times: Vec<f64> = match track {
            EditableTrack::Motor { keys, .. } => keys.iter().map(|k| k.time).collect(),
            EditableTrack::Scalar { keys, .. } => keys.iter().map(|k| k.time).collect(),
        };
        pick_nearest_index(&key_times, time_s, tolerance_s)
    }

    /// Pick nearest event to `time_s` within `tolerance_s`.
    /// Deterministic: smallest abs delta, tie-break by smaller index.
    #[must_use]
    pub fn pick_event_nearest(&self, time_s: f64, tolerance_s: f64) -> Option<usize> {
        let event_times: Vec<f64> = self.events.iter().map(|e| e.time).collect();
        pick_nearest_index(&event_times, time_s, tolerance_s)
    }

    /// Select nearest key in the given track (if any) and scrub playhead to it.
    pub fn select_key_by_time(
        &mut self,
        track_index: usize,
        time_s: f64,
        tolerance_s: f64,
    ) -> bool {
        let Some(index) = self.pick_key_nearest(track_index, time_s, tolerance_s) else {
            return false;
        };
        self.selected_track = track_index.min(self.tracks.len().saturating_sub(1));
        self.selected_key = index;
        if let Some(t) = self.selected_key_time() {
            self.playhead_s = t.clamp(0.0, self.duration_s.max(0.0));
        }
        true
    }

    /// Select nearest event (if any) and scrub playhead to it.
    pub fn select_event_by_time(&mut self, time_s: f64, tolerance_s: f64) -> bool {
        let Some(index) = self.pick_event_nearest(time_s, tolerance_s) else {
            return false;
        };
        self.selected_event = index;
        if let Some(ev) = self.events.get(index) {
            self.playhead_s = ev.time.clamp(0.0, self.duration_s.max(0.0));
        }
        true
    }

    #[must_use]
    pub fn selected_key_time(&self) -> Option<f64> {
        let track = self.tracks.get(self.selected_track)?;
        match track {
            EditableTrack::Motor { keys, .. } => keys.get(self.selected_key).map(|k| k.time),
            EditableTrack::Scalar { keys, .. } => keys.get(self.selected_key).map(|k| k.time),
        }
    }

    /// Duplicate selected key to the current playhead. Refuses duplicate time.
    pub fn duplicate_selected_key_to_playhead(&mut self, lang: Lang) {
        let playhead = self.playhead_s;
        let Some(track) = self.tracks.get(self.selected_track) else {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        };
        // Validate first (no mutation on error).
        match track {
            EditableTrack::Motor { keys, .. } => {
                if keys.is_empty() {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                }
                if self.selected_key >= keys.len() {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                }
                if keys.len() >= MAX_KEYS_UI {
                    self.set_error(lang::msg_anim_limit_keys(lang, MAX_KEYS_UI));
                    return;
                }
                if keys.iter().any(|k| (k.time - playhead).abs() < 1e-6) {
                    self.set_error(lang.s().anim_err_duplicate_key_time.to_string());
                    return;
                }
                let src = keys[self.selected_key].clone();
                let mut new_key = src;
                new_key.time = playhead;
                let Some(track_mut) = self.tracks.get_mut(self.selected_track) else {
                    self.set_error(lang.s().anim_err_no_track.to_string());
                    return;
                };
                if let EditableTrack::Motor { keys, .. } = track_mut {
                    keys.push(new_key);
                    keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                    if let Some(index) = keys.iter().position(|k| (k.time - playhead).abs() < 1e-6)
                    {
                        self.selected_key = index;
                    }
                }
            }
            EditableTrack::Scalar { keys, .. } => {
                if keys.is_empty() {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                }
                if self.selected_key >= keys.len() {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                }
                if keys.len() >= MAX_KEYS_UI {
                    self.set_error(lang::msg_anim_limit_keys(lang, MAX_KEYS_UI));
                    return;
                }
                if keys.iter().any(|k| (k.time - playhead).abs() < 1e-6) {
                    self.set_error(lang.s().anim_err_duplicate_key_time.to_string());
                    return;
                }
                let src = keys[self.selected_key].clone();
                let mut new_key = src;
                new_key.time = playhead;
                let Some(track_mut) = self.tracks.get_mut(self.selected_track) else {
                    self.set_error(lang.s().anim_err_no_track.to_string());
                    return;
                };
                if let EditableTrack::Scalar { keys, .. } = track_mut {
                    keys.push(new_key);
                    keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                    if let Some(index) = keys.iter().position(|k| (k.time - playhead).abs() < 1e-6)
                    {
                        self.selected_key = index;
                    }
                }
            }
        }
        self.dirty = true;
        self.set_status(lang.s().anim_status_key_duplicated.to_string());
    }

    /// Cycle interpolation of the selected key.
    pub fn cycle_selected_key_interpolation(&mut self, lang: Lang) {
        let Some(track) = self.tracks.get_mut(self.selected_track) else {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        };
        match track {
            EditableTrack::Motor { keys, .. } => {
                let Some(key) = keys.get_mut(self.selected_key) else {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                };
                key.interpolation = next_motor_interp(key.interpolation);
            }
            EditableTrack::Scalar { keys, .. } => {
                let Some(key) = keys.get_mut(self.selected_key) else {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                };
                key.interpolation = next_scalar_interp(key.interpolation);
            }
        }
        self.dirty = true;
        self.set_status(lang.s().anim_status_interp_changed.to_string());
    }

    /// Move selected key time by delta seconds. Rejects collisions/out-of-range.
    pub fn nudge_selected_key_time(&mut self, delta_s: f64, lang: Lang) {
        if !delta_s.is_finite() {
            self.set_error(lang.s().anim_err_invalid_time.to_string());
            return;
        }
        let Some(track) = self.tracks.get(self.selected_track) else {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        };
        let (count, old_time) = match track {
            EditableTrack::Motor { keys, .. } => {
                let Some(k) = keys.get(self.selected_key) else {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                };
                (keys.len(), k.time)
            }
            EditableTrack::Scalar { keys, .. } => {
                let Some(k) = keys.get(self.selected_key) else {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                };
                (keys.len(), k.time)
            }
        };
        if count == 0 {
            self.set_error(lang.s().anim_err_no_key.to_string());
            return;
        }
        let new_time = (old_time + delta_s).clamp(0.0, self.duration_s.max(0.0));
        if (new_time - old_time).abs() < 1e-12 {
            self.set_status(lang.s().anim_status_key_time_changed.to_string());
            return;
        }
        // Check collision against other keys.
        let collision = match track {
            EditableTrack::Motor { keys, .. } => keys
                .iter()
                .enumerate()
                .any(|(i, k)| i != self.selected_key && (k.time - new_time).abs() < 1e-6),
            EditableTrack::Scalar { keys, .. } => keys
                .iter()
                .enumerate()
                .any(|(i, k)| i != self.selected_key && (k.time - new_time).abs() < 1e-6),
        };
        if collision {
            self.set_error(lang.s().anim_err_duplicate_key_time.to_string());
            return;
        }
        let Some(track_mut) = self.tracks.get_mut(self.selected_track) else {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        };
        match track_mut {
            EditableTrack::Motor { keys, .. } => {
                if let Some(k) = keys.get_mut(self.selected_key) {
                    k.time = new_time;
                }
                keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                if let Some(index) = keys.iter().position(|k| (k.time - new_time).abs() < 1e-9) {
                    self.selected_key = index;
                }
            }
            EditableTrack::Scalar { keys, .. } => {
                if let Some(k) = keys.get_mut(self.selected_key) {
                    k.time = new_time;
                }
                keys.sort_by(|a, b| a.time.total_cmp(&b.time));
                if let Some(index) = keys.iter().position(|k| (k.time - new_time).abs() < 1e-9) {
                    self.selected_key = index;
                }
            }
        }
        self.dirty = true;
        self.set_status(lang.s().anim_status_key_time_changed.to_string());
    }

    /// Nudge selected motor key angle (degrees) or scalar value depending on track type.
    pub fn nudge_selected_key_value(&mut self, delta: f64, lang: Lang) {
        if !delta.is_finite() {
            self.set_error(lang.s().anim_err_invalid_value.to_string());
            return;
        }
        let Some(track) = self.tracks.get_mut(self.selected_track) else {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        };
        match track {
            EditableTrack::Motor { keys, .. } => {
                let Some(key) = keys.get_mut(self.selected_key) else {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                };
                let next = key.angle_deg + delta;
                if !next.is_finite() || next.abs() > 36000.0 {
                    self.set_error(lang.s().anim_err_invalid_value.to_string());
                    return;
                }
                key.angle_deg = next;
            }
            EditableTrack::Scalar { keys, .. } => {
                let Some(key) = keys.get_mut(self.selected_key) else {
                    self.set_error(lang.s().anim_err_no_key.to_string());
                    return;
                };
                let next = f64::from(key.value) + delta;
                if !next.is_finite() || next > f64::from(f32::MAX) || next < f64::from(f32::MIN) {
                    self.set_error(lang.s().anim_err_invalid_value.to_string());
                    return;
                }
                key.value = next as f32;
            }
        }
        self.dirty = true;
        self.set_status(lang.s().anim_status_value_changed.to_string());
    }

    pub fn jump_start(&mut self) {
        self.scrub_to(0.0);
    }

    pub fn jump_end(&mut self) {
        self.scrub_to(self.duration_s);
    }

    pub fn step_frame(&mut self, frames: i32) {
        let step = 1.0 / 30.0;
        let delta = f64::from(frames) * step;
        self.scrub_to(self.playhead_s + delta);
    }

    pub fn jump_prev_key(&mut self, lang: Lang) {
        let Some(track) = self.tracks.get(self.selected_track) else {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        };
        let times: Vec<f64> = match track {
            EditableTrack::Motor { keys, .. } => keys.iter().map(|k| k.time).collect(),
            EditableTrack::Scalar { keys, .. } => keys.iter().map(|k| k.time).collect(),
        };
        if times.is_empty() {
            self.set_error(lang.s().anim_err_no_key.to_string());
            return;
        }
        let target = self.playhead_s - 1e-6;
        let mut candidate: Option<(usize, f64)> = None;
        for (i, t) in times.iter().copied().enumerate() {
            if t <= target {
                candidate = Some((i, t));
            }
        }
        if let Some((i, t)) = candidate {
            self.selected_key = i;
            self.scrub_to(t);
            self.set_status(lang.s().anim_status_jump_key.to_string());
        } else {
            // wrap-less: go to first key
            self.selected_key = 0;
            self.scrub_to(times[0]);
            self.set_status(lang.s().anim_status_jump_key.to_string());
        }
    }

    pub fn jump_next_key(&mut self, lang: Lang) {
        let Some(track) = self.tracks.get(self.selected_track) else {
            self.set_error(lang.s().anim_err_no_track.to_string());
            return;
        };
        let times: Vec<f64> = match track {
            EditableTrack::Motor { keys, .. } => keys.iter().map(|k| k.time).collect(),
            EditableTrack::Scalar { keys, .. } => keys.iter().map(|k| k.time).collect(),
        };
        if times.is_empty() {
            self.set_error(lang.s().anim_err_no_key.to_string());
            return;
        }
        let target = self.playhead_s + 1e-6;
        let mut candidate: Option<(usize, f64)> = None;
        for (i, t) in times.iter().copied().enumerate() {
            if t >= target {
                candidate = Some((i, t));
                break;
            }
        }
        if let Some((i, t)) = candidate {
            self.selected_key = i;
            self.scrub_to(t);
            self.set_status(lang.s().anim_status_jump_key.to_string());
        } else {
            let last = times.len() - 1;
            self.selected_key = last;
            self.scrub_to(times[last]);
            self.set_status(lang.s().anim_status_jump_key.to_string());
        }
    }

    pub fn jump_prev_event(&mut self, lang: Lang) {
        if self.events.is_empty() {
            self.set_error(lang.s().anim_err_no_event.to_string());
            return;
        }
        let target = self.playhead_s - 1e-6;
        let mut candidate: Option<(usize, f64)> = None;
        for (i, ev) in self.events.iter().enumerate() {
            if ev.time <= target {
                candidate = Some((i, ev.time));
            }
        }
        if let Some((i, t)) = candidate {
            self.selected_event = i;
            self.scrub_to(t);
        } else {
            self.selected_event = 0;
            self.scrub_to(self.events[0].time);
        }
        self.set_status(lang.s().anim_status_jump_event.to_string());
    }

    pub fn jump_next_event(&mut self, lang: Lang) {
        if self.events.is_empty() {
            self.set_error(lang.s().anim_err_no_event.to_string());
            return;
        }
        let target = self.playhead_s + 1e-6;
        let mut candidate: Option<(usize, f64)> = None;
        for (i, ev) in self.events.iter().enumerate() {
            if ev.time >= target {
                candidate = Some((i, ev.time));
                break;
            }
        }
        if let Some((i, t)) = candidate {
            self.selected_event = i;
            self.scrub_to(t);
        } else {
            let last = self.events.len() - 1;
            self.selected_event = last;
            self.scrub_to(self.events[last].time);
        }
        self.set_status(lang.s().anim_status_jump_event.to_string());
    }

    pub fn build_clip(&self) -> Result<AnimationClip, String> {
        let name = self.clip_name.trim();
        if name.is_empty() {
            return Err("animation clip name is empty".to_string());
        }
        if !self.duration_s.is_finite() || self.duration_s <= 0.0 {
            return Err("animation duration is invalid".to_string());
        }
        let mut tracks: Vec<Track> = Vec::with_capacity(self.tracks.len());
        for (track_index, track) in self.tracks.iter().enumerate() {
            match track {
                EditableTrack::Motor { joint, keys } => {
                    if keys.is_empty() {
                        return Err(format!("motor track {track_index} has no keys"));
                    }
                    let mut out_keys: Vec<MotorKey> = Vec::with_capacity(keys.len());
                    for (key_index, key) in keys.iter().enumerate() {
                        if !key.time.is_finite() || key.time < 0.0 || key.time > self.duration_s {
                            return Err(format!(
                                "motor track {track_index} key {key_index} has invalid time"
                            ));
                        }
                        if !key.translation[0].is_finite()
                            || !key.translation[1].is_finite()
                            || !key.translation[2].is_finite()
                            || !key.angle_deg.is_finite()
                        {
                            return Err(format!(
                                "motor track {track_index} key {key_index} has non-finite value"
                            ));
                        }
                        let angle_rad = key.angle_deg.to_radians() as f32;
                        let rotation = Motor::rotation([0.0, 0.0, 1.0], angle_rad)
                            .map_err(|e| format!("motor track {track_index} key {key_index} rotation invalid: {e}"))?;
                        let translation = Motor::translation(
                            key.translation[0] as f32,
                            key.translation[1] as f32,
                            key.translation[2] as f32,
                        )
                        .map_err(|e| format!("motor track {track_index} key {key_index} translation invalid: {e}"))?;
                        let value = translation.compose(&rotation).map_err(|e| {
                            format!(
                                "motor track {track_index} key {key_index} compose invalid: {e}"
                            )
                        })?;
                        let interpolation = match key.interpolation {
                            Interpolation::Slerp | Interpolation::Nlerp | Interpolation::Step => {
                                key.interpolation
                            }
                            Interpolation::Linear => Interpolation::Nlerp,
                        };
                        out_keys.push(MotorKey {
                            time: key.time,
                            value,
                            interpolation,
                        });
                    }
                    tracks.push(Track::Motor {
                        joint: *joint,
                        keys: out_keys,
                    });
                }
                EditableTrack::Scalar { target, keys } => {
                    if keys.is_empty() {
                        return Err(format!("scalar track {track_index} has no keys"));
                    }
                    let mut out_keys: Vec<ScalarKey> = Vec::with_capacity(keys.len());
                    for (key_index, key) in keys.iter().enumerate() {
                        if !key.time.is_finite() || key.time < 0.0 || key.time > self.duration_s {
                            return Err(format!(
                                "scalar track {track_index} key {key_index} has invalid time"
                            ));
                        }
                        if !key.value.is_finite() {
                            return Err(format!(
                                "scalar track {track_index} key {key_index} has non-finite value"
                            ));
                        }
                        let interpolation = match key.interpolation {
                            Interpolation::Linear | Interpolation::Step => key.interpolation,
                            Interpolation::Slerp | Interpolation::Nlerp => Interpolation::Linear,
                        };
                        out_keys.push(ScalarKey {
                            time: key.time,
                            value: key.value,
                            interpolation,
                        });
                    }
                    tracks.push(Track::Scalar {
                        target: *target,
                        keys: out_keys,
                    });
                }
            }
        }
        let mut events: Vec<EventMarker> = Vec::with_capacity(self.events.len());
        for (index, event) in self.events.iter().enumerate() {
            if !event.time.is_finite() || event.time < 0.0 || event.time > self.duration_s {
                return Err(format!("event {index} has invalid time"));
            }
            events.push(EventMarker {
                time: event.time,
                id: event.id,
            });
        }
        AnimationClip::new(name.to_string(), self.duration_s, tracks, events)
            .map_err(|e| format!("animation clip invalid: {e}"))
    }

    /// Sample preview statistics at the current playhead.
    pub fn preview_stats(&self) -> AnimPreviewStats {
        let mut stats = AnimPreviewStats {
            track_count: self.tracks.len(),
            key_count: self.tracks.iter().map(EditableTrack::key_count).sum(),
            event_count: self.events.len(),
            duration_s: self.duration_s,
            playhead_s: self.playhead_s,
            playing: self.playing,
            loop_mode: self.loop_mode,
            sampled_motors: Vec::new(),
            sampled_scalars: Vec::new(),
            error: None,
        };
        let clip = match self.build_clip() {
            Ok(c) => c,
            Err(err) => {
                stats.error = Some(err);
                return stats;
            }
        };
        let mut player = AnimationPlayer::new(&clip);
        player.set_loop_mode(self.loop_mode);
        if let Err(err) = player.set_time(self.playhead_s) {
            stats.error = Some(format!("preview seek failed: {err}"));
            return stats;
        }
        // Sample manually via clip.sample_time + track evaluation by reusing player sample into pose
        // when we have a skeleton; for a lightweight preview without skeleton, sample scalar tracks
        // and report motor key presence via clip metadata.
        for track in clip.tracks() {
            match track {
                Track::Motor { joint, keys } => {
                    // Report nearest key value as a cheap preview without skeleton binding.
                    let t = stats.playhead_s.clamp(0.0, clip.duration());
                    if let Some(key) = nearest_motor_key(keys, t) {
                        stats
                            .sampled_motors
                            .push((*joint, key.time, key.interpolation));
                    }
                }
                Track::Scalar { target, keys } => {
                    let t = stats.playhead_s.clamp(0.0, clip.duration());
                    let value = sample_scalar_value(keys, t);
                    stats.sampled_scalars.push((*target, value));
                }
            }
        }
        // Also validate player can advance.
        let mut p2 = player;
        p2.play();
        if let Err(err) = p2.advance(1.0 / 60.0) {
            stats.error = Some(format!("preview advance failed: {err}"));
        }
        stats
    }

    pub fn save_to_project(&mut self, project_dir: &Path, lang: Lang) -> Result<(), String> {
        let path = animation_path(project_dir);
        let text = serialize_animation_text(self)?;
        write_atomic(&path, &text)
            .map_err(|e| lang::msg_anim_save_failed(lang, &path.display().to_string(), &e))?;
        self.path = path;
        self.dirty = false;
        self.last_error = None;
        self.last_status = lang::msg_anim_saved(lang, &self.path.display().to_string());
        Ok(())
    }

    pub fn load_from_project(&mut self, project_dir: &Path, lang: Lang) -> Result<bool, String> {
        let path = animation_path(project_dir);
        self.path = path.clone();
        if !path.exists() {
            self.reset_default(lang);
            self.path = path;
            self.last_status = lang.s().anim_status_new_default.to_string();
            return Ok(false);
        }
        if !path.is_file() {
            let msg =
                lang::msg_anim_load_failed(lang, &path.display().to_string(), "path is not a file");
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            return Err(msg);
        }
        let text = fs::read_to_string(&path).map_err(|e| {
            let msg = lang::msg_anim_load_failed(lang, &path.display().to_string(), &e.to_string());
            self.last_error = Some(msg.clone());
            self.last_status.clone_from(&msg);
            msg
        })?;
        let loaded = parse_animation_text(&text, &path, lang)?;
        *self = loaded;
        self.path = path.clone();
        self.last_error = None;
        self.last_status = lang::msg_anim_loaded(lang, &path.display().to_string());
        Ok(true)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnimPreviewStats {
    pub track_count: usize,
    pub key_count: usize,
    pub event_count: usize,
    pub duration_s: f64,
    pub playhead_s: f64,
    pub playing: bool,
    pub loop_mode: LoopMode,
    pub sampled_motors: Vec<(u16, f64, Interpolation)>,
    pub sampled_scalars: Vec<(u16, f32)>,
    pub error: Option<String>,
}

#[must_use]
pub fn animation_path(project_dir: &Path) -> PathBuf {
    project_dir.join("scenes").join(ANIMATION_FILE_NAME)
}

fn temp_sibling_path(path: &Path, counter: u64) -> Result<PathBuf, String> {
    let Some(parent) = path.parent() else {
        return Err(format!(
            "animation path '{}' has no parent directory",
            path.display()
        ));
    };
    let Some(file_name) = path.file_name().and_then(|name| name.to_str()) else {
        return Err(format!(
            "animation path '{}' has invalid file name",
            path.display()
        ));
    };
    Ok(parent.join(format!(".{file_name}.tmp-{}-{counter}", std::process::id())))
}

fn sanitize_token(value: &str) -> String {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return "unnamed".to_string();
    }
    let mut out = String::with_capacity(trimmed.len().min(MAX_NAME_LEN));
    for ch in trimmed.chars().take(MAX_NAME_LEN) {
        if ch.is_control() {
            continue;
        }
        out.push(ch);
    }
    if out.trim().is_empty() {
        "unnamed".to_string()
    } else {
        out
    }
}

fn loop_mode_name(mode: LoopMode) -> &'static str {
    match mode {
        LoopMode::Clamp => "Clamp",
        LoopMode::Loop => "Loop",
        LoopMode::PingPong => "PingPong",
    }
}

fn parse_loop_mode(
    value: &str,
    _line_no: usize,
    path: &Path,
    lang: Lang,
) -> Result<LoopMode, String> {
    match value {
        "Clamp" | "Once" => Ok(LoopMode::Clamp),
        "Loop" => Ok(LoopMode::Loop),
        "PingPong" => Ok(LoopMode::PingPong),
        _ => Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "invalid loop mode",
        )),
    }
}

fn interp_name(value: Interpolation) -> &'static str {
    match value {
        Interpolation::Step => "Step",
        Interpolation::Linear => "Linear",
        Interpolation::Slerp => "Slerp",
        Interpolation::Nlerp => "Nlerp",
    }
}

fn parse_interp(
    value: &str,
    _line_no: usize,
    path: &Path,
    lang: Lang,
) -> Result<Interpolation, String> {
    match value {
        "Step" => Ok(Interpolation::Step),
        "Linear" => Ok(Interpolation::Linear),
        "Slerp" => Ok(Interpolation::Slerp),
        "Nlerp" => Ok(Interpolation::Nlerp),
        _ => Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "invalid interpolation",
        )),
    }
}
fn ogon_string_attr<'a>(node: &'a threetone::ogon::OgonNode, key: &str) -> Option<&'a str> {
    match node.get_attribute(key) {
        Some(threetone::ogon::OgonValue::String(value)) => Some(value.as_str()),
        _ => None,
    }
}

fn ogon_f64_attr(node: &threetone::ogon::OgonNode, key: &str) -> Option<f64> {
    match node.get_attribute(key) {
        Some(threetone::ogon::OgonValue::Float(value)) if value.is_finite() => Some(*value),
        Some(threetone::ogon::OgonValue::Int(value)) => Some(*value as f64),
        _ => None,
    }
}

fn ogon_i64_attr(node: &threetone::ogon::OgonNode, key: &str) -> Option<i64> {
    match node.get_attribute(key) {
        Some(threetone::ogon::OgonValue::Int(value)) => Some(*value),
        _ => None,
    }
}

fn ogon_array_attr<'a>(
    node: &'a threetone::ogon::OgonNode,
    key: &str,
) -> Option<&'a [threetone::ogon::OgonValue]> {
    match node.get_attribute(key) {
        Some(threetone::ogon::OgonValue::Array(items)) => Some(items.as_slice()),
        _ => None,
    }
}

fn ogon_object_attr(
    value: &threetone::ogon::OgonValue,
) -> Option<&std::collections::BTreeMap<String, threetone::ogon::OgonValue>> {
    match value {
        threetone::ogon::OgonValue::Object(map) => Some(map),
        _ => None,
    }
}

fn obj_f64(
    obj: &std::collections::BTreeMap<String, threetone::ogon::OgonValue>,
    key: &str,
) -> Option<f64> {
    match obj.get(key) {
        Some(threetone::ogon::OgonValue::Float(value)) if value.is_finite() => Some(*value),
        Some(threetone::ogon::OgonValue::Int(value)) => Some(*value as f64),
        _ => None,
    }
}

fn obj_string<'a>(
    obj: &'a std::collections::BTreeMap<String, threetone::ogon::OgonValue>,
    key: &str,
) -> Option<&'a str> {
    match obj.get(key) {
        Some(threetone::ogon::OgonValue::String(value)) => Some(value.as_str()),
        _ => None,
    }
}

fn make_anim_doc(state: &AnimationWorkspaceState) -> Result<threetone::ogon::OgonDocument, String> {
    if state.clip_name.trim().is_empty() {
        return Err("animation clip name is empty".to_string());
    }
    if !state.duration_s.is_finite() || state.duration_s <= 0.0 {
        return Err("animation duration is invalid".to_string());
    }
    if !state.playhead_s.is_finite()
        || state.playhead_s < 0.0
        || state.playhead_s > state.duration_s
    {
        return Err("animation playhead is invalid".to_string());
    }
    if !state.speed.is_finite() {
        return Err("animation speed is invalid".to_string());
    }
    // Validate buildable before save.
    let _ = state.build_clip()?;

    let mut doc = threetone::ogon::OgonDocument::default();
    doc.metadata.version = Some("1.0".to_string());
    doc.metadata
        .custom
        .insert("format".to_string(), "3tone.animation.clip".to_string());
    doc.metadata
        .custom
        .insert("schema".to_string(), "1".to_string());

    let clip_node = threetone::ogon::OgonNode::new("AnimationClip", "main")
        .with_attribute(
            "name",
            threetone::ogon::OgonValue::String(sanitize_token(&state.clip_name)),
        )
        .with_attribute(
            "duration_s",
            threetone::ogon::OgonValue::Float(state.duration_s),
        )
        .with_attribute(
            "loop",
            threetone::ogon::OgonValue::String(loop_mode_name(state.loop_mode).to_string()),
        )
        .with_attribute("speed", threetone::ogon::OgonValue::Float(state.speed))
        .with_attribute(
            "playhead_s",
            threetone::ogon::OgonValue::Float(state.playhead_s),
        );
    doc.graph.nodes.push(clip_node);

    for (track_index, track) in state.tracks.iter().enumerate() {
        match track {
            EditableTrack::Motor { joint, keys } => {
                let mut key_values = Vec::with_capacity(keys.len());
                for key in keys {
                    let mut obj = std::collections::BTreeMap::new();
                    obj.insert(
                        "time".to_string(),
                        threetone::ogon::OgonValue::Float(key.time),
                    );
                    obj.insert(
                        "tx".to_string(),
                        threetone::ogon::OgonValue::Float(key.translation[0]),
                    );
                    obj.insert(
                        "ty".to_string(),
                        threetone::ogon::OgonValue::Float(key.translation[1]),
                    );
                    obj.insert(
                        "tz".to_string(),
                        threetone::ogon::OgonValue::Float(key.translation[2]),
                    );
                    obj.insert(
                        "angle_deg".to_string(),
                        threetone::ogon::OgonValue::Float(key.angle_deg),
                    );
                    obj.insert(
                        "interpolation".to_string(),
                        threetone::ogon::OgonValue::String(
                            interp_name(key.interpolation).to_string(),
                        ),
                    );
                    key_values.push(threetone::ogon::OgonValue::Object(obj));
                }
                let node =
                    threetone::ogon::OgonNode::new("MotorTrack", format!("motor_{track_index}"))
                        .with_attribute("joint", threetone::ogon::OgonValue::Int(i64::from(*joint)))
                        .with_attribute("keys", threetone::ogon::OgonValue::Array(key_values));
                doc.graph.nodes.push(node);
            }
            EditableTrack::Scalar { target, keys } => {
                let mut key_values = Vec::with_capacity(keys.len());
                for key in keys {
                    let mut obj = std::collections::BTreeMap::new();
                    obj.insert(
                        "time".to_string(),
                        threetone::ogon::OgonValue::Float(key.time),
                    );
                    obj.insert(
                        "value".to_string(),
                        threetone::ogon::OgonValue::Float(f64::from(key.value)),
                    );
                    obj.insert(
                        "interpolation".to_string(),
                        threetone::ogon::OgonValue::String(
                            interp_name(key.interpolation).to_string(),
                        ),
                    );
                    key_values.push(threetone::ogon::OgonValue::Object(obj));
                }
                let node =
                    threetone::ogon::OgonNode::new("ScalarTrack", format!("scalar_{track_index}"))
                        .with_attribute(
                            "target",
                            threetone::ogon::OgonValue::Int(i64::from(*target)),
                        )
                        .with_attribute("keys", threetone::ogon::OgonValue::Array(key_values));
                doc.graph.nodes.push(node);
            }
        }
    }

    for (index, event) in state.events.iter().enumerate() {
        let node = threetone::ogon::OgonNode::new("EventMarker", format!("event_{index}"))
            .with_attribute("time", threetone::ogon::OgonValue::Float(event.time))
            .with_attribute(
                "event_id",
                threetone::ogon::OgonValue::Int(i64::from(event.id)),
            )
            .with_attribute(
                "name",
                threetone::ogon::OgonValue::String(sanitize_token(&event.name)),
            );
        doc.graph.nodes.push(node);
    }

    Ok(doc)
}

pub fn serialize_animation_text(state: &AnimationWorkspaceState) -> Result<String, String> {
    let doc = make_anim_doc(state)?;
    doc.to_ogon()
        .map_err(|e| format!("animation OGON serialize failed: {e}"))
}

pub fn parse_animation_text(
    text: &str,
    path: &Path,
    lang: Lang,
) -> Result<AnimationWorkspaceState, String> {
    let trimmed = text.trim_start();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "JSON is not supported; use OGON .clip.ogon",
        ));
    }

    let doc = threetone::ogon::OgonDocument::parse(text).map_err(|e| {
        lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            &format!("invalid OGON: {e}"),
        )
    })?;

    let format = doc.metadata.get("format").unwrap_or("");
    let schema = doc.metadata.get("schema").unwrap_or("");
    if format != "3tone.animation.clip" {
        return Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "invalid animation format metadata",
        ));
    }
    if schema != "1" {
        return Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "unsupported animation schema version",
        ));
    }

    let mut clip_name = String::from("clip_main");
    let mut duration_s = 1.0f64;
    let mut loop_mode = LoopMode::Loop;
    let mut speed = 1.0f64;
    let mut playhead_s = 0.0f64;
    let mut saw_clip = false;
    let mut tracks: Vec<EditableTrack> = Vec::new();
    let mut events: Vec<EditableEvent> = Vec::new();

    for node in &doc.graph.nodes {
        match node.type_name.as_str() {
            "AnimationClip" => {
                if saw_clip {
                    return Err(lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "duplicate AnimationClip node",
                    ));
                }
                saw_clip = true;
                if let Some(name) = ogon_string_attr(node, "name") {
                    clip_name = sanitize_token(name);
                }
                duration_s = ogon_f64_attr(node, "duration_s").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "AnimationClip.duration_s is invalid",
                    )
                })?;
                if let Some(loop_name) = ogon_string_attr(node, "loop") {
                    loop_mode = parse_loop_mode(loop_name, 0, path, lang)?;
                }
                speed = ogon_f64_attr(node, "speed").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "AnimationClip.speed is invalid",
                    )
                })?;
                playhead_s = ogon_f64_attr(node, "playhead_s").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "AnimationClip.playhead_s is invalid",
                    )
                })?;
            }
            "MotorTrack" => {
                let joint = ogon_i64_attr(node, "joint").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "MotorTrack.joint is invalid",
                    )
                })?;
                if joint < 0 || joint > i64::from(u16::MAX) {
                    return Err(lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "MotorTrack.joint is out of range",
                    ));
                }
                let key_values = ogon_array_attr(node, "keys").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "MotorTrack.keys is invalid",
                    )
                })?;
                if key_values.len() > MAX_KEYS_UI {
                    return Err(lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "too many keys in motor track",
                    ));
                }
                let mut keys = Vec::with_capacity(key_values.len());
                for value in key_values {
                    let obj = ogon_object_attr(value).ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "motor key must be an object",
                        )
                    })?;
                    let time = obj_f64(obj, "time").ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "motor key.time is invalid",
                        )
                    })?;
                    let tx = obj_f64(obj, "tx").ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "motor key.tx is invalid",
                        )
                    })?;
                    let ty = obj_f64(obj, "ty").ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "motor key.ty is invalid",
                        )
                    })?;
                    let tz = obj_f64(obj, "tz").ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "motor key.tz is invalid",
                        )
                    })?;
                    let angle_deg = obj_f64(obj, "angle_deg").ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "motor key.angle_deg is invalid",
                        )
                    })?;
                    let interp = obj_string(obj, "interpolation").ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "motor key.interpolation is invalid",
                        )
                    })?;
                    let interpolation = parse_interp(interp, 0, path, lang)?;
                    if !time.is_finite()
                        || !tx.is_finite()
                        || !ty.is_finite()
                        || !tz.is_finite()
                        || !angle_deg.is_finite()
                    {
                        return Err(lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "motor key contains non-finite value",
                        ));
                    }
                    keys.push(EditableMotorKey {
                        time,
                        translation: [tx, ty, tz],
                        angle_deg,
                        interpolation,
                    });
                }
                tracks.push(EditableTrack::Motor {
                    joint: joint as u16,
                    keys,
                });
            }
            "ScalarTrack" => {
                let target = ogon_i64_attr(node, "target").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "ScalarTrack.target is invalid",
                    )
                })?;
                if target < 0 || target > i64::from(u16::MAX) {
                    return Err(lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "ScalarTrack.target is out of range",
                    ));
                }
                let key_values = ogon_array_attr(node, "keys").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "ScalarTrack.keys is invalid",
                    )
                })?;
                if key_values.len() > MAX_KEYS_UI {
                    return Err(lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "too many keys in scalar track",
                    ));
                }
                let mut keys = Vec::with_capacity(key_values.len());
                for value in key_values {
                    let obj = ogon_object_attr(value).ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "scalar key must be an object",
                        )
                    })?;
                    let time = obj_f64(obj, "time").ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "scalar key.time is invalid",
                        )
                    })?;
                    let v = obj_f64(obj, "value").ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "scalar key.value is invalid",
                        )
                    })?;
                    let interp = obj_string(obj, "interpolation").ok_or_else(|| {
                        lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "scalar key.interpolation is invalid",
                        )
                    })?;
                    let interpolation = parse_interp(interp, 0, path, lang)?;
                    if !time.is_finite()
                        || !v.is_finite()
                        || v > f64::from(f32::MAX)
                        || v < f64::from(f32::MIN)
                    {
                        return Err(lang::msg_anim_load_failed(
                            lang,
                            &path.display().to_string(),
                            "scalar key value is invalid",
                        ));
                    }
                    keys.push(EditableScalarKey {
                        time,
                        value: v as f32,
                        interpolation,
                    });
                }
                tracks.push(EditableTrack::Scalar {
                    target: target as u16,
                    keys,
                });
            }
            "EventMarker" => {
                let time = ogon_f64_attr(node, "time").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "EventMarker.time is invalid",
                    )
                })?;
                let event_id = ogon_i64_attr(node, "event_id").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "EventMarker.event_id is invalid",
                    )
                })?;
                let name = ogon_string_attr(node, "name").ok_or_else(|| {
                    lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "EventMarker.name is invalid",
                    )
                })?;
                if !time.is_finite() || event_id < 0 || event_id > i64::from(u32::MAX) {
                    return Err(lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "EventMarker is invalid",
                    ));
                }
                if name.is_empty() || name.len() > MAX_EVENT_NAME_LEN {
                    return Err(lang::msg_anim_load_failed(
                        lang,
                        &path.display().to_string(),
                        "EventMarker.name is invalid",
                    ));
                }
                events.push(EditableEvent {
                    time,
                    id: event_id as u32,
                    name: sanitize_token(name),
                });
            }
            other => {
                return Err(lang::msg_anim_load_failed(
                    lang,
                    &path.display().to_string(),
                    &format!("unknown animation node type '{other}'"),
                ));
            }
        }
    }

    if !saw_clip {
        return Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "missing AnimationClip node",
        ));
    }
    if !duration_s.is_finite() || duration_s <= 0.0 || duration_s > 3600.0 {
        return Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "invalid duration",
        ));
    }
    if !speed.is_finite() || speed <= 0.0 || speed > 100.0 {
        return Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "invalid speed",
        ));
    }
    if !playhead_s.is_finite() || playhead_s < 0.0 || playhead_s > duration_s {
        return Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "invalid playhead",
        ));
    }
    if tracks.len() > MAX_TRACKS_UI {
        return Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "too many tracks",
        ));
    }
    if events.len() > MAX_EVENTS_UI {
        return Err(lang::msg_anim_load_failed(
            lang,
            &path.display().to_string(),
            "too many events",
        ));
    }

    let mut state = AnimationWorkspaceState::new(&PathBuf::from("."));
    state.clip_name = clip_name;
    state.duration_s = duration_s;
    state.loop_mode = loop_mode;
    state.speed = speed;
    state.playhead_s = playhead_s;
    state.tracks = tracks;
    state.events = events;
    state.selected_track = 0;
    state.selected_key = 0;
    state.selected_event = 0;
    state.playing = false;
    state.dirty = false;
    state.last_error = None;
    state.last_status = lang.s().anim_status_ready.to_string();
    // Final validation by real engine clip builder.
    state
        .build_clip()
        .map_err(|e| lang::msg_anim_load_failed(lang, &path.display().to_string(), &e))?;
    state.clamp_selection();
    state.last_status = lang.s().anim_status_ready.to_string();
    Ok(state)
}
pub fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let parent = path
        .parent()
        .ok_or_else(|| format!("invalid animation path: '{}'", path.display()))?;
    fs::create_dir_all(parent)
        .map_err(|e| format!("failed to create dir '{}': {e}", parent.display()))?;
    let counter = ANIM_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temp = temp_sibling_path(path, counter)?;
    fs::write(&temp, text)
        .map_err(|e| format!("failed to write temp '{}': {e}", temp.display()))?;
    if let Err(err) = fs::rename(&temp, path) {
        let _ = fs::remove_file(&temp);
        return Err(format!(
            "failed to atomically replace animation file '{}': {err}",
            path.display()
        ));
    }
    Ok(())
}

fn next_free_motor_joint(tracks: &[EditableTrack]) -> u16 {
    let mut used = std::collections::BTreeSet::new();
    for track in tracks {
        if let EditableTrack::Motor { joint, .. } = track {
            used.insert(*joint);
        }
    }
    let mut candidate: u16 = 0;
    while used.contains(&candidate) {
        candidate = candidate.saturating_add(1);
        if candidate == u16::MAX {
            return 0;
        }
    }
    candidate
}

fn next_free_scalar_target(tracks: &[EditableTrack]) -> u16 {
    let mut used = std::collections::BTreeSet::new();
    for track in tracks {
        if let EditableTrack::Scalar { target, .. } = track {
            used.insert(*target);
        }
    }
    let mut candidate: u16 = 0;
    while used.contains(&candidate) {
        candidate = candidate.saturating_add(1);
        if candidate == u16::MAX {
            return 0;
        }
    }
    candidate
}

fn next_event_id(events: &[EditableEvent]) -> u32 {
    let mut max_id: u32 = 0;
    for event in events {
        if event.id >= max_id {
            max_id = event.id.saturating_add(1);
        }
    }
    if max_id == 0 {
        1
    } else {
        max_id
    }
}

fn pick_nearest_index(sample_times: &[f64], time_s: f64, tolerance_s: f64) -> Option<usize> {
    if !time_s.is_finite() || !tolerance_s.is_finite() || tolerance_s < 0.0 {
        return None;
    }
    let mut best: Option<(usize, f64)> = None;
    for (index, t) in sample_times.iter().copied().enumerate() {
        if !t.is_finite() {
            continue;
        }
        let d = (t - time_s).abs();
        if d > tolerance_s {
            continue;
        }
        match best {
            None => best = Some((index, d)),
            Some((best_index, best_d)) => {
                if d < best_d || ((d - best_d).abs() <= 1e-12 && index < best_index) {
                    best = Some((index, d));
                } else {
                    let _ = best_index;
                }
            }
        }
    }
    best.map(|(index, _)| index)
}

fn next_motor_interp(current: Interpolation) -> Interpolation {
    match current {
        Interpolation::Slerp => Interpolation::Nlerp,
        Interpolation::Nlerp => Interpolation::Step,
        // Linear is not a native motor mode; cycle into a valid Step/Slerp target.
        Interpolation::Step | Interpolation::Linear => Interpolation::Slerp,
    }
}

fn next_scalar_interp(current: Interpolation) -> Interpolation {
    match current {
        Interpolation::Linear => Interpolation::Step,
        // Motor-only modes map to linear for scalar tracks.
        Interpolation::Step | Interpolation::Slerp | Interpolation::Nlerp => Interpolation::Linear,
    }
}

fn sample_motor_source(keys: &[EditableMotorKey], time: f64) -> ([f64; 3], f64, Interpolation) {
    if keys.is_empty() {
        return ([0.0, 0.0, 0.0], 0.0, Interpolation::Slerp);
    }
    if let Some(key) = keys.iter().find(|k| (k.time - time).abs() < 1e-6) {
        return (key.translation, key.angle_deg, key.interpolation);
    }
    let mut prev = &keys[0];
    for key in keys {
        if key.time <= time {
            prev = key;
        } else {
            break;
        }
    }
    (prev.translation, prev.angle_deg, prev.interpolation)
}

fn sample_scalar_source(keys: &[EditableScalarKey], time: f64) -> (f32, Interpolation) {
    if keys.is_empty() {
        return (0.0, Interpolation::Linear);
    }
    if let Some(key) = keys.iter().find(|k| (k.time - time).abs() < 1e-6) {
        return (key.value, key.interpolation);
    }
    let mut prev = &keys[0];
    for key in keys {
        if key.time <= time {
            prev = key;
        } else {
            break;
        }
    }
    (prev.value, prev.interpolation)
}

fn nearest_motor_key(keys: &[MotorKey], time: f64) -> Option<&MotorKey> {
    if keys.is_empty() {
        return None;
    }
    let mut best = &keys[0];
    let mut best_d = (best.time - time).abs();
    for key in keys {
        let d = (key.time - time).abs();
        if d < best_d {
            best = key;
            best_d = d;
        }
    }
    Some(best)
}

fn sample_scalar_value(keys: &[ScalarKey], time: f64) -> f32 {
    if keys.is_empty() {
        return 0.0;
    }
    if keys.len() == 1 {
        return keys[0].value;
    }
    if time <= keys[0].time {
        return keys[0].value;
    }
    let last_index = keys.len() - 1;
    if time >= keys[last_index].time {
        return keys[last_index].value;
    }
    let mut left = 0usize;
    for (idx, key) in keys.iter().enumerate() {
        if key.time <= time {
            left = idx;
        } else {
            break;
        }
    }
    let right = (left + 1).min(last_index);
    let a = &keys[left];
    let b = &keys[right];
    match a.interpolation {
        Interpolation::Step => a.value,
        Interpolation::Linear | Interpolation::Slerp | Interpolation::Nlerp => {
            let dt = b.time - a.time;
            if dt.abs() <= f64::EPSILON {
                a.value
            } else {
                let t = ((time - a.time) / dt).clamp(0.0, 1.0) as f32;
                a.value + (b.value - a.value) * t
            }
        }
    }
}

/// Layout info for timeline rendering/hit-testing in logical pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TimelineLayout {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub duration_s: f64,
}

impl TimelineLayout {
    #[must_use]
    pub fn time_to_x(self, time_s: f64) -> f32 {
        if self.width <= 0.0 || !self.duration_s.is_finite() || self.duration_s <= 0.0 {
            return self.x;
        }
        let t = if time_s.is_finite() { time_s } else { 0.0 };
        let norm = (t / self.duration_s).clamp(0.0, 1.0) as f32;
        self.x + norm * self.width
    }

    /// Convert an x coordinate to timeline time (seconds), clamped to [0, duration].
    /// Hit-test a point against the timeline rectangle.
    #[cfg(test)]
    #[must_use]
    pub fn contains(self, px: f32, py: f32) -> bool {
        px >= self.x && px <= self.x + self.width && py >= self.y && py <= self.y + self.height
    }

    #[must_use]
    pub fn x_to_time(self, x: f32) -> f64 {
        if self.width <= 0.0 || !self.duration_s.is_finite() || self.duration_s <= 0.0 {
            return 0.0;
        }
        let norm = f64::from(((x - self.x) / self.width).clamp(0.0, 1.0));
        norm * self.duration_s
    }
}

#[must_use]
pub fn timeline_layout(x: f32, y: f32, width: f32, height: f32, duration_s: f64) -> TimelineLayout {
    TimelineLayout {
        x,
        y,
        width: width.max(1.0),
        height: height.max(1.0),
        duration_s: if duration_s.is_finite() && duration_s > 0.0 {
            duration_s
        } else {
            1.0
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_dir(name: &str) -> PathBuf {
        let mut dir = std::env::temp_dir();
        dir.push(format!(
            "threetone_anim_ui_{name}_{}_{}",
            std::process::id(),
            ANIM_SAVE_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        dir
    }

    #[test]
    fn default_state_has_clip_track_key_event() {
        let dir = temp_dir("default");
        let state = AnimationWorkspaceState::new(&dir);
        assert_eq!(state.clip_name, "clip_main");
        assert!((state.duration_s - 1.0).abs() < 1e-9);
        assert_eq!(state.loop_mode, LoopMode::Loop);
        assert_eq!(state.tracks.len(), 1);
        assert_eq!(state.tracks[0].key_count(), 2);
        assert_eq!(state.events.len(), 1);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn add_remove_key_and_event_and_scrub_play() {
        let dir = temp_dir("edit");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.scrub_to(0.5);
        state.add_key_at_playhead(Lang::Ru);
        assert_eq!(state.tracks[0].key_count(), 3);
        state.add_event_at_playhead(Lang::Ru);
        assert_eq!(state.events.len(), 2);
        state.toggle_play();
        assert!(state.playing);
        state.advance(0.25);
        assert!(state.playhead_s > 0.5);
        state.stop();
        assert!(!state.playing);
        assert_eq!(state.playhead_s, 0.0);
        state.remove_selected_event(Lang::Ru);
        assert_eq!(state.events.len(), 1);
        state.selected_key = 1;
        state.remove_selected_key(Lang::Ru);
        assert_eq!(state.tracks[0].key_count(), 2);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn duplicate_key_time_is_rejected() {
        let dir = temp_dir("dup");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.scrub_to(0.0);
        state.add_key_at_playhead(Lang::Ru);
        assert!(state.last_error.is_some());
        assert_eq!(state.tracks[0].key_count(), 2);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn build_clip_samples_and_preview_stats() {
        let dir = temp_dir("preview");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.scrub_to(0.5);
        let stats = state.preview_stats();
        assert!(stats.error.is_none(), "preview error: {:?}", stats.error);
        assert_eq!(stats.track_count, 1);
        assert_eq!(stats.key_count, 2);
        assert_eq!(stats.event_count, 1);
        let clip = state.build_clip().expect("clip");
        let mut player = AnimationPlayer::new(&clip);
        player.play();
        player.advance(0.25).expect("advance");
        assert!(player.time() > 0.0);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn save_load_roundtrip_and_json_rejected() {
        let dir = temp_dir("save");
        fs::create_dir_all(dir.join("scenes")).expect("mkdir");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.clip_name = "walk".to_string();
        state.duration_s = 1.25;
        state.scrub_to(0.5);
        state.add_key_at_playhead(Lang::Ru);
        state.add_event_at_playhead(Lang::En);
        state.save_to_project(&dir, Lang::Ru).expect("save");
        let path = animation_path(&dir);
        let text = fs::read_to_string(&path).expect("read");
        assert!(text.contains("#!ogon"));
        assert!(text.contains("3tone.animation.clip"));
        assert!(text.contains("@AnimationClip"));
        assert!(text.contains("@MotorTrack"));
        assert!(!text.trim_start().starts_with('{'));

        let mut loaded = AnimationWorkspaceState::new(&dir);
        let ok = loaded.load_from_project(&dir, Lang::Ru).expect("load");
        assert!(ok);
        assert_eq!(loaded.clip_name, "walk");
        assert!((loaded.duration_s - 1.25).abs() < 1e-9);
        assert_eq!(loaded.tracks.len(), state.tracks.len());
        assert_eq!(loaded.events.len(), state.events.len());

        let bad = dir.join("scenes").join("bad.clip.ogon");
        fs::write(&bad, "{\n  \"oops\": true\n}\n").expect("write");
        let err = parse_animation_text(&fs::read_to_string(&bad).expect("read"), &bad, Lang::Ru)
            .unwrap_err();
        let low = err.to_lowercase();
        assert!(low.contains("json") || err.contains("OGON") || err.contains("???????"));

        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn serialize_animation_ogon_is_canonical() {
        let dir = temp_dir("canon");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.clip_name = "canon".to_string();
        state.add_event_at_playhead(Lang::En);
        let a = serialize_animation_text(&state).expect("serialize a");
        let b = serialize_animation_text(&state).expect("serialize b");
        assert_eq!(a, b);
        assert!(a.contains("#!format \"3tone.animation.clip\""));
        assert!(a.contains("#!schema \"1\""));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn parse_animation_rejects_bad_data_and_limits() {
        let dir = temp_dir("bad");
        let path = dir.join("scenes").join("bad.clip.ogon");

        // Build a valid doc then corrupt it (keeps syntax valid).
        let state = AnimationWorkspaceState::new(&dir);
        let mut doc = make_anim_doc(&state).expect("make doc");
        // Add a motor track with invalid joint (out of u16 range).
        let bad_track = threetone::ogon::OgonNode::new("MotorTrack", "motor_bad")
            .with_attribute("joint", threetone::ogon::OgonValue::Int(70_000))
            .with_attribute("keys", threetone::ogon::OgonValue::Array(vec![]));
        doc.graph.nodes.push(bad_track);
        let bad = doc.to_ogon().expect("serialize bad");
        let err = parse_animation_text(&bad, &path, Lang::En).unwrap_err();
        let low = err.to_lowercase();
        assert!(
            low.contains("joint") || low.contains("range") || low.contains("invalid"),
            "unexpected err: {err}"
        );

        let mut doc2 = make_anim_doc(&state).expect("make doc2");
        doc2.metadata
            .custom
            .insert("schema".to_string(), "2".to_string());
        let bad_schema = doc2.to_ogon().expect("serialize bad schema");
        let err = parse_animation_text(&bad_schema, &path, Lang::En).unwrap_err();
        let low = err.to_lowercase();
        assert!(
            low.contains("schema") || low.contains("unsupported") || low.contains("version"),
            "unexpected err: {err}"
        );

        let mut doc3 = make_anim_doc(&state).expect("make doc3");
        doc3.graph.nodes.retain(|n| n.type_name != "AnimationClip");
        let missing_clip = doc3.to_ogon().expect("serialize missing clip");
        let err = parse_animation_text(&missing_clip, &path, Lang::En).unwrap_err();
        let low = err.to_lowercase();
        assert!(
            low.contains("animationclip") || low.contains("missing"),
            "unexpected err: {err}"
        );
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn invalid_remove_does_not_mutate_state() {
        let dir = temp_dir("invalid");
        let mut state = AnimationWorkspaceState::new(&dir);
        // remove selected key when none selected in a fresh extra case: make one key track and remove until last
        let before = state.clone();
        state.selected_key = 99;
        state.remove_selected_key(Lang::Ru);
        assert!(state.last_error.is_some());
        assert_eq!(state.clip_name, before.clip_name);
        assert_eq!(state.duration_s, before.duration_s);
        assert_eq!(state.tracks.len(), before.tracks.len());
        assert_eq!(state.events.len(), before.events.len());
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn timeline_layout_maps_time_and_hit_tests() {
        let layout = timeline_layout(10.0, 20.0, 200.0, 40.0, 2.0);
        assert!((layout.time_to_x(0.0) - 10.0).abs() < 0.001);
        assert!((layout.time_to_x(1.0) - 110.0).abs() < 0.001);
        assert!((layout.time_to_x(2.0) - 210.0).abs() < 0.001);
        assert!((layout.x_to_time(110.0) - 1.0).abs() < 0.001);
        assert!(layout.contains(15.0, 25.0));
        assert!(!layout.contains(5.0, 25.0));
        // clamp
        assert!((layout.x_to_time(-100.0) - 0.0).abs() < 1e-9);
        assert!((layout.x_to_time(999.0) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn pick_key_nearest_is_deterministic_with_tie_break() {
        let dir = temp_dir("pick_key");
        let mut state = AnimationWorkspaceState::new(&dir);
        // default motor track has keys at 0.0 and 1.0
        assert_eq!(state.pick_key_nearest(0, 0.02, 0.05), Some(0));
        assert_eq!(state.pick_key_nearest(0, 0.98, 0.05), Some(1));
        assert_eq!(state.pick_key_nearest(0, 0.5, 0.1), None);
        // tie: two keys equidistant -> smaller index
        state.tracks.push(EditableTrack::Motor {
            joint: 1,
            keys: vec![
                EditableMotorKey {
                    time: 0.2,
                    translation: [0.0; 3],
                    angle_deg: 0.0,
                    interpolation: Interpolation::Slerp,
                },
                EditableMotorKey {
                    time: 0.4,
                    translation: [0.0; 3],
                    angle_deg: 0.0,
                    interpolation: Interpolation::Slerp,
                },
            ],
        });
        // distance to 0.3 is 0.1 for both -> pick index 0
        assert_eq!(state.pick_key_nearest(1, 0.3, 0.1 + 1e-9), Some(0));
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn select_key_and_event_by_time_scrubs_and_selects() {
        let dir = temp_dir("select_time");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.events.clear();
        state.selected_event = 0;
        state.add_event_at_playhead(Lang::En); // at 0.0
        state.scrub_to(0.8);
        state.add_event_at_playhead(Lang::En);
        assert_eq!(state.events.len(), 2);
        assert!(state.select_event_by_time(0.79, 0.05));
        assert_eq!(state.selected_event, 1);
        assert!((state.playhead_s - 0.8).abs() < 1e-9);
        assert!(state.select_key_by_time(0, 0.01, 0.05));
        assert_eq!(state.selected_key, 0);
        assert!((state.playhead_s - 0.0).abs() < 1e-9);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn duplicate_selected_key_to_playhead_and_reject_duplicate() {
        let dir = temp_dir("dup_playhead");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.select_key(0);
        state.scrub_to(0.5);
        let before = state.clone();
        state.duplicate_selected_key_to_playhead(Lang::En);
        assert!(state.last_error.is_none(), "err: {:?}", state.last_error);
        assert_eq!(state.tracks[0].key_count(), 3);
        assert!(state.dirty);
        // selected should be the new key at 0.5
        let t = state.selected_key_time().unwrap_or(-1.0);
        assert!((t - 0.5).abs() < 1e-9);
        // duplicate at same time must fail and not mutate
        let snapshot = state.clone();
        state.duplicate_selected_key_to_playhead(Lang::En);
        assert!(state.last_error.is_some());
        assert_eq!(state.tracks[0].key_count(), snapshot.tracks[0].key_count());
        assert_eq!(state.selected_key, snapshot.selected_key);
        // no partial mutation: track keys identical
        match (&state.tracks[0], &snapshot.tracks[0]) {
            (EditableTrack::Motor { keys: a, .. }, EditableTrack::Motor { keys: b, .. }) => {
                assert_eq!(a.len(), b.len());
                for (ka, kb) in a.iter().zip(b.iter()) {
                    assert!((ka.time - kb.time).abs() < 1e-12);
                }
            }
            _ => panic!("expected motor track"),
        }
        let _ = before;
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn cycle_interp_and_nudge_value_time_work_and_validate() {
        let dir = temp_dir("interp_nudge");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.select_key(0);
        let before_interp = match &state.tracks[0] {
            EditableTrack::Motor { keys, .. } => keys[0].interpolation,
            _ => panic!("motor"),
        };
        state.cycle_selected_key_interpolation(Lang::En);
        let after_interp = match &state.tracks[0] {
            EditableTrack::Motor { keys, .. } => keys[0].interpolation,
            _ => panic!("motor"),
        };
        assert_ne!(format!("{before_interp:?}"), format!("{after_interp:?}"));
        assert!(state.dirty);

        // nudge time
        state.select_key(1); // key at 1.0
        let before = state.clone();
        state.nudge_selected_key_time(-0.25, Lang::En);
        let t = state.selected_key_time().unwrap_or(-1.0);
        assert!((t - 0.75).abs() < 1e-9);
        // collision: move toward 0.0 key
        let snap = state.clone();
        state.nudge_selected_key_time(-0.75, Lang::En); // would collide with 0.0
        assert!(state.last_error.is_some());
        assert_eq!(snap.selected_key_time(), state.selected_key_time());
        match (&state.tracks[0], &snap.tracks[0]) {
            (EditableTrack::Motor { keys: a, .. }, EditableTrack::Motor { keys: b, .. }) => {
                assert_eq!(a.len(), b.len());
                for (ka, kb) in a.iter().zip(b.iter()) {
                    assert!((ka.time - kb.time).abs() < 1e-12);
                    assert!((ka.angle_deg - kb.angle_deg).abs() < 1e-12);
                }
            }
            _ => panic!("motor"),
        }

        // value nudge
        state.select_key(0);
        state.nudge_selected_key_value(10.0, Lang::En);
        match &state.tracks[0] {
            EditableTrack::Motor { keys, .. } => assert!((keys[0].angle_deg - 10.0).abs() < 1e-9),
            _ => panic!("motor"),
        }
        // invalid delta (NaN) must not mutate
        let snap2 = state.clone();
        state.nudge_selected_key_value(f64::NAN, Lang::En);
        assert!(state.last_error.is_some());
        match (&state.tracks[0], &snap2.tracks[0]) {
            (EditableTrack::Motor { keys: a, .. }, EditableTrack::Motor { keys: b, .. }) => {
                assert!((a[0].angle_deg - b[0].angle_deg).abs() < 1e-12);
            }
            _ => panic!("motor"),
        }
        let _ = before;
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn navigation_prev_next_start_end_frame_is_deterministic() {
        let dir = temp_dir("nav");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.duration_s = 2.0;
        state.clamp_selection();
        state.scrub_to(0.5);
        state.jump_next_key(Lang::En);
        assert!((state.playhead_s - 1.0).abs() < 1e-9);
        assert_eq!(state.selected_key, 1);
        state.jump_next_key(Lang::En);
        assert!((state.playhead_s - 1.0).abs() < 1e-9); // stays at last
        state.jump_prev_key(Lang::En);
        assert!((state.playhead_s - 0.0).abs() < 1e-9);
        assert_eq!(state.selected_key, 0);
        state.jump_end();
        assert!((state.playhead_s - 2.0).abs() < 1e-9);
        state.jump_start();
        assert!((state.playhead_s - 0.0).abs() < 1e-9);
        state.step_frame(1);
        assert!((state.playhead_s - (1.0 / 30.0)).abs() < 1e-9);
        state.step_frame(-2);
        assert!((state.playhead_s - 0.0).abs() < 1e-9); // clamped

        // events
        state.add_event_at_playhead(Lang::En); // t=0
        state.scrub_to(1.0);
        state.add_event_at_playhead(Lang::En);
        state.scrub_to(0.5);
        state.jump_next_event(Lang::En);
        assert!((state.playhead_s - 1.0).abs() < 1e-9);
        state.jump_prev_event(Lang::En);
        assert!((state.playhead_s - 0.0).abs() < 1e-9);
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn invalid_navigation_and_edits_do_not_mutate() {
        let dir = temp_dir("invalid_nav");
        let mut state = AnimationWorkspaceState::new(&dir);
        state.tracks.clear();
        let snap = state.clone();
        state.jump_next_key(Lang::En);
        assert!(state.last_error.is_some());
        assert_eq!(state.selected_track, snap.selected_track);
        assert_eq!(state.selected_key, snap.selected_key);
        assert!((state.playhead_s - snap.playhead_s).abs() < 1e-12);

        let mut s2 = AnimationWorkspaceState::new(&dir);
        s2.events.clear();
        let snap2 = s2.clone();
        s2.jump_prev_event(Lang::En);
        assert!(s2.last_error.is_some());
        assert_eq!(s2.events.len(), snap2.events.len());
        assert!((s2.playhead_s - snap2.playhead_s).abs() < 1e-12);

        let mut s3 = AnimationWorkspaceState::new(&dir);
        let snap3 = s3.clone();
        s3.nudge_selected_key_time(f64::NAN, Lang::En);
        assert!(s3.last_error.is_some());
        assert!((s3.playhead_s - snap3.playhead_s).abs() < 1e-12);
        match (&s3.tracks[0], &snap3.tracks[0]) {
            (EditableTrack::Motor { keys: a, .. }, EditableTrack::Motor { keys: b, .. }) => {
                assert_eq!(a.len(), b.len());
            }
            _ => panic!("motor"),
        }
        let _ = fs::remove_dir_all(dir);
    }
}
