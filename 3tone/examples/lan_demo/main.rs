//! DEMO-004 LAN showcase: «Двор у Прохода» — Knights & Kittens.
//!
//! A stylised two-player co-op scene built on the NET-001 host-authoritative LAN
//! session: a procedurally built courtyard with ancient Passage, Lior crystal corner,
//! mirror pool, heavy lever/gate, cat flap, boost balcony, fire/ember/dust/firefly
//! particles and a live GA Vision overlay (CGA scene queries, ray hits/normals, motor
//! axes, interaction zones and the Kitten's expanding resonance pulse).
//!
//! Run one host and one guest on the same LAN (or loopback):
//!
//! ```text
//! cargo run --example lan_demo -- host
//! cargo run --example lan_demo -- guest                 # LAN broadcast auto-discovery
//! cargo run --example lan_demo -- guest 192.168.1.50    # direct IP (port 34567)
//! cargo run --example lan_demo -- guest 192.168.1.50 --port 34567
//! ```
//!
//! Controls: `WASD` / arrows move relative to the camera, mouse looks around (relative
//! cursor capture), `Space`
//! jumps, `E` / `R` interacts (Knight) or fires the Kitten's resonance pulse, `F1`/`F2`
//! toggle GA Vision, `F3` toggles the Knight's first/third person camera, `Esc` exits.
//! `THREETONE_LAN_DEMO_MAX_FRAMES=<n>` bounds the render loop for smoke runs.

#![warn(clippy::all, clippy::pedantic)]
// Example-only allow list (matches `examples/iso_rpg/main.rs`): numeric casts used by
// procedural geometry/textures and long frame/UI routines.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::similar_names,
    clippy::many_single_char_names
)]

mod characters;
mod fx;
mod ga_vision;
mod gfx;
mod hud;
mod location;
mod render_scene;
mod textures;

use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::str::FromStr;
use std::time::Instant;

use threetone::cga::CgaRay;
use threetone::ga::Motor;
use threetone::game::GameApplication;
use threetone::input::InputSnapshot;
use threetone::native::NativeHost;
use threetone::net::{
    DisconnectReason, ErrorCode, GroundQuery, GuestConfig, GuestSession, GuestStatus, HostConfig,
    HostSession, HostStatus, MoveInput, NetEvent, PlayerState, DEFAULT_PORT, MAX_FRAME_DELTA,
    TICK_SECONDS,
};
use threetone::net_sim::{ClientPredictor, PredictionConfig};
use threetone::platform::{platform, Platform};
use threetone::platform_net::{udp_supported, SocketOptions, UdpSocket};
use threetone::render::{Camera, CommandBuffer, Renderer};
use threetone::third_person_camera::{
    CameraInput, CameraPreset, CameraState, CameraStyle, CharacterCamera,
};
use threetone::ui_core::UiDrawList;

static DEMO_TERRAIN: std::sync::OnceLock<threetone::environment_kit::KitTerrain> =
    std::sync::OnceLock::new();

fn demo_ground_query(x: f32, z: f32, radius: f32) -> (f32, bool) {
    match DEMO_TERRAIN.get() {
        Some(terrain) => {
            let terrain_h = terrain
                .max_height_in_radius(x, z, radius)
                .or_else(|| terrain.height_at(x, z))
                .unwrap_or(0.0);
            // The central 12x12 m ArtbookPaving plaza sits at y=0 over the flattened
            // terrain basin; outside it the player walks on the KitTerrain heightfield
            // (including carved paths and terraced slopes).
            let paved =
                x.abs() <= location::PLAZA_HALF_EXTENT && z.abs() <= location::PLAZA_HALF_EXTENT;
            let h = if paved { terrain_h.max(0.0) } else { terrain_h };
            // walkable_at uses slope internally (KitTerrain slope/normal).
            let walkable = paved || terrain.walkable_at(x, z, 45.0);
            (h, walkable)
        }
        None => (0.0, true),
    }
}

use characters::{CharacterMotion, CharacterMotionTracker};
use fx::{ParticleField, PARTICLE_CAPACITY};
use ga_vision::{draw_ga_vision, GaVisionInput, OverlayStats};
use hud::{
    panel, rgba, screen_cross, TextSystem, COLOR_DIM, COLOR_GOLD, COLOR_HINT, COLOR_PINK,
    COLOR_TEAL, COLOR_TEXT, COLOR_TITLE, PANEL_BG, PANEL_BORDER, SLOT_CAMERA, SLOT_CONTROLS,
    SLOT_GA_HEADER, SLOT_HINT, SLOT_LABEL_BALCONY, SLOT_LABEL_BELL, SLOT_LABEL_BOUNDARY,
    SLOT_LABEL_CRYSTALS, SLOT_LABEL_FLAP, SLOT_LABEL_GATE, SLOT_LABEL_LEVER, SLOT_LABEL_PORTAL,
    SLOT_LABEL_RUNE_0, SLOT_LABEL_RUNE_1, SLOT_LABEL_RUNE_2, SLOT_NET, SLOT_RIGHT_BASE, SLOT_STATS,
    SLOT_STATUS, SLOT_TITLE, VIEWPORT_ASPECT, WINDOW_HEIGHT, WINDOW_WIDTH,
};
use location::{
    cursor_ray, GameplayScene, HitInfo, TargetKind, WorldEvent, WorldState, PULSE_Y_OFFSET,
    RUNE_LABELS,
};
use render_scene::SceneResources;

const WINDOW_TITLE: &str = "3TONE • Двор у Прохода — LAN-витрина";
const CAMERA_NEAR: f32 = 0.10;
const CAMERA_FAR: f32 = 240.0;
const MOUSE_SENSITIVITY_X: f32 = 0.0028;
const MOUSE_SENSITIVITY_Y: f32 = 0.0024;
const CONSOLE_INTERVAL_MS: u64 = 1_000;
const HUD_REFRESH_MS: u64 = 250;

const KEY_ESCAPE: i32 = 256;
const KEY_SPACE: i32 = 32;
const KEY_W: i32 = 87;
const KEY_A: i32 = 65;
const KEY_S: i32 = 83;
const KEY_D: i32 = 68;
const KEY_E: i32 = 69;
const KEY_R: i32 = 82;
const KEY_RIGHT: i32 = 262;
const KEY_LEFT: i32 = 263;
const KEY_DOWN: i32 = 264;
const KEY_UP: i32 = 265;
const KEY_F1: i32 = 290;
const KEY_F2: i32 = 291;
const KEY_F3: i32 = 292;
const KEY_LEFT_CONTROL: i32 = 341;
const KEY_RIGHT_CONTROL: i32 = 345;

const CONTROLS_HINT: &str = "WASD/стрелки — ход (от камеры) • Мышь — обзор (захват) • Пробел — прыжок • Ctrl — присед • E/R — действие/резонанс • F1/F2 — GA Vision • F3 — вид Рыцаря • F11 — полный экран • Esc — выход";

// ---------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Host {
        port: u16,
    },
    Guest {
        host: Option<SocketAddrV4>,
        port: u16,
    },
}

fn usage() -> String {
    format!(
        "Использование:\n  lan_demo host [--port N]\n  lan_demo guest [IP|IP:PORT] [--port N]\n\n\
         Локация «Двор у Прохода»: Рыцарь (хост) и Котёнок (гость).\n\
         Управление: WASD/стрелки — движение от камеры, мышь — обзор (захват курсора),\n\
         Пробел — прыжок, E/R — действие/резонанс, F1/F2 — GA Vision, F3 — вид Рыцаря, Esc — выход.\n\
         Без IP гость ищет хост в локальной сети широковещательным запросом.\n\
         Порт по умолчанию: {DEFAULT_PORT} (или переменная THREETONE_NET_PORT)."
    )
}

fn parse_port(text: &str) -> Result<u16, String> {
    let port = text
        .parse::<u16>()
        .map_err(|_| format!("некорректный порт «{text}»: ожидается число 1..=65535"))?;
    if port == 0 {
        return Err("порт не может быть 0".into());
    }
    Ok(port)
}

fn parse_mode<I: IntoIterator<Item = String>>(args: I) -> Result<Mode, String> {
    let default_port = match std::env::var("THREETONE_NET_PORT") {
        Ok(value) if !value.trim().is_empty() => {
            parse_port(value.trim()).map_err(|error| format!("THREETONE_NET_PORT: {error}"))?
        }
        _ => DEFAULT_PORT,
    };
    let mut role: Option<&'static str> = None;
    let mut port = default_port;
    let mut port_explicit = false;
    let mut target: Option<String> = None;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            return Err(usage());
        } else if arg == "--port" {
            let value = args
                .next()
                .ok_or_else(|| "после --port требуется номер порта".to_string())?;
            port = parse_port(&value)?;
            port_explicit = true;
        } else if let Some(value) = arg.strip_prefix("--port=") {
            port = parse_port(value)?;
            port_explicit = true;
        } else if arg.starts_with('-') {
            return Err(format!("неизвестный параметр «{arg}»\n\n{}", usage()));
        } else if role.is_none() {
            match arg.as_str() {
                "host" => role = Some("host"),
                "guest" => role = Some("guest"),
                _ => {
                    return Err(format!(
                        "неизвестный режим «{arg}»: ожидается host или guest\n\n{}",
                        usage()
                    ));
                }
            }
        } else if role == Some("guest") && target.is_none() {
            target = Some(arg);
        } else {
            return Err(format!("лишний аргумент «{arg}»\n\n{}", usage()));
        }
    }
    match role {
        Some("host") => {
            if target.is_some() {
                return Err(format!("режим host не принимает адрес\n\n{}", usage()));
            }
            Ok(Mode::Host { port })
        }
        Some("guest") => {
            let host = match target {
                None => None,
                Some(text) => {
                    if let Ok(ip) = Ipv4Addr::from_str(&text) {
                        if ip.is_unspecified() {
                            return Err("адрес хоста не может быть 0.0.0.0".into());
                        }
                        Some(SocketAddrV4::new(ip, port))
                    } else if let Ok(address) = SocketAddrV4::from_str(&text) {
                        if *address.ip() == Ipv4Addr::UNSPECIFIED || address.port() == 0 {
                            return Err("адрес хоста должен быть вида IP:PORT".into());
                        }
                        let effective_port = if port_explicit { port } else { address.port() };
                        Some(SocketAddrV4::new(*address.ip(), effective_port))
                    } else {
                        return Err(format!(
                            "некорректный адрес хоста «{text}»: ожидается IPv4 или IPv4:порт"
                        ));
                    }
                }
            };
            Ok(Mode::Guest { host, port })
        }
        _ => Err(format!("не указан режим (host или guest)\n\n{}", usage())),
    }
}

// ---------------------------------------------------------------------------
// Session helpers
// ---------------------------------------------------------------------------

enum Role {
    Host(HostSession<UdpSocket>),
    Guest(GuestSession<UdpSocket>),
}

fn reason_ru(reason: DisconnectReason) -> &'static str {
    match reason {
        DisconnectReason::Normal => "обычное завершение",
        DisconnectReason::Timeout => "таймаут: пакеты не поступали",
        DisconnectReason::Kicked => "исключён хостом",
        DisconnectReason::VersionMismatch => "несовместимая версия протокола",
        DisconnectReason::SessionFull => "сессия заполнена",
        DisconnectReason::ProtocolError => "ошибка протокола",
        DisconnectReason::Shutdown => "хост завершил работу",
    }
}

fn error_code_ru(code: ErrorCode) -> &'static str {
    match code {
        ErrorCode::SessionFull => "сессия заполнена",
        ErrorCode::VersionMismatch => "несовместимая версия протокола",
        ErrorCode::BadToken => "неверный токен сессии",
        ErrorCode::Unsupported => "не поддерживается",
        ErrorCode::Timeout => "таймаут",
        ErrorCode::Protocol => "ошибка протокола",
        ErrorCode::InvalidPacket => "некорректный пакет",
    }
}

fn spawn_state(slot: u8) -> PlayerState {
    PlayerState {
        slot,
        position: if slot == 0 {
            [-1.5, 0.0, 0.0]
        } else {
            [1.5, 0.0, 0.0]
        },
        velocity_y: 0.0,
        yaw: 0.0,
        grounded: true,
    }
}

/// Camera-relative movement with local modifiers (crouch lowers speed).
fn movement_from_snapshot_with_modifiers(
    snapshot: &InputSnapshot,
    camera_yaw: f32,
    crouch: bool,
) -> MoveInput {
    let down = |code: i32| snapshot.keys_down.contains(&code);
    let mut screen_x = 0.0_f32;
    if down(KEY_A) || down(KEY_LEFT) {
        screen_x -= 1.0;
    }
    if down(KEY_D) || down(KEY_RIGHT) {
        screen_x += 1.0;
    }
    let mut screen_z = 0.0_f32;
    if down(KEY_W) || down(KEY_UP) {
        screen_z -= 1.0;
    }
    if down(KEY_S) || down(KEY_DOWN) {
        screen_z += 1.0;
    }
    let forward = -screen_z;
    let yaw = if camera_yaw.is_finite() {
        camera_yaw
    } else {
        0.0
    };
    let (sin_y, cos_y) = yaw.sin_cos();
    // CharacterCamera forward at yaw=0 is -Z; right is +X.
    let world_x = cos_y * screen_x - sin_y * forward;
    let world_z = -sin_y * screen_x - cos_y * forward;
    let len_sq = world_x * world_x + world_z * world_z;
    let (mut world_x, mut world_z) = if len_sq > 1.0 {
        let len = len_sq.sqrt();
        (world_x / len, world_z / len)
    } else {
        (world_x, world_z)
    };
    if crouch {
        world_x *= 0.55;
        world_z *= 0.55;
    }
    let jump = down(KEY_SPACE);
    let resonance = down(KEY_E) || down(KEY_R);
    MoveInput::with_resonance(world_x, world_z, jump, resonance).unwrap_or(MoveInput::NEUTRAL)
}

fn sanitize_dt(delta_seconds: f32) -> f32 {
    if delta_seconds.is_finite() && delta_seconds > 0.0 {
        delta_seconds.min(MAX_FRAME_DELTA as f32)
    } else {
        0.0
    }
}

fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t.clamp(0.0, 1.0)
}

fn smooth_angle(a: f32, b: f32, t: f32) -> f32 {
    let mut delta = b - a;
    while delta > std::f32::consts::PI {
        delta -= std::f32::consts::TAU;
    }
    while delta < -std::f32::consts::PI {
        delta += std::f32::consts::TAU;
    }
    a + delta * t.clamp(0.0, 1.0)
}

fn smooth_player_display(display: &mut PlayerState, target: &PlayerState, dt: f32) {
    // Exponential smoothing; fast enough to feel responsive, slow enough to hide 30Hz steps.
    let t = (dt * 18.0).clamp(0.0, 1.0);
    display.position[0] = lerp_f32(display.position[0], target.position[0], t);
    display.position[2] = lerp_f32(display.position[2], target.position[2], t);
    // Vertical snaps less visibly; keep responsive for jumps/landings.
    let ty = (dt * 24.0).clamp(0.0, 1.0);
    display.position[1] = lerp_f32(display.position[1], target.position[1], ty);
    display.velocity_y = target.velocity_y;
    display.yaw = smooth_angle(display.yaw, target.yaw, t);
    display.grounded = target.grounded;
    display.slot = target.slot;
}

/// Compact renderer line for the GA panel: renderer name, GL version and shader mode.
/// The full diagnostic string (vendor, GLSL, FBO, uniform limit) is printed to the
/// console once at startup so the HUD stays readable.
fn backend_panel_line(info: &str) -> String {
    const LIMIT: usize = 60;
    let field = |key: &str| -> Option<&str> {
        info.split('|')
            .map(str::trim)
            .find_map(|part| part.strip_prefix(key))
    };
    let renderer = field("renderer=").unwrap_or("?");
    let version = field("version=").unwrap_or("?");
    let version_short = version
        .split_whitespace()
        .take(2)
        .collect::<Vec<_>>()
        .join(" ");
    let shaders_ok = field("shaders=").is_some_and(|value| value.starts_with("ok"));
    let shader_label = if shaders_ok {
        "шейдеры OK"
    } else {
        "fixed-function"
    };
    let line = format!("Графика: {renderer} • GL {version_short} • {shader_label}");
    if line.chars().count() <= LIMIT {
        line
    } else {
        let mut clipped: String = line.chars().take(LIMIT - 1).collect();
        clipped.push('…');
        clipped
    }
}

fn label_text(slot: usize) -> &'static str {
    match slot {
        SLOT_LABEL_LEVER => "РЫЧАГ",
        SLOT_LABEL_GATE => "ВОРОТА",
        SLOT_LABEL_PORTAL => "ДРЕВНИЙ ПРОХОД",
        SLOT_LABEL_BELL => "КОЛОКОЛЬЧИК",
        SLOT_LABEL_FLAP => "КОШАЧИЙ ЛАЗ",
        SLOT_LABEL_BALCONY => "УСТУП",
        SLOT_LABEL_RUNE_0 => "РУНА ЗАПАДА",
        SLOT_LABEL_RUNE_1 => "РУНА ВОСТОКА",
        SLOT_LABEL_RUNE_2 => "РУНА ЮГА",
        SLOT_LABEL_CRYSTALS => "КРИСТАЛЛЫ",
        SLOT_LABEL_BOUNDARY => "ГРАНИЦА 8 м",
        _ => "",
    }
}

fn label_color(slot: usize) -> [u8; 4] {
    match slot {
        SLOT_LABEL_LEVER | SLOT_LABEL_GATE | SLOT_LABEL_BALCONY => COLOR_GOLD,
        SLOT_LABEL_PORTAL | SLOT_LABEL_BELL | SLOT_LABEL_CRYSTALS | SLOT_LABEL_RUNE_0
        | SLOT_LABEL_RUNE_1 | SLOT_LABEL_RUNE_2 => COLOR_TEAL,
        SLOT_LABEL_FLAP => COLOR_TEXT,
        SLOT_LABEL_BOUNDARY => COLOR_PINK,
        _ => COLOR_HINT,
    }
}

fn knight_interaction_hint(
    world: &WorldState,
    hover: Option<HitInfo>,
    knight: &PlayerState,
) -> &'static str {
    if location::in_zone_xz(
        knight.position,
        location::LEVER_POS,
        location::LEVER_ZONE_RADIUS,
    ) {
        return "Рыцарь: рычаг тяжёлый — удерживай позицию, пока Котёнок отпирает засов в кошачьем лазе.";
    }
    match hover.map(|hit| hit.kind) {
        Some(TargetKind::Lever) => "Рыцарь: подойди ближе и встань к рычагу — он удерживается весом латника.",
        Some(TargetKind::CatFlap) => "Рыцарь: кошачий лаз слишком узок для латника — здесь пройдёт только Котёнок.",
        Some(TargetKind::Portal) => "Рыцарь: Древний Проход отзовётся, когда Котёнок зажжёт руны, а ворота откроются.",
        Some(TargetKind::Bell) => "Рыцарь: Колокольчик слышит только Котёнка. Его Резонанс — клавиша E у Котёнка.",
        Some(TargetKind::Balcony) => "Рыцарь: подставь плечо/щит и подбрось Котёнка — прыжок в зоне подброса у восточной стены.",
        Some(TargetKind::RuneStone(index)) => {
            let _ = index;
            if world.all_runes_lit() {
                "Рыцарь: все рунные камни горят — мостик у Прохода сложился."
            } else {
                "Рыцарь: рунный камень ждёт волну Резонанса Котёнка (E)."
            }
        }
        Some(TargetKind::Gate) => "Рыцарь: ворота поднимаются, только когда Котёнок отпер засов, а рычаг удерживается.",
        _ => "Рыцарь: E — осмотреться/взаимодействовать; подойди к рычагу у восточных ворот.",
    }
}

// ---------------------------------------------------------------------------
// Application
// ---------------------------------------------------------------------------

struct LanDemoApp {
    role: Role,
    local_slot: u8,
    port: u16,
    start: Instant,
    last_frame_instant: Instant,
    last_console_ms: u64,
    last_console_signature: String,
    last_disconnect: Option<DisconnectReason>,
    last_rejection: Option<String>,
    first_snapshot_logged: bool,
    commands: CommandBuffer,
    camera: Camera,
    camera_rig: CharacterCamera,
    camera_state: Option<CameraState>,
    knight_style: CameraStyle,
    first_camera_update: bool,
    last_cursor: Option<(f64, f64)>,
    was_focused: bool,
    resources: SceneResources,
    scene: GameplayScene,
    world: WorldState,
    particles: ParticleField,
    hud: TextSystem,
    ga_vision: bool,
    hover: Option<HitInfo>,
    hover_ray: Option<CgaRay>,
    overlay_stats: OverlayStats,
    fps_ema: f32,
    fps_display: u32,
    last_hud_refresh_ms: u64,
    hud_initialized: bool,
    cached_net: String,
    cached_stats: String,
    backend_info: Option<String>,
    particles_overflow_logged: bool,
    motion_tracker: CharacterMotionTracker,
    motion: CharacterMotion,
    crouch: bool,
    display_knight: threetone::net::PlayerState,
    display_kitten: threetone::net::PlayerState,
    guest_predictor: Option<ClientPredictor>,
    guest_predicted_kitten: Option<PlayerState>,
}

impl LanDemoApp {
    fn new(mode: Mode) -> Result<Self, String> {
        // Load scenes/assets before opening the network session: native asset
        // validation can take a noticeable time on first load, and a guest that
        // sent JoinRequest before its game loop starts would be timed out by the
        // host during the load.
        let resources = SceneResources::new()?;
        if let Some(terrain) = resources.kit().terrain.clone() {
            let _ = DEMO_TERRAIN.set(terrain);
        }
        let scene = GameplayScene::build()?;
        let mut camera = Camera::default();
        camera
            .set_perspective(
                75.0_f32.to_radians(),
                VIEWPORT_ASPECT,
                CAMERA_NEAR,
                CAMERA_FAR,
            )
            .map_err(|error| format!("камера: {error}"))?;
        let (mut role, port) = create_session(mode)?;
        let local_slot = match &role {
            Role::Host(_) => 0,
            Role::Guest(_) => 1,
        };
        let world = WorldState::new();
        let world_colliders =
            location::build_scene_colliders(resources.kit(), world.gate_open, world.latch_unlocked);
        if let Role::Host(host) = &mut role {
            host.set_world_colliders(world_colliders.clone());
            host.set_ground_query(Some(demo_ground_query as GroundQuery));
        }
        let mut guest_predictor = None;
        if local_slot == 1 {
            let mut predictor = ClientPredictor::new(PredictionConfig::default())
                .map_err(|e| format!("predictor: {e}"))?;
            predictor.set_world_colliders(world_colliders.clone());
            predictor.set_ground_query(Some(demo_ground_query as GroundQuery));
            guest_predictor = Some(predictor);
        }
        let (camera_rig, knight_style) = if local_slot == 0 {
            let mut rig = CharacterCamera::new(CameraPreset::knight())
                .map_err(|error| format!("камера Рыцаря: {error}"))?;
            rig.set_style(CameraStyle::FirstPerson)
                .map_err(|error| format!("камера Рыцаря (вид): {error}"))?;
            (rig, CameraStyle::FirstPerson)
        } else {
            let rig = CharacterCamera::new(CameraPreset::kitten())
                .map_err(|error| format!("камера Котёнка: {error}"))?;
            (rig, CameraStyle::ThirdPerson)
        };
        let now = Instant::now();
        let app = Self {
            role,
            local_slot,
            port,
            start: now,
            last_frame_instant: now,
            last_console_ms: 0,
            last_console_signature: String::new(),
            last_disconnect: None,
            last_rejection: None,
            first_snapshot_logged: false,
            commands: CommandBuffer::default(),
            camera,
            camera_rig,
            camera_state: None,
            knight_style,
            first_camera_update: true,
            last_cursor: None,
            was_focused: false,
            resources,
            scene,
            world,
            particles: ParticleField::new(PARTICLE_CAPACITY),
            hud: TextSystem::new(),
            ga_vision: false,
            hover: None,
            hover_ray: None,
            overlay_stats: OverlayStats::default(),
            fps_ema: 60.0,
            fps_display: 60,
            last_hud_refresh_ms: 0,
            hud_initialized: false,
            cached_net: String::new(),
            cached_stats: String::new(),
            backend_info: None,
            particles_overflow_logged: false,
            motion_tracker: CharacterMotionTracker::new(),
            motion: CharacterMotion::default(),
            crouch: false,
            display_knight: spawn_state(0),
            display_kitten: spawn_state(1),
            guest_predictor,
            guest_predicted_kitten: None,
        };
        app.print_initial_status();
        Ok(app)
    }

    fn print_initial_status(&self) {
        match &self.role {
            Role::Host(host) => {
                println!(
                    "3TONE «Двор у Прохода»: РЕЖИМ ХОСТ (Рыцарь) | адрес {} | имя «{}» | ожидание гостя...",
                    host.local_addr(),
                    host.config().host_name
                );
                println!(
                    "  запустите второго игрока: cargo run --example lan_demo -- guest <IP> --port {} (или guest --port {} для автопоиска)",
                    self.port, self.port
                );
            }
            Role::Guest(guest) => match guest.host_addr() {
                Some(address) => println!(
                    "3TONE «Двор у Прохода»: РЕЖИМ КЛИЕНТ (Котёнок) | имя «{}» | прямое подключение к {address}...",
                    guest.config().guest_name
                ),
                None => println!(
                    "3TONE «Двор у Прохода»: РЕЖИМ КЛИЕНТ (Котёнок) | имя «{}» | поиск хоста в LAN (порт {})...",
                    guest.config().guest_name,
                    self.port
                ),
            },
        }
    }

    fn player_views(&self) -> (PlayerState, PlayerState) {
        match &self.role {
            Role::Host(host) => {
                let players = host.players();
                (
                    players.first().copied().unwrap_or_else(|| spawn_state(0)),
                    players.get(1).copied().unwrap_or_else(|| spawn_state(1)),
                )
            }
            Role::Guest(guest) => {
                let mut knight = spawn_state(0);
                let mut kitten = spawn_state(1);
                if let Some(snapshot) = guest.latest_snapshot() {
                    for player in &snapshot.players {
                        if player.slot == 0 {
                            knight = *player;
                        } else if player.slot == 1 {
                            kitten = *player;
                        }
                    }
                }
                (knight, kitten)
            }
        }
    }

    fn rtt_text(rtt: Option<u32>) -> String {
        match rtt {
            Some(value) => format!("{value} мс"),
            None => "измеряется".into(),
        }
    }

    fn role_title(&self) -> &'static str {
        if self.local_slot == 0 {
            "роль: ХОСТ (Рыцарь)"
        } else {
            "роль: КЛИЕНТ (Котёнок)"
        }
    }

    fn status_lines(&self) -> [String; 3] {
        let (title, state) = match &self.role {
            Role::Host(host) => {
                let title = format!("3TONE • Двор у Прохода | {}", self.role_title());
                let address = host.local_addr();
                let state = match host.status() {
                    HostStatus::Listening => {
                        format!("Хост {address} | Ожидание гостя | игроков: 1")
                    }
                    HostStatus::Connected => {
                        let guest = host.guest().map_or_else(
                            || "—".into(),
                            |info| format!("{} «{}»", info.address, info.name),
                        );
                        format!(
                            "Хост {address} | Подключён гость: {guest} | игроков: 2 | RTT: {}",
                            Self::rtt_text(host.rtt_ms())
                        )
                    }
                    HostStatus::Closed => "Хост | Сессия закрыта".to_string(),
                };
                (title, state)
            }
            Role::Guest(guest) => {
                let title = format!("3TONE • Двор у Прохода | {}", self.role_title());
                let address = guest.host_addr().map_or_else(
                    || format!("LAN-порт {}", self.port),
                    |addr| addr.to_string(),
                );
                let state = match guest.status() {
                    GuestStatus::Discovering => {
                        format!("Клиент {address} | Поиск хоста (широковещательный запрос)...")
                    }
                    GuestStatus::Joining => {
                        format!("Клиент {address} | Подключение (handshake)...")
                    }
                    GuestStatus::Connected => {
                        let players = guest
                            .latest_snapshot()
                            .map_or(2, |snapshot| snapshot.players.len());
                        format!(
                            "Клиент {address} | Подключён | игроков: {players} | RTT: {}",
                            Self::rtt_text(guest.rtt_ms())
                        )
                    }
                    GuestStatus::Disconnected => {
                        let reason = self
                            .last_disconnect
                            .map_or("соединение завершено", reason_ru);
                        let rejection = self
                            .last_rejection
                            .as_ref()
                            .map_or(String::new(), |message| format!(" ({message})"));
                        format!("Клиент {address} | Отключён: {reason}{rejection}")
                    }
                };
                (title, state)
            }
        };
        [title, state, CONTROLS_HINT.to_string()]
    }

    fn camera_label(&self) -> &'static str {
        if self.local_slot == 0 {
            match self.knight_style {
                CameraStyle::FirstPerson => "Рыцарь • первое лицо",
                CameraStyle::ThirdPerson => "Рыцарь • третье лицо",
            }
        } else {
            "Котёнок • третье лицо"
        }
    }

    fn tick_text(&self) -> String {
        match &self.role {
            Role::Host(host) => format!("тик {}", host.tick()),
            Role::Guest(guest) => guest.latest_snapshot().map_or_else(
                || "тик —".into(),
                |snapshot| format!("тик {}", snapshot.tick),
            ),
        }
    }

    fn refresh_hud_cache(&mut self, now_ms: u64) {
        let lines = self.status_lines();
        self.cached_net.clone_from(&lines[1]);
        self.cached_stats = format!("FPS: {} | {}", self.fps_display, self.tick_text());
        self.last_hud_refresh_ms = now_ms;
        self.hud_initialized = true;
    }

    /// Signature of connection state only (no tick/RTT) so console logging triggers on
    /// real state changes plus the periodic interval instead of every frame.
    fn state_key(&self) -> String {
        match &self.role {
            Role::Host(host) => format!(
                "host:{:?}:{:?}",
                host.status(),
                host.guest().map(|info| info.address)
            ),
            Role::Guest(guest) => format!(
                "guest:{:?}:{:?}:{:?}",
                guest.status(),
                guest.host_addr(),
                self.last_disconnect
            ),
        }
    }

    fn console_status(&self) -> String {
        let lines = self.status_lines();
        match &self.role {
            Role::Host(host) => {
                let stats = host.stats();
                format!(
                    "LAN {} | тик: {} | пакетов: {} отпр. / {} прин. / {} отброшено | вводов обработано: {} | {}",
                    lines[1],
                    host.tick(),
                    stats.packets_sent,
                    stats.packets_received,
                    stats.packets_dropped,
                    stats.inputs_processed,
                    self.world.status_summary()
                )
            }
            Role::Guest(guest) => {
                let stats = guest.stats();
                let tick = guest
                    .latest_snapshot()
                    .map_or_else(|| "—".into(), |snapshot| snapshot.tick.to_string());
                format!(
                    "LAN {} | тик: {tick} | вводов отправлено: {} | снапшотов получено: {} (устаревших: {}) | пакетов: {} отпр. / {} прин. | {}",
                    lines[1], stats.inputs_sent, stats.snapshots_received, stats.stale_snapshots, stats.packets_sent, stats.packets_received, self.world.status_summary()
                )
            }
        }
    }

    fn handle_events(&mut self, events: Vec<NetEvent>) {
        for event in events {
            match event {
                NetEvent::HostDiscovered { address, info } => println!(
                    "LAN: найден хост {address} «{}» (игроков {}/{}) — отправляем запрос на подключение",
                    info.host_name, info.players, info.max_players
                ),
                NetEvent::Joined {
                    slot,
                    session_id,
                    host_name,
                } => println!(
                    "LAN: подключение установлено — хост «{host_name}», слот {slot}, сессия {session_id:#010X}"
                ),
                NetEvent::Rejected { code, message } => {
                    println!(
                        "LAN: подключение отклонено ({}): {message}",
                        error_code_ru(code)
                    );
                    self.last_rejection = Some(message);
                }
                NetEvent::GuestJoined { address, name } => {
                    println!("LAN: гость подключён — «{name}» ({address})");
                }
                NetEvent::GuestDisconnected { reason } => {
                    println!("LAN: гость отключён — {}", reason_ru(reason));
                }
                NetEvent::Disconnected { reason } => {
                    println!("LAN: соединение завершено — {}", reason_ru(reason));
                    self.last_disconnect = Some(reason);
                }
                NetEvent::Snapshot(snapshot) => {
                    if !self.first_snapshot_logged {
                        self.first_snapshot_logged = true;
                        println!(
                            "LAN: первый снапшот получен — тик {}, игроков: {}, последний ввод гостя: {}",
                            snapshot.tick,
                            snapshot.players.len(),
                            snapshot.last_input_seq
                        );
                    }
                }
                NetEvent::Error { code, message } => {
                    println!("LAN: ошибка сети ({}): {message}", error_code_ru(code));
                }
            }
        }
    }

    fn handle_world_events(&mut self, events: Vec<WorldEvent>) {
        for event in events {
            match event {
                WorldEvent::PulseStarted { slot } => {
                    if slot == 1 {
                        println!("Резонанс: Котёнок испустил расширяющийся CGA-импульс");
                    }
                }
                WorldEvent::PulseHitRune { index } => {
                    let label = RUNE_LABELS.get(index).copied().unwrap_or("РУНА");
                    println!(
                        "Резонанс: аналитическое пересечение сфер — задет рунный камень «{label}»"
                    );
                }
                WorldEvent::RuneLit { index } => {
                    let label = RUNE_LABELS.get(index).copied().unwrap_or("РУНА");
                    println!(
                        "Механика: «{label}» зажглась (рун {}/3)",
                        self.world.runes_count()
                    );
                }
                WorldEvent::LeverEngaged => {
                    println!("Механика: Рыцарь налёг на тяжёлый рычаг");
                }
                WorldEvent::LeverReleased => {
                    println!("Механика: Рыцарь отпустил рычаг");
                }
                WorldEvent::LatchUnlocked => {
                    println!("Механика: Котёнок отпер засов в кошачьем лазе");
                }
                WorldEvent::FlapOpened => {
                    println!("Механика: кошачий лаз открыт (Котёнок в проёме)");
                }
                WorldEvent::FlapClosed => {
                    println!("Механика: Котёнок покинул кошачий лаз");
                }
                WorldEvent::GateOpened => {
                    println!("Механика: тяжёлые ворота подняты");
                }
                WorldEvent::GateClosed => {
                    println!("Механика: тяжёлые ворота опущены");
                }
                WorldEvent::PortalActivated => {
                    println!(
                        "Механика: ДРЕВНИЙ ПРОХОД ОТКРЫТ — руны, мостик и свет синхронизированы!"
                    );
                }
                WorldEvent::PortalDeactivated => {
                    println!("Механика: Древний Проход погас (рычаг отпущен)");
                }
                WorldEvent::BoostTriggered => {
                    println!("Механика: Котёнок подброшен на уступ (плечо/щит Рыцаря)");
                }
            }
        }
    }

    fn print_final_summary(&self) {
        let mechanics = self.world.status_summary();
        match &self.role {
            Role::Host(host) => {
                let stats = host.stats();
                let (knight, kitten) = self.player_views();
                println!(
                    "3TONE-итог [ХОСТ/Рыцарь]: тик {}, снапшотов отправлено {}, пакетов {} отпр. / {} прин., вводов обработано {}; Рыцарь ({:.2}, {:.2}, {:.2}), Котёнок ({:.2}, {:.2}, {:.2}); {}",
                    host.tick(),
                    stats.snapshots_sent,
                    stats.packets_sent,
                    stats.packets_received,
                    stats.inputs_processed,
                    knight.position[0],
                    knight.position[1],
                    knight.position[2],
                    kitten.position[0],
                    kitten.position[1],
                    kitten.position[2],
                    mechanics
                );
            }
            Role::Guest(guest) => {
                let stats = guest.stats();
                let (knight, kitten) = self.player_views();
                println!(
                    "3TONE-итог [КЛИЕНТ/Котёнок]: вводов отправлено {}, снапшотов получено {} (устаревших {}), пакетов {} отпр. / {} прин., RTT {:?} мс; Рыцарь ({:.2}, {:.2}, {:.2}), Котёнок ({:.2}, {:.2}, {:.2}); {}",
                    stats.inputs_sent,
                    stats.snapshots_received,
                    stats.stale_snapshots,
                    stats.packets_sent,
                    stats.packets_received,
                    guest.rtt_ms(),
                    knight.position[0],
                    knight.position[1],
                    knight.position[2],
                    kitten.position[0],
                    kitten.position[1],
                    kitten.position[2],
                    mechanics
                );
            }
        }
    }

    fn update_camera(
        &mut self,
        dt: f32,
        input: &InputSnapshot,
        local_moving: bool,
    ) -> Result<(), String> {
        let knight = self.display_knight;
        let kitten = self.display_kitten;
        let local = if self.local_slot == 0 { knight } else { kitten };
        let crouch_offset = if self.local_slot == 0 && self.crouch {
            -0.45
        } else {
            0.0
        };
        let target = Motor::translation(
            local.position[0],
            local.position[1] + crouch_offset,
            local.position[2],
        )
        .map_err(|error| format!("камера, цель: {error}"))?;
        let mut yaw_delta = 0.0_f32;
        let mut pitch_delta = 0.0_f32;
        if input.focused {
            // Only treat cursor motion as look input when focus was already held and the
            // delta is human-sized; focus changes / cursor warps must not spin the camera.
            if self.was_focused {
                if let Some((last_x, last_y)) = self.last_cursor {
                    // Relative capture feeds an unbounded virtual cursor; keep the
                    // per-frame delta bounded so a focus glitch cannot snap the camera.
                    let raw_dx = input.cursor.0 - last_x;
                    let raw_dy = input.cursor.1 - last_y;
                    if raw_dx.abs() <= 1024.0 && raw_dy.abs() <= 1024.0 {
                        let dx = raw_dx.clamp(-96.0, 96.0) as f32;
                        let dy = raw_dy.clamp(-96.0, 96.0) as f32;
                        yaw_delta = -dx * MOUSE_SENSITIVITY_X;
                        pitch_delta = -dy * MOUSE_SENSITIVITY_Y;
                    }
                }
            }
            self.last_cursor = Some(input.cursor);
        } else {
            self.last_cursor = None;
        }
        self.was_focused = input.focused;
        let mut zoom_delta = ((input.scroll_delta.1 as f32).clamp(-4.0, 4.0)) * -0.25;
        if self.first_camera_update && self.local_slot == 1 {
            // Start the Kitten camera a little further back so both characters and the
            // Passage fit in the opening frame.
            zoom_delta += 0.45;
        }
        let stride = if local_moving {
            if self.crouch {
                0.65
            } else {
                1.0
            }
        } else {
            0.0
        };
        let camera_input = CameraInput {
            yaw_delta,
            pitch_delta,
            zoom_delta,
            mode: None,
            style: None,
            reset: self.first_camera_update,
            shake_trauma: 0.0,
            stride,
        };
        let step_dt = if dt > 1e-4 { dt.min(0.25) } else { 1.0 / 60.0 };
        let state = self
            .camera_rig
            .update(step_dt, camera_input, &target, &self.scene.camera_scene)
            .map_err(|error| format!("камера: {error}"))?;
        self.camera_rig
            .apply_state_to_camera(
                state,
                &mut self.camera,
                VIEWPORT_ASPECT,
                CAMERA_NEAR,
                CAMERA_FAR,
            )
            .map_err(|error| format!("камера: {error}"))?;
        self.camera_state = Some(state);
        self.first_camera_update = false;

        // CGA aim ray + hover hit via SceneQuery (T-090). The captured cursor is
        // virtual/unbounded, so selection always uses the crosshair screen centre.
        let aim = (
            f64::from(WINDOW_WIDTH) * 0.5,
            f64::from(WINDOW_HEIGHT) * 0.5,
        );
        if let Ok(ray) = cursor_ray(
            &state,
            aim,
            f64::from(WINDOW_WIDTH),
            f64::from(WINDOW_HEIGHT),
        ) {
            let hit = self
                .scene
                .nearest_hit(&ray, 40.0)
                .map_err(|error| format!("GA-выбор цели: {error}"))?;
            self.hover_ray = Some(ray);
            self.hover = hit;
        } else {
            self.hover_ray = None;
            self.hover = None;
        }
        Ok(())
    }

    fn handle_hotkeys(
        &mut self,
        input: &InputSnapshot,
        knight: &PlayerState,
        kitten: &PlayerState,
    ) {
        let pressed = |code: i32| input.keys_pressed.contains(&code);
        if pressed(KEY_F1) || pressed(KEY_F2) {
            self.ga_vision = !self.ga_vision;
            println!(
                "GA Vision: {} (CGA-сцены, лучи, нормали, оси, зоны, импульс)",
                if self.ga_vision { "ВКЛ" } else { "ВЫКЛ" }
            );
        }
        if pressed(KEY_F3) && self.local_slot == 0 {
            let next = match self.knight_style {
                CameraStyle::FirstPerson => CameraStyle::ThirdPerson,
                CameraStyle::ThirdPerson => CameraStyle::FirstPerson,
            };
            match self.camera_rig.set_style(next) {
                Ok(()) => {
                    self.knight_style = next;
                    println!(
                        "Камера Рыцаря: {}",
                        if next == CameraStyle::FirstPerson {
                            "первое лицо"
                        } else {
                            "третье лицо"
                        }
                    );
                }
                Err(error) => eprintln!("lan_demo: переключение вида камеры: {error}"),
            }
        }
        if pressed(KEY_E) || pressed(KEY_R) {
            if self.local_slot == 1 {
                let origin = [
                    kitten.position[0],
                    kitten.position[1] + PULSE_Y_OFFSET,
                    kitten.position[2],
                ];
                match self.world.trigger_resonance(1, origin) {
                    Ok(()) => self.handle_world_events(vec![WorldEvent::PulseStarted { slot: 1 }]),
                    Err(error) => eprintln!("lan_demo: резонанс: {error}"),
                }
                if self.world.try_unlock_latch(1, kitten.position) {
                    self.handle_world_events(vec![WorldEvent::LatchUnlocked]);
                }
            } else {
                println!(
                    "{}",
                    knight_interaction_hint(&self.world, self.hover, knight)
                );
            }
        }
    }
}

impl GameApplication for LanDemoApp {
    fn on_init(&mut self) -> Result<(), String> {
        println!(
            "3TONE «Двор у Прохода»: WASD/стрелки — движение от камеры, мышь — обзор, Пробел — прыжок, E/R — действие/резонанс, F1/F2 — GA Vision, F3 — вид, F11 — полный экран, Esc — выход"
        );
        println!(
            "  Рыцарь: держи рычаг у восточных ворот и подбрасывай Котёнка на уступ; Котёнок: E — Резонанс у Колокольчика, лаз в западной стене."
        );
        println!(
            "  Модели персонажей: {}",
            self.resources.character_summary()
        );
        Ok(())
    }

    fn on_update(&mut self, delta_seconds: f32, input: &InputSnapshot) -> Result<(), String> {
        let dt = sanitize_dt(delta_seconds);
        let now_ms = u64::try_from(self.start.elapsed().as_millis()).unwrap_or(u64::MAX);
        let frame_secs = self.last_frame_instant.elapsed().as_secs_f32();
        self.last_frame_instant = Instant::now();
        if frame_secs.is_finite() && frame_secs > 1e-4 {
            let instant_fps = (1.0 / frame_secs).clamp(1.0, 480.0);
            self.fps_ema = self.fps_ema * 0.9 + instant_fps * 0.1;
        }

        if input.keys_pressed.contains(&KEY_ESCAPE) {
            match &mut self.role {
                Role::Host(host) => {
                    if let Err(error) = host.close(DisconnectReason::Normal) {
                        eprintln!("lan_demo: ошибка закрытия хоста: {error}");
                    }
                }
                Role::Guest(guest) => {
                    if let Err(error) = guest.close(DisconnectReason::Normal) {
                        eprintln!("lan_demo: ошибка закрытия клиента: {error}");
                    }
                }
            }
            println!("3TONE: выход по Esc");
            std::process::exit(0);
        }

        let (knight_now, kitten_now) = self.player_views();
        self.handle_hotkeys(input, &knight_now, &kitten_now);

        let yaw = self.camera_rig.yaw();
        self.crouch = self.local_slot == 0
            && (input.keys_down.contains(&KEY_LEFT_CONTROL)
                || input.keys_down.contains(&KEY_RIGHT_CONTROL));
        let movement = movement_from_snapshot_with_modifiers(input, yaw, self.crouch);
        let local_moving_input = movement.move_x() != 0.0 || movement.move_z() != 0.0;
        let events = match &mut self.role {
            Role::Host(host) => {
                host.set_host_input(movement);
                host.advance(f64::from(dt), now_ms)
                    .map_err(|error| format!("сетевая ошибка хоста: {error}"))?
            }
            Role::Guest(guest) => {
                guest.set_local_input(movement);
                let events = guest
                    .advance(f64::from(dt), now_ms)
                    .map_err(|error| format!("сетевая ошибка клиента: {error}"))?;
                let sent = guest.drain_sent_inputs();
                let snapshot = guest.latest_snapshot().cloned();
                if let Some(predictor) = &mut self.guest_predictor {
                    for (seq, input) in sent {
                        predictor
                            .push_input(seq, input)
                            .map_err(|error| format!("prediction push: {error}"))?;
                        predictor
                            .predict(TICK_SECONDS as f32)
                            .map_err(|error| format!("prediction step: {error}"))?;
                    }
                    if let Some(snapshot) = snapshot.as_ref() {
                        let _ = predictor.apply_snapshot(snapshot);
                    }
                    let predicted = predictor.predicted_state();
                    self.guest_predicted_kitten = Some(PlayerState {
                        slot: predicted.slot,
                        position: predicted.position,
                        velocity_y: predicted.velocity_y,
                        yaw: predicted.yaw,
                        grounded: predicted.grounded,
                    });
                }
                events
            }
        };
        self.handle_events(events);

        let (knight, mut kitten) = self.player_views();
        if self.local_slot == 1 {
            if let Some(pred) = &self.guest_predicted_kitten {
                kitten = *pred;
            }
        }
        smooth_player_display(&mut self.display_knight, &knight, dt);
        smooth_player_display(&mut self.display_kitten, &kitten, dt);
        // Idle/Walk selection: local input for the local character, snapshot
        // delta speed with a short hold for the remote character.
        self.motion = self.motion_tracker.update(
            dt,
            &knight,
            &kitten,
            self.local_slot,
            Some(local_moving_input),
        );
        // Host consumes the guest resonance button rising edge (authoritative sync).
        if self.local_slot == 0 {
            let take = if let Role::Host(host) = &mut self.role {
                host.take_guest_resonance()
            } else {
                false
            };
            if take {
                let origin = [
                    kitten.position[0],
                    kitten.position[1] + PULSE_Y_OFFSET,
                    kitten.position[2],
                ];
                match self.world.trigger_resonance(1, origin) {
                    Ok(()) => self.handle_world_events(vec![WorldEvent::PulseStarted { slot: 1 }]),
                    Err(error) => eprintln!("lan_demo: резонанс гостя: {error}"),
                }
                if self.world.try_unlock_latch(1, kitten.position) {
                    self.handle_world_events(vec![WorldEvent::LatchUnlocked]);
                }
            }
        }
        let world_events = self.world.update(dt, &knight, &kitten, &mut self.scene)?;
        self.handle_world_events(world_events);
        // Keep host-authoritative/prediction colliders in sync with dynamic world state.
        let colliders = location::build_scene_colliders(
            self.resources.kit(),
            self.world.gate_open,
            self.world.latch_unlocked,
        );
        if let Role::Host(host) = &mut self.role {
            host.set_world_colliders(colliders.clone());
        }
        if let Some(predictor) = &mut self.guest_predictor {
            predictor.set_world_colliders(colliders);
        }

        self.scene
            .set_camera_gate_open(self.world.gate_open)
            .map_err(|error| format!("камера: {error}"))?;
        self.update_camera(dt, input, local_moving_input)?;

        let signature = self.state_key();
        let status_changed = signature != self.last_console_signature;
        if status_changed || now_ms.saturating_sub(self.last_console_ms) >= CONSOLE_INTERVAL_MS {
            println!("{}", self.console_status());
            self.last_console_signature = signature;
            self.last_console_ms = now_ms;
        }
        if !self.hud_initialized
            || now_ms.saturating_sub(self.last_hud_refresh_ms) >= HUD_REFRESH_MS
        {
            self.fps_display = self.fps_ema.round().clamp(0.0, 999.0) as u32;
            self.refresh_hud_cache(now_ms);
        }
        Ok(())
    }

    fn on_render(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        if self.backend_info.is_none() {
            if let Some(info) = renderer.backend_info() {
                eprintln!("lan_demo: рендерер: {info}");
                self.backend_info = Some(info);
            }
        }
        let mut knight = self.display_knight;
        let kitten = self.display_kitten;
        // FP: align knight body yaw to camera yaw so the model faces where the player looks.
        if self.local_slot == 0 && self.knight_style == CameraStyle::FirstPerson {
            knight.yaw = self.camera_rig.yaw() + std::f32::consts::PI;
        }
        let time = self.world.time;
        let lighting = self.resources.scene_lighting(&self.world, time)?;
        let (particles_overflow, particles) =
            self.particles
                .rebuild_with_scene(&self.world, time, self.resources.kit());
        if particles_overflow && !self.particles_overflow_logged {
            self.particles_overflow_logged = true;
            eprintln!(
                "lan_demo: буфер частиц достиг предела {PARTICLE_CAPACITY} — часть эффектов пропущена"
            );
        }
        let hide_local_knight =
            self.local_slot == 0 && self.knight_style == CameraStyle::FirstPerson;
        self.resources.render(
            renderer,
            &self.world,
            time,
            &knight,
            &kitten,
            self.local_slot,
            hide_local_knight,
            self.motion,
            &self.camera,
            particles,
            &lighting,
            &mut self.commands,
        )?;

        // --- UI draw list: GA overlay, panels, crosshair, then text ----------
        // Overlay geometry goes first so the translucent HUD panels sit above it and
        // keep the status text readable; projected GA labels are drawn last.
        let mut list = UiDrawList::new();
        let mut labels: Vec<(usize, (f32, f32))> = Vec::new();
        if self.ga_vision {
            if let Some(state) = self.camera_state {
                let input = GaVisionInput {
                    view: self.camera.view(),
                    projection: self.camera.projection(),
                    eye: state.eye,
                    scene: &self.scene,
                    world: &self.world,
                    hover: self.hover,
                    ray: self.hover_ray,
                    width: WINDOW_WIDTH as f32,
                    height: WINDOW_HEIGHT as f32,
                };
                let (stats, overlay_labels) = draw_ga_vision(&mut list, &input)?;
                self.overlay_stats = stats;
                labels = overlay_labels;
            }
        } else {
            self.overlay_stats = OverlayStats::default();
        }

        panel(
            &mut list,
            20.0,
            16.0,
            1050.0,
            176.0,
            PANEL_BG,
            Some(PANEL_BORDER),
        )?;
        panel(
            &mut list,
            1400.0,
            16.0,
            500.0,
            364.0,
            PANEL_BG,
            Some(PANEL_BORDER),
        )?;
        panel(
            &mut list,
            20.0,
            WINDOW_HEIGHT as f32 - 124.0,
            1880.0,
            108.0,
            PANEL_BG,
            Some(PANEL_BORDER),
        )?;

        if self.local_slot == 0 && self.knight_style == CameraStyle::FirstPerson {
            screen_cross(
                &mut list,
                (WINDOW_WIDTH as f32 * 0.5, WINDOW_HEIGHT as f32 * 0.5),
                8.0,
                1.8,
                rgba(240, 248, 255, 175),
            )?;
        }

        // --- Text ------------------------------------------------------------
        let ga_state = if self.ga_vision { "ВКЛ" } else { "ВЫКЛ" };
        let crouch_state = if self.crouch {
            " • Присед: ДА"
        } else {
            ""
        };
        let camera_line = format!(
            "{} • GA Vision: {} (F1/F2){}",
            self.camera_label(),
            ga_state,
            crouch_state
        );
        let backend_line = match self.backend_info.as_deref() {
            Some(info) => backend_panel_line(info),
            None => "Графика: определяется".to_string(),
        };
        let right_lines: [String; 10] = [
            format!(
                "Резонанс: {}/3 • импульсов: {}",
                self.world.runes_count(),
                self.world.pulses_spawned
            ),
            format!(
                "CGA-сцена: {} сфер • {} зон",
                self.scene.targets.len().saturating_sub(1),
                self.scene.zones.len()
            ),
            if self.ga_vision {
                format!(
                    "GA-оверлей: {} линий • {} меток",
                    self.overlay_stats.lines, self.overlay_stats.labels
                )
            } else {
                "GA-оверлей: выкл (F1/F2)".to_string()
            },
            match &self.hover {
                Some(hit) => format!("Цель: {} ({:.1} м)", hit.label, hit.t),
                None => "Цель: —".to_string(),
            },
            format!(
                "Рычаг: {} • Ворота: {}",
                if self.world.lever_engaged {
                    "удерживается"
                } else {
                    "—"
                },
                if self.world.gate_open {
                    "открыты"
                } else {
                    "закрыты"
                }
            ),
            format!(
                "Лаз: {} • Проход: {}",
                if self.world.latch_unlocked {
                    "отперт"
                } else {
                    "—"
                },
                if self.world.portal_active {
                    "ОТКРЫТ"
                } else if self.world.all_runes_lit() {
                    "пробуждён"
                } else {
                    "спит"
                }
            ),
            format!(
                "Уступ: {} • Кристаллы: {}%",
                if self.world.boost_lit {
                    "активирован"
                } else {
                    "ждёт прыжка"
                },
                (self.world.crystal_boost * 100.0).round() as u32
            ),
            {
                let (refl_w, refl_h) = render_scene::SceneResources::reflection_size();
                if self.resources.reflection_active() {
                    format!("Отражение: planar {refl_w}×{refl_h}")
                } else {
                    "Отражение: fallback стиль".to_string()
                }
            },
            backend_line,
            format!("Модели: {}", self.resources.character_summary()),
        ];
        let hint = self.world.hint_for(self.local_slot, &knight, &kitten);
        let hint_color = if self.local_slot == 0 {
            COLOR_GOLD
        } else {
            COLOR_TEAL
        };

        self.hud.draw_text(
            &mut list,
            SLOT_TITLE,
            "3TONE • ДВОР У ПРОХОДА",
            28.0,
            COLOR_TITLE,
            (40.0, 26.0),
        )?;
        self.hud.draw_text(
            &mut list,
            SLOT_NET,
            &self.cached_net,
            17.0,
            COLOR_TEXT,
            (40.0, 70.0),
        )?;
        self.hud.draw_text(
            &mut list,
            SLOT_CAMERA,
            &camera_line,
            17.0,
            COLOR_HINT,
            (40.0, 100.0),
        )?;
        self.hud.draw_text(
            &mut list,
            SLOT_STATS,
            &self.cached_stats,
            16.0,
            COLOR_DIM,
            (40.0, 126.0),
        )?;
        self.hud.draw_text(
            &mut list,
            SLOT_STATUS,
            &self.world.status_summary(),
            17.0,
            COLOR_TEXT,
            (40.0, 152.0),
        )?;

        self.hud.draw_text(
            &mut list,
            SLOT_GA_HEADER,
            "GA-ПАНЕЛЬ",
            20.0,
            COLOR_GOLD,
            (1424.0, 24.0),
        )?;
        for (index, line) in right_lines.iter().enumerate() {
            let color = match index {
                0 => COLOR_TEAL,
                3 => COLOR_GOLD,
                5 => {
                    if self.world.portal_active {
                        COLOR_TEAL
                    } else {
                        COLOR_DIM
                    }
                }
                7 => {
                    if self.resources.reflection_active() {
                        COLOR_TEAL
                    } else {
                        COLOR_DIM
                    }
                }
                8 => {
                    if self
                        .backend_info
                        .as_deref()
                        .is_some_and(|info| info.contains("shaders=ok"))
                    {
                        COLOR_TEAL
                    } else {
                        COLOR_PINK
                    }
                }
                9 => {
                    if self.resources.has_rigged_character(0)
                        && self.resources.has_rigged_character(1)
                    {
                        COLOR_TEAL
                    } else {
                        COLOR_PINK
                    }
                }
                _ => COLOR_HINT,
            };
            self.hud.draw_text(
                &mut list,
                SLOT_RIGHT_BASE + index,
                line,
                16.0,
                color,
                (1424.0, 60.0 + index as f32 * 28.0),
            )?;
        }

        self.hud
            .draw_text(&mut list, SLOT_HINT, &hint, 20.0, hint_color, (42.0, 974.0))?;
        self.hud.draw_text(
            &mut list,
            SLOT_CONTROLS,
            CONTROLS_HINT,
            14.5,
            COLOR_DIM,
            (42.0, 1014.0),
        )?;
        for (slot, (x, y)) in labels {
            let text = label_text(slot);
            if text.is_empty() {
                continue;
            }
            let cx = x.clamp(12.0, WINDOW_WIDTH as f32 - 240.0);
            let cy = y.clamp(12.0, WINDOW_HEIGHT as f32 - 34.0);
            self.hud
                .draw_text(&mut list, slot, text, 16.0, label_color(slot), (cx, cy))?;
        }

        self.hud.submit(renderer, &list);
        Ok(())
    }

    fn on_shutdown(&mut self) -> Result<(), String> {
        self.print_final_summary();
        match &mut self.role {
            Role::Host(host) => {
                if host.status() != HostStatus::Closed {
                    let _ = host.close(DisconnectReason::Normal);
                }
            }
            Role::Guest(guest) => {
                if guest.status() != GuestStatus::Disconnected {
                    let _ = guest.close(DisconnectReason::Normal);
                }
            }
        }
        println!("3TONE: сессия закрыта");
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Startup
// ---------------------------------------------------------------------------

fn create_session(mode: Mode) -> Result<(Role, u16), String> {
    if !udp_supported() {
        return Err(
            "UDP-сокеты недоступны на этой платформе (NET-001 реализован для Windows)".into(),
        );
    }
    match mode {
        Mode::Host { port } => {
            let socket = UdpSocket::bind_with_options(
                SocketAddr::from(([0, 0, 0, 0], port)),
                SocketOptions {
                    reuse_addr: true,
                    broadcast: true,
                },
            )
            .map_err(|error| format!("не удалось открыть UDP-порт {port}: {error}"))?;
            let host = HostSession::new(socket, HostConfig::default())
                .map_err(|error| format!("не удалось создать хост-сессию: {error}"))?;
            Ok((Role::Host(host), port))
        }
        Mode::Guest { host, port } => {
            let socket = UdpSocket::bind_with_options(
                SocketAddr::from(([0, 0, 0, 0], 0)),
                SocketOptions {
                    reuse_addr: false,
                    broadcast: true,
                },
            )
            .map_err(|error| format!("не удалось открыть UDP-сокет: {error}"))?;
            if let Some(address) = host {
                let guest = GuestSession::connect_direct(
                    socket,
                    SocketAddr::V4(address),
                    GuestConfig::default(),
                )
                .map_err(|error| format!("не удалось создать клиентскую сессию: {error}"))?;
                Ok((Role::Guest(guest), port))
            } else {
                let guest = GuestSession::discover_lan(socket, port, GuestConfig::default())
                    .map_err(|error| format!("не удалось начать поиск хоста: {error}"))?;
                Ok((Role::Guest(guest), port))
            }
        }
    }
}

fn run_demo() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.iter().any(|arg| arg == "--help" || arg == "-h") {
        println!("{}", usage());
        return Ok(());
    }
    let mode = match parse_mode(args) {
        Ok(mode) => mode,
        Err(message) => {
            eprintln!("{message}");
            return Err("некорректные аргументы командной строки".into());
        }
    };
    let mut app = LanDemoApp::new(mode)?;
    let native = platform();
    let (mut window, graphics) = native
        .create_render_target(WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT)
        .map_err(|error| format!("не удалось открыть окно/OpenGL: {error}"))?;
    window
        .set_cursor_captured(true)
        .map_err(|error| format!("захват курсора: {error}"))?;
    let mut host = NativeHost::new(window, graphics).map_err(|error| error.to_string())?;
    if let Ok(value) = std::env::var("THREETONE_LAN_DEMO_MAX_FRAMES") {
        let trimmed = value.trim();
        if !trimmed.is_empty() {
            let frames = trimmed.parse::<usize>().map_err(|_| {
                format!("THREETONE_LAN_DEMO_MAX_FRAMES: некорректное число «{value}»")
            })?;
            if frames == 0 {
                return Err("THREETONE_LAN_DEMO_MAX_FRAMES должно быть положительным".into());
            }
            host.set_max_frames(frames)
                .map_err(|error| format!("ограничение кадров: {error}"))?;
        }
    }
    host.run(&mut app).map_err(|error| error.to_string())
}

fn main() {
    if let Err(error) = run_demo() {
        eprintln!("ошибка lan_demo: {error}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_host_guest_and_help() {
        assert_eq!(
            parse_mode(["host", "--port", "40000"].map(String::from)),
            Ok(Mode::Host { port: 40000 })
        );
        assert_eq!(
            parse_mode(["guest", "192.168.1.50"].map(String::from)),
            Ok(Mode::Guest {
                host: Some(SocketAddrV4::new(
                    Ipv4Addr::new(192, 168, 1, 50),
                    DEFAULT_PORT
                )),
                port: DEFAULT_PORT
            })
        );
        assert_eq!(
            parse_mode(["guest", "10.0.0.2:40001"].map(String::from)),
            Ok(Mode::Guest {
                host: Some(SocketAddrV4::new(Ipv4Addr::new(10, 0, 0, 2), 40001)),
                port: DEFAULT_PORT
            })
        );
        assert_eq!(
            parse_mode(["guest", "--port", "40002"].map(String::from)),
            Ok(Mode::Guest {
                host: None,
                port: 40002
            })
        );
        let help = parse_mode(["--help"].map(String::from)).expect_err("help");
        assert!(help.contains("Двор у Прохода"));
        assert!(help.contains("захват курсора"));
        assert!(CONTROLS_HINT.contains("обзор (захват)"));
        assert!(parse_mode(["host", "extra"].map(String::from)).is_err());
        assert!(parse_mode(["guest", "0.0.0.0"].map(String::from)).is_err());
        assert!(parse_mode(["guest", "--port", "0"].map(String::from)).is_err());
        assert!(parse_mode(Vec::<String>::new()).is_err());
    }

    #[test]
    fn movement_is_camera_relative_and_normalized() {
        let mut snapshot = InputSnapshot {
            keys_down: vec![KEY_W],
            ..InputSnapshot::default()
        };
        let north = movement_from_snapshot_with_modifiers(&snapshot, 0.0, false);
        assert!((north.move_x()).abs() < 1e-5);
        assert!((north.move_z() + 1.0).abs() < 1e-5);
        assert!(!north.jump());

        let east =
            movement_from_snapshot_with_modifiers(&snapshot, std::f32::consts::FRAC_PI_2, false);
        assert!((east.move_x() + 1.0).abs() < 1e-5, "yaw +90° forward is -X");
        assert!(east.move_z().abs() < 1e-5);

        snapshot.keys_down = vec![KEY_W, KEY_D, KEY_SPACE];
        let diag = movement_from_snapshot_with_modifiers(&snapshot, 0.0, false);
        let len = (diag.move_x() * diag.move_x() + diag.move_z() * diag.move_z()).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        assert!(diag.jump());

        snapshot.keys_down.clear();
        let neutral = movement_from_snapshot_with_modifiers(&snapshot, f32::NAN, false);
        assert_eq!(neutral, MoveInput::NEUTRAL);
    }

    #[test]
    fn delta_sanitizer_and_label_mapping() {
        assert_eq!(sanitize_dt(f32::NAN), 0.0);
        assert_eq!(sanitize_dt(f32::INFINITY), 0.0);
        assert_eq!(sanitize_dt(-1.0), 0.0);
        assert!((sanitize_dt(10.0) - MAX_FRAME_DELTA as f32).abs() < f32::EPSILON);
        assert_eq!(label_text(SLOT_LABEL_PORTAL), "ДРЕВНИЙ ПРОХОД");
        assert_eq!(label_text(SLOT_LABEL_LEVER), "РЫЧАГ");
        assert_eq!(label_color(SLOT_LABEL_BOUNDARY), COLOR_PINK);
    }
}
