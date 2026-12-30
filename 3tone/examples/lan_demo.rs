//! NET-001 LAN demo: «Рыцарь и Котёнок» — two-player host-authoritative co-op.
//!
//! Run one host and one guest on the same LAN (or on one machine with loopback):
//!
//! ```text
//! cargo run --example lan_demo -- host
//! cargo run --example lan_demo -- guest                 # LAN broadcast auto-discovery
//! cargo run --example lan_demo -- guest 192.168.1.50    # direct IP (port 34567)
//! cargo run --example lan_demo -- guest 192.168.1.50 --port 34567
//! ```
//!
//! The port defaults to [`threetone::net::DEFAULT_PORT`] (34567) and can be changed with
//! `--port <N>` or the `THREETONE_NET_PORT` environment variable. No IP address is
//! hard-coded: the guest either discovers the host by UDP broadcast on the selected port
//! or connects to the address given on the command line.
//!
//! Controls: `WASD` / arrow keys move the local character (host = Knight, guest = Kitten),
//! `Space` jumps, `Esc` closes the session and exits. Closing the window exits normally.
//! `THREETONE_LAN_DEMO_MAX_FRAMES=<n>` bounds the render loop for smoke runs.
//!
//! Host-authoritative simulation runs at 60 Hz with a fixed step; data snapshots are sent
//! at 30 Hz. The host renders both characters, the guest renders both from snapshots.
//! The window title is static; live status (role, address/port, state, RTT, players, tick)
//! is shown on screen as a text HUD and periodically echoed to the console. If the window
//! or OpenGL is unavailable, a Russian error is printed to the console and the process
//! exits with status 1 without panicking. If the system font is missing, the 3D scene and
//! console status keep working without the on-screen HUD.

#![warn(clippy::all, clippy::pedantic)]
// Example-only allow list matching `examples/arena_demo.rs` / `examples/iso_rpg/main.rs`:
// numeric casts used by procedural geometry, and the frame loop.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools
)]

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4};
use std::str::FromStr;
use std::time::Instant;

use threetone::assets::{MeshAsset, TextureAsset, Vertex3};
use threetone::font::Font;
use threetone::ga::Motor;
use threetone::game::GameApplication;
use threetone::input::InputSnapshot;
use threetone::native::NativeHost;
use threetone::net::{
    DisconnectReason, ErrorCode, GuestConfig, GuestSession, GuestStatus, HostConfig, HostSession,
    HostStatus, MoveInput, NetEvent, PlayerState, DEFAULT_PORT, MAX_FRAME_DELTA,
};
use threetone::platform::{platform, Platform};
use threetone::platform_net::{udp_supported, SocketOptions, UdpSocket};
use threetone::render::{
    identity, Camera, CommandBuffer, DrawCommand, Mat4, Material, RenderLighting, Renderer,
};
use threetone::resource::{ResourceArena, ResourceHandle};
use threetone::ui_core::{Color, Rect, UiDrawList, UiShader, Vec2};
use threetone::ui_text::{push_shaped_text, shape_text, ShapedText, TextShapeRequest};

const WINDOW_TITLE: &str = "3Tone LAN — Рыцарь и Котёнок (NET-001)";
const WINDOW_WIDTH: u32 = 1100;
const WINDOW_HEIGHT: u32 = 720;
const VIEWPORT_ASPECT: f32 = WINDOW_WIDTH as f32 / WINDOW_HEIGHT as f32;
const CAMERA_FOV: f32 = 0.90;
const CAMERA_NEAR: f32 = 0.15;
const CAMERA_FAR: f32 = 120.0;

const HUD_FONT_SIZE: f32 = 17.0;
const HUD_LINE_HEIGHT: f32 = 26.0;
const HUD_MARGIN_X: f32 = 20.0;
const HUD_TOP: f32 = 16.0;
const HUD_BACKGROUND: [u8; 4] = [8, 12, 20, 190];
const HUD_TITLE_COLOR: [u8; 4] = [255, 226, 128, 255];
const HUD_TEXT_COLOR: [u8; 4] = [232, 242, 255, 255];
const HUD_HINT_COLOR: [u8; 4] = [166, 200, 224, 235];
const UI_DPI_SCALE: f32 = 1.0;
const TEXT_ATLAS_MAX_WIDTH: u32 = 1024;
const HUD_SLOT_COUNT: usize = 3;

const FONT_CANDIDATES: [&str; 9] = [
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/Arial.ttf",
    "DejaVuSans.ttf",
    "C:/Windows/Fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
];

// Platform-neutral key codes produced by the Win32 adapter (GLFW-compatible).
const KEY_ESCAPE: i32 = 256;
const KEY_SPACE: i32 = 32;
const KEY_W: i32 = 87;
const KEY_A: i32 = 65;
const KEY_S: i32 = 83;
const KEY_D: i32 = 68;
const KEY_RIGHT: i32 = 262;
const KEY_LEFT: i32 = 263;
const KEY_DOWN: i32 = 264;
const KEY_UP: i32 = 265;

const CONSOLE_INTERVAL_MS: u64 = 1_000;
const KNIGHT_SPAWN: [f32; 3] = [-1.5, 0.0, 0.0];
const KITTEN_SPAWN: [f32; 3] = [1.5, 0.0, 0.0];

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
    }
}

fn spawn_state(slot: u8) -> PlayerState {
    PlayerState {
        slot,
        position: if slot == 0 {
            KNIGHT_SPAWN
        } else {
            KITTEN_SPAWN
        },
        velocity_y: 0.0,
        yaw: 0.0,
        grounded: true,
    }
}

fn movement_from_snapshot(snapshot: &InputSnapshot) -> MoveInput {
    let down = |code: i32| snapshot.keys_down.contains(&code);
    let mut x = 0.0_f32;
    if down(KEY_A) || down(KEY_LEFT) {
        x -= 1.0;
    }
    if down(KEY_D) || down(KEY_RIGHT) {
        x += 1.0;
    }
    let mut z = 0.0_f32;
    if down(KEY_W) || down(KEY_UP) {
        z -= 1.0;
    }
    if down(KEY_S) || down(KEY_DOWN) {
        z += 1.0;
    }
    let jump = down(KEY_SPACE);
    MoveInput::new(x, z, jump).unwrap_or(MoveInput::NEUTRAL)
}

// ---------------------------------------------------------------------------
// Procedural geometry and scene resources
// ---------------------------------------------------------------------------

struct MeshBuilder {
    vertices: Vec<Vertex3>,
    normals: Vec<[f32; 3]>,
    indices: Vec<u32>,
}

impl MeshBuilder {
    fn new() -> Self {
        Self {
            vertices: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
        }
    }

    fn push_quad(
        &mut self,
        corners: [[f32; 3]; 4],
        normal: [f32; 3],
        uvs: [[f32; 2]; 4],
    ) -> Result<(), String> {
        let base = u32::try_from(self.vertices.len())
            .map_err(|_| "число вершин меша превышает u32".to_string())?;
        for (corner, uv) in corners.into_iter().zip(uvs) {
            self.vertices.push(Vertex3::new(corner, uv));
            self.normals.push(normal);
        }
        let indices = [
            base,
            base.wrapping_add(1),
            base.wrapping_add(2),
            base,
            base.wrapping_add(2),
            base.wrapping_add(3),
        ];
        self.indices.extend_from_slice(&indices);
        Ok(())
    }

    /// Add an axis-aligned box centered at `center` with full extents `size`.
    fn push_box(&mut self, center: [f32; 3], size: [f32; 3]) -> Result<(), String> {
        if !center
            .iter()
            .chain(size.iter())
            .all(|value| value.is_finite())
            || size.iter().any(|value| *value <= 0.0)
        {
            return Err("некорректные размеры процедурного бокса".into());
        }
        let hx = size[0] * 0.5;
        let hy = size[1] * 0.5;
        let hz = size[2] * 0.5;
        let c = center;
        let point = |x: f32, y: f32, z: f32| [c[0] + x, c[1] + y, c[2] + z];
        let uv = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
        let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
            (
                [
                    point(hx, -hy, -hz),
                    point(hx, hy, -hz),
                    point(hx, hy, hz),
                    point(hx, -hy, hz),
                ],
                [1.0, 0.0, 0.0],
            ),
            (
                [
                    point(-hx, -hy, hz),
                    point(-hx, hy, hz),
                    point(-hx, hy, -hz),
                    point(-hx, -hy, -hz),
                ],
                [-1.0, 0.0, 0.0],
            ),
            (
                [
                    point(-hx, hy, -hz),
                    point(-hx, hy, hz),
                    point(hx, hy, hz),
                    point(hx, hy, -hz),
                ],
                [0.0, 1.0, 0.0],
            ),
            (
                [
                    point(-hx, -hy, hz),
                    point(-hx, -hy, -hz),
                    point(hx, -hy, -hz),
                    point(hx, -hy, hz),
                ],
                [0.0, -1.0, 0.0],
            ),
            (
                [
                    point(-hx, -hy, hz),
                    point(hx, -hy, hz),
                    point(hx, hy, hz),
                    point(-hx, hy, hz),
                ],
                [0.0, 0.0, 1.0],
            ),
            (
                [
                    point(hx, -hy, -hz),
                    point(-hx, -hy, -hz),
                    point(-hx, hy, -hz),
                    point(hx, hy, -hz),
                ],
                [0.0, 0.0, -1.0],
            ),
        ];
        for (corners, normal) in faces {
            self.push_quad(corners, normal, uv)?;
        }
        Ok(())
    }

    fn finish(self) -> Result<MeshAsset, String> {
        let mesh = MeshAsset::new(self.vertices, self.indices)
            .map_err(|error| format!("некорректный меш: {error}"))?;
        mesh.with_normals(self.normals)
            .map_err(|error| format!("некорректные нормали меша: {error}"))
    }
}

fn box_mesh(center: [f32; 3], size: [f32; 3]) -> Result<MeshAsset, String> {
    let mut builder = MeshBuilder::new();
    builder.push_box(center, size)?;
    builder.finish()
}

fn arena_frame_mesh() -> Result<MeshAsset, String> {
    let mut builder = MeshBuilder::new();
    // Four low walls just outside the playable half extent (8 m).
    builder.push_box([8.1, 0.2, 0.0], [0.2, 0.4, 16.4])?;
    builder.push_box([-8.1, 0.2, 0.0], [0.2, 0.4, 16.4])?;
    builder.push_box([0.0, 0.2, 8.1], [16.4, 0.4, 0.2])?;
    builder.push_box([0.0, 0.2, -8.1], [16.4, 0.4, 0.2])?;
    builder.finish()
}

struct SceneHandles {
    floor_mesh: ResourceHandle,
    knight_mesh: ResourceHandle,
    kitten_mesh: ResourceHandle,
    frame_mesh: ResourceHandle,
    floor_material: ResourceHandle,
    knight_material: ResourceHandle,
    kitten_material: ResourceHandle,
    frame_material: ResourceHandle,
}

struct SceneResources {
    uploaded: bool,
    floor_mesh: MeshAsset,
    knight_mesh: MeshAsset,
    kitten_mesh: MeshAsset,
    frame_mesh: MeshAsset,
    handles: SceneHandles,
    floor_material: Material,
    knight_material: Material,
    kitten_material: Material,
    frame_material: Material,
}

fn insert_handle(arena: &mut ResourceArena<()>) -> Result<ResourceHandle, String> {
    arena.insert(()).map_err(|error| error.to_string())
}

fn material(albedo: [f32; 4]) -> Result<Material, String> {
    Material::new(albedo).map_err(|error| format!("некорректный материал: {error}"))
}

impl SceneResources {
    fn new() -> Result<Self, String> {
        let floor_mesh = box_mesh([0.0, -0.1, 0.0], [18.0, 0.2, 18.0])?;
        let knight_mesh = box_mesh([0.0, 1.0, 0.0], [0.8, 2.0, 0.8])?;
        let kitten_mesh = box_mesh([0.0, 0.18, 0.0], [0.4, 0.36, 0.56])?;
        let frame_mesh = arena_frame_mesh()?;
        let mut arena = ResourceArena::new();
        let handles = SceneHandles {
            floor_mesh: insert_handle(&mut arena)?,
            knight_mesh: insert_handle(&mut arena)?,
            kitten_mesh: insert_handle(&mut arena)?,
            frame_mesh: insert_handle(&mut arena)?,
            floor_material: insert_handle(&mut arena)?,
            knight_material: insert_handle(&mut arena)?,
            kitten_material: insert_handle(&mut arena)?,
            frame_material: insert_handle(&mut arena)?,
        };
        Ok(Self {
            uploaded: false,
            floor_mesh,
            knight_mesh,
            kitten_mesh,
            frame_mesh,
            handles,
            floor_material: material([0.30, 0.34, 0.42, 1.0])?,
            knight_material: material([0.45, 0.65, 1.0, 1.0])?,
            kitten_material: material([1.0, 0.56, 0.20, 1.0])?,
            frame_material: material([0.75, 0.62, 0.30, 1.0])?,
        })
    }

    fn upload(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        if self.uploaded {
            return Ok(());
        }
        renderer
            .upload_mesh(self.handles.floor_mesh, &self.floor_mesh)
            .map_err(|error| format!("загрузка пола: {error}"))?;
        renderer
            .upload_mesh(self.handles.knight_mesh, &self.knight_mesh)
            .map_err(|error| format!("загрузка рыцаря: {error}"))?;
        renderer
            .upload_mesh(self.handles.kitten_mesh, &self.kitten_mesh)
            .map_err(|error| format!("загрузка котёнка: {error}"))?;
        renderer
            .upload_mesh(self.handles.frame_mesh, &self.frame_mesh)
            .map_err(|error| format!("загрузка рамки арены: {error}"))?;
        renderer
            .upload_material(self.handles.floor_material, &self.floor_material)
            .map_err(|error| format!("материал пола: {error}"))?;
        renderer
            .upload_material(self.handles.knight_material, &self.knight_material)
            .map_err(|error| format!("материал рыцаря: {error}"))?;
        renderer
            .upload_material(self.handles.kitten_material, &self.kitten_material)
            .map_err(|error| format!("материал котёнка: {error}"))?;
        renderer
            .upload_material(self.handles.frame_material, &self.frame_material)
            .map_err(|error| format!("материал рамки: {error}"))?;
        self.uploaded = true;
        Ok(())
    }
}

fn index_count(mesh: &MeshAsset) -> Result<u32, String> {
    u32::try_from(mesh.indices.len()).map_err(|_| "число индексов меша превышает u32".to_string())
}

fn pose_matrix(position: [f32; 3], yaw: f32) -> Result<Mat4, String> {
    let translation = Motor::translation(position[0], position[1], position[2])
        .map_err(|error| format!("перенос персонажа: {error}"))?;
    let rotation = Motor::rotation([0.0, 1.0, 0.0], yaw)
        .map_err(|error| format!("поворот персонажа: {error}"))?;
    let pose = translation
        .compose(&rotation)
        .map_err(|error| format!("поза персонажа: {error}"))?;
    pose.to_matrix()
        .map_err(|error| format!("матрица персонажа: {error}"))
}

fn push_command(buffer: &mut CommandBuffer, command: DrawCommand) -> Result<(), String> {
    buffer.push(command).map_err(|error| error.to_string())
}

// ---------------------------------------------------------------------------
// On-screen status HUD (text shaped through ui_text, submitted via submit_ui)
// ---------------------------------------------------------------------------

fn font_supports_cyrillic(font: &Font) -> bool {
    ['А', 'я', 'Ё', 'ё']
        .into_iter()
        .all(|ch| font.glyph_index(ch).is_some())
}

fn load_system_font() -> Result<Font, String> {
    let mut attempts = Vec::with_capacity(FONT_CANDIDATES.len());
    for path in FONT_CANDIDATES {
        match Font::from_file(path) {
            Ok(font) => {
                if font_supports_cyrillic(&font) {
                    return Ok(font);
                }
                attempts.push(format!("{path}: нет кириллических глифов"));
            }
            Err(error) => attempts.push(format!("{path}: {error}")),
        }
    }
    Err(format!(
        "не найден системный шрифт с кириллицей; проверены: {}",
        attempts.join("; ")
    ))
}

struct TextSlotState {
    atlas_id: u32,
    text: String,
    font_size: f32,
    color: [u8; 4],
    shaped: Option<ShapedText>,
}

struct HudText {
    font: Option<Font>,
    slots: Vec<TextSlotState>,
    atlases: BTreeMap<u32, TextureAsset>,
    disabled: bool,
}

impl HudText {
    fn new() -> Self {
        let font = match load_system_font() {
            Ok(font) => Some(font),
            Err(error) => {
                eprintln!("lan_demo: экранный HUD отключён — {error}; статус выводится в консоль");
                None
            }
        };
        let mut slots = Vec::with_capacity(HUD_SLOT_COUNT);
        for index in 0..HUD_SLOT_COUNT {
            let atlas_id = index as u32 + 1;
            slots.push(TextSlotState {
                atlas_id,
                text: String::new(),
                font_size: 0.0,
                color: [0; 4],
                shaped: None,
            });
        }
        Self {
            font,
            slots,
            atlases: BTreeMap::new(),
            disabled: false,
        }
    }

    fn ensure(
        &mut self,
        index: usize,
        text: &str,
        font_size: f32,
        color: [u8; 4],
    ) -> Result<(), String> {
        let Some(font) = self.font.as_ref() else {
            return Ok(());
        };
        let Some(state) = self.slots.get(index) else {
            return Err("индекс строки HUD вне диапазона".into());
        };
        let unchanged = state.shaped.is_some()
            && state.text == text
            && state.font_size.to_bits() == font_size.to_bits()
            && state.color == color;
        if unchanged {
            return Ok(());
        }
        let atlas_id = state.atlas_id;
        let request = TextShapeRequest {
            text,
            font_size,
            max_width: None,
            dpi_scale: UI_DPI_SCALE,
            color,
            atlas_max_width: TEXT_ATLAS_MAX_WIDTH,
        };
        let shaped = shape_text(font, &request)
            .map_err(|error| format!("формирование строки HUD: {error}"))?;
        let texture = TextureAsset::new(
            shaped.atlas.width,
            shaped.atlas.height,
            shaped.atlas.texture.rgba8.clone(),
        )
        .map_err(|error| format!("атлас строки HUD: {error}"))?;
        let Some(state) = self.slots.get_mut(index) else {
            return Err("индекс строки HUD вне диапазона".into());
        };
        state.text.clear();
        state.text.push_str(text);
        state.font_size = font_size;
        state.color = color;
        state.shaped = Some(shaped);
        self.atlases.insert(atlas_id, texture);
        Ok(())
    }

    fn draw(
        &mut self,
        renderer: &mut dyn Renderer,
        lines: &[String; HUD_SLOT_COUNT],
    ) -> Result<(), String> {
        if self.disabled || self.font.is_none() {
            return Ok(());
        }
        let mut list = UiDrawList::new();
        let background = Rect::from_pos_size(
            Vec2::new(10.0, 8.0),
            Vec2::new(820.0, 12.0 + HUD_LINE_HEIGHT * HUD_SLOT_COUNT as f32),
        )
        .map_err(|error| format!("фон HUD: {error}"))?;
        list.rect_logical(
            background,
            1.0,
            Color::new(
                HUD_BACKGROUND[0],
                HUD_BACKGROUND[1],
                HUD_BACKGROUND[2],
                HUD_BACKGROUND[3],
            ),
            0,
            UiShader::Rect,
        )
        .map_err(|error| format!("фон HUD: {error}"))?;
        for (index, line) in lines.iter().enumerate() {
            let color = match index {
                0 => HUD_TITLE_COLOR,
                1 => HUD_TEXT_COLOR,
                _ => HUD_HINT_COLOR,
            };
            self.ensure(index, line, HUD_FONT_SIZE, color)?;
            let Some(state) = self.slots.get(index) else {
                continue;
            };
            let Some(shaped) = state.shaped.as_ref() else {
                continue;
            };
            push_shaped_text(
                &mut list,
                shaped,
                state.atlas_id,
                [HUD_MARGIN_X, HUD_TOP + HUD_LINE_HEIGHT * index as f32],
                UI_DPI_SCALE,
            )
            .map_err(|error| format!("отрисовка строки HUD: {error}"))?;
        }
        if let Err(error) = renderer.submit_ui(&list, &self.atlases, [WINDOW_WIDTH, WINDOW_HEIGHT])
        {
            eprintln!("lan_demo: экранный HUD недоступен ({error}); статус остаётся в консоли");
            self.disabled = true;
        }
        Ok(())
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
    last_console_ms: u64,
    last_console_signature: String,
    last_disconnect: Option<DisconnectReason>,
    last_rejection: Option<String>,
    first_snapshot_logged: bool,
    commands: CommandBuffer,
    camera: Camera,
    resources: SceneResources,
    hud: HudText,
}

impl LanDemoApp {
    fn new(role: Role, port: u16) -> Result<Self, String> {
        let resources = SceneResources::new()?;
        let hud = HudText::new();
        let mut camera = Camera::default();
        camera
            .set_perspective(CAMERA_FOV, VIEWPORT_ASPECT, CAMERA_NEAR, CAMERA_FAR)
            .map_err(|error| format!("камера: {error}"))?;
        let local_slot = match &role {
            Role::Host(_) => 0,
            Role::Guest(_) => 1,
        };
        let app = Self {
            role,
            local_slot,
            port,
            start: Instant::now(),
            last_console_ms: 0,
            last_console_signature: String::new(),
            last_disconnect: None,
            last_rejection: None,
            first_snapshot_logged: false,
            commands: CommandBuffer::default(),
            camera,
            resources,
            hud,
        };
        app.print_initial_status();
        Ok(app)
    }

    fn print_initial_status(&self) {
        match &self.role {
            Role::Host(host) => {
                println!(
                    "LAN-демо: РЕЖИМ ХОСТ | адрес {} | имя «{}» | ожидание гостя...",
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
                    "LAN-демо: РЕЖИМ КЛИЕНТ | имя «{}» | прямое подключение к {address}...",
                    guest.config().guest_name
                ),
                None => println!(
                    "LAN-демо: РЕЖИМ КЛИЕНТ | имя «{}» | поиск хоста в LAN (порт {})...",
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

    fn status_lines(&self) -> [String; HUD_SLOT_COUNT] {
        let (title, state) = match &self.role {
            Role::Host(host) => {
                let title = "3Tone LAN — Рыцарь и Котёнок | роль: ХОСТ (Рыцарь)".to_string();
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
                let title = "3Tone LAN — Рыцарь и Котёнок | роль: КЛИЕНТ (Котёнок)".to_string();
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
        [
            title,
            state,
            "WASD / стрелки — движение  •  Пробел — прыжок  •  Esc — выход".to_string(),
        ]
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
                    "LAN {} | тик: {} | пакетов: {} отпр. / {} прин. / {} отброшено | вводов обработано: {}",
                    lines[1],
                    host.tick(),
                    stats.packets_sent,
                    stats.packets_received,
                    stats.packets_dropped,
                    stats.inputs_processed
                )
            }
            Role::Guest(guest) => {
                let stats = guest.stats();
                let tick = guest
                    .latest_snapshot()
                    .map_or_else(|| "—".into(), |snapshot| snapshot.tick.to_string());
                format!(
                    "LAN {} | тик: {tick} | вводов отправлено: {} | снапшотов получено: {} (устаревших: {}) | пакетов: {} отпр. / {} прин.",
                    lines[1], stats.inputs_sent, stats.snapshots_received, stats.stale_snapshots, stats.packets_sent, stats.packets_received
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
            }
        }
    }

    fn print_final_summary(&self) {
        match &self.role {
            Role::Host(host) => {
                let stats = host.stats();
                let (knight, kitten) = self.player_views();
                println!(
                    "LAN-итог [ХОСТ]: тик {}, снапшотов отправлено {}, пакетов {} отпр. / {} прин., вводов обработано {}; Рыцарь ({:.2}, {:.2}, {:.2}), Котёнок ({:.2}, {:.2}, {:.2})",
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
                    kitten.position[2]
                );
            }
            Role::Guest(guest) => {
                let stats = guest.stats();
                let (knight, kitten) = self.player_views();
                println!(
                    "LAN-итог [КЛИЕНТ]: вводов отправлено {}, снапшотов получено {} (устаревших {}), пакетов {} отпр. / {} прин., RTT {:?} мс; Рыцарь ({:.2}, {:.2}, {:.2}), Котёнок ({:.2}, {:.2}, {:.2})",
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
                    kitten.position[2]
                );
            }
        }
    }

    fn update_camera(&mut self) -> Result<(), String> {
        let (knight, kitten) = self.player_views();
        let local = if self.local_slot == 0 { knight } else { kitten };
        let position = local.position;
        let eye = [position[0], position[1] + 4.2, position[2] + 8.8];
        let center = [position[0], position[1] + 0.9, position[2]];
        self.camera
            .look_at(eye, center, [0.0, 1.0, 0.0])
            .map_err(|error| format!("камера: {error}"))
    }

    fn record_frame(&mut self) -> Result<(), String> {
        let (knight, kitten) = self.player_views();
        let knight_model = pose_matrix(knight.position, knight.yaw)?;
        let kitten_model = pose_matrix(kitten.position, kitten.yaw)?;
        let view = *self.camera.view();
        let projection = *self.camera.projection();
        let floor_indices = index_count(&self.resources.floor_mesh)?;
        let knight_indices = index_count(&self.resources.knight_mesh)?;
        let kitten_indices = index_count(&self.resources.kitten_mesh)?;
        let frame_indices = index_count(&self.resources.frame_mesh)?;
        let handles = &self.resources.handles;
        let lighting = RenderLighting {
            ambient: [0.38, 0.40, 0.46],
            ..RenderLighting::default()
        };
        self.commands.begin().map_err(|error| error.to_string())?;
        push_command(
            &mut self.commands,
            DrawCommand::Clear {
                color: [0.055, 0.07, 0.11, 1.0],
                depth: 1.0,
            },
        )?;
        push_command(&mut self.commands, DrawCommand::SetLighting(lighting))?;
        push_command(
            &mut self.commands,
            DrawCommand::SetCamera { view, projection },
        )?;
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh: handles.floor_mesh,
                material: handles.floor_material,
                model: identity(),
                index_count: floor_indices,
            },
        )?;
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh: handles.frame_mesh,
                material: handles.frame_material,
                model: identity(),
                index_count: frame_indices,
            },
        )?;
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh: handles.knight_mesh,
                material: handles.knight_material,
                model: knight_model,
                index_count: knight_indices,
            },
        )?;
        push_command(
            &mut self.commands,
            DrawCommand::DrawIndexed {
                mesh: handles.kitten_mesh,
                material: handles.kitten_material,
                model: kitten_model,
                index_count: kitten_indices,
            },
        )?;
        self.commands.end().map_err(|error| error.to_string())?;
        Ok(())
    }
}

impl GameApplication for LanDemoApp {
    fn on_init(&mut self) -> Result<(), String> {
        println!("LAN-демо: управление — WASD/стрелки (движение), Пробел (прыжок), Esc (выход)");
        Ok(())
    }

    fn on_update(&mut self, delta_seconds: f32, input: &InputSnapshot) -> Result<(), String> {
        let dt = if delta_seconds.is_finite() && delta_seconds > 0.0 {
            delta_seconds.min(MAX_FRAME_DELTA as f32)
        } else {
            0.0
        };
        let now_ms = u64::try_from(self.start.elapsed().as_millis()).unwrap_or(u64::MAX);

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
            println!("LAN-демо: выход по Esc");
            std::process::exit(0);
        }

        let movement = movement_from_snapshot(input);
        let events = match &mut self.role {
            Role::Host(host) => {
                host.set_host_input(movement);
                host.advance(f64::from(dt), now_ms)
                    .map_err(|error| format!("сетевая ошибка хоста: {error}"))?
            }
            Role::Guest(guest) => {
                guest.set_local_input(movement);
                guest
                    .advance(f64::from(dt), now_ms)
                    .map_err(|error| format!("сетевая ошибка клиента: {error}"))?
            }
        };
        self.handle_events(events);
        self.update_camera()?;

        let signature = self.state_key();
        let status_changed = signature != self.last_console_signature;
        if status_changed || now_ms.saturating_sub(self.last_console_ms) >= CONSOLE_INTERVAL_MS {
            println!("{}", self.console_status());
            self.last_console_signature = signature;
            self.last_console_ms = now_ms;
        }
        Ok(())
    }

    fn on_render(&mut self, renderer: &mut dyn Renderer) -> Result<(), String> {
        self.resources.upload(renderer)?;
        self.record_frame()?;
        renderer.submit(self.commands.commands())?;
        let lines = self.status_lines();
        self.hud.draw(renderer, &lines)?;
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
        println!("LAN-демо: сессия закрыта");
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
    let (role, port) = create_session(mode)?;
    let mut app = LanDemoApp::new(role, port)?;
    let native = platform();
    let (window, graphics) = native
        .create_render_target(WINDOW_TITLE, WINDOW_WIDTH, WINDOW_HEIGHT)
        .map_err(|error| format!("не удалось открыть окно/OpenGL: {error}"))?;
    let mut host = NativeHost::new(window, graphics).map_err(|error| error.to_string())?;
    if let Ok(value) = std::env::var("THREETONE_LAN_DEMO_MAX_FRAMES") {
        let frames = value
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("THREETONE_LAN_DEMO_MAX_FRAMES: некорректное число «{value}»"))?;
        host.set_max_frames(frames)
            .map_err(|error| format!("ограничение кадров: {error}"))?;
    }
    host.run(&mut app).map_err(|error| error.to_string())
}

fn main() {
    if let Err(error) = run_demo() {
        eprintln!("ошибка lan_demo: {error}");
        std::process::exit(1);
    }
}
