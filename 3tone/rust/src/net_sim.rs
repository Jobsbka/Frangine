use std::collections::VecDeque;
use std::fmt;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use crate::net::{
    simulate_player_step_with_world, InMemoryNetwork, InMemoryTransport, MoveInput, NetError,
    NetTransport, PlayerState, Snapshot, GUEST_SLOT, HOST_SLOT, MAX_DATAGRAM_SIZE, MAX_PLAYERS,
};

/// Ошибка клиентского предсказания/интерполяции (NET-002).
#[derive(Clone, Debug, PartialEq)]
pub enum NetSimError {
    /// Некорректная конфигурация.
    InvalidConfig(&'static str),
    /// Некорректный шаг времени (NaN/Inf/отрицательный/слишком большой).
    InvalidDelta,
    /// Некорректный слот игрока.
    InvalidSlot(u8),
    /// Снимок не содержит состояния для нужного слота.
    MissingPlayerState {
        /// Missing player slot.
        slot: u8,
    },
    /// Некорректный снимок/вход (NaN/Inf/невалидные поля).
    InvalidSnapshot(&'static str),
    /// История неподтверждённых вводов переполнена.
    HistoryOverflow {
        /// Configured maximum pending input count.
        capacity: usize,
    },
    /// Снимок слишком старый для текущей истории/состояния.
    StaleSnapshot,
}

impl fmt::Display for NetSimError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(what) => {
                write!(f, "некорректная конфигурация предсказания: {what}")
            }
            Self::InvalidDelta => {
                f.write_str("некорректный шаг времени: требуется конечное неотрицательное число")
            }
            Self::InvalidSlot(slot) => {
                write!(f, "недопустимый слот игрока {slot} (допустимы 0 и 1)")
            }
            Self::MissingPlayerState { slot } => {
                write!(f, "в снимке нет состояния игрока для слота {slot}")
            }
            Self::InvalidSnapshot(what) => write!(f, "некорректный снимок состояния: {what}"),
            Self::HistoryOverflow { capacity } => {
                write!(f, "история вводов переполнена (лимит {capacity})")
            }
            Self::StaleSnapshot => f.write_str("снимок слишком старый для reconciliation"),
        }
    }
}

impl std::error::Error for NetSimError {}

fn validate_dt(dt_seconds: f32) -> Result<(), NetSimError> {
    if !dt_seconds.is_finite() || !(0.0..=1.0).contains(&dt_seconds) {
        return Err(NetSimError::InvalidDelta);
    }
    Ok(())
}

fn validate_non_negative_finite(value: f32, _what: &'static str) -> Result<(), NetSimError> {
    if !value.is_finite() || value < 0.0 {
        return Err(NetSimError::InvalidConfig(
            "ожидалось конечное неотрицательное число",
        ));
    }
    Ok(())
}

fn validate_position(position: [f32; 3]) -> Result<(), NetSimError> {
    for value in position {
        if !value.is_finite() {
            return Err(NetSimError::InvalidSnapshot("позиция содержит NaN/Inf"));
        }
    }
    Ok(())
}

fn validate_player_state(
    state: &PlayerState,
    expected_slot: Option<u8>,
) -> Result<(), NetSimError> {
    if state.slot >= MAX_PLAYERS {
        return Err(NetSimError::InvalidSlot(state.slot));
    }
    if let Some(slot) = expected_slot {
        if state.slot != slot {
            return Err(NetSimError::InvalidSnapshot(
                "слот игрока в снимке не совпадает",
            ));
        }
    }
    validate_position(state.position)?;
    if !state.velocity_y.is_finite() {
        return Err(NetSimError::InvalidSnapshot("velocity_y содержит NaN/Inf"));
    }
    if !state.yaw.is_finite() {
        return Err(NetSimError::InvalidSnapshot("yaw содержит NaN/Inf"));
    }
    Ok(())
}

fn sequence_is_newer_u16(candidate: u16, reference: u16) -> bool {
    let difference = candidate.wrapping_sub(reference);
    difference != 0 && difference < 0x8000
}

fn tick_is_newer_u32(candidate: u32, reference: u32) -> bool {
    let difference = candidate.wrapping_sub(reference);
    difference != 0 && difference < 0x8000_0000
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

fn distance_sq(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn remote_state(kind: RemoteSampleKind, state: PlayerState, source_tick: u32) -> RemoteState {
    RemoteState {
        kind,
        slot: state.slot,
        position: state.position,
        velocity_y: state.velocity_y,
        yaw: state.yaw,
        grounded: state.grounded,
        source_tick,
    }
}

fn default_spawn(slot: u8) -> PlayerState {
    let x = if slot == HOST_SLOT { -1.5 } else { 1.5 };
    PlayerState {
        slot,
        position: [x, 0.0, 0.0],
        velocity_y: 0.0,
        yaw: 0.0,
        grounded: true,
    }
}

/// Конфигурация клиентского предсказания.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PredictionConfig {
    /// Слот локального игрока (0=хост/рыцарь, 1=гость/котёнок).
    pub local_slot: u8,
    /// Максимум неподтверждённых вводов в истории.
    pub max_pending_inputs: usize,
    /// Допуск расхождения позиции (метры), ниже которого reconciliation не нужен.
    pub snap_tolerance: f32,
    /// Дистанция (метры), выше которой ошибка исправляется мгновенным снапом.
    pub hard_snap_distance: f32,
    /// Сглаживание коррекции: 0 = мгновенно к пересимулированному состоянию, 1 = оставить старое.
    pub correction_smoothing: f32,
    /// Максимум шагов пересимуляции за один снапшот (защита от деградации).
    pub max_reconcile_steps: usize,
}

impl Default for PredictionConfig {
    fn default() -> Self {
        Self {
            local_slot: GUEST_SLOT,
            max_pending_inputs: 256,
            snap_tolerance: 0.01,
            hard_snap_distance: 2.0,
            correction_smoothing: 0.0,
            max_reconcile_steps: 512,
        }
    }
}

impl PredictionConfig {
    /// Validate slot, history limits, tolerances, smoothing, and replay limit.
    pub fn validate(&self) -> Result<(), NetSimError> {
        if self.local_slot >= MAX_PLAYERS {
            return Err(NetSimError::InvalidSlot(self.local_slot));
        }
        if self.max_pending_inputs == 0 || self.max_pending_inputs > 4096 {
            return Err(NetSimError::InvalidConfig(
                "max_pending_inputs должен быть в диапазоне 1..=4096",
            ));
        }
        validate_non_negative_finite(self.snap_tolerance, "snap_tolerance")?;
        validate_non_negative_finite(self.hard_snap_distance, "hard_snap_distance")?;
        if !self.correction_smoothing.is_finite()
            || !(0.0..=1.0).contains(&self.correction_smoothing)
        {
            return Err(NetSimError::InvalidConfig(
                "correction_smoothing должен быть конечным числом в диапазоне 0..=1",
            ));
        }
        if self.hard_snap_distance < self.snap_tolerance {
            return Err(NetSimError::InvalidConfig(
                "hard_snap_distance не может быть меньше snap_tolerance",
            ));
        }
        if self.max_reconcile_steps == 0 || self.max_reconcile_steps > 8192 {
            return Err(NetSimError::InvalidConfig(
                "max_reconcile_steps должен быть в диапазоне 1..=8192",
            ));
        }
        Ok(())
    }
}

/// Результат применения авторитетного снимка.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReconciliationKind {
    /// Снимок совпал с предсказанием (или расхождение в допуске).
    Matched,
    /// Была выполнена пересимуляция неподтверждённых вводов.
    Reconciled,
    /// Состояние снапнуто (слишком большое расхождение/телепорт/сброс).
    Snapped,
    /// Снимок устарел и был проигнорирован.
    IgnoredStale,
}

/// Детали reconciliation для HUD/отладки.
#[derive(Clone, Debug, PartialEq)]
pub struct ReconciliationResult {
    /// Outcome kind of applying the authoritative snapshot.
    pub kind: ReconciliationKind,
    /// Last acknowledged input sequence number.
    pub acked_seq: u16,
    /// Authoritative snapshot tick.
    pub snapshot_tick: u32,
    /// Position error before reconciliation in metres.
    pub position_error: f32,
    /// Number of unacknowledged inputs replayed during reconciliation.
    pub replayed_inputs: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct PendingInput {
    seq: u16,
    input: MoveInput,
}

/// Счётчики предсказания/реконсиляции.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PredictionStats {
    /// Number of predicted simulation ticks.
    pub predicted_ticks: u64,
    /// Number of inputs pushed into the pending history.
    pub pushed_inputs: u64,
    /// Number of snapshots applied.
    pub applied_snapshots: u64,
    /// Number of stale snapshots ignored.
    pub stale_snapshots: u64,
    /// Number of reconciliation passes performed.
    pub reconciliations: u64,
    /// Number of hard snaps performed.
    pub snaps: u64,
    /// Total inputs replayed during reconciliation.
    pub replayed_inputs: u64,
    /// Number of input history overflow events.
    pub input_history_overflows: u64,
}

/// Предсказанное состояние локального игрока.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictedState {
    /// Local player slot.
    pub slot: u8,
    /// Current predicted tick.
    pub tick: u32,
    /// Predicted position in metres.
    pub position: [f32; 3],
    /// Predicted vertical velocity in metres per second.
    pub velocity_y: f32,
    /// Predicted yaw in radians.
    pub yaw: f32,
    /// Whether the player is grounded.
    pub grounded: bool,
    /// Last acknowledged input sequence number.
    pub last_acked_input_seq: u16,
    /// Last locally sent input sequence number.
    pub last_input_seq: u16,
}

impl PredictedState {
    fn from_player(
        player: &PlayerState,
        tick: u32,
        last_acked_input_seq: u16,
        last_input_seq: u16,
    ) -> Self {
        Self {
            slot: player.slot,
            tick,
            position: player.position,
            velocity_y: player.velocity_y,
            yaw: player.yaw,
            grounded: player.grounded,
            last_acked_input_seq,
            last_input_seq,
        }
    }
}

/// Клиентский предиктор локального игрока (NET-002).
#[derive(Clone, Debug)]
pub struct ClientPredictor {
    config: PredictionConfig,
    state: PlayerState,
    previous_jump: bool,
    tick: u32,
    last_input: MoveInput,
    last_input_seq: u16,
    has_input_seq: bool,
    last_acked_input_seq: u16,
    last_snapshot_tick: Option<u32>,
    pending_inputs: VecDeque<PendingInput>,
    stats: PredictionStats,
    world_colliders: Vec<crate::net::WorldCollider>,
    ground_query: Option<crate::net::GroundQuery>,
}

impl ClientPredictor {
    /// Validate configuration and create a predictor at the default spawn.
    pub fn new(config: PredictionConfig) -> Result<Self, NetSimError> {
        config.validate()?;
        let slot = config.local_slot;
        Ok(Self {
            config,
            state: default_spawn(slot),
            previous_jump: false,
            tick: 0,
            last_input: MoveInput::NEUTRAL,
            last_input_seq: 0,
            has_input_seq: false,
            last_acked_input_seq: 0,
            last_snapshot_tick: None,
            pending_inputs: VecDeque::with_capacity(config.max_pending_inputs),
            stats: PredictionStats::default(),
            world_colliders: Vec::new(),
            ground_query: None,
        })
    }

    #[must_use]
    /// Return the active prediction configuration.
    pub fn config(&self) -> PredictionConfig {
        self.config
    }

    #[must_use]
    /// Return prediction traffic counters.
    pub fn stats(&self) -> PredictionStats {
        self.stats
    }

    #[must_use]
    /// Return the current predicted local state.
    pub fn predicted_state(&self) -> PredictedState {
        PredictedState::from_player(
            &self.state,
            self.tick,
            self.last_acked_input_seq,
            self.last_input_seq,
        )
    }

    #[must_use]
    /// Number of pending unacknowledged inputs.
    pub fn pending_input_len(&self) -> usize {
        self.pending_inputs.len()
    }

    /// Сброс в известное авторитетное состояние (например, после телепорта/ресинхронизации).
    pub fn reset_to_player(
        &mut self,
        player: &PlayerState,
        tick: u32,
        last_acked_input_seq: u16,
    ) -> Result<(), NetSimError> {
        validate_player_state(player, Some(self.config.local_slot))?;
        self.state = *player;
        self.previous_jump = false;
        self.tick = tick;
        self.last_input = MoveInput::NEUTRAL;
        self.last_input_seq = last_acked_input_seq;
        self.has_input_seq = false;
        self.last_acked_input_seq = last_acked_input_seq;
        self.last_snapshot_tick = Some(tick);
        self.pending_inputs.clear();
        Ok(())
    }

    /// Запомнить локальный ввод с последовательным номером.
    ///
    /// Ввод сохраняется в истории для reconciliation. Дубликаты/старые sequence игнорируются.
    pub fn push_input(&mut self, seq: u16, input: MoveInput) -> Result<(), NetSimError> {
        // MoveInput уже валиден по конструкции; дополнительная защита от неинициализированных данных не нужна.
        if self.has_input_seq && !sequence_is_newer_u16(seq, self.last_input_seq) {
            // Повтор/старый пакет: не ломаем историю, но обновляем текущий input только для exact duplicate.
            if seq == self.last_input_seq {
                self.last_input = input;
            }
            return Ok(());
        }
        if self.pending_inputs.len() >= self.config.max_pending_inputs {
            // Переполнение истории делает честную reconciliation невозможной: сбрасываем историю,
            // сигнализируем ошибку, но не портим текущее предсказанное состояние.
            self.pending_inputs.clear();
            self.stats.input_history_overflows += 1;
            return Err(NetSimError::HistoryOverflow {
                capacity: self.config.max_pending_inputs,
            });
        }
        self.pending_inputs.push_back(PendingInput { seq, input });
        self.last_input = input;
        self.last_input_seq = seq;
        self.has_input_seq = true;
        self.stats.pushed_inputs += 1;
        Ok(())
    }

    /// Заменить геометрию коллизий для детерминированного предсказания.
    pub fn set_world_colliders(&mut self, colliders: Vec<crate::net::WorldCollider>) {
        self.world_colliders = colliders;
    }

    /// Задать terrain ground query (высота/проходимость) для детерминированного предсказания.
    pub fn set_ground_query(&mut self, query: Option<crate::net::GroundQuery>) {
        self.ground_query = query;
    }

    /// Выполнить один фиксированный тик предсказания с последним локальным вводом.
    pub fn predict(&mut self, dt_seconds: f32) -> Result<PredictedState, NetSimError> {
        validate_dt(dt_seconds)?;
        // Симуляция использует фиксированный TICK_SECONDS как у хоста (NET-001).
        let _ = dt_seconds;
        simulate_player_step_with_world(
            &mut self.state,
            self.last_input,
            &mut self.previous_jump,
            &self.world_colliders,
            self.ground_query,
        );
        self.tick = self.tick.wrapping_add(1);
        self.stats.predicted_ticks += 1;
        Ok(self.predicted_state())
    }

    fn snap_to_authoritative(
        &mut self,
        auth: PlayerState,
        acked_seq: u16,
        snapshot_tick: u32,
        replayed: usize,
    ) -> ReconciliationResult {
        self.pending_inputs.clear();
        self.state = auth;
        self.previous_jump = false;
        self.last_acked_input_seq = acked_seq;
        self.last_snapshot_tick = Some(snapshot_tick);
        self.stats.applied_snapshots += 1;
        self.stats.snaps += 1;
        self.stats.replayed_inputs += replayed as u64;
        ReconciliationResult {
            kind: ReconciliationKind::Snapped,
            acked_seq,
            snapshot_tick,
            position_error: 0.0,
            replayed_inputs: replayed,
        }
    }

    fn replay_pending(&self, auth: &PlayerState, acked_seq: u16) -> (PlayerState, bool, usize) {
        let mut replay_state = *auth;
        let mut replay_jump = false;
        let mut replayed = 0_usize;
        for pending in &self.pending_inputs {
            if sequence_is_newer_u16(pending.seq, acked_seq) {
                simulate_player_step_with_world(
                    &mut replay_state,
                    pending.input,
                    &mut replay_jump,
                    &self.world_colliders,
                    self.ground_query,
                );
                replayed += 1;
            }
        }
        (replay_state, replay_jump, replayed)
    }

    fn reconcile_replay(
        &mut self,
        replay_state: PlayerState,
        replay_jump: bool,
        error: f32,
    ) -> ReconciliationKind {
        if error <= self.config.snap_tolerance {
            self.state.yaw = replay_state.yaw;
            self.state.velocity_y = replay_state.velocity_y;
            self.state.grounded = replay_state.grounded;
            return ReconciliationKind::Matched;
        }
        if error >= self.config.hard_snap_distance || self.config.correction_smoothing <= 0.0 {
            self.state = replay_state;
            self.previous_jump = replay_jump;
            return ReconciliationKind::Snapped;
        }
        let smoothing = self.config.correction_smoothing.clamp(0.0, 1.0);
        self.state.velocity_y = replay_state.velocity_y;
        self.state.yaw = replay_state.yaw;
        self.state.grounded = replay_state.grounded;
        self.state.position[0] = lerp(replay_state.position[0], self.state.position[0], smoothing);
        self.state.position[1] = lerp(replay_state.position[1], self.state.position[1], smoothing);
        self.state.position[2] = lerp(replay_state.position[2], self.state.position[2], smoothing);
        self.previous_jump = replay_jump;
        ReconciliationKind::Reconciled
    }
    /// Применить авторитетный снимок для локального слота и выполнить reconciliation.
    pub fn apply_snapshot(
        &mut self,
        snapshot: &Snapshot,
    ) -> Result<ReconciliationResult, NetSimError> {
        if snapshot.players.is_empty() || snapshot.players.len() > usize::from(MAX_PLAYERS) {
            return Err(NetSimError::InvalidSnapshot("недопустимое число игроков"));
        }
        let mut authoritative: Option<PlayerState> = None;
        for player in &snapshot.players {
            validate_player_state(player, None)?;
            if player.slot == self.config.local_slot {
                authoritative = Some(*player);
            }
        }
        let auth = authoritative.ok_or(NetSimError::MissingPlayerState {
            slot: self.config.local_slot,
        })?;

        if let Some(last_tick) = self.last_snapshot_tick {
            if !tick_is_newer_u32(snapshot.tick, last_tick) {
                self.stats.stale_snapshots += 1;
                return Ok(ReconciliationResult {
                    kind: ReconciliationKind::IgnoredStale,
                    acked_seq: snapshot.last_input_seq,
                    snapshot_tick: snapshot.tick,
                    position_error: 0.0,
                    replayed_inputs: 0,
                });
            }
        }

        let acked_seq = snapshot.last_input_seq;
        self.prune_acked_inputs(acked_seq);

        if self.has_input_seq
            && !self.pending_inputs.is_empty()
            && sequence_is_newer_u16(acked_seq, self.last_input_seq)
        {
            let _ = self.snap_to_authoritative(auth, acked_seq, snapshot.tick, 0);
            return Err(NetSimError::StaleSnapshot);
        }
        if self.pending_inputs.len() > self.config.max_reconcile_steps {
            return Ok(self.snap_to_authoritative(auth, acked_seq, snapshot.tick, 0));
        }

        let (replay_state, replay_jump, replayed) = self.replay_pending(&auth, acked_seq);
        let error = distance_sq(self.state.position, replay_state.position).sqrt();
        let kind = self.reconcile_replay(replay_state, replay_jump, error);

        self.last_acked_input_seq = acked_seq;
        self.last_snapshot_tick = Some(snapshot.tick);
        self.stats.applied_snapshots += 1;
        self.stats.replayed_inputs += replayed as u64;
        match kind {
            ReconciliationKind::Matched | ReconciliationKind::IgnoredStale => {}
            ReconciliationKind::Reconciled => self.stats.reconciliations += 1,
            ReconciliationKind::Snapped => self.stats.snaps += 1,
        }

        Ok(ReconciliationResult {
            kind,
            acked_seq,
            snapshot_tick: snapshot.tick,
            position_error: error,
            replayed_inputs: replayed,
        })
    }

    fn prune_acked_inputs(&mut self, acked_seq: u16) {
        while let Some(front) = self.pending_inputs.front() {
            let seq = front.seq;
            let is_acked = seq == acked_seq || !sequence_is_newer_u16(seq, acked_seq);
            if is_acked {
                self.pending_inputs.pop_front();
            } else {
                break;
            }
        }
    }
}

/// Псевдоним, запрошенный в NET-002.
pub type NetPredictor = ClientPredictor;

/// Сэмпл удалённого игрока для интерполяции.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RemoteSample {
    /// Snapshot tick that produced the sample.
    pub tick: u32,
    /// Local receive time in milliseconds.
    pub received_at_ms: u64,
    /// Replicated player state.
    pub state: PlayerState,
}

/// Конфигурация интерполяции/экстраполяции удалённого игрока.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RemoteInterpConfig {
    /// Слот удалённого игрока.
    pub remote_slot: u8,
    /// Задержка интерполяции (мс) для сглаживания джиттера.
    pub interpolation_delay_ms: u64,
    /// Максимум экстраполяции вперёд (мс).
    pub max_extrapolation_ms: u64,
    /// Максимальный размер буфера снапшотов.
    pub max_samples: usize,
    /// Ограничение скорости экстраполяции (м/с).
    pub max_extrapolation_speed: f32,
    /// Дистанция телепорта: выше неё состояние снапается без интерполяции.
    pub teleport_distance: f32,
}

impl Default for RemoteInterpConfig {
    fn default() -> Self {
        Self {
            remote_slot: HOST_SLOT,
            interpolation_delay_ms: 100,
            max_extrapolation_ms: 250,
            max_samples: 64,
            max_extrapolation_speed: 20.0,
            teleport_distance: 3.0,
        }
    }
}

impl RemoteInterpConfig {
    /// Validate remote slot, buffer size, delays, speed limit, and teleport distance.
    pub fn validate(&self) -> Result<(), NetSimError> {
        if self.remote_slot >= MAX_PLAYERS {
            return Err(NetSimError::InvalidSlot(self.remote_slot));
        }
        if self.max_samples < 2 || self.max_samples > 1024 {
            return Err(NetSimError::InvalidConfig(
                "max_samples должен быть в диапазоне 2..=1024",
            ));
        }
        validate_non_negative_finite(self.max_extrapolation_speed, "max_extrapolation_speed")?;
        validate_non_negative_finite(self.teleport_distance, "teleport_distance")?;
        if self.max_extrapolation_ms > 10_000 {
            return Err(NetSimError::InvalidConfig(
                "max_extrapolation_ms не должен превышать 10000",
            ));
        }
        if self.interpolation_delay_ms > 10_000 {
            return Err(NetSimError::InvalidConfig(
                "interpolation_delay_ms не должен превышать 10000",
            ));
        }
        Ok(())
    }
}

/// Результат выборки удалённого состояния.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemoteSampleKind {
    /// Недостаточно данных, возвращено последнее/начальное состояние.
    Snapshot,
    /// Интерполяция между двумя снапшотами.
    Interpolated,
    /// Экстраполяция вперёд от последнего снапшота.
    Extrapolated,
    /// Телепорт/снап (слишком большая дистанция или разрыв).
    Snapped,
}

/// Интерполированное/экстраполированное состояние удалённого игрока.
#[derive(Clone, Debug, PartialEq)]
pub struct RemoteState {
    /// Sample kind describing how the state was computed.
    pub kind: RemoteSampleKind,
    /// Remote player slot.
    pub slot: u8,
    /// Remote position in metres.
    pub position: [f32; 3],
    /// Remote vertical velocity in metres per second.
    pub velocity_y: f32,
    /// Remote yaw in radians.
    pub yaw: f32,
    /// Whether the remote player is grounded.
    pub grounded: bool,
    /// Source snapshot tick used for the sample.
    pub source_tick: u32,
}

/// Счётчики интерполяции.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct InterpolationStats {
    /// Number of snapshots pushed into the buffer.
    pub pushed_snapshots: u64,
    /// Number of stale or duplicate snapshots ignored.
    pub stale_snapshots: u64,
    /// Number of interpolated samples produced.
    pub interpolated_samples: u64,
    /// Number of extrapolated samples produced.
    pub extrapolated_samples: u64,
    /// Number of snapped samples produced.
    pub snapped_samples: u64,
    /// Number of underflow samples with insufficient data.
    pub underflow_samples: u64,
}

/// Буфер интерполяции/экстраполяции удалённого игрока.
#[derive(Clone, Debug)]
pub struct RemoteInterpolator {
    config: RemoteInterpConfig,
    samples: Vec<RemoteSample>,
    latest_tick: Option<u32>,
    stats: InterpolationStats,
}

impl RemoteInterpolator {
    /// Validate configuration and create an empty interpolator.
    pub fn new(config: RemoteInterpConfig) -> Result<Self, NetSimError> {
        config.validate()?;
        let samples = Vec::with_capacity(config.max_samples);
        Ok(Self {
            config,
            samples,
            latest_tick: None,
            stats: InterpolationStats::default(),
        })
    }

    #[must_use]
    /// Return the active interpolation configuration.
    pub fn config(&self) -> RemoteInterpConfig {
        self.config
    }

    #[must_use]
    /// Return interpolation counters.
    pub fn stats(&self) -> InterpolationStats {
        self.stats
    }

    #[must_use]
    /// Number of buffered snapshots.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    #[must_use]
    /// Whether the snapshot buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// Clear buffered snapshots and reset the latest tick.
    pub fn clear(&mut self) {
        self.samples.clear();
        self.latest_tick = None;
    }

    /// Добавить авторитетный снимок удалённого слота.
    pub fn push_snapshot(
        &mut self,
        snapshot: &Snapshot,
        received_at_ms: u64,
    ) -> Result<(), NetSimError> {
        if snapshot.players.is_empty() || snapshot.players.len() > usize::from(MAX_PLAYERS) {
            return Err(NetSimError::InvalidSnapshot("недопустимое число игроков"));
        }
        let mut found = None;
        for player in &snapshot.players {
            validate_player_state(player, None)?;
            if player.slot == self.config.remote_slot {
                found = Some(*player);
            }
        }
        let state = found.ok_or(NetSimError::MissingPlayerState {
            slot: self.config.remote_slot,
        })?;
        if let Some(last_tick) = self.latest_tick {
            if !tick_is_newer_u32(snapshot.tick, last_tick) {
                self.stats.stale_snapshots += 1;
                return Ok(());
            }
        }

        // Телепорт/разрыв: если дистанция слишком большая, очищаем старый буфер.
        if let Some(last) = self.samples.last() {
            let dist = distance_sq(last.state.position, state.position).sqrt();
            if dist > self.config.teleport_distance {
                self.samples.clear();
            }
        }

        let sample = RemoteSample {
            tick: snapshot.tick,
            received_at_ms,
            state,
        };
        if self.samples.len() >= self.config.max_samples {
            // Удаляем самый старый элемент без реаллокации буфера.
            self.samples.remove(0);
        }
        // Поддерживаем порядок по тику.
        let insert_at = self
            .samples
            .iter()
            .position(|existing| tick_is_newer_u32(existing.tick, sample.tick))
            .unwrap_or(self.samples.len());
        self.samples.insert(insert_at, sample);
        if self.samples.len() > self.config.max_samples {
            let overflow = self.samples.len() - self.config.max_samples;
            self.samples.drain(0..overflow);
        }
        self.latest_tick = Some(snapshot.tick);
        self.stats.pushed_snapshots += 1;
        Ok(())
    }

    /// Получить состояние удалённого игрока на момент `now_ms`.
    pub fn sample(&mut self, now_ms: u64) -> Option<RemoteState> {
        if self.samples.is_empty() {
            return None;
        }
        let render_time = now_ms.saturating_sub(self.config.interpolation_delay_ms);
        let mut older_index: Option<usize> = None;
        let mut newer_index: Option<usize> = None;
        for index in 0..self.samples.len() {
            let t = self.samples[index].received_at_ms;
            if t <= render_time {
                older_index = Some(index);
            }
            if t >= render_time {
                newer_index = Some(index);
                break;
            }
        }

        if let (Some(i0), Some(i1)) = (older_index, newer_index) {
            let state = if i0 == i1 {
                remote_state(
                    RemoteSampleKind::Interpolated,
                    self.samples[i0].state,
                    self.samples[i0].tick,
                )
            } else {
                self.interpolate_pair(self.samples[i0], self.samples[i1], render_time)
            };
            if state.kind == RemoteSampleKind::Snapped {
                self.stats.snapped_samples += 1;
            } else {
                self.stats.interpolated_samples += 1;
            }
            return Some(state);
        }

        if newer_index.is_some() && older_index.is_none() {
            let first = self.samples[0];
            self.stats.underflow_samples += 1;
            return Some(remote_state(
                RemoteSampleKind::Snapshot,
                first.state,
                first.tick,
            ));
        }

        let last = *self.samples.last()?;
        let elapsed_ms = render_time.saturating_sub(last.received_at_ms);
        if elapsed_ms == 0 {
            self.stats.interpolated_samples += 1;
            return Some(remote_state(
                RemoteSampleKind::Interpolated,
                last.state,
                last.tick,
            ));
        }
        let (state, clamped) = self.extrapolate_sample(last, render_time);
        if clamped {
            self.stats.snapped_samples += 1;
        } else {
            self.stats.extrapolated_samples += 1;
        }
        Some(state)
    }

    fn interpolate_pair(&self, a: RemoteSample, b: RemoteSample, render_time: u64) -> RemoteState {
        let dist = distance_sq(a.state.position, b.state.position).sqrt();
        if dist > self.config.teleport_distance {
            return remote_state(RemoteSampleKind::Snapped, b.state, b.tick);
        }
        let span = b.received_at_ms.saturating_sub(a.received_at_ms);
        let t = if span == 0 {
            1.0
        } else {
            ((render_time.saturating_sub(a.received_at_ms)) as f32 / span as f32).clamp(0.0, 1.0)
        };
        let state = PlayerState {
            slot: b.state.slot,
            position: [
                lerp(a.state.position[0], b.state.position[0], t),
                lerp(a.state.position[1], b.state.position[1], t),
                lerp(a.state.position[2], b.state.position[2], t),
            ],
            velocity_y: lerp(a.state.velocity_y, b.state.velocity_y, t),
            yaw: lerp(a.state.yaw, b.state.yaw, t),
            grounded: if t < 0.5 {
                a.state.grounded
            } else {
                b.state.grounded
            },
        };
        remote_state(RemoteSampleKind::Interpolated, state, b.tick)
    }

    fn extrapolate_sample(&self, last: RemoteSample, render_time: u64) -> (RemoteState, bool) {
        let max_ms = self.config.max_extrapolation_ms;
        let elapsed_ms = render_time.saturating_sub(last.received_at_ms);
        let dt = elapsed_ms.min(max_ms) as f32 / 1000.0;
        let mut vx = 0.0_f32;
        let mut vz = 0.0_f32;
        if self.samples.len() >= 2 {
            let prev = self.samples[self.samples.len() - 2];
            let dt_s = (last.received_at_ms.saturating_sub(prev.received_at_ms)) as f32 / 1000.0;
            if dt_s > 0.000_1 {
                vx = (last.state.position[0] - prev.state.position[0]) / dt_s;
                vz = (last.state.position[2] - prev.state.position[2]) / dt_s;
            }
        }
        let speed = (vx * vx + vz * vz).sqrt();
        let max_speed = self.config.max_extrapolation_speed;
        if speed > max_speed && speed > 0.0 {
            let scale = max_speed / speed;
            vx *= scale;
            vz *= scale;
        }
        let mut pos = last.state.position;
        pos[0] += vx * dt;
        pos[2] += vz * dt;
        if last.state.grounded {
            pos[1] = 0.0;
        } else {
            pos[1] = (last.state.position[1] + last.state.velocity_y * dt).max(0.0);
        }
        let state = PlayerState {
            slot: last.state.slot,
            position: pos,
            velocity_y: if last.state.grounded {
                0.0
            } else {
                last.state.velocity_y
            },
            yaw: last.state.yaw,
            grounded: last.state.grounded || pos[1] <= 0.0,
        };
        (
            remote_state(RemoteSampleKind::Extrapolated, state, last.tick),
            elapsed_ms > max_ms,
        )
    }
}

/// Deterministic network simulation configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SimConfig {
    /// Base one-way latency in milliseconds.
    pub latency_ms: u64,
    /// Deterministic jitter range `[0, jitter_ms]`.
    pub jitter_ms: u64,
    /// Packet loss probability in permille `(0..=1000)`.
    pub loss_permille: u16,
    /// Packet duplicate probability in permille `(0..=1000)`.
    pub duplicate_permille: u16,
    /// Seed for deterministic jitter/loss/duplicate decisions.
    pub seed: u64,
}

impl Default for SimConfig {
    fn default() -> Self {
        Self {
            latency_ms: 0,
            jitter_ms: 0,
            loss_permille: 0,
            duplicate_permille: 0,
            seed: 1,
        }
    }
}

impl SimConfig {
    /// Validate limits/ranges.
    pub fn validate(&self) -> Result<(), NetSimError> {
        if self.loss_permille > 1000 || self.duplicate_permille > 1000 {
            return Err(NetSimError::InvalidConfig(
                "loss/duplicate permille must be <= 1000",
            ));
        }
        if self.jitter_ms > 10_000 || self.latency_ms > 60_000 {
            return Err(NetSimError::InvalidConfig(
                "latency/jitter out of supported range",
            ));
        }
        if self.seed == 0 {
            return Err(NetSimError::InvalidConfig("seed must not be 0"));
        }
        Ok(())
    }
}

/// One queued simulated datagram.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SimDatagram {
    /// Sender slot.
    pub from: u8,
    /// Receiver slot.
    pub to: u8,
    /// Simulated delivery time in milliseconds.
    pub deliver_at_ms: u64,
    /// Datagram payload bytes.
    pub bytes: Vec<u8>,
}

/// Statistics from the deterministic simulator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimStats {
    /// Total datagrams submitted for sending.
    pub sent: u64,
    /// Total datagrams delivered.
    pub delivered: u64,
    /// Total datagrams dropped by simulated loss.
    pub dropped_loss: u64,
    /// Total datagrams duplicated.
    pub duplicated: u64,
}

/// Deterministic simulator for delay/loss/jitter/duplicate scenarios.
#[derive(Clone, Debug)]
pub struct NetworkSimulator {
    config: SimConfig,
    rng: u64,
    queue: Vec<SimDatagram>,
    stats: SimStats,
}

impl NetworkSimulator {
    /// Create a simulator with validated config.
    pub fn new(config: SimConfig) -> Result<Self, NetSimError> {
        config.validate()?;
        Ok(Self {
            rng: config.seed,
            config,
            queue: Vec::new(),
            stats: SimStats::default(),
        })
    }

    #[must_use]
    /// Return simulator counters.
    pub fn stats(&self) -> SimStats {
        self.stats
    }

    #[must_use]
    /// Number of datagrams currently queued for delivery.
    pub fn queued_len(&self) -> usize {
        self.queue.len()
    }

    fn next_u32(&mut self) -> u32 {
        // xorshift64* deterministic RNG
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
    }

    fn roll_permille(&mut self, threshold: u16) -> bool {
        if threshold == 0 {
            return false;
        }
        if threshold >= 1000 {
            return true;
        }
        let value = (self.next_u32() % 1000) as u16;
        value < threshold
    }

    fn jitter(&mut self) -> u64 {
        if self.config.jitter_ms == 0 {
            return 0;
        }
        let span = self.config.jitter_ms.saturating_add(1);
        (u64::from(self.next_u32()) % span).min(self.config.jitter_ms)
    }

    /// Enqueue a packet for delivery at/after `now_ms + latency + jitter`.
    /// Loss/duplicate decisions are deterministic for the config seed.
    pub fn send(&mut self, now_ms: u64, from: u8, to: u8, bytes: &[u8]) -> Result<(), NetSimError> {
        if bytes.is_empty() {
            return Err(NetSimError::InvalidConfig("empty datagram"));
        }
        self.stats.sent += 1;
        if self.roll_permille(self.config.loss_permille) {
            self.stats.dropped_loss += 1;
            return Ok(());
        }
        let deliver_at_ms = now_ms
            .saturating_add(self.config.latency_ms)
            .saturating_add(self.jitter());
        let packet = SimDatagram {
            from,
            to,
            deliver_at_ms,
            bytes: bytes.to_vec(),
        };
        self.queue.push(packet.clone());
        if self.roll_permille(self.config.duplicate_permille) {
            let dup_delay = self.jitter();
            let mut dup = packet;
            dup.deliver_at_ms = dup.deliver_at_ms.saturating_add(dup_delay);
            self.queue.push(dup);
            self.stats.duplicated += 1;
        }
        Ok(())
    }

    /// Drain packets whose delivery time has arrived (stable order by `deliver_at` then insertion).
    pub fn drain_ready(&mut self, now_ms: u64) -> Vec<SimDatagram> {
        let mut ready = Vec::new();
        let mut pending = Vec::with_capacity(self.queue.len());
        for packet in self.queue.drain(..) {
            if packet.deliver_at_ms <= now_ms {
                ready.push(packet);
            } else {
                pending.push(packet);
            }
        }
        self.queue = pending;
        // deterministic ordering
        ready.sort_by(|a, b| {
            a.deliver_at_ms
                .cmp(&b.deliver_at_ms)
                .then(a.from.cmp(&b.from))
                .then(a.to.cmp(&b.to))
                .then(a.bytes.cmp(&b.bytes))
        });
        self.stats.delivered += ready.len() as u64;
        ready
    }
}

/// Default maximum queued datagrams in the lossy transport simulator.
pub const DEFAULT_SIM_MAX_QUEUED: usize = 4096;
/// Upper bound for [`LossySimConfig::max_queued`].
pub const MAX_SIM_MAX_QUEUED: usize = 65_536;

/// Configuration for the deterministic lossy `NetTransport` wrapper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LossySimConfig {
    /// Base one-way latency in milliseconds.
    pub latency_ms: u64,
    /// Deterministic jitter range `[0, jitter_ms]`.
    pub jitter_ms: u64,
    /// Packet loss probability in permille `(0..=1000)`.
    pub loss_permille: u16,
    /// Packet duplicate probability in permille `(0..=1000)`.
    pub duplicate_permille: u16,
    /// Extra-delay reorder probability in permille `(0..=1000)`.
    pub reorder_permille: u16,
    /// Upper bound of the additional reorder delay `[1, reorder_extra_ms]`.
    pub reorder_extra_ms: u64,
    /// Maximum queued/in-flight datagrams before `QueueFull`.
    pub max_queued: usize,
    /// Seed for deterministic loss/jitter/duplicate/reorder decisions.
    pub seed: u64,
}

impl Default for LossySimConfig {
    fn default() -> Self {
        Self {
            latency_ms: 0,
            jitter_ms: 0,
            loss_permille: 0,
            duplicate_permille: 0,
            reorder_permille: 0,
            reorder_extra_ms: 0,
            max_queued: DEFAULT_SIM_MAX_QUEUED,
            seed: 1,
        }
    }
}

impl LossySimConfig {
    /// Validates all transport simulator bounds.
    pub fn validate(&self) -> Result<(), NetSimError> {
        if self.loss_permille > 1000
            || self.duplicate_permille > 1000
            || self.reorder_permille > 1000
        {
            return Err(NetSimError::InvalidConfig(
                "loss/duplicate/reorder permille must be <= 1000",
            ));
        }
        if self.latency_ms > 60_000 || self.jitter_ms > 10_000 || self.reorder_extra_ms > 10_000 {
            return Err(NetSimError::InvalidConfig(
                "latency/jitter/reorder delay out of supported range",
            ));
        }
        if self.reorder_permille > 0 && self.reorder_extra_ms == 0 {
            return Err(NetSimError::InvalidConfig(
                "reorder_extra_ms must be > 0 when reorder_permille > 0",
            ));
        }
        if self.max_queued == 0 || self.max_queued > MAX_SIM_MAX_QUEUED {
            return Err(NetSimError::InvalidConfig(
                "max_queued out of supported range 1..=65536",
            ));
        }
        if self.seed == 0 {
            return Err(NetSimError::InvalidConfig("seed must not be 0"));
        }
        Ok(())
    }
}

/// Counters of the deterministic lossy transport simulator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LossySimStats {
    /// Datagrams submitted for sending.
    pub sent: u64,
    /// Datagrams delivered into the in-memory network.
    pub delivered: u64,
    /// Datagrams dropped by simulated loss.
    pub dropped_loss: u64,
    /// Datagrams duplicated by simulated chance.
    pub duplicated: u64,
    /// Datagrams that received an explicit extra reorder delay.
    pub reordered: u64,
}

#[derive(Clone, Debug)]
struct SimQueuedPacket {
    seq: u64,
    from: SocketAddr,
    to: SocketAddr,
    deliver_at_ms: u64,
    bytes: Vec<u8>,
}

struct SimHub {
    config: LossySimConfig,
    rng: u64,
    now_ms: u64,
    next_seq: u64,
    queue: Vec<SimQueuedPacket>,
    stats: LossySimStats,
    network: InMemoryNetwork,
}

impl SimHub {
    fn next_u32(&mut self) -> u32 {
        // Same xorshift64* generator as NetworkSimulator for determinism.
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
    }

    fn roll_permille(&mut self, threshold: u16) -> bool {
        if threshold == 0 {
            return false;
        }
        if threshold >= 1000 {
            return true;
        }
        let value = (self.next_u32() % 1000) as u16;
        value < threshold
    }

    fn jitter(&mut self) -> u64 {
        if self.config.jitter_ms == 0 {
            return 0;
        }
        let span = self.config.jitter_ms.saturating_add(1);
        (u64::from(self.next_u32()) % span).min(self.config.jitter_ms)
    }

    fn reorder_delay(&mut self) -> u64 {
        let span = self.config.reorder_extra_ms.max(1);
        (u64::from(self.next_u32()) % span).saturating_add(1)
    }

    fn allocate_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = seq.saturating_add(1);
        seq
    }
}

fn sim_lock_error() -> NetError {
    NetError::InvalidArgument("внутренняя блокировка симулятора сети отравлена")
}

fn flush_sim_due(hub: &Arc<Mutex<SimHub>>) -> Result<(), NetError> {
    let (ready, network) = {
        let mut state = hub.lock().map_err(|_| sim_lock_error())?;
        let now_ms = state.now_ms;
        let mut ready = Vec::new();
        let mut pending = Vec::with_capacity(state.queue.len());
        for packet in state.queue.drain(..) {
            if packet.deliver_at_ms <= now_ms {
                ready.push(packet);
            } else {
                pending.push(packet);
            }
        }
        state.queue = pending;
        ready.sort_by(|left, right| {
            left.deliver_at_ms
                .cmp(&right.deliver_at_ms)
                .then(left.seq.cmp(&right.seq))
                .then(left.from.cmp(&right.from))
                .then(left.to.cmp(&right.to))
        });
        state.stats.delivered = state
            .stats
            .delivered
            .saturating_add(u64::try_from(ready.len()).unwrap_or(u64::MAX));
        (ready, state.network.clone())
    };
    for packet in ready {
        network.inject(packet.from, packet.to, packet.bytes)?;
    }
    Ok(())
}

/// Deterministic simulated network hub with delay/loss/jitter/duplicate/reorder.
///
/// Endpoints returned by [`SimulatedNetwork::endpoint`] implement
/// [`NetTransport`] over an [`InMemoryNetwork`]. Logical time is advanced
/// explicitly via [`SimulatedNetwork::advance_to`] before polling collab
/// endpoints; no wall clock is used.
#[derive(Clone)]
pub struct SimulatedNetwork {
    hub: Arc<Mutex<SimHub>>,
}

impl SimulatedNetwork {
    /// Creates a simulated network with a validated configuration.
    pub fn new(config: LossySimConfig) -> Result<Self, NetSimError> {
        config.validate()?;
        let hub = SimHub {
            config,
            rng: config.seed,
            now_ms: 0,
            next_seq: 1,
            queue: Vec::new(),
            stats: LossySimStats::default(),
            network: InMemoryNetwork::new(),
        };
        Ok(Self {
            hub: Arc::new(Mutex::new(hub)),
        })
    }

    /// Creates a simulated endpoint backed by an in-memory endpoint.
    pub fn endpoint(&self, port: u16) -> Result<SimulatedTransport, NetError> {
        let network = {
            let state = self.hub.lock().map_err(|_| sim_lock_error())?;
            state.network.clone()
        };
        let inner = network.endpoint(port)?;
        let addr = inner.local_addr()?;
        Ok(SimulatedTransport {
            hub: Arc::clone(&self.hub),
            inner,
            addr,
        })
    }

    /// Advances logical time (monotonically) and delivers due datagrams.
    pub fn advance_to(&self, now_ms: u64) -> Result<(), NetError> {
        {
            let mut state = self.hub.lock().map_err(|_| sim_lock_error())?;
            if now_ms > state.now_ms {
                state.now_ms = now_ms;
            }
        }
        flush_sim_due(&self.hub)
    }

    /// Current logical time in milliseconds.
    pub fn now_ms(&self) -> Result<u64, NetError> {
        let state = self.hub.lock().map_err(|_| sim_lock_error())?;
        Ok(state.now_ms)
    }

    /// Returns simulator counters.
    pub fn stats(&self) -> Result<LossySimStats, NetError> {
        let state = self.hub.lock().map_err(|_| sim_lock_error())?;
        Ok(state.stats)
    }

    /// Number of queued/in-flight datagrams.
    pub fn queued_len(&self) -> Result<usize, NetError> {
        let state = self.hub.lock().map_err(|_| sim_lock_error())?;
        Ok(state.queue.len())
    }
}

/// One endpoint of a [`SimulatedNetwork`] implementing [`NetTransport`].
pub struct SimulatedTransport {
    hub: Arc<Mutex<SimHub>>,
    inner: InMemoryTransport,
    addr: SocketAddr,
}

impl NetTransport for SimulatedTransport {
    fn local_addr(&self) -> Result<SocketAddr, NetError> {
        Ok(self.addr)
    }

    fn send_datagram(&mut self, destination: SocketAddr, data: &[u8]) -> Result<(), NetError> {
        if data.len() > MAX_DATAGRAM_SIZE {
            return Err(NetError::DatagramTooLarge {
                len: data.len(),
                max: MAX_DATAGRAM_SIZE,
            });
        }
        let SocketAddr::V4(dest) = destination else {
            return Err(NetError::Unsupported("IPv6 UDP в симуляторе сети"));
        };
        if dest.port() == 0 {
            return Err(NetError::InvalidAddress(
                "порт назначения не может быть 0".into(),
            ));
        }
        let mut state = self.hub.lock().map_err(|_| sim_lock_error())?;
        let config = state.config;
        state.stats.sent = state.stats.sent.saturating_add(1);
        if state.roll_permille(config.loss_permille) {
            state.stats.dropped_loss = state.stats.dropped_loss.saturating_add(1);
            return Ok(());
        }
        let now_ms = state.now_ms;
        let jitter = state.jitter();
        let mut deliver_at_ms = now_ms
            .saturating_add(config.latency_ms)
            .saturating_add(jitter);
        if state.roll_permille(config.reorder_permille) {
            state.stats.reordered = state.stats.reordered.saturating_add(1);
            deliver_at_ms = deliver_at_ms.saturating_add(state.reorder_delay());
        }
        let duplicate = state.roll_permille(config.duplicate_permille);
        let needed = if duplicate { 2 } else { 1 };
        if state.queue.len().saturating_add(needed) > config.max_queued {
            return Err(NetError::QueueFull {
                what: "очередь симулятора сети",
                capacity: config.max_queued,
            });
        }
        let seq = state.allocate_seq();
        let packet = SimQueuedPacket {
            seq,
            from: self.addr,
            to: destination,
            deliver_at_ms,
            bytes: data.to_vec(),
        };
        state.queue.push(packet);
        if duplicate {
            let dup_seq = state.allocate_seq();
            let dup_jitter = state.jitter();
            let duplicate_packet = SimQueuedPacket {
                seq: dup_seq,
                from: self.addr,
                to: destination,
                deliver_at_ms: deliver_at_ms.saturating_add(dup_jitter),
                bytes: data.to_vec(),
            };
            state.queue.push(duplicate_packet);
            state.stats.duplicated = state.stats.duplicated.saturating_add(1);
        }
        Ok(())
    }

    fn recv_datagram(
        &mut self,
        buffer: &mut [u8],
    ) -> Result<Option<(usize, SocketAddr)>, NetError> {
        flush_sim_due(&self.hub)?;
        self.inner.recv_datagram(buffer)
    }

    fn poll(&mut self) -> Result<(), NetError> {
        flush_sim_due(&self.hub)?;
        self.inner.poll()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::{
        HostConfig, HostSession, InMemoryNetwork, MoveInput, GUEST_SLOT, HOST_SLOT, TICK_SECONDS,
    };

    fn host_player(x: f32, z: f32) -> PlayerState {
        PlayerState {
            slot: HOST_SLOT,
            position: [x, 0.0, z],
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        }
    }

    fn guest_player(x: f32, z: f32) -> PlayerState {
        PlayerState {
            slot: GUEST_SLOT,
            position: [x, 0.0, z],
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        }
    }

    fn snapshot(tick: u32, last_input_seq: u16, players: Vec<PlayerState>) -> Snapshot {
        Snapshot {
            tick,
            last_input_seq,
            players,
        }
    }

    #[test]
    fn prediction_matches_host_without_losses() {
        let mut host = HostSession::new(
            InMemoryNetwork::new().endpoint(34_567).expect("endpoint"),
            HostConfig::default(),
        )
        .expect("host");
        // Симулируем только локального хоста напрямую через simulate_player_step, чтобы проверить предсказание.
        let mut predictor = ClientPredictor::new(PredictionConfig {
            local_slot: HOST_SLOT,
            ..PredictionConfig::default()
        })
        .expect("predictor");

        let inputs = [
            MoveInput::new(1.0, 0.0, false).unwrap(),
            MoveInput::new(1.0, 0.0, true).unwrap(),
            MoveInput::new(0.0, 1.0, false).unwrap(),
            MoveInput::NEUTRAL,
        ];
        let mut host_state = host_player(-1.5, 0.0);
        let mut host_jump = false;
        let mut seq = 0_u16;
        for input in inputs.iter().copied().cycle().take(120) {
            seq = seq.wrapping_add(1);
            predictor.push_input(seq, input).expect("push");
            let predicted = predictor.predict(TICK_SECONDS as f32).expect("predict");
            simulate_player_step_with_world(&mut host_state, input, &mut host_jump, &[], None);
            assert!((predicted.position[0] - host_state.position[0]).abs() < 0.0001);
            assert!((predicted.position[1] - host_state.position[1]).abs() < 0.0001);
            assert!((predicted.position[2] - host_state.position[2]).abs() < 0.0001);
            assert!((predicted.velocity_y - host_state.velocity_y).abs() < 0.0001);
            assert_eq!(predicted.grounded, host_state.grounded);
        }

        // Санити-чек: хост тоже продвигается детерминированно.
        host.set_host_input(MoveInput::new(1.0, 0.0, false).unwrap());
        host.step_tick().expect("tick");
        assert!(host.player(HOST_SLOT).expect("player").position[0] > -1.5);
    }

    #[test]
    fn reconciliation_replays_unacked_inputs() {
        let mut predictor = ClientPredictor::new(PredictionConfig {
            local_slot: GUEST_SLOT,
            ..PredictionConfig::default()
        })
        .expect("predictor");
        let input = MoveInput::new(0.0, 1.0, false).unwrap();
        for seq in 1..=5_u16 {
            predictor.push_input(seq, input).expect("push");
            predictor.predict(TICK_SECONDS as f32).expect("predict");
        }
        // Авторитетный снимок подтвердил только seq=2 и позиция немного отличается.
        let auth = PlayerState {
            slot: GUEST_SLOT,
            position: [1.5, 0.0, 0.1],
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        };
        let result = predictor
            .apply_snapshot(&snapshot(10, 2, vec![host_player(-1.5, 0.0), auth]))
            .expect("reconcile");
        assert!(matches!(
            result.kind,
            ReconciliationKind::Reconciled | ReconciliationKind::Snapped
        ));
        assert_eq!(result.replayed_inputs, 3); // seq 3,4,5
                                               // После replay позиция должна быть дальше по Z, чем авторитетная.
        assert!(predictor.predicted_state().position[2] > 0.1);
        assert_eq!(predictor.pending_input_len(), 3);
    }

    #[test]
    fn reconciliation_teleport_snaps() {
        let mut predictor = ClientPredictor::new(PredictionConfig {
            local_slot: GUEST_SLOT,
            hard_snap_distance: 0.5,
            snap_tolerance: 0.01,
            correction_smoothing: 0.0,
            ..PredictionConfig::default()
        })
        .expect("predictor");
        predictor
            .push_input(1, MoveInput::new(1.0, 0.0, false).unwrap())
            .expect("push");
        predictor.predict(TICK_SECONDS as f32).expect("predict");
        let auth = guest_player(8.0, 8.0);
        let result = predictor
            .apply_snapshot(&snapshot(1, 1, vec![host_player(-1.5, 0.0), auth]))
            .expect("snap");
        assert_eq!(result.kind, ReconciliationKind::Snapped);
        assert!((predictor.predicted_state().position[0] - 8.0).abs() < 0.0001);
    }

    #[test]
    fn stale_snapshot_is_ignored() {
        let mut predictor = ClientPredictor::new(PredictionConfig::default()).expect("predictor");
        let auth = guest_player(1.5, 0.0);
        let snap = snapshot(5, 0, vec![host_player(-1.5, 0.0), auth]);
        let first = predictor.apply_snapshot(&snap).expect("first");
        assert_ne!(first.kind, ReconciliationKind::IgnoredStale);
        let second = predictor
            .apply_snapshot(&snapshot(4, 0, vec![host_player(-1.5, 0.0), auth]))
            .expect("stale");
        assert_eq!(second.kind, ReconciliationKind::IgnoredStale);
        assert_eq!(predictor.stats().stale_snapshots, 1);
    }

    #[test]
    fn sequence_wraparound_is_handled() {
        let mut predictor = ClientPredictor::new(PredictionConfig {
            local_slot: GUEST_SLOT,
            ..PredictionConfig::default()
        })
        .expect("predictor");
        let input = MoveInput::new(1.0, 0.0, false).unwrap();
        let mut seq = u16::MAX - 2;
        for _ in 0..6 {
            seq = seq.wrapping_add(1);
            predictor.push_input(seq, input).expect("push");
            predictor.predict(TICK_SECONDS as f32).expect("predict");
        }
        // ack после wrap: подтверждены MAX-1, MAX, 0 и 1; остаются 2 и 3.
        let ack = 1;
        let auth = guest_player(1.5, 0.0);
        let result = predictor
            .apply_snapshot(&snapshot(100, ack, vec![host_player(-1.5, 0.0), auth]))
            .expect("wrap");
        assert!(result.replayed_inputs >= 2);
        assert!(predictor.pending_input_len() <= 4);
    }

    #[test]
    fn input_history_overflow_returns_error_without_corrupting_state() {
        let mut predictor = ClientPredictor::new(PredictionConfig {
            local_slot: GUEST_SLOT,
            max_pending_inputs: 2,
            ..PredictionConfig::default()
        })
        .expect("predictor");
        let input = MoveInput::new(1.0, 0.0, false).unwrap();
        predictor.push_input(1, input).expect("1");
        predictor.push_input(2, input).expect("2");
        let before = predictor.predicted_state();
        let err = predictor.push_input(3, input).unwrap_err();
        assert!(matches!(err, NetSimError::HistoryOverflow { capacity: 2 }));
        let after = predictor.predicted_state();
        assert_eq!(before.position, after.position);
        assert_eq!(predictor.pending_input_len(), 0);
        assert_eq!(predictor.stats().input_history_overflows, 1);
    }

    #[test]
    fn invalid_configs_and_inputs_are_rejected() {
        assert!(matches!(
            ClientPredictor::new(PredictionConfig {
                local_slot: 9,
                ..PredictionConfig::default()
            }),
            Err(NetSimError::InvalidSlot(9))
        ));
        assert!(matches!(
            ClientPredictor::new(PredictionConfig {
                max_pending_inputs: 0,
                ..PredictionConfig::default()
            }),
            Err(NetSimError::InvalidConfig(_))
        ));
        assert!(matches!(
            ClientPredictor::new(PredictionConfig {
                correction_smoothing: 2.0,
                ..PredictionConfig::default()
            }),
            Err(NetSimError::InvalidConfig(_))
        ));

        let mut predictor = ClientPredictor::new(PredictionConfig::default()).expect("predictor");
        assert!(matches!(
            predictor.predict(f32::NAN),
            Err(NetSimError::InvalidDelta)
        ));
        assert!(matches!(
            predictor.predict(f32::INFINITY),
            Err(NetSimError::InvalidDelta)
        ));
        assert!(matches!(
            predictor.predict(-0.1),
            Err(NetSimError::InvalidDelta)
        ));

        let bad_snapshot = snapshot(
            1,
            0,
            vec![
                host_player(-1.5, 0.0),
                PlayerState {
                    slot: GUEST_SLOT,
                    position: [f32::NAN, 0.0, 0.0],
                    velocity_y: 0.0,
                    yaw: 0.0,
                    grounded: true,
                },
            ],
        );
        let before = predictor.predicted_state();
        assert!(matches!(
            predictor.apply_snapshot(&bad_snapshot),
            Err(NetSimError::InvalidSnapshot(_))
        ));
        assert_eq!(predictor.predicted_state().position, before.position);
    }

    #[test]
    fn missing_local_slot_is_error() {
        let mut predictor = ClientPredictor::new(PredictionConfig::default()).expect("predictor");
        let err = predictor
            .apply_snapshot(&snapshot(1, 0, vec![host_player(-1.5, 0.0)]))
            .unwrap_err();
        assert!(matches!(
            err,
            NetSimError::MissingPlayerState { slot: GUEST_SLOT }
        ));
    }

    #[test]
    fn remote_interpolation_between_snapshots() {
        let mut interp = RemoteInterpolator::new(RemoteInterpConfig {
            remote_slot: HOST_SLOT,
            interpolation_delay_ms: 100,
            ..RemoteInterpConfig::default()
        })
        .expect("interp");
        let s0 = snapshot(1, 0, vec![host_player(0.0, 0.0), guest_player(1.5, 0.0)]);
        let s1 = snapshot(2, 0, vec![host_player(1.0, 0.0), guest_player(1.5, 0.0)]);
        interp.push_snapshot(&s0, 1000).expect("s0");
        interp.push_snapshot(&s1, 1100).expect("s1");

        let mid = interp.sample(1150).expect("mid"); // render_time = 1050
        assert_eq!(mid.kind, RemoteSampleKind::Interpolated);
        assert!((mid.position[0] - 0.5).abs() < 0.001);
        assert_eq!(mid.slot, HOST_SLOT);
    }

    #[test]
    fn remote_extrapolation_is_clamped() {
        let mut interp = RemoteInterpolator::new(RemoteInterpConfig {
            remote_slot: HOST_SLOT,
            interpolation_delay_ms: 0,
            max_extrapolation_ms: 100,
            max_extrapolation_speed: 1.0,
            ..RemoteInterpConfig::default()
        })
        .expect("interp");
        interp
            .push_snapshot(
                &snapshot(1, 0, vec![host_player(0.0, 0.0), guest_player(0.0, 0.0)]),
                0,
            )
            .expect("s0");
        interp
            .push_snapshot(
                &snapshot(2, 0, vec![host_player(1.0, 0.0), guest_player(0.0, 0.0)]),
                100,
            )
            .expect("s1");
        // elapsed 1000ms but clamped to 100ms, speed capped to 1 m/s
        let out = interp.sample(1100).expect("out");
        assert_eq!(out.kind, RemoteSampleKind::Extrapolated);
        assert!(out.position[0] <= 1.2);
        assert!(out.position[0] >= 1.0);
    }

    #[test]
    fn remote_jitter_out_of_order_and_teleport() {
        let mut interp = RemoteInterpolator::new(RemoteInterpConfig {
            remote_slot: GUEST_SLOT,
            interpolation_delay_ms: 50,
            teleport_distance: 2.0,
            ..RemoteInterpConfig::default()
        })
        .expect("interp");
        interp
            .push_snapshot(
                &snapshot(10, 0, vec![host_player(0.0, 0.0), guest_player(0.0, 0.0)]),
                100,
            )
            .expect("s10");
        // Старый снапшот отбрасывается.
        interp
            .push_snapshot(
                &snapshot(9, 0, vec![host_player(0.0, 0.0), guest_player(9.0, 0.0)]),
                90,
            )
            .expect("old");
        assert_eq!(interp.stats().stale_snapshots, 1);

        // Телепорт: большой скачок очищает буфер и снапает.
        interp
            .push_snapshot(
                &snapshot(11, 0, vec![host_player(0.0, 0.0), guest_player(10.0, 0.0)]),
                200,
            )
            .expect("teleport");
        let out = interp.sample(250).expect("sample");
        assert!((out.position[0] - 10.0).abs() < 0.001);
    }

    #[test]
    fn deterministic_in_memory_network_delay_jitter_simulation() {
        // Детерминированная "сеть" с ручной задержкой: хост генерирует снапшоты, гость предсказывает и
        // reconciliate'ит, интерполятор получает удалённое состояние.
        let net = InMemoryNetwork::new();
        let host_transport = net.endpoint(34_567).expect("host transport");
        let guest_transport = net.endpoint(0).expect("guest transport");
        let mut host = HostSession::new(host_transport, HostConfig::default()).expect("host");
        let mut guest = crate::net::GuestSession::connect_direct(
            guest_transport,
            host.local_addr(),
            crate::net::GuestConfig::default(),
        )
        .expect("guest");

        // Handshake.
        for now in [100_u64, 120, 140] {
            host.poll_network(now).expect("host poll");
            guest.poll_network(now).expect("guest poll");
        }
        assert_eq!(host.status(), crate::net::HostStatus::Connected);
        assert_eq!(guest.status(), crate::net::GuestStatus::Connected);

        let mut predictor = ClientPredictor::new(PredictionConfig {
            local_slot: GUEST_SLOT,
            ..PredictionConfig::default()
        })
        .expect("predictor");
        let mut remote = RemoteInterpolator::new(RemoteInterpConfig {
            remote_slot: HOST_SLOT,
            interpolation_delay_ms: 50,
            ..RemoteInterpConfig::default()
        })
        .expect("remote");

        let input = MoveInput::new(0.0, 1.0, false).unwrap();
        let mut now = 200_u64;
        let mut seq = 0_u16;
        let mut last_result = None;
        for _ in 0..30 {
            seq = seq.wrapping_add(1);
            guest.set_local_input(input);
            predictor.push_input(seq, input).expect("push");
            predictor.predict(TICK_SECONDS as f32).expect("predict");

            // Отправка ввода гостем и тик хоста.
            guest.step_tick().expect("guest tick");
            host.set_host_input(MoveInput::NEUTRAL);
            host.step_tick().expect("host tick");

            // Доставка с "задержкой": poll позже.
            now += 16;
            let _host_events = host.poll_network(now).expect("host poll");
            let guest_events = guest.poll_network(now + 30).expect("guest poll");
            for event in guest_events {
                if let crate::net::NetEvent::Snapshot(snap) = event {
                    last_result = Some(predictor.apply_snapshot(&snap).expect("apply"));
                    remote.push_snapshot(&snap, now + 30).expect("remote push");
                }
            }
        }

        let predicted = predictor.predicted_state();
        assert!(predicted.position[2] > 0.0);
        let remote_state = remote.sample(now + 30).expect("remote sample");
        assert_eq!(remote_state.slot, HOST_SLOT);
        assert!(last_result.is_some());
    }

    #[test]
    fn remote_invalid_config_rejected() {
        assert!(matches!(
            RemoteInterpolator::new(RemoteInterpConfig {
                remote_slot: 2,
                ..RemoteInterpConfig::default()
            }),
            Err(NetSimError::InvalidSlot(2))
        ));
        assert!(matches!(
            RemoteInterpolator::new(RemoteInterpConfig {
                max_samples: 1,
                ..RemoteInterpConfig::default()
            }),
            Err(NetSimError::InvalidConfig(_))
        ));
    }

    #[test]
    fn predictor_with_ground_query_matches_authoritative() {
        fn ground(x: f32, _z: f32, _r: f32) -> (f32, bool) {
            if x > 1.0 {
                (0.4, true)
            } else {
                (0.0, true)
            }
        }
        let mut predictor = ClientPredictor::new(PredictionConfig::default()).expect("predictor");
        predictor.set_ground_query(Some(ground));
        let input = MoveInput::new(1.0, 0.0, false).expect("input");
        predictor
            .reset_to_player(
                &PlayerState {
                    slot: 1,
                    position: [0.0, 0.0, 0.0],
                    velocity_y: 0.0,
                    yaw: 0.0,
                    grounded: true,
                },
                0,
                0,
            )
            .expect("reset");
        for seq in 1..=60u16 {
            predictor.push_input(seq, input).expect("push");
            predictor.predict(1.0 / 60.0).expect("predict");
        }
        let mut auth = PlayerState {
            slot: 1,
            position: [0.0, 0.0, 0.0],
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        };
        let mut prev = false;
        for _ in 0..60 {
            simulate_player_step_with_world(&mut auth, input, &mut prev, &[], Some(ground));
        }
        let snap = Snapshot {
            tick: 60,
            last_input_seq: 60,
            players: vec![
                PlayerState {
                    slot: 0,
                    position: [-1.5, 0.0, 0.0],
                    velocity_y: 0.0,
                    yaw: 0.0,
                    grounded: true,
                },
                auth,
            ],
        };
        let _r = predictor.apply_snapshot(&snap).expect("reconcile");
        let pred = predictor.predicted_state();
        assert!((pred.position[0] - auth.position[0]).abs() < 0.001);
        assert!((pred.position[1] - auth.position[1]).abs() < 0.001);
        assert!(pred.grounded);
    }

    #[test]
    fn predictor_respects_world_colliders_like_host_step() {
        use crate::net::{simulate_player_step_with_colliders, WorldCollider};
        let wall = WorldCollider::new(1.0, 1.5, -1.0, 1.0, 0.0, 2.0, true, true);
        let mut predictor = ClientPredictor::new(PredictionConfig::default()).expect("predictor");
        predictor.set_world_colliders(vec![wall]);
        let mut state = PlayerState {
            slot: 1,
            position: [0.0, 0.0, 0.0],
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        };
        let mut prev_jump = false;
        let input = MoveInput::new(1.0, 0.0, false).expect("input");
        // Manual host-like sim.
        for _ in 0..120 {
            simulate_player_step_with_colliders(&mut state, input, &mut prev_jump, &[wall]);
        }
        predictor
            .reset_to_player(
                &PlayerState {
                    slot: 1,
                    position: [0.0, 0.0, 0.0],
                    velocity_y: 0.0,
                    yaw: 0.0,
                    grounded: true,
                },
                0,
                0,
            )
            .expect("reset");
        predictor.push_input(1, input).expect("push");
        for _ in 0..120 {
            predictor.predict(1.0 / 60.0).expect("predict");
        }
        let predicted = predictor.predicted_state();
        assert!((predicted.position[0] - state.position[0]).abs() < 0.001);
        assert!(
            predicted.position[0] < 0.8,
            "collider should block x, got {}",
            predicted.position[0]
        );
    }

    #[test]
    fn network_simulator_is_deterministic_and_applies_loss_jitter_duplicate() {
        let cfg = SimConfig {
            latency_ms: 20,
            jitter_ms: 10,
            loss_permille: 200,
            duplicate_permille: 300,
            seed: 12345,
        };
        let mut a = NetworkSimulator::new(cfg).expect("sim a");
        let mut b = NetworkSimulator::new(cfg).expect("sim b");
        for i in 0..50u8 {
            a.send(100 + u64::from(i), 1, 2, &[i, i + 1, i + 2])
                .expect("send a");
            b.send(100 + u64::from(i), 1, 2, &[i, i + 1, i + 2])
                .expect("send b");
        }
        let mut out_a = Vec::new();
        let mut out_b = Vec::new();
        for now in 100..200u64 {
            out_a.extend(a.drain_ready(now));
            out_b.extend(b.drain_ready(now));
        }
        out_a.extend(a.drain_ready(10_000));
        out_b.extend(b.drain_ready(10_000));
        assert_eq!(out_a, out_b, "same seed/config must produce same schedule");
        assert_eq!(a.stats().sent, 50);
        assert!(a.stats().dropped_loss > 0, "some packets should be lost");
        assert!(
            a.stats().duplicated > 0,
            "some packets should be duplicated"
        );
        assert!(a.stats().delivered >= out_a.len() as u64);
    }

    #[test]
    fn network_simulator_rejects_invalid_config() {
        assert!(NetworkSimulator::new(SimConfig {
            loss_permille: 1001,
            ..SimConfig::default()
        })
        .is_err());
        assert!(NetworkSimulator::new(SimConfig {
            duplicate_permille: 1001,
            ..SimConfig::default()
        })
        .is_err());
        let zero_seed_err = NetworkSimulator::new(SimConfig {
            seed: 0,
            ..SimConfig::default()
        });
        assert!(zero_seed_err.is_err());
        match zero_seed_err {
            Err(NetSimError::InvalidConfig(msg)) => assert!(msg.contains("seed")),
            _ => panic!("ожидалась ошибка InvalidConfig для seed=0"),
        }
        let mut sim = NetworkSimulator::new(SimConfig::default()).expect("sim");
        let err = sim.send(0, 1, 2, &[]);
        assert!(err.is_err());
    }

    #[test]
    fn heavy_packet_loss_reconciliation_and_hard_snap() {
        let config = PredictionConfig {
            local_slot: GUEST_SLOT,
            snap_tolerance: 0.01,
            hard_snap_distance: 1.5,
            correction_smoothing: 0.0,
            ..PredictionConfig::default()
        };
        let mut predictor = ClientPredictor::new(config).expect("predictor");
        // Push 10 inputs
        for seq in 1..=10_u16 {
            predictor
                .push_input(seq, MoveInput::new(1.0, 0.0, false).expect("input"))
                .expect("push");
            predictor.predict(TICK_SECONDS as f32).expect("predict");
        }
        let predicted_pos = predictor.predicted_state().position;

        // Authoritative snapshot with heavy loss/delay: acked_seq = 4, but auth position drifted significantly (> hard_snap_distance)
        let auth_state = PlayerState {
            slot: GUEST_SLOT,
            position: [predicted_pos[0] + 3.0, predicted_pos[1], predicted_pos[2]],
            velocity_y: 0.0,
            yaw: 0.0,
            grounded: true,
        };
        let snap = Snapshot {
            tick: 10,
            last_input_seq: 4,
            players: vec![
                PlayerState {
                    slot: HOST_SLOT,
                    position: [0.0; 3],
                    velocity_y: 0.0,
                    yaw: 0.0,
                    grounded: true,
                },
                auth_state,
            ],
        };
        let res = predictor.apply_snapshot(&snap).expect("apply snap");
        assert_eq!(res.kind, ReconciliationKind::Snapped);
        assert!((predictor.predicted_state().position[0] - auth_state.position[0]).abs() < 10.0);
        assert_eq!(predictor.stats().snaps, 1);
    }

    #[test]
    fn lossy_sim_config_validation_and_limits() {
        assert!(LossySimConfig::default().validate().is_ok());
        assert!(LossySimConfig {
            loss_permille: 1001,
            ..LossySimConfig::default()
        }
        .validate()
        .is_err());
        assert!(LossySimConfig {
            duplicate_permille: 1001,
            ..LossySimConfig::default()
        }
        .validate()
        .is_err());
        assert!(LossySimConfig {
            reorder_permille: 1001,
            ..LossySimConfig::default()
        }
        .validate()
        .is_err());
        assert!(LossySimConfig {
            reorder_permille: 1,
            reorder_extra_ms: 0,
            ..LossySimConfig::default()
        }
        .validate()
        .is_err());
        assert!(LossySimConfig {
            latency_ms: 60_001,
            ..LossySimConfig::default()
        }
        .validate()
        .is_err());
        assert!(LossySimConfig {
            jitter_ms: 10_001,
            ..LossySimConfig::default()
        }
        .validate()
        .is_err());
        assert!(LossySimConfig {
            max_queued: 0,
            ..LossySimConfig::default()
        }
        .validate()
        .is_err());
        assert!(LossySimConfig {
            max_queued: MAX_SIM_MAX_QUEUED + 1,
            ..LossySimConfig::default()
        }
        .validate()
        .is_err());
        assert!(LossySimConfig {
            seed: 0,
            ..LossySimConfig::default()
        }
        .validate()
        .is_err());
        assert!(SimulatedNetwork::new(LossySimConfig {
            seed: 0,
            ..LossySimConfig::default()
        })
        .is_err());
    }

    #[test]
    fn lossy_sim_transport_delays_forwards_and_validates_inputs() {
        let cfg = LossySimConfig {
            latency_ms: 30,
            jitter_ms: 0,
            ..LossySimConfig::default()
        };
        let sim = SimulatedNetwork::new(cfg).expect("sim");
        let mut sender = sim.endpoint(0).expect("sender");
        let mut receiver = sim.endpoint(0).expect("receiver");
        let dst = receiver.local_addr().expect("dst");
        let src = sender.local_addr().expect("src");
        assert_ne!(src, dst);
        sender.send_datagram(dst, b"hello").expect("send");
        assert_eq!(sim.now_ms().expect("now"), 0);
        sim.advance_to(29).expect("advance");
        let mut buf = [0_u8; 64];
        assert!(receiver.recv_datagram(&mut buf).expect("recv").is_none());
        assert_eq!(sim.queued_len().expect("queued"), 1);
        sim.advance_to(30).expect("advance");
        let (len, from) = receiver
            .recv_datagram(&mut buf)
            .expect("recv")
            .expect("ready");
        assert_eq!(&buf[..len], b"hello");
        assert_eq!(from, src);
        assert_eq!(sim.queued_len().expect("queued"), 0);
        // Logical time is monotonic.
        sim.advance_to(10).expect("advance backwards");
        assert_eq!(sim.now_ms().expect("now"), 30);

        // Validation mirrors UDP/in-memory transport limits.
        assert!(matches!(
            sender.send_datagram("0.0.0.0:1".parse().unwrap(), b"x"),
            Ok(())
        ));
        assert!(matches!(
            sender.send_datagram("[::1]:40000".parse().unwrap(), b"x"),
            Err(NetError::Unsupported(_))
        ));
        assert!(matches!(
            sender.send_datagram("127.0.0.1:0".parse().unwrap(), b"x"),
            Err(NetError::InvalidAddress(_))
        ));
        let huge = vec![0_u8; MAX_DATAGRAM_SIZE + 1];
        assert!(matches!(
            sender.send_datagram(dst, &huge),
            Err(NetError::DatagramTooLarge { .. })
        ));
    }

    #[test]
    fn lossy_sim_transport_is_deterministic_with_loss_dup_reorder() {
        fn run(cfg: LossySimConfig) -> (Vec<Vec<u8>>, LossySimStats) {
            let sim = SimulatedNetwork::new(cfg).expect("sim");
            let mut sender = sim.endpoint(0).expect("sender");
            let mut receiver = sim.endpoint(0).expect("receiver");
            let dst = receiver.local_addr().expect("dst");
            let src = sender.local_addr().expect("src");
            for index in 0..120_u32 {
                sender
                    .send_datagram(dst, &index.to_le_bytes())
                    .expect("send");
            }
            let mut received = Vec::new();
            let mut buf = [0_u8; 64];
            for now in 0..=200_u64 {
                sim.advance_to(now).expect("advance");
                while let Some((len, from)) = receiver.recv_datagram(&mut buf).expect("recv") {
                    assert_eq!(from, src);
                    received.push(buf[..len].to_vec());
                }
            }
            let stats = sim.stats().expect("stats");
            (received, stats)
        }
        let cfg = LossySimConfig {
            latency_ms: 20,
            jitter_ms: 10,
            loss_permille: 200,
            duplicate_permille: 300,
            reorder_permille: 300,
            reorder_extra_ms: 20,
            max_queued: DEFAULT_SIM_MAX_QUEUED,
            seed: 12345,
        };
        let first = run(cfg);
        let second = run(cfg);
        assert_eq!(first, second, "same seed/config equals same delivery");
        let (received, stats) = first;
        assert_eq!(stats.sent, 120);
        assert!(stats.dropped_loss > 0);
        assert!(stats.duplicated > 0);
        assert!(stats.reordered > 0);
        assert_eq!(received.len() as u64, stats.delivered);
        assert!(received.len() as u64 + stats.dropped_loss == stats.sent + stats.duplicated);

        // 100% reorder with a large extra delay produces observable inversions.
        let reorder_cfg = LossySimConfig {
            reorder_permille: 1000,
            reorder_extra_ms: 50,
            seed: 99,
            ..LossySimConfig::default()
        };
        let sim = SimulatedNetwork::new(reorder_cfg).expect("sim");
        let mut sender = sim.endpoint(0).expect("sender");
        let mut receiver = sim.endpoint(0).expect("receiver");
        let dst = receiver.local_addr().expect("dst");
        for index in 0..40_u8 {
            sender.send_datagram(dst, &[index]).expect("send");
        }
        sim.advance_to(100).expect("advance");
        let mut buf = [0_u8; 8];
        let mut order = Vec::new();
        while let Some((len, _)) = receiver.recv_datagram(&mut buf).expect("recv") {
            assert_eq!(len, 1);
            order.push(buf[0]);
        }
        assert_eq!(order.len(), 40);
        assert_eq!(sim.stats().expect("stats").reordered, 40);
        assert!(
            order.windows(2).any(|pair| pair[0] > pair[1]),
            "reorder delay must be able to invert delivery order"
        );
    }

    #[test]
    fn lossy_sim_transport_duplicate_queue_limit_and_cleanup() {
        let dup_cfg = LossySimConfig {
            duplicate_permille: 1000,
            ..LossySimConfig::default()
        };
        let sim = SimulatedNetwork::new(dup_cfg).expect("sim");
        let mut sender = sim.endpoint(0).expect("sender");
        let mut receiver = sim.endpoint(0).expect("receiver");
        let dst = receiver.local_addr().expect("dst");
        sender.send_datagram(dst, b"dup").expect("send");
        assert_eq!(sim.stats().expect("stats").duplicated, 1);
        assert_eq!(sim.queued_len().expect("queued"), 2);
        sim.advance_to(0).expect("advance");
        let mut buf = [0_u8; 16];
        let mut count = 0_usize;
        while let Some((len, _)) = receiver.recv_datagram(&mut buf).expect("recv") {
            assert_eq!(&buf[..len], b"dup");
            count += 1;
        }
        assert_eq!(count, 2);
        assert_eq!(sim.stats().expect("stats").delivered, 2);

        let queue_cfg = LossySimConfig {
            latency_ms: 100,
            max_queued: 2,
            ..LossySimConfig::default()
        };
        let sim = SimulatedNetwork::new(queue_cfg).expect("sim");
        let mut sender = sim.endpoint(0).expect("sender");
        let mut receiver = sim.endpoint(0).expect("receiver");
        let dst = receiver.local_addr().expect("dst");
        sender.send_datagram(dst, b"a").expect("first");
        sender.send_datagram(dst, b"b").expect("second");
        assert!(matches!(
            sender.send_datagram(dst, b"c"),
            Err(NetError::QueueFull { capacity: 2, .. })
        ));
        sim.advance_to(100).expect("advance");
        let mut buf = [0_u8; 16];
        assert!(receiver.recv_datagram(&mut buf).expect("recv").is_some());
        assert!(receiver.recv_datagram(&mut buf).expect("recv").is_some());
        assert!(receiver.recv_datagram(&mut buf).expect("recv").is_none());
    }
}
