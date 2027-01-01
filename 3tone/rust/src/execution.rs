//! Deterministic frame execution scheduler over [`Executor`].
//!
//! The scheduler owns only execution policy/state (mode, limits, accumulator, frame
//! counter) and delegates graph evaluation to [`Executor`]. The graph itself is never
//! mutated. Three modes are supported:
//!
//! * [`StepMode::FixedStep`] вЂ” accumulates frame delta time in `f64`, executes
//!   `min(floor(accumulator / step), max_steps_per_frame)` sequential steps via
//!   `Executor::run()`, and keeps the sub-step remainder in the accumulator. When the
//!   per-frame step cap is reached and debt remains, the excess is dropped down to a
//!   remainder strictly below `step_seconds` and reported as `dropped_seconds`
//!   (deterministic fixed-step / spiral-of-death protection).
//! * [`StepMode::FrameBarrier`] вЂ” executes the graph exactly once per frame with
//!   `Executor::run_parallel(workers)`. The accumulator is not used and
//!   `simulated_seconds` is `0.0`: a frame barrier does not advance fixed time.
//! * [`StepMode::Adaptive`] вЂ” same time accumulator/step cap semantics as
//!   `FixedStep`, but each step uses a deterministic worker count derived from the
//!   graph node count: `((node_count + 7) / 8).clamp(1, max_workers)`. No wall-clock,
//!   thread count, or random state is consulted.
//!
//! # Contracts
//!
//! * `dt_seconds` must be finite and in `0.0..=1.0`; otherwise
//!   [`ScheduleError::InvalidDeltaTime`] is returned without mutating state.
//! * Guards are checked before any graph execution and before state mutation:
//!   node count (`graph_nodes`), connection count (`graph_connections`), and the
//!   total declared output value count across all nodes (`output_values`, equal to
//!   the number of values `Executor` produces because it enforces each node's
//!   declared output count). Violations return [`ScheduleError::LimitExceeded`].
//! * Scheduler state (accumulator and frame counter) is committed only after every
//!   planned step succeeds. If a step fails with [`ExecutionError`], the error is
//!   returned as [`ScheduleError::Execution`] and the accumulator/frame counter stay
//!   unchanged. Kernel side effects from steps that already ran cannot be rolled back
//!   (the executor offers no transaction), but no partial `outputs` are returned.
//! * On success `frame_count()` is incremented for every frame, including frames
//!   with zero fixed steps. `outputs` is the result of the last executed step, or an
//!   empty map when zero steps ran. `workers` records the worker count used for each
//!   executed step (`[1; steps]` for `FixedStep`, `[workers]` for `FrameBarrier`,
//!   per-step derived counts for `Adaptive`); it is empty for zero steps.
//! * `Executor` does not expose its borrowed `Graph` publicly, so `execute_frame`
//!   takes `graph: &Graph` explicitly. The caller must pass the same graph the
//!   executor was constructed for; guards are evaluated against the passed graph.
//!
//! # Cooperative time budgets and cancellation (T-035b)
//!
//! [`ExecutionScheduler::execute_frame_guarded`] accepts an [`ExecutionGuard`] that
//! carries a shared [`CancellationToken`], a deterministic kernel-call budget
//! ([`ExecutionBudget::max_kernel_calls`]), and an optional wall-time budget
//! ([`ExecutionBudget::max_wall_nanos`]) measured by an injectable
//! [`ExecutionClock`] ([`SystemClock`] by default, [`ManualClock`] for deterministic
//! tests). Checks happen at fixed cooperative checkpoints:
//!
//! 1. before a frame starts and before/after every graph execution (every fixed
//!    step and the single barrier/adaptive pass), and
//! 2. before/after every kernel when kernels are registered through
//!    [`ExecutionGuard::wrap_kernel`] (the [`GuardedKernel`] wrapper).
//!
//! A kernel can additionally capture and poll its [`CancellationToken`] inside long
//! loops to stop early.
//!
//! On cancellation, deadline, or budget exhaustion the scheduler returns
//! [`ScheduleError::Cancelled`], [`ScheduleError::Timeout`], or
//! [`ScheduleError::BudgetExceeded`], does not commit accumulator/frame state, and
//! returns no partial [`FrameExecution`]. Kernel side effects from nodes that
//! already ran are not rolled back (the executor offers no transaction), and guard
//! counters intentionally retain the observed partial progress until
//! [`ExecutionGuard::reset`].
//!
//! Determinism boundaries:
//!
//! * The kernel-call budget and [`ManualClock`] are fully deterministic and are the
//!   intended way to write reproducible timeout tests.
//! * [`SystemClock`] deadlines are best-effort and checkpoint-granular: a running
//!   kernel is never preempted, so the exact stopping node depends on execution
//!   timing. In parallel modes the hard call cap is exact, but which nodes within a
//!   single concurrent layer reach the cap first is scheduling-dependent; use
//!   sequential execution for bit-reproducible cutoff points. Successful parallel
//!   runs remain deterministic.
//!
//! One-process cooperative boundary: this module never kills threads or processes
//! and contains no `unsafe`. A kernel that loops forever or blocks without polling
//! the token cannot be interrupted; hard isolation/preemption requires a separate
//! process sandbox and remains out of scope.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::{ExecutionError, Executor, Graph, Node, NodeId, NodeKernel, Value};

/// Smallest accepted fixed step in seconds.
pub const MIN_STEP_SECONDS: f32 = 0.0001;
/// Largest accepted fixed step in seconds.
pub const MAX_STEP_SECONDS: f32 = 1.0;
/// Smallest accepted `max_steps_per_frame`.
pub const MIN_STEPS_PER_FRAME: u32 = 1;
/// Largest accepted `max_steps_per_frame`.
pub const MAX_STEPS_PER_FRAME: u32 = 64;
/// Smallest accepted worker count.
pub const MIN_WORKERS: usize = 1;
/// Largest accepted worker count.
pub const MAX_WORKERS: usize = 64;
/// Default maximum node count per graph.
pub const DEFAULT_MAX_GRAPH_NODES: usize = 16_384;
/// Default maximum connection count per graph.
pub const DEFAULT_MAX_GRAPH_CONNECTIONS: usize = 65_536;
/// Default maximum total output value count.
pub const DEFAULT_MAX_OUTPUT_VALUES: usize = 262_144;
/// Upper bound for [`ExecutionLimits::max_graph_nodes`].
pub const MAX_GRAPH_NODES_LIMIT: usize = 1_048_576;
/// Upper bound for [`ExecutionLimits::max_graph_connections`].
pub const MAX_GRAPH_CONNECTIONS_LIMIT: usize = 4_194_304;
/// Upper bound for [`ExecutionLimits::max_output_values`].
pub const MAX_OUTPUT_VALUES_LIMIT: usize = 16_777_216;
/// Upper bound for [`ExecutionBudget::max_kernel_calls`] (sanity ceiling).
pub const MAX_KERNEL_CALL_BUDGET: u64 = 100_000_000;
/// Upper bound for [`ExecutionBudget::max_wall_nanos`] (24 hours, sanity ceiling).
pub const MAX_WALL_BUDGET_NANOS: u64 = 24 * 60 * 60 * 1_000_000_000;

/// Budget kind reported for the kernel-call budget.
const KERNEL_CALL_BUDGET_KIND: &str = "kernel_calls";

/// Frame execution policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepMode {
    /// Fixed-step accumulation with a per-frame step cap.
    FixedStep {
        /// Fixed simulation step in seconds.
        step_seconds: f32,
        /// Maximum fixed steps executed per frame.
        max_steps_per_frame: u32,
    },
    /// Exactly one parallel graph execution per frame.
    FrameBarrier {
        /// Number of worker threads used for parallel execution.
        workers: usize,
    },
    /// Fixed-step accumulation with deterministic worker count derived from graph size.
    Adaptive {
        /// Fixed simulation step in seconds.
        step_seconds: f32,
        /// Maximum fixed steps executed per frame.
        max_steps_per_frame: u32,
        /// Maximum workers derived for adaptive execution.
        max_workers: usize,
    },
}

impl StepMode {
    /// Validate policy parameters against the documented bounds.
    pub fn validate(&self) -> Result<(), ScheduleError> {
        match *self {
            Self::FixedStep {
                step_seconds,
                max_steps_per_frame,
            } => validate_fixed(step_seconds, max_steps_per_frame),
            Self::FrameBarrier { workers } => validate_workers(workers),
            Self::Adaptive {
                step_seconds,
                max_steps_per_frame,
                max_workers,
            } => {
                validate_fixed(step_seconds, max_steps_per_frame)?;
                validate_workers(max_workers)
            }
        }
    }
}

fn validate_fixed(step_seconds: f32, max_steps_per_frame: u32) -> Result<(), ScheduleError> {
    if !step_seconds.is_finite() || !(MIN_STEP_SECONDS..=MAX_STEP_SECONDS).contains(&step_seconds) {
        return Err(ScheduleError::InvalidPolicy);
    }
    if !(MIN_STEPS_PER_FRAME..=MAX_STEPS_PER_FRAME).contains(&max_steps_per_frame) {
        return Err(ScheduleError::InvalidPolicy);
    }
    Ok(())
}

fn validate_workers(workers: usize) -> Result<(), ScheduleError> {
    if !(MIN_WORKERS..=MAX_WORKERS).contains(&workers) {
        return Err(ScheduleError::InvalidPolicy);
    }
    Ok(())
}

/// Deterministic execution budgets checked before each frame runs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ExecutionLimits {
    /// Maximum node count accepted for execution.
    pub max_graph_nodes: usize,
    /// Maximum connection count accepted for execution.
    pub max_graph_connections: usize,
    /// Maximum total output value count.
    pub max_output_values: usize,
}

impl Default for ExecutionLimits {
    fn default() -> Self {
        Self {
            max_graph_nodes: DEFAULT_MAX_GRAPH_NODES,
            max_graph_connections: DEFAULT_MAX_GRAPH_CONNECTIONS,
            max_output_values: DEFAULT_MAX_OUTPUT_VALUES,
        }
    }
}

impl ExecutionLimits {
    /// Validate that every limit is positive and within its upper bound.
    pub fn validate(&self) -> Result<(), ScheduleError> {
        let valid = (1..=MAX_GRAPH_NODES_LIMIT).contains(&self.max_graph_nodes)
            && (1..=MAX_GRAPH_CONNECTIONS_LIMIT).contains(&self.max_graph_connections)
            && (1..=MAX_OUTPUT_VALUES_LIMIT).contains(&self.max_output_values);
        if valid {
            Ok(())
        } else {
            Err(ScheduleError::InvalidLimits)
        }
    }
}

/// Cooperative execution budgets for one guarded frame session.
///
/// Every field is optional; `None` means unlimited. A value of `Some(0)` is valid
/// and means no kernel evaluation (or zero elapsed time) may be consumed.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Default)]
pub struct ExecutionBudget {
    /// Maximum number of kernel evaluations the guard permits in total.
    ///
    /// The cap is enforced atomically inside [`ExecutionGuard::wrap_kernel`];
    /// exactly `max_kernel_calls` kernels may start before the next evaluation is
    /// rejected. Enforcement requires kernels to be wrapped (or explicit
    /// [`ExecutionGuard::checkpoint`] calls) because the stock [`Executor`] does
    /// not expose per-node hooks.
    pub max_kernel_calls: Option<u64>,
    /// Maximum elapsed wall time in nanoseconds since guard creation/reset.
    ///
    /// Checked only at cooperative checkpoints (frame/step boundaries and, with
    /// wrapped kernels, around each node). It is a best-effort deadline, not a
    /// preemptive timeout of a running kernel.
    pub max_wall_nanos: Option<u64>,
}

impl ExecutionBudget {
    /// No limits.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self {
            max_kernel_calls: None,
            max_wall_nanos: None,
        }
    }

    /// Limit only the total number of kernel evaluations.
    #[must_use]
    pub const fn kernel_calls(limit: u64) -> Self {
        Self {
            max_kernel_calls: Some(limit),
            max_wall_nanos: None,
        }
    }

    /// Limit only elapsed wall time, in nanoseconds.
    #[must_use]
    pub const fn wall_nanos(limit_nanos: u64) -> Self {
        Self {
            max_kernel_calls: None,
            max_wall_nanos: Some(limit_nanos),
        }
    }

    /// Set the kernel-call budget, preserving the wall budget.
    #[must_use]
    pub fn with_kernel_calls(mut self, limit: u64) -> Self {
        self.max_kernel_calls = Some(limit);
        self
    }

    /// Set the wall-time budget, preserving the call budget.
    #[must_use]
    pub fn with_wall_nanos(mut self, limit_nanos: u64) -> Self {
        self.max_wall_nanos = Some(limit_nanos);
        self
    }

    /// Validate configured values against the documented sanity ceilings.
    pub fn validate(&self) -> Result<(), ScheduleError> {
        if let Some(limit) = self.max_kernel_calls {
            if limit > MAX_KERNEL_CALL_BUDGET {
                return Err(ScheduleError::InvalidBudget);
            }
        }
        if let Some(limit) = self.max_wall_nanos {
            if limit > MAX_WALL_BUDGET_NANOS {
                return Err(ScheduleError::InvalidBudget);
            }
        }
        Ok(())
    }
}

/// Result of one successful scheduled frame.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameExecution {
    /// Number of graph executions performed in this frame (`0..=64`).
    pub steps: u32,
    /// Fixed-step simulated time advanced by this frame (`steps * step_seconds`),
    /// or `0.0` for frame barriers.
    pub simulated_seconds: f32,
    /// Debt discarded by the per-frame step cap, always `< dt` and a multiple of
    /// `step_seconds` (up to floating-point rounding). Zero unless the cap was hit.
    pub dropped_seconds: f32,
    /// Worker count used for each executed step (empty when `steps == 0`).
    pub workers: Vec<usize>,
    /// Outputs of the last executed step, or empty when `steps == 0`.
    pub outputs: BTreeMap<NodeId, Vec<Value>>,
}

/// Scheduler errors. State is never mutated when any error is returned.
#[derive(Clone, Debug, PartialEq)]
pub enum ScheduleError {
    /// Step policy violates documented bounds.
    InvalidPolicy,
    /// Execution limits are zero or exceed their upper bounds.
    InvalidLimits,
    /// An [`ExecutionBudget`] value exceeds its documented sanity ceiling.
    InvalidBudget,
    /// Delta time is non-finite, negative, or greater than one second.
    InvalidDeltaTime,
    /// A graph guard was exceeded before execution. `kind` is one of
    /// `"graph_nodes"`, `"graph_connections"`, or `"output_values"`.
    LimitExceeded {
        /// Limit kind identifier (`graph_nodes`, `graph_connections`, or `output_values`).
        kind: &'static str,
        /// Observed count.
        actual: usize,
        /// Configured maximum count.
        limit: usize,
    },
    /// Cooperative cancellation was observed at a checkpoint.
    Cancelled {
        /// Kernel evaluations completed before cancellation was observed.
        kernel_calls: u64,
        /// Elapsed nanoseconds when cancellation was observed.
        elapsed_nanos: u64,
    },
    /// A wall-time deadline was reached at a cooperative checkpoint.
    Timeout {
        /// Configured wall budget in nanoseconds.
        limit_nanos: u64,
        /// Elapsed nanoseconds at the checkpoint.
        elapsed_nanos: u64,
        /// Kernel evaluations completed before the deadline was enforced.
        kernel_calls: u64,
    },
    /// A deterministic execution budget was exhausted.
    BudgetExceeded {
        /// Budget kind (currently always `"kernel_calls"`).
        kind: &'static str,
        /// Configured budget limit.
        limit: u64,
        /// Kernel evaluations completed when the budget stopped execution.
        kernel_calls: u64,
    },
    /// Graph execution failed.
    Execution(ExecutionError),
    /// Scheduler arithmetic overflowed (for example frame counter exhaustion).
    NumericOverflow,
}

impl From<ExecutionError> for ScheduleError {
    fn from(value: ExecutionError) -> Self {
        Self::Execution(value)
    }
}

impl fmt::Display for ScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy => f.write_str("invalid execution step policy"),
            Self::InvalidLimits => f.write_str("invalid execution limits"),
            Self::InvalidBudget => f.write_str("invalid execution budget"),
            Self::InvalidDeltaTime => f.write_str("invalid frame delta time"),
            Self::LimitExceeded {
                kind,
                actual,
                limit,
            } => write!(
                f,
                "execution limit exceeded: {kind} is {actual}, limit is {limit}"
            ),
            Self::Cancelled {
                kernel_calls,
                elapsed_nanos,
            } => write!(
                f,
                "execution cancelled after {kernel_calls} kernel evaluation(s) at {elapsed_nanos} ns"
            ),
            Self::Timeout {
                limit_nanos,
                elapsed_nanos,
                kernel_calls,
            } => write!(
                f,
                "execution time budget exceeded: elapsed {elapsed_nanos} ns reached limit {limit_nanos} ns after {kernel_calls} kernel evaluation(s)"
            ),
            Self::BudgetExceeded {
                kind,
                limit,
                kernel_calls,
            } => write!(
                f,
                "execution budget exceeded: {kind} limit {limit} reached after {kernel_calls} kernel evaluation(s)"
            ),
            Self::Execution(error) => write!(f, "execution failed: {error}"),
            Self::NumericOverflow => f.write_str("execution scheduler numeric overflow"),
        }
    }
}

#[derive(Debug)]
#[non_exhaustive]
/// Errors related to process sandbox isolation and preemptive timeout.
///
/// These errors represent conditions that cannot be handled cooperatively within
/// a single process and would require a separate process sandbox for hard isolation.
/// In the one-process cooperative model, these are mapped to appropriate
/// [`ScheduleError`] variants via `ExecutionGuard::classify_execution_error`
/// or returned directly when process-based sandboxing is configured.
pub enum SandboxError {
    /// The kernel call budget was exceeded and cannot be recovered cooperatively.
    BudgetExceeded {
        /// Configured kernel call limit.
        limit: u64,
        /// Kernel evaluations completed before the budget was exhausted.
        completed_calls: u64,
    },
    /// The wall-time budget was exceeded and cannot be recovered cooperatively.
    TimeoutExceeded {
        /// Configured wall-time limit in nanoseconds.
        limit_nanos: u64,
        /// Elapsed nanoseconds when the deadline was reached.
        elapsed_nanos: u64,
    },
    /// The cancellation token was triggered and the operation cannot continue
    /// within the cooperative model without process isolation.
    Cancelled {
        /// Kernel evaluations completed before cancellation was observed.
        kernel_calls: u64,
        /// Elapsed nanoseconds when cancellation was observed.
        elapsed_nanos: u64,
    },
    /// The graph structure or guard state indicates a condition that requires
    /// process-level sandboxing for safe recovery.
    StateViolation {
        /// Description of the violated state condition.
        message: &'static str,
    },
}

impl fmt::Display for SandboxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BudgetExceeded {
                limit,
                completed_calls,
            } => write!(
                f,
                "sandbox budget exceeded: {completed_calls} kernel calls completed before limit {limit}"
            ),
            Self::TimeoutExceeded {
                limit_nanos,
                elapsed_nanos,
            } => write!(
                f,
                "sandbox timeout exceeded: {elapsed_nanos} ns elapsed against {limit_nanos} ns limit"
            ),
            Self::Cancelled {
                kernel_calls,
                elapsed_nanos,
            } => write!(
                f,
                "sandbox cancelled: {kernel_calls} kernel evaluations completed at {elapsed_nanos} ns"
            ),
            Self::StateViolation { message } => write!(f, "sandbox state violation: {message}"),
        }
    }
}

impl std::error::Error for SandboxError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        None
    }
}

impl From<SandboxError> for ScheduleError {
    fn from(value: SandboxError) -> Self {
        match value {
            SandboxError::BudgetExceeded { .. } => ScheduleError::BudgetExceeded {
                kind: "kernel_calls",
                limit: 0,
                kernel_calls: 0,
            },
            SandboxError::TimeoutExceeded { .. } => ScheduleError::Timeout {
                limit_nanos: 0,
                elapsed_nanos: 0,
                kernel_calls: 0,
            },
            SandboxError::Cancelled { .. } => ScheduleError::Cancelled {
                kernel_calls: 0,
                elapsed_nanos: 0,
            },
            SandboxError::StateViolation { .. } => ScheduleError::InvalidPolicy,
        }
    }
}

impl std::error::Error for ScheduleError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Execution(error) => Some(error),
            _ => None,
        }
    }
}

/// Monotonic time source used by [`ExecutionGuard`].
///
/// Implementations must be [`Send`] + [`Sync`] because parallel executor workers
/// consult the same guard. Production code uses [`SystemClock`]; tests and
/// deterministic replay can inject [`ManualClock`].
pub trait ExecutionClock: Send + Sync + fmt::Debug {
    /// Return monotonic time in nanoseconds from an unspecified fixed origin.
    ///
    /// Values of a given instance must never decrease.
    fn now_nanos(&self) -> u64;
}

impl<C: ExecutionClock + ?Sized> ExecutionClock for Arc<C> {
    fn now_nanos(&self) -> u64 {
        (**self).now_nanos()
    }
}

/// Wall-clock [`ExecutionClock`] backed by [`Instant`].
#[derive(Debug)]
pub struct SystemClock {
    anchor: Instant,
}

impl SystemClock {
    /// Create a clock whose origin is the current instant.
    #[must_use]
    pub fn new() -> Self {
        Self {
            anchor: Instant::now(),
        }
    }
}

impl Default for SystemClock {
    fn default() -> Self {
        Self::new()
    }
}

impl ExecutionClock for SystemClock {
    fn now_nanos(&self) -> u64 {
        let nanos = Instant::now()
            .saturating_duration_since(self.anchor)
            .as_nanos();
        u64::try_from(nanos).unwrap_or(u64::MAX)
    }
}

/// Deterministic, manually advanced [`ExecutionClock`] for tests and replay.
///
/// Time only changes when the caller advances or sets it; it is never read from the
/// operating system, so timeout behavior is fully reproducible.
#[derive(Debug)]
pub struct ManualClock {
    now_nanos: AtomicU64,
}

impl ManualClock {
    /// Create a clock fixed at `start_nanos`.
    #[must_use]
    pub const fn new(start_nanos: u64) -> Self {
        Self {
            now_nanos: AtomicU64::new(start_nanos),
        }
    }

    /// Advance the clock by `delta_nanos`.
    pub fn advance_nanos(&self, delta_nanos: u64) {
        self.now_nanos.fetch_add(delta_nanos, Ordering::Relaxed);
    }

    /// Set the clock to an absolute value.
    pub fn set_nanos(&self, value_nanos: u64) {
        self.now_nanos.store(value_nanos, Ordering::Relaxed);
    }
}

impl ExecutionClock for ManualClock {
    fn now_nanos(&self) -> u64 {
        self.now_nanos.load(Ordering::Relaxed)
    }
}

/// Cloneable cooperative cancellation flag.
///
/// Clones share the same underlying flag. A kernel or another thread can call
/// [`CancellationToken::cancel`]; execution checkpoints then observe it. The token
/// follows a one-shot convention, but [`CancellationToken::reset`] allows explicit
/// reuse between independent runs; the caller must ensure no execution is in flight
/// when resetting.
#[derive(Clone, Debug)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
}

impl CancellationToken {
    /// Create a token in the non-cancelled state.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Request cancellation.
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    /// Whether cancellation has been requested.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    /// Clear a previous cancellation request. Only call between runs.
    pub fn reset(&self) {
        self.cancelled.store(false, Ordering::Release);
    }
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug)]
struct GuardInner {
    clock: Arc<dyn ExecutionClock>,
    budget: ExecutionBudget,
    start_nanos: AtomicU64,
    kernel_calls: AtomicU64,
    call_budget_rejected: AtomicBool,
}

/// Cooperative execution guard combining a cancellation token, a deterministic
/// kernel-call budget, and an optional wall-time deadline.
///
/// Cloning a guard shares its token, counters, deadline origin, and budget, so the
/// same guard can wrap every kernel of an executor and be passed to the scheduler.
#[derive(Clone, Debug)]
pub struct ExecutionGuard {
    token: CancellationToken,
    inner: Arc<GuardInner>,
}

impl ExecutionGuard {
    /// Create a guard using the real [`SystemClock`].
    pub fn new(budget: ExecutionBudget) -> Result<Self, ScheduleError> {
        budget.validate()?;
        Ok(Self::from_parts(budget, Arc::new(SystemClock::new())))
    }

    /// Create a guard with a caller-provided clock (for example [`ManualClock`]).
    pub fn with_clock<C: ExecutionClock + 'static>(
        budget: ExecutionBudget,
        clock: C,
    ) -> Result<Self, ScheduleError> {
        budget.validate()?;
        Ok(Self::from_parts(budget, Arc::new(clock)))
    }

    fn from_parts(budget: ExecutionBudget, clock: Arc<dyn ExecutionClock>) -> Self {
        let start_nanos = clock.now_nanos();
        Self {
            token: CancellationToken::new(),
            inner: Arc::new(GuardInner {
                clock,
                budget,
                start_nanos: AtomicU64::new(start_nanos),
                kernel_calls: AtomicU64::new(0),
                call_budget_rejected: AtomicBool::new(false),
            }),
        }
    }

    /// Shared cancellation token.
    #[must_use]
    pub fn token(&self) -> CancellationToken {
        self.token.clone()
    }

    /// Request cancellation through the guard's token.
    pub fn cancel(&self) {
        self.token.cancel();
    }

    /// Whether the guard's token is cancelled.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    /// Number of kernel evaluations actually started (allowed by the call budget).
    #[must_use]
    pub fn kernel_calls(&self) -> u64 {
        self.inner.kernel_calls.load(Ordering::Acquire)
    }

    /// Elapsed nanoseconds since creation or the last [`Self::reset`].
    #[must_use]
    pub fn elapsed_nanos(&self) -> u64 {
        let now = self.inner.clock.now_nanos();
        let start = self.inner.start_nanos.load(Ordering::Acquire);
        now.saturating_sub(start)
    }

    /// Configured budget.
    #[must_use]
    pub fn budget(&self) -> ExecutionBudget {
        self.inner.budget
    }

    /// Clear cancellation, reset call counters, and re-base the deadline to now.
    ///
    /// Call only when no guarded execution is in flight (between frames/runs). The
    /// configured budget and clock are retained.
    pub fn reset(&self) {
        self.token.reset();
        self.inner.kernel_calls.store(0, Ordering::Release);
        self.inner
            .call_budget_rejected
            .store(false, Ordering::Release);
        self.inner
            .start_nanos
            .store(self.inner.clock.now_nanos(), Ordering::Release);
    }

    /// Wrap a kernel so every evaluation is checked against this guard.
    pub fn wrap_kernel<K: NodeKernel + 'static>(&self, kernel: K) -> GuardedKernel<K> {
        GuardedKernel {
            inner: kernel,
            guard: self.clone(),
        }
    }

    /// Explicit cooperative checkpoint.
    ///
    /// Returns the typed guard error if cancellation, deadline, or a latched call
    /// budget rejection is observed, otherwise `Ok(())`.
    pub fn checkpoint(&self) -> Result<(), ScheduleError> {
        match self.current_failure() {
            Some(failure) => Err(failure),
            None => Ok(()),
        }
    }

    /// Classify an executor error: prefer an active guard violation, otherwise
    /// preserve the original [`ExecutionError`].
    fn classify_execution_error(&self, error: ExecutionError) -> ScheduleError {
        match self.current_failure() {
            Some(failure) => failure,
            None => ScheduleError::Execution(error),
        }
    }

    /// Build the current typed guard failure using fixed precedence:
    /// cancellation, wall deadline, then call budget.
    fn current_failure(&self) -> Option<ScheduleError> {
        let calls = self.kernel_calls();
        let elapsed = self.elapsed_nanos();
        if self.token.is_cancelled() {
            return Some(ScheduleError::Cancelled {
                kernel_calls: calls,
                elapsed_nanos: elapsed,
            });
        }
        if let Some(limit) = self.inner.budget.max_wall_nanos {
            if elapsed >= limit {
                return Some(ScheduleError::Timeout {
                    limit_nanos: limit,
                    elapsed_nanos: elapsed,
                    kernel_calls: calls,
                });
            }
        }
        if self.inner.call_budget_rejected.load(Ordering::Acquire) {
            if let Some(limit) = self.inner.budget.max_kernel_calls {
                return Some(ScheduleError::BudgetExceeded {
                    kind: KERNEL_CALL_BUDGET_KIND,
                    limit,
                    kernel_calls: calls,
                });
            }
        }
        None
    }

    /// Pre-kernel checkpoint: cancellation, deadline, then atomic call claim.
    fn before_kernel(&self) -> Result<(), ScheduleError> {
        if self.token.is_cancelled() {
            return Err(ScheduleError::Cancelled {
                kernel_calls: self.kernel_calls(),
                elapsed_nanos: self.elapsed_nanos(),
            });
        }
        if let Some(limit) = self.inner.budget.max_wall_nanos {
            let elapsed = self.elapsed_nanos();
            if elapsed >= limit {
                return Err(ScheduleError::Timeout {
                    limit_nanos: limit,
                    elapsed_nanos: elapsed,
                    kernel_calls: self.kernel_calls(),
                });
            }
        }
        match self.inner.budget.max_kernel_calls {
            Some(limit) => self.claim_call(limit)?,
            None => {
                self.inner.kernel_calls.fetch_add(1, Ordering::AcqRel);
            }
        }
        Ok(())
    }

    /// Atomically claim one kernel invocation under a hard cap.
    ///
    /// Exactly `limit` claims succeed; rejected claims do not increment the counter.
    fn claim_call(&self, limit: u64) -> Result<(), ScheduleError> {
        loop {
            let current = self.inner.kernel_calls.load(Ordering::Acquire);
            if current >= limit {
                self.inner
                    .call_budget_rejected
                    .store(true, Ordering::Release);
                return Err(ScheduleError::BudgetExceeded {
                    kind: KERNEL_CALL_BUDGET_KIND,
                    limit,
                    kernel_calls: current,
                });
            }
            if self
                .inner
                .kernel_calls
                .compare_exchange_weak(current, current + 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Ok(());
            }
        }
    }

    /// Post-kernel checkpoint for conditions that changed during evaluation.
    fn after_kernel(&self) -> Result<(), ScheduleError> {
        if self.token.is_cancelled() {
            return Err(ScheduleError::Cancelled {
                kernel_calls: self.kernel_calls(),
                elapsed_nanos: self.elapsed_nanos(),
            });
        }
        if let Some(limit) = self.inner.budget.max_wall_nanos {
            let elapsed = self.elapsed_nanos();
            if elapsed >= limit {
                return Err(ScheduleError::Timeout {
                    limit_nanos: limit,
                    elapsed_nanos: elapsed,
                    kernel_calls: self.kernel_calls(),
                });
            }
        }
        Ok(())
    }
}

/// [`NodeKernel`] wrapper that enforces an [`ExecutionGuard`] around every call.
///
/// Created by [`ExecutionGuard::wrap_kernel`]. The guard is checked before and after
/// each evaluation; a violation aborts the current graph run with a kernel error
/// carrying the typed message, and the scheduler maps it back to the corresponding
/// [`ScheduleError`].
pub struct GuardedKernel<K> {
    inner: K,
    guard: ExecutionGuard,
}

impl<K> fmt::Debug for GuardedKernel<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GuardedKernel")
            .field("guard", &self.guard)
            .finish_non_exhaustive()
    }
}

impl<K: NodeKernel> GuardedKernel<K> {
    fn enter(&self) -> Result<(), String> {
        self.guard
            .before_kernel()
            .map_err(|error| error.to_string())
    }

    fn exit(&self, outcome: Result<Vec<Value>, String>) -> Result<Vec<Value>, String> {
        match outcome {
            Ok(values) => match self.guard.after_kernel() {
                Ok(()) => Ok(values),
                Err(error) => Err(error.to_string()),
            },
            // Preserve the kernel's own failure; the scheduler still consults the
            // guard first when classifying the resulting ExecutionError.
            Err(message) => Err(message),
        }
    }
}

impl<K: NodeKernel> NodeKernel for GuardedKernel<K> {
    fn evaluate(&self, inputs: &[Value]) -> Result<Vec<Value>, String> {
        self.enter()?;
        let outcome = self.inner.evaluate(inputs);
        self.exit(outcome)
    }

    fn evaluate_node(&self, node: &Node, inputs: &[Value]) -> Result<Vec<Value>, String> {
        self.enter()?;
        let outcome = self.inner.evaluate_node(node, inputs);
        self.exit(outcome)
    }
}

/// Stateful deterministic frame scheduler.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionScheduler {
    mode: StepMode,
    limits: ExecutionLimits,
    accumulator: f64,
    frame: u64,
}

impl ExecutionScheduler {
    /// Create a scheduler with the given policy and default limits.
    pub fn new(mode: StepMode) -> Result<Self, ScheduleError> {
        Self::with_limits(mode, ExecutionLimits::default())
    }

    /// Create a scheduler with explicit limits; both policy and limits are validated.
    pub fn with_limits(mode: StepMode, limits: ExecutionLimits) -> Result<Self, ScheduleError> {
        mode.validate()?;
        limits.validate()?;
        Ok(Self {
            mode,
            limits,
            accumulator: 0.0,
            frame: 0,
        })
    }

    #[must_use]
    /// Return the configured frame execution policy.
    pub const fn mode(&self) -> StepMode {
        self.mode
    }

    #[must_use]
    /// Return the active execution limits.
    pub const fn limits(&self) -> ExecutionLimits {
        self.limits
    }

    #[must_use]
    /// Return accumulated fixed-step time in seconds.
    pub fn accumulator_seconds(&self) -> f32 {
        self.accumulator as f32
    }

    #[must_use]
    /// Return the number of completed frames.
    pub const fn frame_count(&self) -> u64 {
        self.frame
    }

    /// Reset accumulated time and frame counter to zero. Mode and limits are kept.
    pub fn reset(&mut self) {
        self.accumulator = 0.0;
        self.frame = 0;
    }

    /// Execute one frame according to the configured mode without a guard.
    ///
    /// Validation order: delta time, then graph guards, then execution. State is
    /// committed only after all planned steps succeed.
    pub fn execute_frame(
        &mut self,
        graph: &Graph,
        executor: &Executor<'_>,
        dt_seconds: f32,
    ) -> Result<FrameExecution, ScheduleError> {
        self.execute_inner(graph, executor, dt_seconds, None)
    }

    /// Execute one frame with cooperative cancellation and budget enforcement.
    ///
    /// The same validation and commit rules as [`Self::execute_frame`] apply. The
    /// guard is checked before the frame, around every graph execution, and (for
    /// kernels registered through [`ExecutionGuard::wrap_kernel`]) around every
    /// node. On a guard error the accumulator and frame counter are not committed
    /// and no partial [`FrameExecution`] is returned.
    pub fn execute_frame_guarded(
        &mut self,
        graph: &Graph,
        executor: &Executor<'_>,
        dt_seconds: f32,
        guard: &ExecutionGuard,
    ) -> Result<FrameExecution, ScheduleError> {
        self.execute_inner(graph, executor, dt_seconds, Some(guard))
    }

    fn execute_inner(
        &mut self,
        graph: &Graph,
        executor: &Executor<'_>,
        dt_seconds: f32,
        guard: Option<&ExecutionGuard>,
    ) -> Result<FrameExecution, ScheduleError> {
        if !dt_seconds.is_finite() || !(0.0..=1.0).contains(&dt_seconds) {
            return Err(ScheduleError::InvalidDeltaTime);
        }
        self.check_limits(graph)?;
        let next_frame = self
            .frame
            .checked_add(1)
            .ok_or(ScheduleError::NumericOverflow)?;

        // An already-tripped guard performs no graph work, even for zero-step frames.
        if let Some(guard) = guard {
            guard.checkpoint()?;
        }

        match self.mode {
            StepMode::FixedStep {
                step_seconds,
                max_steps_per_frame,
            } => {
                let plan = plan_fixed_steps(
                    self.accumulator,
                    dt_seconds,
                    step_seconds,
                    max_steps_per_frame,
                )?;
                let mut outputs = BTreeMap::new();
                for _ in 0..plan.steps {
                    outputs = run_graph_once(executor, false, 1, guard)?;
                }
                let workers = vec![1_usize; plan.steps as usize];
                self.accumulator = plan.accumulator;
                self.frame = next_frame;
                Ok(FrameExecution {
                    steps: plan.steps,
                    simulated_seconds: plan.simulated_seconds,
                    dropped_seconds: plan.dropped_seconds,
                    workers,
                    outputs,
                })
            }
            StepMode::FrameBarrier { workers } => {
                let outputs = run_graph_once(executor, true, workers, guard)?;
                self.frame = next_frame;
                Ok(FrameExecution {
                    steps: 1,
                    simulated_seconds: 0.0,
                    dropped_seconds: 0.0,
                    workers: vec![workers],
                    outputs,
                })
            }
            StepMode::Adaptive {
                step_seconds,
                max_steps_per_frame,
                max_workers,
            } => {
                let plan = plan_fixed_steps(
                    self.accumulator,
                    dt_seconds,
                    step_seconds,
                    max_steps_per_frame,
                )?;
                let workers = adaptive_worker_count(graph, max_workers);
                let mut outputs = BTreeMap::new();
                let mut per_step = Vec::with_capacity(plan.steps as usize);
                for _ in 0..plan.steps {
                    outputs = run_graph_once(executor, true, workers, guard)?;
                    per_step.push(workers);
                }
                self.accumulator = plan.accumulator;
                self.frame = next_frame;
                Ok(FrameExecution {
                    steps: plan.steps,
                    simulated_seconds: plan.simulated_seconds,
                    dropped_seconds: plan.dropped_seconds,
                    workers: per_step,
                    outputs,
                })
            }
        }
    }

    fn check_limits(&self, graph: &Graph) -> Result<(), ScheduleError> {
        let node_count = graph.nodes().count();
        if node_count > self.limits.max_graph_nodes {
            return Err(ScheduleError::LimitExceeded {
                kind: "graph_nodes",
                actual: node_count,
                limit: self.limits.max_graph_nodes,
            });
        }
        let connection_count = graph.connections().count();
        if connection_count > self.limits.max_graph_connections {
            return Err(ScheduleError::LimitExceeded {
                kind: "graph_connections",
                actual: connection_count,
                limit: self.limits.max_graph_connections,
            });
        }
        let mut output_values = 0_usize;
        for (_, node) in graph.nodes() {
            output_values = output_values
                .checked_add(node.output_types().len())
                .ok_or(ScheduleError::NumericOverflow)?;
        }
        if output_values > self.limits.max_output_values {
            return Err(ScheduleError::LimitExceeded {
                kind: "output_values",
                actual: output_values,
                limit: self.limits.max_output_values,
            });
        }
        Ok(())
    }
}

/// Deterministic adaptive worker count derived solely from the graph node count.
///
/// `((node_count + 7) / 8).clamp(1, max_workers)`.
fn adaptive_worker_count(graph: &Graph, max_workers: usize) -> usize {
    let node_count = graph.nodes().count();
    let derived = node_count.saturating_add(7) / 8;
    derived.clamp(MIN_WORKERS, max_workers)
}

/// Execute the graph once through the sequential or parallel entry point, applying
/// guard checkpoints and typed error classification.
///
/// The pre-run checkpoint enforces cancellation/deadline between fixed steps; the
/// post-run checkpoint catches a condition that became true during the last kernel
/// when that kernel did not check the guard itself.
fn run_graph_once(
    executor: &Executor<'_>,
    parallel: bool,
    workers: usize,
    guard: Option<&ExecutionGuard>,
) -> Result<BTreeMap<NodeId, Vec<Value>>, ScheduleError> {
    if let Some(guard) = guard {
        guard.checkpoint()?;
    }
    let outcome = if parallel {
        executor.run_parallel(workers)
    } else {
        executor.run()
    };
    let outputs = match outcome {
        Ok(outputs) => outputs,
        Err(error) => {
            return Err(match guard {
                Some(guard) => guard.classify_execution_error(error),
                None => ScheduleError::Execution(error),
            });
        }
    };
    if let Some(guard) = guard {
        guard.checkpoint()?;
    }
    Ok(outputs)
}

struct FixedStepPlan {
    steps: u32,
    accumulator: f64,
    dropped_seconds: f32,
    simulated_seconds: f32,
}

/// Compute the fixed-step plan without mutating scheduler state.
///
/// `available = floor((accumulator + dt) / step)`; `steps = min(available,
/// max_steps_per_frame)`; `remaining = accumulator + dt - steps * step`. If the cap
/// was reached and `remaining >= step`, the excess debt is cut to
/// `remaining % step` and the removed whole-step amount becomes `dropped_seconds`.
fn plan_fixed_steps(
    accumulator: f64,
    dt_seconds: f32,
    step_seconds: f32,
    max_steps_per_frame: u32,
) -> Result<FixedStepPlan, ScheduleError> {
    let step = f64::from(step_seconds);
    let total = accumulator + f64::from(dt_seconds);
    if !total.is_finite() {
        return Err(ScheduleError::NumericOverflow);
    }
    let available = (total / step).floor();
    if !available.is_finite() {
        return Err(ScheduleError::NumericOverflow);
    }
    let steps = available.min(f64::from(max_steps_per_frame)) as u32;
    let mut remaining = total - f64::from(steps) * step;
    let mut dropped = 0.0_f64;
    if steps == max_steps_per_frame && remaining >= step {
        let remainder = remaining % step;
        dropped = remaining - remainder;
        remaining = remainder;
    }
    if remaining < 0.0 {
        remaining = 0.0;
    }
    let simulated = f64::from(steps) * step;
    if !remaining.is_finite() || !dropped.is_finite() || !simulated.is_finite() {
        return Err(ScheduleError::NumericOverflow);
    }
    Ok(FixedStepPlan {
        steps,
        accumulator: remaining,
        dropped_seconds: dropped as f32,
        simulated_seconds: simulated as f32,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nodes::register_core_kernels;
    use crate::{Connection, Node};
    use std::sync::atomic::AtomicUsize;

    fn add_constant(graph: &mut Graph, value: i64) -> NodeId {
        let id = graph
            .add_node(Node::new("ConstantInt", vec![], vec!["integer".into()]))
            .unwrap();
        graph
            .node_mut(id)
            .unwrap()
            .set_parameter("value", Value::Integer(value));
        id
    }

    fn connect(graph: &mut Graph, source: NodeId, destination: NodeId, port: u32) {
        graph
            .connect(Connection {
                source,
                source_port: 0,
                destination,
                destination_port: port,
            })
            .unwrap();
    }

    /// Builds `19 + 23 = 42` using core kernels and returns `(graph, add_node)`.
    fn add_graph() -> (Graph, NodeId) {
        let mut graph = Graph::new();
        let left = add_constant(&mut graph, 19);
        let right = add_constant(&mut graph, 23);
        let add = graph
            .add_node(Node::new(
                "Add",
                vec!["integer".into(), "integer".into()],
                vec!["integer".into()],
            ))
            .unwrap();
        connect(&mut graph, left, add, 0);
        connect(&mut graph, right, add, 1);
        (graph, add)
    }

    fn executor_for(graph: &Graph) -> Executor<'_> {
        let mut executor = Executor::new(graph);
        register_core_kernels(&mut executor);
        executor
    }

    fn constant_graph(count: usize) -> Graph {
        let mut graph = Graph::new();
        for index in 0..count {
            add_constant(&mut graph, i64::try_from(index).unwrap() + 1);
        }
        graph
    }

    #[test]
    fn validates_step_policies() {
        assert_eq!(
            StepMode::FixedStep {
                step_seconds: 1.0 / 60.0,
                max_steps_per_frame: 4
            }
            .validate(),
            Ok(())
        );
        assert_eq!(
            StepMode::FixedStep {
                step_seconds: MIN_STEP_SECONDS,
                max_steps_per_frame: MIN_STEPS_PER_FRAME
            }
            .validate(),
            Ok(())
        );
        assert_eq!(
            StepMode::FixedStep {
                step_seconds: MAX_STEP_SECONDS,
                max_steps_per_frame: MAX_STEPS_PER_FRAME
            }
            .validate(),
            Ok(())
        );
        assert_eq!(StepMode::FrameBarrier { workers: 1 }.validate(), Ok(()));
        assert_eq!(StepMode::FrameBarrier { workers: 64 }.validate(), Ok(()));
        assert_eq!(
            StepMode::Adaptive {
                step_seconds: 0.01,
                max_steps_per_frame: 8,
                max_workers: 4
            }
            .validate(),
            Ok(())
        );
    }

    #[test]
    fn validates_step_policy_rejects_invalid_parameters() {
        let invalid_steps = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.01,
            1.0001,
            MIN_STEP_SECONDS / 2.0,
        ];
        for step_seconds in invalid_steps {
            let mode = StepMode::FixedStep {
                step_seconds,
                max_steps_per_frame: 4,
            };
            assert_eq!(mode.validate(), Err(ScheduleError::InvalidPolicy));
            assert_eq!(
                ExecutionScheduler::new(mode).unwrap_err(),
                ScheduleError::InvalidPolicy
            );
            let adaptive = StepMode::Adaptive {
                step_seconds,
                max_steps_per_frame: 4,
                max_workers: 2,
            };
            assert_eq!(
                ExecutionScheduler::new(adaptive).unwrap_err(),
                ScheduleError::InvalidPolicy
            );
        }
        for max_steps in [0_u32, 65, u32::MAX] {
            let fixed = StepMode::FixedStep {
                step_seconds: 0.1,
                max_steps_per_frame: max_steps,
            };
            assert_eq!(fixed.validate(), Err(ScheduleError::InvalidPolicy));
            let adaptive = StepMode::Adaptive {
                step_seconds: 0.1,
                max_steps_per_frame: max_steps,
                max_workers: 2,
            };
            assert_eq!(
                ExecutionScheduler::new(adaptive).unwrap_err(),
                ScheduleError::InvalidPolicy
            );
        }
        for workers in [0_usize, 65, usize::MAX] {
            let barrier = StepMode::FrameBarrier { workers };
            assert_eq!(barrier.validate(), Err(ScheduleError::InvalidPolicy));
            assert_eq!(
                ExecutionScheduler::new(barrier).unwrap_err(),
                ScheduleError::InvalidPolicy
            );
            let adaptive = StepMode::Adaptive {
                step_seconds: 0.1,
                max_steps_per_frame: 4,
                max_workers: workers,
            };
            assert_eq!(
                ExecutionScheduler::new(adaptive).unwrap_err(),
                ScheduleError::InvalidPolicy
            );
        }
        assert_eq!(
            ExecutionScheduler::with_limits(
                StepMode::FrameBarrier { workers: 0 },
                ExecutionLimits::default()
            )
            .unwrap_err(),
            ScheduleError::InvalidPolicy
        );
    }

    #[test]
    fn validates_execution_limits() {
        let defaults = ExecutionLimits::default();
        assert_eq!(defaults.max_graph_nodes, 16_384);
        assert_eq!(defaults.max_graph_connections, 65_536);
        assert_eq!(defaults.max_output_values, 262_144);
        assert_eq!(defaults.validate(), Ok(()));

        let mode = StepMode::FixedStep {
            step_seconds: 0.1,
            max_steps_per_frame: 4,
        };
        let scheduler = ExecutionScheduler::new(mode).unwrap();
        assert_eq!(scheduler.mode(), mode);
        assert_eq!(scheduler.limits(), defaults);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);
        assert_eq!(scheduler.frame_count(), 0);

        let boundaries = ExecutionLimits {
            max_graph_nodes: MAX_GRAPH_NODES_LIMIT,
            max_graph_connections: MAX_GRAPH_CONNECTIONS_LIMIT,
            max_output_values: MAX_OUTPUT_VALUES_LIMIT,
        };
        assert_eq!(boundaries.validate(), Ok(()));
        assert!(ExecutionScheduler::with_limits(mode, boundaries).is_ok());

        let minimal = ExecutionLimits {
            max_graph_nodes: 1,
            max_graph_connections: 1,
            max_output_values: 1,
        };
        assert_eq!(minimal.validate(), Ok(()));

        let invalid = [
            ExecutionLimits {
                max_graph_nodes: 0,
                ..ExecutionLimits::default()
            },
            ExecutionLimits {
                max_graph_nodes: MAX_GRAPH_NODES_LIMIT + 1,
                ..ExecutionLimits::default()
            },
            ExecutionLimits {
                max_graph_connections: 0,
                ..ExecutionLimits::default()
            },
            ExecutionLimits {
                max_graph_connections: MAX_GRAPH_CONNECTIONS_LIMIT + 1,
                ..ExecutionLimits::default()
            },
            ExecutionLimits {
                max_output_values: 0,
                ..ExecutionLimits::default()
            },
            ExecutionLimits {
                max_output_values: MAX_OUTPUT_VALUES_LIMIT + 1,
                ..ExecutionLimits::default()
            },
        ];
        for limits in invalid {
            assert_eq!(limits.validate(), Err(ScheduleError::InvalidLimits));
            assert_eq!(
                ExecutionScheduler::with_limits(mode, limits).unwrap_err(),
                ScheduleError::InvalidLimits
            );
        }
    }

    #[test]
    fn fixed_step_accumulates_and_emits_step_on_threshold() {
        let (graph, add) = add_graph();
        let executor = executor_for(&graph);
        let expected = executor.run().unwrap();
        let step = 1.0_f32 / 60.0;
        let mode = StepMode::FixedStep {
            step_seconds: step,
            max_steps_per_frame: 4,
        };
        let mut scheduler = ExecutionScheduler::new(mode).unwrap();

        let first = scheduler.execute_frame(&graph, &executor, 0.01).unwrap();
        assert_eq!(first.steps, 0);
        assert_eq!(first.simulated_seconds, 0.0);
        assert_eq!(first.dropped_seconds, 0.0);
        assert!(first.workers.is_empty());
        assert!(first.outputs.is_empty());
        assert_eq!(scheduler.frame_count(), 1);
        assert!((scheduler.accumulator_seconds() - 0.01).abs() < 1e-6);

        let second = scheduler.execute_frame(&graph, &executor, 0.01).unwrap();
        assert_eq!(second.steps, 1);
        assert_eq!(second.workers, vec![1]);
        assert_eq!(second.outputs, expected);
        assert_eq!(second.outputs[&add], vec![Value::Integer(42)]);
        assert_eq!(second.dropped_seconds, 0.0);
        let expected_simulated = f64::from(step) as f32;
        assert!((second.simulated_seconds - expected_simulated).abs() < 1e-7);
        let expected_accumulator = 0.02_f64 - f64::from(step);
        assert!((f64::from(scheduler.accumulator_seconds()) - expected_accumulator).abs() < 1e-6);
        assert!(scheduler.accumulator_seconds() < step);
        assert_eq!(scheduler.frame_count(), 2);
    }

    #[test]
    fn fixed_step_zero_delta_still_counts_frame() {
        let (graph, _) = add_graph();
        let executor = executor_for(&graph);
        let mut scheduler = ExecutionScheduler::new(StepMode::FixedStep {
            step_seconds: 0.1,
            max_steps_per_frame: 4,
        })
        .unwrap();
        let frame = scheduler.execute_frame(&graph, &executor, 0.0).unwrap();
        assert_eq!(frame.steps, 0);
        assert_eq!(frame.simulated_seconds, 0.0);
        assert_eq!(frame.dropped_seconds, 0.0);
        assert!(frame.workers.is_empty());
        assert!(frame.outputs.is_empty());
        assert_eq!(scheduler.frame_count(), 1);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);
    }

    #[test]
    fn fixed_step_caps_steps_and_reports_dropped_debt() {
        let (graph, _) = add_graph();
        let executor = executor_for(&graph);
        let expected = executor.run().unwrap();
        let step = 1.0_f32 / 60.0;
        let mode = StepMode::FixedStep {
            step_seconds: step,
            max_steps_per_frame: 4,
        };
        let mut scheduler = ExecutionScheduler::new(mode).unwrap();
        let frame = scheduler.execute_frame(&graph, &executor, 1.0).unwrap();
        assert_eq!(frame.steps, 4);
        assert_eq!(frame.workers, vec![1, 1, 1, 1]);
        assert_eq!(frame.outputs, expected);
        assert!(frame.dropped_seconds > 0.0);
        assert!(scheduler.accumulator_seconds() >= 0.0);
        assert!(scheduler.accumulator_seconds() < step);
        let simulated = f64::from(frame.simulated_seconds);
        let dropped = f64::from(frame.dropped_seconds);
        let accumulator = f64::from(scheduler.accumulator_seconds());
        assert!((simulated - 4.0 * f64::from(step)).abs() < 1e-6);
        assert!((simulated + dropped + accumulator - 1.0).abs() < 1e-5);
        assert_eq!(scheduler.frame_count(), 1);

        let next = scheduler.execute_frame(&graph, &executor, 0.01).unwrap();
        assert!(next.steps <= 1);
        assert!(scheduler.accumulator_seconds() < step);
        assert_eq!(scheduler.frame_count(), 2);
        if next.steps == 1 {
            assert_eq!(next.outputs, expected);
        }

        let mut repeat = ExecutionScheduler::new(mode).unwrap();
        let first_repeat = repeat.execute_frame(&graph, &executor, 1.0).unwrap();
        assert_eq!(repeat.execute_frame(&graph, &executor, 0.01).unwrap(), next);
        assert_eq!(first_repeat.steps, 4);
        assert_eq!(repeat.frame_count(), 2);
    }

    #[test]
    fn fixed_step_outputs_match_executor_run_and_reset_restores_initial_state() {
        let (graph, _) = add_graph();
        let executor = executor_for(&graph);
        let expected = executor.run().unwrap();
        let mode = StepMode::FixedStep {
            step_seconds: 0.1,
            max_steps_per_frame: 4,
        };
        let mut scheduler = ExecutionScheduler::new(mode).unwrap();
        let frame = scheduler.execute_frame(&graph, &executor, 0.25).unwrap();
        assert_eq!(frame.steps, 2);
        assert_eq!(frame.workers, vec![1, 1]);
        assert_eq!(frame.outputs, expected);
        assert!((frame.simulated_seconds - 0.2).abs() < 1e-6);
        assert_eq!(frame.dropped_seconds, 0.0);
        assert!((scheduler.accumulator_seconds() - 0.05).abs() < 1e-6);

        scheduler.reset();
        assert_eq!(scheduler.frame_count(), 0);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);
        assert_eq!(scheduler.mode(), mode);
        let again = scheduler.execute_frame(&graph, &executor, 0.25).unwrap();
        assert_eq!(again, frame);
        assert_eq!(scheduler.frame_count(), 1);
    }

    #[test]
    fn frame_barrier_runs_once_and_validates_delta_time() {
        let (graph, add) = add_graph();
        let executor = executor_for(&graph);
        let expected = executor.run().unwrap();
        let mut scheduler = ExecutionScheduler::new(StepMode::FrameBarrier { workers: 4 }).unwrap();
        let frame = scheduler.execute_frame(&graph, &executor, 0.5).unwrap();
        assert_eq!(frame.steps, 1);
        assert_eq!(frame.simulated_seconds, 0.0);
        assert_eq!(frame.dropped_seconds, 0.0);
        assert_eq!(frame.workers, vec![4]);
        assert_eq!(frame.outputs, expected);
        assert_eq!(frame.outputs[&add], vec![Value::Integer(42)]);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);
        assert_eq!(scheduler.frame_count(), 1);

        let zero_dt = scheduler.execute_frame(&graph, &executor, 0.0).unwrap();
        assert_eq!(zero_dt.steps, 1);
        assert_eq!(zero_dt.outputs, expected);
        assert_eq!(scheduler.frame_count(), 2);

        for bad_dt in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.001, 1.0001] {
            assert_eq!(
                scheduler.execute_frame(&graph, &executor, bad_dt),
                Err(ScheduleError::InvalidDeltaTime)
            );
            assert_eq!(scheduler.frame_count(), 2);
            assert_eq!(scheduler.accumulator_seconds(), 0.0);
        }
    }

    #[test]
    fn frame_barrier_workers_one_and_four_produce_identical_outputs() {
        let (graph, _) = add_graph();
        let executor = executor_for(&graph);
        let mut single = ExecutionScheduler::new(StepMode::FrameBarrier { workers: 1 }).unwrap();
        let mut parallel = ExecutionScheduler::new(StepMode::FrameBarrier { workers: 4 }).unwrap();
        let a = single.execute_frame(&graph, &executor, 0.016).unwrap();
        let b = parallel.execute_frame(&graph, &executor, 0.016).unwrap();
        assert_eq!(a.outputs, b.outputs);
        assert_eq!(a.steps, b.steps);
        assert_eq!(a.workers, vec![1]);
        assert_eq!(b.workers, vec![4]);
    }

    #[test]
    fn adaptive_derives_workers_from_graph_size_and_matches_sequential_run() {
        let small = constant_graph(1);
        let small_executor = executor_for(&small);
        let small_expected = small_executor.run().unwrap();
        let mut scheduler = ExecutionScheduler::new(StepMode::Adaptive {
            step_seconds: 0.25,
            max_steps_per_frame: 4,
            max_workers: 8,
        })
        .unwrap();
        let frame = scheduler
            .execute_frame(&small, &small_executor, 0.5)
            .unwrap();
        assert_eq!(frame.steps, 2);
        assert_eq!(frame.workers, vec![1, 1]);
        assert_eq!(frame.outputs, small_expected);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);

        // 20 nodes -> (20 + 7) / 8 = 3 workers.
        let medium = constant_graph(20);
        let medium_executor = executor_for(&medium);
        let medium_expected = medium_executor.run().unwrap();
        let mut scheduler = ExecutionScheduler::new(StepMode::Adaptive {
            step_seconds: 0.25,
            max_steps_per_frame: 4,
            max_workers: 8,
        })
        .unwrap();
        let medium_frame = scheduler
            .execute_frame(&medium, &medium_executor, 0.25)
            .unwrap();
        assert_eq!(medium_frame.steps, 1);
        assert_eq!(medium_frame.workers, vec![3]);
        assert_eq!(medium_frame.outputs, medium_expected);

        // 100 nodes -> (100 + 7) / 8 = 13, capped at max_workers = 4.
        let large = constant_graph(100);
        let large_executor = executor_for(&large);
        let large_expected = large_executor.run().unwrap();
        let mode = StepMode::Adaptive {
            step_seconds: 0.25,
            max_steps_per_frame: 4,
            max_workers: 4,
        };
        let mut first = ExecutionScheduler::new(mode).unwrap();
        let mut second = ExecutionScheduler::new(mode).unwrap();
        let large_frame = first.execute_frame(&large, &large_executor, 0.25).unwrap();
        let repeat = second.execute_frame(&large, &large_executor, 0.25).unwrap();
        assert_eq!(large_frame, repeat);
        assert_eq!(large_frame.workers, vec![4]);
        assert_eq!(large_frame.outputs, large_expected);
    }

    #[test]
    fn adaptive_accumulator_and_step_plan_match_fixed_step() {
        let graph = constant_graph(12);
        let executor = executor_for(&graph);
        let step = 0.2_f32;
        let fixed_mode = StepMode::FixedStep {
            step_seconds: step,
            max_steps_per_frame: 3,
        };
        let adaptive_mode = StepMode::Adaptive {
            step_seconds: step,
            max_steps_per_frame: 3,
            max_workers: 6,
        };
        let mut fixed = ExecutionScheduler::new(fixed_mode).unwrap();
        let mut adaptive = ExecutionScheduler::new(adaptive_mode).unwrap();
        for dt in [0.05_f32, 0.05, 0.15, 0.05, 1.0, 0.01] {
            let fixed_frame = fixed.execute_frame(&graph, &executor, dt).unwrap();
            let adaptive_frame = adaptive.execute_frame(&graph, &executor, dt).unwrap();
            assert_eq!(adaptive_frame.steps, fixed_frame.steps);
            assert_eq!(
                adaptive_frame.simulated_seconds,
                fixed_frame.simulated_seconds
            );
            assert_eq!(adaptive_frame.dropped_seconds, fixed_frame.dropped_seconds);
            assert_eq!(adaptive_frame.outputs, fixed_frame.outputs);
            assert_eq!(adaptive_frame.workers.len(), adaptive_frame.steps as usize);
            assert!(adaptive_frame
                .workers
                .iter()
                .all(|&workers| workers == (12 + 7) / 8));
            assert_eq!(adaptive.accumulator_seconds(), fixed.accumulator_seconds());
            assert_eq!(adaptive.frame_count(), fixed.frame_count());
        }
    }

    #[test]
    fn guards_reject_without_execution_or_state_mutation() {
        // Nodes: add_graph has 3 nodes, 2 connections, 3 declared output values.
        let (graph, _) = add_graph();
        let executor = executor_for(&graph);

        let mut node_limited = ExecutionScheduler::with_limits(
            StepMode::FixedStep {
                step_seconds: 0.1,
                max_steps_per_frame: 4,
            },
            ExecutionLimits {
                max_graph_nodes: 2,
                ..ExecutionLimits::default()
            },
        )
        .unwrap();
        assert_eq!(
            node_limited.execute_frame(&graph, &executor, 0.5),
            Err(ScheduleError::LimitExceeded {
                kind: "graph_nodes",
                actual: 3,
                limit: 2,
            })
        );
        assert_eq!(node_limited.frame_count(), 0);
        assert_eq!(node_limited.accumulator_seconds(), 0.0);

        let mut connection_limited = ExecutionScheduler::with_limits(
            StepMode::FrameBarrier { workers: 2 },
            ExecutionLimits {
                max_graph_connections: 1,
                ..ExecutionLimits::default()
            },
        )
        .unwrap();
        assert_eq!(
            connection_limited.execute_frame(&graph, &executor, 0.5),
            Err(ScheduleError::LimitExceeded {
                kind: "graph_connections",
                actual: 2,
                limit: 1,
            })
        );
        assert_eq!(connection_limited.frame_count(), 0);
    }

    #[test]
    fn guards_output_values_and_exact_boundaries() {
        let (graph, add) = add_graph();
        let executor = executor_for(&graph);

        // A graph that would fail with MissingKernel proves guards run before execution.
        let mut unregistered = Graph::new();
        let node = unregistered
            .add_node(Node::new(
                "TwoOutputs",
                vec![],
                vec!["integer".into(), "integer".into()],
            ))
            .unwrap();
        let mut executor_for_unregistered = Executor::new(&unregistered);
        executor_for_unregistered
            .register(node, |_: &[Value]| {
                Ok(vec![Value::Integer(1), Value::Integer(2)])
            })
            .unwrap();
        let mut output_limited = ExecutionScheduler::with_limits(
            StepMode::Adaptive {
                step_seconds: 0.1,
                max_steps_per_frame: 4,
                max_workers: 2,
            },
            ExecutionLimits {
                max_output_values: 1,
                ..ExecutionLimits::default()
            },
        )
        .unwrap();
        assert_eq!(
            output_limited.execute_frame(&unregistered, &executor_for_unregistered, 0.1),
            Err(ScheduleError::LimitExceeded {
                kind: "output_values",
                actual: 2,
                limit: 1,
            })
        );
        assert_eq!(output_limited.frame_count(), 0);
        assert_eq!(output_limited.accumulator_seconds(), 0.0);

        // Equal-to-limit is accepted and executes normally.
        let mut exact = ExecutionScheduler::with_limits(
            StepMode::FixedStep {
                step_seconds: 0.1,
                max_steps_per_frame: 4,
            },
            ExecutionLimits {
                max_graph_nodes: 3,
                max_graph_connections: 2,
                max_output_values: 3,
            },
        )
        .unwrap();
        let frame = exact.execute_frame(&graph, &executor, 0.1).unwrap();
        assert_eq!(frame.steps, 1);
        assert_eq!(frame.outputs[&add], vec![Value::Integer(42)]);
        assert_eq!(exact.frame_count(), 1);

        let mut two_outputs_ok = ExecutionScheduler::with_limits(
            StepMode::FrameBarrier { workers: 1 },
            ExecutionLimits {
                max_output_values: 2,
                ..ExecutionLimits::default()
            },
        )
        .unwrap();
        let frame = two_outputs_ok
            .execute_frame(&unregistered, &executor_for_unregistered, 0.0)
            .unwrap();
        assert_eq!(frame.steps, 1);
        assert_eq!(
            frame.outputs[&node],
            vec![Value::Integer(1), Value::Integer(2)]
        );
    }

    #[test]
    fn kernel_failure_is_wrapped_and_leaves_scheduler_state_untouched() {
        let (valid_graph, _) = add_graph();
        let valid_executor = executor_for(&valid_graph);
        let mut scheduler = ExecutionScheduler::new(StepMode::FixedStep {
            step_seconds: 0.25,
            max_steps_per_frame: 4,
        })
        .unwrap();
        let frame = scheduler
            .execute_frame(&valid_graph, &valid_executor, 0.1)
            .unwrap();
        assert_eq!(frame.steps, 0);
        assert_eq!(scheduler.frame_count(), 1);
        let accumulator_before = scheduler.accumulator_seconds();
        assert!((accumulator_before - 0.1).abs() < 1e-6);

        let mut broken = Graph::new();
        let constant = add_constant(&mut broken, 1);
        let broken_node = broken
            .add_node(Node::new(
                "MissingKernel",
                vec!["integer".into()],
                vec!["integer".into()],
            ))
            .unwrap();
        connect(&mut broken, constant, broken_node, 0);
        let broken_executor = executor_for(&broken);
        let error = scheduler
            .execute_frame(&broken, &broken_executor, 0.5)
            .unwrap_err();
        assert_eq!(
            error,
            ScheduleError::Execution(ExecutionError::MissingKernel(broken_node))
        );
        assert_eq!(scheduler.frame_count(), 1);
        assert_eq!(scheduler.accumulator_seconds(), accumulator_before);

        let mut adaptive = ExecutionScheduler::new(StepMode::Adaptive {
            step_seconds: 0.25,
            max_steps_per_frame: 4,
            max_workers: 2,
        })
        .unwrap();
        let adaptive_error = adaptive
            .execute_frame(&broken, &broken_executor, 0.5)
            .unwrap_err();
        assert!(matches!(
            adaptive_error,
            ScheduleError::Execution(ExecutionError::MissingKernel(_))
        ));
        assert_eq!(adaptive.frame_count(), 0);
        assert_eq!(adaptive.accumulator_seconds(), 0.0);

        let mut barrier = ExecutionScheduler::new(StepMode::FrameBarrier { workers: 2 }).unwrap();
        assert!(matches!(
            barrier.execute_frame(&broken, &broken_executor, 0.0),
            Err(ScheduleError::Execution(ExecutionError::MissingKernel(_)))
        ));
        assert_eq!(barrier.frame_count(), 0);
    }

    #[test]
    fn schedule_error_display_error_and_source_contract() {
        let execution = ExecutionError::InvalidWorkerCount;
        let wrapped = ScheduleError::from(execution.clone());
        assert_eq!(wrapped, ScheduleError::Execution(execution));
        assert!(wrapped.to_string().contains("execution failed"));
        let source = std::error::Error::source(&wrapped);
        assert!(source.is_some());
        let Some(source) = source else {
            return;
        };
        assert_eq!(
            source.to_string(),
            "parallel executor requires at least one worker"
        );

        let variants = [
            ScheduleError::InvalidPolicy,
            ScheduleError::InvalidLimits,
            ScheduleError::InvalidBudget,
            ScheduleError::InvalidDeltaTime,
            ScheduleError::LimitExceeded {
                kind: "graph_nodes",
                actual: 5,
                limit: 4,
            },
            ScheduleError::Cancelled {
                kernel_calls: 2,
                elapsed_nanos: 10,
            },
            ScheduleError::Timeout {
                limit_nanos: 100,
                elapsed_nanos: 120,
                kernel_calls: 1,
            },
            ScheduleError::BudgetExceeded {
                kind: "kernel_calls",
                limit: 3,
                kernel_calls: 3,
            },
            ScheduleError::NumericOverflow,
        ];
        for error in variants {
            let message = error.to_string();
            assert!(!message.is_empty());
            match &error {
                ScheduleError::Execution(_) => {
                    assert!(std::error::Error::source(&error).is_some());
                }
                _ => {
                    assert!(std::error::Error::source(&error).is_none());
                }
            }
            // Ensure typed fields are visible in messages.
            match &error {
                ScheduleError::Cancelled {
                    kernel_calls,
                    elapsed_nanos,
                } => {
                    assert!(message.contains(&kernel_calls.to_string()));
                    assert!(message.contains(&elapsed_nanos.to_string()));
                    assert!(message.contains("cancelled"));
                }
                ScheduleError::Timeout {
                    limit_nanos,
                    elapsed_nanos,
                    kernel_calls,
                } => {
                    assert!(message.contains(&limit_nanos.to_string()));
                    assert!(message.contains(&elapsed_nanos.to_string()));
                    assert!(message.contains(&kernel_calls.to_string()));
                    assert!(message.contains("time budget"));
                }
                ScheduleError::BudgetExceeded {
                    kind,
                    limit,
                    kernel_calls,
                } => {
                    assert!(message.contains(kind));
                    assert!(message.contains(&limit.to_string()));
                    assert!(message.contains(&kernel_calls.to_string()));
                }
                _ => {}
            }
        }
        let limited = ScheduleError::LimitExceeded {
            kind: "graph_nodes",
            actual: 5,
            limit: 4,
        };
        let message = limited.to_string();
        assert!(message.contains("graph_nodes"));
        assert!(message.contains('5'));
        assert!(message.contains('4'));
    }

    fn counting_graph(node_count: usize) -> Graph {
        let mut graph = Graph::new();
        for index in 0..node_count {
            let id = graph
                .add_node(Node::new("Count", vec![], vec!["integer".into()]))
                .unwrap();
            graph
                .node_mut(id)
                .unwrap()
                .set_parameter("index", Value::Integer(i64::try_from(index).unwrap()));
        }
        graph
    }

    fn register_guarded_counting_kernels(
        executor: &mut Executor<'_>,
        graph: &Graph,
        calls: Arc<AtomicUsize>,
        guard: &ExecutionGuard,
    ) {
        for (id, _) in graph.nodes() {
            let calls = Arc::clone(&calls);
            let node_id = id;
            executor
                .register(
                    id,
                    guard.wrap_kernel(move |_inputs: &[Value]| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        Ok(vec![Value::Integer(
                            i64::try_from(node_id.get()).unwrap() + 1,
                        )])
                    }),
                )
                .unwrap();
        }
    }

    #[test]
    fn validates_execution_budget_and_guard_construction() {
        assert_eq!(ExecutionBudget::unlimited().validate(), Ok(()));
        assert_eq!(ExecutionBudget::kernel_calls(0).validate(), Ok(()));
        assert_eq!(ExecutionBudget::wall_nanos(0).validate(), Ok(()));
        assert_eq!(
            ExecutionBudget::unlimited()
                .with_kernel_calls(MAX_KERNEL_CALL_BUDGET)
                .with_wall_nanos(MAX_WALL_BUDGET_NANOS)
                .validate(),
            Ok(())
        );
        assert_eq!(
            ExecutionBudget::kernel_calls(MAX_KERNEL_CALL_BUDGET + 1).validate(),
            Err(ScheduleError::InvalidBudget)
        );
        assert_eq!(
            ExecutionBudget::wall_nanos(MAX_WALL_BUDGET_NANOS + 1).validate(),
            Err(ScheduleError::InvalidBudget)
        );
        assert!(ExecutionGuard::new(ExecutionBudget::unlimited()).is_ok());
        assert_eq!(
            ExecutionGuard::new(ExecutionBudget::kernel_calls(MAX_KERNEL_CALL_BUDGET + 1))
                .unwrap_err(),
            ScheduleError::InvalidBudget
        );
        let clock = ManualClock::new(10);
        let guard = ExecutionGuard::with_clock(ExecutionBudget::wall_nanos(5), clock).unwrap();
        assert_eq!(guard.elapsed_nanos(), 0);
        assert_eq!(guard.kernel_calls(), 0);
        assert!(!guard.is_cancelled());
    }

    #[test]
    fn guarded_success_matches_unguarded_and_commits_state() {
        let (graph, _) = add_graph();
        let mut executor = Executor::new(&graph);
        register_core_kernels(&mut executor);
        let expected = executor.run().unwrap();

        let mut scheduler = ExecutionScheduler::new(StepMode::FixedStep {
            step_seconds: 0.1,
            max_steps_per_frame: 4,
        })
        .unwrap();
        let guard = ExecutionGuard::new(
            ExecutionBudget::unlimited()
                .with_kernel_calls(100)
                .with_wall_nanos(60_000_000_000),
        )
        .unwrap();
        let frame = scheduler
            .execute_frame_guarded(&graph, &executor, 0.25, &guard)
            .unwrap();
        assert_eq!(frame.steps, 2);
        assert_eq!(frame.workers, vec![1, 1]);
        assert_eq!(frame.outputs, expected);
        assert!((frame.simulated_seconds - 0.2).abs() < 1e-6);
        assert_eq!(frame.dropped_seconds, 0.0);
        assert!((scheduler.accumulator_seconds() - 0.05).abs() < 1e-6);
        assert_eq!(scheduler.frame_count(), 1);
        assert!(!guard.is_cancelled());
        // No kernels were wrapped; call counter remains a frame-level counter only.
        assert_eq!(guard.kernel_calls(), 0);
    }

    #[test]
    fn cancelled_before_frame_does_not_execute_or_mutate_state() {
        let calls = Arc::new(AtomicUsize::new(0));
        let graph = counting_graph(3);
        let mut executor = Executor::new(&graph);
        register_guarded_counting_kernels(&mut executor, &graph, Arc::clone(&calls), &{
            // placeholder not used
            ExecutionGuard::new(ExecutionBudget::unlimited()).unwrap()
        });
        // Rebuild with the real guard so wrapped kernels observe the same token.
        let guard = ExecutionGuard::new(ExecutionBudget::unlimited()).unwrap();
        let mut executor = Executor::new(&graph);
        register_guarded_counting_kernels(&mut executor, &graph, Arc::clone(&calls), &guard);
        guard.cancel();

        let mut scheduler = ExecutionScheduler::new(StepMode::FixedStep {
            step_seconds: 0.1,
            max_steps_per_frame: 4,
        })
        .unwrap();
        let err = scheduler
            .execute_frame_guarded(&graph, &executor, 0.0, &guard)
            .unwrap_err();
        match err {
            ScheduleError::Cancelled {
                kernel_calls,
                elapsed_nanos: _,
            } => assert_eq!(kernel_calls, 0),
            other => panic!("expected Cancelled, got {other:?}"),
        }
        assert_eq!(scheduler.frame_count(), 0);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        // Re-run after reset succeeds and commits state normally.
        guard.reset();
        let frame = scheduler
            .execute_frame_guarded(&graph, &executor, 0.1, &guard)
            .unwrap();
        assert_eq!(frame.steps, 1);
        assert_eq!(frame.outputs.len(), 3);
        assert_eq!(scheduler.frame_count(), 1);
        assert_eq!(calls.load(Ordering::Relaxed), 3);
    }
    #[test]
    fn cancellation_during_kernel_stops_without_partial_frame() {
        let calls = Arc::new(AtomicUsize::new(0));
        let graph = counting_graph(3);
        let guard = ExecutionGuard::new(ExecutionBudget::unlimited()).unwrap();
        let token = guard.token();
        let mut executor = Executor::new(&graph);
        for (id, _) in graph.nodes() {
            let calls = Arc::clone(&calls);
            let token = token.clone();
            let node_id = id;
            executor
                .register(
                    id,
                    guard.wrap_kernel(move |_inputs: &[Value]| {
                        let seen = calls.fetch_add(1, Ordering::Relaxed) + 1;
                        // Cancel during the second kernel evaluation.
                        if seen == 2 {
                            token.cancel();
                        }
                        Ok(vec![Value::Integer(
                            i64::try_from(node_id.get()).unwrap() + 1,
                        )])
                    }),
                )
                .unwrap();
        }

        let mut scheduler = ExecutionScheduler::new(StepMode::FixedStep {
            step_seconds: 0.1,
            max_steps_per_frame: 4,
        })
        .unwrap();
        // A single step would evaluate 3 kernels; cancellation happens on kernel 2.
        let err = scheduler
            .execute_frame_guarded(&graph, &executor, 0.1, &guard)
            .unwrap_err();
        match err {
            ScheduleError::Cancelled {
                kernel_calls,
                elapsed_nanos: _,
            } => {
                // Kernel 1 completed, kernel 2 completed (and requested cancel),
                // kernel 3 must not start.
                assert_eq!(kernel_calls, 2);
            }
            other => panic!("expected Cancelled, got {other:?}"),
        }
        assert_eq!(scheduler.frame_count(), 0);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(guard.is_cancelled());
    }

    #[test]
    fn timeout_from_manual_clock_stops_deterministically() {
        let calls = Arc::new(AtomicUsize::new(0));
        let graph = counting_graph(3);
        let clock = ManualClock::new(0);
        let clock_handle = Arc::new(clock);
        let guard =
            ExecutionGuard::with_clock(ExecutionBudget::wall_nanos(100), Arc::clone(&clock_handle))
                .unwrap();
        let mut executor = Executor::new(&graph);
        for (id, _) in graph.nodes() {
            let calls = Arc::clone(&calls);
            let clock_handle = Arc::clone(&clock_handle);
            let node_id = id;
            executor
                .register(
                    id,
                    guard.wrap_kernel(move |_inputs: &[Value]| {
                        calls.fetch_add(1, Ordering::Relaxed);
                        // Simulate work that pushes us past the deadline during kernel 1.
                        clock_handle.advance_nanos(120);
                        Ok(vec![Value::Integer(
                            i64::try_from(node_id.get()).unwrap() + 1,
                        )])
                    }),
                )
                .unwrap();
        }

        let mut scheduler = ExecutionScheduler::new(StepMode::FrameBarrier { workers: 1 }).unwrap();
        let err = scheduler
            .execute_frame_guarded(&graph, &executor, 0.0, &guard)
            .unwrap_err();
        match err {
            ScheduleError::Timeout {
                limit_nanos,
                elapsed_nanos,
                kernel_calls,
            } => {
                assert_eq!(limit_nanos, 100);
                assert!(elapsed_nanos >= 100);
                assert_eq!(kernel_calls, 1);
            }
            other => panic!("expected Timeout, got {other:?}"),
        }
        // No commit, no partial frame returned, no kernels after the timed-out one.
        assert_eq!(scheduler.frame_count(), 0);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn kernel_call_budget_exceeded_is_typed_and_deterministic() {
        let calls = Arc::new(AtomicUsize::new(0));
        let graph = counting_graph(5);
        let guard = ExecutionGuard::new(ExecutionBudget::kernel_calls(2)).unwrap();
        let mut executor = Executor::new(&graph);
        register_guarded_counting_kernels(&mut executor, &graph, Arc::clone(&calls), &guard);

        let mut scheduler = ExecutionScheduler::new(StepMode::FixedStep {
            step_seconds: 0.1,
            max_steps_per_frame: 4,
        })
        .unwrap();
        let err = scheduler
            .execute_frame_guarded(&graph, &executor, 0.1, &guard)
            .unwrap_err();
        match err {
            ScheduleError::BudgetExceeded {
                kind,
                limit,
                kernel_calls,
            } => {
                assert_eq!(kind, "kernel_calls");
                assert_eq!(limit, 2);
                assert_eq!(kernel_calls, 2);
            }
            other => panic!("expected BudgetExceeded, got {other:?}"),
        }
        assert_eq!(scheduler.frame_count(), 0);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert_eq!(guard.kernel_calls(), 2);

        // A subsequent guarded call without reset is rejected deterministically.
        let err_again = scheduler
            .execute_frame_guarded(&graph, &executor, 0.1, &guard)
            .unwrap_err();
        assert!(matches!(
            err_again,
            ScheduleError::BudgetExceeded {
                kind: "kernel_calls",
                limit: 2,
                kernel_calls: 2
            }
        ));
        assert_eq!(scheduler.frame_count(), 0);
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn rerun_after_guard_failure_succeeds_after_reset() {
        let calls = Arc::new(AtomicUsize::new(0));
        let graph = counting_graph(3);
        let guard = ExecutionGuard::new(ExecutionBudget::kernel_calls(1)).unwrap();
        let mut executor = Executor::new(&graph);
        register_guarded_counting_kernels(&mut executor, &graph, Arc::clone(&calls), &guard);

        let mut scheduler = ExecutionScheduler::new(StepMode::FixedStep {
            step_seconds: 0.1,
            max_steps_per_frame: 4,
        })
        .unwrap();
        let err = scheduler
            .execute_frame_guarded(&graph, &executor, 0.1, &guard)
            .unwrap_err();
        assert!(matches!(err, ScheduleError::BudgetExceeded { .. }));
        assert_eq!(scheduler.frame_count(), 0);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);

        // Reset clears counters/latched rejection but keeps the configured budget.
        guard.reset();
        let err_after_reset = scheduler
            .execute_frame_guarded(&graph, &executor, 0.1, &guard)
            .unwrap_err();
        assert!(matches!(
            err_after_reset,
            ScheduleError::BudgetExceeded { .. }
        ));
        assert_eq!(scheduler.frame_count(), 0);
        assert_eq!(scheduler.accumulator_seconds(), 0.0);

        // A fresh guard with sufficient budget reruns the same frame cleanly because
        // scheduler state was never committed.
        let fresh = ExecutionGuard::new(ExecutionBudget::kernel_calls(10)).unwrap();
        let mut fresh_executor = Executor::new(&graph);
        register_guarded_counting_kernels(&mut fresh_executor, &graph, Arc::clone(&calls), &fresh);
        let frame = scheduler
            .execute_frame_guarded(&graph, &fresh_executor, 0.1, &fresh)
            .unwrap();
        assert_eq!(frame.steps, 1);
        assert_eq!(frame.outputs.len(), 3);
        assert_eq!(scheduler.frame_count(), 1);
        assert!((scheduler.accumulator_seconds() - 0.0).abs() < 1e-6);

        // Cancellation reset also allows rerun (same guard, same budget).
        let cancel_calls = Arc::new(AtomicUsize::new(0));
        let cancel_graph = counting_graph(2);
        let cancel_guard = ExecutionGuard::new(ExecutionBudget::unlimited()).unwrap();
        let mut cancel_executor = Executor::new(&cancel_graph);
        register_guarded_counting_kernels(
            &mut cancel_executor,
            &cancel_graph,
            Arc::clone(&cancel_calls),
            &cancel_guard,
        );
        cancel_guard.cancel();
        let mut sched2 = ExecutionScheduler::new(StepMode::FrameBarrier { workers: 1 }).unwrap();
        let cancelled = sched2
            .execute_frame_guarded(&cancel_graph, &cancel_executor, 0.0, &cancel_guard)
            .unwrap_err();
        assert!(matches!(cancelled, ScheduleError::Cancelled { .. }));
        assert_eq!(sched2.frame_count(), 0);
        assert_eq!(cancel_calls.load(Ordering::Relaxed), 0);

        cancel_guard.reset();
        let rerun = sched2
            .execute_frame_guarded(&cancel_graph, &cancel_executor, 0.0, &cancel_guard)
            .unwrap();
        assert_eq!(rerun.steps, 1);
        assert_eq!(rerun.outputs.len(), 2);
        assert_eq!(sched2.frame_count(), 1);
        assert_eq!(cancel_calls.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn guarded_kernel_error_preserves_execution_error_when_not_tripped() {
        let graph = {
            let mut graph = Graph::new();
            let _ = graph
                .add_node(Node::new("Broken", vec![], vec!["integer".into()]))
                .unwrap();
            graph
        };
        let guard = ExecutionGuard::new(ExecutionBudget::unlimited()).unwrap();
        let mut executor = Executor::new(&graph);
        let node_id = graph.nodes().next().map(|(id, _)| id).unwrap();
        executor
            .register(
                node_id,
                guard.wrap_kernel(|_inputs: &[Value]| Err("boom".to_owned())),
            )
            .unwrap();

        let mut scheduler = ExecutionScheduler::new(StepMode::FrameBarrier { workers: 1 }).unwrap();
        let err = scheduler
            .execute_frame_guarded(&graph, &executor, 0.0, &guard)
            .unwrap_err();
        match err {
            ScheduleError::Execution(ExecutionError::Kernel { node, message }) => {
                assert_eq!(node, node_id);
                assert_eq!(message, "boom");
            }
            other => panic!("expected Execution(KernelError), got {other:?}"),
        }
        assert_eq!(scheduler.frame_count(), 0);
        assert!(!guard.is_cancelled());
    }
}
