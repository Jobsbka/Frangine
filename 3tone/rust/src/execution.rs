//! Deterministic frame execution scheduler over [`Executor`].
//!
//! The scheduler owns only execution policy/state (mode, limits, accumulator, frame
//! counter) and delegates graph evaluation to [`Executor`]. The graph itself is never
//! mutated. Three modes are supported:
//!
//! * [`StepMode::FixedStep`] — accumulates frame delta time in `f64`, executes
//!   `min(floor(accumulator / step), max_steps_per_frame)` sequential steps via
//!   `Executor::run()`, and keeps the sub-step remainder in the accumulator. When the
//!   per-frame step cap is reached and debt remains, the excess is dropped down to a
//!   remainder strictly below `step_seconds` and reported as `dropped_seconds`
//!   (deterministic fixed-step / spiral-of-death protection).
//! * [`StepMode::FrameBarrier`] — executes the graph exactly once per frame with
//!   `Executor::run_parallel(workers)`. The accumulator is not used and
//!   `simulated_seconds` is `0.0`: a frame barrier does not advance fixed time.
//! * [`StepMode::Adaptive`] — same time accumulator/step cap semantics as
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
//! Process isolation and preemptive kernel timeouts are intentionally out of scope:
//! in a single process an arbitrary kernel cannot be interrupted safely without
//! cooperation, so this module provides deterministic budgets/limits instead.

use std::collections::BTreeMap;
use std::fmt;

use crate::{ExecutionError, Executor, Graph, NodeId, Value};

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
pub const DEFAULT_MAX_GRAPH_NODES: usize = 4096;
/// Default maximum connection count per graph.
pub const DEFAULT_MAX_GRAPH_CONNECTIONS: usize = 16_384;
/// Default maximum total output value count.
pub const DEFAULT_MAX_OUTPUT_VALUES: usize = 65_536;
/// Upper bound for [`ExecutionLimits::max_graph_nodes`].
pub const MAX_GRAPH_NODES_LIMIT: usize = 1_048_576;
/// Upper bound for [`ExecutionLimits::max_graph_connections`].
pub const MAX_GRAPH_CONNECTIONS_LIMIT: usize = 4_194_304;
/// Upper bound for [`ExecutionLimits::max_output_values`].
pub const MAX_OUTPUT_VALUES_LIMIT: usize = 16_777_216;

/// Frame execution policy.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepMode {
    /// Fixed-step accumulation with a per-frame step cap.
    FixedStep {
        step_seconds: f32,
        max_steps_per_frame: u32,
    },
    /// Exactly one parallel graph execution per frame.
    FrameBarrier { workers: usize },
    /// Fixed-step accumulation with deterministic worker count derived from graph size.
    Adaptive {
        step_seconds: f32,
        max_steps_per_frame: u32,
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
    pub max_graph_nodes: usize,
    pub max_graph_connections: usize,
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
    /// Delta time is non-finite, negative, or greater than one second.
    InvalidDeltaTime,
    /// A graph guard was exceeded before execution. `kind` is one of
    /// `"graph_nodes"`, `"graph_connections"`, or `"output_values"`.
    LimitExceeded {
        kind: &'static str,
        actual: usize,
        limit: usize,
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
            Self::InvalidDeltaTime => f.write_str("invalid frame delta time"),
            Self::LimitExceeded {
                kind,
                actual,
                limit,
            } => write!(
                f,
                "execution limit exceeded: {kind} is {actual}, limit is {limit}"
            ),
            Self::Execution(error) => write!(f, "execution failed: {error}"),
            Self::NumericOverflow => f.write_str("execution scheduler numeric overflow"),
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
    pub const fn mode(&self) -> StepMode {
        self.mode
    }

    #[must_use]
    pub const fn limits(&self) -> ExecutionLimits {
        self.limits
    }

    #[must_use]
    pub fn accumulator_seconds(&self) -> f32 {
        self.accumulator as f32
    }

    #[must_use]
    pub const fn frame_count(&self) -> u64 {
        self.frame
    }

    /// Reset accumulated time and frame counter to zero. Mode and limits are kept.
    pub fn reset(&mut self) {
        self.accumulator = 0.0;
        self.frame = 0;
    }

    /// Execute one frame according to the configured mode.
    ///
    /// Validation order: delta time, then graph guards, then execution. State is
    /// committed only after all planned steps succeed.
    pub fn execute_frame(
        &mut self,
        graph: &Graph,
        executor: &Executor<'_>,
        dt_seconds: f32,
    ) -> Result<FrameExecution, ScheduleError> {
        if !dt_seconds.is_finite() || !(0.0..=1.0).contains(&dt_seconds) {
            return Err(ScheduleError::InvalidDeltaTime);
        }
        self.check_limits(graph)?;
        let next_frame = self
            .frame
            .checked_add(1)
            .ok_or(ScheduleError::NumericOverflow)?;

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
                    outputs = executor.run().map_err(ScheduleError::Execution)?;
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
                let outputs = executor
                    .run_parallel(workers)
                    .map_err(ScheduleError::Execution)?;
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
                    outputs = executor
                        .run_parallel(workers)
                        .map_err(ScheduleError::Execution)?;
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
        assert_eq!(defaults.max_graph_nodes, 4096);
        assert_eq!(defaults.max_graph_connections, 16_384);
        assert_eq!(defaults.max_output_values, 65_536);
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
            ScheduleError::InvalidDeltaTime,
            ScheduleError::LimitExceeded {
                kind: "graph_nodes",
                actual: 5,
                limit: 4,
            },
            ScheduleError::NumericOverflow,
        ];
        for error in variants {
            assert!(!error.to_string().is_empty());
            assert!(std::error::Error::source(&error).is_none());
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
}
