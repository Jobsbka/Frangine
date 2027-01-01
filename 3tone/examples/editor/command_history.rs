//! Deterministic bounded undo/redo command history for editor tools.
//!
//! The module contains two layers:
//! - a generic [`CommandHistory`] engine over any reversible operation
//!   implementing [`HistoryOperation`] for a caller-provided context. Operations
//!   are grouped into entries with monotonic [`CommandId`]s, a bounded undo stack
//!   and redo stack, nested batch groups, and transactional failure handling;
//! - editor-specific snapshot edits ([`EditorEdit`]) that capture only the
//!   affected editor domain (graph, location, viewport presentation, rigging)
//!   before and after each real editor operation.
//!
//! # Transactionality
//!
//! [`CommandHistory::execute`] applies an operation and rolls it back through
//! [`HistoryOperation::revert`] when `apply` fails; no history entry is pushed
//! and the redo stack is left untouched. [`CommandHistory::undo`] and
//! [`CommandHistory::redo`] restore the previous stack position when a revert
//! or re-apply fails, reporting [`HistoryError::UndoFailed`] or
//! [`HistoryError::RedoFailed`] with rollback diagnostics instead of panicking.
//! Editor snapshot edits restore whole cloned snapshots atomically, so their
//! apply/revert paths cannot leave partial mutations.
//!
//! # Persistence
//!
//! Undo/redo history is an in-memory session journal and is intentionally not
//! persisted in project files: generic operations are opaque callbacks, and
//! persisting full graph/scene snapshots per entry would duplicate the project
//! and native-scene formats. Project and native-scene persistence remain the
//! source of truth; loading/new project clears the history. Determinism and
//! state restoration are covered by tests comparing the serialized editor and
//! location state before/after undo and redo.
//!
//! # Determinism
//!
//! No wall clock, threads, randomness or hash maps are used. Command ids are
//! strictly monotonic (`1, 2, ...`), `u64::MAX` is usable once and further
//! allocation fails with [`HistoryError::IdOverflow`]. `clear` resets both
//! stacks, any pending batch and id allocation so a fresh history session always
//! starts at id `1`.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::path::PathBuf;

use threetone::native_scene::NativeScene;
use threetone::ui_node_editor::{EditorNodeId, NodeEditor};

use crate::location::LocationPreset;
use crate::model::{
    AppliedScene, EditorModel, EditorNodeData, MeshShape, RunReport, TexturePreview,
};
use crate::rigging::RiggingState;

/// Default maximum number of retained undo entries (and therefore redo entries).
pub const MAX_HISTORY_ENTRIES: usize = 512;
/// Maximum nesting depth for [`CommandHistory::begin_batch`].
pub const MAX_BATCH_DEPTH: usize = 64;
/// Maximum number of operations inside one open batch group.
pub const MAX_BATCH_OPERATIONS: usize = 4096;
/// Maximum accepted batch label length in Unicode scalar values.
pub const MAX_LABEL_CHARS: usize = 256;

/// Monotonic deterministic identifier of a committed history entry.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CommandId(u64);

impl CommandId {
    /// Numeric value of the id as logged/serialized in diagnostics.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

impl fmt::Display for CommandId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "#{}", self.0)
    }
}

/// Typed errors returned by [`CommandHistory`] and [`EditorEdit`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum HistoryError {
    /// A history limit of zero entries was requested.
    InvalidLimit,
    /// A batch label was empty/blank or exceeded [`MAX_LABEL_CHARS`].
    InvalidLabel,
    /// The undo stack is empty.
    NothingToUndo,
    /// The redo stack is empty.
    NothingToRedo,
    /// Undo/redo/batch mutation was requested while a batch group is open.
    BatchOpen,
    /// `end_batch`/`cancel_batch` was called without an open batch group.
    NoOpenBatch,
    /// The outermost batch group contained no operations.
    EmptyBatch,
    /// Nested batch depth would exceed [`MAX_BATCH_DEPTH`].
    BatchDepthExceeded {
        /// Requested depth.
        depth: usize,
        /// Configured limit.
        limit: usize,
    },
    /// A batch group would exceed [`MAX_BATCH_OPERATIONS`].
    BatchOperationsExceeded {
        /// Requested operation count.
        count: usize,
        /// Configured limit.
        limit: usize,
    },
    /// The command id space (`u64`) is exhausted.
    IdOverflow,
    /// Before/after snapshots belong to different editor domains.
    SnapshotMismatch,
    /// Applying a new operation failed; rollback diagnostics may be present.
    CommandFailed {
        /// Stable operation kind.
        kind: String,
        /// Failure returned by `apply`.
        message: String,
        /// Optional failure returned while rolling back.
        rollback_error: Option<String>,
    },
    /// Reverting an entry during undo failed; the entry stayed on the undo stack.
    UndoFailed {
        /// Entry id.
        id: u64,
        /// Stable entry kind.
        kind: String,
        /// Failure returned by `revert`.
        message: String,
        /// Optional failure returned while restoring the entry.
        rollback_error: Option<String>,
    },
    /// Re-applying an entry during redo failed; the entry stayed on the redo stack.
    RedoFailed {
        /// Entry id.
        id: u64,
        /// Stable entry kind.
        kind: String,
        /// Failure returned by `apply`.
        message: String,
        /// Optional failure returned while restoring the entry.
        rollback_error: Option<String>,
    },
    /// Cancelling an open batch failed to revert one of its operations.
    BatchCancelFailed {
        /// Failure returned by `revert`.
        message: String,
        /// Optional failure returned while restoring reverted operations.
        rollback_error: Option<String>,
    },
}

impl fmt::Display for HistoryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLimit => f.write_str("лимит истории команд должен быть больше нуля"),
            Self::InvalidLabel => {
                f.write_str("метка группы истории команд пуста или слишком длинна")
            }
            Self::NothingToUndo => f.write_str("нечего отменить"),
            Self::NothingToRedo => f.write_str("нечего повторить"),
            Self::BatchOpen => f.write_str("открыта группа изменений истории команд"),
            Self::NoOpenBatch => f.write_str("нет открытой группы изменений"),
            Self::EmptyBatch => f.write_str("группа изменений пуста"),
            Self::BatchDepthExceeded { depth, limit } => {
                write!(f, "глубина вложенности группы {depth} превышает лимит {limit}")
            }
            Self::BatchOperationsExceeded { count, limit } => {
                write!(
                    f,
                    "число операций в группе {count} превышает лимит {limit}"
                )
            }
            Self::IdOverflow => f.write_str("пространство идентификаторов истории исчерпано"),
            Self::SnapshotMismatch => {
                f.write_str("снимки до/после относятся к разным областям редактора")
            }
            Self::CommandFailed {
                kind,
                message,
                rollback_error,
            } => match rollback_error {
                Some(rollback) => write!(
                    f,
                    "операция '{kind}' не выполнена: {message} (откат: {rollback})"
                ),
                None => write!(f, "операция '{kind}' не выполнена: {message}"),
            },
            Self::UndoFailed {
                id,
                kind,
                message,
                rollback_error,
            } => match rollback_error {
                Some(rollback) => write!(
                    f,
                    "отмена записи #{id} '{kind}' не удалась: {message} (восстановление: {rollback})"
                ),
                None => write!(f, "отмена записи #{id} '{kind}' не удалась: {message}"),
            },
            Self::RedoFailed {
                id,
                kind,
                message,
                rollback_error,
            } => match rollback_error {
                Some(rollback) => write!(
                    f,
                    "повтор записи #{id} '{kind}' не удался: {message} (восстановление: {rollback})"
                ),
                None => write!(f, "повтор записи #{id} '{kind}' не удался: {message}"),
            },
            Self::BatchCancelFailed {
                message,
                rollback_error,
            } => match rollback_error {
                Some(rollback) => {
                    write!(f, "отмена группы не удалась: {message} (откат: {rollback})")
                }
                None => write!(f, "отмена группы не удалась: {message}"),
            },
        }
    }
}

impl std::error::Error for HistoryError {}

/// Reversible operation stored in a [`CommandHistory`].
///
/// Implementations must be deterministic. `apply` and `revert` return
/// human-readable failure messages; the history engine converts them into
/// typed [`HistoryError`] values and attempts rollback without panicking.
pub trait HistoryOperation<Ctx: ?Sized> {
    /// Stable, language-independent operation kind used in logs and metadata.
    fn kind(&self) -> &'static str;
    /// Apply the operation to `ctx`.
    ///
    /// # Errors
    ///
    /// Returns a message when the operation cannot be applied. The history
    /// engine then calls [`HistoryOperation::revert`] to roll back partial
    /// mutations.
    fn apply(&self, ctx: &mut Ctx) -> Result<(), String>;
    /// Revert a previously applied operation on `ctx`.
    ///
    /// # Errors
    ///
    /// Returns a message when the operation cannot be reverted cleanly.
    fn revert(&self, ctx: &mut Ctx) -> Result<(), String>;
}

/// Metadata of a committed history entry.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CommandMeta {
    /// Deterministic entry id.
    pub id: CommandId,
    /// Stable operation kind (`"batch"` for grouped entries).
    pub kind: String,
    /// Human-readable label (`"batch"` entries carry the caller label).
    pub label: String,
    /// Number of primitive operations inside the entry.
    pub operations: usize,
}

/// Result of executing/grouping a command through [`CommandHistory`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CommandOutcome {
    /// The operation was committed as a new history entry.
    Recorded(CommandMeta),
    /// The operation was accumulated in the currently open batch group.
    Grouped {
        /// Number of operations currently pending in the group.
        pending_ops: usize,
        /// Current nested group depth.
        depth: usize,
    },
}

struct HistoryEntry<Op> {
    meta: CommandMeta,
    ops: Vec<Op>,
}

struct BatchState<Op> {
    label: String,
    depth: usize,
    ops: Vec<Op>,
}

/// Bounded deterministic undo/redo history over reversible operations.
pub struct CommandHistory<Op> {
    max_entries: usize,
    next_id: u64,
    undo: VecDeque<HistoryEntry<Op>>,
    redo: VecDeque<HistoryEntry<Op>>,
    batch: Option<BatchState<Op>>,
}

impl<Op> Default for CommandHistory<Op> {
    fn default() -> Self {
        Self::new()
    }
}

impl<Op> CommandHistory<Op> {
    /// Create a history with [`MAX_HISTORY_ENTRIES`] entries.
    #[must_use]
    pub fn new() -> Self {
        Self {
            max_entries: MAX_HISTORY_ENTRIES,
            next_id: 1,
            undo: VecDeque::new(),
            redo: VecDeque::new(),
            batch: None,
        }
    }

    /// Create a history with a custom non-zero undo/redo entry limit.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError::InvalidLimit`] when `max_entries` is zero.
    pub fn with_limit(max_entries: usize) -> Result<Self, HistoryError> {
        if max_entries == 0 {
            return Err(HistoryError::InvalidLimit);
        }
        Ok(Self {
            max_entries,
            next_id: 1,
            undo: VecDeque::new(),
            redo: VecDeque::new(),
            batch: None,
        })
    }

    /// Configured maximum undo/redo stack depth.
    #[must_use]
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Number of committed entries on the undo stack.
    #[must_use]
    pub fn undo_depth(&self) -> usize {
        self.undo.len()
    }

    /// Number of committed entries on the redo stack.
    #[must_use]
    pub fn redo_depth(&self) -> usize {
        self.redo.len()
    }

    /// Number of operations pending in the open batch group.
    #[must_use]
    pub fn pending_batch_ops(&self) -> usize {
        self.batch.as_ref().map_or(0, |batch| batch.ops.len())
    }

    /// Current nested batch depth (`0` when no batch is open).
    #[must_use]
    pub fn batch_depth(&self) -> usize {
        self.batch.as_ref().map_or(0, |batch| batch.depth)
    }

    /// Whether undo can be performed right now.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        self.batch.is_none() && !self.undo.is_empty()
    }

    /// Whether redo can be performed right now.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        self.batch.is_none() && !self.redo.is_empty()
    }

    /// Metadata of the entry that `undo` would revert.
    #[must_use]
    pub fn next_undo_meta(&self) -> Option<CommandMeta> {
        self.undo.back().map(|entry| entry.meta.clone())
    }

    /// Metadata of the entry that `redo` would re-apply.
    #[must_use]
    pub fn next_redo_meta(&self) -> Option<CommandMeta> {
        self.redo.back().map(|entry| entry.meta.clone())
    }

    /// Drop all undo/redo entries, any pending batch, and reset ids to `1`.
    ///
    /// No operation callbacks are invoked: callers must only clear while the
    /// live state already matches the current document (for example after
    /// loading a project or creating a new one).
    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.batch = None;
        self.next_id = 1;
    }

    /// Open a batch group; nested calls deepen the same group.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError::InvalidLabel`] for empty/blank/overlong labels,
    /// [`HistoryError::BatchDepthExceeded`] beyond [`MAX_BATCH_DEPTH`], or
    /// [`HistoryError::IdOverflow`] when no command id can be allocated.
    pub fn begin_batch(&mut self, label: impl Into<String>) -> Result<(), HistoryError> {
        let label = label.into();
        if label.trim().is_empty() || label.chars().count() > MAX_LABEL_CHARS {
            return Err(HistoryError::InvalidLabel);
        }
        if self.next_id == 0 {
            return Err(HistoryError::IdOverflow);
        }
        match self.batch.as_mut() {
            Some(batch) => {
                let depth = batch
                    .depth
                    .checked_add(1)
                    .ok_or(HistoryError::BatchDepthExceeded {
                        depth: usize::MAX,
                        limit: MAX_BATCH_DEPTH,
                    })?;
                if depth > MAX_BATCH_DEPTH {
                    return Err(HistoryError::BatchDepthExceeded {
                        depth,
                        limit: MAX_BATCH_DEPTH,
                    });
                }
                batch.depth = depth;
            }
            None => {
                self.batch = Some(BatchState {
                    label,
                    depth: 1,
                    ops: Vec::new(),
                });
            }
        }
        Ok(())
    }

    /// Close one batch nesting level; the outermost close commits one entry.
    ///
    /// An empty nested level is a no-op that only decreases the depth; an empty
    /// outermost group is rejected with [`HistoryError::EmptyBatch`] and resets
    /// the open-batch state.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError::NoOpenBatch`] when no batch is open,
    /// [`HistoryError::EmptyBatch`] when the outermost group is empty (state is
    /// reset to no open batch), or [`HistoryError::IdOverflow`] when no id can
    /// be allocated (pending operations are reverted).
    pub fn end_batch<Ctx: ?Sized>(&mut self, ctx: &mut Ctx) -> Result<CommandOutcome, HistoryError>
    where
        Op: HistoryOperation<Ctx>,
    {
        let Some(batch) = self.batch.as_mut() else {
            return Err(HistoryError::NoOpenBatch);
        };
        if batch.depth > 1 {
            batch.depth -= 1;
            return Ok(CommandOutcome::Grouped {
                pending_ops: batch.ops.len(),
                depth: batch.depth,
            });
        }
        let Some(batch) = self.batch.take() else {
            return Err(HistoryError::NoOpenBatch);
        };
        if batch.ops.is_empty() {
            return Err(HistoryError::EmptyBatch);
        }
        if self.next_id == 0 {
            return match revert_ops(&batch.ops, ctx) {
                Ok(()) => Err(HistoryError::IdOverflow),
                Err((message, rollback_error)) => Err(HistoryError::BatchCancelFailed {
                    message,
                    rollback_error,
                }),
            };
        }
        let id = self.allocate_id();
        let meta = CommandMeta {
            id,
            kind: "batch".to_string(),
            label: batch.label,
            operations: batch.ops.len(),
        };
        self.commit_entry(meta.clone(), batch.ops);
        Ok(CommandOutcome::Recorded(meta))
    }

    /// Abort the entire open batch and revert its already-applied operations.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError::NoOpenBatch`] when no batch is open, or
    /// [`HistoryError::BatchCancelFailed`] if a revert fails (remaining
    /// diagnostics are included; already-reverted operations are re-applied in
    /// a best-effort rollback).
    pub fn cancel_batch<Ctx: ?Sized>(&mut self, ctx: &mut Ctx) -> Result<(), HistoryError>
    where
        Op: HistoryOperation<Ctx>,
    {
        let Some(batch) = self.batch.take() else {
            return Err(HistoryError::NoOpenBatch);
        };
        if let Err((message, rollback_error)) = revert_ops(&batch.ops, ctx) {
            return Err(HistoryError::BatchCancelFailed {
                message,
                rollback_error,
            });
        }
        Ok(())
    }

    /// Apply `op` to `ctx` and record it (or append it to the open batch).
    ///
    /// On failure the operation is rolled back and the history is unchanged.
    /// Top-level commits clear the redo stack and evict the oldest entry when
    /// [`CommandHistory::max_entries`] is exceeded.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError::CommandFailed`] when `apply` fails,
    /// [`HistoryError::BatchOperationsExceeded`] when the open batch is full,
    /// or [`HistoryError::IdOverflow`] when the id space is exhausted.
    pub fn execute<Ctx: ?Sized>(
        &mut self,
        ctx: &mut Ctx,
        op: Op,
    ) -> Result<CommandOutcome, HistoryError>
    where
        Op: HistoryOperation<Ctx>,
    {
        if self.batch.is_some() {
            if self.pending_batch_ops() >= MAX_BATCH_OPERATIONS {
                return Err(HistoryError::BatchOperationsExceeded {
                    count: self.pending_batch_ops().saturating_add(1),
                    limit: MAX_BATCH_OPERATIONS,
                });
            }
            if let Err(message) = op.apply(ctx) {
                let rollback_error = op.revert(ctx).err();
                return Err(HistoryError::CommandFailed {
                    kind: op.kind().to_string(),
                    message,
                    rollback_error,
                });
            }
            if let Some(batch) = self.batch.as_mut() {
                batch.ops.push(op);
                return Ok(CommandOutcome::Grouped {
                    pending_ops: batch.ops.len(),
                    depth: batch.depth,
                });
            }
            return Err(HistoryError::NoOpenBatch);
        }
        if self.next_id == 0 {
            return Err(HistoryError::IdOverflow);
        }
        if let Err(message) = op.apply(ctx) {
            let rollback_error = op.revert(ctx).err();
            return Err(HistoryError::CommandFailed {
                kind: op.kind().to_string(),
                message,
                rollback_error,
            });
        }
        let id = self.allocate_id();
        let meta = CommandMeta {
            id,
            kind: op.kind().to_string(),
            label: op.kind().to_string(),
            operations: 1,
        };
        self.commit_entry(meta.clone(), vec![op]);
        Ok(CommandOutcome::Recorded(meta))
    }

    /// Record an operation that was already applied directly to the target.
    ///
    /// Editor snapshot operations mutate their domain and then record the
    /// before/after snapshots here; redo re-applies the recorded snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError::BatchOperationsExceeded`] when the open batch is
    /// full, or [`HistoryError::IdOverflow`] when the id space is exhausted.
    pub fn record_applied<Ctx: ?Sized>(&mut self, op: Op) -> Result<CommandOutcome, HistoryError>
    where
        Op: HistoryOperation<Ctx>,
    {
        if self.batch.is_some() {
            if self.pending_batch_ops() >= MAX_BATCH_OPERATIONS {
                return Err(HistoryError::BatchOperationsExceeded {
                    count: self.pending_batch_ops().saturating_add(1),
                    limit: MAX_BATCH_OPERATIONS,
                });
            }
            if let Some(batch) = self.batch.as_mut() {
                batch.ops.push(op);
                return Ok(CommandOutcome::Grouped {
                    pending_ops: batch.ops.len(),
                    depth: batch.depth,
                });
            }
            return Err(HistoryError::NoOpenBatch);
        }
        if self.next_id == 0 {
            return Err(HistoryError::IdOverflow);
        }
        let id = self.allocate_id();
        let meta = CommandMeta {
            id,
            kind: op.kind().to_string(),
            label: op.kind().to_string(),
            operations: 1,
        };
        self.commit_entry(meta.clone(), vec![op]);
        Ok(CommandOutcome::Recorded(meta))
    }

    /// Revert the most recent entry and move it to the redo stack.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError::BatchOpen`] while a batch is open,
    /// [`HistoryError::NothingToUndo`] when the stack is empty, or
    /// [`HistoryError::UndoFailed`] when the revert fails (the entry stays on
    /// the undo stack and a best-effort rollback is documented in the error).
    pub fn undo<Ctx: ?Sized>(&mut self, ctx: &mut Ctx) -> Result<CommandMeta, HistoryError>
    where
        Op: HistoryOperation<Ctx>,
    {
        if self.batch.is_some() {
            return Err(HistoryError::BatchOpen);
        }
        let Some(entry) = self.undo.pop_back() else {
            return Err(HistoryError::NothingToUndo);
        };
        if let Err((message, rollback_error)) = revert_ops(&entry.ops, ctx) {
            let error = HistoryError::UndoFailed {
                id: entry.meta.id.get(),
                kind: entry.meta.kind.clone(),
                message,
                rollback_error,
            };
            self.undo.push_back(entry);
            return Err(error);
        }
        let meta = entry.meta.clone();
        self.push_redo(entry);
        Ok(meta)
    }

    /// Re-apply the most recent undone entry and move it to the undo stack.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError::BatchOpen`] while a batch is open,
    /// [`HistoryError::NothingToRedo`] when the redo stack is empty, or
    /// [`HistoryError::RedoFailed`] when re-apply fails (the entry stays on the
    /// redo stack and a best-effort rollback is documented in the error).
    pub fn redo<Ctx: ?Sized>(&mut self, ctx: &mut Ctx) -> Result<CommandMeta, HistoryError>
    where
        Op: HistoryOperation<Ctx>,
    {
        if self.batch.is_some() {
            return Err(HistoryError::BatchOpen);
        }
        let Some(entry) = self.redo.pop_back() else {
            return Err(HistoryError::NothingToRedo);
        };
        if let Err((message, rollback_error)) = apply_ops(&entry.ops, ctx) {
            let error = HistoryError::RedoFailed {
                id: entry.meta.id.get(),
                kind: entry.meta.kind.clone(),
                message,
                rollback_error,
            };
            self.redo.push_back(entry);
            return Err(error);
        }
        let meta = entry.meta.clone();
        self.push_undo(entry);
        Ok(meta)
    }

    fn allocate_id(&mut self) -> CommandId {
        let id = self.next_id;
        self.next_id = self.next_id.checked_add(1).unwrap_or(0);
        CommandId(id)
    }

    fn commit_entry(&mut self, meta: CommandMeta, ops: Vec<Op>) {
        let entry = HistoryEntry { meta, ops };
        self.redo.clear();
        self.push_undo(entry);
    }

    fn push_undo(&mut self, entry: HistoryEntry<Op>) {
        while self.undo.len() >= self.max_entries {
            let _ = self.undo.pop_front();
        }
        self.undo.push_back(entry);
    }

    fn push_redo(&mut self, entry: HistoryEntry<Op>) {
        while self.redo.len() >= self.max_entries {
            let _ = self.redo.pop_front();
        }
        self.redo.push_back(entry);
    }
}

fn apply_ops<Ctx: ?Sized, Op: HistoryOperation<Ctx>>(
    ops: &[Op],
    ctx: &mut Ctx,
) -> Result<(), (String, Option<String>)> {
    for (index, op) in ops.iter().enumerate() {
        if let Err(message) = op.apply(ctx) {
            let mut rollback_error: Option<String> = None;
            if let Err(error) = op.revert(ctx) {
                rollback_error = Some(error);
            }
            for previous in ops[..index].iter().rev() {
                if let Err(error) = previous.revert(ctx) {
                    if rollback_error.is_none() {
                        rollback_error = Some(error);
                    }
                }
            }
            return Err((message, rollback_error));
        }
    }
    Ok(())
}

fn revert_ops<Ctx: ?Sized, Op: HistoryOperation<Ctx>>(
    ops: &[Op],
    ctx: &mut Ctx,
) -> Result<(), (String, Option<String>)> {
    for index in (0..ops.len()).rev() {
        if let Err(message) = ops[index].revert(ctx) {
            let mut rollback_error: Option<String> = None;
            for next_op in ops.iter().skip(index + 1) {
                if let Err(error) = next_op.apply(ctx) {
                    if rollback_error.is_none() {
                        rollback_error = Some(error);
                    }
                }
            }
            if let Err(error) = ops[index].apply(ctx) {
                if rollback_error.is_none() {
                    rollback_error = Some(error);
                }
            }
            return Err((message, rollback_error));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Editor snapshot edits
// ---------------------------------------------------------------------------

/// Stable kinds of built-in editor operations recorded in the history.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum EditorEditKind {
    /// Add a node to the graph.
    GraphAddNode,
    /// Delete selected graph nodes/links.
    GraphDeleteSelection,
    /// Set one node parameter.
    GraphSetParam,
    /// Reset a node parameters to defaults.
    GraphResetParams,
    /// Deterministic graph auto-layout.
    GraphAutoLayout,
    /// Reset graph to the built-in sample.
    GraphResetSample,
    /// Change viewport mesh shape.
    ViewportMesh,
    /// Change viewport texture preview.
    ViewportTexture,
    /// Change viewport material preview.
    ViewportMaterial,
    /// Regenerate a location scene.
    LocationGenerate,
    /// Cycle the location preset.
    LocationPreset,
    /// Nudge the location seed.
    LocationSeed,
    /// Adjust the selected location object parameter.
    LocationAdjust,
    /// Transform or uniformly scale a location object (gizmo/inspector).
    LocationTransform,
    /// Load a location scene from JSON.
    LocationLoad,
    /// Add a joint to the rigging skeleton.
    RiggingAddJoint,
    /// Assign skin weights to a vertex.
    RiggingWeights,
    /// Normalize all skin weights.
    RiggingNormalize,
    /// Change the maximum influences limit.
    RiggingMaxInfluences,
    /// Toggle/edit joint limits.
    RiggingLimits,
}

impl EditorEditKind {
    /// Stable language-independent kind identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::GraphAddNode => "graph.add_node",
            Self::GraphDeleteSelection => "graph.delete_selection",
            Self::GraphSetParam => "graph.set_param",
            Self::GraphResetParams => "graph.reset_params",
            Self::GraphAutoLayout => "graph.auto_layout",
            Self::GraphResetSample => "graph.reset_sample",
            Self::ViewportMesh => "viewport.mesh",
            Self::ViewportTexture => "viewport.texture",
            Self::ViewportMaterial => "viewport.material",
            Self::LocationGenerate => "location.generate",
            Self::LocationPreset => "location.preset",
            Self::LocationSeed => "location.seed",
            Self::LocationAdjust => "location.adjust",
            Self::LocationTransform => "location.transform",
            Self::LocationLoad => "location.load",
            Self::RiggingAddJoint => "rigging.add_joint",
            Self::RiggingWeights => "rigging.weights",
            Self::RiggingNormalize => "rigging.normalize",
            Self::RiggingMaxInfluences => "rigging.max_influences",
            Self::RiggingLimits => "rigging.limits",
        }
    }

    /// Parse a kind identifier back into [`EditorEditKind`].
    #[must_use]
    pub fn from_kind_str(text: &str) -> Option<Self> {
        match text {
            "graph.add_node" => Some(Self::GraphAddNode),
            "graph.delete_selection" => Some(Self::GraphDeleteSelection),
            "graph.set_param" => Some(Self::GraphSetParam),
            "graph.reset_params" => Some(Self::GraphResetParams),
            "graph.auto_layout" => Some(Self::GraphAutoLayout),
            "graph.reset_sample" => Some(Self::GraphResetSample),
            "viewport.mesh" => Some(Self::ViewportMesh),
            "viewport.texture" => Some(Self::ViewportTexture),
            "viewport.material" => Some(Self::ViewportMaterial),
            "location.generate" => Some(Self::LocationGenerate),
            "location.preset" => Some(Self::LocationPreset),
            "location.seed" => Some(Self::LocationSeed),
            "location.adjust" => Some(Self::LocationAdjust),
            "location.transform" => Some(Self::LocationTransform),
            "location.load" => Some(Self::LocationLoad),
            "rigging.add_joint" => Some(Self::RiggingAddJoint),
            "rigging.weights" => Some(Self::RiggingWeights),
            "rigging.normalize" => Some(Self::RiggingNormalize),
            "rigging.max_influences" => Some(Self::RiggingMaxInfluences),
            "rigging.limits" => Some(Self::RiggingLimits),
            _ => None,
        }
    }

    /// Russian human-readable label for logs and UI hints.
    #[must_use]
    pub const fn label_ru(self) -> &'static str {
        match self {
            Self::GraphAddNode => "добавление узла",
            Self::GraphDeleteSelection => "удаление выделения",
            Self::GraphSetParam => "изменение параметра узла",
            Self::GraphResetParams => "сброс параметров узла",
            Self::GraphAutoLayout => "авто-раскладка графа",
            Self::GraphResetSample => "сброс графа к примеру",
            Self::ViewportMesh => "смена сетки",
            Self::ViewportTexture => "смена текстуры",
            Self::ViewportMaterial => "смена материала",
            Self::LocationGenerate => "генерация локации",
            Self::LocationPreset => "смена пресета локации",
            Self::LocationSeed => "изменение seed локации",
            Self::LocationAdjust => "параметр объекта локации",
            Self::LocationTransform => "трансформация объекта локации",
            Self::LocationLoad => "загрузка локации",
            Self::RiggingAddJoint => "добавление сустава",
            Self::RiggingWeights => "назначение весов",
            Self::RiggingNormalize => "нормализация весов",
            Self::RiggingMaxInfluences => "лимит влияний",
            Self::RiggingLimits => "лимиты сустава",
        }
    }

    /// English human-readable label for logs and UI hints.
    #[must_use]
    pub const fn label_en(self) -> &'static str {
        match self {
            Self::GraphAddNode => "add node",
            Self::GraphDeleteSelection => "delete selection",
            Self::GraphSetParam => "set node parameter",
            Self::GraphResetParams => "reset node parameters",
            Self::GraphAutoLayout => "auto layout graph",
            Self::GraphResetSample => "reset sample graph",
            Self::ViewportMesh => "change mesh",
            Self::ViewportTexture => "change texture",
            Self::ViewportMaterial => "change material",
            Self::LocationGenerate => "generate location",
            Self::LocationPreset => "cycle location preset",
            Self::LocationSeed => "nudge location seed",
            Self::LocationAdjust => "adjust location object",
            Self::LocationTransform => "transform location object",
            Self::LocationLoad => "load location",
            Self::RiggingAddJoint => "add joint",
            Self::RiggingWeights => "assign weights",
            Self::RiggingNormalize => "normalize weights",
            Self::RiggingMaxInfluences => "max influences",
            Self::RiggingLimits => "joint limits",
        }
    }
}

/// Snapshot of graph document and runtime-derived presentation state.
#[derive(Clone, Debug, PartialEq)]
pub struct GraphSnapshot {
    pub(crate) graph: NodeEditor,
    pub(crate) node_data: BTreeMap<EditorNodeId, EditorNodeData>,
    pub(crate) palette_index: usize,
    pub(crate) viewport_applied: AppliedScene,
    pub(crate) last_result: Option<RunReport>,
}

/// Snapshot of the location document (scene and generation parameters).
#[derive(Clone, Debug, PartialEq)]
pub struct LocationSnapshot {
    pub(crate) scene: Option<NativeScene>,
    pub(crate) preset: LocationPreset,
    pub(crate) seed: u64,
    pub(crate) selected: usize,
    pub(crate) path: PathBuf,
    pub(crate) last_message: String,
    pub(crate) last_ok: bool,
}

/// Snapshot of viewport presentation choices (mesh/texture/material).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ViewportSnapshot {
    pub(crate) mesh_shape: MeshShape,
    pub(crate) texture_preview: TexturePreview,
}

/// Domain snapshot captured before and after an editor operation.
#[derive(Clone, Debug, PartialEq)]
pub enum EditorSnapshot {
    /// Graph document/runtime snapshot.
    Graph(GraphSnapshot),
    /// Location scene snapshot.
    Location(LocationSnapshot),
    /// Viewport mesh/material presentation snapshot.
    Viewport(ViewportSnapshot),
    /// Rigging state snapshot.
    Rigging(RiggingState),
}

/// A transactional editor edit stored as before/after domain snapshots.
#[derive(Clone, Debug)]
pub struct EditorEdit {
    kind: EditorEditKind,
    before: EditorSnapshot,
    after: EditorSnapshot,
}

impl EditorEdit {
    /// Create a validated edit from before/after snapshots of the same domain.
    ///
    /// # Errors
    ///
    /// Returns [`HistoryError::SnapshotMismatch`] when the snapshots belong to
    /// different editor domains.
    pub fn new(
        kind: EditorEditKind,
        before: EditorSnapshot,
        after: EditorSnapshot,
    ) -> Result<Self, HistoryError> {
        if std::mem::discriminant(&before) != std::mem::discriminant(&after) {
            return Err(HistoryError::SnapshotMismatch);
        }
        Ok(Self {
            kind,
            before,
            after,
        })
    }
}

impl HistoryOperation<EditorModel> for EditorEdit {
    fn kind(&self) -> &'static str {
        self.kind.as_str()
    }

    fn apply(&self, model: &mut EditorModel) -> Result<(), String> {
        restore_editor_snapshot(model, &self.after);
        Ok(())
    }

    fn revert(&self, model: &mut EditorModel) -> Result<(), String> {
        restore_editor_snapshot(model, &self.before);
        Ok(())
    }
}

fn restore_editor_snapshot(model: &mut EditorModel, snapshot: &EditorSnapshot) {
    match snapshot {
        EditorSnapshot::Graph(graph) => model.restore_graph_snapshot(graph),
        EditorSnapshot::Location(location) => model.restore_location_snapshot(location),
        EditorSnapshot::Viewport(viewport) => model.restore_viewport_snapshot(*viewport),
        EditorSnapshot::Rigging(rigging) => model.restore_rigging_snapshot(rigging),
    }
}

/// Editor command history type used by [`EditorModel`].
pub type EditorHistory = CommandHistory<EditorEdit>;

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Debug)]
    struct AddOp {
        amount: i32,
    }

    impl HistoryOperation<i32> for AddOp {
        fn kind(&self) -> &'static str {
            "add"
        }

        fn apply(&self, ctx: &mut i32) -> Result<(), String> {
            *ctx += self.amount;
            Ok(())
        }

        fn revert(&self, ctx: &mut i32) -> Result<(), String> {
            *ctx -= self.amount;
            Ok(())
        }
    }

    #[derive(Debug, Default)]
    struct FaultyCounter {
        value: i32,
        fail_apply: bool,
        fail_revert: bool,
        fail_apply_after_failure: bool,
    }

    #[derive(Clone, Debug)]
    struct FaultyAdd {
        amount: i32,
        kind_name: &'static str,
    }

    impl HistoryOperation<FaultyCounter> for FaultyAdd {
        fn kind(&self) -> &'static str {
            self.kind_name
        }

        fn apply(&self, ctx: &mut FaultyCounter) -> Result<(), String> {
            ctx.value += self.amount;
            if ctx.fail_apply || ctx.fail_apply_after_failure {
                return Err("apply failed".to_string());
            }
            Ok(())
        }

        fn revert(&self, ctx: &mut FaultyCounter) -> Result<(), String> {
            ctx.value -= self.amount;
            if ctx.fail_revert {
                return Err("revert failed".to_string());
            }
            Ok(())
        }
    }

    fn faulty(amount: i32) -> FaultyAdd {
        FaultyAdd {
            amount,
            kind_name: "faulty_add",
        }
    }

    #[test]
    fn execute_undo_redo_is_deterministic_and_assigns_monotonic_ids() {
        let mut history = CommandHistory::<AddOp>::new();
        assert_eq!(history.max_entries(), MAX_HISTORY_ENTRIES);
        assert_eq!(history.undo_depth(), 0);
        assert_eq!(history.redo_depth(), 0);
        assert!(!history.can_undo());
        assert!(!history.can_redo());
        assert_eq!(history.undo(&mut 0), Err(HistoryError::NothingToUndo));
        assert_eq!(history.redo(&mut 0), Err(HistoryError::NothingToRedo));

        let mut ctx = 0_i32;
        let first = history.execute(&mut ctx, AddOp { amount: 5 }).unwrap();
        let CommandOutcome::Recorded(meta1) = first else {
            panic!("expected recorded entry");
        };
        assert_eq!(meta1.id.get(), 1);
        assert_eq!(meta1.kind, "add");
        assert_eq!(meta1.operations, 1);
        let second = history.execute(&mut ctx, AddOp { amount: -2 }).unwrap();
        let CommandOutcome::Recorded(meta2) = second else {
            panic!("expected recorded entry");
        };
        assert_eq!(meta2.id.get(), 2);
        assert_eq!(ctx, 3);
        assert_eq!(history.undo_depth(), 2);
        assert!(history.can_undo());
        assert_eq!(history.next_undo_meta().map(|meta| meta.id.get()), Some(2));

        let undone = history.undo(&mut ctx).unwrap();
        assert_eq!(undone.id.get(), 2);
        assert_eq!(ctx, 5);
        assert_eq!(history.undo_depth(), 1);
        assert_eq!(history.redo_depth(), 1);
        let redone = history.redo(&mut ctx).unwrap();
        assert_eq!(redone.id.get(), 2);
        assert_eq!(ctx, 3);
        assert_eq!(history.undo_depth(), 2);
        assert_eq!(history.redo_depth(), 0);

        history.undo(&mut ctx).unwrap();
        history.undo(&mut ctx).unwrap();
        assert_eq!(ctx, 0);
        assert_eq!(history.undo(&mut ctx), Err(HistoryError::NothingToUndo));
        assert_eq!(ctx, 0);
        history.redo(&mut ctx).unwrap();
        history.redo(&mut ctx).unwrap();
        assert_eq!(ctx, 3);
        assert_eq!(history.redo(&mut ctx), Err(HistoryError::NothingToRedo));
    }

    #[test]
    fn new_command_clears_redo_and_limit_evicts_oldest_deterministically() {
        let mut history = CommandHistory::<AddOp>::with_limit(2).unwrap();
        assert_eq!(history.max_entries(), 2);
        assert_eq!(
            CommandHistory::<AddOp>::with_limit(0).err(),
            Some(HistoryError::InvalidLimit)
        );

        let mut ctx = 0_i32;
        for amount in [1, 2, 3] {
            history.execute(&mut ctx, AddOp { amount }).unwrap();
        }
        assert_eq!(ctx, 6);
        assert_eq!(history.undo_depth(), 2);
        let mut retained = Vec::new();
        while let Some(meta) = history.next_undo_meta() {
            retained.push(meta.id.get());
            history.undo(&mut ctx).unwrap();
        }
        retained.reverse();
        assert_eq!(retained, vec![2, 3]);
        assert_eq!(ctx, 6 - 3 - 2);
        assert_eq!(history.undo(&mut ctx), Err(HistoryError::NothingToUndo));
        assert_eq!(history.redo_depth(), 2);

        // Undo one step, then execute a new command: redo must be dropped.
        history.redo(&mut ctx).unwrap();
        assert_eq!(history.redo_depth(), 1);
        let outcome = history.execute(&mut ctx, AddOp { amount: 10 }).unwrap();
        let CommandOutcome::Recorded(meta) = outcome else {
            panic!("expected recorded entry");
        };
        assert_eq!(meta.id.get(), 4);
        assert_eq!(history.redo_depth(), 0);
        assert!(!history.can_redo());
        assert_eq!(history.undo_depth(), 2);
        assert_eq!(ctx, 13);
    }

    #[test]
    fn failed_apply_rolls_back_mutations_and_keeps_history_unchanged() {
        let mut history = CommandHistory::<FaultyAdd>::new();
        let mut ctx = FaultyCounter::default();
        history.execute(&mut ctx, faulty(4)).unwrap();
        assert_eq!(ctx.value, 4);
        history.undo(&mut ctx).unwrap();
        assert_eq!(ctx.value, 0);
        assert_eq!(history.redo_depth(), 1);

        ctx.fail_apply = true;
        let error = history.execute(&mut ctx, faulty(9)).unwrap_err();
        assert!(matches!(error, HistoryError::CommandFailed { .. }));
        // Partial +9 was reverted by rollback; redo stack stayed intact.
        assert_eq!(ctx.value, 0);
        assert_eq!(history.undo_depth(), 0);
        assert_eq!(history.redo_depth(), 1);
        assert!(history.can_redo());
        assert_eq!(history.next_redo_meta().map(|meta| meta.id.get()), Some(1));
        ctx.fail_apply = false;
        let redo = history.redo(&mut ctx).unwrap();
        assert_eq!(redo.id.get(), 1);
        assert_eq!(ctx.value, 4);
    }

    #[test]
    fn failed_undo_and_redo_restore_state_and_stack_position() {
        let mut history = CommandHistory::<FaultyAdd>::new();
        let mut ctx = FaultyCounter::default();
        history.execute(&mut ctx, faulty(6)).unwrap();
        ctx.fail_revert = true;
        let error = history.undo(&mut ctx).unwrap_err();
        assert!(matches!(error, HistoryError::UndoFailed { .. }));
        // Revert failed after subtracting; rollback re-applied +6.
        assert_eq!(ctx.value, 6);
        assert_eq!(history.undo_depth(), 1);
        assert_eq!(history.redo_depth(), 0);

        ctx.fail_revert = false;
        history.undo(&mut ctx).unwrap();
        assert_eq!(ctx.value, 0);
        ctx.fail_apply = true;
        let error = history.redo(&mut ctx).unwrap_err();
        assert!(matches!(error, HistoryError::RedoFailed { .. }));
        assert_eq!(ctx.value, 0);
        assert_eq!(history.undo_depth(), 0);
        assert_eq!(history.redo_depth(), 1);
    }

    #[test]
    fn batch_groups_nested_operations_into_one_atomic_entry() {
        let mut history = CommandHistory::<AddOp>::new();
        let mut ctx = 0_i32;
        history.execute(&mut ctx, AddOp { amount: 1 }).unwrap();

        history.begin_batch("group").unwrap();
        assert_eq!(history.batch_depth(), 1);
        assert!(!history.can_undo());
        assert_eq!(history.undo(&mut ctx), Err(HistoryError::BatchOpen));
        let grouped = history.execute(&mut ctx, AddOp { amount: 10 }).unwrap();
        assert!(matches!(
            grouped,
            CommandOutcome::Grouped {
                pending_ops: 1,
                depth: 1
            }
        ));
        history.begin_batch("nested").unwrap();
        assert_eq!(history.batch_depth(), 2);
        let nested_end = history.end_batch(&mut ctx).unwrap();
        assert!(matches!(
            nested_end,
            CommandOutcome::Grouped {
                pending_ops: 1,
                depth: 1
            }
        ));
        history.execute(&mut ctx, AddOp { amount: 100 }).unwrap();
        let committed = history.end_batch(&mut ctx).unwrap();
        let CommandOutcome::Recorded(meta) = committed else {
            panic!("expected recorded batch");
        };
        assert_eq!(meta.id.get(), 2);
        assert_eq!(meta.kind, "batch");
        assert_eq!(meta.label, "group");
        assert_eq!(meta.operations, 2);
        assert_eq!(ctx, 111);
        assert_eq!(history.undo_depth(), 2);
        assert_eq!(history.batch_depth(), 0);

        history.undo(&mut ctx).unwrap();
        assert_eq!(ctx, 1);
        history.undo(&mut ctx).unwrap();
        assert_eq!(ctx, 0);
        history.redo(&mut ctx).unwrap();
        history.redo(&mut ctx).unwrap();
        assert_eq!(ctx, 111);
    }

    #[test]
    fn empty_and_invalid_batches_are_rejected_without_history_mutation() {
        let mut history = CommandHistory::<AddOp>::new();
        let mut ctx = 0_i32;
        assert_eq!(
            history.begin_batch("   ").unwrap_err(),
            HistoryError::InvalidLabel
        );
        assert_eq!(
            history
                .begin_batch("x".repeat(MAX_LABEL_CHARS + 1))
                .unwrap_err(),
            HistoryError::InvalidLabel
        );
        assert_eq!(
            history.end_batch(&mut ctx).unwrap_err(),
            HistoryError::NoOpenBatch
        );
        assert_eq!(
            history.cancel_batch(&mut ctx).unwrap_err(),
            HistoryError::NoOpenBatch
        );

        history.begin_batch("empty").unwrap();
        assert_eq!(
            history.end_batch(&mut ctx).unwrap_err(),
            HistoryError::EmptyBatch
        );
        assert_eq!(history.batch_depth(), 0);
        assert_eq!(history.undo_depth(), 0);
        assert_eq!(history.redo_depth(), 0);

        // An empty nested group does not invalidate a non-empty outer group.
        history.begin_batch("outer").unwrap();
        history.execute(&mut ctx, AddOp { amount: 2 }).unwrap();
        history.begin_batch("inner empty").unwrap();
        let inner = history.end_batch(&mut ctx).unwrap();
        assert!(matches!(
            inner,
            CommandOutcome::Grouped {
                pending_ops: 1,
                depth: 1
            }
        ));
        let outer = history.end_batch(&mut ctx).unwrap();
        assert!(matches!(outer, CommandOutcome::Recorded(_)));
        assert_eq!(ctx, 2);
        history.undo(&mut ctx).unwrap();
        assert_eq!(ctx, 0);
    }

    #[test]
    fn batch_depth_cancel_and_operation_limits_are_enforced() {
        let mut history = CommandHistory::<AddOp>::new();
        let mut ctx = 0_i32;
        for _ in 0..MAX_BATCH_DEPTH {
            history.begin_batch("deep").unwrap();
        }
        assert_eq!(history.batch_depth(), MAX_BATCH_DEPTH);
        assert!(matches!(
            history.begin_batch("too deep").unwrap_err(),
            HistoryError::BatchDepthExceeded { .. }
        ));
        history.execute(&mut ctx, AddOp { amount: 7 }).unwrap();
        // Unwind nested levels; the final outer end commits the group.
        for _ in 1..MAX_BATCH_DEPTH {
            history.end_batch(&mut ctx).unwrap();
        }
        let committed = history.end_batch(&mut ctx).unwrap();
        assert!(matches!(committed, CommandOutcome::Recorded(_)));
        assert_eq!(ctx, 7);
        history.undo(&mut ctx).unwrap();
        assert_eq!(ctx, 0);

        // Cancelling a batch reverts every pending operation, newest first.
        history.begin_batch("cancel").unwrap();
        history.execute(&mut ctx, AddOp { amount: 3 }).unwrap();
        history.execute(&mut ctx, AddOp { amount: 4 }).unwrap();
        assert_eq!(ctx, 7);
        history.cancel_batch(&mut ctx).unwrap();
        assert_eq!(ctx, 0);
        assert_eq!(history.undo_depth(), 0);
        assert_eq!(history.batch_depth(), 0);

        history.begin_batch("limit").unwrap();
        for _ in 0..MAX_BATCH_OPERATIONS {
            history.execute(&mut ctx, AddOp { amount: 1 }).unwrap();
        }
        assert_eq!(history.pending_batch_ops(), MAX_BATCH_OPERATIONS);
        assert!(matches!(
            history.execute(&mut ctx, AddOp { amount: 1 }).unwrap_err(),
            HistoryError::BatchOperationsExceeded { .. }
        ));
        history.cancel_batch(&mut ctx).unwrap();
        assert_eq!(ctx, 0);
    }

    #[test]
    fn id_overflow_is_checked_and_clear_resets_sequence() {
        let mut history = CommandHistory::<AddOp>::new();
        let mut ctx = 0_i32;
        history.execute(&mut ctx, AddOp { amount: 1 }).unwrap();
        history.execute(&mut ctx, AddOp { amount: 1 }).unwrap();
        history.undo(&mut ctx).unwrap();
        history.clear();
        assert_eq!(history.undo_depth(), 0);
        assert_eq!(history.redo_depth(), 0);
        assert_eq!(history.batch_depth(), 0);
        let outcome = history.execute(&mut ctx, AddOp { amount: 1 }).unwrap();
        let CommandOutcome::Recorded(meta) = outcome else {
            panic!("expected recorded entry");
        };
        assert_eq!(meta.id.get(), 1);

        history.next_id = u64::MAX;
        let outcome = history.execute(&mut ctx, AddOp { amount: 2 }).unwrap();
        let CommandOutcome::Recorded(meta) = outcome else {
            panic!("expected recorded entry");
        };
        assert_eq!(meta.id.get(), u64::MAX);
        let before = ctx;
        assert_eq!(
            history.execute(&mut ctx, AddOp { amount: 5 }).unwrap_err(),
            HistoryError::IdOverflow
        );
        assert_eq!(ctx, before);
        assert_eq!(
            history.begin_batch("no ids").unwrap_err(),
            HistoryError::IdOverflow
        );
    }

    #[test]
    fn clear_during_batch_drops_pending_group_and_history_entries() {
        let mut history = CommandHistory::<AddOp>::with_limit(4).unwrap();
        let mut ctx = 0_i32;
        history.begin_batch("pending").unwrap();
        history.execute(&mut ctx, AddOp { amount: 2 }).unwrap();
        history.clear();
        assert_eq!(history.batch_depth(), 0);
        assert_eq!(history.pending_batch_ops(), 0);
        assert!(!history.can_undo());
        assert!(!history.can_redo());
    }

    #[test]
    fn editor_edit_rejects_mismatched_snapshots_and_errors_render_non_empty() {
        let viewport = EditorSnapshot::Viewport(ViewportSnapshot {
            mesh_shape: MeshShape::Cube,
            texture_preview: TexturePreview::Graph,
        });
        let location = EditorSnapshot::Location(LocationSnapshot {
            scene: None,
            preset: LocationPreset::Courtyard,
            seed: 1,
            selected: 0,
            path: PathBuf::new(),
            last_message: String::new(),
            last_ok: true,
        });
        assert_eq!(
            EditorEdit::new(EditorEditKind::ViewportMesh, viewport.clone(), location).err(),
            Some(HistoryError::SnapshotMismatch)
        );
        let edit =
            EditorEdit::new(EditorEditKind::ViewportMesh, viewport.clone(), viewport).unwrap();
        assert_eq!(edit.kind(), "viewport.mesh");
        let graph = EditorSnapshot::Graph(GraphSnapshot {
            graph: NodeEditor::new(),
            node_data: BTreeMap::new(),
            palette_index: 0,
            viewport_applied: AppliedScene::with_defaults(crate::lang::Lang::Ru),
            last_result: None,
        });
        assert!(EditorEdit::new(EditorEditKind::GraphAddNode, graph.clone(), graph).is_ok());
        for error in [
            HistoryError::InvalidLimit,
            HistoryError::InvalidLabel,
            HistoryError::NothingToUndo,
            HistoryError::NothingToRedo,
            HistoryError::BatchOpen,
            HistoryError::NoOpenBatch,
            HistoryError::EmptyBatch,
            HistoryError::BatchDepthExceeded {
                depth: 33,
                limit: 32,
            },
            HistoryError::BatchOperationsExceeded { count: 2, limit: 1 },
            HistoryError::IdOverflow,
            HistoryError::SnapshotMismatch,
            HistoryError::CommandFailed {
                kind: "add".to_string(),
                message: "boom".to_string(),
                rollback_error: Some("rollback".to_string()),
            },
            HistoryError::UndoFailed {
                id: 1,
                kind: "add".to_string(),
                message: "boom".to_string(),
                rollback_error: None,
            },
            HistoryError::RedoFailed {
                id: 1,
                kind: "add".to_string(),
                message: "boom".to_string(),
                rollback_error: None,
            },
            HistoryError::BatchCancelFailed {
                message: "boom".to_string(),
                rollback_error: None,
            },
        ] {
            assert!(!error.to_string().is_empty());
        }
    }

    #[test]
    fn benchmark_smoke_long_sequence_stays_bounded_and_consistent() {
        let mut history = CommandHistory::<AddOpLong>::with_limit(64).unwrap();
        let mut ctx = 0_i64;
        for index in 0..5_000_i64 {
            history
                .execute(&mut ctx, AddOpLong { amount: index % 7 })
                .unwrap();
            assert!(history.undo_depth() <= 64);
        }
        let expected_total: i64 = (0..5_000_i64).map(|index| index % 7).sum();
        assert_eq!(ctx, expected_total);
        for _ in 0..64 {
            history.undo(&mut ctx).unwrap();
        }
        assert_eq!(history.undo(&mut ctx), Err(HistoryError::NothingToUndo));
        for _ in 0..64 {
            history.redo(&mut ctx).unwrap();
        }
        assert_eq!(ctx, expected_total);
        assert_eq!(history.redo(&mut ctx), Err(HistoryError::NothingToRedo));
    }

    #[derive(Clone, Debug)]
    struct AddOpLong {
        amount: i64,
    }

    impl HistoryOperation<i64> for AddOpLong {
        fn kind(&self) -> &'static str {
            "add_long"
        }

        fn apply(&self, ctx: &mut i64) -> Result<(), String> {
            *ctx = ctx.saturating_add(self.amount);
            Ok(())
        }

        fn revert(&self, ctx: &mut i64) -> Result<(), String> {
            *ctx = ctx.saturating_sub(self.amount);
            Ok(())
        }
    }
}
