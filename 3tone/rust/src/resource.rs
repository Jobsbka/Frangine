//! Safe generational resource storage for renderer and audio backend adapters.

use std::fmt;

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ResourceHandle {
    slot: u32,
    generation: u32,
}
impl ResourceHandle {
    #[must_use]
    pub const fn slot(self) -> u32 {
        self.slot
    }
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }
    #[must_use]
    pub const fn to_raw(self) -> u64 {
        ((self.generation as u64) << 32) | self.slot as u64
    }
}

#[derive(Debug)]
pub enum ResourceError {
    CapacityExceeded,
    GenerationExhausted { slot: u32 },
}

impl fmt::Display for ResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityExceeded => f.write_str("resource arena capacity exceeded"),
            Self::GenerationExhausted { slot } => {
                write!(f, "resource arena generation exhausted for slot {slot}")
            }
        }
    }
}
impl std::error::Error for ResourceError {}

struct Slot<T> {
    generation: u32,
    value: Option<T>,
}

/// Stores backend-owned resource metadata without raw pointers. A removed handle can
/// never resolve to a later object reusing the same slot.
pub struct ResourceArena<T> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    live: usize,
}
impl<T> Default for ResourceArena<T> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            live: 0,
        }
    }
}
impl<T> ResourceArena<T> {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.live
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    pub fn insert(&mut self, value: T) -> Result<ResourceHandle, ResourceError> {
        if let Some(slot_index) = self.free.pop() {
            let slot = &mut self.slots[slot_index as usize];
            debug_assert!(slot.value.is_none(), "free slot must not contain a value");
            slot.value = Some(value);
            self.live += 1;
            return Ok(ResourceHandle {
                slot: slot_index,
                generation: slot.generation,
            });
        }
        let slot_index =
            u32::try_from(self.slots.len()).map_err(|_| ResourceError::CapacityExceeded)?;
        self.slots.push(Slot {
            generation: 1,
            value: Some(value),
        });
        self.live += 1;
        Ok(ResourceHandle {
            slot: slot_index,
            generation: 1,
        })
    }

    #[must_use]
    pub fn get(&self, handle: ResourceHandle) -> Option<&T> {
        self.slots
            .get(handle.slot as usize)
            .filter(|slot| slot.generation == handle.generation)?
            .value
            .as_ref()
    }
    pub fn get_mut(&mut self, handle: ResourceHandle) -> Option<&mut T> {
        self.slots
            .get_mut(handle.slot as usize)
            .filter(|slot| slot.generation == handle.generation)?
            .value
            .as_mut()
    }
    /// Remove a live handle. Returns `Ok(None)` for stale/unknown handles.
    ///
    /// Generation overflow is reported as a typed error instead of silently leaking the slot.
    pub fn remove(&mut self, handle: ResourceHandle) -> Result<Option<T>, ResourceError> {
        let Some(slot) = self.slots.get_mut(handle.slot as usize) else {
            return Ok(None);
        };
        if slot.generation != handle.generation || slot.value.is_none() {
            return Ok(None);
        }
        let next_generation = slot
            .generation
            .checked_add(1)
            .ok_or(ResourceError::GenerationExhausted { slot: handle.slot })?;
        let value = slot.value.take();
        self.live -= 1;
        slot.generation = next_generation;
        self.free.push(handle.slot);
        Ok(value)
    }
    pub fn iter(&self) -> impl Iterator<Item = (ResourceHandle, &T)> {
        self.slots.iter().enumerate().filter_map(|(index, slot)| {
            slot.value.as_ref().map(|value| {
                (
                    ResourceHandle {
                        slot: index as u32,
                        generation: slot.generation,
                    },
                    value,
                )
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_handles_do_not_alias_reused_slots() {
        let mut arena = ResourceArena::new();
        let old = arena.insert(String::from("old")).unwrap();
        assert_eq!(arena.remove(old).unwrap().as_deref(), Some("old"));
        let new = arena.insert(String::from("new")).unwrap();
        assert_eq!(old.slot(), new.slot());
        assert_ne!(old.generation(), new.generation());
        assert!(arena.get(old).is_none());
        assert_eq!(arena.get(new).map(String::as_str), Some("new"));
    }

    #[test]
    fn remove_reports_generation_exhaustion_without_silent_slot_leak() {
        let mut arena = ResourceArena::new();
        let handle = arena.insert("value").unwrap();
        let slot = handle.slot();
        arena.slots[slot as usize].generation = u32::MAX;
        let overflow_handle = ResourceHandle {
            slot,
            generation: u32::MAX,
        };

        let err = arena.remove(overflow_handle).unwrap_err();
        assert!(matches!(
            err,
            ResourceError::GenerationExhausted { slot: exhausted } if exhausted == slot
        ));
        assert_eq!(arena.len(), 1);
        assert_eq!(arena.slots[slot as usize].value.as_deref(), Some("value"));
        assert!(arena.free.is_empty());
    }

    #[test]
    fn stale_remove_returns_none() {
        let mut arena = ResourceArena::new();
        let old = arena.insert(1_u32).unwrap();
        assert_eq!(arena.remove(old).unwrap(), Some(1));
        assert_eq!(arena.remove(old).unwrap(), None);
        assert_eq!(
            arena
                .remove(ResourceHandle {
                    slot: 99,
                    generation: 1
                })
                .unwrap(),
            None
        );
    }
}
