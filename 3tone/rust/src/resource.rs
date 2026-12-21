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
}
impl fmt::Display for ResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "resource arena error: {self:?}")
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
    pub fn remove(&mut self, handle: ResourceHandle) -> Option<T> {
        let slot = self.slots.get_mut(handle.slot as usize)?;
        if slot.generation != handle.generation {
            return None;
        }
        let value = slot.value.take()?;
        self.live -= 1;
        if let Some(next_generation) = slot.generation.checked_add(1) {
            slot.generation = next_generation;
            self.free.push(handle.slot);
        }
        Some(value)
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
        assert_eq!(arena.remove(old).as_deref(), Some("old"));
        let new = arena.insert(String::from("new")).unwrap();
        assert_eq!(old.slot(), new.slot());
        assert_ne!(old.generation(), new.generation());
        assert!(arena.get(old).is_none());
        assert_eq!(arena.get(new).map(String::as_str), Some("new"));
    }
}
