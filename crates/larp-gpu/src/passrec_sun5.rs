//! F8 only. The 65de shader reads the descriptor word at byte 536
//! of promoted t0+68 (t132 space1). The CPU mirror may be stale.
//! Keep the existing binding and reserve at most one 544-byte range per exec.
use super::{Exec, HostList, SunRange, sun_copy};

const LABEL: &str = "sun compute t0+68 held";
const SIZE: u64 = 544;

pub(super) fn capture(list: &HostList, exec: &mut Exec, address: u64, size: u32, waited: &mut bool) {
    if size as u64 != SIZE || address == 0 || !address.is_multiple_of(16)
        || address.checked_add(SIZE).is_none() || exec.copies.iter().any(|c| c.place == LABEL)
    {
        return;
    }
    // The usual card_constants path already handles the fed heap.
    if crate::heapfeed::holds(address, SIZE) { return; }
    let Some(s) = list.ridge_held_constants(address, SIZE) else {
        exec.what.push_str(" [t0+68 no unique held card range]");
        return;
    };
    // GPU address includes the suballocation offset, unlike offset_in().
    // SAFETY: this buffer belongs to a shadow held through list retirement.
    let base = unsafe { s.buffer.GetGPUVirtualAddress() };
    let Some(offset) = s.gpu(address).checked_sub(base) else { return };
    let range = SunRange { label: LABEL.to_owned(), buffer: s.buffer.clone(), offset, bytes: SIZE };
    if !*waited {
        crate::barriers::wait(list, crate::barriers::Wait::Dump);
        *waited = true;
    }
    // sun_copy verifies buffer dimension and allocation bounds. The caller
    // supplies the matching CopyAfter as for the other constant readbacks.
    exec.copies.push(sun_copy(list, exec.id, exec.record_frame, "in", &range));
}
