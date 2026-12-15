//! F8 probes immediately around the application's NGX evaluation.
//! Keep the existing chunk pool and submission/retirement protocol.
use super::*;
use std::ffi::c_void;
use windows::core::Interface;

pub(crate) fn ridge_recording(frame: u64) -> bool {
    let first = RIDGE_START.load(Relaxed);
    first != u64::MAX && frame.wrapping_sub(first) < RIDGE_FRAMES
        && TOGGLE.load(Relaxed) && config().is_some_and(|c| c.watch.is_empty())
}

// Count all NGX dispatches, including a failed RR attempt followed by SR,
// against the same budget. Never displace a required scene capture.
pub(super) fn room(a: &Alloc, len: u64) -> Result<(), &'static str> {
    if len == 0 || len > (7 << 20) || a.ngx_bytes.saturating_add(len) > (10 << 20) {
        return Err("NGX capture budget");
    }
    let c = config().ok_or("off")?;
    let fits = a.current.is_some_and(|i| a.chunks[i].used.next_multiple_of(ALIGN) + len <= c.chunk);
    if !fits && a.chunks.iter().filter(|ch| !ch.busy).take(3).count() < 3 {
        return Err("NGX pool reserve");
    }
    let pending: u64 = a.chunks.iter().filter(|ch| ch.busy && ch.sealed.is_some()).map(|ch| ch.used).sum();
    if pending + QUEUED.load(Relaxed) + len > c.backlog { return Err("NGX backlog"); }
    Ok(())
}

pub(crate) struct Shot(Exec);

fn eligible(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.DepthOrArraySize == 1 && d.SampleDesc.Count == 1
        && (320..=4096).contains(&d.Width) && (180..=2304).contains(&d.Height)
        && matches!(d.Format.0, 9..=11 | 19 | 20 | 24 | 26..=29 | 33..=35 | 39..=41 | 53..=56 | 60..=62 | 87)
}

fn title_copy(
    list: &HostList, c: &Config, e: &mut Exec, role: &'static str, label: &'static str,
    resource: This, expected: Option<*mut c_void>,
) {
    let Some(t) = crate::resource::host_copy_made(resource) else {
        e.what.push_str(&format!(" [{label} unavailable]"));
        return;
    };
    // SAFETY: this is the live host texture retained for the title binding.
    if expected.is_some_and(|p| t.texture.as_raw() != p) || !eligible(&unsafe { t.texture.GetDesc() }) {
        e.what.push_str(&format!(" [{label} unmatched or unsupported]"));
        return;
    }
    e.copies.push(texture(list, c, &t, role, label.into(), resource as usize, e.id, e.record_frame, true, false, false));
}

pub(crate) fn ngx_before(
    list: &HostList, frame: u64, dispatch: u64, color: This, depth: This,
    vectors: This, mask: This, selected: Option<*mut c_void>, generated: Option<&ID3D12Resource>,
    motion: Option<&ID3D12Resource>, details: impl FnOnce() -> String,
) -> Option<Shot> {
    if !ridge_recording(frame) { return None; }
    let c = config()?;
    let mut e = Exec {
        id: NEXT.fetch_add(1, Relaxed), program: "ridge:ngx-v1".into(),
        what: format!("ridge-ngx-v1 dispatch={dispatch} {}", details()),
        list: list.id(), pos: 0, record_frame: frame, toggle: true,
        submission: 0, in_submission: 0, frame: 0, full: true, copies: Vec::new(), consts: Vec::new(),
    };
    use crate::barriers::{wait, Wait};
    wait(list, Wait::Dump);
    title_copy(list, c, &mut e, "in", "ngx-color", color, None);
    title_copy(list, c, &mut e, "in", "ngx-motion", vectors, None);
    if let Some(raw) = selected {
        if let Some(src) = generated.filter(|r| r.as_raw() == raw) {
            // SAFETY: retained in the RR conversion list. Only the single
            // R8_UNORM surface from that pass has a known private layout.
            let d = unsafe { src.GetDesc() };
            if eligible(&d) && d.Format == DXGI_FORMAT_R8_UNORM && d.MipLevels == 1 {
                e.copies.push(texture_source(list, c, src, None, "in", "ngx-reactive-rr".into(),
                    raw as usize, e.id, frame, true, false, false, false, None));
            } else {
                e.what.push_str(" [unsupported generated mask]");
            }
        } else {
            title_copy(list, c, &mut e, "in", "ngx-reactive", mask, Some(raw));
        }
    }
    title_copy(list, c, &mut e, "in", "ngx-depth", depth, None);
    if let Some(src) = motion {
        // SAFETY: private RR guide restored to shader-read by its producer.
        let d = unsafe { src.GetDesc() };
        if eligible(&d) && d.Format.0 == 34 && d.MipLevels == 1 {
            e.copies.push(texture_source(list, c, src, None, "in", "ngx-specmotion-rr".into(),
                src.as_raw() as usize, e.id, frame, true, false, false, false, None));
        }
    }
    wait(list, Wait::CopyAfter);
    Some(Shot(e))
}

pub(crate) fn ngx_after(list: &HostList, shot: Option<Shot>, output: This, actual: *mut c_void) {
    let Some(Shot(mut e)) = shot else { return };
    if !actual.is_null() && let Some(c) = config() {
        use crate::barriers::{wait, Wait};
        wait(list, Wait::Dump);
        title_copy(list, c, &mut e, "out", "ngx-output", output, Some(actual));
        wait(list, Wait::CopyAfter);
    } else {
        e.what.push_str(" [evaluation failed]");
    }
    let mut pending = lock(&PENDING);
    let execs = pending.get_or_insert_with(HashMap::new).entry(e.list).or_default();
    e.pos = execs.len() as u32;
    execs.push(e);
}

#[test]
fn ngx_capture_extents_and_formats() {
    let mut d = D3D12_RESOURCE_DESC {
        Width: 1488, Height: 832, DepthOrArraySize: 1, MipLevels: 1,
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Format: DXGI_FORMAT_R16G16_FLOAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, ..Default::default()
    };
    assert!(eligible(&d));
    assert_eq!(lighting_crop(1488, 832), [595,332,298,168]);
    assert_eq!(lighting_crop(2560, 1440), [1024,576,512,288]);
    d.SampleDesc.Count = 2;
    assert!(!eligible(&d));
    d.SampleDesc.Count = 1;
    d.Width = 8192;
    assert!(!eligible(&d));
    d.Width = 1488;
    d.Format = DXGI_FORMAT_BC1_UNORM;
    assert!(!eligible(&d));
}
