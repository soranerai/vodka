//! Diagnostics: the pass recorder. For chosen
//! programs (`LARP_RECORD`), everything an execution reads and writes, on
//! the card: its textures copied before and after it, its tables' constants
//! as the title had them at the bind and at the submission and as the card
//! reads them, and where it stands among the run's submissions. The title's
//! clears are lines among them ([`clear`]).
//!
//! Two ways to keep it:
//! - The ring: the copies go into one buffer on the card, the records of the
//!   last [`RING_FRAMES`] frames are kept, and nothing is read back
//!   until a trigger fires (a flash in the presented picture,
//!   `LARP_RECORD_FLASH=1`). Then the ring is read back and saved as
//!   `record-<frame>-<n>/`.
//! - The toggle (F8): every
//!   frame's copies go straight into read-back buffers of a pool, and a
//!   writer thread saves each once the card has run its list, into
//!   `record-toggle-<first frame>/`.
//!
//! A copy goes into a buffer with the texture's placed footprint (the bytes
//! a texture of the same format holds, row by row), as `PRB1` files hold
//! them. The toggle's copies are not files of their own: a read-back chunk
//! is one file and a frame's constants are one, and `packs.txt` says where
//! each name lies in them ([`write_chunks`]). Nothing here changes a texture's layout for the title: a copy takes its
//! texture from the layout the list's last use of it needs to the copy
//! source layout and back (`crate::barriers::read_first`).

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::descriptor::View;
use crate::host::HostList;
use crate::object::This;
use crate::pipeline::host::HostPipeline;

/// Placed footprints start on 512 bytes.
const ALIGN: u64 = 512;
/// The read-back buffer a save of the ring goes through.
const STAGING: u64 = 64 << 20;
/// Frames after which a list's watched executions that were never
/// submitted, and a toggle chunk's copies whose lists were never submitted,
/// are given up.
const GIVE_UP: u64 = 120;

// ----------------------------------------------------------------------------
// Switches

struct Watch {
    /// 8 or 16 lowercase hex digits: the program hash's first digits.
    prefix: String,
    /// Textures too (no `:c` suffix).
    textures: bool,
}

/// Frames the ring keeps, sized to the flash detector's 4 slots (`SLOTS`): a
/// flash in frame b is found once frame b+1's rows are read, up to 3
/// presents later, so at that present the ring must still hold b-1 to b+4.
const RING_FRAMES: usize = 8;
/// The most bytes of one constant range kept.
const CONST_MAX: u32 = 4096;
/// Saves of the ring at most, and the frames between two.
const MOST_SAVES: u32 = 6;
const REARM: u64 = 120;
/// The flash detector: rows and columns of blocks sampled in the presented
/// picture (rows a multiple of 4), the jump from both neighbours that is a
/// flash where the neighbours agree within `AGREE`, and the blocks that must
/// show it.
const FLASH_ROWS: u32 = 36;
const FLASH_COLUMNS: u32 = 32;
const JUMP: f32 = 0.06;
const AGREE: f32 = 0.02;
const FLASH_BLOCKS: u32 = 1;
/// The crop applies to textures of this many texels or more a side.
const CROP_MIN: u32 = 64;

struct Config {
    watch: Vec<Watch>,
    /// Executions of a watched program recorded in full per frame.
    first: u32,
    /// Texture copies and constant ranges a frame.
    copies: u32,
    consts: u32,
    ring: u64,
    flash: bool,
    /// x, y, w, h in fractions of each texture.
    crop: Option<[f32; 4]>,
    /// Depth textures are copied too.
    depth: bool,
    pool: u64,
    chunk: u64,
    backlog: u64,
    session_cap: u64,
}

fn var<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

fn config() -> Option<&'static Config> {
    static CONFIG: OnceLock<Option<Config>> = OnceLock::new();
    CONFIG.get_or_init(read_config).as_ref()
}

fn ridge_config() -> Config {
    Config {
        watch: Vec::new(), first: 1, copies: 1800, consts: 256, ring: 0, flash: false,
        crop: Some([0.475, 0.465, 0.05, 0.07]), depth: false,
        pool: 512 << 20, chunk: 32 << 20, backlog: 480 << 20, session_cap: 1536 << 20,
    }
}

fn read_config() -> Option<Config> {
    // Ridge diagnostics only: F8 records a bounded central crop. A normal
    // explicit pass-recorder configuration always has priority.
    let Ok(list) = std::env::var("LARP_RECORD") else {
        ridge_dir()?;
        return Some(ridge_config());
    };
    let mut watch = Vec::new();
    for entry in list.split(',').map(str::trim).filter(|e| !e.is_empty()) {
        let (hash, mode) = entry.split_once(':').unwrap_or((entry, ""));
        let hash = hash.trim().trim_start_matches("0x").to_ascii_lowercase();
        let mode = mode.trim();
        if !matches!(hash.len(), 8 | 16) || !hash.bytes().all(|b| b.is_ascii_hexdigit()) || !matches!(mode, "" | "c") {
            tracing::warn!("LARP_RECORD: {entry:?} is not 8 or 16 hex digits with an optional :c; left out");
            continue;
        }
        watch.push(Watch { prefix: hash, textures: mode != "c" });
    }
    if watch.is_empty() {
        tracing::warn!("LARP_RECORD: names no program, the pass recorder is off");
        return None;
    }
    let crop = std::env::var("LARP_RECORD_CROP").ok().and_then(|v| {
        let f: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
        let ok = f.len() == 4
            && f.iter().all(|x| (0.0..=1.0).contains(x))
            && f[2] > 0.0
            && f[3] > 0.0
            && f[0] + f[2] <= 1.0 + 1e-6
            && f[1] + f[3] <= 1.0 + 1e-6;
        if !ok {
            tracing::warn!("LARP_RECORD_CROP: {v:?} is not x,y,w,h in fractions of a texture, textures are copied whole");
        }
        ok.then(|| [f[0], f[1], f[2], f[3]])
    });
    let mb = |name: &str, default: u64| var(name, default).max(1) << 20;
    let c = Config {
        watch,
        first: var("LARP_RECORD_FIRST", 4u32).max(1),
        copies: var("LARP_RECORD_COPIES", 64u32),
        consts: var("LARP_RECORD_CONSTANTS", 512u32),
        ring: mb("LARP_RECORD_RING_MB", 2048),
        flash: std::env::var_os("LARP_RECORD_FLASH").is_some_and(|v| v == "1"),
        crop,
        depth: var("LARP_RECORD_DEPTH", 1u32) != 0,
        pool: mb("LARP_RECORD_POOL_MB", 1024),
        chunk: mb("LARP_RECORD_CHUNK_MB", 128),
        backlog: mb("LARP_RECORD_BACKLOG_MB", 1536),
        session_cap: var("LARP_RECORD_TOGGLE_GB", 40u64).max(1) << 30,
    };
    let watched: Vec<String> =
        c.watch.iter().map(|w| format!("{}{}", w.prefix, if w.textures { "" } else { ":c" })).collect();
    tracing::debug!(
        "pass recorder (LARP_RECORD): watching {}; the first {} executions of each a frame in full; {} frames kept, \
         ring {} MiB, at most {} texture copies and {} constant ranges ({} bytes each) a frame; flash detector {}; \
         {} saves at most, {} frames apart; toggle pool {} MiB in chunks of {} MiB, backlog {} MiB, {} GiB a session; \
         crop {}, depth textures {}; F8 starts and stops continuous recording",
        watched.join(", "),
        c.first,
        RING_FRAMES,
        c.ring >> 20,
        c.copies,
        c.consts,
        CONST_MAX,
        if c.flash {
            format!(
                "on ({} rows, {} columns, a block jumps by more than {} from both neighbours that agree within {}, {} \
                 block(s))",
                FLASH_ROWS, FLASH_COLUMNS, JUMP, AGREE, FLASH_BLOCKS
            )
        } else {
            "off".to_owned()
        },
        MOST_SAVES,
        REARM,
        c.pool >> 20,
        c.chunk >> 20,
        c.backlog >> 20,
        c.session_cap >> 30,
        c.crop.map_or_else(|| "none".to_owned(), |f| format!("{:?} (textures of {} texels or more a side)", f, CROP_MIN)),
        if c.depth { "copied whole" } else { "left out" },
    );
    Some(c)
}

/// Whether the recorder is on (`LARP_RECORD` names a program).
pub fn available() -> bool {
    config().is_some()
}

pub fn on() -> bool {
    config().is_some_and(|c| !c.watch.is_empty() || TOGGLE.load(Relaxed))
}

const RIDGE_FRAMES: u64 = 20;
static RIDGE_START: AtomicU64 = AtomicU64::new(u64::MAX);
// Address for comparison only. Reacquire a live host texture for every copy.
static RIDGE_LIGHT_MASK: AtomicU64 = AtomicU64::new(0);
// Learned from the Alpha dispatch. Match only the two actual title resources
// on later F8 frames, never every half-resolution texture with these formats.
static ALPHA_DISTANCE: AtomicU64 = AtomicU64::new(0);
static ALPHA_MASK: AtomicU64 = AtomicU64::new(0);
// Only an identity hint. Reacquire the live resource and verify its shape
// and UAV binding on every match. No shader constants or extra GPU pool.
static RAY_COLOUR: AtomicU64 = AtomicU64::new(0);
const RAY_WRITER: &str = "ridge-ray-writer ";
const RAY_BUDGET: &str = "03e3e26783a5799b";
const RAY_BINS: &str = "dd411d22d78b3625";
fn ray_stage(hash: &str) -> Option<(u32, u32)> {
    // Local table intervals, verified against two complete pass recordings.
    // Retain both sides of the UAV, including the dispatch that marks skips.
    match hash {
        "2cc4c197ee29e291" => Some((14, 14)),
        "7168dd781ca7efb9" => Some((13, 17)),
        RAY_BUDGET => Some((4, 9)),
        RAY_BINS => Some((3, 5)),
        "6d7fe7745ab9c6d8" => Some((17, 20)),
        "06bb6e728c7c99bf" => Some((13, 13)),
        "130d3d04172e5456" => Some((16, 16)),
        _ => None,
    }
}
fn ray_writer_frame(n: u64) -> bool { matches!(n, 11 | 12) }
fn ray_band(w: u32, h: u32) -> [u32; 4] {
    // Keep the entire height of the reflection crop at the tested scale.
    // A 64x64 square would lose the upper floor at y=168 of 416.
    let rows = lighting_crop(w, h)[3].min(96);
    [w / 2 - 32, (h - rows) / 2, 64, rows]
}
fn ray_budget_range(slot: u8, entry: u32) -> Option<u64> {
    match (slot, entry) {
        (0, 129) => Some(1024), // frame phase at byte 384
        (1, 0) => Some(64 << 10), // tiles
        (1, 8) => Some(256 << 10), // bins, never the entire backing allocation
        _ => None,
    }
}
fn ray_writer_shape(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1
        && d.SampleDesc.Count == 1 && d.Format == DXGI_FORMAT_R11G11B10_FLOAT
        && (128..=2048).contains(&d.Width) && (72..=1152).contains(&d.Height)
}
fn ray_writer_slot(slot: u8, entry: u32, resource: usize, colour: u64) -> bool {
    slot == 1 && (20..=26).contains(&entry) && colour != 0 && resource as u64 == colour
}
// The lighting PS alternates between two packed specular images. Keep both
// identities: CPU command-list recording order need not match frame parity.
static SPECULAR_IMAGES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn remember_specular(resource: usize) {
    if resource == 0 { return; }
    let r = resource as u64;
    for slot in &SPECULAR_IMAGES {
        match slot.compare_exchange(0, r, Relaxed, Relaxed) {
            Ok(_) => return,
            Err(old) if old == r => return,
            Err(_) => {}
        }
    }
}
// Hints for metadata only. Never dereference a remembered address. The
// subsequent comparison uses the resource AND host ID in the copy records.
static RIDGE_HDR: AtomicU64 = AtomicU64::new(0);

fn hdr_view(hash: &str) -> Option<(u32, bool)> {
    // slot 1, (entry, writable). The last pass is a reader of the previous
    // frame's final colour, not another writer.
    match hash {
        "f0c91b4d2578f5bf" => Some((7, true)),
        "348e1e8c414c7eca" => Some((9, true)),
        "577248728544d74b" => Some((6, true)),
        "2da4beb386509b77" => Some((1, false)),
        _ => None,
    }
}

// Metadata only. List recording order differs from queue order. Reserve
// space for new pipelines even when repeated materials fill the first tier.
const HDR_RUNS: u32 = 2048;
const HDR_UNIQUE: usize = 512;
static HDR_SEEN: [Mutex<Vec<usize>>; RIDGE_FRAMES as usize] =
    [const { Mutex::new(Vec::new()) }; RIDGE_FRAMES as usize];
static GLASS_FRAME: [AtomicBool; RIDGE_FRAMES as usize] =
    [const { AtomicBool::new(false) }; RIDGE_FRAMES as usize];

fn hdr_marker(frame: u64, first: u64, count: &[std::sync::atomic::AtomicU32], resource: usize, hdr: u64) -> bool {
    if resource == 0 || resource as u64 != hdr { return false; }
    let Some(i) = frame.checked_sub(first).and_then(|i| usize::try_from(i).ok()) else { return false };
    count.get(i).is_some_and(|n| n.fetch_add(1, Relaxed) < HDR_RUNS)
}

// Keep intervening draws and dispatches visible in submission order without
// allocating readback space for each candidate. GPU scheduling means a
// command may be recorded before the receiver identifies its target.
static HDR_MARKERS: [std::sync::atomic::AtomicU32; RIDGE_FRAMES as usize] =
    [const { std::sync::atomic::AtomicU32::new(0) }; RIDGE_FRAMES as usize];

fn hdr_candidate(list: &HostList, p: &HostPipeline, frame: u64, resource: usize, kind: &str) {
    let first = RIDGE_START.load(Relaxed);
    let hdr = RIDGE_HDR.load(Relaxed);
    if resource == 0 || resource as u64 != hdr { return; }
    let Some(i) = frame.checked_sub(first).filter(|i| *i < RIDGE_FRAMES) else { return };
    let program = p.stages.iter().map(|s| format!("{}:{}", s.shader.stage, s.shader.hash)).collect::<Vec<_>>().join(",");
    let list_id = list.id();
    let note = format!("ridge-hdr-v1 candidate={kind} resource={resource:#x}");
    let mut pending = lock(&PENDING);
    let entries = pending.get_or_insert_with(HashMap::new).entry(list_id).or_default();
    if entries.last().is_some_and(|e| e.record_frame == frame && e.program == program && e.what == note) {
        return;
    }
    if !hdr_marker(frame, first, &HDR_MARKERS, resource, hdr) {
        let mut seen = lock(&HDR_SEEN[i as usize]);
        let pipeline = std::ptr::from_ref(p) as usize;
        if seen.len() >= HDR_UNIQUE || seen.contains(&pipeline) { return; }
        seen.push(pipeline);
    }
    entries.push(Exec {
        id: NEXT.fetch_add(1, Relaxed), program, what: note, list: list_id,
        pos: entries.len() as u32, record_frame: frame, toggle: true,
        submission: 0, in_submission: 0, frame: 0, full: true,
        copies: Vec::new(), consts: Vec::new(),
    });
}

fn ridge_dir() -> Option<&'static PathBuf> {
    static DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
    DIR.get_or_init(|| std::env::var_os("LARP_RIDGE_REPORT").filter(|p| !p.is_empty()).map(PathBuf::from)).as_ref()
}

fn ridge_name(name: &str) -> String {
    if config().is_some_and(|c| c.watch.is_empty()) {
        static STAMP: OnceLock<u128> = OnceLock::new();
        let stamp = STAMP.get_or_init(|| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_millis());
        format!("ridge-f8-{}-{stamp}-{name}", std::process::id())
    } else {
        name.to_owned()
    }
}

pub(crate) fn ridge_picture(frame: u64) -> Option<PathBuf> {
    let first = RIDGE_START.load(Relaxed);
    if first == u64::MAX || frame.wrapping_sub(first) >= RIDGE_FRAMES || !TOGGLE.load(Relaxed) {
        return None;
    }
    Some(ridge_dir()?.join(ridge_name(&format!("frame-{frame}.png"))))
}

#[path = "passrec_ngx.rs"]
mod ngx;
pub(crate) use ngx::{ngx_after, ngx_before, ridge_recording};

// The facade capture needs each individual blend, including repeated
// draws with the same pipeline. Bound the work to the scene colour plane.
fn ridge_scene(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.Format == DXGI_FORMAT_R16G16B16A16_FLOAT
        && d.SampleDesc.Count == 1
        && d.Width >= 960 && d.Height >= 540
        && d.Width * 10 >= u64::from(d.Height) * 12
        && d.Width <= u64::from(d.Height) * 3
}

// Ridge only. Copy the full DSV plane into graphics-queue scratch, then
// keep a small rectangle. D3D12 forbids a source box on a depth texture.
const PROBE: &str = "ridge-z";
const Z_SCRATCH: u64 = 16 << 20;
// A geometry probe can fill half the pool before the shadow dispatches.
// Take it once, after the replay frame has had time to retire.
const SHADOW_FRAME: u64 = 4;
fn geometry_frame(n: u64) -> bool { n == 13 }

// Learn the actual title resources from the lighting receiver, not the
// ordinal of an MRT (decals can rebind the same texture to a different RT).
// These numbers are only compared with live bindings, never dereferenced.
static RIDGE_G73: AtomicU64 = AtomicU64::new(0);
static RIDGE_G125: AtomicU64 = AtomicU64::new(0);
const G73: &str = "ridge-g73";
const G125: &str = "ridge-g125";
fn material_frame(n: u64) -> bool { (8..=10).contains(&n) }
fn material_band(w: u32, h: u32) -> [u32; 4] {
    // At 1488x832 the alternating rail is at crop x=164..179, y=96..102.
    // A row occupies precisely one D3D12 pitch. Keep three consecutive
    // samples away from the full shadow replay and depth capture.
    [w / 2, h / 2 - 4, 64, 24]
}
fn material_label(resource: usize, g73: u64, g125: u64) -> Option<&'static str> {
    if resource == 0 || g73 == g125 { return None; }
    if resource as u64 == g73 { Some(G73) }
    else if resource as u64 == g125 { Some(G125) }
    else { None }
}
fn material_writer(resource: usize) -> Option<(Arc<crate::resource::HostTexture>, String, usize)> {
    let label = material_label(resource, RIDGE_G73.load(Relaxed), RIDGE_G125.load(Relaxed))?;
    let tex = crate::resource::host_copy_made(resource as This)?;
    // SAFETY: the retained texture owns the resource.
    let d = unsafe { tex.texture.GetDesc() };
    (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1
        && d.SampleDesc.Count == 1 && matches!(d.Format.0, 27..=29)
        && (960..=4096).contains(&d.Width) && (540..=2304).contains(&d.Height)
        && d.Width * 10 >= u64::from(d.Height) * 12 && d.Width <= u64::from(d.Height) * 3)
        .then(|| (tex, label.to_owned(), resource))
}

fn protected_frame(frame: u64, first: u64) -> bool {
    first != u64::MAX && frame.checked_sub(first) == Some(SHADOW_FRAME)
}

// Receiver 1cd9. A light's tile can point anywhere in the atlas. Keep two
// short, consecutive windows away from full replay and the geometry probe.
fn local_atlas_frame(frame: u64, first: u64) -> bool {
    matches!(frame.checked_sub(first), Some(1..=3 | 15..=17))
}

fn local_raw_limit(slot: u8, entry: u32) -> Option<u64> {
    match (slot, entry) {
        (0, 27) => Some(12 * 32 * 512), // 12 bitsets of 32 lights
        (1, 3) => Some(512 * 8),        // int2 offsets, 9-bit index
        (0, 178) => Some(140),          // columns at +80, packing at +136
        _ => None,
    }
}

fn local_texture(n: &Named) -> bool {
    n.stage == "pixel" && matches!((n.slot, n.entry), (1, 10) | (0, 121 | 145))
}

// Keep all 13 slices of the cluster map. Round the central pixel crop
// outwards to tile boundaries and include a tile of reprojection margin.
fn local_box(place: &str, d: &D3D12_RESOURCE_DESC) -> Option<[u32; 4]> {
    if d.SampleDesc.Count != 1 || d.MipLevels == 0
        || d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL) { return None; }
    let w = u32::try_from(d.Width).ok()?;
    let h = d.Height;
    match place {
        "local pixel t1+10 srv" if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D
            && d.Format == DXGI_FORMAT_R32_UINT && d.DepthOrArraySize == 13
            && (40..=512).contains(&w) && (22..=288).contains(&h) => {
            let [x,y,a,b] = lighting_crop(w, h);
            Some([x-1, y-1, a+2, b+2])
        }
        "local pixel t0+121 srv" if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && d.Format == DXGI_FORMAT_R32_UINT && d.DepthOrArraySize == 1
            && (128..=16384).contains(&w) && (22..=288).contains(&h)
            && (w * 4).next_multiple_of(256) * h <= 6 << 20 => Some([0,0,w,h]),
        "local pixel t0+145 srv" if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && d.Format == DXGI_FORMAT_R8_UINT && d.DepthOrArraySize == 1
            && (128..=4096).contains(&w) && (128..=4096).contains(&h)
            && w.next_multiple_of(256) * h <= 6 << 20 => Some([0,0,w,h]),
        _ => None,
    }
}

fn gi_replay_input(slot: u8, entry: u32) -> bool {
    matches!((slot, entry), (0, 23 | 38 | 80 | 120) | (1, 0 | 2 | 28))
}

// For a 2D array of one, the stencil plane starts after the depth mips.
// The temporary footprint description below always has just one mip.
fn stencil_subresource(d: &D3D12_RESOURCE_DESC) -> Option<u32> {
    (d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1
        && d.MipLevels != 0 && d.SampleDesc.Count == 1 && matches!(d.Format.0, 19 | 20 | 44 | 45)
        && d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL))
        .then_some(u32::from(d.MipLevels))
}

// Put the semantic name ahead of any aliases before de-duplicating by host.
fn prioritize_depth(named: &mut [Named], receiver: bool, alpha: bool) {
    if let Some(i) = named.iter().position(|n| n.slot == 0 &&
        ((receiver && n.stage == "pixel" && n.entry == 110) ||
         (alpha && n.stage == "compute" && n.entry == 94))) {
        named[..=i].rotate_right(1);
    }
}

// Keep the two GI writers' bent normal, material, metadata and paired
// radiance outputs. Walking their entire atlas set exhausts the F8 budget.
fn gi_probe_view(slot: u8, entry: u32) -> bool {
    matches!((slot, entry), (0, 100) | (1, 10..=15))
}

fn bent_probe_view(slot: u8, entry: u32) -> bool {
    matches!((slot, entry), (0, 48 | 56 | 65 | 94) | (1, 2..=7 | 9))
}

fn depth_band(w: u32, h: u32) -> [u32; 4] {
    [w / 2 - 96, h / 2 - 24, 192, 32]
}

fn geometry_depth(d: &D3D12_RESOURCE_DESC) -> bool {
    d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1
        && d.SampleDesc.Count == 1 && d.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
        && matches!(d.Format.0, 19 | 20 | 39 | 40)
        && (960..=3072).contains(&d.Width) && (540..=1728).contains(&d.Height)
        && d.Width * 10 >= u64::from(d.Height) * 14 && d.Width <= u64::from(d.Height) * 3
}

fn depth_probe(list: &HostList, tex: &crate::resource::HostTexture, mut copy: TexCopy, exec: u64, frame: u64) -> TexCopy {
    static SCRATCH: OnceLock<Option<ID3D12Resource>> = OnceLock::new();
    let result = (|| {
        let ngx = copy.place == "ngx-depth" && copy.state == crate::host::TEXTURE_READ;
        if list.compute || (!ngx && copy.state != 0x10) { return Err("no graphics depth state"); }
        let device = &crate::host::host().ok_or("no device")?.device;
        // SAFETY: subresource zero of a retained, single-sample depth texture.
        let d = unsafe { tex.texture.GetDesc() };
        if !geometry_depth(&d) { return Err("unsupported depth"); }
        let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes = 0;
        unsafe { device.GetCopyableFootprints(&d, 0, 1, 0, Some(&mut fp), None, None, Some(&mut bytes)) };
        let pitch = u64::from(fp.Footprint.RowPitch);
        if fp.Footprint.Format.0 != 39 && fp.Footprint.Format.0 != 41 || bytes == 0
            || bytes > Z_SCRATCH || pitch < d.Width * 4 || pitch * u64::from(d.Height) > Z_SCRATCH {
            return Err("unsupported depth plane");
        }
        let scratch = SCRATCH.get_or_init(|| buffer(D3D12_HEAP_TYPE_DEFAULT, Z_SCRATCH, D3D12_RESOURCE_STATE_COMMON))
            .as_ref().ok_or("depth scratch unavailable")?;
        let [x,y,w,h] = if ngx { lighting_crop(d.Width as u32, d.Height) } else { depth_band(d.Width as u32, d.Height) };
        copy.boxed = [x,y,w,h];
        copy.pitch = w * 4;
        copy.footprint = fp.Footprint.Format.0 as u32;
        copy.rows = h;
        let len = u64::from(copy.pitch * h);
        let (into, offset, dest) = with_alloc(|a| {
            frame_turn(a, frame);
            if ngx { ngx::room(a, len)?; } else if a.copies >= 7000 { return Err("depth copy limit"); }
            let got = alloc(a, len, frame, copy.tail(exec), Some(copy.header()))?;
            if ngx { a.ngx_bytes += len; } else { a.copies += 1; }
            a.inputs.remove(&copy.host);
            Ok(got)
        })?;
        let moved = crate::barriers::read_first(&tex.texture, copy.state, true);
        let l = &list.list;
        // Only graphics draws on the direct queue use this scratch. Its lifetime
        // spans submissions. Order each pair of copies even across command lists.
        use crate::barriers::{wait, Wait, record_textures};
        wait(list, Wait::CopyBefore);
        unsafe {
            if let Some([read, _]) = &moved { record_textures(l, std::slice::from_ref(read)); }
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(scratch),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&tex.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            l.CopyTextureRegion(&to, 0, 0, 0, &from, None);
            if let Some([_, back]) = &moved { record_textures(l, std::slice::from_ref(back)); }
            wait(list, Wait::CopyAfter);
            for row in 0..h {
                let src = u64::from(y+row)*pitch + u64::from(x*4);
                l.CopyBufferRegion(&into, offset + u64::from(row*copy.pitch), scratch, src, u64::from(copy.pitch));
            }
        }
        wait(list, Wait::CopyAfter);
        add(at::COPIES, 1);
        add(at::COPY_BYTES, len);
        Ok(dest)
    })();
    copy.outcome = match result { Ok(d) => Outcome::Copied(d), Err(why) => Outcome::Refused(why) };
    copy
}

fn save_programs(p: &HostPipeline) {
    use std::collections::HashSet;
    static SEEN: OnceLock<Mutex<HashSet<String>>> = OnceLock::new();
    let Some(dir) = ridge_dir() else { return };
    for stage in &p.stages {
        let s = &stage.shader;
        let name = format!("{}-{}", s.stage, s.hash);
        if !lock(SEEN.get_or_init(Default::default)).insert(name.clone()) { continue; }
        let (native, translated) = s.probe_bytes();
        for (suffix, data) in [("source",Some(native)), ("base-dxil",translated.as_deref())] {
            if let Some(bytes) = data.filter(|data| !data.is_empty()) {
                let header = format!("{name} {suffix} {}\n", bytes.len());
                let mut packet = header.into_bytes();
                packet.extend_from_slice(bytes);
                send(Job::Bytes(dir.join(ridge_name("geometry.bin")), packet));
            }
        }
    }
}


// R8 typeless, UNORM or UINT. The lighting pass reads the UNORM view.
fn ridge_mask(d: &D3D12_RESOURCE_DESC) -> bool {
    matches!(d.Format.0, 60..=62)
        && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.SampleDesc.Count == 1 && d.DepthOrArraySize == 1
        && d.Width >= 960 && d.Height >= 540
        && d.Width <= 4096 && d.Height <= 2304
        && d.Width * 10 >= u64::from(d.Height) * 12 && d.Width <= u64::from(d.Height) * 3
}

fn mask_resource(resource: usize) -> bool {
    resource != 0 && crate::resource::host_copy_made(resource as This).is_some_and(|t| {
        // SAFETY: the retained host copy owns the resource.
        let d = unsafe { t.texture.GetDesc() };
        let alpha = (d.Format.0 == 34 && resource as u64 == ALPHA_DISTANCE.load(Relaxed))
            || (d.Format.0 == 42 && resource as u64 == ALPHA_MASK.load(Relaxed));
        let specular = d.Format.0 == 42 && SPECULAR_IMAGES.iter().any(|slot| slot.load(Relaxed) == resource as u64);
        ((alpha || specular) && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && d.SampleDesc.Count == 1 && d.DepthOrArraySize == 1)
            || ridge_mask(&d) || (resource as u64 == RIDGE_LIGHT_MASK.load(Relaxed)
            && matches!(d.Format.0, 27..=29) && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
            && d.SampleDesc.Count == 1 && d.DepthOrArraySize == 1)
    })
}

// Limit table inspection independently of the scene-colour snapshots.
fn ridge_full(frame: u64, pipeline: usize, target: Option<usize>) -> bool {
    type Seen = HashMap<(usize, Option<usize>), (u64, u32)>;
    static SEEN: OnceLock<Mutex<Seen>> = OnceLock::new();
    let mut seen = lock(SEEN.get_or_init(|| Mutex::new(HashMap::new())));
    let count = seen.entry((pipeline, target)).or_default();
    if count.0 < frame { *count = (frame, 0); }
    count.1 += 1;
    count.1 <= if target.is_some() { 1 } else { 8 }
}

/// The watched entry a stage of `p` matches first, and whether any entry it
/// matches wants textures.
fn watched(p: &HostPipeline) -> Option<(usize, bool)> {
    let c = config()?;
    let mut found = None;
    let mut textures = false;
    for s in &p.stages {
        let hash = s.shader.hash.as_bytes();
        for (i, w) in c.watch.iter().enumerate() {
            if hash.len() >= w.prefix.len() && hash[..w.prefix.len()].eq_ignore_ascii_case(w.prefix.as_bytes()) {
                found.get_or_insert(i);
                textures |= w.textures;
            }
        }
    }
    found.map(|i| (i, textures))
}

// ----------------------------------------------------------------------------
// Counts

mod at {
    pub(super) const WATCHED: usize = 0;
    pub(super) const FULL: usize = 1;
    pub(super) const COUNTED: usize = 2;
    pub(super) const COPIES: usize = 3;
    pub(super) const COPY_BYTES: usize = 4;
    pub(super) const CAP: usize = 5;
    pub(super) const ROOM: usize = 6;
    pub(super) const FROZEN: usize = 7;
    pub(super) const STATE: usize = 8;
    pub(super) const KIND: usize = 9;
    pub(super) const DROPPED: usize = 10;
    pub(super) const SAME: usize = 11;
    pub(super) const ASSET: usize = 12;
    pub(super) const CONSTS: usize = 13;
    pub(super) const CONSTS_CAP: usize = 14;
    pub(super) const CONSTS_CUT: usize = 15;
    pub(super) const CARD: usize = 16;
    pub(super) const CARD_NONE: usize = 17;
    pub(super) const PENDING_LOST: usize = 18;
    pub(super) const ROWS: usize = 19;
    pub(super) const ROWS_BUSY: usize = 20;
    pub(super) const TOGGLE_FRAMES: usize = 21;
    pub(super) const TOGGLE_DROPPED: usize = 22;
    pub(super) const QUEUED_BYTES: usize = 23;
    pub(super) const WRITTEN_BYTES: usize = 24;
    pub(super) const LOST: usize = 25;
    pub(super) const RING_BYTES: usize = 26;
    pub(super) const N: usize = 27;
}

/// Since the last report.
static COUNTS: [AtomicU64; at::N] = [const { AtomicU64::new(0) }; at::N];
/// Since the start: flashes found, triggers that were not saved (no saves
/// left, not re-armed, the toggle on), saves written.
static TRIGGERS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Bytes handed to the writer and not yet written.
static QUEUED: AtomicU64 = AtomicU64::new(0);
/// The largest flash score since the last report (f32 bits).
static BEST: AtomicU32 = AtomicU32::new(0);

fn add(i: usize, n: u64) {
    COUNTS[i].fetch_add(n, Relaxed);
}

// ----------------------------------------------------------------------------
// Records

/// Where a copy's bytes are on the card.
#[derive(Clone, Copy)]
enum Dest {
    /// At this position of the ring's stream (the byte is `pos % cap`).
    Ring { pos: u64, len: u64 },
    /// In a toggle chunk.
    Pool { chunk: usize, offset: u64 },
}

/// What came of a texture copy.
enum Outcome {
    Copied(Dest),
    /// Copied before (this frame as an input, or this session as an asset
    /// texture): the execution and the place of that copy.
    Same(u64, String),
    Refused(&'static str),
}

struct TexCopy {
    /// `in` (before the execution) or `out` (after it).
    role: &'static str,
    place: String,
    /// The title's resource and the host texture.
    resource: usize,
    host: usize,
    format: u32,
    /// The footprint's format, and the texture's size (w, h, depth or
    /// slices).
    footprint: u32,
    size: [u32; 3],
    /// The box copied, in texels: x, y, w, h.
    boxed: [u32; 4],
    pitch: u32,
    rows: u32,
    state: u32,
    outcome: Outcome,
}

impl TexCopy {
    fn tail(&self, exec: u64) -> String {
        format!("e{exec}-{}-{}.prb", self.role, file_word(&self.place))
    }

    fn header(&self) -> [u32; 5] {
        [self.boxed[2], self.boxed[3], self.footprint, self.pitch, self.rows]
    }
}

struct ConstRange {
    place: String,
    address: u64,
    /// The bytes kept, and the view's size.
    size: u32,
    view: u32,
    bind: Vec<u8>,
    submit: Option<Vec<u8>>,
    card: Result<Dest, &'static str>,
}

struct Exec {
    id: u64,
    program: String,
    what: String,
    list: u64,
    /// Its place among the list's watched executions.
    pos: u32,
    record_frame: u64,
    toggle: bool,
    /// Set at the list's submission: the run's submission ordinal, the
    /// list's place in it, the frame.
    submission: u64,
    in_submission: u32,
    frame: u64,
    full: bool,
    copies: Vec<TexCopy>,
    consts: Vec<ConstRange>,
}

#[derive(Default)]
struct Frame {
    frame: u64,
    /// Submission ordinals at the title's heap flips, at its present, and
    /// after the host's present.
    flips: Vec<u64>,
    present: Option<u64>,
    host_present: Option<u64>,
    execs: Vec<Exec>,
    /// Executions counted only: program, count, first and last submission.
    counted: Vec<(String, u64, u64, u64)>,
}

#[derive(Default)]
struct Frames {
    ring: VecDeque<Frame>,
    toggle: VecDeque<Frame>,
}

fn frame_in(frames: &mut VecDeque<Frame>, frame: u64) -> &mut Frame {
    let at = match frames.iter().rposition(|f| f.frame == frame) {
        Some(at) => at,
        None => {
            let at = frames.iter().rposition(|f| f.frame < frame).map_or(0, |i| i + 1);
            frames.insert(at, Frame { frame, ..Frame::default() });
            at
        }
    };
    &mut frames[at]
}

static FRAMES: Mutex<Frames> = Mutex::new(Frames { ring: VecDeque::new(), toggle: VecDeque::new() });
/// Watched executions of lists not yet submitted, by list id.
static PENDING: Mutex<Option<HashMap<u64, Vec<Exec>>>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(1);
/// Per watched entry: the frame and the executions of it so far.
static FIRSTS: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ----------------------------------------------------------------------------
// The card's side: the ring and the pool

struct Ring {
    buffer: ID3D12Resource,
    cap: u64,
    head: u64,
}

struct Entry {
    offset: u64,
    len: u64,
    record_frame: u64,
    tail: String,
    head: Option<[u32; 5]>,
    ordinal: Option<u64>,
    path: Option<PathBuf>,
    dropped: bool,
}

struct Chunk {
    buffer: ID3D12Resource,
    used: u64,
    /// Taken from the free chunks, and not given back yet.
    busy: bool,
    /// The frame it was sealed at (no copy goes in after).
    sealed: Option<u64>,
    writing: bool,
    entries: Vec<Entry>,
}

#[derive(Default)]
struct Alloc {
    /// The frame (at recording) the per-frame caps count.
    frame: u64,
    copies: u32,
    material_copies: u32,
    ray_copies: u32,
    ngx_bytes: u64,
    local_bytes: u64,
    consts: u32,
    /// Host textures copied as inputs this frame: the execution and place.
    inputs: HashMap<usize, (u64, String)>,
    ring: Option<Ring>,
    ring_failed: bool,
    frozen: bool,
    chunks: Vec<Chunk>,
    current: Option<usize>,
    /// The current frame's toggle copies are dropped.
    dropped_now: bool,
    /// Frames (at recording) whose toggle copies were dropped.
    dropped: Vec<u64>,
    /// Asset textures copied this session: (resource, host texture).
    assets: HashMap<(usize, usize), (u64, String)>,
}

static ALLOC: Mutex<Option<Alloc>> = Mutex::new(None);

fn with_alloc<R>(f: impl FnOnce(&mut Alloc) -> R) -> R {
    let mut a = lock(&ALLOC);
    f(a.get_or_insert_with(Alloc::default))
}

/// The caps, the inputs copied and the toggle's chunk are a frame's; a
/// thread still recording for the frame before (lists straddle a present)
/// counts into the newer one.
fn frame_turn(a: &mut Alloc, frame: u64) {
    if frame <= a.frame {
        return;
    }
    a.frame = frame;
    a.copies = 0;
    a.material_copies = 0;
    a.ray_copies = 0;
    a.ngx_bytes = 0;
    a.local_bytes = 0;
    a.consts = 0;
    a.inputs.clear();
    a.dropped_now = false;
    seal(a);
}

fn seal(a: &mut Alloc) {
    if let Some(c) = a.current.take() {
        a.chunks[c].sealed = Some(crate::queue::presented());
    }
}

// Optional readbacks must fail before alloc can drop the whole frame.
fn local_room(a: &Alloc, c: &Config, len: u64) -> Result<(), &'static str> {
    if len == 0 || len > 6 << 20 || a.local_bytes.saturating_add(len) > 12 << 20 {
        return Err("local shadow budget");
    }
    let fits = a.current.is_some_and(|i| a.chunks[i].used.next_multiple_of(ALIGN) + len <= c.chunk);
    if !fits && a.chunks.iter().filter(|ch| !ch.busy).take(4).count() < 4 {
        return Err("local shadow pool reserve");
    }
    let pending: u64 = a.chunks.iter().filter(|ch| ch.busy && ch.sealed.is_some()).map(|ch| ch.used).sum();
    if pending + QUEUED.load(Relaxed) + len > c.backlog { return Err("local shadow backlog"); }
    Ok(())
}

fn buffer(kind: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation.
    unsafe { host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made) }.ok()?;
    made.inspect(|b| crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, b))
}

/// Room for `len` bytes of a copy recorded at `record_frame`: the
/// buffer and the byte the copy goes to, and where that is.
fn alloc(
    a: &mut Alloc,
    len: u64,
    record_frame: u64,
    tail: String,
    head: Option<[u32; 5]>,
) -> Result<(ID3D12Resource, u64, Dest), &'static str> {
    let c = config().ok_or("off")?;
    if a.frozen {
        return Err("the ring was being saved");
    }
    if TOGGLE.load(Relaxed) {
        if a.dropped_now {
            return Err("the frame's copies were dropped");
        }
        if len > c.chunk {
            return Err("larger than a chunk of the pool");
        }
        let waiting: u64 = a.chunks.iter().filter(|ch| ch.busy && ch.sealed.is_some()).map(|ch| ch.used).sum();
        let fits = a.current.is_some_and(|i| a.chunks[i].used.next_multiple_of(ALIGN) + len <= c.chunk);
        // Never invalidate the entire replay if a late optional copy does
        // not fit. Keep the hard pool limit and all GPU retirement checks.
        let protected = c.watch.is_empty() && protected_frame(record_frame, RIDGE_START.load(Relaxed));
        let behind = !protected && waiting + QUEUED.load(Relaxed) > c.backlog;
        if !fits {
            seal(a);
            let free = if behind { None } else { a.chunks.iter().position(|ch| !ch.busy) };
            match free {
                Some(i) => {
                    a.chunks[i].busy = true;
                    a.chunks[i].used = 0;
                    a.current = Some(i);
                }
                None => {
                    if !protected { drop_frame(a, record_frame); }
                    return Err(if behind { "the writer was behind" } else { "the pool was empty" });
                }
            }
        } else if behind {
            drop_frame(a, record_frame);
            return Err("the writer was behind");
        }
        let i = a.current.ok_or("no chunk")?;
        let ch = &mut a.chunks[i];
        let offset = ch.used.next_multiple_of(ALIGN);
        ch.used = offset + len;
        ch.entries.push(Entry { offset, len, record_frame, tail, head, ordinal: None, path: None, dropped: false });
        return Ok((ch.buffer.clone(), offset, Dest::Pool { chunk: i, offset }));
    }
    if c.watch.is_empty() { return Err("outside F8 window"); }
    if a.ring.is_none() && !a.ring_failed {
        a.ring = buffer(D3D12_HEAP_TYPE_DEFAULT, c.ring, D3D12_RESOURCE_STATE_COMMON).map(|buffer| Ring { buffer, cap: c.ring, head: 0 });
        a.ring_failed = a.ring.is_none();
        if a.ring_failed {
            tracing::warn!("pass recorder: no ring of {} MiB on the card; nothing is recorded into it", c.ring >> 20);
        }
    }
    let ring = a.ring.as_mut().ok_or("no ring")?;
    if len > ring.cap / 2 {
        return Err("larger than half the ring");
    }
    let mut pos = ring.head.next_multiple_of(ALIGN);
    if pos % ring.cap + len > ring.cap {
        pos = pos.next_multiple_of(ring.cap);
    }
    ring.head = pos + len;
    add(at::RING_BYTES, len);
    Ok((ring.buffer.clone(), pos % ring.cap, Dest::Ring { pos, len }))
}

fn drop_frame(a: &mut Alloc, record_frame: u64) {
    a.dropped_now = true;
    if !a.dropped.contains(&record_frame) {
        a.dropped.push(record_frame);
        add(at::TOGGLE_DROPPED, 1);
    }
    for ch in a.chunks.iter_mut().filter(|ch| ch.busy) {
        for e in ch.entries.iter_mut().filter(|e| e.record_frame == record_frame) {
            e.dropped = true;
        }
    }
}

// ----------------------------------------------------------------------------
// Recording, on the title's recording threads

/// A view a table of the bound pipeline names: the stage, root parameter,
/// entry and the title's record.
pub(crate) struct Named {
    pub(crate) stage: &'static str,
    pub(crate) slot: u8,
    pub(crate) entry: u32,
    pub(crate) view: View,
}

/// What [`after`] copies of an execution [`before`] took.
pub(crate) struct Token {
    pub(crate) sun: bool,
    replay: Vec<SunRange>,
    snapshot: bool,
    list: u64,
    id: u64,
    record_frame: u64,
    lighting: bool,
    outputs: Vec<(Arc<crate::resource::HostTexture>, String, usize)>,
}

// F8 only. Record physical GPU buffer contents in the same submission as
// the associated pass. No CPU pointer dereference or address reconstruction
// on replay. A rejected range is explicit, never padded or passed as valid.
struct SunRange {
    label: String,
    buffer: ID3D12Resource,
    offset: u64,
    bytes: u64,
}

#[path = "passrec_sun5.rs"]
mod sun5;

fn sun_pass(hash: &str) -> bool {
    matches!(hash, "0c028454b58543f0" | "65de113e23fa4fdd" | "ab5455fc6abb804f")
}

// The original DXIL reads two tables through user dwords 4 and 5. Their
// static accesses survive in the compact layout even if the current
// pipeline omitted some of them from plan.named (e.g. promoted constants).
pub(crate) fn replay_entries(hash: &str) -> &'static [(u8, u32)] {
    if hash == RAY_BUDGET && RIDGE_START.load(Relaxed) != u64::MAX {
        return &[(0, 129), (1, 0), (1, 8), (1, 9)];
    }
    if hash == RAY_BINS && RIDGE_START.load(Relaxed) != u64::MAX {
        return &[(1, 3), (1, 4), (1, 5)];
    }
    // Let record_views include promoted constants for the pixel receiver.
    if hash == "1cd9bc634417a981" && RIDGE_START.load(Relaxed) != u64::MAX {
        return &[(0, 27), (1, 3), (0, 178)];
    }
    let tracked = |id: &str| sun_pass(id) || matches!(id, "34fb51b8a0312e82" | "117143a278e9a631");
    if !tracked(hash) { return &[]; }
    type Slots = HashMap<&'static str, Vec<(u8, u32)>>;
    static ENTRIES: OnceLock<Slots> = OnceLock::new();
    ENTRIES.get_or_init(|| {
        let mut slots = Slots::new();
        let manifest = include_str!("../../../profiles/ridge/dispatch/manifest.csv");
        for line in manifest.lines() {
            let Some((id, words)) = line.split_once(',') else { continue };
            if !tracked(id) { continue; }
            let Some(fields) = words.split(',').nth(3) else { continue };
            for entry in fields.split(';') {
                let mut fields = entry.split(':');
                let slot = match fields.next() { Some("4") => 0, Some("5") => 1, _ => continue };
                if let Some(k) = fields.next().and_then(|s| s.parse::<u32>().ok()) {
                    slots.entry(id).or_default().push((slot, k));
                }
            }
        }
        slots
    }).get(hash).map_or(&[], Vec::as_slice)
}

fn sun_bounds(width: u64, offset: u64, bytes: u64) -> bool {
    bytes > 0 && bytes <= 8 << 20 && offset.checked_add(bytes).is_some_and(|end| end <= width)
}

fn sun_copy(list: &HostList, id: u64, frame: u64, role: &'static str, range: &SunRange) -> TexCopy {
    use windows::core::Interface;
    let len = range.bytes;
    let n = u32::try_from(len).unwrap_or(u32::MAX);
    let mut copy = TexCopy {
        role, place: range.label.clone(), resource: range.offset as usize,
        host: range.buffer.as_raw() as usize, format: 0, footprint: 0,
        size: [n,1,1], boxed: [0,0,n,1], pitch: n, rows: 1, state: 0,
        outcome: Outcome::Refused("invalid or oversized replay buffer"),
    };
    // SAFETY: held COM reference; validate both the bound range and physical buffer.
    let desc = unsafe { range.buffer.GetDesc() };
    if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER || !sun_bounds(desc.Width, range.offset, len) {
        return copy;
    }
    let got = with_alloc(|a| {
        frame_turn(a, frame);
        let local = range.label.starts_with("local pixel ");
        if local { local_room(a, config().ok_or("off")?, len)?; }
        let got = alloc(a, len, frame, copy.tail(id), Some(copy.header()))?;
        if local { a.local_bytes += len; }
        Ok(got)
    });
    match got {
        Ok((dest, at, handle)) => {
            // SAFETY: both ranges bounded above. Host keeps indirect and bound
            // resources live through list retirement. Same waits as card_constants.
            unsafe { list.list.CopyBufferRegion(&dest, at, &range.buffer, range.offset, len) };
            copy.outcome = Outcome::Copied(handle);
            add(at::COPIES, 1);
            add(at::COPY_BYTES, len);
        }
        Err(reason) => copy.outcome = Outcome::Refused(reason),
    }
    copy
}

fn sun_batch(list: &HostList, token: &Token, role: &'static str, ranges: &[SunRange]) -> Vec<TexCopy> {
    if ranges.is_empty() { return Vec::new(); }
    crate::barriers::wait(list, crate::barriers::Wait::Dump);
    let copies = ranges.iter().map(|r| sun_copy(list, token.id, token.record_frame, role, r)).collect();
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    copies
}

pub(crate) fn sun_arguments(list: &HostList, token: &Token, args: &ID3D12Resource, at: u64,
    stride: u64, max: u64, counter: Option<(&ID3D12Resource, u64)>) {
    let mut ranges = vec![SunRange { label: "sun args".into(), buffer: args.clone(),
        offset: at, bytes: stride.saturating_mul(max) }];
    if let Some((count, offset)) = counter {
        ranges.push(SunRange { label: "sun count".into(), buffer: count.clone(), offset, bytes: 4 });
    }
    let copies = sun_batch(list, token, "in", &ranges);
    let mut pending = lock(&PENDING);
    if let Some(e) = pending.as_mut().and_then(|p| p.get_mut(&token.list)).and_then(|v| v.iter_mut().rev().find(|e| e.id == token.id)) {
        e.copies.extend(copies);
    }
}

/// The texture a view shows: the title's resource and whether it is
/// unordered access.
fn texture_of(view: &View) -> Option<(usize, bool)> {
    let placed = crate::descriptor::host::placed_texture(view);
    let view = placed.as_ref().unwrap_or(view);
    let texture = |r: &usize| crate::resource::buffer_bytes(*r as This).is_none();
    match view {
        View::Shader(r, _) if texture(r) => Some((*r, false)),
        View::Unordered(r, _, _) if texture(r) => Some((*r, true)),
        _ => None,
    }
}

/// The host texture a use of title texture `resource` reaches: the colour
/// twin for unordered access to a depth texture.
fn host_texture(resource: usize, uav: bool) -> Option<Arc<crate::resource::HostTexture>> {
    const DEPTH_STENCIL: u32 = 0x2;
    let copy = crate::resource::host_copy_made(resource as This)?;
    if uav
        && copy.flags() & DEPTH_STENCIL != 0
        && let Some((_, Some(twin))) = crate::resource::host_side(resource as This)
    {
        return Some(twin.colour.clone());
    }
    Some(copy)
}

/// Before an execution of `p` on `list` (`what`: the command and its
/// counts as recorded), with the views its tables name (`views`), its
/// render targets and its depth target (and whether it writes it). Records
/// what it reads; [`after`] what it wrote.
pub(crate) fn before(
    list: &HostList,
    p: &HostPipeline,
    what: impl FnOnce() -> String,
    views: impl FnOnce() -> Vec<Named>,
    targets: &[usize],
    depth: Option<(usize, bool)>,
    details: impl FnOnce() -> (String, Vec<(u8, u64, u32)>),
) -> Option<Token> {
    let c = config()?;
    let ridge = c.watch.is_empty();
    let (entry, textures) = if ridge {
        if !TOGGLE.load(Relaxed)
            || (crate::queue::presented() + 1).wrapping_sub(RIDGE_START.load(Relaxed)) >= RIDGE_FRAMES
        {
            return None;
        }
        (0, true)
    } else {
        watched(p)?
    };
    add(at::WATCHED, 1);
    let record_frame = crate::queue::presented() + 1;
    let z_frame = ridge && geometry_frame(record_frame.wrapping_sub(RIDGE_START.load(Relaxed)));
    let trace_material = ridge && material_frame(record_frame.wrapping_sub(RIDGE_START.load(Relaxed)));
    let mut writers = Vec::new();
    if trace_material && !p.compute && !list.compute {
        writers.extend(targets.iter().copied().filter_map(material_writer));
    }
    let probe = if z_frame && !p.compute && !list.compute {
        depth.filter(|&(r, written)| r != 0 && written).and_then(|(r, _)| {
            let tex = crate::resource::host_copy_made(r as This)?;
            // SAFETY: held texture.
            geometry_depth(&unsafe { tex.texture.GetDesc() }).then_some((r, tex))
        })
    } else { None };
    // An equal-depth material draw can leave the DSV untouched. Track
    // normal/gloss and motion independently, even with a read-only DSV.
    let mut surfaces = Vec::new();
    if z_frame && !p.compute && !list.compute && targets.len() >= 5 {
        for (i, label) in [(1, "ridge-normal"), (4, "ridge-motion")] {
            let resource = targets[i];
            if resource == 0 { continue; }
            let Some(tex) = crate::resource::host_copy_made(resource as This) else { continue };
            // SAFETY: held texture. Only take single-sample, 32-bit MRTs.
            let d = unsafe { tex.texture.GetDesc() };
            if d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && d.DepthOrArraySize == 1
                && d.SampleDesc.Count == 1 && d.Width >= 960 && d.Height >= 540
                && d.Width * 10 >= u64::from(d.Height) * 14 && d.Width <= u64::from(d.Height) * 3
                && ((i == 1 && matches!(d.Format.0, 27..=29)) || (i == 4 && matches!(d.Format.0, 33 | 34)))
            {
                surfaces.push((tex, label.to_owned(), resource));
            }
        }
    }
    let geometry = probe.is_some() || !surfaces.is_empty();
    let scene = ridge && targets.first().is_some_and(|&target| {
        target != 0 && crate::resource::host_copy_made(target as This).is_some_and(|t| {
            // SAFETY: the host copy holds this texture alive.
            ridge_scene(&unsafe { t.texture.GetDesc() })
        })
    });
    let bent_probe = ridge && p.compute && p.stages.iter().any(|s| s.shader.hash == "117143a278e9a631");
    let gi_probe = bent_probe || ridge && p.compute && p.stages.iter().any(|s|
        matches!(s.shader.hash.as_str(), "2dc364df5d3278b8" | "940c2635dc1312f4"));
    let sun = ridge && p.compute && p.stages.iter().any(|s| sun_pass(&s.shader.hash));
    let receiver = ridge && scene && p.stages.iter().any(|s| s.shader.hash == "1cd9bc634417a981");
    let glass = scene && !geometry && !z_frame && writers.is_empty()
        && p.stages.iter().any(|s| s.shader.hash == "b37565055f2f7d3b")
        && GLASS_FRAME.get(record_frame.wrapping_sub(RIDGE_START.load(Relaxed)) as usize)
            .is_some_and(|used| !used.swap(true, Relaxed));
    let alpha = ridge && p.compute && p.stages.iter().any(|s| s.shader.hash == "34992f2b65a789a5");
    let gi = ridge && p.compute && p.stages.iter().any(|s| s.shader.hash == "34fb51b8a0312e82");
    let reflect = ridge && p.compute && p.stages.iter().any(|s|
        matches!(s.shader.hash.as_str(), "71883e40620a567a" | "63381c3250b287fa"));
    let ray = if ridge && p.compute && !z_frame {
        p.stages.iter().find_map(|s| ray_stage(&s.shader.hash))
    } else { None };
    let budget = ray.is_some() && p.stages.iter().any(|s| s.shader.hash == RAY_BUDGET);
    let bins = ray.is_some() && p.stages.iter().any(|s| s.shader.hash == RAY_BINS);
    // Per-draw HDR before/after for unrelated draws consumed nearly 2 GiB
    // over two windows. Keep the receiver's pair and actual mask writers.
    if scene && !receiver && !glass && !geometry && writers.is_empty() && !targets.iter().copied().any(mask_resource) {
        hdr_candidate(list, p, record_frame, targets[0], "rt0");
        return None;
    }
    let snapshot = sun && protected_frame(record_frame, RIDGE_START.load(Relaxed));
    let mask_only = ridge && ray.is_none() && !reflect && !sun && !gi_probe && !geometry && !scene && !p.stages.iter().any(|s| matches!(s.shader.hash.as_str(),
        "76cf21306691cd0c" | "191ecaed66eea3b1" | "65de113e23fa4fdd" |
        "17829ac71aab4e8d" | "e8c962358d862e3f" | "577248728544d74b" |
        "348e1e8c414c7eca" | "2da4beb386509b77" | "f0c91b4d2578f5bf" |
        "34992f2b65a789a5" | "34fb51b8a0312e82"));
    // Discover intermediate mask writers only during the bounded F8 window.
    // Never capture their unrelated descriptor tables or depth surfaces.
    if z_frame && !geometry && (mask_only || scene && !receiver) { return None; }
    if mask_only && !glass && !p.compute && writers.is_empty() && !targets.iter().copied().any(mask_resource) {
        return None;
    }
    let mut get_views = Some(views);
    let mask_views = if mask_only && p.compute {
        let mut named = get_views.take().unwrap()();
        let hdr = RIDGE_HDR.load(Relaxed);
        let colour = if ray_writer_frame(record_frame.wrapping_sub(RIDGE_START.load(Relaxed))) {
            RAY_COLOUR.load(Relaxed)
        } else { 0 };
        let mut candidate = None;
        named.retain(|n| {
            let Some((r, true)) = texture_of(&n.view) else { return false };
            if ray_writer_slot(n.slot, n.entry, r, colour)
                && !writers.iter().any(|w| w.2 == r)
                && let Some(tex) = host_texture(r, true)
                // SAFETY: tex retains the live resource for both copies.
                && ray_writer_shape(&unsafe { tex.texture.GetDesc() })
            {
                writers.push((tex, format!("{RAY_WRITER}t1+{} uav", n.entry), r));
            }
            if trace_material && !writers.iter().any(|w| w.2 == r)
                && let Some(writer) = material_writer(r)
            {
                writers.push(writer);
            }
            if hdr != 0 && r as u64 == hdr { candidate = Some(r); }
            mask_resource(r)
        });
        if let Some(r) = candidate { hdr_candidate(list, p, record_frame, r, "uav"); }
        if named.is_empty() && writers.is_empty() { return None; }
        named
    } else { Vec::new() };
    let inspect_views = if geometry || sun || gi || glass || ray.is_some() { true } else if ridge {
        ridge_full(record_frame, std::ptr::from_ref(p) as usize, targets.first().copied())
    } else {
        let mut firsts = lock(&FIRSTS);
        if firsts.len() < c.watch.len() {
            firsts.resize(c.watch.len(), (0, 0));
        }
        let f = &mut firsts[entry];
        // A thread still recording for the frame before counts into this one.
        if f.0 < record_frame {
            *f = (record_frame, 0);
        }
        f.1 += 1;
        f.1 <= c.first
    };
    // Keep repeated HDR draws small. Record the entire central arch in
    // the lighting inputs and outputs, including both sides of reprojection.
    let lighting = ridge && inspect_views && (!scene ||
        p.stages.iter().any(|s| s.shader.hash == "1cd9bc634417a981"));
    let full = scene || inspect_views || !writers.is_empty();
    let id = NEXT.fetch_add(1, Relaxed);
    let list_id = list.id();
    let program = p.stages.iter().map(|s| format!("{}:{}", s.shader.stage, s.shader.hash)).collect::<Vec<_>>().join(",");
    let toggle = TOGGLE.load(Relaxed);
    let mut exec = Exec {
        id,
        program,
        what: what(),
        list: list_id,
        pos: 0,
        record_frame,
        toggle,
        submission: 0,
        in_submission: 0,
        frame: 0,
        full,
        copies: Vec::new(),
        consts: Vec::new(),
    };
    let mut outputs = Vec::new();
    let mut replay = Vec::new();
    // Include repeated draws with the same pipeline. Do not fetch their
    // descriptor tables, constant buffers or unrelated render targets.
    if !writers.is_empty() {
        if writers.iter().any(|w| w.1.starts_with(RAY_WRITER)) {
            exec.what.push_str(" | ridge-ray-colour-v1");
        } else {
            exec.what.push_str(" | ridge-material-v1");
            save_programs(p);
        }
        for (tex, label, resource) in writers {
            exec.copies.push(texture(list, c, &tex, "in", label.clone(), resource, id, record_frame, true, false, false));
            outputs.push((tex, label, resource));
        }
    }
    if receiver {
        let r = targets[0];
        RIDGE_HDR.store(r as u64, Relaxed);
        exec.what.push_str(&format!(" | ridge-hdr-v1 receiver={r:#x} {}", p.state.replace(['\n','\r'], " ")));
    }
    if geometry {
        add(at::FULL, 1);
        let (state, roots) = details();
        exec.what.push_str(&format!(" | ridge-geometry {} samples={} sample-mask={:#x} {}",
            p.state, p.samples, p.sample_mask, state));
        exec.what = exec.what.replace(['\r', '\n'], " ");
        save_programs(p);
        let mut waited = false;
        let mut seen = Vec::new();
        for (slot, addr, size) in roots {
            if seen.len() < 4 && !seen.contains(&addr) {
                seen.push(addr);
                constants(list, c, &mut exec, format!("root {slot} cbv"), addr, size, &mut waited);
            }
        }
        for n in get_views.unwrap()() {
            if seen.len() >= 4 { break; }
            if let View::Constant(addr, size) = n.view && addr != 0 && size != 0 && !seen.contains(&addr) {
                seen.push(addr);
                let place = format!("{} t{}+{} cbv", n.stage, n.slot, n.entry);
                constants(list, c, &mut exec, place, addr, size, &mut waited);
            }
        }
        if waited { crate::barriers::wait(list, crate::barriers::Wait::CopyAfter); }
        if let Some((resource, tex)) = probe {
            surfaces.insert(0, (tex, PROBE.into(), resource));
        }
        for (tex, label, resource) in surfaces {
            exec.copies.push(texture(list, c, &tex, "in", label.clone(), resource, id, record_frame, true, false, false));
            outputs.push((tex, label, resource));
        }
    } else if scene || inspect_views {
        add(at::FULL, 1);
        let mut named = if mask_only && !glass { mask_views } else if inspect_views { get_views.unwrap()() } else { Vec::new() };
        if glass {
            named.retain(|n| n.stage == "pixel" && matches!((n.slot,n.entry), (1,4|7) | (0,154)));
            exec.what.push_str(&format!(" | ridge-glass-v2 target={:#x}", targets[0]));
            for n in &named {
                if n.slot == 0 && let Some((r,_)) = texture_of(&n.view) {
                    exec.what.push_str(&format!(" t0+154={r:#x}"));
                }
            }
        }
        if ridge && p.compute && let Some((entry, write)) = p.stages.iter().find_map(|s| hdr_view(&s.shader.hash))
            && let Some(n) = named.iter().find(|n| n.slot == 1 && n.entry == entry)
            && let Some((r, uav)) = texture_of(&n.view) && r != 0 && uav == write
        {
            if entry == 7 { RIDGE_HDR.store(r as u64, Relaxed); }
            exec.what.push_str(&format!(" | ridge-hdr-v1 t1+{entry} resource={r:#x} uav={uav}"));
        }
        if reflect {
            // Only the two reflection programs and their local table. Keep
            // the normal lighting crop, not the global scene texture table.
            named.retain(|n| n.slot == 1 && n.entry <= 19);
            if p.stages.iter().any(|s| s.shader.hash == "63381c3250b287fa")
                && let Some(n) = named.iter().find(|n| n.entry == 8)
                && let Some((r, false)) = texture_of(&n.view)
            {
                RAY_COLOUR.store(r as u64, Relaxed);
            }
            exec.what.push_str(" | ridge-specular-v1");
        }
        if let Some((lo, hi)) = ray {
            exec.what.push_str(" | ridge-ray-v1");
            save_programs(p);
            named.retain(|n| n.slot == 1 && (lo..=hi).contains(&n.entry)
                || budget && ray_budget_range(n.slot, n.entry).is_some());
        }
        if gi || receiver {
            for n in &named {
                if ((gi && n.slot == 1 && n.entry == 19)
                    || (receiver && n.stage == "pixel" && n.slot == 0 && n.entry == 57))
                    && let Some((r, _)) = texture_of(&n.view)
                {
                    remember_specular(r);
                }
            }
        }
        if bent_probe {
            named.retain(|n| bent_probe_view(n.slot, n.entry));
            prioritize_depth(&mut named, false, true);
        } else if gi_probe {
            named.retain(|n| gi_probe_view(n.slot, n.entry));
        }
        // The beam lighting mask is RGBA8. Follow only the resource actually
        // sampled by the lighting PS, not every full-resolution colour buffer.
        if ridge && scene && p.stages.iter().any(|s| s.shader.hash == "1cd9bc634417a981") {
            for n in &named {
                if n.stage == "pixel" && n.slot == 0 && matches!(n.entry, 73 | 101 | 125)
                    && let Some((r, false)) = texture_of(&n.view) && r != 0
                {
                    match n.entry {
                        73 => RIDGE_G73.store(r as u64, Relaxed),
                        125 => RIDGE_G125.store(r as u64, Relaxed),
                        _ => RIDGE_LIGHT_MASK.store(r as u64, Relaxed),
                    }
                }
            }
        }
        let mut waited = false;
        let mut seen: Vec<(u64, u32)> = Vec::new();
        if sun || gi || bent_probe || budget || bins || (receiver || glass || alpha) && inspect_views {
            let (state, roots) = details();
            let tag = if bins { "ridge-ray-bins-v1" } else if budget { "ridge-ray-budget-v1" } else if bent_probe { "ridge-bent-v1" } else if gi { "ridge-gi-v1" } else if glass || alpha { "ridge-grid-v2" } else { "ridge-shadow-v1" };
            exec.what.push_str(&format!(" | {tag} full={} {}", u8::from(snapshot), state.replace(['\n','\r'], " ")));
            if sun || gi || budget {
                save_programs(p);
                for (slot, address, size) in roots {
                    constants(list, c, &mut exec, format!("root {slot} cbv"), address, size, &mut waited);
                }
            }
            // Phase is a per-frame input. A single full snapshot cannot
            // establish the sampling sequence when the camera is moving.
            let phase_pass = sun && p.stages.iter().any(|s| s.shader.hash == "65de113e23fa4fdd");
            for n in &named {
                if bins {
                    // Describe the reserved bin range. Never copy the full compacted list.
                    exec.what.push_str(&format!(" | t{}+{} {:?}", n.slot, n.entry, n.view));
                    continue;
                }
                let phase_input = phase_pass && n.slot == 0 && n.entry == 10;
                if phase_pass && n.stage == "compute" && n.slot == 0 && n.entry == 68
                    && let View::Constant(address, size) = n.view
                {
                    sun5::capture(list, &mut exec, address, size, &mut waited);
                }
                let tile = n.slot == 0 && ((sun && n.entry == 60) || (receiver && n.stage == "pixel" && n.entry == 4));
                let local = if budget {
                    ray_budget_range(n.slot, n.entry)
                } else if glass && n.slot == 1 {
                    match n.entry { 4 => Some(84), 7 => Some(104), _ => None }
                } else if alpha && n.stage == "compute" {
                    match (n.slot, n.entry) {
                        (0, 129) => Some(544),
                        // Alpha reconstructs rays from bytes 16..52 and
                        // scales surface motion from 76..84 in this SRV.
                        (1, 1) => Some(84),
                        _ => None,
                    }
                } else if receiver && n.stage == "pixel" {
                    local_raw_limit(n.slot, n.entry)
                } else { None };
                // Phase at t1+9 changes every frame. Its lookup table at
                // t0+48 is large, so only request it on the protected frame.
                let gi_input = gi && gi_replay_input(n.slot, n.entry)
                    || bent_probe && ((n.slot, n.entry) == (1, 9)
                        || (n.slot, n.entry) == (0, 48) && protected_frame(record_frame, RIDGE_START.load(Relaxed)));
                if !sun && !tile && !gi && !bent_probe && local.is_none() { continue; }
                exec.what.push_str(&format!(" | {} t{}+{} {:?}", n.stage, n.slot, n.entry, n.view));
                if matches!(n.view, View::Placed(false, ..)) && crate::texevents::takes(&n.view) {
                    exec.what.push_str(" [event texture unavailable]");
                    continue;
                }
                if !tile && !snapshot && !gi_input && !phase_input && local.is_none() { continue; }
                if !n.view.is_buffer() { continue; }
                let held = match n.view {
                    View::Constant(address, size) if local.is_some() => {
                        let len = u64::from(size).min(local.unwrap_or(0));
                        crate::heapfeed::holding(address, len)
                            .map(crate::shadow::Found::Shared)
                            .or_else(|| if budget && len != 0 {
                                crate::shadow::try_found(address, len).ok().flatten()
                            } else { None })
                            .map(|s| (s, address, len))
                    }
                    View::Constant(..) => continue,
                    View::Unordered(..) | View::Placed(true, ..) if local.is_some() && !budget => continue,
                    _ => crate::descriptor::host::buffer_copy(&n.view),
                };
                let Some((s,address,available)) = held else {
                    exec.what.push_str(" [no GPU range]");
                    continue;
                };
                let bytes = available.min(local.unwrap_or(u64::MAX));
                if bytes == 0 || s.offset_in(address).is_none() || s.left(address) < bytes {
                    exec.what.push_str(" [range outside copy]");
                    continue;
                }
                // SAFETY: held buffer. The shadow can be a slice of a larger allocation.
                let base = unsafe { s.buffer.GetGPUVirtualAddress() };
                let Some(offset) = s.gpu(address).checked_sub(base) else { continue };
                let prefix = if local.is_some() { "local" } else { "sun" };
                let range = SunRange { label: format!("{prefix} {} t{}+{}", n.stage, n.slot, n.entry),
                    buffer: s.buffer.clone(), offset, bytes };
                if budget { list.keep(&range.buffer); }
                if !waited {
                    crate::barriers::wait(list, crate::barriers::Wait::Dump);
                    waited = true;
                }
                exec.copies.push(sun_copy(list, id, record_frame, "in", &range));
                if (sun || budget && (n.slot, n.entry) == (1, 8))
                    && matches!(n.view, View::Unordered(..) | View::Placed(true, ..)) { replay.push(range); }
            }
            if sun && !snapshot {
                named.retain(|n| matches!(n.view, View::Constant(..)) || n.slot == 0 &&
                    (matches!(n.entry, 62 | 63) || phase_pass && matches!(n.entry, 53 | 55)));
            }
        }
        let trace_constants = !ridge || sun || bent_probe || reflect || p.stages.iter().any(|s|
            matches!(s.shader.hash.as_str(), "34992f2b65a789a5" | "34fb51b8a0312e82"));
        for n in named.iter().filter(|_| trace_constants) {
            if let View::Constant(address, size) = n.view
                && !seen.contains(&(address, size))
            {
                seen.push((address, size));
                let place = format!("{} t{}+{} cbv", n.stage, n.slot, n.entry);
                constants(list, c, &mut exec, place, address, size, &mut waited);
            }
        }
        if waited {
            // The copies' reads done before the execution may write the bytes.
            crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
        }
        if textures && !glass {
            let alpha = ridge && lighting && p.stages.iter().any(|s| s.shader.hash == "34992f2b65a789a5");
            if alpha {
                for n in &named {
                    if n.slot == 1 && matches!(n.entry, 2 | 6)
                        && let Some((r, false)) = texture_of(&n.view)
                    {
                        let slot = if n.entry == 2 { &ALPHA_DISTANCE } else { &ALPHA_MASK };
                        slot.store(r as u64, Relaxed);
                    }
                }
            }
            // Name these SRVs before alias deduplication. No other shader
            // can opt into the non-screen and 3D exceptions below.
            if receiver { named.sort_by_key(|n| !local_texture(n)); }
            if receiver || alpha { prioritize_depth(&mut named, receiver, alpha); }
            let mut inputs: Vec<(Arc<crate::resource::HostTexture>, String, usize)> = Vec::new();
            let named_twice = |list: &[(Arc<crate::resource::HostTexture>, String, usize)], tex: &Arc<crate::resource::HostTexture>| {
                list.iter().any(|t| Arc::ptr_eq(&t.0, tex))
            };
            for n in &named {
                let Some((resource, uav)) = texture_of(&n.view) else { continue };
                let Some(tex) = host_texture(resource, uav) else { continue };
                let prefix = if receiver && !uav && local_texture(n) { "local " } else { "" };
                let place = format!("{prefix}{} t{}+{} {}", n.stage, n.slot, n.entry, if uav { "uav" } else { "srv" });
                // t0+25 (X32_G8) and t0+37 (R32_X8) can share a DSV.
                // They name different planes. Never label depth as stencil.
                if (snapshot || gi) && matches!(&n.view, View::Shader(_, Some(desc)) if matches!(desc[0], 22 | 47)) {
                    exec.copies.push(texture_plane(list, c, &tex, "in", place, resource, id,
                        record_frame, lighting, false, true, true));
                    continue;
                }
                if !named_twice(&inputs, &tex) {
                    inputs.push((tex.clone(), place.clone(), resource));
                }
                if uav && !named_twice(&outputs, &tex) {
                    outputs.push((tex, place, resource));
                }
            }
            for (i, &t) in targets.iter().enumerate().filter(|(_, t)| **t != 0) {
                if mask_only && !mask_resource(t) { continue; }
                if let Some(tex) = crate::resource::host_copy_made(t as This) {
                    if mask_only || (scene && i == 0) {
                        let label = format!("target {i}");
                        exec.copies.push(texture(list, c, &tex, "in", label, t, id, record_frame, lighting, false, false));
                    }
                    outputs.push((tex, format!("target {i}"), t));
                }
            }
            if let Some((d, written)) = depth.filter(|d| !mask_only && d.0 != 0)
                && let Some(tex) = crate::resource::host_copy_made(d as This)
            {
                if written {
                    outputs.push((tex, "depth".to_owned(), d));
                } else {
                    inputs.push((tex, "depth (tested)".to_owned(), d));
                }
            }
            // Resolve reads hit vectors in ray coordinates, even when the
            // backing texture is allocated at full screen resolution.
            let ray_extent = if reflect && p.stages.iter().any(|s| s.shader.hash == "71883e40620a567a") {
                inputs.iter().find(|t| t.1 == "compute t1+6 srv").map(|t| {
                    // SAFETY: the inputs retain live textures.
                    let d = unsafe { t.0.texture.GetDesc() };
                    (d.Width, d.Height)
                })
            } else { None };
            for (tex, place, resource) in inputs {
                if place == "compute t1+2 srv" && ray_extent.is_some() {
                    exec.copies.push(texture_source(list, c, &tex.texture, Some(&tex), "in",
                        place, resource, id, record_frame, lighting, alpha, snapshot, false, ray_extent));
                    continue;
                }
                let gi_whole = gi && matches!(place.as_str(), "compute t0+80 srv" | "compute t0+58 srv" | "compute t1+8 srv");
                let copy = texture(list, c, &tex, "in", place, resource, id, record_frame, lighting, alpha, snapshot || gi_whole);
                exec.copies.push(copy);
            }
        }
    } else {
        add(at::COUNTED, 1);
    }
    let mut pending = lock(&PENDING);
    let execs = pending.get_or_insert_with(HashMap::new).entry(list_id).or_default();
    exec.pos = execs.len() as u32;
    execs.push(exec);
    drop(pending);
    Some(Token { list: list_id, id, record_frame, outputs, lighting, sun: sun || budget || bins, replay, snapshot })
}

/// The title's clear of `resource` on `list` (`what`: its value and
/// rectangles), a line among the list's recorded executions with no copy
/// and no constants. A texture a watched execution reads may have been
/// written by none of them: a clear between two of them is the write the
/// copies cannot show, and its line places it.
pub(crate) fn clear(list: &HostList, resource: usize, what: impl FnOnce() -> String) {
    if !on() {
        return;
    }
    let list_id = list.id();
    let mut exec = Exec {
        id: NEXT.fetch_add(1, Relaxed),
        program: format!("clear:{resource:#x}"),
        what: what(),
        list: list_id,
        pos: 0,
        record_frame: crate::queue::presented() + 1,
        toggle: TOGGLE.load(Relaxed),
        submission: 0,
        in_submission: 0,
        frame: 0,
        full: true,
        copies: Vec::new(),
        consts: Vec::new(),
    };
    let mut pending = lock(&PENDING);
    let execs = pending.get_or_insert_with(HashMap::new).entry(list_id).or_default();
    exec.pos = execs.len() as u32;
    execs.push(exec);
}

/// After the execution [`before`] gave `token` for: copies of what it wrote.
pub(crate) fn after(list: &HostList, token: Option<Token>) {
    let Some(token) = token else { return };
    let Some(c) = config() else { return };
    if token.outputs.is_empty() && token.replay.is_empty() {
        return;
    }
    let mut copies: Vec<TexCopy> = token
        .outputs
        .iter()
        .map(|(tex, place, resource)| texture(list, c, tex, "out", place.clone(), *resource, token.id, token.record_frame, token.lighting, false, token.snapshot))
        .collect();
    copies.extend(sun_batch(list, &token, "out", &token.replay));
    let mut pending = lock(&PENDING);
    if let Some(e) = pending.as_mut().and_then(|p| p.get_mut(&token.list)).and_then(|v| v.iter_mut().rev().find(|e| e.id == token.id)) {
        e.copies.extend(copies);
    }
}

fn file_word(place: &str) -> String {
    place.chars().map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '-' }).collect()
}

/// Block-compressed formats (4x4 texel blocks).
fn compressed(format: u32) -> bool {
    matches!(format, 70..=84 | 94..=99)
}

/// The box of a texture `w` x `h` the crop takes: x, y, w, h.
fn crop_box(c: &Config, w: u32, h: u32, block: bool, depth_stencil: bool) -> [u32; 4] {
    let Some(f) = c.crop else { return [0, 0, w, h] };
    if depth_stencil || w < CROP_MIN || h < CROP_MIN {
        return [0, 0, w, h];
    }
    let mut x = ((f[0] * w as f32) as u32).min(w - 1);
    let mut y = ((f[1] * h as f32) as u32).min(h - 1);
    let mut bw = ((f[2] * w as f32).ceil() as u32).clamp(1, w - x);
    let mut bh = ((f[3] * h as f32).ceil() as u32).clamp(1, h - y);
    if block {
        x &= !3;
        y &= !3;
        bw = bw.next_multiple_of(4).min(w - x);
        bh = bh.next_multiple_of(4).min(h - y);
    }
    [x, y, bw, bh]
}

fn lighting_crop(w: u32, h: u32) -> [u32; 4] {
    // 20% by 20%, normalized across full, half and display resolutions.
    let (x, y) = (w * 2 / 5, h * 2 / 5);
    [x, y, w - 2 * x, h - 2 * y]
}

/// Records a copy of subresource 0 of `tex` (in the layout the list's last
/// use of it needs, `crate::barriers::read_first`) on `list`, into the
/// ring or the pool.
#[allow(clippy::too_many_arguments)]
fn texture(
    list: &HostList,
    c: &Config,
    tex: &Arc<crate::resource::HostTexture>,
    role: &'static str,
    place: String,
    resource: usize,
    exec: u64,
    record_frame: u64,
    lighting: bool,
    alpha: bool,
    snapshot: bool,
) -> TexCopy {
    texture_plane(list, c, tex, role, place, resource, exec, record_frame, lighting, alpha, snapshot, false)
}

fn texture_plane(
    list: &HostList, c: &Config, tex: &Arc<crate::resource::HostTexture>, role: &'static str,
    place: String, resource: usize, exec: u64, record_frame: u64, lighting: bool,
    alpha: bool, snapshot: bool, stencil: bool,
) -> TexCopy {
    texture_source(list, c, &tex.texture, Some(tex), role, place, resource, exec, record_frame, lighting, alpha, snapshot, stencil, None)
}

// Only the RR conversion's private reactive mask is not a title texture.
fn texture_source(
    list: &HostList, c: &Config, source: &ID3D12Resource, title: Option<&Arc<crate::resource::HostTexture>>,
    role: &'static str, place: String, resource: usize, exec: u64, record_frame: u64,
    lighting: bool, alpha: bool, snapshot: bool, stencil: bool, ray_extent: Option<(u64,u32)>,
) -> TexCopy {
    let host = title.map_or(resource, |tex| Arc::as_ptr(tex) as usize);
    // SAFETY: a live texture.
    let d = unsafe { source.GetDesc() };
    let three = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let depth = if three { u32::from(d.DepthOrArraySize) } else { 1 };
    let mut copy = TexCopy {
        role,
        place,
        resource,
        host,
        format: d.Format.0 as u32,
        footprint: 0,
        size: [d.Width as u32, d.Height, u32::from(d.DepthOrArraySize)],
        boxed: [0, 0, d.Width as u32, d.Height],
        pitch: 0,
        rows: 0,
        state: 0,
        outcome: Outcome::Refused("not copied"),
    };
    let refuse = |mut copy: TexCopy, why: &'static str, counter: usize| {
        add(counter, 1);
        copy.outcome = Outcome::Refused(why);
        copy
    };
    if d.SampleDesc.Count > 1 || d.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        return refuse(copy, "multisampled or a buffer", at::KIND);
    }
    let subresource = if stencil {
        let Some(index) = stencil_subresource(&d) else {
            return refuse(copy, "unsupported stencil plane", at::KIND);
        };
        index
    } else { 0 };
    // Alpha resolve needs its tile map and exposure texel in full. Only its
    // own depth SRV is allowed to bypass the normal F8 depth exclusion.
    let auxiliary = alpha && d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && d.DepthOrArraySize == 1 && !compressed(copy.format)
        && matches!(copy.place.as_str(), "compute t0+86 srv" | "compute t1+3 srv")
        && d.Width <= 128 && d.Height <= 128;
    let alpha_depth = alpha && copy.place == "compute t0+94 srv"
        && d.DepthOrArraySize == 1 && d.Width * u64::from(d.Height) <= 2560 * 1440;
    let local = if c.watch.is_empty() && lighting && role == "in" && copy.place.starts_with("local pixel ") {
        let Some(area) = local_box(&copy.place, &d) else {
            return refuse(copy, "unsupported local shadow view", at::KIND);
        };
        if !three && !local_atlas_frame(record_frame, RIDGE_START.load(Relaxed)) {
            return refuse(copy, "outside local atlas window", at::KIND);
        }
        Some(area)
    } else { None };
    if snapshot && (three || d.DepthOrArraySize != 1 || d.Width > 8192 || d.Height > 8192) {
        return refuse(copy, "unsupported shadow extent", at::KIND);
    }
    if c.watch.is_empty() && !snapshot && !auxiliary && local.is_none() && (three || compressed(copy.format) || d.Width < 128 || d.Height < 72
        || d.Width > 4096 || d.Height > 2304 || d.Width * 10 < u64::from(d.Height) * 12
        || d.Width > u64::from(d.Height) * 3)
    {
        return refuse(copy, "not a screen-sized surface", at::KIND);
    }
    let ngx = copy.place.starts_with("ngx-") && c.watch.is_empty();
    let state = match title {
        Some(tex) => match list.last_use(tex) {
            Some(s) if (!ngx && local.is_none()) || s == if role == "out" { 8 } else { crate::host::TEXTURE_READ } => s,
            _ => return refuse(copy, "no matching list state", at::STATE),
        },
        None if ngx && matches!(copy.place.as_str(), "ngx-reactive-rr" | "ngx-specmotion-rr") => 0xc0,
        None => return refuse(copy, "unknown private state", at::STATE),
    };
    copy.state = state;
    if let Some(tex) = title && c.watch.is_empty()
        && (copy.place == PROBE || (copy.place == "ngx-depth" && !list.compute && geometry_depth(&d)))
    {
        return depth_probe(list, tex, copy, exec, record_frame);
    }
    let toggle = TOGGLE.load(Relaxed);
    // Copied once a frame as an input, once a session as an asset texture
    // (one the host neither renders to nor writes) in the toggle.
    let asset = toggle && !c.watch.is_empty() && title.is_some_and(|tex| tex.title_written());
    {
        let earlier = with_alloc(|a| {
            frame_turn(a, record_frame);
            if asset && let Some(s) = a.assets.get(&(resource, host)) {
                return Some((s.clone(), true));
            }
            if role == "in" && !lighting && !(c.watch.is_empty() && copy.place == "target 0") && let Some(s) = a.inputs.get(&host) {
                return Some((s.clone(), false));
            }
            None
        });
        if let Some(((e, p), was_asset)) = earlier {
            add(if was_asset { at::ASSET } else { at::SAME }, 1);
            copy.outcome = Outcome::Same(e, p);
            return copy;
        }
    }
    const DEPTH_STENCIL: u32 = 0x2;
    let depth_stencil = d.Flags.0 as u32 & DEPTH_STENCIL != 0;
    // A depth texture is copied whole (the crop cannot take a box of one):
    // tens of megabytes a copy, left out with `LARP_RECORD_DEPTH=0`.
    let receiver_depth = lighting && c.watch.is_empty() && copy.place == "pixel t0+110 srv"
        && d.DepthOrArraySize == 1 && d.Width * u64::from(d.Height) <= 2560 * 1440;
    let ngx_depth = ngx && copy.place == "ngx-depth" && geometry_depth(&d)
        && d.Width * u64::from(d.Height) <= 1536 * 1024
        && (7..=11).contains(&record_frame.wrapping_sub(RIDGE_START.load(Relaxed)));
    if depth_stencil && !c.depth && !alpha_depth && !snapshot && !receiver_depth && !ngx_depth {
        return refuse(copy, "depth textures are left out", at::KIND);
    }
    let material = c.watch.is_empty() && matches!(copy.place.as_str(), "ridge-normal" | "ridge-motion");
    let writer = c.watch.is_empty() && matches!(copy.place.as_str(), G73 | G125);
    let ray_writer = c.watch.is_empty() && copy.place.starts_with(RAY_WRITER);
    copy.boxed = if let Some(area) = local {
        area
    } else if ray_writer {
        // One 256-byte pitch per row. Compare only the central screen band.
        ray_band(d.Width as u32, d.Height)
    } else if writer {
        material_band(d.Width as u32, d.Height)
    } else if material {
        depth_band(d.Width as u32, d.Height)
    } else if auxiliary || snapshot {
        [0, 0, d.Width as u32, d.Height]
    } else if lighting && !depth_stencil && let Some((w,h)) = ray_extent
        && w * 2 == d.Width && h * 2 == d.Height {
        lighting_crop(w as u32, h)
    } else if lighting && !depth_stencil {
        lighting_crop(d.Width as u32, d.Height)
    } else {
        crop_box(c, d.Width as u32, d.Height, compressed(copy.format), depth_stencil)
    };
    let whole = copy.boxed == [0, 0, d.Width as u32, d.Height];
    let Some(host_device) = crate::host::host() else {
        return refuse(copy, "no host", at::KIND);
    };
    let shape = D3D12_RESOURCE_DESC {
        Width: u64::from(copy.boxed[2]),
        Height: copy.boxed[3],
        DepthOrArraySize: if three { d.DepthOrArraySize } else { 1 },
        MipLevels: 1,
        Alignment: 0,
        ..d
    };
    let mut fp = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0u32;
    let mut row_bytes = 0u64;
    let mut total = 0u64;
    // SAFETY: outputs for one subresource of a description.
    unsafe {
        host_device.device.GetCopyableFootprints(&shape, u32::from(stencil), 1, 0, Some(&mut fp), Some(&mut rows), Some(&mut row_bytes), Some(&mut total))
    };
    if total == 0 || total == u64::MAX || rows == 0 {
        return refuse(copy, "no footprint", at::KIND);
    }
    copy.footprint = fp.Footprint.Format.0 as u32;
    copy.pitch = fp.Footprint.RowPitch;
    copy.rows = rows * depth;
    let len = u64::from(copy.pitch) * u64::from(copy.rows);
    let tail = copy.tail(exec);
    let header = copy.header();
    let got = with_alloc(|a| {
        frame_turn(a, record_frame);
        // Separate ceiling: at most 48 MiB per recording frame. Optional
        // probes must not consume the receiver's regular copy quota.
        if local.is_some() {
            local_room(a, c, len).map_err(|why| (why, at::ROOM))?;
        } else if ngx {
            ngx::room(a, len).map_err(|why| (why, at::ROOM))?;
        } else if ray_writer {
            if a.ray_copies >= 512 || len > 24 * 1024 {
                return Err(("ray writer limit", at::CAP));
            }
            if a.current.is_none_or(|i| a.chunks[i].used.next_multiple_of(ALIGN) + len > c.chunk)
                && a.chunks.iter().filter(|ch| !ch.busy).take(4).count() < 4
            {
                return Err(("ray pool reserve", at::ROOM));
            }
        } else if writer {
            if a.material_copies >= 8192 || len > 6144 {
                return Err(("material copy limit", at::CAP));
            }
            if a.current.is_none_or(|i| a.chunks[i].used.next_multiple_of(ALIGN) + len > c.chunk)
                && a.chunks.iter().filter(|ch| !ch.busy).take(4).count() < 4
            {
                return Err(("material pool reserve", at::ROOM));
            }
        } else if a.copies >= if material { 7000 } else { c.copies } {
            return Err(("the frame's copies were at the cap", at::CAP));
        }
        let got = alloc(a, len, record_frame, tail, Some(header)).map_err(|why| {
            let counter = match why {
                "the ring was being saved" => at::FROZEN,
                "the frame's copies were dropped" | "the writer was behind" | "the pool was empty" => at::DROPPED,
                _ => at::ROOM,
            };
            (why, counter)
        })?;
        if local.is_some() { a.local_bytes += len; }
        else if ngx { a.ngx_bytes += len; } else if ray_writer { a.ray_copies += 1; }
        else if writer { a.material_copies += 1; } else { a.copies += 1; }
        // An input is copied again after a watched execution wrote it.
        if role == "in" && !lighting {
            a.inputs.insert(host, (exec, copy.place.clone()));
        } else {
            a.inputs.remove(&host);
        }
        if asset {
            a.assets.insert((resource, host), (exec, copy.place.clone()));
        }
        Ok(got)
    });
    let (into, offset, dest) = match got {
        Ok(got) => got,
        Err((why, counter)) => return refuse(copy, why, counter),
    };
    fp.Offset = offset;
    let boxed = D3D12_BOX {
        left: copy.boxed[0],
        top: copy.boxed[1],
        front: 0,
        right: copy.boxed[0] + copy.boxed[2],
        bottom: copy.boxed[1] + copy.boxed[3],
        back: depth,
    };
    let l = &list.list;
    // Where the title's use that is recorded has it in a layout a copy
    // does not read, there and back around the copy.
    let moved = if title.is_none() {
        // rr::convert::record returns its own mask to SHADER_RESOURCE.
        // Unlike a title SRV it is not widened to GENERIC_READ.
        let layout = crate::barriers::srv_to_uav_around(source)[0].layout[0];
        Some(crate::barriers::around(source, crate::barriers::WHOLE, layout, crate::barriers::ACCESS_COPY_SOURCE))
    } else {
        crate::barriers::read_first(source, state, depth_stencil)
    };
    // SAFETY: an open list; live resources; the destination range is the
    // copy's own (`alloc`), the box inside the subresource.
    unsafe {
        if let Some([read, _]) = &moved {
            crate::barriers::record_textures(l, std::slice::from_ref(read));
        }
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&into),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: fp },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(source),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
        };
        let source_box = if whole { None } else { Some(&boxed as *const D3D12_BOX) };
        l.CopyTextureRegion(&to, 0, 0, 0, &from, source_box);
        if let Some([_, back]) = &moved {
            crate::barriers::record_textures(l, std::slice::from_ref(back));
        }
    }
    add(at::COPIES, 1);
    add(at::COPY_BYTES, len);
    copy.outcome = Outcome::Copied(dest);
    copy
}

/// A table's constant view of `size` bytes at `address`: the title's bytes
/// now, and the card's as the execution reads them if the view is in the
/// fed heap (a copy on the list, behind a wait for everything before it).
fn constants(list: &HostList, c: &Config, exec: &mut Exec, place: String, address: u64, size: u32, waited: &mut bool) {
    let fits = with_alloc(|a| {
        frame_turn(a, exec.record_frame);
        let cap = if c.watch.is_empty() && exec.what.contains(" | ridge-geometry ") { 6000 } else { c.consts };
        if a.consts >= cap {
            return false;
        }
        a.consts += 1;
        true
    });
    if !fits {
        add(at::CONSTS_CAP, 1);
        return;
    }
    add(at::CONSTS, 1);
    let kept = size.min(CONST_MAX);
    add(at::CONSTS_CUT, u64::from(kept < size));
    let mut bind = vec![0u8; kept as usize];
    if !crate::host::read_title(address as *const u8, &mut bind) {
        bind.clear();
    }
    let k = exec.consts.len();
    let card = card_constants(list, exec, k, address, kept, waited);
    match &card {
        Ok(_) => add(at::CARD, 1),
        Err(_) => add(at::CARD_NONE, 1),
    }
    exec.consts.push(ConstRange { place, address, size: kept, view: size, bind, submit: None, card });
}

fn card_constants(list: &HostList, exec: &Exec, k: usize, address: u64, len: u32, waited: &mut bool) -> Result<Dest, &'static str> {
    if len == 0 {
        return Err("no bytes");
    }
    let shadow = crate::heapfeed::holding(address, u64::from(len)).ok_or("not in the fed heap")?;
    let offset = shadow.offset_in(address).ok_or("not in the fed heap's card buffer")?;
    if shadow.left(address) < u64::from(len) {
        return Err("past the fed heap's card buffer");
    }
    let tail = format!("e{}-c{k}-card.bin", exec.id);
    let (into, at, dest) = with_alloc(|a| alloc(a, u64::from(len), exec.record_frame, tail, None))?;
    if !*waited {
        // Whatever wrote the bytes before, done before the copy reads them.
        crate::barriers::wait(list, crate::barriers::Wait::Dump);
        *waited = true;
    }
    // SAFETY: an open list; both buffers are live and the ranges inside
    // them (checked above; the destination is the copy's own).
    unsafe { list.list.CopyBufferRegion(&into, at, &shadow.buffer, offset, u64::from(len)) };
    Ok(dest)
}

// ----------------------------------------------------------------------------
// The submit thread

/// The submission whose lists are being prepared, and how many so far.
static IN_SUBMISSION: Mutex<(u64, u32)> = Mutex::new((0, 0));

/// At the submission of `list` (its steps, `crate::host`): its watched
/// executions get their submission and frame, their constants' bytes now.
pub(crate) fn submitted(list: &HostList) {
    if !available() {
        return;
    }
    let ordinal = crate::host::started();
    let in_submission = {
        let mut s = lock(&IN_SUBMISSION);
        if s.0 != ordinal {
            *s = (ordinal, 0);
        }
        s.1 += 1;
        s.1 - 1
    };
    let Some(mut execs) = lock(&PENDING).as_mut().and_then(|p| p.remove(&list.id())) else {
        return;
    };
    let frame = crate::queue::presented() + 1;
    let folder = session_folder();
    for e in &mut execs {
        e.submission = ordinal;
        e.in_submission = in_submission;
        e.frame = frame;
        for k in &mut e.consts {
            let mut now = vec![0u8; k.size as usize];
            k.submit = crate::host::read_title(k.address as *const u8, &mut now).then_some(now);
        }
        // A toggle's execution after its session ended goes with the ring's.
        e.toggle &= folder.is_some();
    }
    if let Some(folder) = &folder {
        with_alloc(|a| {
            let mut set = |dest: &Dest| {
                if let Dest::Pool { chunk, offset, .. } = *dest
                    && let Some(entry) = a.chunks.get_mut(chunk).and_then(|ch| ch.entries.iter_mut().find(|e| e.offset == offset))
                {
                    entry.ordinal = Some(ordinal);
                    entry.path = Some(folder.join(format!("f{frame}-{}", entry.tail)));
                }
            };
            for e in &execs {
                for t in &e.copies {
                    if let Outcome::Copied(d) = &t.outcome {
                        set(d);
                    }
                }
                for k in &e.consts {
                    if let Ok(d) = &k.card {
                        set(d);
                    }
                }
            }
        });
    }
    let keep = RING_FRAMES;
    let mut frames = lock(&FRAMES);
    for e in execs {
        let into = if e.toggle { &mut frames.toggle } else { &mut frames.ring };
        let f = frame_in(into, frame);
        if e.full {
            f.execs.push(e);
        } else {
            match f.counted.iter_mut().find(|c| c.0 == e.program) {
                Some(c) => {
                    c.1 += 1;
                    c.3 = ordinal;
                }
                None => f.counted.push((e.program, 1, ordinal, ordinal)),
            }
        }
    }
    while frames.ring.len() > keep + 1 {
        frames.ring.pop_front();
    }
}

/// The title's frame heaps flipped (`crate::heapfeed::flipped`).
pub(crate) fn flip() {
    if !on() {
        return;
    }
    let ordinal = crate::host::started();
    let frame = crate::queue::presented() + 1;
    let mut frames = lock(&FRAMES);
    let into = if TOGGLE.load(Relaxed) { &mut frames.toggle } else { &mut frames.ring };
    frame_in(into, frame).flips.push(ordinal);
}

/// The submission ordinal at the title's present, before the host's.
static PRESENT_AT: AtomicU64 = AtomicU64::new(0);

/// At the title's present, before anything of it is sent.
pub(crate) fn present_begins() {
    if on() {
        PRESENT_AT.store(crate::host::started(), Relaxed);
    }
}

// ----------------------------------------------------------------------------
// Keys and triggers

/// F8 (the toggle) pressed, for the next present.
static TOGGLE_ASKED: AtomicBool = AtomicBool::new(false);
/// Continuous recording is on.
static TOGGLE: AtomicBool = AtomicBool::new(false);

/// The recorder's key was pressed (`larp_hle`'s input, F8): start or
/// stop continuous recording.
pub fn key() {
    TOGGLE_ASKED.store(true, Relaxed);
}

struct Saves {
    written: u32,
    armed_at: u64,
}

static SAVES: Mutex<Saves> = Mutex::new(Saves { written: 0, armed_at: 0 });

/// After the title's present of `frame` and the host's: the frame's
/// ordinals, the flash detector, the keys, a save, the toggle's frames.
pub(crate) fn presented(frame: u64) {
    let Some(c) = config() else { return };
    if c.watch.is_empty() && !TOGGLE.load(Relaxed) && !TOGGLE_ASKED.load(Relaxed) { return; }
    let host_present = crate::host::started();
    {
        let mut frames = lock(&FRAMES);
        let into = if TOGGLE.load(Relaxed) { &mut frames.toggle } else { &mut frames.ring };
        let f = frame_in(into, frame);
        f.present = Some(PRESENT_AT.load(Relaxed));
        f.host_present = Some(host_present);
        // Also where no watched execution is submitted (`submitted` trims
        // too): the ring holds the frames kept and the one in hand.
        while frames.ring.len() > RING_FRAMES + 1 {
            frames.ring.pop_front();
        }
    }
    // What was left on lists never submitted.
    {
        let mut pending = lock(&PENDING);
        if let Some(p) = pending.as_mut() {
            let mut lost = 0;
            p.retain(|_, v| {
                let old = v.last().is_none_or(|e| e.record_frame + GIVE_UP < frame);
                lost += if old { v.len() as u64 } else { 0 };
                !old
            });
            add(at::PENDING_LOST, lost);
        }
    }
    if TOGGLE_ASKED.swap(false, Relaxed) {
        if TOGGLE.load(Relaxed) {
            toggle_off(frame, "F8");
        } else {
            toggle_on(c, frame);
        }
    }
    let flash = if c.flash { flash_poll() } else { None };
    if let Some((at_frame, blocks, score)) = flash {
        TRIGGERS[0].fetch_add(1, Relaxed);
        trigger(frame, format!("a flash in frame {at_frame} ({blocks} blocks, score {score:.3}), found at the present of frame {frame}"), at_frame);
    }
    if TOGGLE.load(Relaxed) {
        close_toggle_frames(frame);
        let written = SESSION_WRITTEN.load(Relaxed);
        // Close after the last recorded lists have had time to reach submit.
        if c.watch.is_empty() && frame.saturating_sub(RIDGE_START.load(Relaxed)) >= RIDGE_FRAMES + 2 {
            toggle_off(frame, "Ridge F8 window complete");
        } else if written > c.session_cap {
            toggle_off(frame, "the session's bytes on disk reached LARP_RECORD_TOGGLE_GB");
        }
    }
}

fn trigger(frame: u64, why: String, named: u64) {
    let allowed = {
        let mut s = lock(&SAVES);
        let ok = !TOGGLE.load(Relaxed) && s.written < MOST_SAVES && frame >= s.armed_at;
        if ok {
            s.written += 1;
            s.armed_at = frame + REARM;
        }
        ok.then_some(s.written)
    };
    match allowed {
        Some(n) => save(frame, named, n, &why),
        None => {
            if TRIGGERS[1].fetch_add(1, Relaxed) < 16 {
                tracing::debug!("pass recorder: {why}; not saved (no saves left, not re-armed, or continuous recording on)");
            }
        }
    }
}

/// The folder records go under: the run's capture folder, else the data
/// folder, else the working folder.
fn base() -> PathBuf {
    crate::capture::folder()
        .cloned()
        .or_else(|| std::env::var_os("LARP_DATA_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("."))
}

// ----------------------------------------------------------------------------
// The writer

enum Job {
    Bytes(PathBuf, Vec<u8>),
    /// A file: an optional PRB1 header, then the bytes.
    Write(PathBuf, Option<[u32; 5]>, Vec<u8>),
    Append(PathBuf, String),
}

fn writer() -> &'static Mutex<std::sync::mpsc::Sender<Job>> {
    static WRITER: OnceLock<Mutex<std::sync::mpsc::Sender<Job>>> = OnceLock::new();
    WRITER.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Job>();
        let spawned = std::thread::Builder::new().name("pass recorder".into()).spawn(move || write_loop(&receive));
        if let Err(e) = spawned {
            tracing::warn!(error = %e, "pass recorder: no writer thread; nothing is saved");
        }
        Mutex::new(send)
    })
}

fn send(job: Job) {
    let bytes = match &job {
        Job::Bytes(_, b) | Job::Write(_, _, b) => b.len() as u64,
        Job::Append(_, t) => t.len() as u64,
    };
    QUEUED.fetch_add(bytes, Relaxed);
    add(at::QUEUED_BYTES, bytes);
    if lock(writer()).send(job).is_err() {
        QUEUED.fetch_sub(bytes, Relaxed);
    }
}

fn write_file(path: &Path, head: Option<[u32; 5]>, bytes: &[u8]) -> u64 {
    use std::io::Write;
    let made = std::fs::File::create(path).and_then(|mut f| {
        if let Some(h) = head {
            f.write_all(b"PRB1")?;
            for w in h {
                f.write_all(&w.to_le_bytes())?;
            }
        }
        f.write_all(bytes)
    });
    match made {
        Ok(()) => {
            let n = bytes.len() as u64 + if head.is_some() { 24 } else { 0 };
            add(at::WRITTEN_BYTES, n);
            SESSION_WRITTEN.fetch_add(n, Relaxed);
            n
        }
        Err(e) => {
            static SAID: AtomicU32 = AtomicU32::new(0);
            if SAID.fetch_add(1, Relaxed) < 8 {
                tracing::warn!(error = %e, path = %path.display(), "pass recorder: a file was not written");
            }
            0
        }
    }
}

fn append(path: &Path, text: &str) {
    use std::io::Write;
    let _ = std::fs::OpenOptions::new().create(true).append(true).open(path).and_then(|mut f| f.write_all(text.as_bytes()));
}

/// The writer thread: every job queued, then the chunks that are ready. The
/// jobs come first and all of them, so that a frame's index lines are not
/// kept waiting behind the chunks of the frames before it.
fn write_loop(receive: &std::sync::mpsc::Receiver<Job>) {
    let run = |job: Job| match job {
        Job::Bytes(path, bytes) => {
            use std::io::Write;
            if let Err(e) = std::fs::OpenOptions::new().create(true).append(true).open(path).and_then(|mut f| f.write_all(&bytes)) {
                tracing::warn!(error = %e, "F8 geometry archive");
            }
            QUEUED.fetch_sub(bytes.len() as u64, Relaxed);
        }
        Job::Write(path, head, bytes) => {
            write_file(&path, head, &bytes);
            QUEUED.fetch_sub(bytes.len() as u64, Relaxed);
        }
        Job::Append(path, text) => {
            append(&path, &text);
            QUEUED.fetch_sub(text.len() as u64, Relaxed);
        }
    };
    loop {
        match receive.recv_timeout(std::time::Duration::from_millis(4)) {
            Ok(job) => {
                run(job);
                while let Ok(job) = receive.try_recv() {
                    run(job);
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        }
        write_chunks();
    }
}

/// The toggle's chunks whose copies have all run on the card (or whose
/// lists were never submitted): written out and given back to the pool.
/// A chunk is written as one file, `pack-<n>.bin`, and each copy in it is a
/// line of the folder's `packs.txt`: the copy's name as the index has it,
/// the pack, the copy's first byte and length in it, and for a texture the
/// five words a `PRB1` header holds. A file for each copy is some two
/// hundred files a frame, and under Proton the writer makes a few hundred a
/// second: the pool then stood full and ten frames in eleven were dropped.
fn write_chunks() {
    use std::fmt::Write;
    static PACKS: AtomicU64 = AtomicU64::new(0);
    let finished = crate::host::finished();
    let now = crate::queue::presented();
    let ready: Vec<(usize, ID3D12Resource, u64, Vec<Entry>)> = with_alloc(|a| {
        let mut ready = Vec::new();
        for (i, ch) in a.chunks.iter_mut().enumerate() {
            let Some(sealed) = ch.sealed else { continue };
            if !ch.busy || ch.writing {
                continue;
            }
            let given_up = now > sealed + GIVE_UP;
            // A dropped copy is still the card's to write until its list ran.
            let done = ch.entries.iter().all(|e| e.ordinal.map_or(given_up, |o| o <= finished));
            if done {
                ch.writing = true;
                ready.push((i, ch.buffer.clone(), ch.used, std::mem::take(&mut ch.entries)));
            }
        }
        ready
    });
    for (i, buffer, used, entries) in ready {
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: used as usize };
        // SAFETY: a read-back buffer whose copies have run.
        let mapped = unsafe { buffer.Map(0, Some(&range), Some(&mut data)) }.is_ok() && !data.is_null();
        let pack = ridge_name(&format!("pack-{}.bin", PACKS.fetch_add(1, Relaxed)));
        let mut lines = String::new();
        let mut folder = None;
        for e in &entries {
            match (&e.path, mapped && !e.dropped && e.ordinal.is_some_and(|o| o <= finished)) {
                (Some(path), true) => {
                    let name = path.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
                    let _ = write!(lines, "{name} {pack} {} {}", e.offset, e.len);
                    for w in e.head.iter().flatten() {
                        let _ = write!(lines, " {w}");
                    }
                    lines.push('\n');
                    folder = folder.or(path.parent());
                }
                _ => add(at::LOST, u64::from(!e.dropped)),
            }
        }
        if let Some(folder) = folder {
            // SAFETY: the mapped range (a line was written only if mapped).
            let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), used as usize) };
            if write_file(&folder.join(&pack), None, bytes) > 0 {
                append(&folder.join(ridge_name("packs.txt")), &lines);
            }
        }
        if mapped {
            // SAFETY: mapped above; nothing written.
            unsafe { buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        }
        with_alloc(|a| {
            let ch = &mut a.chunks[i];
            (ch.used, ch.busy, ch.sealed, ch.writing) = (0, false, None, false);
        });
    }
}

// ----------------------------------------------------------------------------
// The ring's save

/// The list a save reads the ring back with, and the read-back buffer.
struct Saver {
    list: HostList,
    staging: ID3D12Resource,
}

// SAFETY: the host's objects are free-threaded (as `crate::host::Host`'s,
// which holds lists likewise); the list is used under the lock alone.
unsafe impl Send for Saver {}

static SAVER: Mutex<Option<Saver>> = Mutex::new(None);

fn save(frame: u64, named: u64, n: u32, why: &str) {
    let started = std::time::Instant::now();
    let frames: Vec<Frame> = {
        let mut all = lock(&FRAMES);
        let n = all.ring.iter().take_while(|f| f.frame <= frame).count();
        all.ring.drain(..n).collect()
    };
    let (ring, head, cap) = match with_alloc(|a| {
        a.frozen = true;
        a.ring.as_ref().map(|r| (r.buffer.clone(), r.head, r.cap))
    }) {
        Some(r) => r,
        None => {
            with_alloc(|a| a.frozen = false);
            tracing::debug!("pass recorder: {why}; nothing in the ring to save");
            return;
        }
    };
    let folder = base().join(format!("record-{named}-{n}"));
    if let Err(e) = std::fs::create_dir_all(&folder) {
        with_alloc(|a| a.frozen = false);
        tracing::warn!(error = %e, folder = %folder.display(), "pass recorder: no folder for the save");
        return;
    }
    // The ring's copies still there: (byte in the ring, bytes, file, header).
    let mut reads: Vec<(u64, u64, PathBuf, Option<[u32; 5]>)> = Vec::new();
    let valid = |pos: u64| head <= pos + cap;
    for f in &frames {
        for e in &f.execs {
            for t in &e.copies {
                if let Outcome::Copied(Dest::Ring { pos, len }) = t.outcome
                    && valid(pos)
                {
                    reads.push((pos % cap, len, folder.join(format!("f{}-{}", e.frame, t.tail(e.id))), Some(t.header())));
                }
            }
            for (k, c) in e.consts.iter().enumerate() {
                if let Ok(Dest::Ring { pos, len }) = c.card
                    && valid(pos)
                {
                    reads.push((pos % cap, len, folder.join(format!("f{}-e{}-c{k}-card.bin", e.frame, e.id)), None));
                }
            }
        }
    }
    let total: u64 = reads.iter().map(|r| r.1).sum();
    let read = read_back(&ring, &reads);
    with_alloc(|a| a.frozen = false);
    let index = index_text(&frames, "ring save", why, Some((&|pos: u64| valid(pos)) as &dyn Fn(u64) -> bool), &[]);
    send(Job::Write(folder.join("index.txt"), None, index.into_bytes()));
    for f in &frames {
        constant_files(&folder, f);
    }
    TRIGGERS[2].fetch_add(1, Relaxed);
    tracing::debug!(
        "pass recorder: {why}: saved {} frames ({}..{}) to {}: {} of {} copies read back from the ring ({} MiB), the \
         title held {:.1} ms",
        frames.len(),
        frames.first().map_or(0, |f| f.frame),
        frames.last().map_or(0, |f| f.frame),
        folder.display(),
        read,
        reads.len(),
        total >> 20,
        started.elapsed().as_secs_f64() * 1e3,
    );
}

/// Reads `reads` back from `ring` in batches through the read-back buffer,
/// each batch a list run and waited for; hands the bytes to the writer.
/// The copies read back.
fn read_back(ring: &ID3D12Resource, reads: &[(u64, u64, PathBuf, Option<[u32; 5]>)]) -> usize {
    let Some(host) = crate::host::host() else { return 0 };
    let mut saver = lock(&SAVER);
    if saver.is_none() {
        let list = host.new_closed_list_for(false).ok();
        let staging = buffer(D3D12_HEAP_TYPE_READBACK, STAGING, D3D12_RESOURCE_STATE_COPY_DEST);
        if let (Some(list), Some(staging)) = (list, staging) {
            *saver = Some(Saver { list, staging });
        }
    }
    let Some(s) = saver.as_ref() else {
        tracing::warn!("pass recorder: no list or read-back buffer for a save");
        return 0;
    };
    let mut done = 0;
    let mut i = 0;
    while i < reads.len() {
        // A batch: what fits the staging buffer; a copy larger than it alone,
        // through a buffer of its own.
        let mut end = i;
        let mut used = 0u64;
        while end < reads.len() && used.next_multiple_of(ALIGN) + reads[end].1 <= STAGING {
            used = used.next_multiple_of(ALIGN) + reads[end].1;
            end += 1;
        }
        let own = (end == i).then(|| buffer(D3D12_HEAP_TYPE_READBACK, reads[i].1, D3D12_RESOURCE_STATE_COPY_DEST)).flatten();
        if end == i {
            end = i + 1;
            if own.is_none() {
                i = end;
                continue;
            }
        }
        let into = own.as_ref().unwrap_or(&s.staging);
        s.list.reset();
        let mut at = Vec::with_capacity(end - i);
        let mut offset = 0u64;
        for r in &reads[i..end] {
            offset = offset.next_multiple_of(ALIGN);
            // SAFETY: an open list; live buffers; ranges inside both.
            unsafe { s.list.list.CopyBufferRegion(into, offset, ring, r.0, r.1) };
            at.push(offset);
            offset += r.1;
        }
        s.list.note_gpu_work();
        s.list.close();
        host.execute(&[&s.list]);
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: offset as usize };
        // SAFETY: the list was waited for; the mapping spans its copies.
        if unsafe { into.Map(0, Some(&range), Some(&mut data)) }.is_ok() && !data.is_null() {
            for (r, &o) in reads[i..end].iter().zip(&at) {
                // SAFETY: inside the mapped range.
                let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>().add(o as usize), r.1 as usize) }.to_vec();
                send(Job::Write(r.2.clone(), r.3, bytes));
                done += 1;
            }
            // SAFETY: mapped above; nothing written.
            unsafe { into.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        }
        i = end;
    }
    done
}

/// The constants' title bytes of frame `f`'s executions, as raw files.
/// A frame's constants as the title had them at the bind and at the
/// submission: one file, `f<frame>-consts.bin`, each range a line of
/// `packs.txt` as a chunk's copies are ([`write_chunks`]).
fn constant_files(folder: &Path, f: &Frame) {
    use std::fmt::Write;
    let pack = ridge_name(&format!("f{}-consts.bin", f.frame));
    let (mut bytes, mut lines) = (Vec::new(), String::new());
    let mut put = |name: String, b: &[u8]| {
        let _ = writeln!(lines, "{name} {pack} {} {}", bytes.len(), b.len());
        bytes.extend_from_slice(b);
    };
    for e in &f.execs {
        for (k, c) in e.consts.iter().enumerate() {
            if !c.bind.is_empty() {
                put(format!("f{}-e{}-c{k}-bind.bin", e.frame, e.id), &c.bind);
            }
            if let Some(s) = &c.submit {
                put(format!("f{}-e{}-c{k}-submit.bin", e.frame, e.id), s);
            }
        }
    }
    if !bytes.is_empty() {
        send(Job::Write(folder.join(&pack), None, bytes));
        send(Job::Append(folder.join(ridge_name("packs.txt")), lines));
    }
}

/// The index's text for `frames`. `valid`: for the ring, whether a copy at
/// a stream position is still there; `dropped`: for the toggle, the frames
/// (at recording) whose copies were dropped.
fn index_text(frames: &[Frame], kind: &str, why: &str, valid: Option<&dyn Fn(u64) -> bool>, dropped: &[u64]) -> String {
    use std::fmt::Write;
    let mut t = String::new();
    if !kind.is_empty() {
        let _ = writeln!(t, "# pass record: {kind}; {why}");
        let _ = writeln!(
            t,
            "# watched: {}",
            config().map_or(String::new(), |c| c
                .watch
                .iter()
                .map(|w| format!("{}{}", w.prefix, if w.textures { "" } else { ":c" }))
                .collect::<Vec<_>>()
                .join(" "))
        );
        let _ = writeln!(
            t,
            "# lines: frame <n> flips <ordinals> present <ordinal> host-present <ordinal>; exec <id> frame <n> submission \
             <ordinal> list-in-submission <k> list <id> pos <p> recorded-at-frame <n> program <stage:hash,...> what <command> \
             (a clear by the title: program clear:<title resource>, what its value); \
             copy (file <name>|same-as exec <id> place <place>|refused <why>) role in|out place <place> resource <title> \
             host <host texture> format <texture format> footprint <format> size <w>x<h>x<d> box <x>,<y>,<w>,<h> pitch <p> \
             rows <r> state <hex>; constants place <place> address <hex> bytes <kept> view <size> bind <file|-> submission \
             <file|-> card (<file>|- <why>); counted <program> <count> submissions <first>..<last>"
        );
        let _ = writeln!(
            t,
            "# files: a name that is no file of the folder is a line of packs.txt: <name> <file> <first byte> <bytes>, and \
             for a texture <box w> <box h> <footprint format> <pitch> <rows>"
        );
    }
    let name = |e: &Exec, d: &Dest, tail: String| -> String {
        let there = match (d, valid) {
            (Dest::Ring { pos, .. }, Some(v)) => v(*pos),
            // Recorded for continuous recording that ended before its list's
            // submission: never written.
            (Dest::Pool { .. }, Some(_)) => false,
            _ => true,
        };
        let dropped_here = dropped.contains(&e.record_frame);
        if dropped_here {
            "- dropped (the frame's copies were dropped)".to_owned()
        } else if there {
            format!("f{}-{tail}", e.frame)
        } else {
            "- lost (overwritten in the ring, or recorded for continuous recording that had ended)".to_owned()
        }
    };
    for f in frames {
        let flips: Vec<String> = f.flips.iter().map(u64::to_string).collect();
        let _ = writeln!(
            t,
            "frame {} flips {} present {} host-present {}",
            f.frame,
            if flips.is_empty() { "-".to_owned() } else { flips.join(",") },
            f.present.map_or("-".to_owned(), |o| o.to_string()),
            f.host_present.map_or("-".to_owned(), |o| o.to_string()),
        );
        let mut execs: Vec<&Exec> = f.execs.iter().collect();
        execs.sort_by_key(|e| (e.submission, e.in_submission, e.pos));
        for e in execs {
            let _ = writeln!(
                t,
                "exec {} frame {} submission {} list-in-submission {} list {} pos {} recorded-at-frame {} program {} what {}",
                e.id, e.frame, e.submission, e.in_submission, e.list, e.pos, e.record_frame, e.program, e.what
            );
            for c in &e.copies {
                let file = match &c.outcome {
                    Outcome::Copied(d) => {
                        let n = name(e, d, c.tail(e.id));
                        if n.starts_with('-') { n } else { format!("file {n}") }
                    }
                    Outcome::Same(x, p) => format!("same-as exec {x} place {p}"),
                    Outcome::Refused(why) => format!("refused {why}"),
                };
                let _ = writeln!(
                    t,
                    "  copy {file} role {} place {} resource {:#x} host {:#x} format {} footprint {} size {}x{}x{} box {},{},{},{} \
                     pitch {} rows {} state {:#x}",
                    c.role,
                    c.place,
                    c.resource,
                    c.host,
                    c.format,
                    c.footprint,
                    c.size[0],
                    c.size[1],
                    c.size[2],
                    c.boxed[0],
                    c.boxed[1],
                    c.boxed[2],
                    c.boxed[3],
                    c.pitch,
                    c.rows,
                    c.state,
                );
            }
            for (k, c) in e.consts.iter().enumerate() {
                let card = match &c.card {
                    Ok(d) => name(e, d, format!("e{}-c{k}-card.bin", e.id)),
                    Err(why) => format!("- {why}"),
                };
                let _ = writeln!(
                    t,
                    "  constants place {} address {:#x} bytes {} view {} bind {} submission {} card {card}",
                    c.place,
                    c.address,
                    c.size,
                    c.view,
                    if c.bind.is_empty() { "- (not readable)".to_owned() } else { format!("f{}-e{}-c{k}-bind.bin", e.frame, e.id) },
                    if c.submit.is_some() { format!("f{}-e{}-c{k}-submit.bin", e.frame, e.id) } else { "- (not readable)".to_owned() },
                );
            }
        }
        for (program, n, first, last) in &f.counted {
            let _ = writeln!(t, "counted {program} {n} submissions {first}..{last}");
        }
    }
    t
}

// ----------------------------------------------------------------------------
// The toggle

struct Session {
    folder: PathBuf,
    first: u64,
}

static SESSION: Mutex<Option<Session>> = Mutex::new(None);
static SESSION_WRITTEN: AtomicU64 = AtomicU64::new(0);

fn session_folder() -> Option<PathBuf> {
    lock(&SESSION).as_ref().map(|s| s.folder.clone())
}

fn toggle_on(c: &Config, frame: u64) {
    let first = frame + 1;
    let folder = if c.watch.is_empty() {
        let Some(dir) = ridge_dir() else { return };
        dir.clone()
    } else {
        base().join(format!("record-toggle-{first}"))
    };
    if let Err(e) = std::fs::create_dir_all(&folder) {
        tracing::warn!(error = %e, folder = %folder.display(), "pass recorder: no folder for continuous recording");
        return;
    }
    let made = with_alloc(|a| {
        let want = (c.pool / c.chunk).max(2) as usize;
        while a.chunks.len() < want {
            match buffer(D3D12_HEAP_TYPE_READBACK, c.chunk, D3D12_RESOURCE_STATE_COPY_DEST) {
                Some(buffer) => a.chunks.push(Chunk { buffer, used: 0, busy: false, sealed: None, writing: false, entries: Vec::new() }),
                None => break,
            }
        }
        a.assets.clear();
        a.dropped.clear();
        a.dropped_now = false;
        a.chunks.len()
    });
    if made == 0 {
        tracing::warn!("pass recorder: no read-back buffers for continuous recording");
        return;
    }
    SESSION_WRITTEN.store(0, Relaxed);
    let header = index_text(&[], "continuous recording", &format!("from frame {first}"), None, &[]);
    if c.watch.is_empty() {
        RIDGE_LIGHT_MASK.store(0, Relaxed);
        ALPHA_DISTANCE.store(0, Relaxed);
        ALPHA_MASK.store(0, Relaxed);
        RAY_COLOUR.store(0, Relaxed);
        for slot in &SPECULAR_IMAGES { slot.store(0, Relaxed); }
        RIDGE_G73.store(0, Relaxed);
        RIDGE_G125.store(0, Relaxed);
        RIDGE_HDR.store(0, Relaxed);
        for n in &HDR_MARKERS { n.store(0, Relaxed); }
        for n in &HDR_SEEN { lock(n).clear(); }
        for n in &GLASS_FRAME { n.store(false, Relaxed); }
        RIDGE_START.store(first, Relaxed);
        tracing::info!(first, frames = RIDGE_FRAMES, "Ridge F8 capture started: shadow replay + receiver HDR + GI + late geometry");
        send(Job::Append(folder.join(ridge_name("index.txt")), header));
    } else {
        send(Job::Write(folder.join("index.txt"), None, header.into_bytes()));
    }
    *lock(&SESSION) = Some(Session { folder: folder.clone(), first });
    // Writer started before any chunk is sealed.
    let _ = writer();
    TOGGLE.store(true, Relaxed);
    tracing::debug!(
        "pass recorder: continuous recording on from frame {first} into {} ({made} read-back chunks of {} MiB)",
        folder.display(),
        c.chunk >> 20
    );
}

fn toggle_off(frame: u64, why: &str) {
    if RIDGE_START.swap(u64::MAX, Relaxed) != u64::MAX {
        tracing::info!(frame, why, "Ridge F8 capture stopped, draining writer");
    }
    TOGGLE.store(false, Relaxed);
    with_alloc(seal);
    // The frames left: closed as they are (their executions were recorded
    // before the toggle went off).
    close_toggle_frames(u64::MAX);
    let s = lock(&SESSION).take();
    if let Some(s) = s {
        tracing::debug!(
            "pass recorder: continuous recording off at frame {frame} ({why}): frames {}..{frame} in {}, {} MiB written so \
             far (the writer finishes the rest)",
            s.first,
            s.folder.display(),
            SESSION_WRITTEN.load(Relaxed) >> 20,
        );
    }
}

/// The toggle's frames up to `upto`, all of whose lists were submitted: their
/// lines appended to the session's index, their constants written.
fn close_toggle_frames(upto: u64) {
    let Some(folder) = session_folder() else { return };
    let closing: Vec<Frame> = {
        let mut frames = lock(&FRAMES);
        let n = frames.toggle.iter().take_while(|f| f.frame <= upto).count();
        frames.toggle.drain(..n).collect()
    };
    if closing.is_empty() {
        return;
    }
    add(at::TOGGLE_FRAMES, closing.len() as u64);
    let dropped = with_alloc(|a| a.dropped.clone());
    let text = index_text(&closing, "", "", None, &dropped);
    send(Job::Append(folder.join(ridge_name("index.txt")), text));
    for f in &closing {
        constant_files(&folder, f);
    }
}

// ----------------------------------------------------------------------------
// The flash detector

struct Slot {
    buffer: ID3D12Resource,
    bytes: u64,
    frame: u64,
    /// The submission that copies the rows (0: not sent yet).
    ordinal: u64,
    pending: bool,
    width: u32,
    format: u32,
    stride: u64,
}

#[derive(Default)]
struct Rows {
    slots: Vec<Slot>,
    /// The slot the present in hand recorded into.
    last: Option<usize>,
    /// Block means of the latest frames read, in frame order.
    history: VecDeque<(u64, Vec<f32>)>,
    said: bool,
}

static ROWS: Mutex<Option<Rows>> = Mutex::new(None);
/// Read-back slots for the presented rows: a present's rows are read when
/// its copy has run, up to this many presents later.
const SLOTS: usize = 4;

fn bytes_per_texel(format: u32) -> Option<u64> {
    match format {
        24 | 28 | 29 | 87 | 91 => Some(4),
        10 => Some(8),
        _ => None,
    }
}

/// In the host's present list, with `texture` (the presented picture)
/// where a copy reads it: every Nth row copied into a read-back slot.
/// Whether it was.
pub(crate) fn rows(list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource, frame: u64) -> bool {
    if !config().is_some_and(|c| c.flash) {
        return false;
    }
    // SAFETY: a live texture.
    let d = unsafe { texture.GetDesc() };
    let format = d.Format.0 as u32;
    let mut guard = lock(&ROWS);
    let r = guard.get_or_insert_with(Rows::default);
    r.last = None;
    let Some(bpp) = bytes_per_texel(format) else {
        if !r.said {
            r.said = true;
            tracing::warn!(format, "pass recorder: the flash detector does not read this presented format; it is off");
        }
        return false;
    };
    let (width, height) = (d.Width as u32, d.Height);
    if height < FLASH_ROWS {
        return false;
    }
    let stride = (u64::from(width) * bpp).next_multiple_of(ALIGN);
    let bytes = stride * u64::from(FLASH_ROWS);
    let fitting = r.slots.iter().position(|s| !s.pending && s.bytes >= bytes);
    let at = match fitting {
        Some(at) => at,
        None => {
            // A new slot, or one too small made again.
            let room = if r.slots.len() < SLOTS { Some(r.slots.len()) } else { r.slots.iter().position(|s| !s.pending) };
            let Some(room) = room else {
                add(at::ROWS_BUSY, 1);
                return false;
            };
            let Some(buffer) = buffer(D3D12_HEAP_TYPE_READBACK, bytes, D3D12_RESOURCE_STATE_COPY_DEST) else { return false };
            let slot = Slot { buffer, bytes, frame, ordinal: 0, pending: false, width, format, stride };
            if room == r.slots.len() {
                r.slots.push(slot);
            } else {
                r.slots[room] = slot;
            }
            room
        }
    };
    let s = &mut r.slots[at];
    (s.frame, s.ordinal, s.pending, s.width, s.format, s.stride) = (frame, 0, true, width, format, stride);
    for i in 0..FLASH_ROWS {
        let y = (2 * i + 1) * height / (2 * FLASH_ROWS);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location does not release.
            pResource: unsafe { std::mem::transmute_copy(&s.buffer) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: stride * u64::from(i),
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: d.Format,
                        Width: width,
                        Height: 1,
                        Depth: 1,
                        RowPitch: stride as u32,
                    },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: as above.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let row = D3D12_BOX { left: 0, top: y, front: 0, right: width, bottom: y + 1, back: 1 };
        // SAFETY: an open list; the texture in the copy source state; the
        // row inside it and the slot's range.
        unsafe { list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&row)) };
    }
    r.last = Some(at);
    add(at::ROWS, 1);
    true
}

/// The present list [`rows`] recorded into was sent: `flown`, the
/// submission it flies as, or 0 if it was run and waited for.
pub(crate) fn rows_sent(recorded: bool, flown: u64) {
    if !recorded {
        return;
    }
    let mut guard = lock(&ROWS);
    if let Some(r) = guard.as_mut()
        && let Some(at) = r.last.take()
    {
        r.slots[at].ordinal = if flown != 0 { flown } else { crate::host::started().max(1) };
    }
}

/// A 16-bit float.
fn half(h: u16) -> f32 {
    let (sign, exp, man) = (u32::from(h >> 15), u32::from((h >> 10) & 0x1f), u32::from(h & 0x3ff));
    let magnitude = match exp {
        0 => man as f32 / 1024.0 / 16384.0,
        31 => f32::INFINITY,
        _ => f32::from_bits(((exp + 112) << 23) | (man << 13)),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

fn luma(format: u32, p: &[u8]) -> f32 {
    match format {
        28 | 29 => (0.2126 * f32::from(p[0]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[2])) / 255.0,
        87 | 91 => (0.2126 * f32::from(p[2]) + 0.7152 * f32::from(p[1]) + 0.0722 * f32::from(p[0])) / 255.0,
        24 => {
            let v = u32::from_le_bytes([p[0], p[1], p[2], p[3]]);
            let ch = |s: u32| ((v >> s) & 0x3ff) as f32 / 1023.0;
            0.2126 * ch(0) + 0.7152 * ch(10) + 0.0722 * ch(20)
        }
        10 => {
            let h = |i: usize| half(u16::from_le_bytes([p[2 * i], p[2 * i + 1]]));
            0.2126 * h(0) + 0.7152 * h(1) + 0.0722 * h(2)
        }
        _ => 0.0,
    }
}

/// The rows read back so far reduced to block means, and the newest three
/// frames compared: a flash's frame, its blocks and its score.
fn flash_poll() -> Option<(u64, u32, f32)> {
    let finished = crate::host::finished();
    let mut guard = lock(&ROWS);
    let r = guard.as_mut()?;
    let mut read: Vec<(u64, Vec<f32>)> = Vec::new();
    for s in r.slots.iter_mut().filter(|s| s.pending && s.ordinal != 0 && s.ordinal <= finished) {
        s.pending = false;
        let Some(bpp) = bytes_per_texel(s.format) else { continue };
        let mut data = std::ptr::null_mut();
        let len = s.stride * u64::from(FLASH_ROWS);
        let range = D3D12_RANGE { Begin: 0, End: len as usize };
        // SAFETY: the copy has run; the mapping spans the rows.
        if unsafe { s.buffer.Map(0, Some(&range), Some(&mut data)) }.is_err() || data.is_null() {
            continue;
        }
        // SAFETY: mapped above.
        let bytes = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), len as usize) };
        let columns = FLASH_COLUMNS as usize;
        let bands = (FLASH_ROWS / 4) as usize;
        let mut sums = vec![0f32; bands * columns];
        let mut counts = vec![0u32; bands * columns];
        for row in 0..FLASH_ROWS as usize {
            let line = &bytes[row * s.stride as usize..];
            for x in 0..s.width as usize {
                let b = (row / 4) * columns + x * columns / s.width as usize;
                sums[b] += luma(s.format, &line[x * bpp as usize..][..bpp as usize]);
                counts[b] += 1;
            }
        }
        // SAFETY: mapped above; nothing written.
        unsafe { s.buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        read.push((s.frame, sums.iter().zip(&counts).map(|(s, &n)| s / n.max(1) as f32).collect()));
    }
    read.sort_by_key(|r| r.0);
    let mut found = None;
    for (frame, means) in read {
        if r.history.back().is_some_and(|h| h.0 + 1 != frame || h.1.len() != means.len()) {
            r.history.clear();
        }
        r.history.push_back((frame, means));
        while r.history.len() > 3 {
            r.history.pop_front();
        }
        if r.history.len() < 3 {
            continue;
        }
        let (a, b, cc) = (&r.history[0].1, &r.history[1].1, &r.history[2].1);
        let mut blocks = 0;
        let mut best = 0f32;
        for i in 0..b.len() {
            let (d1, d2, d3) = ((b[i] - a[i]).abs(), (b[i] - cc[i]).abs(), (a[i] - cc[i]).abs());
            if d3 < AGREE {
                let score = d1.min(d2);
                best = best.max(score);
                if d1 > JUMP && d2 > JUMP {
                    blocks += 1;
                }
            }
        }
        if best > f32::from_bits(BEST.load(Relaxed)) {
            BEST.store(best.to_bits(), Relaxed);
        }
        if blocks >= FLASH_BLOCKS && found.is_none() {
            found = Some((r.history[1].0, blocks, best));
        }
    }
    found
}

// ----------------------------------------------------------------------------
// The report

/// The report's line, per frame.
pub(crate) fn line(frames: f64) {
    if !on() {
        return;
    }
    let n: Vec<u64> = COUNTS.iter().map(|c| c.swap(0, Relaxed)).collect();
    let f = |i: usize| n[i] as f64 / frames;
    let waiting: u64 = with_alloc(|a| a.chunks.iter().filter(|ch| ch.busy && ch.sealed.is_some()).map(|ch| ch.used).sum());
    tracing::debug!(
        "  pass recorder, per frame: {:.1} watched executions, {:.1} in full, {:.1} counted only; texture copies {:.1} \
         ({:.1} MiB), refused {:.2} at the frame's cap, {:.2} for room, {:.2} while saving, {:.2} the list had no use of, {:.2} \
         multisampled or other, {:.2} dropped with their frame; {:.1} inputs copied before this frame, {:.1} asset \
         textures copied before this session; constant ranges {:.1} ({:.2} over the cap, {:.2} cut short), {:.1} read on \
         the card, {:.1} not; ring {:.1} MiB a frame of {} MiB; {:.2} executions on lists never submitted; flash detector: {:.2} \
         frames read, {:.2} with no free slot, largest score {:.3}; triggers since the start: {} flashes, {} not \
         saved, {} saves written; toggle {}: {:.2} frames closed, {} dropped, {:.1} MiB queued to the writer and {:.1} \
         written, backlog {:.1} MiB, {:.2} copies lost",
        f(at::WATCHED),
        f(at::FULL),
        f(at::COUNTED),
        f(at::COPIES),
        f(at::COPY_BYTES) / f64::from(1 << 20),
        f(at::CAP),
        f(at::ROOM),
        f(at::FROZEN),
        f(at::STATE),
        f(at::KIND),
        f(at::DROPPED),
        f(at::SAME),
        f(at::ASSET),
        f(at::CONSTS),
        f(at::CONSTS_CAP),
        f(at::CONSTS_CUT),
        f(at::CARD),
        f(at::CARD_NONE),
        f(at::RING_BYTES) / f64::from(1 << 20),
        config().map_or(0, |c| c.ring >> 20),
        f(at::PENDING_LOST),
        f(at::ROWS),
        f(at::ROWS_BUSY),
        f32::from_bits(BEST.swap(0, Relaxed)),
        TRIGGERS[0].load(Relaxed),
        TRIGGERS[1].load(Relaxed),
        TRIGGERS[2].load(Relaxed),
        if TOGGLE.load(Relaxed) { "on" } else { "off" },
        f(at::TOGGLE_FRAMES),
        n[at::TOGGLE_DROPPED],
        f(at::QUEUED_BYTES) / f64::from(1 << 20),
        f(at::WRITTEN_BYTES) / f64::from(1 << 20),
        (QUEUED.load(Relaxed) + waiting) as f64 / f64::from(1 << 20),
        f(at::LOST),
    );
}

#[cfg(test)]
mod ridge_tests {
    use super::*;
    #[test]
    fn ray_origin_limits_and_identity() {
        assert_eq!((0..RIDGE_FRAMES).filter(|n| ray_writer_frame(*n)).collect::<Vec<_>>(), [11,12]);
        assert_eq!(ray_stage(RAY_BUDGET), Some((4,9)));
        assert_eq!(ray_stage("63381c3250b287fa"), None);
        assert_eq!(ray_budget_range(0,129), Some(1024));
        assert_eq!(ray_budget_range(1,8), Some(262144));
        assert_eq!(ray_budget_range(1,9), None);
        assert!(!ray_writer_slot(1,22,0,0));
        assert!(!ray_writer_slot(0,22,2,2));
        assert!(!ray_writer_slot(1,22,1,2));
        assert!(!ray_writer_slot(1,19,2,2));
        assert!(ray_writer_slot(1,26,2,2));
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 744, Height: 416,
            DepthOrArraySize: 1, Format: DXGI_FORMAT_R11G11B10_FLOAT, ..Default::default()
        };
        d.SampleDesc.Count = 1;
        assert!(ray_writer_shape(&d));
        assert_eq!(ray_band(744,416), [340,166,64,84]);
        for (w,h) in [(128,72),(744,416),(960,540),(2048,1152)] {
            let [x,y,a,b] = ray_band(w,h);
            assert!(x+a <= w && y+b <= h && b*256 <= 24*1024);
        }
        d.DepthOrArraySize = 2;
        assert!(!ray_writer_shape(&d));
        d.DepthOrArraySize = 1;
        d.Format = DXGI_FORMAT_R32_FLOAT;
        assert!(!ray_writer_shape(&d));
    }
    #[test]
    fn local_shadow_capture_windows_and_slots() {
        let first = 3279;
        let frames: Vec<_> = (0..RIDGE_FRAMES).filter(|n| local_atlas_frame(first+n, first)).collect();
        assert_eq!(frames, [1,2,3,15,16,17]);
        assert!(!local_atlas_frame(first-1, first));
        assert!(!local_atlas_frame(first, u64::MAX));
        assert_eq!(local_raw_limit(0,27), Some(196608));
        assert_eq!(local_raw_limit(1,3), Some(4096));
        assert_eq!(local_raw_limit(0,178), Some(140));
        assert_eq!(local_raw_limit(1,178), None);
        assert_eq!(local_raw_limit(0,145), None);
        let entry = |stage, slot, entry| Named { stage, slot, entry, view: View::Shader(1, None) };
        assert!(local_texture(&entry("pixel",1,10)));
        assert!(local_texture(&entry("pixel",0,121)));
        assert!(local_texture(&entry("pixel",0,145)));
        assert!(!local_texture(&entry("compute",1,10)));
        assert!(!local_texture(&entry("pixel",0,10)));
    }

    #[test]
    fn local_shadow_capture_shapes_and_limits() {
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
            Format: DXGI_FORMAT_R32_UINT, Width: 186, Height: 104,
            DepthOrArraySize: 13, MipLevels: 1, ..Default::default()
        };
        d.SampleDesc.Count = 1;
        let cluster = "local pixel t1+10 srv";
        let table = "local pixel t0+121 srv";
        let atlas = "local pixel t0+145 srv";
        assert_eq!(local_box(cluster, &d), Some([73,40,40,24]));
        assert!(local_box(table, &d).is_none());
        assert!(local_box("pixel t1+10 srv", &d).is_none());
        d.DepthOrArraySize = 12;
        assert!(local_box(cluster, &d).is_none());
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.DepthOrArraySize = 1;
        d.Width = 8928;
        assert_eq!(local_box(table, &d), Some([0,0,8928,104]));
        assert!(local_box(cluster, &d).is_none());
        d.Height = 288;
        assert!(local_box(table, &d).is_none());
        d.Width = 2048;
        d.Height = 2432;
        assert!(local_box(atlas, &d).is_none());
        d.Format = DXGI_FORMAT_R8_UINT;
        assert_eq!(local_box(atlas, &d), Some([0,0,2048,2432]));
        d.SampleDesc.Count = 2;
        assert!(local_box(atlas, &d).is_none());
        let c = ridge_config();
        let a = Alloc::default();
        assert_eq!(local_room(&a, &c, 1), Err("local shadow pool reserve"));
        assert_eq!(local_room(&a, &c, (6 << 20)+1), Err("local shadow budget"));
        let a = Alloc { local_bytes: 12 << 20, ..Default::default() };
        assert_eq!(local_room(&a, &c, 1), Err("local shadow budget"));
    }

    #[test]
    fn replay_hdr_tracks_only_the_chain_and_bounds_markers() {
        assert!(bent_probe_view(1, 9));
        assert!(replay_entries("117143a278e9a631").contains(&(0,48)));
        assert!(bent_probe_view(0, 94) && bent_probe_view(0, 65));
        assert!((2..=7).all(|k| bent_probe_view(1, k)));
        assert!(!bent_probe_view(0, 7) && !bent_probe_view(1, 8));
        assert_eq!(hdr_view("f0c91b4d2578f5bf"), Some((7, true)));
        assert_eq!(hdr_view("2da4beb386509b77"), Some((1, false)));
        assert_eq!(hdr_view("65de113e23fa4fdd"), None);
        let counts = [const { std::sync::atomic::AtomicU32::new(0) }; 2];
        assert!(!hdr_marker(3, 4, &counts, 1, 1));
        assert!(!hdr_marker(4, 4, &counts, 0, 0));
        assert!(!hdr_marker(4, 4, &counts, 2, 1));
        assert_eq!((0..HDR_RUNS+1).filter(|_| hdr_marker(4, 4, &counts, 1, 1)).count() as u32, HDR_RUNS);
        assert!(hdr_marker(5, 4, &counts, 1, 1));
        assert!(!hdr_marker(6, 4, &counts, 1, 1));
    }
    #[test]
    fn replay_keeps_semantic_depth_before_aliases() {
        let entry = |stage, slot, entry| Named { stage, slot, entry, view: View::Shader(1, None) };
        let mut views = [entry("pixel",0,54), entry("vertex",0,110), entry("pixel",1,110), entry("pixel",0,110)];
        prioritize_depth(&mut views, true, false);
        assert_eq!((views[0].stage, views[0].slot, views[0].entry), ("pixel", 0, 110));
        assert_eq!(views[1].entry, 54);
        let mut alpha = [entry("compute",0,23), entry("compute",0,94)];
        prioritize_depth(&mut alpha, false, true);
        assert_eq!(alpha[0].entry, 94);
    }

    #[test]
    fn replay_stencil_is_a_separate_subresource() {
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
            Format: DXGI_FORMAT_R32G8X24_TYPELESS, DepthOrArraySize: 1, MipLevels: 3, ..Default::default()
        };
        d.SampleDesc.Count = 1;
        assert_eq!(stencil_subresource(&d), Some(3));
        d.DepthOrArraySize = 2;
        assert_eq!(stencil_subresource(&d), None);
        d.DepthOrArraySize = 1;
        d.Format = DXGI_FORMAT_D32_FLOAT;
        assert_eq!(stencil_subresource(&d), None);
    }

    #[test]
    fn replay_schedule_rearms_and_keeps_gi_and_shadow_slots() {
        for start in [2675,3575] {
            let protected: Vec<_> = (0..RIDGE_FRAMES).filter(|n| protected_frame(start + n, start)).collect();
            assert_eq!(protected, [4]);
            assert!((0..RIDGE_FRAMES).filter(|&n| geometry_frame(n)).all(|n| n > SHADOW_FRAME));
        }
        assert!(!protected_frame(3, u64::MAX));
        assert!(!protected_frame(3, 5));
        for id in ["65de113e23fa4fdd", "ab5455fc6abb804f"] {
            for key in [(0, 25), (0, 37), (0, 68), (1, 6), (1, 9)] {
                assert!(replay_entries(id).contains(&key));
            }
        }
        assert!(replay_entries("0c028454b58543f0").contains(&(0,70)));
        for key in [(0,23), (0,38), (0,80), (0,120), (1,0), (1,2), (1,28)] {
            assert!(replay_entries("34fb51b8a0312e82").contains(&key));
            assert!(gi_replay_input(key.0, key.1));
        }
        assert!(replay_entries("unknown").is_empty());
    }

    #[test]
    fn lighting_crop_contains_upper_beam_and_centre() {
        for (w, h) in [(2560,1440), (1488,832), (744,416), (186,104)] {
            let [x,y,bw,bh] = lighting_crop(w,h);
            assert!(x <= 1175*w/2560 && y <= 604*h/1440);
            assert!(x+bw >= (1521*w+2559)/2560 && y+bh > h/2);
            assert_eq!((2*x+bw, 2*y+bh), (w,h));
        }
    }
    #[test]
    fn material_capture_bounds() {
        assert_eq!((0..RIDGE_FRAMES).filter(|&n| material_frame(n)).collect::<Vec<_>>(), [8, 9, 10]);
        assert_eq!(material_band(1488, 832), [744, 412, 64, 24]);
        assert_eq!(material_label(73, 73, 125), Some(G73));
        assert_eq!(material_label(125, 73, 125), Some(G125));
        assert_eq!(material_label(0, 0, 125), None);
        assert_eq!(material_label(10, 10, 10), None);
        assert_eq!(material_label(94, 73, 125), None);
    }

    #[test]
    fn geometry_windows_and_bounds() {
        assert!(sun_pass("65de113e23fa4fdd") && !sun_pass("1cd9bc634417a981"));
        assert!(sun_bounds(1024, 1012, 12));
        assert!(!sun_bounds(1024, 1013, 12) && !sun_bounds(1024, 0, 0));
        assert!(!sun_bounds(u64::MAX, u64::MAX, 1));
        assert!(!sun_bounds(1 << 30, 0, (8 << 20) + 1));
        assert!(gi_probe_view(0, 100));
        assert_eq!((0..32).filter(|&i| gi_probe_view(1, i)).collect::<Vec<_>>(), [10,11,12,13,14,15]);
        assert!(!gi_probe_view(0, 12) && !gi_probe_view(2, 11));
        assert_eq!((0..RIDGE_FRAMES).filter(|&n| geometry_frame(n)).collect::<Vec<_>>(), [13]);
        for (w, h) in [(960,540),(1488,832),(2560,1440),(3072,1728)] {
            let [x,y,a,b] = depth_band(w,h);
            assert!(x+a<=w && y+b<=h && x<=w/2 && x+a>w/2 && y<=h/2 && y+b>h/2);
            assert_eq!(a*4 % 256, 0);
        }
    }

    #[test]
    fn ridge_selects_scene_colour_only() {
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
            Width: 1488, Height: 832, ..Default::default()
        };
        d.SampleDesc.Count = 1;
        assert!(ridge_scene(&d));
        d.Width = 744;
        d.Height = 416;
        assert!(!ridge_scene(&d));
        d.Width = 1488;
        d.Height = 832;
        d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(!ridge_scene(&d));
    }

    #[test]
    fn ridge_mask_filters_formats_and_sizes() {
        let mut d = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Format: DXGI_FORMAT_R8_UNORM, Width: 1488, Height: 832,
            DepthOrArraySize: 1, ..Default::default()
        };
        d.SampleDesc.Count = 1;
        assert!(ridge_mask(&d));
        d.Height = 416;
        assert!(!ridge_mask(&d));
        d.Height = 832;
        d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        assert!(!ridge_mask(&d));
    }

    #[test]
    fn ridge_limits_are_per_frame_and_target() {
        let p = usize::MAX;
        assert!(ridge_full(10, p, Some(1)));
        assert!(!ridge_full(10, p, Some(1)));
        assert!(ridge_full(10, p, Some(2)));
        assert!(ridge_full(11, p, Some(1)));
        for _ in 0..8 {
            assert!(ridge_full(10, p, None));
        }
        assert!(!ridge_full(10, p, None));
        assert!(ridge_full(11, p, None));
    }

    #[test]
    fn ridge_crop_follows_the_image_centre() {
        let c = ridge_config();
        for (w, h) in [(2560, 1440), (1488, 832), (744, 416), (372, 208)] {
            let [x, y, dx, dy] = crop_box(&c, w, h, false, false);
            assert!((2 * x + dx).abs_diff(w) <= 2 && (2 * y + dy).abs_diff(h) <= 2);
            assert!(dx <= 128 && dy <= 101);
        }
    }
}
