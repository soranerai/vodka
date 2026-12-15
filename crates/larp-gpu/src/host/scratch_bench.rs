//! Isolated CPU cost of D3D12 GPU_UPLOAD allocation, mapping and release.
//! No queue, dispatch, frame pacing, or background refill in this experiment.
use super::*;
use std::time::Instant;

/// Run twice in fresh processes, with LARP_RIDGE_MEMORY=0 and =1.
/// Measure real DEFAULT heap granularity without submitting graphics work.
#[test]
#[ignore = "isolated D3D12 adapter and fresh geometry pool"]
fn geometry_heap_tail() {
    use crate::heaps::{Kind, tiles};
    use crate::hostmem::{Place, now};
    let host = offline_host().unwrap();
    let compact = ridge_compact_card();
    let share = crate::cardmem::share_pool();
    let before = now();
    let requests: Vec<_> = (0..33)
        .map(|_| tiles(&host.device, Kind::Card, Pool::Geometry, 4 << 20).unwrap())
        .collect();
    let after = now();
    let used = |a: &crate::hostmem::Account| a.pools[Pool::Geometry as usize][Place::Card as usize];
    let live = used(&after) - used(&before);
    let held = after.total(Place::Card) - before.total(Place::Card);
    let mut heaps = requests
        .iter()
        .map(|t| t.heap().as_raw())
        .collect::<Vec<_>>();
    heaps.sort_unstable();
    heaps.dedup();
    eprintln!(
        "geometry compact={compact} share={share} heaps={} live_MiB={} held_MiB={}",
        heaps.len(),
        live >> 20,
        held >> 20
    );
    assert_eq!(live, 132 << 20);
    if compact && std::env::var_os("LARP_CARD_HEAP_MB").is_none() {
        assert_eq!(heaps.len(), 3);
    }
    drop(requests);
    assert_eq!(used(&now()), used(&before));
}

fn mapped(device: &ID3D12Device, size: u64) -> ID3D12Resource {
    mapped_type(device, size, D3D12_HEAP_TYPE_GPU_UPLOAD)
}

fn mapped_type(device: &ID3D12Device, size: u64, kind: D3D12_HEAP_TYPE) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: kind,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: single-device committed resource, kept alive while mapped.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                if kind == D3D12_HEAP_TYPE_UPLOAD {
                    D3D12_RESOURCE_STATE_GENERIC_READ
                } else {
                    D3D12_RESOURCE_STATE_COMMON
                },
                None,
                &mut buffer,
            )
            .unwrap();
        let b = buffer.unwrap();
        let mut data = std::ptr::null_mut();
        b.Map(0, None, Some(&mut data)).unwrap();
        assert!(!data.is_null());
        std::hint::black_box(b.GetGPUVirtualAddress());
        b
    }
}

#[test]
fn pressure_overflow_is_bounded_and_can_fully_drain() {
    assert_eq!(spill_limit(true, false), 96 << 20);
    for (pressure, critical) in [(true, true), (false, true), (false, false)] {
        assert_eq!(spill_limit(pressure, critical), 0);
    }
    let mut system = Spare::new();
    let mut blocks = vec![(0u32, SCRATCH_CHUNK); 32];
    blocks.extend(vec![(0, SCRATCH_FIRST); 240]);
    system.give(&mut blocks, SPILL_MAX);
    assert_eq!(system.bytes, SPILL_MAX);
    assert_eq!(system.full.len(), 20);
    assert_eq!(system.first.len(), 64);
    let mut bytes = 0;
    while let Some((_, size)) = system.shrink(0) {
        bytes += size;
    }
    assert_eq!(bytes, SPILL_MAX);
    assert_eq!(system.bytes, 0);
    system.give(&mut blocks, 0);
    assert_eq!(system.bytes, 0);
}

// Model repeated 100 MiB batches under the 64 MiB GPU reserve policy.
// Each run starts with exactly the same prewarmed local resources.
#[test]
#[ignore = "isolated D3D12 GPU_UPLOAD and UPLOAD recycling benchmark"]
fn scratch_pressure_burst() {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: the device owns no command queues or outstanding work.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.unwrap();
    let d = device.unwrap();
    for spill in [false, true, true, false] {
        let mut local = Spare::new();
        let mut system = Spare::new();
        let mut made = [0; 2];
        let mut samples = Vec::new();
        for batch in 0..14 {
            let start = Instant::now();
            let mut active = Vec::new();
            let mut overflow = Vec::new();
            for i in 0..160 {
                let size = if i < 144 {
                    SCRATCH_FIRST
                } else {
                    SCRATCH_CHUNK
                };
                if let Some(b) = local.take(size) {
                    active.push((b, size));
                } else if spill && batch > 0 {
                    let b = system.take(size).unwrap_or_else(|| {
                        made[1] += usize::from(batch >= 2);
                        mapped_type(&d, size, D3D12_HEAP_TYPE_UPLOAD)
                    });
                    overflow.push((b, size));
                } else {
                    made[0] += usize::from(batch >= 2);
                    active.push((mapped(&d, size), size));
                }
            }
            local.give(&mut active, SPARE_TIGHT);
            system.give(&mut overflow, spill_limit(true, false));
            drop((active, overflow));
            assert!(local.bytes <= SPARE_TIGHT && system.bytes <= SPILL_MAX);
            if batch >= 2 {
                samples.push(start.elapsed().as_secs_f64() * 1e6);
            }
        }
        samples.sort_by(f64::total_cmp);
        println!(
            "pressure 100 MiB spill={spill} gpu_new={} ram_new={} gpu_keep_MiB={} ram_keep_MiB={} median_us={:.2}",
            made[0],
            made[1],
            local.bytes >> 20,
            system.bytes >> 20,
            (samples[5] + samples[6]) / 2.
        );
        if spill {
            assert_eq!(made, [0, 0]);
        } else {
            assert!(made[0] > 0);
        }
    }
}

fn run(device: &ID3D12Device, old: bool, small: usize, large: usize) -> (usize, f64) {
    let mut spare = Spare::new();
    let mut active = Vec::with_capacity(small + large);
    let mut samples = Vec::new();
    let mut made = 0;
    // Each batch borrows both sizes before any can be recycled. Alternate
    // the return order and exclude the first two cold batches.
    for batch in 0..14 {
        let start = Instant::now();
        for i in 0..small + large {
            let size = if i < small {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let b = spare.take(size).unwrap_or_else(|| {
                if batch >= 2 {
                    made += 1;
                }
                mapped(device, size)
            });
            active.push((b, size));
        }
        if batch % 2 == 0 {
            active.reverse();
        }
        if old {
            for (b, size) in active.drain(..) {
                if spare.bytes + size <= 64 << 20 {
                    spare.bytes += size;
                    if size == SCRATCH_FIRST {
                        spare.first.push(b);
                    } else {
                        spare.full.push(b);
                    }
                }
            }
        } else {
            spare.give(&mut active, 128 << 20);
            active.clear();
        }
        if batch >= 2 {
            samples.push(start.elapsed().as_secs_f64() * 1e6);
        }
    }
    samples.sort_by(f64::total_cmp);
    (made, (samples[5] + samples[6]) / 2.0)
}

#[test]
#[ignore = "manual benchmark, requires a GPU_UPLOAD capable D3D12 device"]
fn scratch_gpu_upload_burst() {
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: D3D12 writes a new interface to the empty output slot.
    unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.unwrap();
    let device = device.unwrap();
    for (small, large) in [(96, 8), (144, 16), (192, 18)] {
        let mib = small / 4 + large * 4;
        for old in [true, false, false, true] {
            let (made, us) = run(&device, old, small, large);
            println!("scratch {mib} MiB old={old} allocations/12={made} median_us={us:.2}");
            if old && mib > 64 {
                assert!(made > 0);
            } else {
                assert_eq!(made, 0);
            }
        }
    }
}
