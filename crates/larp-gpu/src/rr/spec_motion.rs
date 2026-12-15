//! Separate RR motion guide. Never modify the game's opaque motion texture.
use super::*;
use crate::resource::{HostTexture, held_texture, host_copy_made};
use std::sync::{
    Weak,
    atomic::{AtomicBool, Ordering},
};
#[derive(Clone)]
struct Frame {
    id: u64,
    camera: Arc<Camera>,
    keys: [usize; 5],
    sources: Vec<Weak<HostTexture>>,
}
// SAFETY: immutable handles to a D3D12 resource, ordered by the same
// graphics queue as Alpha and RR. Lists retain their own COM references.
struct Camera(ID3D12Resource);
unsafe impl Send for Camera {}
unsafe impl Sync for Camera {}
static FRAME: Mutex<Option<Frame>> = Mutex::new(None);
static DISABLED: AtomicBool = AtomicBool::new(false);
struct Target([u32; 2], ID3D12Resource);
// SAFETY: free-threaded D3D12 resource, ownership protected by TARGET.
unsafe impl Send for Target {}
static TARGET: Mutex<Option<Target>> = Mutex::new(None);
// Bounded diagnostics. Neither queue ordering nor resource publication
// depends on the recorder being enabled.
fn trace(_stage: &'static str) {
    #[cfg(feature = "diagnostics")]
    {
        let frame = crate::queue::presented() + 1;
        if crate::passrec::ridge_recording(frame) {
            tracing::info!("Ridge specular motion frame={frame} stage={_stage}");
        }
    }
}
pub(crate) fn reset() {
    *PHASE.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *FRAME.lock().unwrap_or_else(|e| e.into_inner()) = None;
    *TARGET.lock().unwrap_or_else(|e| e.into_inner()) = None;
}
pub(crate) fn disable() {
    DISABLED.store(true, Ordering::Relaxed);
    tracing::warn!("RR rejected generated motion, restoring hit distance");
}
// Publish on the GPU timeline. CPU recording of RR often precedes Alpha.
// Only binding identities are cached between recordings, never matrices.
pub(crate) fn publish(list: &HostList, words: &[u32], keys: [Option<usize>; 5]) -> Option<()> {
    trace("alpha");
    if list.compute || DISABLED.load(Ordering::Relaxed) {
        return None;
    }
    let id = crate::queue::presented() + 1;
    let raw: [u32; 120] = words.try_into().ok()?;
    let keys = keys.map(|k| k.unwrap_or_default());
    let mut sources = Vec::with_capacity(5);
    for key in keys {
        let held = held_texture(key)?;
        sources.push(Arc::downgrade(&host_copy_made(held.get())?));
    }
    let c = raw.map(f32::from_bits);
    trace("bindings");
    let mv = sources[0].upgrade()?;
    // SAFETY: upgraded Arc pins the resource.
    let d = unsafe { mv.texture.GetDesc() };
    let size = [u32::try_from(d.Width).ok()?, d.Height];
    let jitter = [-c[24] * size[0] as f32 * 0.5, c[25] * size[1] as f32 * 0.5];
    let scale = [c[16], c[21]];
    if !jitter.iter().all(|v| v.abs() <= 0.501) || !scale.iter().all(|v| *v > 0.0) {
        return None;
    }
    let mut constants = [0u32; 20];
    constants[..16].copy_from_slice(&projection(&c, size, scale, jitter, [0.05, 10000.0])?);
    constants[16..].copy_from_slice(&[jitter[0], jitter[1], scale[0], scale[1]].map(f32::to_bits));
    let device = &crate::host::host()?.device;
    trace("projection");
    static WRITE: OnceLock<Result<Made, String>> = OnceLock::new();
    let made = WRITE
        .get_or_init(|| {
            Made::compile_source(device, include_str!("spec_camera.hlsl"))
                .inspect_err(|e| tracing::warn!("RR camera: {e}"))
        })
        .as_ref()
        .ok()?;
    let (heap, slot) = views_slot(list, device).ok()?;
    let mut lock = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let camera = match lock.as_ref() {
        Some(prev)
            if prev.keys == keys && prev.sources.iter().zip(&sources).all(|(a, b)| a.ptr_eq(b)) =>
        {
            prev.camera.clone()
        }
        _ => Arc::new(Camera(
            create_texture(device, [5, 1], DXGI_FORMAT_R32G32B32A32_FLOAT).ok()?,
        )),
    };
    list.keep(&camera.0);
    list.keep(&heap);
    let [before, after] = srv_to_uav_around(&camera.0);
    list.note_gpu_work();
    record_textures(&list.list, &[before]);
    // SAFETY: private slot, five float4s, one group of one thread.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let offset = slot_offset(slot, step);
        device.CreateUnorderedAccessView(
            &camera.0,
            None,
            None,
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + offset,
            },
        );
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&made.root);
        list.list.SetPipelineState(&made.pso);
        list.list
            .SetComputeRoot32BitConstants(0, 20, constants.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + offset as u64,
            },
        );
        list.list.Dispatch(1, 1, 1);
    }
    record_textures(&list.list, &[after]);
    trace("published");
    *lock = Some(Frame {
        id,
        camera,
        keys,
        sources,
    });
    Some(())
}

// Invert the current unjittered X,Y,W basis and compose with previous clip.
// The last component of each row is translation, multiplied by inverse view Z.
fn projection(
    c: &[f32; 120],
    size: [u32; 2],
    scale: [f32; 2],
    jitter: [f32; 2],
    planes: [f32; 2],
) -> Option<[u32; 16]> {
    let [w, h] = size.map(|x| x as f32);
    let n = planes[0].min(planes[1]);
    let f = planes[0].max(planes[1]);
    if !c[88..]
        .iter()
        .chain(planes.iter())
        .chain(jitter.iter())
        .chain(scale.iter())
        .all(|v| v.is_finite())
        || !(n > 0.0
            && f > n
            && (c[30] - n * f / (f - n)).abs() < 0.001 * n
            && (c[24] * w * 0.5 + jitter[0]).abs() < 0.003
            && (c[25] * h * 0.5 - jitter[1]).abs() < 0.003
            && (c[16] - scale[0]).abs() < 0.001
            && (c[21] - scale[1]).abs() < 0.001
            && c[100].abs() + c[101].abs() + c[103].abs() < 0.001)
    {
        return None;
    }
    let col = |k: usize| [c[k], c[k + 4], c[k + 8]];
    let dot = |a: [f32; 3], b: [f32; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let cross = |a: [f32; 3], b: [f32; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let (x, y, z) = (col(88), col(89), col(91));
    let adj = [cross(y, z), cross(z, x), cross(x, y)];
    let det = dot(x, adj[0]);
    if det.abs() < 1e-5
        || (dot(z, z) - 1.0).abs() > 0.001
        || (dot(col(107), col(107)) - 1.0).abs() > 0.001
    {
        return None;
    }
    let mut p = [0f32; 16];
    p[..4].copy_from_slice(&[w, h, n * f / (f - n), n / (f - n)]);
    for (i, k) in [0, 1, 3].into_iter().enumerate() {
        for j in 0..3 {
            p[4 + i * 4 + j] = dot(adj[j], col(104 + k)) / det;
        }
        p[7 + i * 4] = c[116 + k];
    }
    p.iter().all(|v| v.is_finite()).then(|| p.map(f32::to_bits))
}

// Capture the sparse mask while t1+2 and t1+6 are live. Reading the
// title's transient SRVs again at the NGX dispatch can hit a later alias.
// The GPU tag is authoritative. The CPU frame only bounds the lookup
// when command lists have been recorded out of order.
static PHASE: Mutex<Option<(u64, Target)>> = Mutex::new(None);

fn phase_srv(format: DXGI_FORMAT) -> D3D12_SHADER_RESOURCE_VIEW_DESC {
    D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
            Texture2D: D3D12_TEX2D_SRV {
                MipLevels: 1,
                ..Default::default()
            },
        },
    }
}

pub(crate) fn publish_phase(list: &HostList, tag: &[u32], keys: [Option<usize>; 2]) -> Option<()> {
    if list.compute || DISABLED.load(Ordering::Relaxed) || super::super::hit_off() {
        return None;
    }
    let [jx, jy] = <[u32; 2]>::try_from(tag).ok()?.map(f32::from_bits);
    let [ray_key, mask_key] = keys;
    let ray_held = held_texture(ray_key?)?;
    let mask_held = held_texture(mask_key?)?;
    let rays = host_copy_made(ray_held.get())?;
    let mask = host_copy_made(mask_held.get())?;
    // SAFETY: the two HostTexture Arcs retain the textures of this dispatch.
    let (a, b) = unsafe { (rays.texture.GetDesc(), mask.texture.GetDesc()) };
    let size = [u32::try_from(a.Width).ok()?, a.Height];
    if [a, b].iter().any(|d| {
        d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || d.DepthOrArraySize != 1
            || d.SampleDesc.Count != 1
            || d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
    }) || a.Format != DXGI_FORMAT_R16G16B16A16_FLOAT
        || b.Format != DXGI_FORMAT_R32_UINT
        || a.Width != 2 * b.Width
        || a.Height != 2 * b.Height
        || b.Width < 3
        || b.Height == 0
    {
        return None;
    }
    // The phase pass samples both resources. Keep the same state guard
    // even when F8 recording is compiled out.
    if [&rays, &mask]
        .iter()
        .any(|v| list.last_use(v).is_some_and(|s| s & 0x40 == 0))
    {
        return None;
    }
    let dims = [size[0] / 2, size[1] / 2];
    let jitter = [-jx * dims[0] as f32, jy * dims[1] as f32];
    if !jitter.iter().all(|v| v.abs() <= 0.501) {
        return None;
    }
    let words = [dims[0], dims[1], jitter[0].to_bits(), jitter[1].to_bits()];
    let device = &crate::host::host()?.device;
    static PACK: OnceLock<Result<Made, String>> = OnceLock::new();
    let made = PACK
        .get_or_init(|| {
            Made::compile_source(device, include_str!("spec_phase.hlsl"))
                .inspect_err(|e| tracing::warn!("RR reflection phase: {e}"))
        })
        .as_ref()
        .ok()?;
    let (heap, slot) = views_slot(list, device).ok()?;
    let id = crate::queue::presented() + 1;
    let output = {
        let mut guard = PHASE.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|(_, t)| t.0 != size) {
            let resource =
                create_texture(device, [dims[0], dims[1] + 1], DXGI_FORMAT_R32_UINT).ok()?;
            *guard = Some((id, Target(size, resource)));
        }
        let (seen, t) = guard.as_mut()?;
        *seen = id;
        t.1.clone()
    };
    list.uses(ray_held.get(), &rays, 0x40);
    list.uses(mask_held.get(), &mask, 0x40);
    list.keep(&rays.texture);
    list.keep(&mask.texture);
    list.keep(&output);
    list.keep(&heap);
    let [before, after] = srv_to_uav_around(&output);
    list.note_gpu_work();
    record_textures(&list.list, &[before]);
    // SAFETY: both sources are SRVs on this same graphics list. The
    // private target and descriptor slot are retained until completion.
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let offset = slot_offset(slot, step);
        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr + offset;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + i * step,
        };
        device.CreateShaderResourceView(&rays.texture, Some(&phase_srv(a.Format)), at(0));
        device.CreateShaderResourceView(&mask.texture, Some(&phase_srv(b.Format)), at(1));
        device.CreateUnorderedAccessView(&output, None, None, at(2));
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&made.root);
        list.list.SetPipelineState(&made.pso);
        list.list
            .SetComputeRoot32BitConstants(0, 4, words.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(
            1,
            D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + offset as u64,
            },
        );
        list.list
            .Dispatch(dims[0].div_ceil(8), dims[1].div_ceil(8), 1);
    }
    record_textures(&list.list, &[after]);
    trace("phase_saved");
    Some(())
}

pub(crate) fn record(
    list: &HostList,
    guides: &mut super::super::Guides,
    size: [u32; 2],
    ids: [usize; 2],
    jitter: [f32; 2],
    planes: [f32; 2],
) -> Option<ID3D12Resource> {
    trace("rr");
    if list.compute || DISABLED.load(Ordering::Relaxed)
        || !guides.converted
        || guides.specular_mv.is_some()
        || size.iter().any(|v| *v < 2 || *v % 2 != 0)
    {
        return None;
    }
    let hit = guides.hit.as_ref()?;
    trace("hit");
    let frame = FRAME.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    if frame.id.abs_diff(crate::queue::presented() + 1) > 1 || frame.keys[..2] != ids {
        return None;
    }
    if planes != [10000.0, 0.05] && planes != [0.05, 10000.0] {
        return None;
    }
    let phase = PHASE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .filter(|(id, t)| t.0 == size && id.abs_diff(crate::queue::presented() + 1) <= 1)
        .map(|(_, t)| t.1.clone());
    if let Some(texture) = phase.as_ref() {
        list.keep(texture);
        trace("phase_bound");
    }

    let scale = guides.view?.scale;
    trace("matched");
    let words = [
        size[0] as f32,
        size[1] as f32,
        jitter[0],
        jitter[1],
        scale[0],
        scale[1],
        if phase.is_some() { 1.0 } else { 0.0 },
        0.,
    ]
    .map(f32::to_bits);
    let mut inputs = Vec::with_capacity(5);
    for (key, weak) in frame.keys.into_iter().zip(frame.sources) {
        let held = held_texture(key)?;
        let copy = host_copy_made(held.get())?;
        if !Arc::ptr_eq(&copy, &weak.upgrade()?)
            || list.last_use(&copy).is_some_and(|s| s & 0x40 == 0)
        {
            return None;
        }
        inputs.push((held, copy));
    }
    let tex = |i: usize| &inputs[i].1.texture;
    trace("retained");
    let textures = [tex(0), tex(1), hit, tex(2), tex(3), tex(4)];
    let mut formats = [
        DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32G8X24_TYPELESS,
        HIT_FORMAT,
        DXGI_FORMAT_R32G32_FLOAT,
        DXGI_FORMAT_R16G16_FLOAT,
        DXGI_FORMAT_R32_UINT,
    ];
    for (i, r) in textures.iter().enumerate() {
        // SAFETY: retained host copies or guide output.
        let d = unsafe { r.GetDesc() };
        let [w, h] = if i < 4 { size } else { size.map(|x| x / 2) };
        if i == 3 && d.Format == DXGI_FORMAT_R32G32_UINT {
            formats[i] = d.Format;
        }
        if d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
            || d.Width != u64::from(w)
            || d.Height != h
            || d.DepthOrArraySize != 1
            || d.SampleDesc.Count != 1
            || d.Flags.contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
            || d.Format != formats[i]
        {
            #[cfg(feature = "diagnostics")]
            if crate::passrec::ridge_recording(crate::queue::presented() + 1) {
                tracing::info!("Ridge specular motion rejected t{i} actual={d:?} expected={w}x{h} {:?}", formats[i]);
            }
            return None;
        }
    }
    formats[1] = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
    trace("formats");
    let device = &crate::host::host()?.device;
    static PSO: [OnceLock<Result<Made, String>>; 2] = [const { OnceLock::new() }; 2];
    let uint_layers = formats[3] == DXGI_FORMAT_R32G32_UINT;
    let made = PSO[usize::from(uint_layers)]
        .get_or_init(|| {
            let source = if uint_layers {
                concat!("#define LAYERS_UINT 1\n", include_str!("spec_motion.hlsl"))
            } else {
                include_str!("spec_motion.hlsl")
            };
            Made::compile_source(device, source)
                .inspect_err(|e| tracing::warn!("RR motion: {e}"))
        })
        .as_ref()
        .ok()?;
    let output = {
        let mut guard = TARGET.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_none_or(|t| t.0 != size) {
            *guard = Some(Target(
                size,
                create_texture(device, size, DXGI_FORMAT_R16G16_FLOAT).ok()?,
            ));
        }
        guard.as_ref()?.1.clone()
    };
    let (heap, slot) = views_slot(list, device).ok()?;
    for (held, copy) in &inputs {
        list.uses(held.get(), copy, 0x40);
        list.keep(&copy.texture);
    }
    list.keep(&output);
    list.keep(&frame.camera.0);
    list.keep(&heap);
    let [before, after] = srv_to_uav_around(&output);
    list.note_gpu_work();
    record_textures(&list.list, &[before]);
    // SAFETY: eight checked SRVs and one UAV occupy a reserved 11-view slot.
    unsafe {
        let offset_step = device
            .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
            as usize;
        let offset = slot_offset(slot, offset_step);
        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr + offset;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE {
            ptr: start + i * offset_step,
        };
        for (i, r) in textures.into_iter().enumerate() {
            let srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: formats[i],
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV {
                        MipLevels: 1,
                        ..Default::default()
                    },
                },
            };
            device.CreateShaderResourceView(r, Some(&srv), at(i));
        }
        device.CreateShaderResourceView(&frame.camera.0, None, at(6));
        device.CreateShaderResourceView(
            phase.as_ref(),
            Some(&phase_srv(DXGI_FORMAT_R32_UINT)),
            at(7),
        );
        device.CreateUnorderedAccessView(&output, None, None, at(8));
        let table = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + offset as u64,
        };
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&made.root);
        list.list.SetPipelineState(&made.pso);
        list.list
            .SetComputeRoot32BitConstants(0, 8, words.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, table);
        list.list
            .Dispatch(size[0].div_ceil(8), size[1].div_ceil(8), 1);
    }
    record_textures(&list.list, &[after]);
    guides._held.extend(inputs.into_iter().map(|(h, _)| h));
    Some(output)
}
