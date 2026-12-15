//! Final DXIL admission after all translator, replacement and paired-PSO choices.
//! No filesystem reads, recompilation, or lookup on the draw path. A manifest
//! entry is trusted for semantics only after offline verification by its author.
//! Here we enforce byte identity of the input and the host-visible interface.
use larp_shader::{Container, DxilProgram, FourCC, ShaderKind};
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};

#[path = "ridge_wave6.rs"]
mod wave6;

struct Pair {
    stage: &'static str,
    id: &'static str,
    base: &'static [u8],
    opt: &'static [u8],
}

#[allow(unused_macros)]
macro_rules! pair {
    ($stage:literal, $id:literal) => {
        Pair {
            stage: $stage,
            id: $id,
            base: include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../profiles/ridge/final/",
                $id,
                ".base.dxil"
            )),
            opt: include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../profiles/ridge/final/",
                $id,
                ".opt.dxil"
            )),
        }
    };
}

static PAIRS: &[Pair] = include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../profiles/ridge/final/pairs.rs"
));

pub(super) fn parse(bytes: &[u8]) -> Option<(Container<'_>, DxilProgram<'_>)> {
    let c = Container::parse(bytes).ok()?;
    if c.size != bytes.len()
        || c.part(FourCC::PSV0)?.data.is_empty()
        || c.part(FourCC::SFI0)?.data.len() != 8
    {
        return None;
    }
    let mut end = 32 + 4 * c.parts.len();
    let mut tags = HashSet::new();
    for p in &c.parts {
        if p.offset < end || !tags.insert(p.fourcc) {
            return None;
        }
        end = p.offset + 8 + p.data.len();
    }
    let part = c.part(FourCC::DXIL)?.data;
    let dx = DxilProgram::parse(part).ok()?;
    if !dx.prefix.is_empty() || !dx.trailer.is_empty() || dx.bitcode.len() + 24 != part.len() {
        return None;
    }
    Some((c, dx))
}

fn compatible(stage: &str, before: &[u8], after: &[u8]) -> bool {
    let (Some((a, x)), Some((b, y))) = (parse(before), parse(after)) else {
        return false;
    };
    if !matches!(
        (stage, x.kind),
        ("mesh", ShaderKind::Mesh)
            | ("pixel", ShaderKind::Pixel)
            | ("vertex", ShaderKind::Vertex)
            | ("compute", ShaderKind::Compute)
    ) || a.version != b.version
        || x.kind != y.kind
        || x.shader_model != y.shader_model
        || x.dxil_version != y.dxil_version
        || x.bitcode == y.bitcode
    {
        return false;
    }
    // Signatures (including per-primitive data), resources, feature flags,
    // embedded root signatures and unknown parts must match in both directions.
    let contract = |tag: FourCC| {
        !matches!(
            tag,
            FourCC::HASH | FourCC::STAT | FourCC::ILDB | FourCC::ILDN | FourCC::DXIL
        )
    };
    a.parts
        .iter()
        .all(|p| !contract(p.fourcc) || b.part(p.fourcc).is_some_and(|q| p.data == q.data))
        && b.parts
            .iter()
            .all(|p| !contract(p.fourcc) || a.part(p.fourcc).is_some())
}

struct Entry {
    pair: &'static Pair,
    code: OnceLock<Arc<[u8]>>,
}

#[derive(Default)]
struct Trace {
    seen: HashSet<(&'static str, String, &'static str, bool, bool)>,
    hits: usize,
    applied: usize,
}

struct Index {
    enabled: bool,
    trace: Option<Mutex<Trace>>,
    // Stage and size filter candidates; equality is never inferred
    // from the title hash, DXBC digest, a pointer or a truncated key.
    by_input: HashMap<(&'static str, usize), Vec<Entry>>,
}

impl Index {
    fn build(pairs: &'static [Pair], enabled: bool, trace: bool) -> Self {
        let mut this = Self {
            enabled,
            trace: trace.then(Mutex::default),
            by_input: HashMap::new(),
        };
        for p in pairs {
            if !compatible(p.stage, p.base, p.opt)
                || pairs
                    .iter()
                    .any(|q| q.stage == p.stage && q.base == p.base && q.opt != p.opt)
            {
                tracing::warn!(
                    id = p.id,
                    stage = p.stage,
                    "ridge_final invalid or conflicting pair"
                );
                continue;
            }
            this.by_input
                .entry((p.stage, p.base.len()))
                .or_default()
                .push(Entry {
                    pair: p,
                    code: OnceLock::new(),
                });
        }
        this
    }

    fn lookup(&self, stage: &'static str, bytes: &[u8]) -> Option<&Entry> {
        self.by_input
            .get(&(stage, bytes.len()))?
            .iter()
            .find(|e| e.pair.base == bytes)
    }
}

fn index() -> Option<&'static Index> {
    static INDEX: OnceLock<Option<Index>> = OnceLock::new();
    INDEX
        .get_or_init(|| {
            let flag = |name| std::env::var(name).as_deref() == Ok("1");
            let enabled = flag("LARP_RIDGE_FINAL");
            let trace = flag("LARP_RIDGE_TRACE");
            (enabled || trace).then(|| Index::build(PAIRS, enabled, trace))
        })
        .as_ref()
}

// Keep the original root layout and shader-cache entry. The PSO cache hashes
// the selected module. A different translator build must opt in separately.
const SUN_ID: &str = "65de113e23fa4fdd";
const SUN_INPUT: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/65de113e23fa4fdd.phase-base.dxil");
const SUN_STABLE: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/65de113e23fa4fdd.phase.dxil");

// Resolve a missing far-surface sample only with unanimous depth-matched
// lit neighbours. Preserve the alternating low-resolution depth pattern.
const DEPTH_ID: &str = "ab5455fc6abb804f";
const DEPTH_INPUT: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/ab5455fc6abb804f.depth-base.dxil");
const DEPTH_STABLE: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/ab5455fc6abb804f.depth.dxil");

// Average complementary angular/radial samples before checkerboard reconstruction.
// Only the two later inner rings use shifted full-resolution depth footprints.
const BENT_ID: &str = "117143a278e9a631";
const BENT_INPUT: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/117143a278e9a631.bent-base.dxil");
const BENT_STABLE: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/117143a278e9a631.bent.dxil");

// Keep the budget pass upstream of the bin counters and the indirect lists.
// All of these passes must agree on which rays are live.
const RAY_ID: &str = "03e3e26783a5799b";
const RAY_INPUT: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/03e3e26783a5799b.budget-base.dxil");
const RAY_CHECKER: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/03e3e26783a5799b.budget.dxil");
const RAY_INPUT_2: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/03e3e26783a5799b.budget-11316-base.dxil");
const RAY_CHECKER_2: &[u8] = include_bytes!("../../../../profiles/ridge/compute2/03e3e26783a5799b.budget-11316.dxil");

fn reflection_budget(bytes: &[u8]) -> Option<Arc<[u8]>> {
    static MODULE: OnceLock<Option<Arc<[u8]>>> = OnceLock::new();
    static MODULE_2: OnceLock<Option<Arc<[u8]>>> = OnceLock::new();
    static MISS: OnceLock<()> = OnceLock::new();
    let (module, checker) = if bytes == RAY_INPUT_2 {
        (&MODULE_2, RAY_CHECKER_2)
    } else if bytes == RAY_INPUT {
        (&MODULE, RAY_CHECKER)
    } else {
        MISS.get_or_init(|| tracing::info!(hash = RAY_ID, bytes = bytes.len(), digest = %blake3::hash(bytes), "Ridge ray budget: unknown input, keeping original"));
        return None;
    };
    module.get_or_init(|| {
        if !compatible("compute", bytes, checker) {
            tracing::warn!(hash = RAY_ID, "Ridge ray budget: incompatible interface");
            return None;
        }
        tracing::info!(hash = RAY_ID, input = bytes.len(), bytes = checker.len(), "Ridge ray budget: opaque checker selected");
        Some(Arc::from(checker))
    }).clone()
}

fn stable_shadow(id: &str, bytes: &[u8]) -> Option<Arc<[u8]>> {
    static SUN: OnceLock<Option<Arc<[u8]>>> = OnceLock::new();
    static DEPTH: OnceLock<Option<Arc<[u8]>>> = OnceLock::new();
    static SUN_MISS: OnceLock<()> = OnceLock::new();
    static DEPTH_MISS: OnceLock<()> = OnceLock::new();
    static BENT: OnceLock<Option<Arc<[u8]>>> = OnceLock::new();
    static BENT_MISS: OnceLock<()> = OnceLock::new();
    let (input, output, module, miss) = match id {
        SUN_ID => (SUN_INPUT, SUN_STABLE, &SUN, &SUN_MISS),
        DEPTH_ID => (DEPTH_INPUT, DEPTH_STABLE, &DEPTH, &DEPTH_MISS),
        BENT_ID => (BENT_INPUT, BENT_STABLE, &BENT, &BENT_MISS),
        _ => return None,
    };
    if bytes != input {
        miss.get_or_init(|| tracing::info!(hash = id, bytes = bytes.len(), "Ridge shadow: unknown translation, keeping original"));
        return None;
    }
    module.get_or_init(|| {
        if !compatible("compute", input, output) {
            tracing::warn!(hash = id, "Ridge shadow: incompatible shader interface");
            return None;
        }
        tracing::info!(hash = id, bytes = output.len(), "Ridge shadow: selected");
        Some(Arc::from(output))
    }).clone()
}

#[cfg(test)]
thread_local! {
    static SHADOW_SELECTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) fn select(
    stage: &'static str,
    hash: &str,
    origin: &'static str,
    bytes: &[u8],
    quad: bool,
    fallback: bool,
) -> Option<Arc<[u8]>> {
    // Both warm-cache replay and live creation reach this point with the
    // actual host DXIL. The PSO key is derived from the returned bytes.
    if hash == RAY_ID && stage == "compute" && origin == "native" && !quad && !fallback
        && let Some(code) = reflection_budget(bytes)
    {
        return Some(code);
    }
    if matches!(hash, SUN_ID | DEPTH_ID | BENT_ID) && stage == "compute" && origin == "native" && !quad && !fallback
        && let Some(code) = stable_shadow(hash, bytes)
    {
        #[cfg(test)]
        SHADOW_SELECTED.set(true);
        return Some(code);
    }
    let wave = wave6::select(stage, hash, origin, bytes, quad, fallback);
    #[cfg(test)]
    super::super::ridge6_device_test::observe_wave(hash, wave.as_deref(), fallback);
    if let Some(code) = wave {
        return Some(code);
    }
    let index = index()?;
    let found = index.lookup(stage, bytes);
    let code = found
        .filter(|_| index.enabled && !quad && !fallback)
        .map(|e| e.code.get_or_init(|| Arc::from(e.pair.opt)).clone());
    if let Some(trace) = &index.trace {
        let mut counts = trace.lock().unwrap_or_else(|e| e.into_inner());
        if counts
            .seen
            .insert((stage, hash.to_owned(), origin, quad, fallback))
        {
            counts.hits += usize::from(found.is_some());
            counts.applied += usize::from(code.is_some());
            tracing::info!(
                hash,
                stage,
                origin,
                quad,
                fallback,
                hit = found.is_some(),
                applied = code.is_some(),
                variant = found.map_or("-", |e| e.pair.id),
                seen = counts.seen.len(),
                hits = counts.hits,
                selected = counts.applied,
                "ridge_final"
            );
        }
    }
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ray_budget_exact_contract() {
        for (input, checker) in [(RAY_INPUT, RAY_CHECKER), (RAY_INPUT_2, RAY_CHECKER_2)] {
            assert_eq!(select("compute", RAY_ID, "native", input, false, false).as_deref(), Some(checker));
            assert!(select("compute", RAY_ID, "replacement", input, false, false).is_none());
            assert!(select("compute", RAY_ID, "native", input, true, false).is_none());
            assert!(select("compute", RAY_ID, "native", input, false, true).is_none());
            assert!(select("compute", RAY_ID, "native", checker, false, false).is_none());
            let mut changed = input.to_vec();
            changed[4] ^= 1;
            assert!(reflection_budget(&changed).is_none());
        }
    }

    #[test]
    #[ignore = "isolated process with Ridge launcher settings and a local F8 source packet"]
    fn ray_budget_from_f8_source() {
        let source = std::fs::read("fixture-03e3e26783a5799b.bin").unwrap();
        assert_eq!(&blake3::hash(&source).to_hex()[..16], RAY_ID);
        larp_shader::emit::set_host_nvidia(true);
        larp_shader::emit::set_host_max_wave(32);
        larp_shader::emit::enable_auto_lane_pairs(false, true, 32, |_, _, _, _| {});
        larp_shader::emit::set_view_heap_limit(999_999);
        larp_shader::emit::set_view_title_limit(606_782);
        let shader = larp_shader::emit::translate(&source).unwrap();
        let code = select("compute", RAY_ID, "native", &shader.dxil, false, false)
            .unwrap_or_else(|| panic!("unmatched translation: {} bytes, {}", shader.dxil.len(), blake3::hash(&shader.dxil)));
        eprintln!("F8 ray budget {} -> {} bytes", shader.dxil.len(), code.len());
        assert_eq!(code.as_ref(), RAY_CHECKER_2);
    }
    #[test]
    fn ridge_phase_exact_contract() {
        assert_eq!(select("compute", BENT_ID, "native", BENT_INPUT, false, false).as_deref(), Some(BENT_STABLE));
        assert!(select("compute", BENT_ID, "native", BENT_STABLE, false, false).is_none());
        assert!(select("compute", BENT_ID, "replacement", BENT_INPUT, false, false).is_none());
        assert!(select("compute", BENT_ID, "native", BENT_INPUT, true, false).is_none());
        assert!(select("compute", BENT_ID, "native", BENT_INPUT, false, true).is_none());
        assert_eq!(stable_shadow(DEPTH_ID, DEPTH_INPUT).as_deref(), Some(DEPTH_STABLE));
        assert!(stable_shadow(DEPTH_ID, SUN_INPUT).is_none());
        assert!(select("compute", DEPTH_ID, "native", DEPTH_INPUT, true, false).is_none());
        assert_eq!(stable_shadow(SUN_ID, SUN_INPUT).as_deref(), Some(SUN_STABLE));
        let mut other = SUN_INPUT.to_vec();
        other[4] ^= 1;
        assert!(stable_shadow(SUN_ID, &other).is_none());
        assert!(select("compute", SUN_ID, "native", SUN_INPUT, false, true).is_none());
        assert!(select("compute", SUN_ID, "replacement", SUN_INPUT, false, false).is_none());
    }

    #[test]
    #[ignore = "requires local F8 containers, play-ridge environment and D3D12"]
    fn ridge_phase_device() {
        use crate::pipeline::{host::HostPipeline, shader};
        crate::shader_replace::open().unwrap();
        crate::shader_cache::prepare_host_for_cache().unwrap();
        for id in [BENT_ID, SUN_ID, DEPTH_ID, "34fb51b8a0312e82"] {
            let file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/ridge6/integration").join(format!("fixture-{id}.bin"));
            let s = shader("compute", &std::fs::read(file).unwrap());
            assert_eq!(s.hash, id);
            SHADOW_SELECTED.set(false);
            let p = HostPipeline::new(&[s], None, false).expect("create compute PSO");
            let stage = &p.stages[0];
            assert!(!stage.fallback && !stage.lean);
            if matches!(id, SUN_ID | DEPTH_ID | BENT_ID) {
                assert!(SHADOW_SELECTED.get() && stage.compact.is_none());
            } else {
                let expected: &[u8] = include_bytes!("../../../../profiles/iteration/34fb51b8a0312e82.dxil");
                assert_eq!(stage.shader.probe_bytes().1.as_deref(), Some(expected));
                assert!(stage.compact.is_some());
            }
        }
    }
    #[test]
    fn ridge_final_manifest_checks_both_interfaces_and_exact_inputs() {
        let index = Index::build(PAIRS, true, false);
        for p in PAIRS {
            let got = index
                .lookup(p.stage, p.base)
                .unwrap_or_else(|| panic!("invalid pair {}", p.id));
            assert_eq!(got.pair.opt, p.opt);
            assert!(!compatible("invalid", p.base, p.opt));
            assert!(!compatible(p.stage, p.base, p.base));
            assert!(!compatible(p.stage, p.base, &p.opt[..p.opt.len() - 1]));
            let mut changed = p.base.to_vec();
            changed[4] ^= 1;
            assert!(index.lookup(p.stage, &changed).is_none());
            let mut altered = p.opt.to_vec();
            let at = Container::parse(&altered)
                .unwrap()
                .part(FourCC::PSV0)
                .unwrap()
                .offset
                + 8;
            altered[at] ^= 1;
            assert!(!compatible(p.stage, p.base, &altered));
        }
    }
}
