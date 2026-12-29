//! Reading weights out of a single-file checkpoint and LoRA files, memory-mapped.
//!
//! A `Source` hands a model its weights by the model's own names, cast to the dtype ComfyUI
//! keeps them in, with every LoRA folded in the way ComfyUI's server patches them (DynamicVRAM):
//! in the dtype the model computes in, `(strength * alpha/rank) * (up @ down)` added per LoRA in
//! order, each step rounded to that dtype. `Patching` asks for the classic ModelPatcher's fold
//! instead, and for hook LoRAs over it.

use anyhow::{bail, Context, Result};
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

mod buffers;
mod prefetch;
pub(crate) use prefetch::Prefetch;

pub struct File {
    st: MmapedSafetensors,
    pub path: PathBuf,
    names: HashSet<String>,
    used: RefCell<HashSet<String>>,
    /// the file again, to read weights from with pread (File::upload), and where each tensor's
    /// bytes are in it; None when the header could not be read that way (the mapping serves)
    direct: Option<(std::fs::File, HashMap<String, (u64, u64)>)>,
    /// Optional raw bytes private to this engine. All LoRA folding still
    /// happens after upload, using the current graph's stack.
    cached: Option<CachedCheckpoint>,
}

struct CachedCheckpoint {
    data: memmap2::Mmap,
    source: std::fs::Metadata,
}

impl CachedCheckpoint {
    /// A new GPU session must not reuse an old file handle after the
    /// checkpoint was replaced, changed or removed while offloaded.
    fn current(&self, path: &Path, limit: usize) -> bool {
        use std::os::unix::fs::MetadataExt;
        let old = &self.source;
        self.data.len() <= limit
            && path.metadata().is_ok_and(|m| {
                m.dev() == old.dev()
                    && m.ino() == old.ino()
                    && m.len() == old.len()
                    && m.mtime() == old.mtime()
                    && m.mtime_nsec() == old.mtime_nsec()
                    && m.ctime() == old.ctime()
                    && m.ctime_nsec() == old.ctime_nsec()
            })
    }
}

#[cfg(target_os = "linux")]
impl Drop for CachedCheckpoint {
    fn drop(&mut self) {
        discard_checkpoint(&mut self.data);
    }
}

/// RUSTYUI_MMAP_LOAD=1: weights go to the card from the memory-mapped file as before (the driver
/// stages them from pageable memory, each of CLIP-G's q, k and v holding all of its fused in_proj)
fn mmap_load() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("RUSTYUI_MMAP_LOAD").is_some_and(|v| v != "0"))
}

/// Each tensor's byte range in a safetensors file, from its header: (8 + header length + begin,
/// 8 + header length + end) for its data_offsets [begin, end)
pub(crate) fn byte_ranges(f: &std::fs::File) -> Result<HashMap<String, (u64, u64)>> {
    use std::os::unix::fs::FileExt;
    let mut n = [0u8; 8];
    f.read_exact_at(&mut n, 0)?;
    let n = u64::from_le_bytes(n);
    anyhow::ensure!(n <= 100_000_000, "a header of {n} bytes");
    let mut header = vec![0u8; n as usize];
    f.read_exact_at(&mut header, 8)?;
    let map: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&header)?;
    let mut out = HashMap::new();
    for (name, t) in map {
        if name == "__metadata__" {
            continue;
        }
        let o = t["data_offsets"].as_array().context("no data_offsets")?;
        let (Some(b), Some(e)) = (o.first().and_then(|v| v.as_u64()), o.get(1).and_then(|v| v.as_u64())) else {
            bail!("{name}: data_offsets {o:?}");
        };
        out.insert(name, (8 + n + b, 8 + n + e));
    }
    Ok(out)
}

/// The byte range and shape of rows [start, start + n) of a tensor stored at `offset`, `len`
/// bytes long, of `shape` (row-major, so its rows are contiguous)
fn cut_rows(offset: u64, len: usize, shape: &mut [usize], start: usize, n: usize) -> Result<(u64, usize)> {
    let Some(&dim0) = shape.first() else { bail!("rows of a scalar") };
    anyhow::ensure!(n > 0 && start + n <= dim0, "rows {start}..{} of {dim0}", start + n);
    let row = len / dim0;
    shape[0] = n;
    Ok((offset + (start * row) as u64, n * row))
}

/// Each reader handles a disjoint contiguous range of the raw checkpoint
/// while the render thread initializes CUDA. Check for cancellation between
/// reads and join every writer before exposing any bytes to the GPU.
fn read_checkpoint(file: &std::fs::File, dst: &mut [u8], prepare: impl FnOnce(), check: fn() -> Result<()>) -> Result<()> {
    use std::os::unix::fs::FileExt;
    const CHUNK: usize = 8 << 20;
    const READERS: usize = 4;
    let part = dst.len().div_ceil(READERS).max(1).next_multiple_of(CHUNK);
    std::thread::scope(|scope| {
        let mut readers = Vec::with_capacity(READERS);
        for (i, range) in dst.chunks_mut(part).enumerate() {
            readers.push(std::thread::Builder::new().name(format!("checkpoint-{i}")).spawn_scoped(scope, move || -> Result<()> {
                for (j, block) in range.chunks_mut(CHUNK).enumerate() {
                    check()?;
                    file.read_exact_at(block, (i * part + j * CHUNK) as u64)?;
                }
                Ok(())
            })?);
        }
        prepare();
        for reader in readers {
            reader.join().map_err(|_| std::io::Error::other("checkpoint read thread failed"))??;
        }
        Ok(())
    })
}

fn fits_checkpoint_cache(bytes: usize, remaining: usize, available: usize) -> bool {
    const SPARE: usize = 16 << 30;
    bytes != 0 && bytes <= remaining && bytes <= available.saturating_sub(SPARE)
}

#[cfg(target_os = "linux")]
fn discard_checkpoint(data: &mut memmap2::Mmap) {
    // Tearing down several GiB of anonymous pages can take longer than
    // releasing the model on CUDA. Split the work at huge-page boundaries.
    const WORKERS: usize = 4;
    const ALIGN: usize = 2 << 20;
    let size = data.len();
    let stride = size / WORKERS / ALIGN * ALIGN;
    if stride < 64 << 20 {
        return;
    }
    let discard = |i| {
        let offset = i * stride;
        let len = if i + 1 == WORKERS { size - offset } else { stride };
        // SAFETY: this is an exclusively owned anonymous copy. All CPU
        // reads into pinned staging buffers have finished. CUDA never
        // receives a pointer into the private mapping itself.
        // The workers discard disjoint ranges and join before unmapping.
        let _ = unsafe { data.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, offset, len) };
    };
    std::thread::scope(|scope| {
        for i in 1..WORKERS {
            // Regular unmapping below handles any spawn or advice failure.
            let _ = std::thread::Builder::new().name("release checkpoint".into()).spawn_scoped(scope, move || discard(i));
        }
        discard(0);
    });
}

impl File {
    pub fn open(path: &Path) -> Result<Rc<File>> {
        Ok(Rc::new(Self::open_inner(path)?))
    }

    fn open_inner(path: &Path) -> Result<File> {
        let st = unsafe { MmapedSafetensors::new(path) }.with_context(|| format!("open {}", path.display()))?;
        let names = st.tensors().into_iter().map(|(n, _)| n).collect();
        let direct = std::fs::File::open(path).map_err(anyhow::Error::from).and_then(|f| Ok((byte_ranges(&f)?, f)));
        let direct = match direct {
            Ok((ranges, f)) => Some((f, ranges)),
            Err(e) => {
                eprintln!("[engine] {}: weights read through the mapping ({e:#})", path.display());
                None
            }
        };
        Ok(File { st, path: path.to_path_buf(), names, used: RefCell::new(HashSet::new()), direct, cached: None })
    }

    pub(crate) fn open_checkpoint(path: &Path, dev: &Device, remaining: usize) -> Result<Rc<File>> {
        let mut file = Self::open_inner(path)?;
        if let Err(error) = file.cache(dev, remaining) {
            if error.is::<crate::progress::Interrupted>() {
                return Err(error);
            }
            eprintln!("[engine] checkpoint cache unavailable, streaming from file: {error:#}");
        }
        Ok(Rc::new(file))
    }

    pub(crate) fn cached_bytes(&self) -> usize {
        self.cached.as_ref().map_or(0, |p| p.data.len())
    }

    pub(crate) fn resume_cached(&mut self, remaining: usize) -> bool {
        self.used.get_mut().clear();
        self.cached.as_ref().is_some_and(|c| c.current(&self.path, remaining))
    }

    /// Hold the raw file, before any dtype conversions or LoRA patches.
    /// A full cache leaves the remaining files on the normal staging path.
    fn cache(&mut self, dev: &Device, remaining: usize) -> Result<()> {
        let (Device::Cuda(device), Some((file, _))) = (dev, &self.direct) else { return Ok(()) };
        if remaining == 0 || mmap_load() || !self.has("model.diffusion_model.input_blocks.0.0.weight") {
            return Ok(());
        }
        let source = file.metadata()?;
        let bytes = usize::try_from(source.len())?;
        if !fits_checkpoint_cache(bytes, remaining, crate::ltx::mem_available()) {
            return Ok(());
        }
        let start = std::time::Instant::now();
        let mut data = memmap2::MmapMut::map_anon(bytes)?;
        read_checkpoint(
            file,
            &mut data,
            || {
                if let Err(e) = crate::kernels::prepare_sdxl(device) {
                    eprintln!("[engine] deferring kernel initialization: {e}");
                }
            },
            crate::progress::check,
        )?;
        self.cached = Some(CachedCheckpoint { data: data.make_read_only()?, source });
        eprintln!("[engine] cached {} MiB of checkpoint in {:.3}s", bytes >> 20, start.elapsed().as_secs_f64());
        Ok(())
    }

    /// The anonymous copies are pageable. File::upload reads them into
    /// separate pinned staging buffers before submitting DMA, so the CPU
    /// can release them while CUDA drains the stream. Keep all mappings
    /// of model files and the staging buffers themselves alive until sync.
    pub(crate) fn release_caches(files: &mut [Self]) -> Option<std::thread::JoinHandle<()>> {
        let copies: Vec<_> = files.iter_mut().filter_map(|f| f.cached.take()).collect();
        if copies.is_empty() {
            return None;
        }
        // On spawn failure the closure and its mappings drop here.
        std::thread::Builder::new().name("checkpoint cleanup".into()).spawn(move || drop(copies)).ok()
    }

    pub fn has(&self, name: &str) -> bool {
        self.names.contains(name)
    }

    pub fn load(&self, name: &str, dev: &Device) -> Result<Tensor> {
        if let Some(t) = self.upload(name, None, dev)? {
            return Ok(t);
        }
        self.st.load(name, dev).with_context(|| format!("{}: {name}", self.path.display()))
    }

    /// Rows [start, start + len) of a tensor (dim 0), on `dev`: only those rows' bytes go to the
    /// card, where the mapping's way loads the whole tensor and narrows it, and the narrowed view
    /// keeps all of it
    pub fn load_rows(&self, name: &str, start: usize, len: usize, dev: &Device) -> Result<Tensor> {
        if let Some(t) = self.upload(name, Some((start, len)), dev)? {
            return Ok(t);
        }
        Ok(self.load(name, dev)?.narrow(0, start, len)?.contiguous()?)
    }

    /// A tensor (or rows of it) read from the file with pread and uploaded through the pinned
    /// buffer (kernels::upload_from): the bytes the mapping holds, so the same tensor. None for
    /// what that does not serve (a CPU load, a dtype it does not take, RUSTYUI_MMAP_LOAD=1).
    fn upload(&self, name: &str, rows: Option<(usize, usize)>, dev: &Device) -> Result<Option<Tensor>> {
        let Some((f, ranges)) = &self.direct else { return Ok(None) };
        if !dev.is_cuda() || mmap_load() {
            return Ok(None);
        }
        let Some(&(b, e)) = ranges.get(name) else { return Ok(None) };
        let view = self.st.get(name).with_context(|| format!("{}: {name}", self.path.display()))?;
        let dtype = match view.dtype() {
            safetensors::Dtype::F16 => DType::F16,
            safetensors::Dtype::BF16 => DType::BF16,
            safetensors::Dtype::F32 => DType::F32,
            safetensors::Dtype::U8 => DType::U8,
            _ => return Ok(None),
        };
        // the header this file was mapped with says the same (a cheap guard against a file
        // replaced on disk since the mapping was made)
        if (e - b) as usize != view.data().len() {
            return Ok(None);
        }
        let mut shape = view.shape().to_vec();
        let (mut offset, mut len) = (b, (e - b) as usize);
        if let Some((start, n)) = rows {
            (offset, len) = cut_rows(offset, len, &mut shape, start, n).with_context(|| format!("{}: {name}", self.path.display()))?;
        }
        let src = match &self.cached {
            Some(cache) => {
                let part =
                    cache.data.get(usize::try_from(offset)?..).and_then(|b| b.get(..len)).context("tensor outside cached checkpoint")?;
                crate::kernels::UploadSrc::Bytes(part)
            }
            None => crate::kernels::UploadSrc::File { file: f, offset, len },
        };
        let t = crate::kernels::upload_from(src, dtype, &shape, dev).with_context(|| format!("{}: {name}", self.path.display()))?;
        Ok(Some(t))
    }

    /// LoRA modules this file has that nothing asked for.
    pub fn unused_modules(&self) -> Vec<String> {
        let used = self.used.borrow();
        let mut out: Vec<String> = self
            .names
            .iter()
            .filter_map(|n| n.strip_suffix(".lora_down.weight"))
            .filter(|m| !used.contains(*m))
            .map(str::to_string)
            .collect();
        out.sort();
        out
    }
}

/// One CreateHookLora: a LoRA with its model and clip strengths. `id` is ComfyUI's hook_ref, which
/// a combine compares hooks by (clones keep it).
#[derive(Clone)]
pub struct WeightHook {
    pub id: u64,
    pub lora: PathBuf,
    pub strength_model: f64,
    /// what a hooked CLIP would patch its text encoders with, which ComfyUI never applies to an
    /// encode (Engine::encode)
    #[allow(dead_code)]
    pub strength_clip: f64,
}

/// ComfyUI's HookGroup (comfy/hooks.py): weight hooks in the order they were added
#[derive(Clone, Default)]
pub struct HookGroup {
    pub hooks: Vec<WeightHook>,
}

impl HookGroup {
    /// A new hook id, as each CreateHookLora run makes a new hook_ref
    pub fn next_id() -> u64 {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.fetch_add(1, Ordering::Relaxed)
    }

    /// clone_and_combine: this group's hooks, then each of `other`'s it does not hold yet
    pub fn combined(&self, other: &HookGroup) -> HookGroup {
        let mut c = self.clone();
        for h in &other.hooks {
            if !c.hooks.iter().any(|x| x.id == h.id) {
                c.hooks.push(h.clone());
            }
        }
        c
    }

    /// The model-side patches it makes: each hook's LoRA with its model strength, in order
    /// (a hook at strength 0 adds nothing to a weight)
    pub fn model_loras(&self) -> Vec<(PathBuf, f64)> {
        self.hooks.iter().filter(|h| h.strength_model != 0.0).map(|h| (h.lora.clone(), h.strength_model)).collect()
    }
}

/// Where a model's weight lives in the file.
pub enum Mapped {
    Key(String),
    /// rows [start, start+len) of a fused tensor (OpenCLIP's in_proj)
    Rows(String, usize, usize),
}

pub struct Source<'a> {
    pub file: &'a File,
    pub map: Box<dyn Fn(&str) -> Mapped + 'a>,
    pub loras: Vec<(Rc<File>, f64)>,
    pub lora_prefix: &'static str,
    /// The dtype the model computes in, which ComfyUI casts a layer to before it patches it: f16
    /// for SDXL's UNet, f32 for the text encoders (their f16 weights cast up)
    pub compute: DType,
    pub dtype: DType,
    pub dev: &'a Device,
    pub patching: Patching<'a>,
}

enum HostWeight {
    Pageable(Tensor),
    Pinned(crate::kernels::PinnedWeight),
}

/// Per-layer layout and projection decisions. They can survive a park and restore
/// of the same weights, never a change of model or LoRAs.
pub(crate) type ShapeChecks = Rc<RefCell<HashMap<(usize, usize, usize), bool>>>;

/// One folded SDXL stack. Other checkpoints and hook loads cannot share it.
pub struct ParkedUnet {
    weights: HashMap<String, HostWeight>,
    shape_checks: RefCell<HashMap<String, ShapeChecks>>,
    pin: bool,
    pub pinned_bytes: usize,
}

impl ParkedUnet {
    pub fn new(pin: bool) -> Self {
        let pin = pin && std::env::var_os("RUSTYUI_NO_PIN").is_none() && crate::ltx::mem_available() >= 21usize << 30;
        Self { weights: HashMap::new(), shape_checks: RefCell::default(), pin, pinned_bytes: 0 }
    }

    fn shape_checks(&self, name: &str) -> ShapeChecks {
        self.shape_checks.borrow_mut().entry(name.to_owned()).or_default().clone()
    }

    fn save(&mut self, name: &str, t: &Tensor) -> Result<()> {
        let t = t.contiguous()?;
        let bytes = t.elem_count() * t.dtype().size_in_bytes();
        // Avoid a page-locked allocation per tiny bias. Keep the total bounded
        // and fall back to ordinary RAM if the driver declines a reservation.
        if self.pin && bytes >= 256 << 10 && self.pinned_bytes + bytes <= 5usize << 30 {
            match crate::kernels::PinnedWeight::save(&t) {
                Ok(weight) => {
                    self.pinned_bytes += bytes;
                    self.weights.insert(name.to_owned(), HostWeight::Pinned(weight));
                    return Ok(());
                }
                Err(e) => {
                    self.pin = false;
                    eprintln!("[engine] using pageable RAM for remaining UNet weights: {e}");
                }
            }
        }
        self.weights.insert(name.to_owned(), HostWeight::Pageable(t.to_device(&Device::Cpu)?.detach()));
        Ok(())
    }

    fn restore(&self, name: &str, dev: &Device) -> Result<Option<Tensor>> {
        Ok(match self.weights.get(name) {
            None => None,
            Some(HostWeight::Pageable(t)) => Some(t.to_device(dev)?),
            Some(HostWeight::Pinned(t)) => Some(t.restore(dev)?),
        })
    }
}

/// How a load patches its weights beyond DynamicVRAM's fold of `loras` (the default: none of this)
#[derive(Default)]
pub struct Patching<'a> {
    #[cfg(feature = "fused-geglu")]
    pub(crate) activation: Option<crate::kernels::projection::Lookup>,
    pub tuned_unet: bool,
    pub(crate) initial: RefCell<buffers::WeightBuffers>,
    /// Fold the LoRAs as the classic ModelPatcher does, which a sampler swaps to when any
    /// conditioning has hooks (CFGGuider.inner_set_conds' non-dynamic delegate, a second copy of
    /// the model loaded from the file): up and down cast to f32, their mm in f32, the product scaled
    /// in f32 and rounded once to the weight's dtype, then added in it (patch_weight_to_device with
    /// lora_compute_dtype, f16 on a CUDA card, and calculate_weight's f32 intermediate)
    pub classic: bool,
    /// Hook LoRAs (CreateHookLora) with their model strengths, in their HookGroup's order, patched
    /// over the folded weight as ModelPatcher.patch_hook_weight_to_device does: the weight cast to
    /// f32, each hook's scaled f32 product added in f32, the sum rounded back to the weight's dtype
    pub hooks: Vec<(Rc<File>, f64)>,
    /// The folded weights a hooked load starts from, by name (a `record` of the hookless load): a
    /// weight no hook touches is that same tensor, so it takes no memory twice
    pub base: Option<&'a RefCell<HashMap<String, Tensor>>>,
    /// Where every weight this load hands out is kept by name, for a later `base`
    pub record: Option<&'a RefCell<HashMap<String, Tensor>>>,
    /// Exact CPU copies of the final, already folded weights for one SDXL stack.
    pub parked: Option<&'a ParkedUnet>,
    pub save_to_host: Option<&'a RefCell<ParkedUnet>>,
}

impl Patching<'_> {
    pub(crate) fn shape_checks(&self, name: &str) -> ShapeChecks {
        if let Some(loaded) = self.parked {
            loaded.shape_checks(name)
        } else if let Some(store) = self.save_to_host {
            store.borrow().shape_checks(name)
        } else {
            ShapeChecks::default()
        }
    }
}

impl Source<'_> {
    fn raw(&self, name: &str) -> Result<Option<Tensor>> {
        match (self.map)(name) {
            Mapped::Key(k) => {
                if !self.file.has(&k) {
                    return Ok(None);
                }
                Ok(Some(self.file.load(&k, self.dev)?))
            }
            Mapped::Rows(k, start, len) => {
                if !self.file.has(&k) {
                    return Ok(None);
                }
                Ok(Some(self.file.load_rows(&k, start, len, self.dev)?))
            }
        }
    }

    pub fn weight_opt(&self, name: &str) -> Result<Option<Tensor>> {
        if let Some(cache) = self.patching.parked {
            // Optional biases absent on the initial load must remain absent.
            return cache.restore(name, self.dev);
        }
        if let Some(base) = self.patching.base {
            let Some(w) = base.borrow().get(name).cloned() else { return Ok(None) };
            return Ok(Some(match name.strip_suffix(".weight") {
                Some(stem) => self.patch_hooks(w, stem)?,
                None => w,
            }));
        }
        let Some(t) = self.raw(name)? else { return Ok(None) };
        let t = t.to_dtype(self.dtype)?;
        let t = match name.strip_suffix(".weight") {
            Some(stem) if !self.loras.is_empty() => self.patch(t, stem)?,
            _ => t,
        };
        if let Some(store) = self.patching.save_to_host {
            store.borrow_mut().save(name, &t)?;
        }
        if let Some(r) = self.patching.record {
            r.borrow_mut().insert(name.to_string(), t.clone());
        }
        // An ordinary restored stack has no temporary LoRA products.
        // Its early return above reloads the already folded weights.
        if self.patching.tuned_unet && !self.patching.classic && self.patching.record.is_none() {
            return Ok(Some(self.patching.initial.borrow_mut().store(t)?));
        }
        Ok(Some(t))
    }

    pub fn weight(&self, name: &str) -> Result<Tensor> {
        match self.weight_opt(name)? {
            Some(t) => Ok(t),
            None => bail!("{}: no weight for {name}", self.file.path.display()),
        }
    }

    /// `w` with the LoRAs patched in as the weight `stem` (its name without ".weight"), for a
    /// weight the model holds in another layout than the file (CLIP-G's text projection)
    pub fn patch_as(&self, w: Tensor, stem: &str) -> Result<Tensor> {
        if self.loras.is_empty() {
            return Ok(w);
        }
        self.patch(w, stem)
    }

    /// Every LoRA module name ComfyUI's key map takes for this weight, in the order it adds them
    /// (comfy/lora.py model_lora_keys_unet: the model's own name, then the diffusers ones); when a
    /// file has more than one, load_lora keeps the last.
    fn lora_modules(&self, stem: &str) -> Vec<String> {
        let mut names = vec![format!("{}{}", self.lora_prefix, stem.replace('.', "_"))];
        if self.lora_prefix == "lora_unet_" {
            names.extend(sdxl_diffusers_stems(stem).iter().map(|d| format!("lora_unet_{}", d.replace('.', "_"))));
        }
        names
    }

    /// A LoRA module's `up @ down` with both cast to `dt` (the mm on torch's GEMM for it), shaped
    /// as the weight, and its alpha / rank
    fn lora_product(&self, lora: &File, module: &str, dt: DType, shape: &candle_core::Shape) -> Result<(Tensor, f64)> {
        if lora.has(&format!("{module}.lora_mid.weight")) || lora.has(&format!("{module}.dora_scale")) {
            bail!("{}: {module} is a LoCon-mid or DoRA module, not read yet", lora.path.display());
        }
        let up = lora.load(&format!("{module}.lora_up.weight"), self.dev)?.to_dtype(dt)?;
        let down = lora.load(&format!("{module}.lora_down.weight"), self.dev)?.to_dtype(dt)?;
        let rank = down.dim(0)?;
        let alpha = if lora.has(&format!("{module}.alpha")) {
            let a = lora.load(&format!("{module}.alpha"), &Device::Cpu)?.to_dtype(DType::F32)?;
            a.flatten_all()?.to_vec1::<f32>()?[0] as f64 / rank as f64
        } else {
            1.0
        };
        let diff = crate::kernels::torch_mm(&up.flatten_from(1)?, &down.flatten_from(1)?)?.reshape(shape)?;
        Ok((diff, alpha))
    }

    fn patch(&self, w: Tensor, stem: &str) -> Result<Tensor> {
        let names = self.lora_modules(stem);
        let ct = self.compute;
        let mut acc: Option<Tensor> = None;
        for (lora, strength) in &self.loras {
            let Some(module) = names.iter().rev().find(|m| lora.has(&format!("{m}.lora_down.weight"))) else {
                continue;
            };
            let diff = if self.patching.classic {
                // the classic ModelPatcher: calculate_weight's f32 intermediate for up, down and
                // `(strength * alpha) * lora_diff`, rounded once to the weight's dtype (.type())
                let (diff, alpha) = self.lora_product(lora, module, DType::F32, w.shape())?;
                (diff * (strength * alpha))?.to_dtype(ct)?
            } else {
                // ComfyUI's DynamicVRAM loader patches a layer when it first casts it (comfy/ops.py
                // resolve_cast_module_with_vbar): LowVramPatch runs calculate_weight with the cast
                // weight's dtype as the intermediate, so up and down go to the compute dtype, their
                // mm runs on torch's GEMM in it, and `weight += ((strength * alpha) * lora_diff)`
                // rounds the product and the sum to it, each through f32 as torch's elementwise
                // kernels do
                let (diff, alpha) = self.lora_product(lora, module, ct, w.shape())?;
                let scale = strength * alpha;
                if scale != 1.0 {
                    (diff.to_dtype(DType::F32)? * scale)?.to_dtype(ct)?
                } else {
                    diff
                }
            };
            let base = match acc.take() {
                Some(a) => a,
                None => w.to_dtype(ct)?,
            };
            acc = Some((base.to_dtype(DType::F32)? + diff.to_dtype(DType::F32)?)?.to_dtype(ct)?);
            lora.used.borrow_mut().insert(module.clone());
        }
        // a patched weight stays in the compute dtype: that is what the layer's first use computes
        // with (the text encoders round it to f16 afterwards, clip::ClipText::settle)
        Ok(acc.unwrap_or(w))
    }

    /// The folded weight `w` with the hook LoRAs patched over it (patch_hook_weight_to_device):
    /// cast to f32, each hook's `(strength * alpha) * (up @ down)` (all f32) added in f32, the sum
    /// rounded once back to `w`'s dtype (stochastic_rounding is a plain cast for f16)
    fn patch_hooks(&self, w: Tensor, stem: &str) -> Result<Tensor> {
        let names = self.lora_modules(stem);
        let mut acc: Option<Tensor> = None;
        for (lora, strength) in &self.patching.hooks {
            let Some(module) = names.iter().rev().find(|m| lora.has(&format!("{m}.lora_down.weight"))) else {
                continue;
            };
            let (diff, alpha) = self.lora_product(lora, module, DType::F32, w.shape())?;
            let base = match acc.take() {
                Some(a) => a,
                None => w.to_dtype(DType::F32)?,
            };
            acc = Some((base + (diff * (strength * alpha))?)?);
            lora.used.borrow_mut().insert(module.clone());
        }
        Ok(match acc {
            Some(a) => a.to_dtype(w.dtype())?,
            None => w,
        })
    }
}

const UNET_MAP_ATTENTIONS: [&str; 6] = ["proj_in.weight", "proj_in.bias", "proj_out.weight", "proj_out.bias", "norm.weight", "norm.bias"];
const TRANSFORMER_BLOCKS: [&str; 20] = [
    "norm1.weight",
    "norm1.bias",
    "norm2.weight",
    "norm2.bias",
    "norm3.weight",
    "norm3.bias",
    "attn1.to_q.weight",
    "attn1.to_k.weight",
    "attn1.to_v.weight",
    "attn1.to_out.0.weight",
    "attn1.to_out.0.bias",
    "attn2.to_q.weight",
    "attn2.to_k.weight",
    "attn2.to_v.weight",
    "attn2.to_out.0.weight",
    "attn2.to_out.0.bias",
    "ff.net.0.proj.weight",
    "ff.net.0.proj.bias",
    "ff.net.2.weight",
    "ff.net.2.bias",
];
/// (the model's name, diffusers' name) for a ResBlock's weights
const UNET_MAP_RESNET: [(&str, &str); 12] = [
    ("in_layers.2.weight", "conv1.weight"),
    ("in_layers.2.bias", "conv1.bias"),
    ("emb_layers.1.weight", "time_emb_proj.weight"),
    ("emb_layers.1.bias", "time_emb_proj.bias"),
    ("out_layers.3.weight", "conv2.weight"),
    ("out_layers.3.bias", "conv2.bias"),
    ("skip_connection.weight", "conv_shortcut.weight"),
    ("skip_connection.bias", "conv_shortcut.bias"),
    ("in_layers.0.weight", "norm1.weight"),
    ("in_layers.0.bias", "norm1.bias"),
    ("out_layers.0.weight", "norm2.weight"),
    ("out_layers.0.bias", "norm2.bias"),
];
const UNET_MAP_BASIC: [(&str, &str); 18] = [
    ("label_emb.0.0.weight", "class_embedding.linear_1.weight"),
    ("label_emb.0.0.bias", "class_embedding.linear_1.bias"),
    ("label_emb.0.2.weight", "class_embedding.linear_2.weight"),
    ("label_emb.0.2.bias", "class_embedding.linear_2.bias"),
    ("label_emb.0.0.weight", "add_embedding.linear_1.weight"),
    ("label_emb.0.0.bias", "add_embedding.linear_1.bias"),
    ("label_emb.0.2.weight", "add_embedding.linear_2.weight"),
    ("label_emb.0.2.bias", "add_embedding.linear_2.bias"),
    ("input_blocks.0.0.weight", "conv_in.weight"),
    ("input_blocks.0.0.bias", "conv_in.bias"),
    ("out.0.weight", "conv_norm_out.weight"),
    ("out.0.bias", "conv_norm_out.bias"),
    ("out.2.weight", "conv_out.weight"),
    ("out.2.bias", "conv_out.bias"),
    ("time_embed.0.weight", "time_embedding.linear_1.weight"),
    ("time_embed.0.bias", "time_embedding.linear_1.bias"),
    ("time_embed.2.weight", "time_embedding.linear_2.weight"),
    ("time_embed.2.bias", "time_embedding.linear_2.bias"),
];

/// comfy.utils.unet_to_diffusers: (diffusers' name, the model's name) for every weight of a UNet
/// with these res blocks per level and transformer depths (the output ones taken from the end)
fn unet_to_diffusers(num_res_blocks: &[usize], depth: &[usize], depth_output: &[usize], depth_middle: usize) -> Vec<(String, String)> {
    let mut depth: std::collections::VecDeque<usize> = depth.iter().copied().collect();
    let mut depth_output = depth_output.to_vec();
    let mut map = vec![];
    let attention = |map: &mut Vec<(String, String)>, d: &str, m: &str, n: usize| {
        for b in UNET_MAP_ATTENTIONS {
            map.push((format!("{d}.{b}"), format!("{m}.{b}")));
        }
        for t in 0..n {
            for b in TRANSFORMER_BLOCKS {
                map.push((format!("{d}.transformer_blocks.{t}.{b}"), format!("{m}.transformer_blocks.{t}.{b}")));
            }
        }
    };
    for (x, &blocks) in num_res_blocks.iter().enumerate() {
        let mut n = 1 + (blocks + 1) * x;
        for i in 0..blocks {
            for (m, d) in UNET_MAP_RESNET {
                map.push((format!("down_blocks.{x}.resnets.{i}.{d}"), format!("input_blocks.{n}.0.{m}")));
            }
            let t = depth.pop_front().unwrap_or(0);
            if t > 0 {
                attention(&mut map, &format!("down_blocks.{x}.attentions.{i}"), &format!("input_blocks.{n}.1"), t);
            }
            n += 1;
        }
        for k in ["weight", "bias"] {
            map.push((format!("down_blocks.{x}.downsamplers.0.conv.{k}"), format!("input_blocks.{n}.0.op.{k}")));
        }
    }
    attention(&mut map, "mid_block.attentions.0", "middle_block.1", depth_middle);
    for (i, n) in [0, 2].into_iter().enumerate() {
        for (m, d) in UNET_MAP_RESNET {
            map.push((format!("mid_block.resnets.{i}.{d}"), format!("middle_block.{n}.{m}")));
        }
    }
    for (x, &blocks) in num_res_blocks.iter().rev().enumerate() {
        let mut n = (blocks + 1) * x;
        let l = blocks + 1;
        for i in 0..l {
            let mut c = 0;
            for (m, d) in UNET_MAP_RESNET {
                map.push((format!("up_blocks.{x}.resnets.{i}.{d}"), format!("output_blocks.{n}.0.{m}")));
            }
            c += 1;
            let t = depth_output.pop().unwrap_or(0);
            if t > 0 {
                c += 1;
                attention(&mut map, &format!("up_blocks.{x}.attentions.{i}"), &format!("output_blocks.{n}.1"), t);
            }
            if i == l - 1 {
                for k in ["weight", "bias"] {
                    map.push((format!("up_blocks.{x}.upsamplers.0.conv.{k}"), format!("output_blocks.{n}.{c}.conv.{k}")));
                }
            }
            n += 1;
        }
    }
    for (m, d) in UNET_MAP_BASIC {
        map.push((d.to_string(), m.to_string()));
    }
    map
}

/// The diffusers names (without ".weight") of SDXL's UNet weight `stem`, the names kohya LoRAs
/// trained on a diffusers checkpoint use (lora_unet_down_blocks_1_attentions_0_...)
fn sdxl_diffusers_stems(stem: &str) -> &'static [String] {
    static MAP: std::sync::OnceLock<std::collections::HashMap<String, Vec<String>>> = std::sync::OnceLock::new();
    let map = MAP.get_or_init(|| {
        let mut m: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
        for (d, ldm) in unet_to_diffusers(&[2, 2, 2], &[0, 0, 2, 2, 10, 10], &[0, 0, 0, 2, 2, 2, 10, 10, 10], 10) {
            if let (Some(d), Some(ldm)) = (d.strip_suffix(".weight"), ldm.strip_suffix(".weight")) {
                m.entry(ldm.to_string()).or_default().push(d.to_string());
            }
        }
        m
    });
    map.get(stem).map(Vec::as_slice).unwrap_or(&[])
}

/// SDXL's UNet weights live under model.diffusion_model.
pub fn unet_map() -> Box<dyn Fn(&str) -> Mapped> {
    Box::new(|n| Mapped::Key(format!("model.diffusion_model.{n}")))
}

/// An SDXL ControlNet in diffusers' layout (xinsir's Union ProMax), by the names ComfyUI's
/// load_controlnet_state_dict gives its weights: the encoder half through unet_to_diffusers, the
/// hint encoder (controlnet_cond_embedding) as input_hint_block's even indices, the zero convs
/// (controlnet_down_blocks, controlnet_mid_block); anything else (the union parts) as the file names it
pub fn controlnet_map() -> Box<dyn Fn(&str) -> Mapped> {
    let mut map: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for (d, m) in unet_to_diffusers(&[2, 2, 2], &[0, 0, 2, 2, 10, 10], &[0, 0, 0, 2, 2, 2, 10, 10, 10], 10) {
        // label_emb is add_embedding in an SDXL file, not class_embedding
        if !d.starts_with("class_embedding") {
            map.insert(m, d);
        }
    }
    Box::new(move |n: &str| {
        if let Some(d) = map.get(n) {
            return Mapped::Key(d.clone());
        }
        let (stem, suffix) = n.rsplit_once('.').unwrap_or((n, ""));
        if let Some(i) = stem.strip_prefix("input_hint_block.").and_then(|i| i.parse::<usize>().ok()) {
            let d = match i {
                0 => "controlnet_cond_embedding.conv_in".to_string(),
                14 => "controlnet_cond_embedding.conv_out".to_string(),
                _ => format!("controlnet_cond_embedding.blocks.{}", i / 2 - 1),
            };
            return Mapped::Key(format!("{d}.{suffix}"));
        }
        if let Some(i) = stem.strip_prefix("zero_convs.").and_then(|r| r.strip_suffix(".0")) {
            return Mapped::Key(format!("controlnet_down_blocks.{i}.{suffix}"));
        }
        if stem == "middle_block_out.0" {
            return Mapped::Key(format!("controlnet_mid_block.{suffix}"));
        }
        Mapped::Key(n.to_string())
    })
}

pub fn vae_map() -> Box<dyn Fn(&str) -> Mapped> {
    Box::new(|n| Mapped::Key(format!("first_stage_model.{n}")))
}

pub fn clip_l_map() -> Box<dyn Fn(&str) -> Mapped> {
    Box::new(|n| Mapped::Key(format!("conditioner.embedders.0.transformer.{n}")))
}

/// OpenCLIP bigG, presented under transformers' names (what kohya's lora_te2_ keys use).
pub fn clip_g_map() -> Box<dyn Fn(&str) -> Mapped> {
    Box::new(|n| {
        let p = "conditioner.embedders.1.model";
        let parts: Vec<&str> = n.split('.').collect();
        match parts.as_slice() {
            ["text_model", "embeddings", "token_embedding", "weight"] => Mapped::Key(format!("{p}.token_embedding.weight")),
            ["text_model", "embeddings", "position_embedding", "weight"] => Mapped::Key(format!("{p}.positional_embedding")),
            ["text_model", "final_layer_norm", wb] => Mapped::Key(format!("{p}.ln_final.{wb}")),
            ["text_projection"] => Mapped::Key(format!("{p}.text_projection")),
            ["text_model", "encoder", "layers", i, rest @ ..] => {
                let r = format!("{p}.transformer.resblocks.{i}");
                match rest {
                    ["layer_norm1", wb] => Mapped::Key(format!("{r}.ln_1.{wb}")),
                    ["layer_norm2", wb] => Mapped::Key(format!("{r}.ln_2.{wb}")),
                    ["mlp", "fc1", wb] => Mapped::Key(format!("{r}.mlp.c_fc.{wb}")),
                    ["mlp", "fc2", wb] => Mapped::Key(format!("{r}.mlp.c_proj.{wb}")),
                    ["self_attn", "out_proj", wb] => Mapped::Key(format!("{r}.attn.out_proj.{wb}")),
                    ["self_attn", qkv, wb] => {
                        let which = match *qkv {
                            "q_proj" => 0,
                            "k_proj" => 1,
                            _ => 2,
                        };
                        let fused = if *wb == "weight" { "in_proj_weight" } else { "in_proj_bias" };
                        Mapped::Rows(format!("{r}.attn.{fused}"), which * 1280, 1280)
                    }
                    _ => Mapped::Key(format!("{r}.{}", rest.join("."))),
                }
            }
            _ => Mapped::Key(format!("{p}.{n}")),
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::FileExt;

    #[test]
    fn offloaded_checkpoint_requires_same_file_and_room_in_next_session() -> Result<()> {
        let path = std::env::temp_dir().join(format!("rustyui-offload-{}", std::process::id()));
        let create = || std::fs::File::options().write(true).create_new(true).open(&path);
        let original = create()?;
        original.set_len(32)?;
        let snapshot = || -> Result<CachedCheckpoint> {
            Ok(CachedCheckpoint { data: memmap2::MmapMut::map_anon(32)?.make_read_only()?, source: original.metadata()? })
        };
        let before = snapshot()?;
        assert!(before.current(&path, 32));
        assert!(!before.current(&path, 31));
        original.set_len(64)?;
        assert!(!before.current(&path, 64));
        original.set_len(32)?;
        let after = snapshot()?;
        std::fs::remove_file(&path)?;
        assert!(!after.current(&path, 32));
        let replacement = create()?;
        replacement.set_len(32)?;
        let same = after.current(&path, 32);
        std::fs::remove_file(path)?;
        assert!(!same);
        Ok(())
    }

    #[test]
    fn checkpoint_cache_obeys_both_limits() {
        let spare = 16usize << 30;
        let size = 6400usize << 20;
        assert!(fits_checkpoint_cache(size, size, size + spare));
        assert!(!fits_checkpoint_cache(size, size - 1, size + spare));
        assert!(!fits_checkpoint_cache(size, size, size + spare - 1));
        assert!(!fits_checkpoint_cache(size, 0, usize::MAX));
        assert!(!fits_checkpoint_cache(usize::MAX, usize::MAX, usize::MAX));
        assert!(!fits_checkpoint_cache(0, 0, 0));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn discard_reaches_partial_last_page_of_checkpoint_copy() -> Result<()> {
        // Reserve a sparse mapping and touch only the boundary pages.
        let stride = 64 << 20;
        let size = 4 * stride + 23;
        let marks = [0, stride - 1, stride, 2 * stride, 3 * stride, size - 1];
        let mut bytes = memmap2::MmapMut::map_anon(size)?;
        for offset in marks {
            bytes[offset] = 1;
        }
        let mut data = bytes.make_read_only()?;
        discard_checkpoint(&mut data);
        assert!(marks.into_iter().all(|i| data[i] == 0));
        Ok(())
    }

    #[test]
    fn parked_layouts_stay_with_the_same_stack_and_layer() {
        let store = RefCell::new(ParkedUnet::new(false));
        let saving = Patching { save_to_host: Some(&store), ..Default::default() };
        let key = (2, 52, 76);
        saving.shape_checks("a").borrow_mut().insert(key, true);
        let parked = store.into_inner();
        let loaded = Patching { parked: Some(&parked), ..Default::default() };
        assert_eq!(loaded.shape_checks("a").borrow().get(&key), Some(&true));
        assert!(loaded.shape_checks("b").borrow().is_empty());
        assert!(Patching::default().shape_checks("a").borrow().is_empty());
        assert!(ParkedUnet::new(false).shape_checks("a").borrow().is_empty());
    }

    #[test]
    fn parked_weights_preserve_views_and_absent_biases() -> Result<()> {
        let mut host = ParkedUnet::new(false);
        let t = Tensor::arange(0f32, 12f32, &Device::Cpu)?.reshape((3, 4))?.narrow(1, 1, 2)?.to_dtype(DType::F16)?;
        host.save("a.weight", &t)?;
        assert!(host.restore("a.bias", &Device::Cpu)?.is_none());
        let got = host.restore("a.weight", &Device::Cpu)?.unwrap();
        assert_eq!(got.dtype(), DType::F16);
        assert_eq!(got.dims(), &[3, 2]);
        assert_eq!(got.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?, [1., 2., 5., 6., 9., 10.]);
        Ok(())
    }

    #[test]
    fn checkpoint_readers_preserve_boundaries_and_partial_tail() -> Result<()> {
        use std::os::unix::fs::FileExt;
        let path = std::env::temp_dir().join(format!("rustyui-ranges-{}", std::process::id()));
        let f = std::fs::File::options().read(true).write(true).create_new(true).open(&path)?;
        std::fs::remove_file(path)?;
        let chunk = 8 << 20;
        let mut bytes = vec![0u8; 3 * chunk + 33];
        f.set_len(bytes.len() as u64)?;
        for i in 1..=3 {
            f.write_all_at(&[i as u8, 9], (i * chunk - 1) as u64)?;
        }
        f.write_all_at(&[7], (bytes.len() - 1) as u64)?;
        read_checkpoint(&f, &mut bytes, || (), || Ok(()))?;
        for i in 1..=3 {
            assert_eq!(bytes[i * chunk - 1..=i * chunk], [i as u8, 9]);
        }
        assert_eq!(bytes.last(), Some(&7));
        Ok(())
    }

    /// The byte ranges File::upload reads (whole tensors, and rows cut from them) are the bytes
    /// the mapping holds, at offsets of every alignment
    #[test]
    fn byte_ranges_are_the_mapped_bytes() {
        let dir = std::env::temp_dir().join(format!("rustyui-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        let cpu = Device::Cpu;
        let mut m = HashMap::new();
        m.insert("fused".to_string(), Tensor::arange(0f32, 36.0, &cpu).unwrap().reshape((12, 3)).unwrap());
        m.insert("odd".to_string(), Tensor::arange(0f32, 5.0, &cpu).unwrap().to_dtype(DType::F16).unwrap());
        m.insert("bias".to_string(), Tensor::arange(0f32, 9.0, &cpu).unwrap().to_dtype(DType::BF16).unwrap());
        candle_core::safetensors::save(&m, &path).unwrap();
        let f = std::fs::File::open(&path).unwrap();
        let mut snapshot = vec![0; f.metadata().unwrap().len() as usize];
        let mut prepared = false;
        read_checkpoint(&f, &mut snapshot, || prepared = true, || Ok(())).unwrap();
        assert!(prepared);
        assert_eq!(snapshot, std::fs::read(&path).unwrap());
        let interrupted = read_checkpoint(&f, &mut snapshot, || (), || Err(crate::progress::Interrupted.into())).unwrap_err();
        assert!(interrupted.is::<crate::progress::Interrupted>());
        snapshot.push(0);
        assert!(read_checkpoint(&f, &mut snapshot, || (), || Ok(())).is_err());
        let ranges = byte_ranges(&f).unwrap();
        let st = unsafe { MmapedSafetensors::new(&path) }.unwrap();
        assert_eq!(ranges.len(), 3);
        let read = |off: u64, len: usize| {
            let mut buf = vec![0u8; len];
            f.read_exact_at(&mut buf, off).unwrap();
            buf
        };
        for (name, view) in st.tensors() {
            let (b, e) = ranges[&name];
            assert_eq!(read(b, (e - b) as usize), view.data(), "{name}");
        }
        let (b, e) = ranges["fused"];
        let mut shape = vec![12, 3];
        let (off, len) = cut_rows(b, (e - b) as usize, &mut shape, 4, 4).unwrap();
        assert_eq!(shape, [4, 3]);
        let want = st.load("fused", &cpu).unwrap().narrow(0, 4, 4).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let got: Vec<f32> = read(off, len).chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(got, want);
        assert!(cut_rows(b, (e - b) as usize, &mut [12, 3], 10, 4).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
