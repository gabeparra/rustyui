//! Page-locked host copies of weights that go to the card again for every prompt.
//!
//! LTX-2.3's text encoder has no room on a 24 GB card beside the DiT, so every prompt uploads
//! Gemma's packed layers and the text projection again, about 9 GB. From the mapped file each
//! tensor was copied to pageable memory and staged by the driver, most of a prompt's time, and
//! with memory short the file's pages had left the cache and came from the disk. A copy in
//! page-locked RAM uploads by DMA on the copy stream (kernels::upload) while the layer before it
//! runs, as the DiT's streamed blocks do (ltx::HostBlocks). The bytes are the file's, so the
//! tensors are the same.

use anyhow::{Context, Result};
use candle_core::cuda_backend::cudarc::driver::PinnedHostSlice;
use candle_core::safetensors::MmapedSafetensors;
use candle_core::{DType, Device, Tensor};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

/// RAM that stays available beside a copy when it is made: the DiT's streamed blocks want their
/// own copy after the text encoder's (up to the published 42 GB file's), and that one saves more
const SPARE: usize = 48 << 30;

/// The chosen tensors of one file in one page-locked buffer. A tensor's bytes are read from the
/// file the first time they are asked for, so the first prompt pays for one read of each layer
/// and nothing up front.
pub struct HostCopy {
    role: &'static str,
    key: String,
    file: std::fs::File,
    _buf: PinnedHostSlice<u8>,
    base: usize,
    len: usize,
    slots: HashMap<String, Slot>,
}

struct Slot {
    /// where in the buffer, where in the file, how long
    at: usize,
    offset: u64,
    len: usize,
    /// the bytes have been read
    there: Cell<bool>,
}

impl Drop for HostCopy {
    fn drop(&mut self) {
        crate::kernels::unmark_pinned(self.base, self.base + self.len);
    }
}

thread_local! {
    static COPIES: RefCell<Vec<Rc<HostCopy>>> = const { RefCell::new(vec![]) };
}

/// Lets every copy go (when the engine ends: the server's idle release and /free)
pub fn drop_all() {
    COPIES.with(|c| c.borrow_mut().clear());
}

/// The page-locked copy kept under `role` for the tensors of `path` that `want` picks, made when
/// it is not there: only on the GPU, with RAM to spare beside it, and never under
/// RUSTYUI_NO_PIN=1. Another file under the same role takes the place of the one before.
pub fn of(role: &'static str, path: &Path, want: impl Fn(&str) -> bool, dev: &Device) -> Option<Rc<HostCopy>> {
    let Device::Cuda(d) = dev else { return None };
    if std::env::var_os("RUSTYUI_NO_PIN").is_some() {
        return None;
    }
    let meta = std::fs::metadata(path).ok()?;
    let key = format!("{}|{}|{:?}", path.display(), meta.len(), meta.modified().ok());
    if let Some(c) = COPIES.with(|c| c.borrow().iter().find(|c| c.role == role && c.key == key).cloned()) {
        return Some(c);
    }
    COPIES.with(|c| c.borrow_mut().retain(|c| c.role != role));
    let t = std::time::Instant::now();
    let made = || -> Result<Option<HostCopy>> {
        let file = std::fs::File::open(path)?;
        let mut ranges: Vec<(String, (u64, u64))> = crate::model::byte_ranges(&file)?.into_iter().filter(|(n, _)| want(n)).collect();
        ranges.sort_by_key(|(_, r)| r.0);
        let total: usize = ranges.iter().map(|(_, (b, e))| (e - b) as usize).sum();
        if total == 0 {
            return Ok(None);
        }
        if crate::ltx::mem_available() < total + SPARE {
            eprintln!(
                "[ltx] not enough RAM to keep {role} page-locked ({:.1} GB): each prompt reads the weights from the file",
                total as f64 / 1e9
            );
            return Ok(None);
        }
        let mut buf =
            unsafe { d.cuda_stream().context().alloc_pinned::<u8>(total) }.map_err(|e| anyhow::anyhow!("pinned host memory: {e:?}"))?;
        let base = buf.as_mut_slice().map_err(|e| anyhow::anyhow!("pinned host memory: {e:?}"))?.as_ptr() as usize;
        let mut slots = HashMap::new();
        let mut at = 0;
        for (name, (b, e)) in ranges {
            let len = (e - b) as usize;
            slots.insert(name, Slot { at, offset: b, len, there: Cell::new(false) });
            at += len;
        }
        crate::kernels::mark_pinned(base, base + total);
        Ok(Some(HostCopy { role, key: key.clone(), file, _buf: buf, base, len: total, slots }))
    };
    match made() {
        Ok(Some(c)) => {
            eprintln!(
                "[ltx] {role}: page-locked RAM for {} tensors ({:.1} GB) in {:.2}s",
                c.slots.len(),
                c.len as f64 / 1e9,
                t.elapsed().as_secs_f64()
            );
            let c = Rc::new(c);
            COPIES.with(|all| all.borrow_mut().push(c.clone()));
            Some(c)
        }
        Ok(None) => None,
        Err(e) => {
            eprintln!("[ltx] {role}: no page-locked copy ({e:#}), each prompt reads the weights from the file");
            None
        }
    }
}

impl HostCopy {
    /// Reads the bytes of those of `names` that have a place here and are not there yet: pread
    /// from the page cache straight into the page-locked buffer, on up to eight threads
    pub fn fill<S: AsRef<str>>(&self, names: &[S]) -> Result<()> {
        const PIECE: usize = 8 << 20;
        let mut jobs: Vec<(u64, usize, usize)> = vec![];
        let mut filled = vec![];
        for n in names {
            let Some(s) = self.slots.get(n.as_ref()) else { continue };
            if s.there.get() {
                continue;
            }
            let mut done = 0;
            while done < s.len {
                let piece = (s.len - done).min(PIECE);
                jobs.push((s.offset + done as u64, self.base + s.at + done, piece));
                done += piece;
            }
            filled.push(s);
        }
        if jobs.is_empty() {
            return Ok(());
        }
        let (file, jobs, next) = (&self.file, &jobs, std::sync::atomic::AtomicUsize::new(0));
        let one = || -> std::io::Result<()> {
            use std::os::unix::fs::FileExt;
            while let Some(&(offset, addr, len)) = jobs.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                // each piece is its own part of the buffer, written by the one thread that took it
                file.read_exact_at(unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, len) }, offset)?;
            }
            Ok(())
        };
        std::thread::scope(|sc| {
            let threads: Vec<_> = (0..jobs.len().min(8)).map(|_| sc.spawn(one)).collect();
            threads.into_iter().try_for_each(|t| t.join().unwrap_or_else(|_| Err(std::io::Error::other("a read thread panicked"))))
        })
        .with_context(|| format!("{}: reading the weights", self.role))?;
        filled.iter().for_each(|s| s.there.set(true));
        Ok(())
    }

    /// Tensor `name`'s bytes as the file stores them, when it has a place here
    pub fn bytes(&self, name: &str) -> Result<Option<&[u8]>> {
        let Some(s) = self.slots.get(name) else { return Ok(None) };
        if !s.there.get() {
            self.fill(&[name])?;
        }
        Ok(Some(unsafe { std::slice::from_raw_parts((self.base + s.at) as *const u8, s.len) }))
    }
}

/// Queues tensor `name` of `st` for the card without waiting for it: `raw` as its stored bytes
/// (flat u8, how the packed formats are read), else in the file's dtype and shape. From `host`'s
/// copy the upload runs on the copy stream, and nothing may read the tensor before
/// `kernels::wait_uploads`.
pub fn queue(st: &MmapedSafetensors, host: Option<&HostCopy>, name: &str, raw: bool, dev: &Device) -> Result<Tensor> {
    let view = st.get(name).with_context(|| format!("no {name}"))?;
    let (dtype, shape) = match (raw, view.dtype()) {
        (true, _) => (DType::U8, vec![view.data().len()]),
        (false, safetensors::Dtype::BF16) => (DType::BF16, view.shape().to_vec()),
        (false, safetensors::Dtype::F16) => (DType::F16, view.shape().to_vec()),
        (false, safetensors::Dtype::F32) => (DType::F32, view.shape().to_vec()),
        (false, safetensors::Dtype::U8) => (DType::U8, view.shape().to_vec()),
        // a dtype the uploader does not take goes the ordinary way
        (false, _) => return Ok(st.load(name, dev)?),
    };
    let bytes = match host {
        Some(h) => h.bytes(name)?.unwrap_or(view.data()),
        None => view.data(),
    };
    Ok(crate::kernels::upload(bytes, dtype, &shape, dev)?)
}

/// `queue`, and the main stream waits for the upload: the tensor can be read at once
pub fn load(st: &MmapedSafetensors, host: Option<&HostCopy>, name: &str, raw: bool, dev: &Device) -> Result<Tensor> {
    let t = queue(st, host, name, raw, dev)?;
    crate::kernels::wait_uploads()?;
    Ok(t)
}
