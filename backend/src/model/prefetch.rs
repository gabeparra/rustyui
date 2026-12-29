//! Best-effort checkpoint read-ahead. The existing uploader remains
//! the only consumer of weight bytes, even when the filesystem ignores a hint.
use rustix::fs::{fadvise, Advice};
use std::num::NonZeroU64;
use std::rc::{Rc, Weak};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::Arc;
use std::thread::{Builder, JoinHandle};

use super::File;

// Linux bounds each WILLNEED request by the device's read-ahead window.
// A single request for a multi-GiB file would cover only the beginning.
const WINDOW: u64 = 128 << 10;

#[derive(Default)]
pub(crate) struct Prefetch {
    // Remember the active checkpoint even when read-ahead is off. A policy
    // change alone must not read a loaded model again or keep its mapping alive.
    last: Weak<File>,
    pending: Option<Readers>,
}

impl Prefetch {
    pub fn activate(&mut self, file: &Rc<File>, threads: u8) {
        if self.last.as_ptr() == Rc::as_ptr(file) {
            return;
        }
        self.pending = None;
        self.last = Rc::downgrade(file);
        if threads == 0 || file.cached.is_some() || super::mmap_load() || !file.has("model.diffusion_model.input_blocks.0.0.weight") {
            return;
        }
        if let Some((fd, _)) = &file.direct {
            self.pending = Readers::start(fd, threads);
        }
    }

    pub fn finish(&mut self, success: bool) {
        self.pending = None;
        if !success {
            self.last = Weak::new();
        }
    }
}

struct ReadWindows {
    next: AtomicU64,
    end: u64,
    stop: AtomicBool,
}

impl ReadWindows {
    fn new(end: u64) -> Self {
        Self { next: AtomicU64::new(0), end, stop: AtomicBool::new(false) }
    }

    fn claim(&self) -> Option<(u64, NonZeroU64)> {
        if self.stop.load(Relaxed) {
            return None;
        }
        let offset = self.next.fetch_add(WINDOW, Relaxed);
        let len = NonZeroU64::new(self.end.saturating_sub(offset).min(WINDOW))?;
        Some((offset, len))
    }
}

struct Readers {
    windows: Arc<ReadWindows>,
    jobs: Vec<JoinHandle<()>>,
}

impl Readers {
    fn start(fd: &std::fs::File, threads: u8) -> Option<Self> {
        let len = fd.metadata().ok()?.len();
        let fd = Arc::new(fd.try_clone().ok()?);
        let mut readers = Self { windows: Arc::new(ReadWindows::new(len)), jobs: Vec::new() };
        for i in 0..threads {
            let windows = Arc::clone(&readers.windows);
            let file = Arc::clone(&fd);
            let job = Builder::new().name(format!("sdxl-prefetch-{i}")).spawn(move || {
                while let Some((offset, len)) = windows.claim() {
                    if crate::progress::check().is_err() || fadvise(&*file, offset, Some(len), Advice::WillNeed).is_err() {
                        windows.stop.store(true, Relaxed);
                        return;
                    }
                }
            });
            let Ok(job) = job else { break };
            readers.jobs.push(job);
        }
        Some(readers)
    }
}

impl Drop for Readers {
    fn drop(&mut self) {
        self.windows.stop.store(true, Relaxed);
        for job in self.jobs.drain(..) {
            let _ = job.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_windows_include_the_partial_tail() {
        assert_eq!(ReadWindows::new(0).claim(), None);
        for end in [1, WINDOW, WINDOW + 1, 1027 * WINDOW - 17] {
            let queue = ReadWindows::new(end);
            let mut windows = std::thread::scope(|scope| {
                let jobs: Vec<_> = (0..4).map(|_| scope.spawn(|| std::iter::from_fn(|| queue.claim()).collect::<Vec<_>>())).collect();
                jobs.into_iter().flat_map(|job| job.join().unwrap()).collect::<Vec<_>>()
            });
            windows.sort_unstable();
            let mut next = 0;
            for (offset, len) in windows {
                assert_eq!(offset, next);
                assert!(len.get() <= WINDOW);
                next += len.get();
            }
            assert_eq!(next, end);
        }
    }

    #[test]
    fn prefetch_follows_model_switches_and_retries_failed_requests() -> anyhow::Result<()> {
        use std::io::Write;
        let path = std::env::temp_dir().join(format!("rustyui-prefetch-{}", std::process::id()));
        let mut fd = std::fs::File::create_new(&path)?;
        let header = br#"{"model.diffusion_model.input_blocks.0.0.weight":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#;
        fd.write_all(&(header.len() as u64).to_le_bytes())?;
        fd.write_all(header)?;
        fd.write_all(&[0])?;
        drop(fd);
        let a = File::open(&path)?;
        let b = File::open(&path)?;
        std::fs::remove_file(path)?;
        let mut state = Prefetch::default();
        state.activate(&a, 0);
        state.finish(true);
        state.activate(&a, 1);
        assert!(state.pending.is_none());
        state.activate(&b, 1);
        assert_eq!(state.pending.is_some(), !super::super::mmap_load());
        state.finish(true);
        state.activate(&b, 1);
        assert!(state.pending.is_none());
        state.finish(false);
        state.activate(&b, 1);
        assert_eq!(state.pending.is_some(), !super::super::mmap_load());
        state.activate(&a, 0);
        assert!(state.pending.is_none());
        assert!(Rc::try_unwrap(a).is_ok());
        Ok(())
    }

    #[test]
    fn stopping_readers_joins_workers_and_leaves_the_file_open() -> std::io::Result<()> {
        let fd = std::fs::File::open(std::env::current_exe()?)?;
        let readers = Readers::start(&fd, 2).unwrap();
        let windows = Arc::clone(&readers.windows);
        assert_eq!(readers.jobs.len(), 2);
        drop(readers);
        assert!(windows.claim().is_none());
        assert_eq!(Arc::strong_count(&windows), 1);
        assert_eq!(fd.metadata()?.len(), windows.end);
        Ok(())
    }
}
