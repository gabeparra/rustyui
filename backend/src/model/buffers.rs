//! Keep the UNet's long-lived matrices together during the initial LoRA
//! fold. Otherwise small weights interleaved with large temporary tensors
//! can prevent the stream pool from releasing those pages during sampling.
use anyhow::Result;
use candle_core::{DType, Tensor};

// Each buffer holds 64 MiB. Keep the same 256-byte alignment as a
// separately allocated weight, including for matrices with odd dimensions.
const CAPACITY: usize = (64 << 20) / size_of::<half::f16>();
const ALIGN: usize = 256 / size_of::<half::f16>();

struct Buffer {
    storage: Tensor,
    used: usize,
}

/// Owned by one load. Each published view keeps its storage alive and
/// has an exclusive range. Subsequent writes touch only the unused tail.
/// The CPU copy, when parking, has its own independent storage.
#[derive(Default)]
pub(crate) struct WeightBuffers(Vec<Buffer>);

impl WeightBuffers {
    pub(super) fn store(&mut self, t: Tensor) -> Result<Tensor> {
        let n = t.elem_count();
        if t.rank() != 2 || t.dtype() != DType::F16 || !t.device().is_cuda() || !t.is_contiguous() || n == 0 || n > CAPACITY / 2 {
            return Ok(t);
        }
        let reserved = n.next_multiple_of(ALIGN);
        // Best fit keeps the remaining large gaps available for wide
        // projections.
        let buffer = match self.0.iter_mut().filter(|b| CAPACITY - b.used >= reserved).max_by_key(|b| b.used) {
            Some(b) => b,
            None => {
                let storage = Tensor::zeros(CAPACITY, DType::F16, t.device())?;
                self.0.push(Buffer { storage, used: 0 });
                self.0.last_mut().unwrap()
            }
        };
        let start = buffer.used;
        buffer.storage.slice_set(&t.flatten_all()?, 0, start)?;
        buffer.used += reserved;
        Ok(buffer.storage.narrow(0, start, n)?.reshape(t.shape().clone())?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Device;

    #[test]
    fn cpu_weights_keep_their_storage() -> Result<()> {
        let mut buffers = WeightBuffers::default();
        let t = Tensor::zeros((2, 128), DType::F16, &Device::Cpu)?;
        let id = t.id();
        assert_eq!(buffers.store(t)?.id(), id);
        assert!(buffers.0.is_empty());
        Ok(())
    }

    #[test]
    #[ignore = "needs an idle CUDA device"]
    fn sdxl_cuda_weight_buffers_preserve_offsets_and_reuse_free_space() -> Result<()> {
        use crate::kernels::{same_bits, torch_linear_nobias};
        let device = Device::new_cuda(0)?;
        let mut pages = WeightBuffers::default();
        let a = Tensor::arange(0f32, 48f32, &device)?.to_dtype(DType::F16)?.reshape((3, 16))?;
        let b = Tensor::arange(0f32, 256f32, &device)?.to_dtype(DType::F16)?.reshape((16, 16))?;
        let left = pages.store(a.clone())?;
        let right = pages.store(b.clone())?;
        assert_eq!(pages.0.len(), 1);
        assert_eq!(left.layout().start_offset(), 0);
        assert_eq!(right.layout().start_offset(), ALIGN);
        let x = Tensor::ones((2, 16), DType::F16, &device)?;
        assert!(same_bits(&torch_linear_nobias(&x, &b)?, &torch_linear_nobias(&x, &right)?)?);
        for other in [b.narrow(1, 1, 10)?, b.flatten_all()?, b.to_dtype(DType::BF16)?] {
            assert_eq!(pages.store(other.clone())?.id(), other.id());
        }
        // Fill two separate buffers, then place a small matrix back
        // into the hole beside the first one. Neither original view changes.
        let big = Tensor::ones((4096, 4096), DType::F16, &device)?.contiguous()?;
        let first = pages.store(big.clone())?;
        let second = pages.store(big.clone())?;
        assert_eq!(pages.0.len(), 2);
        assert_eq!(second.layout().start_offset(), 0);
        let tail = pages.store(b.clone())?;
        assert_eq!(tail.layout().start_offset(), first.layout().start_offset() + first.elem_count());
        drop(pages);
        for (original, stored) in [(&a, left), (&b, right), (&big, first), (&big, second), (&b, tail)] {
            assert!(same_bits(original, &stored)?);
        }
        Ok(())
    }
}
