//! Fused feed-forward projection for a small set of SDXL shapes on Ada.
//! Keep the cuBLASLt path for other cases and for the first input to each
//! (layer, shape). A byte comparison on that input gates graph capture.
use super::{contiguous, cuda_dev, on_gpu, same_bits, wrap, Fatbin};
use crate::model::ShapeChecks;
use crate::nn::Linear;
use candle_core::cuda_backend::cudarc::driver::{sys, LaunchConfig, PushKernelArg};
use candle_core::cuda_backend::WrapErr;
use candle_core::{CudaStorage, DType, Device, Result, Tensor};
use half::f16;

#[derive(Clone)]
pub(crate) struct Lookup(Tensor);

impl Lookup {
    pub(crate) fn load(dev: &Device) -> anyhow::Result<Option<Self>> {
        let Device::Cuda(cuda) = dev else {
            return Ok(None);
        };
        // The reduction order and bias epilogue must match the library
        // that ran the reference projection. Restrict this to tested stacks.
        if std::env::var_os("RUSTYUI_NO_LT").is_some() || unsafe { super::lts::cublasLtGetVersion() } != 120902 {
            return Ok(None);
        }
        let stream = cuda.cuda_stream();
        let ctx = stream.context();
        if ctx.compute_capability()? != (8, 9)
            || !matches!(ctx.name().as_deref(), Ok("NVIDIA GeForce RTX 4090" | "NVIDIA GeForce RTX 4070 Ti SUPER"))
        {
            return Ok(None);
        }
        // Use the existing device kernel to round GELU for every possible
        // half input. An independent erf approximation changes output bits.
        let mut pairs = vec![f16::ONE; 65536];
        pairs.extend((0..=u16::MAX).map(f16::from_bits));
        let x = Tensor::from_vec(pairs, (1, 131072), dev)?;
        Ok(Some(Self(super::geglu(&x)?)))
    }

    pub(crate) fn gate(&self, checks: ShapeChecks) -> Gate {
        Gate { table: self.0.clone(), checks }
    }
}

struct Plan {
    key: &'static str,
    bytes: &'static [u8],
    width: usize,
    bm: usize,
    bn: usize,
    shared: u32,
}

// Generated alongside the cubins, including Triton's shared memory size.
include!(concat!(env!("OUT_DIR"), "/geglu_plans.rs"));

fn choose(rows: usize, width: usize) -> Option<&'static Plan> {
    let plan = match (rows, width) {
        (1976, 1280) => &GEGLU_1280_64X64_G16,
        (2048 | 4608, 1280) => &GEGLU_1280_128X32_G8,
        (7904 | 8192 | 18432, 640) => &GEGLU_640_128X64_G8,
        _ => return None,
    };
    (width == plan.width).then_some(plan)
}

pub(crate) struct Gate {
    table: Tensor,
    checks: ShapeChecks,
}

impl Gate {
    pub(crate) fn apply(&self, x: &Tensor, projection: &Linear) -> Result<Option<Tensor>> {
        let Some(bias) = &projection.b else {
            return Ok(None);
        };
        let &[2, tokens, width] = x.dims() else {
            return Ok(None);
        };
        let Some(rows) = tokens.checked_mul(2) else { return Ok(None) };
        let Some(plan) = choose(rows, width) else {
            return Ok(None);
        };
        let key = (2, tokens, width);
        let known = self.checks.borrow().get(&key).copied();
        if known == Some(false) || std::env::var_os("RUSTYUI_NO_LT").is_some() {
            return Ok(None);
        }
        let w = &projection.w;
        let n = 4 * width;
        if w.dims() != [2 * n, width]
            || bias.dims() != [2 * n]
            || self.table.elem_count() != 65536
            || [x, w, bias, &self.table].iter().any(|v| {
                !v.device().same_device(x.device())
                    || v.dtype() != DType::F16
                    || !v.is_contiguous()
                    || !v.layout().start_offset().is_multiple_of(8)
            })
        {
            return Ok(None);
        }
        let dev = cuda_dev(x)?;
        let reference = if known.is_none() {
            // A cold layer may not synchronize with the host in a capture.
            if dev.cuda_stream().capture_status().w()? != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE {
                return Ok(None);
            }
            Some(super::geglu(&projection.forward(x)?)?)
        } else {
            None
        };
        let Ok(f) = dev.get_or_load_custom_func("geglu", plan.key, Fatbin(plan.bytes)) else {
            self.checks.borrow_mut().insert(key, false);
            return Ok(reference);
        };
        let cfg = LaunchConfig {
            grid_dim: ((rows.div_ceil(plan.bm) * (n / plan.bn)) as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: plan.shared,
        };
        let mut out = unsafe { dev.alloc::<f16>(rows * n)? };
        {
            macro_rules! arg {
                ($v:expr,$store:ident,$l:ident,$view:ident) => {
                    let ($store, $l) = $v.storage_and_layout();
                    let $view = on_gpu(&$store)?.as_cuda_slice::<f16>()?.slice(contiguous($l, "geglu")?..);
                };
            }
            arg!(x, xs, xl, xv);
            arg!(w, ws, wl, wv);
            arg!(bias, bs, bl, bv);
            arg!(self.table, ts, tl, tv);
            let rows = rows as i32;
            let scratch = 0_u64;
            let mut launch = f.builder();
            launch.arg(&xv).arg(&wv).arg(&bv).arg(&mut out).arg(&tv).arg(&rows).arg(&scratch).arg(&scratch);
            // The build checks the ABI, warp count and zero scratch sizes.
            // Inputs have 16-byte alignment. N and K have no partial tiles.
            // Disjoint CTAs write every output exactly once, masking M.
            unsafe { launch.launch(cfg) }.w()?;
        }
        let y = wrap(CudaStorage::wrap_cuda_slice(out, dev), (2, tokens, n));
        if let Some(expected) = reference {
            let exact = same_bits(&expected, &y)?;
            self.checks.borrow_mut().insert(key, exact);
            if exact {
                static USED: std::sync::Once = std::sync::Once::new();
                USED.call_once(|| eprintln!("[engine] matched fused GEGLU in the SDXL denoiser"));
            }
            if crate::profile::enabled() || !exact {
                eprintln!("[engine] checked {rows} rows with {} exact={exact}", plan.key);
            }
            return Ok(Some(expected));
        }
        Ok(Some(y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_limit_the_kernel_grid() {
        assert!(choose(2048, 1024).is_none());
        assert!(choose(1024, 1280).is_none());
        assert!(choose(7904, 1280).is_none());
        for (m, k) in [(1976, 1280), (2048, 1280), (4608, 1280), (7904, 640), (8192, 640), (18432, 640)] {
            let p = choose(m, k).expect("a tested SDXL shape");
            assert!(p.shared <= 48 * 1024 && (4 * k).is_multiple_of(p.bn));
            assert!(m * 8 * k < i32::MAX as usize && k.is_multiple_of(32));
            assert_eq!(p.width, k);
            assert!(p.bytes.starts_with(b"\x7fELF"));
        }
    }

    #[test]
    #[ignore = "needs an idle CUDA device"]
    fn sdxl_cuda_fused_geglu_rechecks_all_eligible_shapes() -> anyhow::Result<()> {
        let dev = Device::new_cuda(0)?;
        let Some(lookup) = Lookup::load(&dev)? else {
            return Ok(());
        };
        let mut state = 97_u32;
        let mut random = |shape: &[usize], scale: f32| -> anyhow::Result<Tensor> {
            let v = (0..shape.iter().product::<usize>())
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    f16::from_f32((state as i32 as f32 / i32::MAX as f32) * scale)
                })
                .collect::<Vec<_>>();
            Ok(Tensor::from_vec(v, shape, &dev)?)
        };
        let mut count = 0;
        for k in [1280_usize, 640] {
            let gate = lookup.gate(Default::default());
            let lin = Linear { w: random(&[8 * k, k], 0.042)?, b: Some(random(&[8 * k], 0.23)?) };
            let other = random(&[1, 128, k], 1.)?;
            assert!(gate.apply(&other, &lin)?.is_none());
            for m in if k == 1280 { [1976, 2048, 4608] } else { [7904, 8192, 18432] } {
                for size in [1.3, 0.13] {
                    let x = random(&[2, m / 2, k], size)?;
                    let y = gate.apply(&x, &lin)?.expect("selected projection");
                    let reference = super::super::geglu(&lin.forward(&x)?)?;
                    assert!(same_bits(&reference, &y)?, "{m}x{k}");
                    assert_eq!(gate.checks.borrow().get(&(2, m / 2, k)), Some(&true));
                }
                let single = random(&[1, m, k], 0.5)?;
                assert!(gate.apply(&single, &lin)?.is_none());
                let unaligned = random(&[m * k + 1], 1.)?.narrow(0, 1, m * k)?.reshape((2, m / 2, k))?;
                assert!(gate.apply(&unaligned, &lin)?.is_none());
                gate.checks.borrow_mut().insert((2, m / 2, k), false);
                let guarded = single.reshape((2, m / 2, k))?;
                assert!(gate.apply(&guarded, &lin)?.is_none());
                count += 1;
            }
        }
        assert_eq!(count, 6);
        println!("SDXL fused GEGLU shapes checked: {count}");
        Ok(())
    }
}
