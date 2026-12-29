// Each row names one Candle module and a function the SDXL warmup looks up.
// Keep the build-time assembly list and the two runtime paths in sync.
macro_rules! sdxl_modules {
    ($entry:ident) => {
        [
            $entry!(BINARY, "badd_f32"),
            $entry!(UNARY, "ucopy_f32"),
            $entry!(INDEXING, "is_u32_f32"),
            $entry!(CAST, "cast_f16_f32"),
            $entry!(REDUCE, "sum_f32"),
            $entry!(FILL, "copy2d_f16"),
            $entry!(AFFINE, "affine_f32"),
        ]
    };
}
