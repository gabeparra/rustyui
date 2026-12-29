/// Regression test for pth files not loading on Windows.
#[test]
fn test_pth() {
    let tensors = candle_core::pickle::PthTensors::new("tests/test.pt", None).unwrap();
    tensors.get("test").unwrap().unwrap();
}

#[test]
fn test_pth_with_key() {
    let tensors =
        candle_core::pickle::PthTensors::new("tests/test_with_key.pt", Some("model_state_dict"))
            .unwrap();
    tensors.get("test").unwrap().unwrap();
}

#[test]
fn test_pth_fortran_contiguous() {
    let tensors =
        candle_core::pickle::PthTensors::new("tests/fortran_tensor_3d.pth", None).unwrap();
    let tensor = tensors.get("tensor_fortran").unwrap().unwrap();

    assert_eq!(tensor.dims3().unwrap(), (2, 3, 4));

    assert_eq!(
        tensor.to_vec3::<i64>().unwrap(),
        [
            [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]],
            [[13, 14, 15, 16], [17, 18, 19, 20], [21, 22, 23, 24]]
        ]
    );
}

#[test]
fn bulk_and_lazy_pth_reads_match() -> candle_core::Result<()> {
    use candle_core::pickle::{read_all_with_key, PthTensors};
    for (path, key) in [
        ("tests/test.pt", None),
        ("tests/test_with_key.pt", Some("model_state_dict")),
        ("tests/fortran_tensor_3d.pth", None),
    ] {
        let lazy = PthTensors::new(path, key)?;
        let batch = read_all_with_key(path, key)?;
        assert!(!batch.is_empty());
        assert_eq!(batch.len(), lazy.tensor_infos().len());
        for (name, actual) in batch {
            let expected = lazy.get(&name)?.unwrap();
            assert_eq!(actual.dims(), expected.dims());
            assert_eq!(actual.dtype(), expected.dtype());
            assert_eq!(
                actual.flatten_all()?.to_vec1::<i64>()?,
                expected.flatten_all()?.to_vec1::<i64>()?
            );
        }
        assert!(lazy.get("missing")?.is_none());
    }
    assert!(read_all_with_key("tests/test_with_key.pt", Some("missing")).is_err());
    Ok(())
}
