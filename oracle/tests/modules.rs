use blackout::{Row, compile, extract, patch};
use wasmtime::{Engine, Instance, Module, Store};

const SAMPLE: Row = [0, 10, 1, 99, 2, 63, 3, 64, 1, 41, 0, 65, 3, 77, 2, 13];

#[test]
fn standalone_export_runs_in_wasmtime() -> wasmtime::Result<()> {
    let engine = Engine::default();
    let module = Module::from_binary(&engine, &compile(&SAMPLE).unwrap())?;
    assert_eq!(module.imports().len(), 0);
    assert_eq!(module.exports().len(), 1);
    let mut store = Store::new(&engine, ());
    let instance = Instance::new(&mut store, &module, &[])?;
    let mix = instance.get_typed_func::<u32, u32>(&mut store, "mix")?;
    // Known answers from unsigned integer arithmetic outside the emitter.
    for (x, expected) in [
        (0, 0xa7f2d461),
        (1, 0xa7f2d561),
        (255, 0xa73fd761),
        (65535, 0x52f2d761),
        (0xffffff, 0xa7f2d7ae),
        (0x80000000, 0xa7f2d6e1),
        (u32::MAX, 0xa7f2d761),
    ] {
        assert_eq!(mix.call(&mut store, x)?, expected);
    }
    Ok(())
}

#[test]
fn reencode_every_edit() {
    let original = compile(&SAMPLE).unwrap();
    for slot in 0..8 {
        for op in 0..=3 {
            for k in 10..=99 {
                let mut row = SAMPLE;
                row[2 * slot..2 * slot + 2].copy_from_slice(&[op, k]);
                let bytes = patch(&original, slot, op, k).unwrap();
                assert_eq!(extract(&bytes), Some(row));
                assert_eq!(
                    bytes.len(),
                    85 + row.iter().skip(1).step_by(2).filter(|&&v| v >= 64).count()
                );
            }
        }
    }
    for (slot, op, k) in [(8, 0, 10), (0, 4, 10), (1, 0, 9), (1, 0, 100)] {
        assert_eq!(patch(&original, slot, op, k), None);
    }
    assert_eq!(patch(&[], 0, 0, 10), None);
}

#[test]
fn reject_valid_wasm_outside_the_language() {
    let mut bytes = compile(&SAMPLE).unwrap();
    let mut reject = |before: &[u8], after: &[u8]| {
        let offset = bytes
            .windows(before.len())
            .position(|w| w == before)
            .unwrap();
        let slice = offset..offset + before.len();
        bytes[slice.clone()].copy_from_slice(after);
        wasmparser::Validator::new().validate_all(&bytes).unwrap();
        assert_eq!(extract(&bytes), None);
        bytes[slice].copy_from_slice(before);
    };
    reject(b"mix", b"max");
    reject(&[0x41, 10, 0x6a], &[0x41, 9, 0x6a]); // k below minimum
    reject(&[0x41, 10, 0x6a], &[0x41, 10, 0x71]); // i32.and
    reject(&[0x41, 5, 0x77], &[0x41, 6, 0x77]); // wrong rotation
    reject(&[0x41, 5, 0x77], &[0x41, 5, 0x78]); // rotr
    bytes.extend_from_slice(&[0, 2, 1, b'x']); // custom section
    wasmparser::Validator::new().validate_all(&bytes).unwrap();
    assert_eq!(extract(&bytes), None);
}
