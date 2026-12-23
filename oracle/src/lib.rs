mod wasm;

use rayon::prelude::*;
use std::{ffi::c_int, panic::catch_unwind, ptr, slice, sync::LazyLock};
use wasmtime::{Config, Engine, Instance, Module, OptLevel, Store};

pub use wasm::{Row, compile, extract, patch};

const INVALID: c_int = 1;
const RUNTIME: c_int = 2;
const PANIC: c_int = 3;

static ENGINE: LazyLock<wasmtime::Result<Engine>> = LazyLock::new(|| {
    let mut cfg = Config::new();
    // Avoid installing process-wide signal handlers inside the Python host.
    cfg.signals_based_traps(false)
        .wasm_backtrace_max_frames(None)
        .cranelift_opt_level(OptLevel::Speed);
    Engine::new(&cfg)
});

fn compare(engine: &Engine, limit: u32, spec: &Row, patch: &Row) -> wasmtime::Result<[u32; 4]> {
    // Avoid the larger SIMD module's JIT cost for short domains. With eight
    // vCPUs the four-lane loop won both paired runs at 21 and 24 bits.
    let bytes = if limit >= 1 << 21 {
        wasm::checker4(spec, patch)
    } else {
        wasm::checker(spec, patch)
    };
    let module = Module::from_binary(engine, &bytes)?;
    let mut store = Store::new(engine, ());
    let instance = Instance::new(&mut store, &module, &[])?;
    let check = instance.get_typed_func::<u32, (u32, u32, u32, u32)>(&mut store, "check")?;
    let (matches, first, expected, actual) = check.call(&mut store, limit)?;
    Ok([matches, first, expected, actual])
}

/// Compare packed programs over the full domain. See blackout.h for status codes.
///
/// # Safety
/// For n > 0 the inputs must each hold 16*n readable bytes throughout the call.
/// Results must be disjoint from them and hold 4*n writable, aligned u32 values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bo_check(
    n: u32,
    bits: u32,
    spec: *const u8,
    patch: *const u8,
    results: *mut u32,
) -> c_int {
    catch_unwind(|| {
        let n = n as usize;
        if !(1..=27).contains(&bits) || n > isize::MAX as usize / 16 {
            return INVALID;
        }
        if n == 0 {
            return 0;
        }
        if spec.is_null() || patch.is_null() || results.is_null() || !results.is_aligned() {
            return INVALID;
        }
        // SAFETY: the C contract supplies both lengths, Row has alignment 1.
        let (spec, patch) = unsafe {
            (
                slice::from_raw_parts(spec.cast::<Row>(), n),
                slice::from_raw_parts(patch.cast::<Row>(), n),
            )
        };
        if !spec.iter().chain(patch).all(wasm::legal) {
            return INVALID;
        }
        let Ok(engine) = ENGINE.as_ref() else {
            return RUNTIME;
        };
        let rows: wasmtime::Result<Vec<_>> = spec
            .par_iter()
            .zip(patch)
            .map(|(a, b)| compare(engine, 1 << bits, a, b))
            .collect();
        let Ok(rows) = rows else { return RUNTIME };
        // SAFETY: output length and disjointness per caller. Commit only on success.
        unsafe { ptr::copy_nonoverlapping(rows.as_ptr().cast::<u32>(), results, 4 * n) };
        0
    })
    .unwrap_or(PANIC)
}

/// Validate a canonical mix module and write its 16 bytes of program data.
///
/// # Safety
/// wasm must reference len readable bytes and row_out 16 writable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bo_validate(wasm: *const u8, len: usize, row_out: *mut u8) -> c_int {
    catch_unwind(|| {
        if wasm.is_null() || row_out.is_null() || len > isize::MAX as usize {
            return INVALID;
        }
        // SAFETY: input length per caller, byte-aligned. No borrow survives the copy.
        let bytes = unsafe { slice::from_raw_parts(wasm, len) };
        let Some(row) = extract(bytes) else {
            return INVALID;
        };
        unsafe { ptr::copy_nonoverlapping(row.as_ptr(), row_out, row.len()) };
        0
    })
    .unwrap_or(PANIC)
}
