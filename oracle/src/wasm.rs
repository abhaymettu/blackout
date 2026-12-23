//! The public module contains exactly one exported, straight-line function.
//! The checker inlines the same instructions twice per iteration.
use wasm_encoder::{
    BlockType, CodeSection, ExportKind, ExportSection, Function, FunctionSection, Instruction::*,
    Module, TypeSection, ValType::I32,
};
use wasmparser::{Operator as Op, Parser, Payload, Validator};

pub const ROT: [u8; 8] = [5, 11, 17, 7, 13, 3, 19, 23];
pub type Row = [u8; 16];

pub fn legal(row: &Row) -> bool {
    row.chunks_exact(2)
        .all(|p| p[0] <= 3 && (10..=99).contains(&p[1]))
}

fn module(name: &str, params: &[wasm_encoder::ValType], returns: usize, body: Function) -> Vec<u8> {
    let mut types = TypeSection::new();
    types
        .ty()
        .function(params.iter().copied(), std::iter::repeat_n(I32, returns));
    let mut m = Module::new();
    m.section(&types);
    m.section(FunctionSection::new().function(0));
    m.section(ExportSection::new().export(name, ExportKind::Func, 0));
    m.section(CodeSection::new().function(&body));
    m.finish()
}

// Input is on the stack. In particular, i32.const 64..99 requires signed
// LEB128 with *two* bytes. Re-encode after edits that cross this boundary.
fn mix(f: &mut Function, row: &Row) {
    for (pair, rot) in row.chunks_exact(2).zip(ROT) {
        let op = match pair[0] {
            0 => I32Add,
            1 => I32Sub,
            2 => I32Xor,
            3 => I32Mul,
            _ => unreachable!("checked row"),
        };
        f.instruction(&I32Const(pair[1].into()))
            .instruction(&op)
            .instruction(&I32Const(rot.into()))
            .instruction(&I32Rotl);
    }
}

pub fn compile(row: &Row) -> Option<Vec<u8>> {
    if !legal(row) {
        return None;
    }
    let mut f = Function::new([]);
    f.instruction(&LocalGet(0));
    mix(&mut f, row);
    f.instruction(&End);
    Some(module("mix", &[I32], 1, f))
}

pub fn extract(bytes: &[u8]) -> Option<Row> {
    // A canonical mix module is at most 93 bytes. Bound the parser even for
    // untrusted input, and require Wasm structural and type validity first.
    if !(85..=93).contains(&bytes.len()) {
        return None;
    }
    Validator::new().validate_all(bytes).ok()?;
    for payload in Parser::new(0).parse_all(bytes) {
        if let Payload::CodeSectionEntry(body) = payload.ok()? {
            let mut reader = body.get_operators_reader().ok()?;
            let Op::LocalGet { local_index: 0 } = reader.read().ok()? else {
                return None;
            };
            let mut row = [0; 16];
            for (pair, rot) in row.chunks_exact_mut(2).zip(ROT) {
                let Op::I32Const { value: k @ 10..=99 } = reader.read().ok()? else {
                    return None;
                };
                pair[0] = match reader.read().ok()? {
                    Op::I32Add => 0,
                    Op::I32Sub => 1,
                    Op::I32Xor => 2,
                    Op::I32Mul => 3,
                    _ => return None,
                };
                pair[1] = k as u8;
                let Op::I32Const { value } = reader.read().ok()? else {
                    return None;
                };
                if value != i32::from(rot) || !matches!(reader.read().ok()?, Op::I32Rotl) {
                    return None;
                }
            }
            // Enforce the entire envelope too: type, export, indices, locals,
            // no imports, extra code, custom sections, or overlong encodings.
            return (compile(&row)? == bytes).then_some(row);
        }
    }
    None
}

pub fn patch(bytes: &[u8], slot: usize, op: u8, k: u8) -> Option<Vec<u8>> {
    let mut row = extract(bytes)?;
    row.chunks_exact_mut(2).nth(slot)?.copy_from_slice(&[op, k]);
    compile(&row)
}

// Closed, memoryless Wasm module: (check (param limit i32) (result i32 x4)).
// The loop always runs to limit, including after a counterexample.
pub(crate) fn checker(spec: &Row, candidate: &Row) -> Vec<u8> {
    const LIMIT: u32 = 0;
    const X: u32 = 1;
    const MATCHES: u32 = 2;
    const FIRST: u32 = 3;
    const EXPECTED: u32 = 4;
    const ACTUAL: u32 = 5;
    const LEFT: u32 = 6;
    const RIGHT: u32 = 7;

    let mut f = Function::new([(7, I32)]);
    f.instruction(&I32Const(-1))
        .instruction(&LocalSet(FIRST))
        .instruction(&Loop(BlockType::Empty))
        .instruction(&LocalGet(X));
    mix(&mut f, spec);
    f.instruction(&LocalTee(LEFT)).instruction(&LocalGet(X));
    mix(&mut f, candidate);
    f.instruction(&LocalTee(RIGHT))
        .instruction(&I32Eq)
        .instruction(&If(BlockType::Empty))
        .instruction(&LocalGet(MATCHES))
        .instruction(&I32Const(1))
        .instruction(&I32Add)
        .instruction(&LocalSet(MATCHES))
        .instruction(&Else)
        .instruction(&LocalGet(FIRST))
        .instruction(&I32Const(-1))
        .instruction(&I32Eq)
        .instruction(&If(BlockType::Empty))
        .instruction(&LocalGet(X))
        .instruction(&LocalSet(FIRST))
        .instruction(&LocalGet(LEFT))
        .instruction(&LocalSet(EXPECTED))
        .instruction(&LocalGet(RIGHT))
        .instruction(&LocalSet(ACTUAL))
        .instruction(&End)
        .instruction(&End)
        .instruction(&LocalGet(X))
        .instruction(&I32Const(1))
        .instruction(&I32Add)
        .instruction(&LocalTee(X))
        .instruction(&LocalGet(LIMIT))
        .instruction(&I32LtU)
        .instruction(&BrIf(0))
        .instruction(&End);
    for local in [MATCHES, FIRST, EXPECTED, ACTUAL] {
        f.instruction(&LocalGet(local));
    }
    f.instruction(&End);
    module("check", &[I32], 4, f)
}

fn splat(x: u8) -> wasm_encoder::Instruction<'static> {
    V128Const(i128::from(x) * 0x00000001_00000001_00000001_00000001)
}

// Vector lowering of the same eight operations. SIMD has no lane-wise rotate,
// so lower rotl to two immediate shifts and OR on wrapping i32x4 lanes.
fn mix4(f: &mut Function, row: &Row, tmp: u32) {
    for (pair, rot) in row.chunks_exact(2).zip(ROT) {
        let op = match pair[0] {
            0 => I32x4Add,
            1 => I32x4Sub,
            2 => V128Xor,
            3 => I32x4Mul,
            _ => unreachable!("checked row"),
        };
        f.instruction(&splat(pair[1]))
            .instruction(&op)
            .instruction(&LocalTee(tmp))
            .instruction(&I32Const(rot.into()))
            .instruction(&I32x4Shl)
            .instruction(&LocalGet(tmp))
            .instruction(&I32Const(32 - i32::from(rot)))
            .instruction(&I32x4ShrU)
            .instruction(&V128Or);
    }
}

// As above, with a four-input stride. The limit must be divisible by four.
pub(crate) fn checker4(spec: &Row, candidate: &Row) -> Vec<u8> {
    const LIMIT: u32 = 0;
    const FIRST: u32 = 1;
    const MASK: u32 = 2;
    const X: u32 = 3;
    const TMP: u32 = 4;
    const EQ: u32 = 5;
    const MATCHES: u32 = 6;

    let mut f = Function::new([(2, I32), (4, wasm_encoder::ValType::V128)]);
    f.instruction(&I32Const(-1))
        .instruction(&LocalSet(FIRST))
        .instruction(&V128Const(0x00000003_00000002_00000001_00000000))
        .instruction(&LocalSet(X))
        .instruction(&Loop(BlockType::Empty))
        .instruction(&LocalGet(MATCHES))
        .instruction(&LocalGet(X));
    mix4(&mut f, spec, TMP);
    f.instruction(&LocalGet(X));
    mix4(&mut f, candidate, TMP);
    // A true SIMD comparison is -1. Accumulate four counts without branches.
    f.instruction(&I32x4Eq)
        .instruction(&LocalTee(EQ))
        .instruction(&I32x4Sub)
        .instruction(&LocalSet(MATCHES))
        .instruction(&LocalGet(FIRST))
        .instruction(&I32Const(-1))
        .instruction(&I32Eq)
        .instruction(&If(BlockType::Empty))
        .instruction(&LocalGet(EQ))
        .instruction(&I32x4Bitmask)
        .instruction(&I32Const(15))
        .instruction(&I32Xor)
        .instruction(&LocalTee(MASK))
        .instruction(&If(BlockType::Empty))
        .instruction(&LocalGet(X))
        .instruction(&I32x4ExtractLane(0))
        .instruction(&LocalGet(MASK))
        .instruction(&I32Ctz)
        .instruction(&I32Add)
        .instruction(&LocalSet(FIRST))
        .instruction(&End)
        .instruction(&End)
        .instruction(&LocalGet(X))
        .instruction(&splat(4))
        .instruction(&I32x4Add)
        .instruction(&LocalTee(X))
        .instruction(&I32x4ExtractLane(0))
        .instruction(&LocalGet(LIMIT))
        .instruction(&I32LtU)
        .instruction(&BrIf(0))
        .instruction(&End);
    for lane in 0..4 {
        f.instruction(&LocalGet(MATCHES))
            .instruction(&I32x4ExtractLane(lane));
        if lane != 0 {
            f.instruction(&I32Add);
        }
    }
    f.instruction(&LocalGet(FIRST));
    for row in [spec, candidate] {
        f.instruction(&LocalGet(FIRST))
            .instruction(&I32Const(-1))
            .instruction(&I32Eq)
            .instruction(&If(BlockType::Result(I32)))
            .instruction(&I32Const(0))
            .instruction(&Else)
            .instruction(&LocalGet(FIRST));
        mix(&mut f, row);
        f.instruction(&End);
    }
    f.instruction(&End);
    module("check", &[I32], 4, f)
}
