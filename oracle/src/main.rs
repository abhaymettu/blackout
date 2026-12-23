use blackout::{Row, compile, extract, patch};
use std::{env, error::Error, fs};

const USAGE: &str = "usage:
  blackout compile OUT.wasm OP0 K0 ... OP7 K7
  blackout patch IN.wasm OUT.wasm SLOT OP K
  blackout patch IN.wasm OUT.wasm OP0 K0 ... OP7 K7
  blackout inspect IN.wasm
SLOT is 0..7. OP is 0=add, 1=sub, 2=xor, 3=mul. K is 10..99.";

fn program(data: &[String]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut row: Row = [0; 16];
    for (dst, src) in row.iter_mut().zip(data) {
        *dst = src.parse()?;
    }
    compile(&row).ok_or_else(|| "invalid op or constant".into())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, out, data @ ..] if cmd == "compile" && data.len() == 16 => {
            fs::write(out, program(data)?)?;
        }
        [cmd, input, out, data @ ..] if cmd == "patch" && data.len() == 16 => {
            extract(&fs::read(input)?).ok_or("invalid mix module")?;
            fs::write(out, program(data)?)?;
        }
        [cmd, input, out, slot, op, k] if cmd == "patch" => {
            let bytes = patch(&fs::read(input)?, slot.parse()?, op.parse()?, k.parse()?)
                .ok_or("invalid mix module or edit")?;
            fs::write(out, bytes)?;
        }
        [cmd, input] if cmd == "inspect" => {
            let row = extract(&fs::read(input)?).ok_or("invalid mix module")?;
            println!("{row:?}");
        }
        _ => return Err(USAGE.into()),
    }
    Ok(())
}
