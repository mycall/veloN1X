#[path = "../../src/positioned_io.rs"]
mod positioned_io;
use positioned_io::FileExt;
use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
};
fn main() -> std::io::Result<()> {
    let path = std::env::args_os().nth(1).unwrap();
    let mut sequential = File::open(&path)?;
    let end = sequential.metadata()?.len();
    let shared = File::open(&path)?;
    std::thread::scope(|s| -> std::io::Result<()> {
        let mut handles = Vec::new();
        for offset in [(1 << 31) - 1, 1 << 31, (1 << 32) - 1, 1 << 32, end - 4096] {
            sequential.seek(SeekFrom::Start(offset))?;
            let mut reference = vec![0; 4096];
            sequential.read_exact(&mut reference)?;
            let file = &shared;
            handles.push(s.spawn(move || {
                let mut bytes = [0; 4096];
                for _ in 0..64 {
                    file.read_exact_at(&mut bytes, offset).unwrap();
                    assert_eq!(&bytes[..], &reference[..]);
                }
            }));
        }
        for h in handles {
            h.join().unwrap();
        }
        Ok(())
    })?;
    assert_eq!(
        shared
            .read_exact_at(&mut [0; 8], end - 3)
            .unwrap_err()
            .kind(),
        std::io::ErrorKind::UnexpectedEof
    );
    println!("320 concurrent positioned reads matched, including offsets on both sides of 4 GiB; short EOF detected");
    Ok(())
}
