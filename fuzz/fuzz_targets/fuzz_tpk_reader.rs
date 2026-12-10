#![no_main]

use libfuzzer_sys::fuzz_target;
use tokpack_core::{Dtype, TpkReader};

fuzz_target!(|data: &[u8]| {
    let Ok(reader) = TpkReader::open_bytes(data.to_vec()) else {
        return;
    };

    let header = reader.header();
    if header.block_tokens <= 65_536 && header.num_blocks <= 64 {
        match header.dtype {
            Dtype::U16 => {
                let mut blk = Vec::new();
                if header.num_blocks > 0 {
                    for idx in [0, header.num_blocks / 2, header.num_blocks - 1] {
                        let _ = reader.read_block_u16(idx, &mut blk);
                    }
                }
                let mut range = Vec::new();
                let _ = reader.read_range_u16(0, 16, &mut range);
                let tail_start = header.total_tokens.saturating_sub(16);
                let _ = reader.read_range_u16(tail_start, 16, &mut range);
                if header.total_tokens <= 65_536 {
                    let _ = reader.read_all_u16();
                }
            }
            Dtype::U32 => {
                let mut blk = Vec::new();
                if header.num_blocks > 0 {
                    for idx in [0, header.num_blocks / 2, header.num_blocks - 1] {
                        let _ = reader.read_block_u32(idx, &mut blk);
                    }
                }
                let mut range = Vec::new();
                let _ = reader.read_range_u32(0, 16, &mut range);
                let tail_start = header.total_tokens.saturating_sub(16);
                let _ = reader.read_range_u32(tail_start, 16, &mut range);
                if header.total_tokens <= 65_536 {
                    let _ = reader.read_all_u32();
                }
            }
        }
        let _ = reader.verify_sha256();
    }
});
