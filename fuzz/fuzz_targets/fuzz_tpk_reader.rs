#![no_main]

use libfuzzer_sys::fuzz_target;
use tokpack_core::{Dtype, TpkReader};

fuzz_target!(|data: &[u8]| {
    let Ok(reader) = TpkReader::open_bytes(data.to_vec()) else {
        return;
    };

    let header = reader.header();
    if let Some(doc_count) = reader.doc_count() {
        if doc_count > 0 {
            let _ = reader.doc_range(0);
            let _ = reader.doc_range(doc_count - 1);
            let _ = reader.doc_range(doc_count);
        }
    } else {
        let _ = reader.doc_range(0);
    }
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
                if let Some(doc_count) = reader.doc_count() {
                    if doc_count > 0 {
                        let mut doc = Vec::new();
                        let _ = reader.read_doc_u16(0, &mut doc);
                        let _ = reader.read_doc_u16(doc_count - 1, &mut doc);
                    }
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
                if let Some(doc_count) = reader.doc_count() {
                    if doc_count > 0 {
                        let mut doc = Vec::new();
                        let _ = reader.read_doc_u32(0, &mut doc);
                        let _ = reader.read_doc_u32(doc_count - 1, &mut doc);
                    }
                }
            }
        }
        let _ = reader.verify_sha256();
    }
});
