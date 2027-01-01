/* tslint:disable */
/* eslint-disable */

/**
 * Transport-agnostic WebAssembly decoder for `.tpk` token containers.
 */
export class WasmTpkDecoder {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Returns `[start_byte, end_byte]` for the compressed payload of `block_idx`.
     */
    block_byte_range(block_idx: number): Float64Array;
    /**
     * Returns the compressed byte length of every block in the shard.
     */
    block_sizes(): Uint32Array;
    block_tokens(): number;
    /**
     * Returns the compression codec name (`"rans_order0"`, `"bigram_lz"`, or `"multimodal_rvq"`).
     */
    codec(): string;
    /**
     * Decodes a pre-fetched compressed block payload into `u32` token IDs (works for both `u16` and `u32` shards).
     */
    decode_block_u32(block_idx: number, payload: Uint8Array | number[]): Uint32Array;
    doc_count(): number | undefined;
    /**
     * Returns the token dtype (`"u16"` or `"u32"`).
     */
    dtype(): string;
    file_len(): number;
    /**
     * Returns the container format version (e.g. `1`).
     */
    format_version(): number;
    has_metadata_crc32(): boolean;
    /**
     * Initializes a decoder from the pre-fetched header+model prefix and footer index bytes.
     */
    constructor(header_and_model: Uint8Array | number[], footer_index_bytes: Uint8Array | number[], footer_offset: number, file_size: number);
    num_blocks(): number;
    /**
     * Parses and validates the trailing 8-byte `footer_offset` against `file_size`.
     */
    static parse_footer_offset(tail8: Uint8Array | number[], file_size: number): number;
    payload_start(): number;
    sha256_hex(): string;
    tensor_shape(): Float64Array | undefined;
    total_tokens(): number;
    vocab_size(): number;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_wasmtpkdecoder_free: (a: number, b: number) => void;
    readonly wasmtpkdecoder_block_byte_range: (a: number, b: number, c: number) => void;
    readonly wasmtpkdecoder_block_sizes: (a: number, b: number) => void;
    readonly wasmtpkdecoder_block_tokens: (a: number) => number;
    readonly wasmtpkdecoder_codec: (a: number, b: number) => void;
    readonly wasmtpkdecoder_decode_block_u32: (a: number, b: number, c: number, d: number, e: number) => void;
    readonly wasmtpkdecoder_doc_count: (a: number, b: number) => void;
    readonly wasmtpkdecoder_dtype: (a: number, b: number) => void;
    readonly wasmtpkdecoder_file_len: (a: number) => number;
    readonly wasmtpkdecoder_format_version: (a: number) => number;
    readonly wasmtpkdecoder_has_metadata_crc32: (a: number) => number;
    readonly wasmtpkdecoder_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => void;
    readonly wasmtpkdecoder_num_blocks: (a: number) => number;
    readonly wasmtpkdecoder_parse_footer_offset: (a: number, b: number, c: number, d: number) => void;
    readonly wasmtpkdecoder_payload_start: (a: number) => number;
    readonly wasmtpkdecoder_sha256_hex: (a: number, b: number) => void;
    readonly wasmtpkdecoder_tensor_shape: (a: number, b: number) => void;
    readonly wasmtpkdecoder_total_tokens: (a: number) => number;
    readonly wasmtpkdecoder_vocab_size: (a: number) => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_add_to_stack_pointer: (a: number) => number;
    readonly __wbindgen_export: (a: number) => void;
    readonly __wbindgen_export2: (a: number, b: number, c: number) => void;
    readonly __wbindgen_export3: (a: number, b: number) => number;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
