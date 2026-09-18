#!/usr/bin/env python3
"""
Read tensor key-value pairs from Mooncake SSD offload bucket/meta files.

The bucket storage backend writes:
  - <bucket_id>.meta   : protobuf-serialized BucketMetadata
  - <bucket_id>.bucket : raw concatenated [key_bytes + value_bytes] per object

BucketMetadata (struct_pb / iguana, protobuf-compatible):
  field 1: data_size   (int64, varint)
  field 2: keys        (repeated string)
  field 3: metadatas   (repeated BucketObjectMetadata)

BucketObjectMetadata:
  field 1: offset    (int64, varint)  — byte offset in .bucket file
  field 2: key_size  (int64, varint)  — length of key bytes
  field 3: data_size (int64, varint)  — length of value bytes

In the .bucket file, each object is laid out as:
  [key_bytes (key_size)] [value_bytes (data_size)]
starting at `offset`.
"""
"""
# 列出所有 key 及大小 python3 scripts/read_offload_kv.py /data0/kv_cache_offload/7330618302465 # 按索引查看某个 value 的张量值（float16） python3 scripts/read_offload_kv.py /data0/kv_cache_offload/7330618302465 \
--dump-value --key-index 0 --dtype float16 # 按索引查看，指定 shape python3 scripts/read_offload_kv.py /data0/kv_cache_offload/7330618302465 \
--dump-value --key-index 0 --dtype float16 --shape 32,128 # 导出所有 value 为 .npz 文件 python3 scripts/read_offload_kv.py /data0/kv_cache_offload/7330618302465 \
--dump-npz output.npz --dtype float16 # 导出原始 bytes python3 scripts/read_offload_kv.py /data0/kv_cache_offload/7330618302465 --raw # 用 torch 解析 python3 scripts/read_offload_kv.py /data0/kv_cache_offload/7330618302465 \
--dump-value --key-index 0 --dtype float16 --use-torch
"""

import argparse
import os
import struct
import sys

# ---------------------------------------------------------------------------
# Minimal protobuf wire-format parser (no external dependency)
# ---------------------------------------------------------------------------

WIRE_VARINT = 0
WIRE_FIXED64 = 1
WIRE_LEN = 2
WIRE_FIXED32 = 5


def _read_varint(buf, pos):
    """Decode a base-128 varint starting at *pos*. Returns (value, new_pos)."""
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("truncated varint")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    return result, pos


def _read_tag(buf, pos):
    """Return (field_number, wire_type, new_pos)."""
    tag, pos = _read_varint(buf, pos)
    field_number = tag >> 3
    wire_type = tag & 0x07
    return field_number, wire_type, pos


def _decode_varint_signed(raw):
    """Interpret an unsigned varint value as a signed int64."""
    if raw >= (1 << 63):
        return raw - (1 << 64)
    return raw


def _parse_bucket_object_metadata(data):
    """Parse a BucketObjectMetadata sub-message."""
    offset = 0
    key_size = 0
    data_size = 0
    pos = 0
    while pos < len(data):
        field_number, wire_type, pos = _read_tag(data, pos)
        if wire_type == WIRE_VARINT:
            val, pos = _read_varint(data, pos)
            val = _decode_varint_signed(val)
            if field_number == 1:
                offset = val
            elif field_number == 2:
                key_size = val
            elif field_number == 3:
                data_size = val
        else:
            pos = _skip_field(data, pos, wire_type)
    return {"offset": offset, "key_size": key_size, "data_size": data_size}


def _skip_field(buf, pos, wire_type):
    """Skip an unknown field at *pos* with the given wire type."""
    if wire_type == WIRE_VARINT:
        _, pos = _read_varint(buf, pos)
    elif wire_type == WIRE_FIXED64:
        pos += 8
    elif wire_type == WIRE_LEN:
        length, pos = _read_varint(buf, pos)
        pos += length
    elif wire_type == WIRE_FIXED32:
        pos += 4
    else:
        raise ValueError(f"unsupported wire type {wire_type}")
    return pos


def parse_meta_file(meta_path):
    """Parse a .meta file and return (keys, metadatas, data_size)."""
    with open(meta_path, "rb") as f:
        raw = f.read()

    keys = []
    metadatas = []
    data_size = 0
    pos = 0

    while pos < len(raw):
        field_number, wire_type, pos = _read_tag(raw, pos)
        if wire_type == WIRE_VARINT:
            val, pos = _read_varint(raw, pos)
            val = _decode_varint_signed(val)
            if field_number == 1:  # data_size
                data_size = val
        elif wire_type == WIRE_LEN:
            length, pos = _read_varint(raw, pos)
            sub = raw[pos : pos + length]
            pos += length
            if field_number == 2:  # keys (repeated string)
                keys.append(sub.decode("utf-8"))
            elif field_number == 3:  # metadatas (repeated message)
                metadatas.append(_parse_bucket_object_metadata(sub))
        else:
            pos = _skip_field(raw, pos, wire_type)

    return keys, metadatas, data_size


# ---------------------------------------------------------------------------
# Bucket data reader
# ---------------------------------------------------------------------------


def read_bucket_entries(bucket_path, keys, metadatas):
    """Read key-value pairs from the .bucket file.

    Returns a list of dicts: {key, value (bytes), offset, key_size, data_size}.
    """
    entries = []
    with open(bucket_path, "rb") as f:
        for i, meta in enumerate(metadatas):
            offset = meta["offset"]
            key_size = meta["key_size"]
            data_size = meta["data_size"]

            f.seek(offset)
            key_bytes = f.read(key_size)
            value_bytes = f.read(data_size)

            # Prefer the key string from metadata; fall back to bucket bytes
            key = keys[i] if i < len(keys) else key_bytes.decode("utf-8", errors="replace")

            entries.append(
                {
                    "key": key,
                    "value": value_bytes,
                    "offset": offset,
                    "key_size": key_size,
                    "data_size": data_size,
                }
            )
    return entries


# ---------------------------------------------------------------------------
# Tensor interpretation helpers (optional, requires numpy / torch)
# ---------------------------------------------------------------------------

_DTYPE_MAP = {
    # numpy dtype string -> (numpy dtype, itemsize)
    "float16": ("f2", 2),
    "float32": ("f4", 4),
    "float64": ("f8", 8),
    "bfloat16": (None, 2),  # numpy has no native bfloat16; use torch or reinterpret
    "int8": ("i1", 1),
    "int16": ("i2", 2),
    "int32": ("i4", 4),
    "int64": ("i8", 8),
    "uint8": ("u1", 1),
    "bool": ("?", 1),
}


def bytes_to_numpy(value_bytes, dtype="float16", shape=None):
    """Convert raw bytes to a numpy array.

    Args:
        value_bytes: Raw value data from the bucket file.
        dtype: One of float16, float32, float64, bfloat16, int8, int16,
               int32, int64, uint8, bool.
        shape: Optional tuple describing the tensor shape. If None, a 1-D
               array of appropriate length is returned.
    """
    import numpy

    if dtype not in _DTYPE_MAP:
        raise ValueError(f"unsupported dtype '{dtype}'")

    np_dtype, itemsize = _DTYPE_MAP[dtype]

    if len(value_bytes) % itemsize != 0:
        raise ValueError(
            f"data size {len(value_bytes)} is not a multiple of "
            f"itemsize {itemsize} for dtype '{dtype}'"
        )

    if dtype == "bfloat16":
        # Reinterpret as uint16, then upcast to float32
        arr = numpy.frombuffer(value_bytes, dtype="u2")
        # bfloat16 bit pattern: upper 16 bits of float32
        u32 = arr.astype(numpy.uint32) << 16
        arr = u32.view(numpy.float32)
    else:
        arr = numpy.frombuffer(value_bytes, dtype=numpy.dtype(np_dtype))

    if shape is not None:
        expected = 1
        for dim in shape:
            expected *= dim
        if expected != arr.size:
            raise ValueError(
                f"shape {shape} expects {expected} elements, "
                f"but data has {arr.size} elements"
            )
        arr = arr.reshape(shape)
    return arr


def bytes_to_torch(value_bytes, dtype="float16", shape=None):
    """Convert raw bytes to a torch tensor (requires torch)."""
    import torch

    torch_dtype = getattr(torch, dtype, None)
    if torch_dtype is None:
        raise ValueError(f"unsupported torch dtype '{dtype}'")

    tensor = torch.frombuffer(value_bytes, dtype=torch_dtype)
    if shape is not None:
        tensor = tensor.view(shape)
    return tensor


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(
        description="Read KV tensor key-value pairs from Mooncake SSD offload files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  # List all keys and their sizes
  python read_offload_kv.py /data0/kv_cache_offload/7330618302465

  # Dump value of a specific key as a float16 numpy array with given shape
  python read_offload_kv.py /data0/kv_cache_offload/7330618302465 \\
      --dump-value --key "some_key" --dtype float16 --shape 32,128

  # Dump all values as numpy arrays to a .npz file
  python read_offload_kv.py /data0/kv_cache_offload/7330618302465 \\
      --dump-npz output.npz --dtype float16
""",
    )
    parser.add_argument(
        "prefix",
        help="Path prefix for the bucket/meta files (e.g. /data0/kv_cache_offload/7330618302465). "
        "The script will read <prefix>.meta and <prefix>.bucket.",
    )
    parser.add_argument(
        "--dump-value",
        action="store_true",
        help="Dump the value of the key specified by --key.",
    )
    parser.add_argument(
        "--key",
        help="Object key to dump (used with --dump-value). "
        "If omitted, dump all values.",
    )
    parser.add_argument(
        "--key-index",
        type=int,
        default=None,
        help="Index of the object to dump (used with --dump-value). "
        "Useful when keys contain null bytes that are hard to pass on the command line.",
    )
    parser.add_argument(
        "--dtype",
        default="float16",
        help="Data type of the tensor value (default: float16). "
        "Options: float16, float32, float64, bfloat16, int8, int16, int32, int64, uint8, bool.",
    )
    parser.add_argument(
        "--shape",
        type=str,
        default=None,
        help="Comma-separated tensor shape (e.g. 32,128). "
        "If omitted, a 1-D array is returned.",
    )
    parser.add_argument(
        "--dump-npz",
        metavar="PATH",
        default=None,
        help="Save all key-value pairs as a .npz file (requires numpy).",
    )
    parser.add_argument(
        "--use-torch",
        action="store_true",
        help="Use torch instead of numpy for tensor conversion.",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Dump raw key and value bytes to files (key_<i>.bin, value_<i>.bin).",
    )

    args = parser.parse_args()

    meta_path = args.prefix + ".meta"
    bucket_path = args.prefix + ".bucket"

    if not os.path.exists(meta_path):
        print(f"Error: meta file not found: {meta_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(bucket_path):
        print(f"Error: bucket file not found: {bucket_path}", file=sys.stderr)
        sys.exit(1)

    # 1. Parse metadata
    keys, metadatas, data_size = parse_meta_file(meta_path)
    print(f"Bucket metadata for: {args.prefix}")
    print(f"  data_size (total value+key bytes): {data_size}")
    print(f"  number of objects: {len(keys)}")
    print()

    # 2. Read bucket entries
    entries = read_bucket_entries(bucket_path, keys, metadatas)

    # 3. List entries
    for i, entry in enumerate(entries):
        key_display = entry["key"]
        if len(key_display) > 80:
            key_display = key_display[:77] + "..."
        print(
            f"  [{i}] key={key_display!r}\n"
            f"      offset={entry['offset']}, key_size={entry['key_size']}, "
            f"data_size={entry['data_size']}"
        )

    if args.dump_value or args.dump_npz or args.raw:
        print()

    # 4. Optional: dump a specific value
    if args.dump_value:
        shape = None
        if args.shape:
            shape = tuple(int(x) for x in args.shape.split(","))

        target_entries = entries
        if args.key_index is not None:
            if args.key_index < 0 or args.key_index >= len(entries):
                print(f"Error: index out of range: {args.key_index} "
                      f"(0..{len(entries) - 1})", file=sys.stderr)
                sys.exit(1)
            target_entries = [entries[args.key_index]]
        elif args.key:
            target_entries = [e for e in entries if e["key"] == args.key]
            if not target_entries:
                print(f"Error: key not found: {args.key}", file=sys.stderr)
                sys.exit(1)

        for entry in target_entries:
            value_bytes = entry["value"]
            print(f"\nKey: {entry['key']}")
            print(f"  data_size: {entry['data_size']} bytes")

            if args.use_torch:
                tensor = bytes_to_torch(value_bytes, dtype=args.dtype, shape=shape)
                print(f"  torch tensor (dtype={args.dtype}, shape={tuple(tensor.shape)}):")
                print(f"  {tensor}")
            else:
                import numpy

                arr = bytes_to_numpy(value_bytes, dtype=args.dtype, shape=shape)
                print(f"  numpy array (dtype={arr.dtype}, shape={arr.shape}):")
                print(f"  {arr}")

    # 5. Optional: dump all values to npz
    if args.dump_npz:
        import numpy

        shape = None
        if args.shape:
            shape = tuple(int(x) for x in args.shape.split(","))

        arrays = {}
        for entry in entries:
            # npz keys cannot contain '/' and have length limits
            safe_key = entry["key"].replace("/", "_")
            if len(safe_key) > 100:
                # Use a truncated key with index
                safe_key = safe_key[:97] + f"_{entries.index(entry)}"
            arr = bytes_to_numpy(entry["value"], dtype=args.dtype, shape=shape)
            arrays[safe_key] = arr

        numpy.savez(args.dump_npz, **arrays)
        print(f"\nSaved {len(arrays)} arrays to {args.dump_npz}")

    # 6. Optional: dump raw bytes
    if args.raw:
        out_dir = os.getcwd()
        for i, entry in enumerate(entries):
            key_path = os.path.join(out_dir, f"key_{i}.bin")
            val_path = os.path.join(out_dir, f"value_{i}.bin")
            with open(key_path, "wb") as f:
                f.write(entry["key"].encode("utf-8"))
            with open(val_path, "wb") as f:
                f.write(entry["value"])
            print(f"  Saved key_{i}.bin ({entry['key_size']} bytes), "
                  f"value_{i}.bin ({entry['data_size']} bytes)")


if __name__ == "__main__":
    main()
