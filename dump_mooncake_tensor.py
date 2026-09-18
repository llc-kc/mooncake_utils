#!/usr/bin/env python3

import argparse
import hashlib
import os
import sys

import torch
from mooncake import store as mooncake_store
from mooncake.store import MooncakeDistributedStore


"""
Dump one or more Mooncake objects into a single PyTorch .pt file.

The saved object is a plain dictionary:

    {
        "mooncake-key-1": tensor_or_raw_uint8,
        "mooncake-key-2": tensor_or_raw_uint8,
    }

Objects written through put_tensor/pub_tensor are restored to their original
tensor dtype and shape. Objects written through put/put_from/batch_put_from or
batch_put_from_multi_buffers are saved losslessly as one-dimensional uint8
tensors because those APIs do not persist semantic dtype/shape information.

Usage:

    export MOONCAKE_LOCAL_HOSTNAME="10.13.24.208"
    export MOONCAKE_TE_META_DATA_SERVER="http://10.13.24.208:9080/metadata"
    export MOONCAKE_MASTER="10.13.24.208:50081"
    export MOONCAKE_PROTOCOL="rdma"
    export MOONCAKE_DEVICE="mlx5_0,mlx5_1"
    export MOONCAKE_DEBUG_LOCAL_BUFFER_SIZE=$((1024 * 1024 * 1024))

    python3 dump_mooncake_tensor.py \
        --output /tmp/mooncake-debug/dump.pt \
        key_1 key_2 key_3

Keys can also be read from a text file, one key per line:

    python3 dump_mooncake_tensor.py \
        --output /tmp/mooncake-debug/dump.pt \
        --keys-file keys.txt

Load the result with:

    values = torch.load("/tmp/mooncake-debug/dump.pt", map_location="cpu")
    value = values["key_1"]
"""


MOONCAKE_TENSOR_MAGIC = 0x4D4F4F4E


def is_tensor_encoded(payload: bytes) -> bool:
    if len(payload) < 4:
        return False
    magic = int.from_bytes(payload[:4], byteorder="little", signed=False)
    return magic == MOONCAKE_TENSOR_MAGIC


def load_requested_keys(args: argparse.Namespace) -> list[str]:
    keys = list(args.keys)

    if args.keys_file:
        with open(args.keys_file, "r", encoding="utf-8") as file:
            for line in file:
                key = line.strip()
                if key and not key.startswith("#"):
                    keys.append(key)

    return list(dict.fromkeys(keys))


def fetch_mooncake_value(store, key: str) -> tuple[torch.Tensor, dict]:
    stored_size = store.get_size(key)
    if stored_size < 0:
        raise RuntimeError(f"get_size failed: result={stored_size}")

    payload = store.get(key)
    if payload is None:
        raise RuntimeError("store.get returned None")
    if not isinstance(payload, bytes):
        payload = bytes(payload)

    actual_size = len(payload)
    if actual_size != stored_size:
        raise RuntimeError(
            f"object size mismatch: stored_size={stored_size}, "
            f"actual_size={actual_size}"
        )

    encoding = "raw_buffer"
    value = None

    # Check the tensor magic first so ordinary raw buffers do not emit
    # "Invalid tensor metadata" from the C++ extension.
    if is_tensor_encoded(payload) and hasattr(mooncake_store, "_deserialize_tensor"):
        try:
            decoded = mooncake_store._deserialize_tensor(payload)
            if decoded is not None:
                value = decoded.detach().cpu().contiguous()
                encoding = "mooncake_tensor"
        except Exception as exc:
            print(
                "  tensor metadata validation failed; "
                f"saving as raw bytes instead: {exc}"
            )

    if value is None:
        # clone() detaches the tensor from the temporary bytearray backing it.
        value = torch.frombuffer(bytearray(payload), dtype=torch.uint8).clone()

    info = {
        "encoding": encoding,
        "stored_size": stored_size,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "shape": tuple(value.shape),
        "dtype": str(value.dtype),
    }
    return value, info


def build_store_config() -> dict:
    return {
        "local_hostname": os.getenv(
            "MOONCAKE_DEBUG_LOCAL_HOSTNAME",
            os.getenv("MOONCAKE_LOCAL_HOSTNAME", "10.13.24.208"),
        ),
        "metadata_server": os.getenv(
            "MOONCAKE_TE_META_DATA_SERVER",
            "http://10.13.24.208:9080/metadata",
        ),
        "master_server_addr": os.getenv(
            "MOONCAKE_MASTER",
            "10.13.24.208:50081",
        ),
        "protocol": os.getenv("MOONCAKE_PROTOCOL", "rdma"),
        "rdma_devices": os.getenv("MOONCAKE_DEVICE", "mlx5_0,mlx5_1"),
        # The dumper is a read-only client and contributes no storage segment.
        "global_segment_size": 0,
        "local_buffer_size": int(
            os.getenv(
                "MOONCAKE_DEBUG_LOCAL_BUFFER_SIZE",
                str(1024 * 1024 * 1024),
            )
        ),
        "enable_ssd_offload": False,
        "ssd_offload_path": "",
        "tenant_id": os.getenv("MOONCAKE_TENANT_ID", "default"),
        "enable_client_http_server": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Dump Mooncake objects into one .pt dictionary mapping each "
            "Mooncake key to its tensor or lossless raw uint8 value."
        )
    )
    parser.add_argument("keys", nargs="*", help="Mooncake keys to dump")
    parser.add_argument(
        "--keys-file",
        help="Text file containing one Mooncake key per line",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        help="Output .pt file",
    )
    args = parser.parse_args()

    keys = load_requested_keys(args)
    if not keys:
        parser.error("provide at least one key or use --keys-file")

    output = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output), exist_ok=True)

    config = build_store_config()
    print("Connecting to Mooncake:")
    print(f"  master:   {config['master_server_addr']}")
    print(f"  metadata: {config['metadata_server']}")
    print(f"  client:   {config['local_hostname']}")
    print(f"  protocol: {config['protocol']}")
    print(f"  devices:  {config['rdma_devices']}")
    print(f"  key count: {len(keys)}")
    print(f"  output:    {output}")

    store = MooncakeDistributedStore()
    rc = store.setup(config)
    if rc != 0:
        raise RuntimeError(f"Mooncake setup failed: rc={rc}")

    values: dict[str, torch.Tensor] = {}
    failures: list[tuple[str, str]] = []

    try:
        health = store.health_check()
        print(f"health_check={health}")
        if health != 0:
            raise RuntimeError(f"Mooncake health check failed: {health}")

        for index, key in enumerate(keys, start=1):
            print(f"\n[{index}/{len(keys)}] Fetching key={key!r}")
            try:
                exists = store.is_exist(key)
                print(f"  is_exist={exists}")
                if exists != 1:
                    raise KeyError(f"key does not exist or query failed: {exists}")

                value, info = fetch_mooncake_value(store, key)
                values[key] = value

                print(f"  encoding={info['encoding']}")
                print(f"  stored_size={info['stored_size']}")
                print(f"  shape={info['shape']}")
                print(f"  dtype={info['dtype']}")
                print(f"  sha256={info['sha256']}")
            except Exception as exc:
                failures.append((key, str(exc)))
                print(f"  FAILED: {exc}", file=sys.stderr)
    finally:
        store.close()

    if not values:
        raise RuntimeError("no Mooncake objects were fetched successfully")

    # The top-level object is exactly the requested key -> value mapping.
    torch.save(values, output)

    print("\nDump summary:")
    print(f"  saved file: {output}")
    print(f"  succeeded:  {len(values)}")
    print(f"  failed:     {len(failures)}")
    for key, value in values.items():
        print(f"  OK   {key!r}: shape={tuple(value.shape)}, dtype={value.dtype}")
    for key, error in failures:
        print(f"  FAIL {key!r}: {error}")

    return 2 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
