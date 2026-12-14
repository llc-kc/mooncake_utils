#!/usr/bin/env python3
r"""按 Mooncake Store 的精确 key 导出 SGLang HiCache 对象为 NumPy .npy 文件。

在能连接 Mooncake Store 的 Linux 主机上，使用已安装 Mooncake wheel 和 NumPy
的 Python 环境。以下命令从 Mooncake 仓库根目录执行。

  export MOONCAKE_MASTER_IP="10.15.56.208"
  export MOONCAKE_MASTER="${MOONCAKE_MASTER_IP}:50081"
  export MOONCAKE_TE_META_DATA_SERVER="http://${MOONCAKE_MASTER_IP}:9080/metadata"
  export MOONCAKE_DEVICE="mlx5_0,mlx5_1"

  # 9006 是示例 master 的 HTTP 管理端口，用于查询 key。
  curl -fsS "http://${MOONCAKE_MASTER_IP}:9006/get_all_keys" > keys.txt

  # 替换成 keys.txt 中的精确 key。
  python scripts/management/export_mooncake_kv.py --key '实际的key' --output-dir kv_dump

  # 批量导出，每行一个 key。
  python scripts/management/export_mooncake_kv.py --keys-file keys.txt --output-dir kv_dump

MOONCAKE_MASTER 优先。省略时使用 MOONCAKE_MASTER_IP 和 RPC 端口 50081。
MOONCAKE_PROTOCOL 默认为 rdma。设备名应填写导出机上的 RDMA 设备。
如果导出机的主机名无法被对端解析，将 MOONCAKE_LOCAL_HOSTNAME 设为导出机
自己的可达 IP。单个对象超过默认的 256 MiB 读取缓冲区时，调大 --local-buffer-mib。

每个 key 生成一个 .npy 文件。默认用一维 uint8 数组保留整个对象的字节。
知道写入端的存储类型和单个对象的实际形状时，可追加 --dtype float16
--shape 16,32,8,128，并替换为实际参数。--dtype bfloat16 将 BF16 解码为
float32 保存。分开存储的 K、V 或分片各自生成文件。用 numpy.load() 读取结果。
"""

import argparse
import hashlib
import math
import os
import socket
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote


def parse_shape(value):
    try:
        shape = tuple(int(dim) for dim in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated dimensions") from exc
    if any(dim <= 0 for dim in shape):
        raise argparse.ArgumentTypeError("dimensions must be positive")
    return shape


def parse_args(argv=None):
    description, _, usage = __doc__.partition("\n\n")
    parser = argparse.ArgumentParser(
        description=description,
        epilog=usage.strip(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--key", action="append", default=[], help="Exact key; repeatable."
    )
    parser.add_argument(
        "--keys-file", type=Path, help="UTF-8 file with one key per line."
    )
    parser.add_argument("--output-dir", type=Path, default=Path("kv_dump"))
    parser.add_argument(
        "--dtype",
        default="uint8",
        help="Payload dtype (default: uint8 for raw bytes). bfloat16 saves as float32.",
    )
    parser.add_argument(
        "--shape", type=parse_shape, help="Stored shape, e.g. 16,32,8,128."
    )
    parser.add_argument(
        "--local-buffer-mib",
        type=int,
        default=256,
        help="Read buffer MiB (default: 256).",
    )
    args = parser.parse_args(argv)
    if not (args.key or args.keys_file):
        parser.error("supply --key or --keys-file")
    if args.local_buffer_mib <= 0:
        parser.error("--local-buffer-mib must be positive")
    return args


def store_args(buffer_mib):
    master = os.getenv("MOONCAKE_MASTER")
    master_ip = os.getenv("MOONCAKE_MASTER_IP")
    if not master and master_ip:
        host = (
            f"[{master_ip}]"
            if ":" in master_ip and not master_ip.startswith("[")
            else master_ip
        )
        master = f"{host}:50081"
    if not master:
        raise ValueError("set MOONCAKE_MASTER (host:port) or MOONCAKE_MASTER_IP")
    metadata = os.getenv("MOONCAKE_TE_META_DATA_SERVER")
    if not metadata:
        raise ValueError("set MOONCAKE_TE_META_DATA_SERVER")
    return (
        os.getenv("MOONCAKE_LOCAL_HOSTNAME") or socket.gethostname(),
        metadata,
        0,  # The exporter does not contribute a global store segment.
        buffer_mib * 1024**2,
        os.getenv("MOONCAKE_PROTOCOL", "rdma"),
        os.getenv("MOONCAKE_DEVICE", ""),
        master,
    )


def output_name(key):
    encoded = quote(key, safe="")
    if len(encoded) > 200:
        encoded = "!" + hashlib.sha256(key.encode("utf-8")).hexdigest()
    return f"key-{encoded}.npy"


def decode_payload(np, payload, dtype, shape, bfloat16):
    if len(payload) % dtype.itemsize:
        raise ValueError(
            f"{len(payload)} bytes are not aligned to {dtype.itemsize}-byte {dtype}"
        )
    array = np.frombuffer(payload, dtype=dtype)
    if shape is not None:
        if array.size != math.prod(shape):
            raise ValueError(f"shape {shape} does not match {array.size} elements")
        array = array.reshape(shape)
    if bfloat16:
        array = (array.astype(np.uint32) << 16).view(np.float32)
    return array


def save_array(np, destination, array):
    output = NamedTemporaryFile(dir=destination.parent, delete=False)
    temporary_path = Path(output.name)
    try:
        with output:
            np.save(output, array, allow_pickle=False)
        # Publish a complete file without overwriting an earlier export.
        os.link(temporary_path, destination)
    finally:
        temporary_path.unlink()


def main(argv=None):
    args = parse_args(argv)
    try:
        config = store_args(args.local_buffer_mib)
        keys = args.key
        if args.keys_file:
            keys += [
                key
                for key in args.keys_file.read_text(encoding="utf-8").split("\n")
                if key
            ]
        if not keys or "" in keys:
            raise ValueError("provide at least one nonempty key")

        import numpy as np

        bfloat16 = args.dtype.lower() in {"bf16", "bfloat16"}
        dtype = np.dtype("<u2" if bfloat16 else args.dtype)
        if dtype.kind not in "biufc":
            raise ValueError("--dtype must be a fixed-width numeric or boolean dtype")

        from mooncake.store import MooncakeDistributedStore

        args.output_dir.mkdir(parents=True, exist_ok=True)
        store = MooncakeDistributedStore()
        result = store.setup(*config)
        if result != 0:
            raise RuntimeError(f"Mooncake store setup failed ({result})")
    except (ImportError, OSError, ValueError, TypeError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    failed = False
    try:
        for key in dict.fromkeys(keys):
            destination = args.output_dir / output_name(key)
            try:
                payload = store.get(key)
                if not payload:
                    raise RuntimeError(
                        "GET returned no data (missing/evicted key, read failure, or insufficient local buffer)"
                    )
                array = decode_payload(np, payload, dtype, args.shape, bfloat16)
                save_array(np, destination, array)
                print(f"{key!r} -> {destination} ({array.dtype}, shape={array.shape})")
            except (OSError, ValueError, RuntimeError) as exc:
                print(f"ERROR {key!r}: {exc}", file=sys.stderr)
                failed = True
    finally:
        store.close()
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
