#!/usr/bin/env python3

import argparse
import os
import sys

from mooncake.store import MooncakeDistributedStore
from safetensors.torch import load_file

"""
export MOONCAKE_LOCAL_HOSTNAME="xx.xx.xx.xx"
export MOONCAKE_TE_META_DATA_SERVER="http://xx.xx.xx.xx:9080/metadata"
export MOONCAKE_MASTER="xx.xx.xx.xx:50081"
export MOONCAKE_PROTOCOL="rdma"
export MOONCAKE_DEVICE="mlx5_0,mlx5_1"

# 调试客户端专用，按单个对象的大小调整
export MOONCAKE_DEBUG_LOCAL_BUFFER_SIZE=$((1024 * 1024 * 1024))

python3 dump_mooncake_tensor.py \
  'test_tensor_safetensor' \
  '/tmp/mooncake-debug/test_tensor.safetensors'
"""

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("key", help="Mooncake tensor key")
    parser.add_argument("output", help="Output .safetensors path")
    args = parser.parse_args()

    output = os.path.abspath(args.output)
    output_dir = os.path.dirname(output)
    os.makedirs(output_dir, exist_ok=True)

    store = MooncakeDistributedStore()

    if not hasattr(store, "save_tensor_to_safetensor"):
        raise RuntimeError(
            "当前安装的 Mooncake wheel 没有 save_tensor_to_safetensor；"
            "请安装或重新编译包含该接口的版本"
        )

    config = {
        # 脚本在 xx.xx.xx.xx 上运行时可以直接使用该地址。
        # 如果脚本在另一台机器运行，改成那台机器的 RDMA 可达 IP。
        "local_hostname": os.getenv(
            "MOONCAKE_DEBUG_LOCAL_HOSTNAME",
            "xx.xx.xx.xx",
        ),

        "metadata_server": os.getenv(
            "MOONCAKE_TE_META_DATA_SERVER",
            "http://xx.xx.xx.xx:9080/metadata",
        ),
        "master_server_addr": os.getenv(
            "MOONCAKE_MASTER",
            "xx.xx.xx.xx:50081",
        ),

        "protocol": os.getenv("MOONCAKE_PROTOCOL", "rdma"),
        "rdma_devices": os.getenv(
            "MOONCAKE_DEVICE",
            "mlx5_0,mlx5_1",
        ),

        # 调试进程作为纯客户端，不贡献新的 mem segment。
        "global_segment_size": 0,

        # 这是调试客户端用于收取数据的本地 buffer。
        # 默认 1 GiB，可通过环境变量调整。
        "local_buffer_size": int(
            os.getenv(
                "MOONCAKE_DEBUG_LOCAL_BUFFER_SIZE",
                str(1024 * 1024 * 1024),
            )
        ),

        "enable_ssd_offload": False,
        "ssd_offload_path": "",

        # 如果启用了多租户，必须与写入方相同。
        "tenant_id": os.getenv("MOONCAKE_TENANT_ID", "default"),

        # 避免调试客户端再启动 HTTP 端口。
        "enable_client_http_server": False,
    }

    print("Connecting to Mooncake:")
    print(f"  master:   {config['master_server_addr']}")
    print(f"  metadata: {config['metadata_server']}")
    print(f"  client:   {config['local_hostname']}")
    print(f"  protocol: {config['protocol']}")
    print(f"  devices:  {config['rdma_devices']}")

    rc = store.setup(config)
    if rc != 0:
        raise RuntimeError(f"Mooncake setup failed: rc={rc}")

    try:
        health = store.health_check()
        print(f"health_check={health}")
        if health != 0:
            raise RuntimeError(f"Mooncake health check failed: {health}")

        exists = store.is_exist(args.key)
        print(f"is_exist({args.key!r})={exists}")

        if exists != 1:
            raise KeyError(
                f"Mooncake key 不存在或查询失败: key={args.key!r}, "
                f"is_exist={exists}"
            )

        size = store.get_size(args.key)
        print(f"stored_size={size} bytes")

        rc = store.save_tensor_to_safetensor(args.key, output)
        if rc != 0:
            raise RuntimeError(
                "save_tensor_to_safetensor 失败："
                f"key={args.key!r}, rc={rc}。"
                "如果这是 SGLang HiCache 的原始 KV buffer，"
                "它可能不是 put_tensor 格式。"
            )

        print(f"saved: {output}")

        tensors = load_file(output)
        for name, tensor in tensors.items():
            print(
                f"tensor={name!r}, "
                f"shape={tuple(tensor.shape)}, "
                f"dtype={tensor.dtype}, "
                f"numel={tensor.numel()}"
            )
    finally:
        store.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
