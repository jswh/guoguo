"""Guoguo HTTP Server 入口"""

import os
import logging
import argparse

import uvicorn

from .api import app

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)


def main():
    parser = argparse.ArgumentParser(description="Guoguo HTTP API Server")
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="监听地址 (默认: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="监听端口 (默认: 5000)",
    )
    parser.add_argument(
        "--model-root",
        type=str,
        default=None,
        help="模型根目录路径",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="运行设备 (默认: cpu)",
    )
    parser.add_argument(
        "--auto-init",
        action="store_true",
        help="启动时自动初始化模型",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="开发模式：文件变更时自动重载",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="工作进程数 (默认: 1，ASR 模型建议单进程)",
    )

    args = parser.parse_args()

    if args.model_root:
        os.environ["MODELSCOPE_CACHE"] = args.model_root

    if args.auto_init:
        os.environ["GUOGUO_AUTO_INIT"] = "true"

    os.environ["GUOGUO_DEVICE"] = args.device

    print(f"""
╔══════════════════════════════════════════════════════════════╗
║                   Guoguo HTTP API Server                     ║
╠══════════════════════════════════════════════════════════════╣
║  地址: http://{args.host}:{args.port:<5}                              ║
║  文档: http://{args.host}:{args.port}/docs                          ║
║  设备: {args.device:<10}                                         ║
║  自动初始化: {str(args.auto_init):<5}                                    ║
╚══════════════════════════════════════════════════════════════╝
    """)

    uvicorn.run(
        "guoguo_server.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        workers=args.workers,
        log_level="info",
    )


if __name__ == "__main__":
    main()
