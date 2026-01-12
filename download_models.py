#!/usr/bin/env python3
"""Fun-ASR-Nano-2512 模型下载脚本"""

import argparse
import sys


def download_models():
    """下载 Fun-ASR-Nano-2512 模型"""
    print("开始下载 Fun-ASR-Nano-2512 模型...")
    print("模型将保存到 ~/.cache/modelscope/hub/")
    print()

    try:
        from funasr import AutoModel
    except ImportError:
        print("错误: FunASR 未安装，请先运行: pip install funasr")
        sys.exit(1)

    models = [
        ("Fun-ASR-Nano-2512", "FunAudioLLM/Fun-ASR-Nano-2512"),
    ]

    for name, model_id in models:
        print(f"[{name}] 下载中: {model_id}")
        try:
            AutoModel(
                model=model_id,
                trust_remote_code=True,
                remote_code="./model.py",
            )
            print(f"[{name}] 下载完成")
        except Exception as e:
            print(f"[{name}] 下载失败: {e}")
            sys.exit(1)
        print()

    print("模型下载完成!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="下载 Fun-ASR-Nano-2512 模型")
    parser.parse_args()
    download_models()
