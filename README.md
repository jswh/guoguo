# FunASR HTTP API Server

独立的中文语音识别 HTTP API 服务，基于阿里巴巴 FunASR。

## 功能

- 语音转文字 (ASR)
- 语音活动检测 (VAD)
- 自动标点恢复 (PUNC)
- RESTful HTTP API
- 支持文件上传和本地路径两种方式

## 安装

```bash
cd http_server

# 使用 uv (推荐)
uv sync

# 或使用 pip
pip install -e ".[dev]"
```

## 下载模型

首次使用需要下载模型（约 1.1GB）：

```bash
# 模型会自动下载到 ~/.cache/modelscope/hub/damo/
python -c "from funasr import AutoModel; AutoModel(model='damo/speech_paraformer-large_asr_nat-zh-cn-16k-common-vocab8404-pytorch')"
```

## 启动服务

```bash
# 基本启动
funasr-server

# 指定端口和自动初始化
funasr-server --port 5000 --auto-init

# 开发模式（自动重载）
funasr-server --reload

# 使用 GPU
funasr-server --device cuda
```

## API 文档

启动后访问 http://localhost:5000/docs 查看交互式 API 文档。

### 接口列表

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/health` | 健康检查 |
| GET | `/status` | 获取服务状态 |
| POST | `/initialize` | 初始化模型 |
| POST | `/transcribe` | 上传音频文件转录 |
| POST | `/transcribe/path` | 转录本地音频文件 |
| POST | `/cleanup` | 清理内存 |
| POST | `/shutdown` | 关闭服务 |

### 使用示例

```bash
# 健康检查
curl http://localhost:5000/health

# 初始化模型（首次使用需要，约 10-30 秒）
curl -X POST http://localhost:5000/initialize

# 上传音频文件转录
curl -X POST http://localhost:5000/transcribe \
  -F "audio=@recording.wav"

# 转录本地文件
curl -X POST http://localhost:5000/transcribe/path \
  -H "Content-Type: application/json" \
  -d '{"audio_path": "/tmp/recording.wav"}'

# 带选项转录
curl -X POST http://localhost:5000/transcribe \
  -F "audio=@recording.wav" \
  -F "use_vad=true" \
  -F "use_punc=true" \
  -F "hotword=蛐蛐"
```

### 响应示例

```json
{
  "success": true,
  "text": "你好，世界。",
  "raw_text": "你好世界",
  "confidence": 0.95,
  "duration": 2.5,
  "language": "zh-CN"
}
```

## 运行测试

```bash
# 运行所有测试
pytest

# 带覆盖率
pytest --cov=funasr_server --cov-report=html

# 只运行单元测试（不需要模型）
pytest tests/test_asr_service.py tests/test_api.py
```

## 配置

### 环境变量

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `MODELSCOPE_CACHE` | 模型缓存目录 | `~/.cache/modelscope` |
| `FUNASR_AUTO_INIT` | 启动时自动初始化 | `false` |
| `FUNASR_DEVICE` | 运行设备 (cpu/cuda) | `cpu` |
| `OMP_NUM_THREADS` | OpenMP 线程数 | `4` |

## 与客户端集成

### Shell 脚本示例

```bash
#!/bin/bash
# ququ-cli: 简单的语音输入 CLI

AUDIO_FILE="/tmp/ququ_recording.wav"
API_URL="http://localhost:5000"

case "$1" in
  start)
    # 开始录音 (PipeWire)
    pw-record --target=0 "$AUDIO_FILE" &
    echo $! > /tmp/ququ_pid
    echo "录音中..."
    ;;
  stop)
    # 停止录音
    kill $(cat /tmp/ququ_pid) 2>/dev/null
    rm /tmp/ququ_pid
    
    # 转录
    result=$(curl -s -X POST "$API_URL/transcribe" -F "audio=@$AUDIO_FILE")
    text=$(echo "$result" | jq -r '.text')
    
    # 粘贴 (Wayland)
    wtype "$text"
    
    echo "已输入: $text"
    ;;
esac
```

## 项目结构

```
http_server/
├── funasr_server/
│   ├── __init__.py
│   ├── api.py          # HTTP API 路由
│   ├── asr_service.py  # ASR 服务核心类
│   └── main.py         # 入口和 CLI
├── tests/
│   ├── __init__.py
│   ├── test_api.py         # API 测试
│   └── test_asr_service.py # 服务测试
├── pyproject.toml
└── README.md
```

## License

MIT
