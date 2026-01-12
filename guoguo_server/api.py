"""HTTP API for Guoguo Service"""

import os
import tempfile
import logging
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from .asr_service import ASRService, ASRResult, ModelStatus, get_service, reset_service

logger = logging.getLogger(__name__)

# 全局服务实例
_asr_service: Optional[ASRService] = None


def get_asr_service() -> ASRService:
    """依赖注入：获取 ASR 服务实例"""
    global _asr_service
    if _asr_service is None:
        _asr_service = get_service()
    return _asr_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理"""
    global _asr_service
    logger.info("Guoguo HTTP Server 启动中...")
    
    auto_init = os.environ.get("GUOGUO_AUTO_INIT", "false").lower() == "true"
    if auto_init:
        logger.info("自动初始化模型...")
        service = get_asr_service()
        result = service.initialize()
        if result["success"]:
            logger.info("模型初始化成功")
        else:
            logger.warning(f"模型初始化失败: {result.get('error')}")
    
    yield
    
    logger.info("Guoguo HTTP Server 关闭中...")
    if _asr_service:
        _asr_service.shutdown()
        _asr_service = None


app = FastAPI(
    title="Guoguo HTTP API",
    description="中文语音识别 HTTP API 服务",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TranscribePathRequest(BaseModel):
    """通过文件路径转录的请求"""
    audio_path: str
    use_vad: bool = True
    use_punc: bool = True
    hotword: str = ""
    batch_size_s: int = 60


class TranscribeResponse(BaseModel):
    """转录响应"""
    success: bool
    text: Optional[str] = None
    raw_text: Optional[str] = None
    confidence: float = 0.0
    duration: float = 0.0
    language: str = "zh-CN"
    error: Optional[str] = None


class StatusResponse(BaseModel):
    """状态响应"""
    initialized: bool
    asr_loaded: bool
    vad_loaded: bool
    punc_loaded: bool
    version: Optional[str] = None
    error: Optional[str] = None
    transcription_count: int = 0
    total_audio_duration: float = 0.0


class InitializeResponse(BaseModel):
    """初始化响应"""
    success: bool
    message: Optional[str] = None
    error: Optional[str] = None


class HealthResponse(BaseModel):
    """健康检查响应"""
    status: str
    version: str


class MessageResponse(BaseModel):
    """通用消息响应"""
    success: bool
    message: str


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """健康检查"""
    return HealthResponse(status="healthy", version="0.1.0")


@app.get("/status", response_model=StatusResponse)
async def get_status(service: ASRService = Depends(get_asr_service)):
    """获取服务状态"""
    status = service.get_status()
    return StatusResponse(**status.to_dict())


@app.post("/initialize", response_model=InitializeResponse)
async def initialize(service: ASRService = Depends(get_asr_service)):
    """初始化模型"""
    result = service.initialize()
    return InitializeResponse(**result)


@app.post("/transcribe", response_model=TranscribeResponse)
async def transcribe(
    audio: UploadFile = File(...),
    use_vad: bool = Form(True),
    use_punc: bool = Form(True),
    hotword: str = Form(""),
    batch_size_s: int = Form(60),
    service: ASRService = Depends(get_asr_service),
):
    """
    转录上传的音频文件
    
    - **audio**: 音频文件 (WAV, MP3, WebM 等)
    - **use_vad**: 是否使用语音活动检测 (默认 True)
    - **use_punc**: 是否添加标点符号 (默认 True)
    - **hotword**: 热词，用于提高特定词汇的识别率
    - **batch_size_s**: 批处理大小（秒）
    """
    try:
        suffix = os.path.splitext(audio.filename or "audio.wav")[1] or ".wav"
        
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            content = await audio.read()
            tmp.write(content)
            tmp_path = tmp.name

        try:
            result = service.transcribe(
                audio_path=tmp_path,
                use_vad=use_vad,
                use_punc=use_punc,
                hotword=hotword,
                batch_size_s=batch_size_s,
            )
            return TranscribeResponse(**result.to_dict())
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    except Exception as e:
        logger.exception("转录请求处理失败")
        raise HTTPException(status_code=500, detail=f"转录失败: {e}")


@app.post("/transcribe/path", response_model=TranscribeResponse)
async def transcribe_path(
    request: TranscribePathRequest,
    service: ASRService = Depends(get_asr_service),
):
    """
    转录指定路径的音频文件
    
    适用于音频文件已在服务器本地的场景
    """
    if not os.path.exists(request.audio_path):
        raise HTTPException(status_code=404, detail=f"文件不存在: {request.audio_path}")

    try:
        result = service.transcribe(
            audio_path=request.audio_path,
            use_vad=request.use_vad,
            use_punc=request.use_punc,
            hotword=request.hotword,
            batch_size_s=request.batch_size_s,
        )
        return TranscribeResponse(**result.to_dict())
    except Exception as e:
        logger.exception("转录请求处理失败")
        raise HTTPException(status_code=500, detail=f"转录失败: {e}")


@app.post("/cleanup", response_model=MessageResponse)
async def cleanup(service: ASRService = Depends(get_asr_service)):
    """清理内存"""
    service.cleanup()
    return MessageResponse(success=True, message="内存清理完成")


@app.post("/shutdown", response_model=MessageResponse)
async def shutdown(service: ASRService = Depends(get_asr_service)):
    """关闭服务"""
    service.shutdown()
    return MessageResponse(success=True, message="服务已关闭，请重启以使用")
