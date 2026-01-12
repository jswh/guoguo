"""ASR Service - Guoguo 语音识别服务核心类 (使用 Fun-ASR-Nano-2512)"""

import os
import gc
import glob
import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

logger = logging.getLogger(__name__)


@dataclass
class ASRResult:
    """语音识别结果"""
    success: bool
    text: Optional[str] = None
    raw_text: Optional[str] = None
    confidence: float = 0.0
    duration: float = 0.0
    language: str = "zh-CN"
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "success": self.success,
            "text": self.text,
            "raw_text": self.raw_text,
            "confidence": self.confidence,
            "duration": self.duration,
            "language": self.language,
        }
        if self.error:
            result["error"] = self.error
        return result


@dataclass
class ModelStatus:
    """模型状态"""
    initialized: bool = False
    asr_loaded: bool = False
    vad_loaded: bool = False
    punc_loaded: bool = False
    version: Optional[str] = None
    error: Optional[str] = None
    transcription_count: int = 0
    total_audio_duration: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "initialized": self.initialized,
            "asr_loaded": self.asr_loaded,
            "vad_loaded": self.vad_loaded,
            "punc_loaded": self.punc_loaded,
            "transcription_count": self.transcription_count,
            "total_audio_duration": round(self.total_audio_duration, 2),
        }
        if self.version:
            result["version"] = self.version
        if self.error:
            result["error"] = self.error
        return result


# 延迟导入 FunASR，避免在测试时加载
AutoModel = None
rich_transcription_postprocess = None


def _import_funasr():
    """延迟导入 FunASR"""
    global AutoModel, rich_transcription_postprocess
    if AutoModel is None:
        from funasr import AutoModel as _AutoModel
        from funasr.utils.postprocess_utils import rich_transcription_postprocess as _rich_transcription_postprocess
        AutoModel = _AutoModel
        rich_transcription_postprocess = _rich_transcription_postprocess
    return AutoModel, rich_transcription_postprocess


class ASRService:
    """Guoguo 语音识别服务 (使用 Fun-ASR-Nano-2512)"""

    MODEL_CONFIGS = {
        "asr": {
            "name": "FunAudioLLM/Fun-ASR-Nano-2512",
        },
    }

    def __init__(
        self,
        model_root: Optional[str] = None,
        device: str = "cpu",
        model_revision: str = "master",
    ):
        self.model_root = model_root or self._get_default_model_root()
        self.device = device
        self.model_revision = model_revision

        self.asr_model = None
        # SenseVoice 不需要单独的 VAD 和标点模型，保留字段以兼容 API
        self.vad_model = None
        self.punc_model = None
        self.initialized = False

        self.transcription_count = 0
        self.total_audio_duration = 0.0

        self._lock = threading.Lock()

        self._setup_environment()

    def _setup_environment(self):
        """设置运行时环境"""
        os.environ.setdefault("OMP_NUM_THREADS", "4")

    def _get_default_model_root(self) -> str:
        """获取默认模型根目录"""
        cache = os.environ.get("MODELSCOPE_CACHE")
        if cache:
            for subdir in ["models/FunAudioLLM", "hub/models/FunAudioLLM", "FunAudioLLM", "hub/FunAudioLLM"]:
                path = os.path.join(cache, subdir)
                if os.path.isdir(path):
                    return path

        # 默认路径: ~/.cache/modelscope/hub/models/FunAudioLLM
        return os.path.join(
            os.path.expanduser("~"),
            ".cache", "modelscope", "hub", "models", "FunAudioLLM"
        )

    def check_models(self) -> List[str]:
        """检查模型文件是否存在，返回缺失的模型列表"""
        missing = []
        patterns = [
            "model.pt", "pytorch_model.bin", "*.onnx",
            "config.json", "configuration.json", "model.yaml", "vocab*"
        ]

        model_dir = os.path.join(self.model_root, "Fun-ASR-Nano-2512")
        if not os.path.isdir(model_dir):
            missing.append("asr")
        else:
            found = False
            for pattern in patterns:
                if glob.glob(os.path.join(model_dir, pattern)):
                    found = True
                    break
            if not found:
                missing.append("asr")

        return missing

    def _load_asr_model(self) -> bool:
        """加载 Fun-ASR-Nano-2512 模型（自动下载如果不存在）"""
        try:
            logger.info("开始加载 Fun-ASR-Nano-2512 模型（如未下载将自动下载）...")
            start = time.time()
            AutoModel, _ = _import_funasr()
            # remote_code 需要使用绝对路径，因为 FunASR 会在当前工作目录下查找
            model_path = os.path.join(self.model_root, "Fun-ASR-Nano-2512", "model.py")
            self.asr_model = AutoModel(
                model=self.MODEL_CONFIGS["asr"]["name"],
                trust_remote_code=True,
                remote_code=model_path,
                device=self.device,
            )
            logger.info(f"Fun-ASR-Nano-2512 模型加载完成，耗时: {time.time() - start:.2f}秒")
            return True
        except Exception as e:
            logger.error(f"Fun-ASR-Nano-2512 模型加载失败: {e}")
            return False

    def initialize(self) -> Dict[str, Any]:
        """初始化模型"""
        if self.initialized:
            return {"success": True, "message": "模型已初始化"}

        with self._lock:
            if self.initialized:
                return {"success": True, "message": "模型已初始化"}

            try:
                logger.info("开始初始化 Fun-ASR-Nano-2512 模型...")
                start_time = time.time()

                if not self._load_asr_model():
                    return {"success": False, "error": "Fun-ASR-Nano-2512 模型加载失败"}

                # Fun-ASR-Nano 可配合 VAD 使用，标记为已加载
                self.vad_model = True
                self.punc_model = True

                self.initialized = True
                total_time = time.time() - start_time
                logger.info(f"Fun-ASR-Nano-2512 模型初始化完成，总耗时: {total_time:.2f}秒")

                return {
                    "success": True,
                    "message": f"模型初始化成功，耗时: {total_time:.2f}秒"
                }

            except ImportError:
                return {
                    "success": False,
                    "error": "FunASR 未安装，请运行: pip install funasr"
                }
            except Exception as e:
                logger.exception("模型初始化失败")
                return {"success": False, "error": str(e)}

    def get_status(self) -> ModelStatus:
        """获取服务状态"""
        version = None
        try:
            import funasr
            version = getattr(funasr, "__version__", "unknown")
        except ImportError:
            pass

        return ModelStatus(
            initialized=self.initialized,
            asr_loaded=self.asr_model is not None,
            vad_loaded=self.vad_model is not None,
            punc_loaded=self.punc_model is not None,
            version=version,
            transcription_count=self.transcription_count,
            total_audio_duration=self.total_audio_duration,
        )

    def transcribe(
        self,
        audio_path: str,
        use_vad: bool = True,
        use_punc: bool = True,
        hotword: str = "",
        batch_size_s: int = 60,
    ) -> ASRResult:
        """转录音频文件"""
        if not self.initialized:
            return ASRResult(success=False, error="服务未初始化，请先调用 /initialize")

        if not os.path.exists(audio_path):
            return ASRResult(success=False, error=f"音频文件不存在: {audio_path}")

        try:
            logger.info(f"开始转录: {audio_path}")

            # Fun-ASR-Nano-2512 使用 generate 方法
            # 不指定 language 参数，让模型自动检测语言，支持中英混合识别
            hotwords = hotword.split() if hotword else []
            asr_result = self.asr_model.generate(
                input=[audio_path],
                cache={},
                batch_size=1,
                hotwords=hotwords,
                itn=True,
            )

            # 解析结果
            if isinstance(asr_result, list) and len(asr_result) > 0:
                if isinstance(asr_result[0], dict) and "text" in asr_result[0]:
                    raw_text = asr_result[0]["text"]
                else:
                    raw_text = str(asr_result[0])
            else:
                raw_text = str(asr_result)

            final_text = raw_text

            logger.info(f"ASR 识别完成: {final_text[:50]}...")

            duration = self._get_audio_duration(audio_path)
            self.transcription_count += 1
            self.total_audio_duration += duration

            if self.transcription_count % 10 == 0:
                self.cleanup()

            return ASRResult(
                success=True,
                text=final_text,
                raw_text=raw_text,
                confidence=0.0,
                duration=duration,
                language="zh-CN",
            )

        except Exception as e:
            logger.exception("转录失败")
            return ASRResult(success=False, error=f"转录失败: {e}")

    def _get_audio_duration(self, audio_path: str) -> float:
        """获取音频时长"""
        try:
            import librosa
            return librosa.get_duration(filename=audio_path)
        except Exception:
            return 0.0

    def cleanup(self):
        """清理内存"""
        gc.collect()
        logger.debug("内存清理完成")

    def shutdown(self):
        """关闭服务，释放资源"""
        logger.info("正在关闭 ASR 服务...")
        self.asr_model = None
        self.vad_model = None
        self.punc_model = None
        self.initialized = False
        gc.collect()
        logger.info("ASR 服务已关闭")


# 全局单例
_service_instance: Optional[ASRService] = None


def get_service(
    model_root: Optional[str] = None,
    device: str = "cpu",
) -> ASRService:
    """获取 ASR 服务单例"""
    global _service_instance
    if _service_instance is None:
        _service_instance = ASRService(model_root=model_root, device=device)
    return _service_instance


def reset_service():
    """重置服务单例（用于测试）"""
    global _service_instance
    if _service_instance:
        _service_instance.shutdown()
    _service_instance = None
