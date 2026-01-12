"""Tests for ASR Service core functionality"""

import pytest
import os
import tempfile
import wave
import struct
from unittest.mock import Mock, patch, MagicMock

from guoguo_server.asr_service import ASRService, ASRResult, ModelStatus


class TestASRResult:
    """Test ASRResult dataclass"""

    def test_create_success_result(self):
        result = ASRResult(
            success=True,
            text="你好世界",
            raw_text="你好世界",
            confidence=0.95,
            duration=2.5,
            language="zh-CN"
        )
        assert result.success is True
        assert result.text == "你好世界"
        assert result.raw_text == "你好世界"
        assert result.confidence == 0.95
        assert result.duration == 2.5
        assert result.error is None

    def test_create_error_result(self):
        result = ASRResult(
            success=False,
            error="模型未初始化"
        )
        assert result.success is False
        assert result.error == "模型未初始化"
        assert result.text is None

    def test_to_dict(self):
        result = ASRResult(
            success=True,
            text="测试文本",
            raw_text="测试文本",
            confidence=0.9,
            duration=1.0,
            language="zh-CN"
        )
        d = result.to_dict()
        assert d["success"] is True
        assert d["text"] == "测试文本"
        assert d["confidence"] == 0.9
        assert "error" not in d or d["error"] is None


class TestModelStatus:
    """Test ModelStatus dataclass"""

    def test_create_status(self):
        status = ModelStatus(
            initialized=True,
            asr_loaded=True,
            vad_loaded=True,
            punc_loaded=True,
            version="1.0.0"
        )
        assert status.initialized is True
        assert status.asr_loaded is True

    def test_to_dict(self):
        status = ModelStatus(
            initialized=False,
            asr_loaded=False,
            vad_loaded=False,
            punc_loaded=False,
            error="模型未下载"
        )
        d = status.to_dict()
        assert d["initialized"] is False
        assert d["error"] == "模型未下载"


class TestASRService:
    """Test ASRService class"""

    def test_init_default(self):
        """Test default initialization"""
        service = ASRService()
        assert service.initialized is False
        assert service.asr_model is None
        assert service.vad_model is None
        assert service.punc_model is None

    def test_init_with_model_root(self):
        """Test initialization with custom model root"""
        service = ASRService(model_root="/custom/path")
        assert service.model_root == "/custom/path"

    def test_get_default_model_root(self):
        """Test default model root path (Fun-ASR-Nano uses FunAudioLLM)"""
        service = ASRService()
        expected = os.path.join(
            os.path.expanduser("~"),
            ".cache", "modelscope", "hub", "FunAudioLLM"
        )
        assert service._get_default_model_root() == expected

    def test_get_model_root_from_env(self):
        """Test model root from environment variable"""
        with patch.dict(os.environ, {"MODELSCOPE_CACHE": "/env/cache"}):
            with patch("os.path.isdir", return_value=True):
                service = ASRService()
                root = service._get_default_model_root()
                assert "/env/cache" in root

    def test_check_models_not_downloaded(self):
        """Test check_models when Fun-ASR-Nano-2512 is not downloaded"""
        service = ASRService(model_root="/nonexistent/path")
        missing = service.check_models()
        assert len(missing) == 1
        assert "asr" in missing

    def test_get_status_not_initialized(self):
        """Test get_status when not initialized"""
        service = ASRService()
        status = service.get_status()
        assert status.initialized is False
        assert status.asr_loaded is False

    @patch("guoguo_server.asr_service._import_funasr")
    def test_initialize_success(self, mock_import_funasr):
        """Test successful initialization"""
        mock_auto_model = MagicMock()
        mock_postprocess = MagicMock()
        mock_import_funasr.return_value = (mock_auto_model, mock_postprocess)

        service = ASRService()
        result = service.initialize()

        assert result["success"] is True
        assert service.initialized is True
        assert service.vad_model is True
        assert service.punc_model is True

    @patch("guoguo_server.asr_service._import_funasr")
    def test_initialize_failure(self, mock_import_funasr):
        """Test initialization failure"""
        mock_auto_model = MagicMock(side_effect=Exception("Model load failed"))
        mock_import_funasr.return_value = (mock_auto_model, MagicMock())

        service = ASRService()
        result = service.initialize()

        assert result["success"] is False
        assert "失败" in result["error"] or "failed" in result["error"].lower()

    def test_transcribe_not_initialized(self):
        """Test transcribe when not initialized"""
        service = ASRService()
        result = service.transcribe("/tmp/test.wav")
        assert result.success is False
        assert "初始化" in result.error or "initialized" in result.error.lower()

    def test_transcribe_file_not_found(self):
        """Test transcribe with non-existent file"""
        service = ASRService()
        service.initialized = True
        service.asr_model = MagicMock()

        result = service.transcribe("/nonexistent/file.wav")
        assert result.success is False
        assert "不存在" in result.error or "not found" in result.error.lower()

    @patch("guoguo_server.asr_service._import_funasr")
    def test_transcribe_success(self, mock_import_funasr):
        """Test successful transcription with Fun-ASR-Nano"""
        mock_postprocess = MagicMock(return_value="你好，世界。")
        mock_import_funasr.return_value = (MagicMock(), mock_postprocess)

        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.return_value = [{"text": "你好世界"}]
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                with patch("guoguo_server.asr_service.ASRService._get_audio_duration", return_value=2.5):
                    result = service.transcribe(f.name)
                assert result.success is True
                assert result.text == "你好世界"
                assert result.raw_text == "你好世界"
            finally:
                os.unlink(f.name)

    @patch("guoguo_server.asr_service._import_funasr")
    def test_transcribe_with_string_result(self, mock_import_funasr):
        """Test transcription when ASR returns string instead of dict"""
        mock_postprocess = MagicMock(return_value="测试文本")
        mock_import_funasr.return_value = (MagicMock(), mock_postprocess)

        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.return_value = ["测试文本"]
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                with patch("guoguo_server.asr_service.ASRService._get_audio_duration", return_value=1.0):
                    result = service.transcribe(f.name)
                assert result.success is True
                assert result.raw_text == "测试文本"
            finally:
                os.unlink(f.name)

    def test_transcribe_asr_exception(self):
        """Test transcription when ASR raises exception"""
        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.side_effect = Exception("ASR error")
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                result = service.transcribe(f.name)
                assert result.success is False
                assert "error" in result.error.lower() or "失败" in result.error
            finally:
                os.unlink(f.name)

    def test_cleanup(self):
        """Test memory cleanup"""
        service = ASRService()
        service.cleanup()

    def test_shutdown(self):
        """Test shutdown"""
        service = ASRService()
        service.initialized = True
        service.asr_model = MagicMock()
        service.vad_model = True
        service.punc_model = True

        service.shutdown()

        assert service.initialized is False
        assert service.asr_model is None
        assert service.vad_model is None
        assert service.punc_model is None


def create_test_wav(filepath: str, duration: float = 0.1, sample_rate: int = 16000):
    """Create a test WAV file with silence"""
    n_samples = int(duration * sample_rate)
    with wave.open(filepath, "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        for _ in range(n_samples):
            wav_file.writeframes(struct.pack("<h", 0))
