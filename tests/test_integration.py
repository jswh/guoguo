"""Tests for integration scenarios"""

import pytest
import os
import tempfile
import wave
import struct
from unittest.mock import patch, MagicMock

from guoguo_server.asr_service import ASRService, get_service, reset_service


class TestServiceSingleton:
    """Test service singleton pattern"""

    def setup_method(self):
        reset_service()

    def teardown_method(self):
        reset_service()

    def test_get_service_returns_same_instance(self):
        service1 = get_service()
        service2 = get_service()
        assert service1 is service2

    def test_reset_service(self):
        service1 = get_service()
        reset_service()
        service2 = get_service()
        assert service1 is not service2


class TestASRServiceOptions:
    """Test ASR service with different options"""

    def test_custom_device(self):
        service = ASRService(device="cuda")
        assert service.device == "cuda"

    def test_custom_model_revision(self):
        service = ASRService(model_revision="v2.0.3")
        assert service.model_revision == "v2.0.3"

    def test_environment_setup(self):
        service = ASRService()
        assert os.environ.get("OMP_NUM_THREADS") == "4"


class TestTranscriptionWithFunASRNano:
    """Test transcription with Fun-ASR-Nano-2512 model"""

    @patch("guoguo_server.asr_service._import_funasr")
    def test_transcribe_chinese_language(self, mock_import_funasr):
        """Test that Fun-ASR-Nano uses Chinese language by default"""
        mock_postprocess = MagicMock(return_value="测试")
        mock_import_funasr.return_value = (MagicMock(), mock_postprocess)

        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.return_value = [{"text": "测试"}]
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                with patch("guoguo_server.asr_service.ASRService._get_audio_duration", return_value=1.0):
                    result = service.transcribe(f.name)
                
                mock_asr.generate.assert_called_once()
                call_kwargs = mock_asr.generate.call_args[1]
                # language 参数已移除，让模型自动检测语言以支持中英混合识别
                assert "language" not in call_kwargs
                assert call_kwargs["itn"] is True
                assert result.language == "zh-CN"
            finally:
                os.unlink(f.name)


class TestStatistics:
    """Test statistics tracking"""

    @patch("guoguo_server.asr_service._import_funasr")
    def test_transcription_count(self, mock_import_funasr):
        """Test transcription count tracking"""
        mock_postprocess = MagicMock(return_value="测试")
        mock_import_funasr.return_value = (MagicMock(), mock_postprocess)

        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.return_value = [{"text": "测试"}]
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        assert service.transcription_count == 0

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                with patch("guoguo_server.asr_service.ASRService._get_audio_duration", return_value=2.0):
                    service.transcribe(f.name)
                    assert service.transcription_count == 1

                    service.transcribe(f.name)
                    assert service.transcription_count == 2
            finally:
                os.unlink(f.name)

    @patch("guoguo_server.asr_service._import_funasr")
    def test_total_audio_duration(self, mock_import_funasr):
        """Test total audio duration tracking"""
        mock_postprocess = MagicMock(return_value="测试")
        mock_import_funasr.return_value = (MagicMock(), mock_postprocess)

        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.return_value = [{"text": "测试"}]
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                with patch("guoguo_server.asr_service.ASRService._get_audio_duration", return_value=3.5):
                    service.transcribe(f.name)
                    assert service.total_audio_duration == 3.5

                    service.transcribe(f.name)
                    assert service.total_audio_duration == 7.0
            finally:
                os.unlink(f.name)


class TestASRResultFormats:
    """Test different ASR result formats from Fun-ASR-Nano"""

    @patch("guoguo_server.asr_service._import_funasr")
    def test_asr_result_as_dict(self, mock_import_funasr):
        """Test handling ASR result as dict with text key"""
        mock_postprocess = MagicMock(return_value="处理后的文本")
        mock_import_funasr.return_value = (MagicMock(), mock_postprocess)

        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.return_value = [{"text": "原始文本"}]
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                with patch("guoguo_server.asr_service.ASRService._get_audio_duration", return_value=1.0):
                    result = service.transcribe(f.name)
                assert result.success is True
                assert result.raw_text == "原始文本"
                assert result.text == "原始文本"
            finally:
                os.unlink(f.name)

    @patch("guoguo_server.asr_service._import_funasr")
    def test_asr_result_as_string(self, mock_import_funasr):
        """Test handling ASR result as string"""
        mock_postprocess = MagicMock(return_value="直接字符串结果")
        mock_import_funasr.return_value = (MagicMock(), mock_postprocess)

        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.return_value = ["直接字符串结果"]
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                with patch("guoguo_server.asr_service.ASRService._get_audio_duration", return_value=1.0):
                    result = service.transcribe(f.name)
                assert result.success is True
                assert result.raw_text == "直接字符串结果"
            finally:
                os.unlink(f.name)


class TestPostprocessFailure:
    """Test postprocess failure handling - Fun-ASR-Nano doesn't use postprocess"""

    @patch("guoguo_server.asr_service._import_funasr")
    def test_transcribe_returns_raw_text(self, mock_import_funasr):
        """Test that Fun-ASR-Nano returns raw text directly"""
        mock_postprocess = MagicMock(side_effect=Exception("Postprocess error"))
        mock_import_funasr.return_value = (MagicMock(), mock_postprocess)

        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.return_value = [{"text": "测试文本"}]
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                with patch("guoguo_server.asr_service.ASRService._get_audio_duration", return_value=0.1):
                    result = service.transcribe(f.name)
                assert result.success is True
                assert result.text == "测试文本"
            finally:
                os.unlink(f.name)


class TestEmptyInput:
    """Test empty input handling"""

    @patch("guoguo_server.asr_service._import_funasr")
    def test_empty_result(self, mock_import_funasr):
        """Test handling empty ASR result"""
        mock_postprocess = MagicMock(return_value="")
        mock_import_funasr.return_value = (MagicMock(), mock_postprocess)

        service = ASRService()
        service.initialized = True

        mock_asr = MagicMock()
        mock_asr.generate.return_value = [{"text": ""}]
        service.asr_model = mock_asr
        service.vad_model = True
        service.punc_model = True

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            create_test_wav(f.name)
            try:
                with patch("guoguo_server.asr_service.ASRService._get_audio_duration", return_value=0.5):
                    result = service.transcribe(f.name)
                assert result.success is True
                assert result.text == ""
            finally:
                os.unlink(f.name)


def create_test_wav(filepath: str, duration: float = 0.1, sample_rate: int = 16000):
    """Create a test WAV file with silence"""
    n_samples = int(duration * sample_rate)
    with wave.open(filepath, "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        for _ in range(n_samples):
            wav_file.writeframes(struct.pack("<h", 0))
