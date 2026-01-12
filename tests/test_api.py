"""Tests for HTTP API endpoints"""

import pytest
import os
import tempfile
import wave
import struct
from unittest.mock import Mock, patch, MagicMock, AsyncMock
from io import BytesIO

from fastapi.testclient import TestClient
from httpx import AsyncClient

from guoguo_server.api import app, get_asr_service
from guoguo_server.asr_service import ASRService, ASRResult, ModelStatus


@pytest.fixture
def mock_asr_service():
    """Create a mock ASR service"""
    service = MagicMock(spec=ASRService)
    service.initialized = True
    service.get_status.return_value = ModelStatus(
        initialized=True,
        asr_loaded=True,
        vad_loaded=True,
        punc_loaded=True,
        version="1.0.0"
    )
    return service


@pytest.fixture
def client(mock_asr_service):
    """Create test client with mocked service"""
    app.dependency_overrides[get_asr_service] = lambda: mock_asr_service
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


@pytest.fixture
def test_audio_file():
    """Create a temporary test audio file"""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        create_test_wav(f.name)
        yield f.name
    os.unlink(f.name)


def create_test_wav(filepath: str, duration: float = 0.1, sample_rate: int = 16000):
    """Create a test WAV file"""
    n_samples = int(duration * sample_rate)
    with wave.open(filepath, "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        for _ in range(n_samples):
            wav_file.writeframes(struct.pack("<h", 0))


def create_wav_bytes(duration: float = 0.1, sample_rate: int = 16000) -> bytes:
    """Create WAV file bytes in memory"""
    buffer = BytesIO()
    n_samples = int(duration * sample_rate)
    with wave.open(buffer, "w") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        for _ in range(n_samples):
            wav_file.writeframes(struct.pack("<h", 0))
    buffer.seek(0)
    return buffer.read()


class TestHealthEndpoint:
    """Test /health endpoint"""

    def test_health_check(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data

    def test_health_check_service_not_ready(self, client, mock_asr_service):
        mock_asr_service.initialized = False
        mock_asr_service.get_status.return_value = ModelStatus(
            initialized=False,
            asr_loaded=False,
            vad_loaded=False,
            punc_loaded=False
        )
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"


class TestStatusEndpoint:
    """Test /status endpoint"""

    def test_status_initialized(self, client, mock_asr_service):
        response = client.get("/status")
        assert response.status_code == 200
        data = response.json()
        assert data["initialized"] is True
        assert data["asr_loaded"] is True
        assert data["vad_loaded"] is True
        assert data["punc_loaded"] is True

    def test_status_not_initialized(self, client, mock_asr_service):
        mock_asr_service.get_status.return_value = ModelStatus(
            initialized=False,
            asr_loaded=False,
            vad_loaded=False,
            punc_loaded=False,
            error="模型未加载"
        )
        response = client.get("/status")
        assert response.status_code == 200
        data = response.json()
        assert data["initialized"] is False
        assert data["error"] == "模型未加载"


class TestInitializeEndpoint:
    """Test /initialize endpoint"""

    def test_initialize_success(self, client, mock_asr_service):
        mock_asr_service.initialize.return_value = {
            "success": True,
            "message": "初始化成功"
        }
        response = client.post("/initialize")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True

    def test_initialize_failure(self, client, mock_asr_service):
        mock_asr_service.initialize.return_value = {
            "success": False,
            "error": "模型文件缺失"
        }
        response = client.post("/initialize")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is False
        assert "error" in data

    def test_initialize_already_initialized(self, client, mock_asr_service):
        mock_asr_service.initialized = True
        mock_asr_service.initialize.return_value = {
            "success": True,
            "message": "已初始化"
        }
        response = client.post("/initialize")
        assert response.status_code == 200


class TestTranscribeEndpoint:
    """Test /transcribe endpoint"""

    def test_transcribe_success(self, client, mock_asr_service):
        mock_asr_service.transcribe.return_value = ASRResult(
            success=True,
            text="你好，世界。",
            raw_text="你好世界",
            confidence=0.95,
            duration=2.5,
            language="zh-CN"
        )

        audio_bytes = create_wav_bytes()
        response = client.post(
            "/transcribe",
            files={"audio": ("test.wav", audio_bytes, "audio/wav")}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["text"] == "你好，世界。"
        assert data["raw_text"] == "你好世界"
        assert data["confidence"] == 0.95

    def test_transcribe_with_options(self, client, mock_asr_service):
        mock_asr_service.transcribe.return_value = ASRResult(
            success=True,
            text="测试",
            raw_text="测试",
            confidence=0.9,
            duration=1.0,
            language="zh-CN"
        )

        audio_bytes = create_wav_bytes()
        response = client.post(
            "/transcribe",
            files={"audio": ("test.wav", audio_bytes, "audio/wav")},
            data={"use_vad": "false", "use_punc": "false"}
        )

        assert response.status_code == 200
        mock_asr_service.transcribe.assert_called_once()
        call_kwargs = mock_asr_service.transcribe.call_args
        assert call_kwargs[1]["use_vad"] is False
        assert call_kwargs[1]["use_punc"] is False

    def test_transcribe_failure(self, client, mock_asr_service):
        mock_asr_service.transcribe.return_value = ASRResult(
            success=False,
            error="转录失败"
        )

        audio_bytes = create_wav_bytes()
        response = client.post(
            "/transcribe",
            files={"audio": ("test.wav", audio_bytes, "audio/wav")}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is False
        assert "error" in data

    def test_transcribe_no_file(self, client):
        response = client.post("/transcribe")
        assert response.status_code == 422

    def test_transcribe_service_not_initialized(self, client, mock_asr_service):
        mock_asr_service.initialized = False
        mock_asr_service.transcribe.return_value = ASRResult(
            success=False,
            error="服务未初始化"
        )

        audio_bytes = create_wav_bytes()
        response = client.post(
            "/transcribe",
            files={"audio": ("test.wav", audio_bytes, "audio/wav")}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is False

    def test_transcribe_empty_file(self, client, mock_asr_service):
        mock_asr_service.transcribe.return_value = ASRResult(
            success=False,
            error="音频文件为空"
        )

        response = client.post(
            "/transcribe",
            files={"audio": ("test.wav", b"", "audio/wav")}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is False


class TestTranscribePathEndpoint:
    """Test /transcribe/path endpoint"""

    def test_transcribe_path_success(self, client, mock_asr_service, test_audio_file):
        mock_asr_service.transcribe.return_value = ASRResult(
            success=True,
            text="测试文本",
            raw_text="测试文本",
            confidence=0.9,
            duration=1.0,
            language="zh-CN"
        )

        response = client.post(
            "/transcribe/path",
            json={"audio_path": test_audio_file}
        )

        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert data["text"] == "测试文本"

    def test_transcribe_path_file_not_found(self, client, mock_asr_service):
        response = client.post(
            "/transcribe/path",
            json={"audio_path": "/nonexistent/file.wav"}
        )

        assert response.status_code == 404
        data = response.json()
        assert "not found" in data["detail"].lower() or "不存在" in data["detail"]

    def test_transcribe_path_with_options(self, client, mock_asr_service, test_audio_file):
        mock_asr_service.transcribe.return_value = ASRResult(
            success=True,
            text="测试",
            raw_text="测试",
            confidence=0.9,
            duration=1.0,
            language="zh-CN"
        )

        response = client.post(
            "/transcribe/path",
            json={
                "audio_path": test_audio_file,
                "use_vad": False,
                "use_punc": False,
                "hotword": "测试"
            }
        )

        assert response.status_code == 200
        call_kwargs = mock_asr_service.transcribe.call_args
        assert call_kwargs[1]["use_vad"] is False
        assert call_kwargs[1]["use_punc"] is False
        assert call_kwargs[1]["hotword"] == "测试"


class TestCleanupEndpoint:
    """Test /cleanup endpoint"""

    def test_cleanup_success(self, client, mock_asr_service):
        response = client.post("/cleanup")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        mock_asr_service.cleanup.assert_called_once()


class TestShutdownEndpoint:
    """Test /shutdown endpoint"""

    def test_shutdown(self, client, mock_asr_service):
        response = client.post("/shutdown")
        assert response.status_code == 200
        data = response.json()
        assert data["success"] is True
        assert "message" in data


class TestCORS:
    """Test CORS configuration"""

    def test_cors_headers(self, client):
        response = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:3000",
                "Access-Control-Request-Method": "GET"
            }
        )
        assert response.status_code == 200


class TestErrorHandling:
    """Test error handling"""

    def test_internal_error(self, client, mock_asr_service):
        mock_asr_service.transcribe.side_effect = Exception("Unexpected error")

        audio_bytes = create_wav_bytes()
        response = client.post(
            "/transcribe",
            files={"audio": ("test.wav", audio_bytes, "audio/wav")}
        )

        assert response.status_code == 500
        data = response.json()
        assert "error" in data["detail"].lower() or "错误" in data["detail"]

    def test_invalid_json(self, client):
        response = client.post(
            "/transcribe/path",
            content="invalid json",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
