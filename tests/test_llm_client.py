import requests
from unittest.mock import patch

import pytest

from mentor.llm_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaInvalidResponseError,
    OllamaTimeoutError,
)


def test_generate_returns_text_from_valid_response():
    client = OllamaClient(base_url="http://localhost:11434", model_name="codellama:7b")
    with patch("mentor.llm_client.requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        mock_post.return_value.json.return_value = {"output": "response text"}
        mock_post.return_value.raise_for_status.return_value = None

        result = client.generate("Hello")
        assert result == "response text"


def test_generate_raises_timeout_error():
    client = OllamaClient()
    with patch("mentor.llm_client.requests.post", side_effect=requests.Timeout):
        with pytest.raises(OllamaTimeoutError):
            client.generate("Hello")


def test_generate_raises_connection_error():
    client = OllamaClient()
    with patch("mentor.llm_client.requests.post", side_effect=requests.ConnectionError):
        with pytest.raises(OllamaConnectionError):
            client.generate("Hello")


def test_generate_raises_invalid_response_error_on_bad_json():
    client = OllamaClient()
    with patch("mentor.llm_client.requests.post") as mock_post:
        mock_post.return_value.status_code = 200
        mock_post.return_value.raise_for_status.return_value = None
        mock_post.return_value.json.side_effect = ValueError("Bad JSON")

        with pytest.raises(OllamaInvalidResponseError):
            client.generate("Hello")
