import requests
from requests.exceptions import ConnectionError as RequestsConnectionError, HTTPError, RequestException, Timeout

from config.settings import LLM_MODEL, OLLAMA_BASE_URL


class OllamaClientError(Exception):
    pass


class OllamaTimeoutError(OllamaClientError):
    pass


class OllamaConnectionError(OllamaClientError):
    pass


class OllamaInvalidResponseError(OllamaClientError):
    pass


class OllamaClient:
    def __init__(self, base_url: str = None, model_name: str = None, timeout: int = 15):
        self.base_url = (base_url or OLLAMA_BASE_URL).rstrip("/")
        self.model_name = model_name or LLM_MODEL
        self.timeout = timeout
        self.endpoint = f"{self.base_url}/api/generate"

    def generate(self, prompt: str) -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")

        payload = {
            "model": self.model_name,
            "prompt": prompt,
        }

        try:
            response = requests.post(self.endpoint, json=payload, timeout=self.timeout)
            response.raise_for_status()
        except Timeout as exc:
            raise OllamaTimeoutError("Ollama request timed out") from exc
        except RequestsConnectionError as exc:
            raise OllamaConnectionError("Failed to connect to Ollama") from exc
        except HTTPError as exc:
            raise OllamaClientError(
                f"Ollama returned status {response.status_code}: {response.text}"
            ) from exc
        except RequestException as exc:
            raise OllamaClientError("Failed to send request to Ollama") from exc

        return self._parse_response(response)

    def _parse_response(self, response: requests.Response) -> str:
        try:
            body = response.json()
        except ValueError as exc:
            raise OllamaInvalidResponseError("Ollama returned invalid JSON") from exc

        if isinstance(body, dict) and body.get("error"):
            raise OllamaInvalidResponseError(
                f"Ollama returned an error: {body.get('error')}"
            )

        text = self._extract_text(body)
        if not isinstance(text, str):
            raise OllamaInvalidResponseError("Ollama returned an unsupported response format")

        return text

    def _extract_text(self, body: object) -> str:
        if isinstance(body, dict):
            if "output" in body:
                return self._normalize_output(body["output"])
            if "text" in body:
                return str(body["text"])
            if "results" in body and isinstance(body["results"], list) and body["results"]:
                first = body["results"][0]
                if isinstance(first, dict):
                    if "output" in first:
                        return self._normalize_output(first["output"])
                    if "text" in first:
                        return str(first["text"])

        raise OllamaInvalidResponseError("Ollama response missing expected fields")

    @staticmethod
    def _normalize_output(output: object) -> str:
        if isinstance(output, str):
            return output
        if isinstance(output, list):
            return "".join(str(item) for item in output)
        return str(output)
