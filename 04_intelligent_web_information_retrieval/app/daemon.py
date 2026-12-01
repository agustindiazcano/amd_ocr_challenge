"""Resident Unix-socket LLM daemon and in-process/mock fallback engine."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from typing import Any
from urllib.parse import urlparse

try:
    import fcntl
except ImportError:  # Windows does not provide fcntl
    fcntl = None  # type: ignore[assignment]

DEFAULT_SOCKET_PATH = "/tmp/rocm_web_agent.sock"
DEFAULT_LOCK_PATH = "/tmp/rocm_web_agent.lock"
DEFAULT_LOG_PATH = "/tmp/rocm_web_agent.log"
DEFAULT_MODEL_PATH = "/models/model"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_MOCK_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "give",
        "how",
        "in",
        "is",
        "it",
        "its",
        "many",
        "me",
        "much",
        "of",
        "on",
        "or",
        "tell",
        "that",
        "the",
        "their",
        "there",
        "these",
        "this",
        "to",
        "was",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
    }
)


def _mock_tokens(text: str, drop_stopwords: bool = False) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if not drop_stopwords or not tokens:
        return tokens
    filtered = [t for t in tokens if t not in _MOCK_STOPWORDS]
    return filtered if filtered else tokens


def _token_matches(q_tok: str, cand_tokens: set[str]) -> float:
    if q_tok in cand_tokens:
        return 1.0
    if len(q_tok) >= 4:
        for ct in cand_tokens:
            if len(ct) >= 4 and (ct.startswith(q_tok[:4]) or q_tok.startswith(ct[:4])):
                return 0.75
    return 0.0


def mock_generate(system_prompt: str, user_prompt: str) -> str:
    """Deterministic CPU extractor for MOCK_LLM=1 unit and E2E testing."""
    del system_prompt
    empty_resp = json.dumps({"answer": "", "quote": "", "source_url": ""})

    desc_match = re.search(r"DESCRIPTION:\s*(.+)$", user_prompt, flags=re.DOTALL)
    if not desc_match:
        return empty_resp
    description = desc_match.group(1).strip()
    query_tokens = list(dict.fromkeys(_mock_tokens(description, drop_stopwords=True)))
    if not query_tokens:
        return empty_resp

    page_blocks = re.findall(
        r"=== PAGE \d+ ===\s*\nURL:\s*(\S+)\s*\nCONTENT:\s*\n(.*?)(?=(?:\n=== PAGE \d+ ===|\nDESCRIPTION:))",
        user_prompt,
        flags=re.DOTALL,
    )
    if not page_blocks:
        return empty_resp

    best_score = 0.0
    best_payload: dict[str, str] | None = None

    for url, content in page_blocks:
        parsed_url = urlparse(url)
        url_tokens = set(_mock_tokens(f"{parsed_url.path} {parsed_url.query}"))
        lines = [line.strip() for line in content.splitlines() if line.strip()]
        title_line = lines[0] if lines and lines[0].lower().startswith("title:") else ""
        title_tokens = set(_mock_tokens(title_line))

        for line in lines:
            left_side = ""
            value_side = ""
            is_structured = False

            table_match = re.match(r"^\[(.+?)\]:\s*(.+)$", line)
            kv_match = re.match(r"^([^:\[\]]{1,80}):\s*(.+)$", line)
            if table_match:
                left_side = table_match.group(1).strip()
                value_side = table_match.group(2).strip()
                is_structured = True
            elif kv_match and not kv_match.group(1).lower().startswith(("title", "meta description", "structured data")):
                left_side = kv_match.group(1).strip()
                value_side = kv_match.group(2).strip()
                is_structured = True

            if not is_structured or not value_side:
                continue

            left_tokens = set(_mock_tokens(left_side))
            context_tokens = left_tokens | url_tokens | title_tokens

            left_hits = 0
            context_hits = 0
            score = 0.0
            for qt in query_tokens:
                lm = _token_matches(qt, left_tokens)
                cm = _token_matches(qt, context_tokens)
                if lm > 0:
                    left_hits += 1
                    score += 2.0 * lm
                if cm > 0:
                    context_hits += 1
                    score += 1.0 * cm

            if left_hits == 0:
                continue

            coverage = context_hits / len(query_tokens)
            min_required = 1 if len(query_tokens) == 1 else 2
            if context_hits < min_required or coverage < 0.5:
                continue

            if table_match:
                score += 0.5

            if score > best_score:
                best_score = score
                best_payload = {
                    "answer": value_side,
                    "quote": line,
                    "source_url": url,
                }

    if best_payload is None:
        return empty_resp
    return json.dumps(best_payload, ensure_ascii=False)


class LLMEngine:
    """Lazy-loading local Hugging Face Transformers engine with MOCK_LLM=1 support."""

    def __init__(self, model_path: str | None = None, mock: bool | None = None):
        self.model_path = model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH)
        if mock is None:
            self.mock = os.environ.get("MOCK_LLM") == "1"
        else:
            self.mock = mock
        self._model: Any = None
        self._tokenizer: Any = None
        self._torch: Any = None

    def load(self) -> None:
        if self.mock or self._model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        is_local = os.path.isdir(self.model_path)
        tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=is_local,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                dtype=torch.bfloat16,
                device_map="auto",
                low_cpu_mem_usage=True,
                local_files_only=is_local,
            )
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                torch_dtype=torch.bfloat16,
                device_map="auto",
                low_cpu_mem_usage=True,
                local_files_only=is_local,
            )

        model.eval()
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.temperature = None
            model.generation_config.top_p = None
            model.generation_config.top_k = None

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model

    def generate(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 256) -> str:
        if self.mock:
            return mock_generate(system_prompt, user_prompt)

        self.load()
        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        try:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = tokenizer(
            [prompt_text],
            return_tensors="pt",
            truncation=True,
            max_length=4096,
        )
        target_device = getattr(model, "device", None)
        if target_device is not None:
            inputs = inputs.to(target_device)

        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )

        input_len = inputs["input_ids"].shape[1]
        new_tokens = generated_ids[0][input_len:]
        output_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

        del inputs, generated_ids, new_tokens
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return output_text


def handle_request_payload(engine: LLMEngine, payload: dict[str, Any]) -> dict[str, Any]:
    """Dispatch a daemon JSON request against an LLMEngine instance."""
    action = payload.get("action")
    if action == "ping":
        return {"status": "ok"}
    if action == "generate":
        system_prompt = str(payload.get("system_prompt", ""))
        user_prompt = str(payload.get("user_prompt", ""))
        max_new_tokens = int(payload.get("max_new_tokens", 256))
        text = engine.generate(system_prompt, user_prompt, max_new_tokens=max_new_tokens)
        return {"status": "ok", "text": text}
    return {"status": "error", "error": f"Unknown action: {action}"}


def _send_socket_request(socket_path: str, payload: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        raise RuntimeError("AF_UNIX is not supported on this platform")

    raw = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    with socket.socket(af_unix, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(socket_path)
        conn.sendall(raw)
        chunks: list[bytes] = []
        while True:
            data = conn.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    response_line = b"".join(chunks).decode("utf-8", errors="replace").splitlines()[0]
    return json.loads(response_line)


def _spawn_detached_daemon(socket_path: str) -> None:
    env = os.environ.copy()
    env["ROCM_WEB_AGENT_SOCK"] = socket_path
    daemon_script = str(Path(__file__).resolve())

    with open(os.devnull, "rb") as devnull_in, open(DEFAULT_LOG_PATH, "ab") as log_out:
        subprocess.Popen(
            [sys.executable, daemon_script],
            stdin=devnull_in,
            stdout=log_out,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
            close_fds=True,
        )


def query_daemon(
    system_prompt: str,
    user_prompt: str,
    max_new_tokens: int = 256,
    socket_path: str | None = None,
    startup_timeout: float = 120.0,
) -> str:
    """Query the resident Unix-socket daemon, auto-starting it if needed."""
    sock_path = socket_path or os.environ.get("ROCM_WEB_AGENT_SOCK", DEFAULT_SOCKET_PATH)
    use_mock = os.environ.get("MOCK_LLM") == "1"
    force_daemon = os.environ.get("USE_DAEMON") == "1"

    if (use_mock and not force_daemon) or not hasattr(socket, "AF_UNIX"):
        return LLMEngine(mock=use_mock).generate(
            system_prompt,
            user_prompt,
            max_new_tokens=max_new_tokens,
        )

    payload = {
        "action": "generate",
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "max_new_tokens": max_new_tokens,
    }

    try:
        resp = _send_socket_request(sock_path, payload, timeout=30.0)
        if resp.get("status") == "ok":
            return str(resp.get("text", ""))
    except (FileNotFoundError, ConnectionRefusedError, OSError):
        pass

    try:
        _spawn_detached_daemon(sock_path)
        deadline = time.monotonic() + startup_timeout
        while time.monotonic() < deadline:
            try:
                ping = _send_socket_request(sock_path, {"action": "ping"}, timeout=2.0)
                if ping.get("status") == "ok":
                    resp = _send_socket_request(sock_path, payload, timeout=60.0)
                    if resp.get("status") == "ok":
                        return str(resp.get("text", ""))
                    break
            except (FileNotFoundError, ConnectionRefusedError, OSError, json.JSONDecodeError, IndexError):
                time.sleep(0.25)
    except Exception:
        pass

    # Fallback to in-process execution if daemon could not be reached
    return LLMEngine(mock=use_mock).generate(
        system_prompt,
        user_prompt,
        max_new_tokens=max_new_tokens,
    )


def serve_unix_socket(socket_path: str | None = None) -> None:
    """Run the resident Unix-socket LLM daemon."""
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None:
        raise RuntimeError("Unix-domain sockets are not supported on this platform")

    sock_path = socket_path or os.environ.get("ROCM_WEB_AGENT_SOCK", DEFAULT_SOCKET_PATH)
    lock_file = None
    if fcntl is not None:
        lock_file = open(DEFAULT_LOCK_PATH, "w", encoding="utf-8")
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock_file.close()
            return

    engine = LLMEngine()
    engine.load()

    if os.path.exists(sock_path):
        os.unlink(sock_path)

    server = socket.socket(af_unix, socket.SOCK_STREAM)
    server.bind(sock_path)
    server.listen(16)

    running = True

    def _handle_signal(signum: int, frame: Any) -> None:
        del signum, frame
        nonlocal running
        running = False
        try:
            server.close()
        except OSError:
            pass

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        while running:
            try:
                conn, _ = server.accept()
            except OSError:
                break

            with conn:
                try:
                    chunks: list[bytes] = []
                    while True:
                        data = conn.recv(65536)
                        if not data:
                            break
                        chunks.append(data)
                        if b"\n" in data:
                            break
                    raw_msg = b"".join(chunks).decode("utf-8", errors="replace").strip()
                    if not raw_msg:
                        continue
                    request_payload = json.loads(raw_msg)
                    response_payload = handle_request_payload(engine, request_payload)
                except Exception as exc:
                    response_payload = {"status": "error", "error": str(exc)}

                conn.sendall((json.dumps(response_payload, ensure_ascii=False) + "\n").encode("utf-8"))
    finally:
        try:
            server.close()
        except OSError:
            pass
        if os.path.exists(sock_path):
            try:
                os.unlink(sock_path)
            except OSError:
                pass
        if lock_file is not None:
            lock_file.close()


if __name__ == "__main__":
    serve_unix_socket()
