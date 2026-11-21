#!/usr/lib/omarchy-mlx/venv/bin/python
"""Authenticated, offline OpenAI-compatible wrapper over omarchy-mlx + mlx_lm.server."""

from __future__ import annotations

import argparse
import functools
import hmac
import http.server
import logging
import os
import signal
import socket
import sys
import threading
import time
from pathlib import Path


def _require_offline_env() -> None:
  os.environ["HF_HUB_OFFLINE"] = "1"
  os.environ["TRANSFORMERS_OFFLINE"] = "1"


def _positive_int(value: str) -> int:
  parsed = int(value)
  if parsed <= 0:
    raise argparse.ArgumentTypeError("must be > 0")
  return parsed


def _non_negative_int(value: str) -> int:
  parsed = int(value)
  if parsed < 0:
    raise argparse.ArgumentTypeError("must be >= 0")
  return parsed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
  """Parse omarchy-local-ai compatible CLI flags for Apple Silicon MLX serving."""
  parser = argparse.ArgumentParser(
    prog="omarchy-mlx-server",
    description="Authenticated offline OpenAI-compatible MLX server for omarchy-local-ai.",
  )
  parser.add_argument("--host", default="0.0.0.0", help="Listen address (default: 0.0.0.0)")
  parser.add_argument("--port", type=_positive_int, default=8080, help="Listen port (default: 8080)")
  parser.add_argument("--model", required=True, help="Local directory containing the MLX model")
  parser.add_argument("--alias", default=None, help="Public model id reported by /v1/models")
  parser.add_argument("--ctx-size", type=_positive_int, default=32768, help="Admitted total context budget")
  parser.add_argument("--temp", type=float, default=0.7, help="Default sampling temperature (default: 0.7)")
  parser.add_argument("--top-p", type=float, default=0.95, help="Default top-p (default: 0.95)")
  parser.add_argument("--top-k", type=_non_negative_int, default=0, help="Default top-k (default: 0)")
  parser.add_argument("--min-p", type=float, default=0.0, help="Default min-p (default: 0.0)")
  parser.add_argument("--max-tokens", type=_positive_int, default=4096, help="Default max output tokens when omitted")
  parser.add_argument("--prompt-cache-size", type=_non_negative_int, default=0, help="Prompt cache entries (default: 0)")
  parser.add_argument("--prefill-step-size", type=_positive_int, default=512, help="Prefill chunk size (default: 512)")
  parser.add_argument(
    "--cache-limit-gib",
    type=float,
    default=1.0,
    help="Most memory MLX keeps cached for reuse after a step frees it (default: 1.0 GiB)",
  )
  parser.add_argument("--enable-thinking", action="store_true", help="Default chat template thinking mode on")
  parser.add_argument(
    "--log-level",
    default="INFO",
    choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
    help="Log verbosity (default: INFO)",
  )
  return parser.parse_args(argv)


class ContextLengthError(ValueError):
  """Raised when prompt + max_tokens exceeds the server's --ctx-size budget."""


def _install_context_cap(server_module, ctx_size: int) -> None:
  """Wrap ResponseGenerator._tokenize to enforce --ctx-size on prompt + output."""
  generator = server_module.ResponseGenerator
  original = generator._tokenize

  @functools.wraps(original)
  def _capped_tokenize(self, tokenizer, request, args):
    result = original(self, tokenizer, request, args)
    prompt_len = len(result[0])
    if prompt_len >= ctx_size:
      raise ContextLengthError(
        f"request rejected: prompt ({prompt_len} tokens) fills or exceeds --ctx-size ({ctx_size})"
      )
    remaining = ctx_size - prompt_len
    explicit = bool(getattr(args, "_omarchy_explicit_max_tokens", True))
    max_tokens = getattr(args, "max_tokens", None)
    if max_tokens is None or isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
      raise ContextLengthError(f"request rejected: max_tokens must be a positive int, got {max_tokens!r}")
    if not explicit:
      args.max_tokens = min(max_tokens, remaining)
    elif prompt_len + max_tokens > ctx_size:
      raise ContextLengthError(
        f"request rejected: prompt ({prompt_len} tokens) + max_tokens ({max_tokens}) exceeds --ctx-size ({ctx_size})"
      )
    return result

  generator._tokenize = _capped_tokenize


def _build_mlx_cli_args(args: argparse.Namespace, model_dir: str) -> argparse.Namespace:
  """Construct the full argparse.Namespace expected by mlx_lm.server.ModelProvider."""
  return argparse.Namespace(
    model=model_dir,
    adapter_path=None,
    host=args.host,
    port=args.port,
    allowed_origins=["*"],
    draft_model=None,
    num_draft_tokens=3,
    trust_remote_code=False,
    log_level=args.log_level,
    chat_template="",
    use_default_chat_template=False,
    temp=args.temp,
    top_p=args.top_p,
    top_k=args.top_k,
    min_p=args.min_p,
    max_tokens=args.max_tokens,
    chat_template_args={},
    decode_concurrency=1,
    prompt_concurrency=1,
    prefill_step_size=args.prefill_step_size,
    prompt_cache_size=args.prompt_cache_size,
    prompt_cache_bytes=None,
    pipeline=False,
  )


def _send_json_response(handler, status: int, payload: dict) -> None:
  import json

  body = json.dumps(payload).encode("utf-8")
  handler._set_completion_headers(status)
  handler.send_header("Content-Length", str(len(body)))
  handler.end_headers()
  handler.wfile.write(body)
  handler.wfile.flush()


class _ShutdownHTTPServer(http.server.ThreadingHTTPServer):
  allow_reuse_address = True
  daemon_threads = True


def serve(args: argparse.Namespace, api_key: str, model_dir: Path) -> int:
  """Initialize Honeykrisp MLX, preload the model, and run the HTTP server cleanly."""
  _require_offline_env()
  logging.basicConfig(
    level=getattr(logging, args.log_level.upper(), logging.INFO),
    format="%(asctime)s - %(levelname)s - %(message)s",
  )

  from mlx_omarchy_serve import _mlxlm_server as cap_shim
  from mlx_omarchy_serve.perf_placement import apply_from_env

  applied, detail = apply_from_env()
  logging.info("uclamp placement %s (%s)", "applied" if applied else "skipped", detail)

  import mlx.core as mx
  import mlx_lm.server as server_module

  cap_shim.check_build_stamp()
  cap_shim.check_pinned(server_module)

  if not args.enable_thinking:
    cap_shim.install_thinking_switch(server_module)
  _install_context_cap(server_module, args.ctx_size)

  alias = args.alias or model_dir.name or "default"
  pinned_model = str(model_dir.resolve())
  cli_args = _build_mlx_cli_args(args, pinned_model)

  dev = mx.default_device()
  logging.info("MLX device: %s", dev)
  # MLX keeps every buffer a step frees for reuse, without bound by default. A long prefill frees
  # attention scratch at each 512-token chunk, so the cache grows with the context until the
  # kernel's OOM killer ends the server; bounding it trades a little reallocation for a peak
  # that tracks the model and its KV cache. HK_SYSMEM, the heap the engine gave Honeykrisp, is
  # also MLX's limit, past which it frees its cache before allocating.
  mx.set_cache_limit(int(args.cache_limit_gib * 2**30))
  heap = os.environ.get("HK_SYSMEM", "")
  if heap.isdigit() and int(heap) > 0:
    mx.set_memory_limit(int(heap))
  logging.info("MLX cache limit %.1f GiB, memory limit %s", args.cache_limit_gib, heap or "default")

  model_provider = server_module.ModelProvider(cli_args)
  model_provider._model_map = {"default_model": pinned_model, alias: pinned_model}

  load_lock = threading.Lock()
  load_state = {"ready": False, "error": None}
  orig_load_default = model_provider.load_default

  def tracked_load_default():
    try:
      orig_load_default()
      with load_lock:
        load_state["ready"] = True
      logging.info("Model preloaded and ready: %s (alias=%s)", pinned_model, alias)
    except Exception as exc:
      logging.exception("Model preload failed")
      with load_lock:
        load_state["error"] = f"{type(exc).__name__}: {exc}"

  model_provider.load_default = tracked_load_default

  prompt_cache = server_module.LRUPromptCache(args.prompt_cache_size)
  response_generator = server_module.ResponseGenerator(model_provider, prompt_cache)

  err_tls = threading.local()
  orig_generate = response_generator.generate

  def wrapped_generate(request, generation_args, progress_callback=None):
    generation_args._omarchy_explicit_max_tokens = getattr(err_tls, "explicit_max_tokens", True)
    try:
      return orig_generate(request, generation_args, progress_callback=progress_callback)
    except ContextLengthError:
      err_tls.status = 400
      raise

  response_generator.generate = wrapped_generate

  expected_auth = f"Bearer {api_key}".encode("utf-8")
  started_ts = int(time.time())

  class _OmarchyAPIHandler(server_module.APIHandler):
    disable_nagle_algorithm = True

    def log_message(self, format, *log_args):
      logging.info("%s - " + format, self.address_string(), *log_args)

    def _authorized(self) -> bool:
      header = self.headers.get("Authorization", "")
      return hmac.compare_digest(header.encode("utf-8"), expected_auth)

    def _reject_unauth(self) -> None:
      _send_json_response(
        self,
        401,
        {"error": {"message": "Unauthorized", "type": "authentication_error"}},
      )

    def _check_ready_or_error(self) -> bool:
      with load_lock:
        ready = load_state["ready"]
        error = load_state["error"]
      if error is not None:
        _send_json_response(
          self,
          500,
          {"error": {"message": "Model failed to load", "type": "server_error"}},
        )
        return False
      if not ready:
        _send_json_response(
          self,
          503,
          {"error": {"message": "Model is loading", "type": "service_unavailable"}},
        )
        return False
      return True

    def _set_completion_headers(self, status_code: int = 200):
      if status_code == 404 and getattr(err_tls, "status", None) == 400:
        status_code = 400
        err_tls.status = None
      super()._set_completion_headers(status_code)

    def do_GET(self):
      path = self.path.split("?", 1)[0]
      if path == "/health":
        with load_lock:
          ready = load_state["ready"]
          error = load_state["error"]
        if error is not None:
          _send_json_response(self, 500, {"status": "error"})
        elif not ready:
          _send_json_response(self, 503, {"status": "loading"})
        else:
          _send_json_response(self, 200, {"status": "ok"})
        return
      if not self._authorized():
        self._reject_unauth()
        return
      if not self._check_ready_or_error():
        return
      if path == "/v1/models":
        _send_json_response(
          self,
          200,
          {
            "object": "list",
            "data": [{"id": alias, "object": "model", "created": started_ts}],
          },
        )
        return
      if path == f"/v1/models/{alias}":
        _send_json_response(self, 200, {"id": alias, "object": "model", "created": started_ts})
        return
      _send_json_response(self, 404, {"error": {"message": "Not Found", "type": "invalid_request_error"}})

    def do_OPTIONS(self):
      if not self._authorized():
        self._reject_unauth()
        return
      super().do_OPTIONS()

    def do_POST(self):
      if not self._authorized():
        self._reject_unauth()
        return
      if not self._check_ready_or_error():
        return
      self.path = self.path.split("?", 1)[0]
      super().do_POST()

    def _reject_method(self):
      if not self._authorized():
        self._reject_unauth()
        return
      _send_json_response(self, 405, {"error": {"message": "Method Not Allowed", "type": "invalid_request_error"}})

    do_HEAD = _reject_method
    do_PUT = _reject_method
    do_DELETE = _reject_method
    do_PATCH = _reject_method

    def validate_model_parameters(self):
      raw_max = self.body.get("max_completion_tokens")
      if raw_max is None:
        raw_max = self.body.get("max_tokens")
      self._explicit_max_tokens = raw_max is not None
      if raw_max is None:
        self.max_tokens = self.response_generator.cli_args.max_tokens
      if self.temperature is None:
        self.temperature = self.response_generator.cli_args.temp
      if self.top_p is None:
        self.top_p = self.response_generator.cli_args.top_p
      if self.top_k is None:
        self.top_k = self.response_generator.cli_args.top_k
      if self.min_p is None:
        self.min_p = self.response_generator.cli_args.min_p
      # Never permit request fields to redirect weights, draft models, or adapters.
      self.requested_model = alias
      self.requested_draft_model = "default_model"
      self.adapter = None
      if self.chat_template_kwargs is not None and not isinstance(self.chat_template_kwargs, dict):
        raise ValueError("chat_template_kwargs must be an object")
      if self.stream_options is not None:
        if not isinstance(self.stream_options, dict):
          raise ValueError("stream_options must be an object")
        self.stream_options = {
          **self.stream_options,
          "include_usage": bool(self.stream_options.get("include_usage", False)),
        }
      if self.path in ("/v1/chat/completions", "/chat/completions"):
        messages = self.body.get("messages")
        if not isinstance(messages, list) or not messages:
          raise ValueError("messages must be a non-empty list")
      elif self.path == "/v1/completions":
        prompt = self.body.get("prompt")
        if not isinstance(prompt, (str, list)) or prompt == "":
          raise ValueError("prompt must be a non-empty string or token list")
      super().validate_model_parameters()

    def handle_completion(self, request, stop_words):
      err_tls.status = None
      err_tls.explicit_max_tokens = getattr(self, "_explicit_max_tokens", True)
      try:
        return super().handle_completion(request, stop_words)
      finally:
        err_tls.status = None

  infos = socket.getaddrinfo(args.host, args.port, type=socket.SOCK_STREAM, flags=socket.AI_PASSIVE)
  _ShutdownHTTPServer.address_family, _, _, _, server_address = next(iter(infos))
  fingerprint = server_module.get_system_fingerprint()
  httpd = _ShutdownHTTPServer(
    server_address,
    lambda *h_args, **h_kwargs: _OmarchyAPIHandler(
      response_generator,
      system_fingerprint=fingerprint,
      *h_args,
      **h_kwargs,
    ),
  )

  stop_event = threading.Event()

  def _request_stop(signum, _frame):
    logging.info("Received signal %d, shutting down", signum)
    stop_event.set()

  signal.signal(signal.SIGTERM, _request_stop)
  signal.signal(signal.SIGINT, _request_stop)

  def _reaper():
    stop_event.wait()
    httpd.shutdown()

  threading.Thread(target=_reaper, name="omarchy-mlx-reaper", daemon=True).start()
  logging.info("Listening on http://%s:%d (alias=%s ctx=%d)", args.host, args.port, alias, args.ctx_size)
  try:
    httpd.serve_forever()
  finally:
    httpd.server_close()
    response_generator.stop_and_join()
  return 0


def main(argv: list[str] | None = None) -> int:
  args = parse_args(argv)
  api_key = os.environ.get("MLX_API_KEY", "")
  if not api_key:
    print("error: MLX_API_KEY environment variable is required and must be non-empty", file=sys.stderr)
    return 2
  model_dir = Path(args.model)
  if not model_dir.is_dir():
    print(f"error: --model directory does not exist: {model_dir}", file=sys.stderr)
    return 2
  return serve(args, api_key, model_dir)


if __name__ == "__main__":
  sys.exit(main())
