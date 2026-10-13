"""Pinned official HTTPS API, pooled connection, complete receipts, no retries/cache."""
import http.client
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import ssl
import time
from urllib import error
from urllib.parse import urlparse

ENDPOINT = "https://api.typesafe.ai/v1/systemone"


class CloudFault(RuntimeError):
    def __init__(self, message, status=None):
        self.status = status
        super().__init__(message)


def finite_json(value):
    if isinstance(value, float) and not math.isfinite(value):
        raise CloudFault("Non-finite request or response value")
    if isinstance(value, dict):
        for v in value.values(): finite_json(v)
    elif isinstance(value, (list, tuple)):
        for v in value: finite_json(v)


def probability(value):
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise CloudFault("Invalid probability/confidence")


class TypeSafeClient:
    def __init__(self, model, max_requests, key=None, timeout=20, log_path=None, transport=None, proxy=None):
        if not re.fullmatch(r"jev-\d+\.\d+\.\d+", model):
            raise CloudFault("Pinned version required")
        if type(max_requests) is not int or max_requests < 1:
            raise CloudFault("Explicit transport guard required")
        if not 0 < timeout <= 60:
            raise CloudFault("Invalid request timeout")
        self.model, self.max_requests, self.key = model, max_requests, key
        self.timeout, self.transport = timeout, transport
        self.log_path = Path(log_path) if log_path else None
        self.requests = self.input_tokens = self.output_tokens = self.successful_requests = 0
        self.wall_seconds = 0.0
        self.unpriced_requests = 0
        self.connection = None
        self.proxy = proxy
        self.last_http_metadata = {}
        self.last_raw_body = None
        self.validation_notes = []
        self.rounding_compatible_answers = 0

    def _append(self, event):
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as f:
                line=json.dumps(event, ensure_ascii=False, allow_nan=False)
                if self.key:
                    escaped=json.dumps(self.key,ensure_ascii=False)[1:-1]
                    line=line.replace(escaped,"[REDACTED_CREDENTIAL]")
                f.write(line + "\n")
                f.flush(); os.fsync(f.fileno())

    def _send(self, encoded):
        if self.connection is None:
            if self.proxy:
                p = urlparse(self.proxy)
                if p.scheme != "http" or p.hostname != "127.0.0.1" or p.port != 17890 or p.username or p.password:
                    raise CloudFault("Only the user-confirmed loopback tunnel is allowed")
                self.connection = http.client.HTTPSConnection(p.hostname, p.port, timeout=self.timeout, context=ssl.create_default_context())
                self.connection.set_tunnel("api.typesafe.ai", 443)
            else:
                self.connection = http.client.HTTPSConnection("api.typesafe.ai", timeout=self.timeout, context=ssl.create_default_context())
        self.connection.request("POST", "/v1/systemone", encoded, {"Content-Type": "application/json", "Authorization": "Bearer " + self.key})
        response = self.connection.getresponse()
        raw = response.read(2_000_001)
        # Preserve the exact bounded response before parsing or validation.
        # Only whitelisted diagnostic headers are retained; never auth headers.
        self.last_raw_body = raw
        self.last_http_metadata = {
            "http_status": response.status,
            "provider_request_id": response.getheader("x-typesafe-request-id"),
            "raw_body_truncated": len(raw) > 2_000_000,
        }
        if response.status != 200:
            raise CloudFault("Official API returned HTTP error; no retry", response.status)
        if len(raw) > 2_000_000:
            raise CloudFault("Oversized response")
        return json.loads(raw)

    def decide(self, state, questions):
        if self.requests >= self.max_requests:
            raise CloudFault("Transport guard exhausted; this is not a scored policy failure")
        finite_json(state); finite_json(questions)
        if not isinstance(state, (dict, list, str)) or not isinstance(questions, dict) or not questions:
            raise CloudFault("Invalid request shape")
        for q in questions.values():
            if not isinstance(q, dict) or q.get("type") != "choice" or not q.get("instructions"):
                raise CloudFault("Explicit typed Choice required")
            if not isinstance(q.get("criteria"), dict) or not 2 <= len(q["criteria"]) <= 255:
                raise CloudFault("Choice requires 2..255 options")
        if self.transport is None and (not self.key or any(c.isspace() for c in self.key)):
            raise CloudFault("Missing/invalid credential; no request sent")
        payload = {"model": self.model, "state": state, "questions": questions}
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self.requests += 1
        self.last_http_metadata = {}
        self.last_raw_body = None
        self.validation_notes = []
        began = time.monotonic()
        event = {"request_index": self.requests, "request": payload, "endpoint": ENDPOINT,
                 "mode": "offline_fixture" if self.transport else "cloud_api", "cache_hit": False}
        usage_recorded = False
        try:
            data = self.transport(payload) if self.transport else self._send(encoded)
            if self.transport:
                self.last_raw_body = json.dumps(data, ensure_ascii=False, allow_nan=True).encode()
                self.last_http_metadata = {"http_status": None, "offline_fixture": True}
            if isinstance(data, dict):
                # A malformed finite response must remain available for audit.
                # Nonfinite JSON is retained as raw bytes rather than breaking
                # the strict JSON event writer in the fault handler.
                try:
                    json.dumps(data, allow_nan=False)
                    event["response"] = data
                except (ValueError, TypeError):
                    pass
                usage = data.get("usage")
                if isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in ("input_tokens", "output_tokens")):
                    self.input_tokens += usage["input_tokens"]; self.output_tokens += usage["output_tokens"]
                    event["receipt_usage"] = usage
                    usage_recorded = True
            self._validate(data, questions)
            self.successful_requests += 1
            event.update(response=data, status="PASS")
            return data
        except error.HTTPError as exc:
            event.update(status="INFRASTRUCTURE_FAULT", http_status=exc.code, error="HTTP error; no retry")
            raise CloudFault(event["error"], exc.code) from None
        except CloudFault as exc:
            event.update(status="INFRASTRUCTURE_FAULT", http_status=exc.status, error=str(exc))
            raise
        except Exception as exc:
            event.update(status="INFRASTRUCTURE_FAULT", error=type(exc).__name__)
            raise CloudFault("Transport/response fault: " + type(exc).__name__) from None
        finally:
            elapsed = time.monotonic() - began
            self.wall_seconds += elapsed
            if not usage_recorded: self.unpriced_requests += 1
            event["http_wall_seconds"] = elapsed
            event.update(self.last_http_metadata)
            event["response_validation_notes"] = list(self.validation_notes)
            if self.last_raw_body is not None:
                raw = self.last_raw_body
                redactions = 0
                if self.key:
                    secret = self.key.encode()
                    redactions = raw.count(secret)
                    raw = raw.replace(secret, b"[REDACTED_CREDENTIAL]")
                event["raw_response_base64"] = base64.b64encode(raw).decode()
                event["raw_response_sha256"] = hashlib.sha256(raw).hexdigest()
                event["raw_response_credential_redactions"] = redactions
            self._append(event)

    def _validate(self, data, questions):
        if not isinstance(data, dict) or data.get("model") != self.model:
            raise CloudFault("Resolved model drift")
        finite_json(data)
        answers = data.get("answers")
        if not isinstance(answers, dict) or set(answers) != set(questions):
            raise CloudFault("Response question mismatch")
        for name, q in questions.items():
            a = answers[name]
            if not isinstance(a, dict) or a.get("type") != "choice":
                raise CloudFault("Response answer type mismatch")
            p = a.get("probabilities")
            if not isinstance(p, dict) or set(p) != set(q["criteria"]):
                raise CloudFault("Response option mismatch")
            for x in p.values(): probability(x)
            total = math.fsum(p.values())
            residual = abs(total - 1.0)
            # The official SDK describes probabilities as approximately summing
            # to one. Observed cloud responses are rounded to two decimals.
            # Accept only deviations explained by rounding at that precision,
            # with a hard 0.02 cap; preserve all original values and choices.
            coarse = all(abs(x * 100 - round(x * 100)) <= 1e-8 for x in p.values())
            tolerance = min(.02, .005 * len(p)) if coarse else 1e-3
            note = {"question": name, "probability_sum": total, "absolute_residual": residual,
                    "allowed_absolute_residual": tolerance, "two_decimal_precision": coarse}
            if residual > tolerance + 1e-12:
                note["status"] = "REJECTED_NORMALIZATION"
                self.validation_notes.append(note)
                raise CloudFault("Probability normalization failure for %s: sum=%.12g tolerance=%.12g" % (name,total,tolerance))
            if residual > 1e-3:
                note["status"] = "ACCEPTED_ROUNDING_COMPATIBILITY"
                self.validation_notes.append(note)
                self.rounding_compatible_answers += 1
            selected = a.get("choice")
            if selected not in p or p[selected] < max(p.values()) - 1e-6: raise CloudFault("Invalid selected option")
            probability(a.get("confidence"))
        u = data.get("usage")
        if not isinstance(u, dict) or any(type(u.get(k)) is not int or u[k] < 0 for k in ("input_tokens", "output_tokens")):
            raise CloudFault("Missing/invalid token receipt")

    def summary(self):
        return {"model": self.model, "http_requests": self.requests, "successful_http_requests": self.successful_requests,
                "input_tokens": self.input_tokens, "output_tokens": self.output_tokens, "unpriced_requests": self.unpriced_requests,
                "http_wall_seconds": self.wall_seconds, "estimated_cost_usd": self.input_tokens * 0.042 / 1e6,
                "cost_source": "reported token receipts times published rate; not account balance",
                "request_transport_guard": self.max_requests, "cache_hits": 0, "automatic_retries": 0,
                "rounding_compatible_answers": self.rounding_compatible_answers}

    def close(self):
        if self.connection: self.connection.close()
