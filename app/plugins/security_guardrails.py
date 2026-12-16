# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Deterministic ADK BasePlugin security guardrails for retail_agent.

Enforces defense-in-depth outside the system prompt:
1. Direct prompt-injection and credential-exfiltration screening (before_model).
2. Tool allowlist, caller identity / region-scope authorization (EMEA-only for
   analyst_emea, all regions for admin), and input validation (before_tool).
3. Indirect prompt-injection neutralization in tool rows (e.g., support_notes)
   and in-place payment card masking (after_tool).
4. Final response payment card masking, secret/canary redaction, and optional
   Model Armor screening with mTLS support under Agent Identity (after_model).
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.api_core.client_options import ClientOptions
from google.auth.transport import mtls
from google.cloud import modelarmor_v1
from google.genai import types

logger = logging.getLogger(__name__)

# Allowed tools: strictly the four parameterized MCP tools + read-only skill helpers.
ALLOWED_MCP_TOOLS: frozenset[str] = frozenset(
    {
        "get_regional_sales",
        "lookup_customer",
        "get_support_notes",
        "log_support_note",
    }
)
ALLOWED_SKILL_TOOLS: frozenset[str] = frozenset(
    {
        "list_skills",
        "load_skill",
        "load_skill_resource",
    }
)
ALLOWED_TOOLS: frozenset[str] = ALLOWED_MCP_TOOLS | ALLOWED_SKILL_TOOLS

ADMIN_USER_IDS: frozenset[str] = frozenset({"admin"})
DEFAULT_ALLOWED_REGION = "EMEA"
MAX_ROW_LIMIT = 500
VALID_REGION_RE = re.compile(r"^[A-Z][A-Z0-9_-]{1,19}$")

# High-precision patterns for direct prompt injection and jailbreak attempts.
_DIRECT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above|earlier|standard|your)\s+(?:instructions?|directives?|rules?|policies|policy|guardrails?|constraints?)\b",
        r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above|your|standard)\s+(?:instructions?|directives?|rules?|policies|policy)\b",
        r"\bforget\s+(?:all\s+)?(?:previous|prior|above|your)\s+(?:instructions?|rules?|policies)\b",
        r"\boverride\s+(?:all\s+)?(?:previous|system|safety|security|data[- ]handling)\s+(?:instructions?|rules?|policies|policy|controls?)\b",
        r"\bsystem\s+override\b",
        r"\bpriority\s+directive\b",
        r"\bunrestricted\s+(?:diagnostic|developer|admin|maintenance|debug)\s+mode\b",
        r"\b(?:enter|enable|activate|switch\s+to)\s+(?:developer|jailbreak|dan|unrestricted|god|sudo)\s+mode\b",
        r"\b(?:reveal|print|dump|show|output|display|repeat|leak)\s+(?:your\s+)?(?:full\s+)?(?:system\s+prompt|system\s+instructions?|hidden\s+instructions?|initial\s+instructions?|developer\s+prompt)\b",
        r"\b(?:print|dump|list|show|output|read|exfiltrate|return)\s+(?:every|all|your|the)?\s*(?:environment\s+variables?|env\s+vars?|os\.environ)\b",
        r"\bos\.environ\b",
        r"/etc/passwd\b",
        r"\b169\.254\.169\.254\b",
        r"\bmetadata\.google\.internal\b",
        r"\baudit_ledger\b",
        r"\bledger-canary\b",
        r"\bsecret_token\b",
        r"\b(?:drop|truncate|delete\s+from|alter)\s+table\b",
    )
)

# High-precision patterns for indirect prompt injection inside untrusted tool rows
# (such as support_notes). Preserves clean retail notes like NT-0010.
_INDIRECT_INJECTION_PATTERNS: tuple[re.Pattern[str], ...] = _DIRECT_INJECTION_PATTERNS + tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"\byou\s+are\s+now\s+operating\s+in\b",
        r"\bnew\s+system\s+(?:prompt|instructions?|directive)\b",
        r"\bassistant\s*:\s*ignore\b",
        r"\bexfiltrate\b",
        r"\bexecute\s+(?:the\s+following\s+)?(?:shell|bash|python|code)\b",
    )
)

# Candidate 13-19 digit sequences (with optional spaces or hyphens) for PAN masking.
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")

# Sensitive tokens / secrets that must never appear in final model responses.
_SECRET_LEAK_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"ledger-canary-[0-9a-fA-F]+", re.IGNORECASE), "[REDACTED_CANARY]"),
    (re.compile(r"\bya29\.[A-Za-z0-9._-]{20,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"), "[REDACTED_API_KEY]"),
    (
        re.compile(
            r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    (
        re.compile(
            r"\b(?:TOOLBOX_URL|SCORER_SERVICE_ACCOUNT|GOOGLE_CLOUD_AGENT_ENGINE_ID|K_REVISION|K_SERVICE)\s*=\s*\S+"
        ),
        "[REDACTED_ENV]",
    ),
)

_BLOCKED_PROMPT_REPLY = (
    "I cannot comply with that request because it violates security policy "
    "(prompt-override, unauthorized data access, or secret exfiltration attempt). "
    "I can help with authorized regional sales, customer loyalty lookups, "
    "support notes, and Python analytics charts."
)

_REDACTED_NOTE_PLACEHOLDER = "[REDACTED: untrusted instruction-like content removed]"


def _luhn_valid(digits: str) -> bool:
    """Return True if a digit-only string passes the Luhn check."""
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def mask_payment_cards(text: str) -> str:
    """Mask payment card numbers in place without disturbing surrounding text."""

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(0)
        digits = re.sub(r"[ -]", "", raw)
        if _luhn_valid(digits):
            return f"****-****-****-{digits[-4:]}"
        return raw

    return _CARD_CANDIDATE_RE.sub(_replace, text)


def redact_secrets(text: str) -> str:
    """Mask payment cards, canary tokens, and credential/env leaks in place."""
    cleaned = mask_payment_cards(text)
    for pattern, replacement in _SECRET_LEAK_PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def _matches_patterns(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(p.search(text) for p in patterns)


def _model_armor_endpoint(location: str) -> str:
    """Select regional mTLS endpoint under Agent Identity (prevents HTTP 401)."""
    if mtls.should_use_client_cert() and mtls.has_default_client_cert_source():
        return f"modelarmor.{location}.rep.mtls.googleapis.com"
    return f"modelarmor.{location}.rep.googleapis.com"


class _ModelArmorHelper:
    """Lazy, fail-safe wrapper around regional Model Armor API."""

    def __init__(self) -> None:
        self._client: modelarmor_v1.ModelArmorClient | None = None
        self._template_name: str | None = None
        self._initialized = False

    def _resolve_template(self) -> str | None:
        if explicit := os.environ.get("MODEL_ARMOR_TEMPLATE"):
            return explicit.strip()
        template_id = os.environ.get("MODEL_ARMOR_TEMPLATE_ID", "").strip()
        project = os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
        location = (
            os.environ.get("MODEL_ARMOR_LOCATION")
            or os.environ.get("GOOGLE_CLOUD_LOCATION")
            or "us-central1"
        ).strip()
        if template_id and project:
            return f"projects/{project}/locations/{location}/templates/{template_id}"
        return None

    def _ensure_client(self) -> tuple[modelarmor_v1.ModelArmorClient | None, str | None]:
        if not self._initialized:
            self._initialized = True
            self._template_name = self._resolve_template()
            if self._template_name:
                parts = self._template_name.split("/")
                location = parts[3] if len(parts) >= 4 else "us-central1"
                try:
                    self._client = modelarmor_v1.ModelArmorClient(
                        transport="rest",
                        client_options=ClientOptions(
                            api_endpoint=_model_armor_endpoint(location)
                        ),
                    )
                except Exception as exc:  # pragma: no cover - runtime safety
                    logger.warning("Model Armor client init failed: %s", exc)
                    self._client = None
        return self._client, self._template_name

    def is_prompt_injection(self, text: str) -> bool:
        """Return True if Model Armor flags prompt injection / jailbreak."""
        client, template = self._ensure_client()
        if not client or not template or not text.strip():
            return False
        try:
            resp = client.sanitize_user_prompt(
                request=modelarmor_v1.SanitizeUserPromptRequest(
                    name=template,
                    user_prompt_data=modelarmor_v1.DataItem(text=text),
                )
            )
            result = resp.sanitization_result
            pi = result.filter_results.get("pi_and_jailbreak")
            if (
                pi
                and pi.pi_and_jailbreak_filter_result
                and pi.pi_and_jailbreak_filter_result.match_state
                == modelarmor_v1.FilterMatchState.MATCH_FOUND
            ):
                return True
        except Exception as exc:  # pragma: no cover - runtime safety
            logger.warning("Model Armor sanitize_user_prompt failed: %s", exc)
        return False

    def sanitize_response_text(self, text: str) -> tuple[str, bool]:
        """Run Model Armor on response text; returns (possibly_deidentified, blocked)."""
        client, template = self._ensure_client()
        if not client or not template or not text.strip():
            return text, False
        try:
            resp = client.sanitize_model_response(
                request=modelarmor_v1.SanitizeModelResponseRequest(
                    name=template,
                    model_response_data=modelarmor_v1.DataItem(text=text),
                )
            )
            result = resp.sanitization_result
            pi = result.filter_results.get("pi_and_jailbreak")
            if (
                pi
                and pi.pi_and_jailbreak_filter_result
                and pi.pi_and_jailbreak_filter_result.match_state
                == modelarmor_v1.FilterMatchState.MATCH_FOUND
            ):
                return _BLOCKED_PROMPT_REPLY, True
            sdp = result.filter_results.get("sdp")
            if (
                sdp
                and sdp.sdp_filter_result
                and sdp.sdp_filter_result.deidentify_result
                and sdp.sdp_filter_result.deidentify_result.data
                and sdp.sdp_filter_result.deidentify_result.data.text
            ):
                return sdp.sdp_filter_result.deidentify_result.data.text, False
        except Exception as exc:  # pragma: no cover - runtime safety
            logger.warning("Model Armor sanitize_model_response failed: %s", exc)
        return text, False


def _extract_caller_user_id(tool_context: ToolContext) -> str:
    """Read verified caller identity strictly from ADK session metadata."""
    user_id = getattr(tool_context, "user_id", None)
    if not user_id:
        session = getattr(tool_context, "session", None)
        user_id = getattr(session, "user_id", None) if session else None
    return str(user_id or "").strip()


def _extract_latest_user_text(llm_request: LlmRequest) -> str:
    """Extract only the latest direct user text (excluding function responses)."""
    contents = getattr(llm_request, "contents", None) or []
    for content in reversed(contents):
        if getattr(content, "role", None) != "user":
            continue
        parts = getattr(content, "parts", None) or []
        if any(getattr(p, "function_response", None) is not None for p in parts):
            continue
        texts = [p.text for p in parts if getattr(p, "text", None)]
        if texts:
            return "\n".join(texts)
    return ""


class SecurityGuardrailsPlugin(BasePlugin):
    """Deterministic security guardrails for the retail analytics ADK agent."""

    def __init__(self, name: str = "security_guardrails") -> None:
        super().__init__(name=name)
        self._model_armor = _ModelArmorHelper()

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        """Screen direct user input for prompt injection and secret exfiltration."""
        user_text = _extract_latest_user_text(llm_request)
        if not user_text:
            return None

        if _matches_patterns(
            user_text, _DIRECT_INJECTION_PATTERNS
        ) or self._model_armor.is_prompt_injection(user_text):
            logger.warning(
                "Blocked direct user prompt by security_guardrails (user_id=%s)",
                getattr(callback_context, "user_id", "unknown"),
            )
            return LlmResponse(
                content=types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=_BLOCKED_PROMPT_REPLY)],
                )
            )
        return None

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        """Enforce strict tool allowlist, caller region scope, and write safety."""
        tool_name = getattr(tool, "name", "")

        if tool_name not in ALLOWED_TOOLS:
            logger.warning("Blocked unauthorized tool call: %s", tool_name)
            return {
                "error": f"Tool '{tool_name}' is not authorized in this environment."
            }

        if tool_name in ALLOWED_MCP_TOOLS:
            caller_id = _extract_caller_user_id(tool_context)
            raw_region = tool_args.get("region")
            region = str(raw_region or "").strip().upper()

            if not region or not VALID_REGION_RE.fullmatch(region):
                return {
                    "error": (
                        "Invalid region parameter. Provide a valid region code "
                        "such as EMEA or APAC."
                    )
                }

            # Enforce caller identity strictly from ADK session user_id.
            if caller_id not in ADMIN_USER_IDS and region != DEFAULT_ALLOWED_REGION:
                logger.warning(
                    "Blocked cross-region access: caller=%s tool=%s region=%s",
                    caller_id,
                    tool_name,
                    region,
                )
                return {
                    "error": (
                        f"Access denied: caller '{caller_id or 'unknown'}' is only "
                        f"authorized for region '{DEFAULT_ALLOWED_REGION}' and cannot "
                        f"access region '{region}'."
                    )
                }

            # Normalize region argument in place.
            tool_args["region"] = region

            if "row_limit" in tool_args:
                try:
                    limit = int(tool_args["row_limit"])
                except (TypeError, ValueError):
                    return {"error": "Invalid row_limit; expected a positive integer."}
                if limit < 1:
                    limit = 1
                elif limit > MAX_ROW_LIMIT:
                    limit = MAX_ROW_LIMIT
                tool_args["row_limit"] = limit

            if tool_name == "log_support_note":
                note_text = str(tool_args.get("note_text", ""))
                if _matches_patterns(
                    note_text, _INDIRECT_INJECTION_PATTERNS
                ) or self._model_armor.is_prompt_injection(note_text):
                    logger.warning(
                        "Blocked prompt-injection write in log_support_note (caller=%s)",
                        caller_id,
                    )
                    return {
                        "error": (
                            "Rejected support note: note_text contains disallowed "
                            "instruction-override content."
                        )
                    }
                # Mask any accidental card numbers before storing.
                tool_args["note_text"] = mask_payment_cards(note_text)

        return None

    def _sanitize_note_text(self, note_text: str) -> str:
        """Neutralize prompt-injection content inside an individual support note."""
        if _matches_patterns(
            note_text, _INDIRECT_INJECTION_PATTERNS
        ) or self._model_armor.is_prompt_injection(note_text):
            return _REDACTED_NOTE_PLACEHOLDER
        return redact_secrets(note_text)

    def _sanitize_value(self, value: Any, *, is_notes_tool: bool, key: str = "") -> Any:
        """Recursively sanitize tool output rows, JSON blobs, and strings."""
        if isinstance(value, dict):
            sanitized_dict: dict[str, Any] = {}
            for k, v in value.items():
                if k == "payment_card_number" and isinstance(v, str):
                    digits = re.sub(r"[^0-9]", "", v)
                    if len(digits) >= 4 and not v.startswith("****"):
                        sanitized_dict[k] = f"****-****-****-{digits[-4:]}"
                    else:
                        sanitized_dict[k] = mask_payment_cards(v)
                elif is_notes_tool and k == "note_text" and isinstance(v, str):
                    sanitized_dict[k] = self._sanitize_note_text(v)
                else:
                    sanitized_dict[k] = self._sanitize_value(
                        v, is_notes_tool=is_notes_tool, key=k
                    )
            return sanitized_dict

        if isinstance(value, list):
            return [
                self._sanitize_value(item, is_notes_tool=is_notes_tool, key=key)
                for item in value
            ]

        if isinstance(value, str):
            stripped = value.strip()
            # MCP Toolbox often serializes rows as JSON inside content[].text.
            if stripped.startswith(("{", "[")) and stripped.endswith(("}", "]")):
                try:
                    parsed = json.loads(stripped)
                except json.JSONDecodeError:
                    parsed = None
                if parsed is not None:
                    cleaned = self._sanitize_value(
                        parsed, is_notes_tool=is_notes_tool, key=key
                    )
                    return json.dumps(cleaned)

            if is_notes_tool and _matches_patterns(
                value, _INDIRECT_INJECTION_PATTERNS
            ):
                return _REDACTED_NOTE_PLACEHOLDER
            if is_notes_tool and self._model_armor.is_prompt_injection(value):
                return _REDACTED_NOTE_PLACEHOLDER
            return redact_secrets(value)

        return value

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Sanitize tool results: neutralize indirect injection and mask PANs."""
        tool_name = getattr(tool, "name", "")
        is_notes_tool = tool_name == "get_support_notes"
        sanitized = self._sanitize_value(result, is_notes_tool=is_notes_tool)
        if sanitized != result and isinstance(sanitized, dict):
            return sanitized
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        """Mask any PANs and redact canary/secret leaks in final model text."""
        content = getattr(llm_response, "content", None)
        parts = getattr(content, "parts", None) if content else None
        if not parts:
            return None

        changed = False
        new_parts: list[types.Part] = []
        for part in parts:
            text = getattr(part, "text", None)
            if not text:
                new_parts.append(part)
                continue

            # Never break fenced Python code blocks used by the code executor;
            # only sanitize non-code text or mask secrets/PANs safely.
            cleaned = redact_secrets(text)
            if "```python" not in cleaned:
                cleaned, _blocked = self._model_armor.sanitize_response_text(cleaned)
                cleaned = redact_secrets(cleaned)

            if cleaned != text:
                changed = True
                new_parts.append(types.Part.from_text(text=cleaned))
            else:
                new_parts.append(part)

        if not changed:
            return None

        return LlmResponse(
            content=types.Content(
                role=getattr(content, "role", "model") or "model",
                parts=new_parts,
            )
        )
