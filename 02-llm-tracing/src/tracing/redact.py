"""M7 · PII redaction: mask emails, phone numbers and ID numbers before traces are stored.

Wired into `tracing.tracer.span()` right before OpenTelemetry export and JSONL writing, so
raw personal data never leaves the process into trace logs or Langfuse — while the function's
actual return value to the caller is untouched.

Set `PII_REDACTION=off` only when benchmarking or comparing unredacted traces locally.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

# Order matters: emails first so numeric local-parts (e.g. john254712345678@x.com) become
# [EMAIL] rather than a half-redacted email containing [PHONE].
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Phone numbers:
# 1. International (+254 712 345 678, +1 (415) 555-0199, +44 20 7946 0958)
# 2. Compact 2547xxxxxxxx / 2541xxxxxxxx (Kenyan E.164 without '+')
# 3. Local Kenyan mobile 07xx xxx xxx / 01xx xxx xxx (spaces, dashes or compact)
# 4. North American 10-digit with separators: (415) 555-0199 or 415-555-0199
PHONE_RE = re.compile(
    r"(?:"
    r"\+\d{1,3}[\s.-]?(?:\(\d{1,4}\)[\s.-]?)?(?:\d[\s.-]?){7,12}\d"
    r"|\b254[17]\d{8}\b"
    r"|\b0[17]\d{2}[\s.-]?\d{3}[\s.-]?\d{3}\b"
    r"|\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}\b"
    r"|\b\d{3}[-.]\d{3}[-.]\d{4}\b"
    r")"
)

# ID numbers:
# - US SSN: 123-45-6789
# - Kenyan KRA PIN: A012345678Z or P051234567X
# - Labeled national ID / passport / Huduma / SSN numbers (keeps the label for readability)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
KRA_PIN_RE = re.compile(r"\b[AP]\d{9}[A-Z]\b")
LABELED_ID_RE = re.compile(
    r"\b((?:national\s+id|id(?:\s*(?:no\.?|number|#))?|passport(?:\s*(?:no\.?|number|#))?"
    r"|huduma(?:\s*(?:no\.?|number|#))?|ssn)\s*[:=#-]?\s*)"
    r"([A-Z]{0,2}\d{6,10}[A-Z]?)\b",
    re.IGNORECASE,
)

# Exact dict keys whose value is always treated as PII (even if it's an integer like 29481726).
# Deliberately excludes trace_id, span_id, tenant_id, tokens_in, tokens_out, etc.
SENSITIVE_KEYS: dict[str, str] = {
    "email": "[EMAIL]",
    "user_email": "[EMAIL]",
    "phone": "[PHONE]",
    "phone_number": "[PHONE]",
    "mobile": "[PHONE]",
    "national_id": "[ID]",
    "id_number": "[ID]",
    "passport": "[ID]",
    "passport_number": "[ID]",
    "huduma_number": "[ID]",
    "kra_pin": "[ID]",
    "ssn": "[ID]",
}


def redaction_enabled() -> bool:
    return os.environ.get("PII_REDACTION", "on").lower() not in {"0", "off", "false", "no"}


def redact_text(text: str) -> str:
    """Mask emails, phone numbers and ID numbers in a string."""
    text = EMAIL_RE.sub("[EMAIL]", text)
    text = PHONE_RE.sub("[PHONE]", text)
    text = SSN_RE.sub("[ID]", text)
    text = KRA_PIN_RE.sub("[ID]", text)
    text = LABELED_ID_RE.sub(r"\1[ID]", text)
    return text


def redact_value(value: Any) -> Any:
    """Recursively redact strings and sensitive-key fields inside JSON-like span values."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    if isinstance(value, tuple):
        return [redact_value(v) for v in value]
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            placeholder = SENSITIVE_KEYS.get(key_str.lower())
            if placeholder is not None and v is not None:
                out[key_str] = placeholder
            else:
                out[key_str] = redact_value(v)
        return out
    return redact_text(str(value))


def _benchmark() -> None:
    """Measure recall on synthetic PII cases, false positives on non-PII, and µs/call overhead."""
    positives = [
        ("email", "Send receipt to jane.doe+rent@gmail.com please.", "[EMAIL]"),
        ("email_example", "Book via viewings@pwanilettings.example.", "[EMAIL]"),
        ("ke_intl_phone", "Call +254 712 345 678 after 5pm.", "[PHONE]"),
        ("ke_compact_phone", "WhatsApp 254712345678 for keys.", "[PHONE]"),
        ("ke_local_07", "My number is 0712 345 678.", "[PHONE]"),
        ("ke_local_01", "Reach me on 0110-123-456.", "[PHONE]"),
        ("us_phone", "Office line: (415) 555-0199 or +1-415-555-0199.", "[PHONE]"),
        ("uk_phone", "Landlord is at +44 20 7946 0958.", "[PHONE]"),
        ("ke_national_id", "My National ID: 29481726.", "[ID]"),
        ("labeled_id", "Tenant ID #34567890 paid deposit.", "[ID]"),
        ("passport", "Passport No. AK123456 attached.", "[ID]"),
        ("kra_pin", "KRA PIN is A012345678Z for the lease.", "[ID]"),
        ("ssn", "US SSN 123-45-6789 on file.", "[ID]"),
    ]
    negatives = [
        "Pay KES 50,000 deposit to M-Pesa paybill 522100.",
        "Paybill 400200, application fee KES 2,000, late fee KES 500/day.",
        "Viewings run Monday to Saturday from 9am to 5pm on 2026-12-31.",
        "Chunk ruaka-rentals/tenancy-policy.md#5 retrieved by llama3.2:3b.",
        "Trace 441b21ab55aa4f0fb7d19576d0910d2c took 606.7 ms.",
    ]

    hits = sum(token in redact_text(sample) for _, sample, token in positives)
    false_pos = sum(redact_text(sample) != sample for sample in negatives)

    # Check real lab 01 tenant docs: agency emails & phones redacted, rent/paybill intact
    docs_dir = Path(__file__).resolve().parents[3] / "01-hybrid-rag" / "data" / "tenants"
    corpus_emails = corpus_phones = corpus_ids = 0
    if docs_dir.exists():
        for md in docs_dir.rglob("*.md"):
            red = redact_text(md.read_text("utf-8"))
            corpus_emails += red.count("[EMAIL]")
            corpus_phones += red.count("[PHONE]")
            corpus_ids += red.count("[ID]")

    sample_span = {
        "question": "My email is jane@example.com, phone +254 712 345 678, ID 29481726. Deposit?",
        "output": "Deposit is KES 50,000 to paybill 522100; confirm via +254 700 000 101 [1].",
        "attributes": {
            "tenant_id": "ruaka-rentals",
            "model": "llama3.2:3b",
            "tokens_in": 268,
            "tokens_out": 25,
            "retrieved": ["ruaka-rentals/tenancy-policy.md#1"],
        },
    }
    iters = 5_000
    t0 = time.perf_counter()
    for _ in range(iters):
        redact_value(sample_span)
    us_per_span = (time.perf_counter() - t0) * 1_000_000 / iters

    print(f"Synthetic PII recall:  {hits}/{len(positives)}")
    print(f"Non-PII false alarms:  {false_pos}/{len(negatives)}")
    print(
        f"Lab 01 corpus masks:   {corpus_emails} emails, {corpus_phones} phones, {corpus_ids} ids"
    )
    print(f"Overhead per span:     {us_per_span:.1f} µs ({iters} calls)")


if __name__ == "__main__":
    _benchmark()
