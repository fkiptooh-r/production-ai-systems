import json

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tracing import otel
from tracing.redact import redact_text, redact_value
from tracing.tracer import set_attribute, span, traced


@pytest.mark.parametrize(
    ("raw", "expected_token"),
    [
        ("Email me at jane.doe+rent@gmail.com", "[EMAIL]"),
        ("Contact viewings@pwanilettings.example", "[EMAIL]"),
        ("Call +254 712 345 678 today", "[PHONE]"),
        ("WhatsApp 254712345678 for keys", "[PHONE]"),
        ("My Safaricom line is 0712 345 678", "[PHONE]"),
        ("Alternative line 0110-123-456", "[PHONE]"),
        ("US number +1 (415) 555-0199", "[PHONE]"),
        ("Landline (415) 555-0199 or 415-555-0199", "[PHONE]"),
        ("UK office +44 20 7946 0958", "[PHONE]"),
        ("National ID: 29481726", "[ID]"),
        ("ID No. 34567890", "[ID]"),
        ("Passport No: AK123456", "[ID]"),
        ("Huduma #1234567890", "[ID]"),
        ("KRA PIN A012345678Z", "[ID]"),
        ("SSN 123-45-6789", "[ID]"),
    ],
)
def test_redact_text_masks_pii(raw, expected_token):
    redacted = redact_text(raw)
    assert expected_token in redacted
    # Original sensitive value is gone
    assert redacted != raw


@pytest.mark.parametrize(
    "safe",
    [
        "Deposit is KES 50,000 paid via M-Pesa paybill 522100.",
        "Paybill 400200, application fee KES 2,000, late fee KES 500/day.",
        "Viewings Monday to Saturday 9am to 5pm on 2026-12-31.",
        "ruaka-rentals/tenancy-policy.md#5",
        "llama3.2:3b",
        "441b21ab55aa4f0fb7d19576d0910d2c",
    ],
)
def test_redact_text_keeps_non_pii_intact(safe):
    assert redact_text(safe) == safe


def test_email_with_phone_digits_becomes_email_not_phone():
    assert redact_text("user254712345678@example.com") == "[EMAIL]"


def test_redact_value_masks_nested_structures_and_sensitive_keys():
    payload = {
        "tenant_id": "ruaka-rentals",
        "tokens_in": 268,
        "national_id": 29481726,
        "phone": "0712345678",
        "nested": ["Contact john@example.com on +254 700 111 222"],
    }
    red = redact_value(payload)
    assert red["tenant_id"] == "ruaka-rentals"
    assert red["tokens_in"] == 268
    assert red["national_id"] == "[ID]"
    assert red["phone"] == "[PHONE]"
    assert red["nested"] == ["Contact [EMAIL] on [PHONE]"]


def test_tracer_redacts_before_writing_jsonl_and_exporting_otel(tmp_path, monkeypatch):
    trace_path = tmp_path / "traces.jsonl"
    monkeypatch.setenv("TRACE_FILE", str(trace_path))
    otel.reset()
    memory = InMemorySpanExporter()
    otel.configure(memory, batch=False)

    @traced
    def greet(question: str) -> str:
        set_attribute("tenant_id", "ruaka-rentals")
        set_attribute("contact_note", "ID: 29481726, email bob@example.com")
        return "Reply to bob@example.com or 0712 345 678"

    # Caller still gets the real, unredacted return value
    result = greet("My email is alice@example.com and phone +254 712 345 678")
    assert "bob@example.com" in result
    assert "0712 345 678" in result

    # JSONL file has zero raw PII
    raw_jsonl = trace_path.read_text("utf-8")
    for secret in ("alice@example.com", "bob@example.com", "712 345 678", "29481726"):
        assert secret not in raw_jsonl
    row = json.loads(raw_jsonl.splitlines()[0])
    assert "[EMAIL]" in row["inputs"]["question"]
    assert "[PHONE]" in row["inputs"]["question"]
    assert row["output"] == "Reply to [EMAIL] or [PHONE]"
    assert row["attributes"]["contact_note"] == "ID: [ID], email [EMAIL]"
    assert row["attributes"]["tenant_id"] == "ruaka-rentals"

    # OpenTelemetry / Langfuse span also has zero raw PII
    [otel_span] = memory.get_finished_spans()
    serialized = json.dumps(dict(otel_span.attributes))
    for secret in ("alice@example.com", "bob@example.com", "712 345 678", "29481726"):
        assert secret not in serialized


def test_tracer_redacts_pii_inside_error_messages(tmp_path, monkeypatch):
    trace_path = tmp_path / "traces.jsonl"
    monkeypatch.setenv("TRACE_FILE", str(trace_path))
    otel.disable()

    with pytest.raises(ValueError), span("lookup"):
        raise ValueError("Lookup failed for alice@example.com (ID 29481726)")

    row = json.loads(trace_path.read_text("utf-8").splitlines()[0])
    assert "alice@example.com" not in row["error"]
    assert "29481726" not in row["error"]
    assert "[EMAIL]" in row["error"] and "[ID]" in row["error"]


def test_redaction_can_be_disabled_via_env(tmp_path, monkeypatch):
    trace_path = tmp_path / "traces.jsonl"
    monkeypatch.setenv("TRACE_FILE", str(trace_path))
    monkeypatch.setenv("PII_REDACTION", "off")
    otel.disable()

    with span("answer", question="Email alice@example.com"):
        pass

    row = json.loads(trace_path.read_text("utf-8").splitlines()[0])
    assert row["inputs"]["question"] == "Email alice@example.com"
