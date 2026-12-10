"""Security regression tests covering headers, XSS, CSV injection, uploads, and LLM guards."""

import os
import sys
import tempfile

import pandas as pd
import shiny.ui as ui
from starlette.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.app import (
    _ALLOWED_DATA_EXTS,
    _is_server_api_key_allowed,
    _safe_float,
    _safe_int,
    _sanitize_csv_df,
    _sanitize_markdown_html,
    _validate_choice,
    _validate_uploaded_files,
    app,
)
from app.llm_service import ReportGenerator


def test_security_headers_and_hsts():
    assert app.sanitize_errors is True
    client = TestClient(app.starlette_app)

    res = client.get("/")
    assert res.status_code == 200
    expected_headers = {
        "x-content-type-options": "nosniff",
        "x-frame-options": "DENY",
        "referrer-policy": "strict-origin-when-cross-origin",
        "permissions-policy": "camera=(), microphone=(), geolocation=()",
        "cross-origin-opener-policy": "same-origin",
    }
    for name, expected_val in expected_headers.items():
        assert res.headers.get(name) == expected_val
    assert "content-security-policy" in res.headers
    assert "frame-ancestors 'none'" in res.headers["content-security-policy"]
    assert "strict-transport-security" not in res.headers

    res_tls = client.get("/", headers={"X-Forwarded-Proto": "https"})
    assert "strict-transport-security" in res_tls.headers


def test_markdown_xss_sanitization_preserves_blockquotes():
    payload = (
        "<script>alert(1)</script>\n"
        "> safe quote\n"
        "[bad](javascript:alert(1))\n"
        "[bad2](DATA:text/html;base64,PHNjcmlwdD4=)\n"
        "<img src=x onerror=alert(1)>\n"
        "**bold**"
    )
    sanitized = _sanitize_markdown_html(payload)
    assert "<script>" not in sanitized
    assert "<img" not in sanitized
    assert "javascript:" not in sanitized.lower()
    assert "data:text/html" not in sanitized.lower()
    assert "> safe quote" in sanitized

    rendered_html = str(ui.markdown(sanitized))
    assert "<script" not in rendered_html.lower()
    assert "<img" not in rendered_html.lower()
    assert "&lt;script&gt;" in rendered_html
    assert "&lt;img" in rendered_html
    assert "<blockquote>" in rendered_html
    assert "javascript:" not in rendered_html.lower()
    assert "<strong>bold</strong>" in rendered_html


def test_csv_formula_injection_sanitization():
    df = pd.DataFrame(
        {
            "Sample Name": ["=CMD|calc", "+1+1", "-2.5", "-CMD|calc", "@SUM(A1)", "\t=1", "PC 16:0"],
            "Val": [1.0, 2.0, -3.5, 4.0, 5.0, 6.0, 7.0],
        },
        index=pd.Index(["=evil_idx", "normal_idx", "+idx", "-1.2", "@idx", "a", "b"]),
    )
    df.columns = ["=Col", "Val"]
    sanitized = _sanitize_csv_df(df, include_index=True)

    assert list(sanitized.columns) == ["'=Col", "Val"]
    assert sanitized["'=Col"].tolist() == [
        "'=CMD|calc",
        "'+1+1",
        "-2.5",
        "'-CMD|calc",
        "'@SUM(A1)",
        "'\t=1",
        "PC 16:0",
    ]
    assert list(sanitized.index) == [
        "'=evil_idx",
        "normal_idx",
        "'+idx",
        "-1.2",
        "'@idx",
        "a",
        "b",
    ]


def test_upload_validation():
    ok_bad_ext, msg_ext = _validate_uploaded_files(
        [{"name": "malware.exe", "datapath": __file__}],
        _ALLOWED_DATA_EXTS,
    )
    assert not ok_bad_ext
    assert "Unsupported file type" in msg_ext

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tf_empty:
        empty_path = tf_empty.name
    try:
        ok_empty, msg_empty = _validate_uploaded_files(
            [{"name": "empty.csv", "datapath": empty_path}],
            _ALLOWED_DATA_EXTS,
        )
        assert not ok_empty
        assert "empty" in msg_empty.lower()
    finally:
        os.unlink(empty_path)

    with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tf_good:
        tf_good.write(b"Sample Name,S1\nPC 16:0,100\n")
        good_path = tf_good.name
    try:
        ok_good, msg_good = _validate_uploaded_files(
            [{"name": "good.csv", "datapath": good_path}],
            _ALLOWED_DATA_EXTS,
        )
        assert ok_good and msg_good == ""
    finally:
        os.unlink(good_path)


def test_input_bounds_and_llm_guards(monkeypatch):
    assert _safe_int(None, 5, 0, 10) == 5
    assert _safe_int("999", 5, 0, 10) == 10
    assert _safe_int("-5", 5, 0, 10) == 0
    assert _safe_float("nan", 0.05, 1e-6, 1.0) == 0.05
    assert _validate_choice("bogus", {"mean", "median"}, "mean") == "mean"

    monkeypatch.delenv("ALLOW_SERVER_API_KEY", raising=False)
    assert _is_server_api_key_allowed() is False
    monkeypatch.setenv("ALLOW_SERVER_API_KEY", "true")
    assert _is_server_api_key_allowed() is True

    assert "Untrusted Input Safety" in ReportGenerator.SYSTEM_PROMPT
    rg = ReportGenerator(api_key="  sk-test  ")
    assert rg.api_key == "sk-test"

    # Verify UI dropdown allowlists match actual backend option keys
    from app.app import _ALLOWED_AGG_METHODS, _ALLOWED_AI_AUDIENCES, _ALLOWED_STAT_CORRECTIONS
    assert _ALLOWED_AGG_METHODS == {"mean", "median", "sum"}
    assert _ALLOWED_STAT_CORRECTIONS == {"holm_sidak", "bonferroni", "bh"}
    assert _ALLOWED_AI_AUDIENCES == set(ReportGenerator.AUDIENCE_PROMPTS.keys())
