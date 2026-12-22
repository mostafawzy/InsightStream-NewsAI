import pytest

from services.validation import (
    ValidationError,
    require_groq_api_key,
    validate_url,
    validate_urls,
)


def test_validate_url_accepts_public_http_and_https():
    assert validate_url("https://example.com/news/1") == "https://example.com/news/1"
    assert validate_url("  http://bbc.com/world  ") == "http://bbc.com/world"


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "ftp://example.com/file",
        "file:///etc/passwd",
        "http://localhost:8000/admin",
        "http://127.0.0.1/secret",
        "http://10.0.0.5/internal",
        "http://192.168.1.10/router",
        "http://169.254.169.254/latest/meta-data/",
        "https://",
    ],
)
def test_validate_url_rejects_invalid_or_private_urls(bad_url):
    with pytest.raises(ValidationError):
        validate_url(bad_url)


def test_validate_urls_deduplicates_and_skips_blanks():
    result = validate_urls(
        ["", "https://example.com/a", "  ", "https://example.com/a", "https://example.com/b"]
    )
    assert result == ["https://example.com/a", "https://example.com/b"]


def test_validate_urls_enforces_max_urls():
    with pytest.raises(ValidationError):
        validate_urls(
            [
                "https://example.com/1",
                "https://example.com/2",
                "https://example.com/3",
                "https://example.com/4",
            ],
            max_urls=3,
        )


def test_validate_urls_rejects_all_empty():
    with pytest.raises(ValidationError):
        validate_urls(["", "   "])


def test_require_groq_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(ValidationError):
        require_groq_api_key()

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_value")
    assert require_groq_api_key() == "gsk_test_value"
