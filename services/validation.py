import ipaddress
import os
from typing import Iterable
from urllib.parse import urlparse


class ValidationError(ValueError):
    """Raised when user input or environment configuration is invalid."""


def _is_disallowed_ip(host: str) -> bool:
    """Block loopback, private, link-local, multicast, and reserved IP literals."""
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def validate_url(raw_url: str) -> str:
    """Validate and normalize a single article URL (http/https public host)."""
    url = (raw_url or "").strip()
    if not url:
        raise ValidationError("URL cannot be empty.")

    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        raise ValidationError(
            f"Unsupported URL scheme in '{url}'. Only http:// and https:// are allowed."
        )

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValidationError(f"URL is missing a valid hostname: '{url}'.")

    if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
        raise ValidationError(f"Localhost URLs are not allowed: '{url}'.")

    if _is_disallowed_ip(host):
        raise ValidationError(f"Private or reserved IP addresses are not allowed: '{url}'.")

    return url


def validate_urls(raw_urls: Iterable[str], max_urls: int = 3) -> list[str]:
    """Filter empty entries, validate each URL, and deduplicate preserving order."""
    cleaned: list[str] = []
    seen: set[str] = set()

    for raw in raw_urls:
        if not raw or not raw.strip():
            continue
        url = validate_url(raw)
        if url not in seen:
            cleaned.append(url)
            seen.add(url)

    if not cleaned:
        raise ValidationError("Please enter at least one valid article URL.")

    if len(cleaned) > max_urls:
        raise ValidationError(f"Please provide at most {max_urls} article URLs.")

    return cleaned


def require_groq_api_key() -> str:
    """Return GROQ_API_KEY from the environment or raise ValidationError."""
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        raise ValidationError(
            "GROQ_API_KEY is not set. Add it to your .env file or environment variables."
        )
    return api_key
