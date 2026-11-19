"""Shared-secret protection for the data-ingestion endpoints.

This is *not* user authentication. It guards the two endpoints a sensor
gateway or provisioning script calls -- registering a machine and submitting
a reading -- so that nobody who can reach the API can inject readings and
trigger alerts. The dashboard's own actions (acknowledging alerts, logging
maintenance) stay open: a key shipped to the browser in a NEXT_PUBLIC_*
variable would be readable by anyone who opens the page, so protecting them
that way would only look secure. Put the dashboard behind your SSO/reverse
proxy for real user access control.

Disabled when `API_KEY` is unset, so local development and the test suite
need no setup.
"""

from __future__ import annotations

import secrets

from fastapi import Header, HTTPException

from app.config import get_settings


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    expected = get_settings().api_key
    if not expected:
        return
    if x_api_key is None or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=401,
            detail="missing or invalid X-API-Key header",
            headers={"WWW-Authenticate": "ApiKey"},
        )
