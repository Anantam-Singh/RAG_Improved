"""Import a public web page (or PDF / text file) by URL, safely.

The server fetches the page for the user, so it must not become a way into the private network (SSRF). Every hop,
including redirects, is checked: http(s) only, standard ports, and every address the host name resolves to must be
public (no loopback, private, link-local, multicast or reserved ranges). Size and time are capped.
"""
from __future__ import annotations

import ipaddress
import os
import re
import socket
from html import unescape
from urllib.parse import urljoin, urlsplit

import httpx

MAX_BYTES = 8 * 2**20
TIMEOUT = 15.0
MAX_REDIRECTS = 4
TYPES = {"text/html": ".html", "application/xhtml+xml": ".html", "text/plain": ".txt", "text/markdown": ".md",
         "application/pdf": ".pdf"}


class FetchError(ValueError):
    pass


def _public(host: str) -> None:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        raise FetchError(f"cannot resolve {host}")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global or ip.is_multicast:
            raise FetchError(f"{host} points to a private or reserved address; only public pages can be imported")


def check_url(url: str) -> str:
    url = (url or "").strip()
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise FetchError("enter a full web address starting with http:// or https://")
    if parts.username or parts.password:
        raise FetchError("addresses with a user name or password are not allowed")
    if parts.port not in (None, 80, 443):
        raise FetchError("only standard web ports (80, 443) are allowed")
    _public(parts.hostname)
    return url


def fetch(url: str) -> tuple[str, bytes, str]:
    """Returns (final_url, body, extension for extract_text). Raises FetchError with a message for the user."""
    url = check_url(url)
    # Some sites (e.g. Wikipedia) want automated clients to name a contact: set IMPORT_USER_AGENT to do that.
    headers = {"User-Agent": os.getenv("IMPORT_USER_AGENT") or "PrecisionRAG-importer/1.0",
               "Accept": "text/html,text/plain,application/pdf;q=0.9,*/*;q=0.1"}
    with httpx.Client(timeout=TIMEOUT, follow_redirects=False, headers=headers) as client:
        for _ in range(MAX_REDIRECTS + 1):
            with client.stream("GET", url) as r:
                if r.is_redirect:
                    url = check_url(urljoin(url, r.headers.get("location", "")))
                    continue
                if r.status_code in (401, 403, 429):
                    raise FetchError(f"the site refused automated access (HTTP {r.status_code}). Save the page as a PDF "
                                     "or HTML file and upload it instead.")
                if r.status_code >= 400:
                    raise FetchError(f"the page returned HTTP {r.status_code}")
                ctype = r.headers.get("content-type", "").split(";")[0].strip().lower()
                ext = TYPES.get(ctype)
                if not ext:
                    raise FetchError(f"unsupported content type {ctype or 'unknown'} (web pages, text and PDF only)")
                body = b""
                for chunk in r.iter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise FetchError(f"the page is larger than {MAX_BYTES // 2**20} MB")
                return url, body, ext
    raise FetchError("too many redirects")


def page_title(html: bytes, fallback: str) -> str:
    m = re.search(rb"<title[^>]*>(.*?)</title>", html[:200_000], re.I | re.S)
    if m:
        t = re.sub(r"\s+", " ", unescape(m.group(1).decode("utf-8", "replace"))).strip()
        if t:
            return t[:200]
    return fallback
