"""Outgoing email (password resets). Off unless SMTP_HOST is set.

    SMTP_HOST=smtp.example.com   SMTP_PORT=587 (STARTTLS; 465 = TLS from the start)
    SMTP_USER=...                SMTP_PASSWORD=...
    SMTP_FROM="PrecisionRAG <no-reply@example.com>"
    PUBLIC_URL=https://rag.example.com     the address people open, used in links
"""
from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage


def enabled() -> bool:
    return bool(os.getenv("SMTP_HOST") and os.getenv("SMTP_FROM"))


def public_url(fallback: str = "") -> str:
    return (os.getenv("PUBLIC_URL") or fallback).rstrip("/")


def send(to: str, subject: str, body: str) -> None:
    msg = EmailMessage()
    msg["From"], msg["To"], msg["Subject"] = os.environ["SMTP_FROM"], to, subject
    msg.set_content(body)
    host, port = os.environ["SMTP_HOST"], int(os.getenv("SMTP_PORT", "587"))
    user, pw = os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
    ctx = ssl.create_default_context()
    if port == 465:
        server = smtplib.SMTP_SSL(host, port, context=ctx, timeout=20)
    else:
        server = smtplib.SMTP(host, port, timeout=20)
        server.starttls(context=ctx)
    with server:
        if user:
            server.login(user, pw or "")
        server.send_message(msg)
