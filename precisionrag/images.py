"""Photos and other images in a workspace.

An uploaded image is
  1. opened safely (size limits, EXIF rotation applied), re-encoded as JPEG without its metadata (no GPS, no camera
     serial), and stored on disk next to the workspace registry;
  2. described by a vision language model: what it shows, every piece of readable text, numbers, dates. That
     description is indexed like any other document, so the photo is found by hybrid search and the re-ranker;
  3. shown to the model again at question time when it is one of the passages an answer is built from, so a question
     about a detail the description missed can still be answered.

The vision model is Groq's (config: groq.vision_model). Setting IMAGE_DESCRIPTIONS=off keeps photos local: they are
then indexed by their title and the date they were taken only.
"""
from __future__ import annotations

import base64
import io
import os
import re
import shutil
from pathlib import Path

from .config import get_settings

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
MAX_PIXELS = 60_000_000            # refuse decompression bombs
MODEL_SIDE = 1568                  # longest side sent to the vision model
STORE_SIDE = 2048                  # longest side kept on disk
_SAFE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")

DESCRIBE = (
    "You are indexing a photo or image for a company's search engine. Describe it so that someone searching for it "
    "later can find it, and so that questions about it can be answered from your description alone.\n"
    "Write plain text with these sections:\n"
    "Summary: one sentence saying what the image is (e.g. a receipt, a whiteboard, a damaged parcel, a floor plan).\n"
    "Details: what is visible: objects, products, places, colours, condition, quantities, layout. For charts and "
    "tables give the values. For people describe only what they are doing, never guess who they are.\n"
    "Text in the image: every piece of readable text, copied exactly, line by line (write 'none' if there is none).\n"
    "Do not guess beyond what is visible.")

ANSWER = (
    "You answer questions using ONLY the numbered passages and the images provided. Some passages describe a photo; "
    "the photo itself is attached with the same number. Cite what you use like [1] or [2]. If the user attached their "
    "own photo, it is labelled 'the user's photo': you may describe what it shows, but company facts must come from "
    "the numbered passages. If the passages and images do not contain the answer, say exactly: \"The retrieved "
    "passages do not contain the answer.\" If they cover the subject but not the exact question, start with the tag "
    "[partial], give what they say and state what they do not specify. Never state what they do not say. Answer in at "
    "most 4 sentences, in the language the question is written in.")


class ImageError(ValueError):
    pass


def _heif() -> None:
    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:          # HEIC photos are then refused with a clear message
        pass


def is_image(filename: str) -> bool:
    return Path(filename).suffix.lower() in IMAGE_EXT


def prepare(data: bytes) -> dict:
    """Bytes of any supported image -> {"model": jpeg for the vision model, "store": jpeg to keep, "width", "height",
    "taken": "YYYY-MM-DD" or None}. Metadata is dropped from both copies."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    _heif()
    Image.MAX_IMAGE_PIXELS = MAX_PIXELS
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as e:
        raise ImageError("the file is not an image this server can read (JPEG, PNG, WebP, HEIC, BMP or TIFF)") from e
    taken = None
    try:
        exif = im.getexif()
        raw = exif.get_ifd(0x8769).get(36867) or exif.get(306)            # DateTimeOriginal, else DateTime
        if raw and re.match(r"\d{4}:\d\d:\d\d", str(raw)):
            taken = str(raw)[:10].replace(":", "-")
    except Exception:
        pass
    im = ImageOps.exif_transpose(im)
    if im.mode not in ("RGB", "L"):
        bg = Image.new("RGB", im.size, "white")
        rgba = im.convert("RGBA")
        bg.paste(rgba, mask=rgba.split()[-1])
        im = bg
    im = im.convert("RGB")
    w, h = im.size

    def jpeg(side: int, q: int) -> bytes:
        c = im.copy()
        c.thumbnail((side, side))
        b = io.BytesIO()
        c.save(b, "JPEG", quality=q, optimize=True)
        return b.getvalue()
    return {"model": jpeg(MODEL_SIDE, 85), "store": jpeg(STORE_SIDE, 86), "width": w, "height": h, "taken": taken}


def shrink(jpeg: bytes, side: int = 1024) -> bytes:
    """A smaller copy of a stored JPEG, to keep several photos inside one model request."""
    from PIL import Image
    im = Image.open(io.BytesIO(jpeg))
    if max(im.size) <= side:
        return jpeg
    im.thumbnail((side, side))
    b = io.BytesIO()
    im.convert("RGB").save(b, "JPEG", quality=82)
    return b.getvalue()


def from_data_url(value: str) -> bytes:
    """"data:image/...;base64,XXXX" (or bare base64) -> bytes."""
    payload = value.split(",", 1)[1] if value.startswith("data:") else value
    try:
        return base64.b64decode(payload, validate=True)
    except ValueError as e:
        raise ImageError("the attached photo is not valid base64") from e


def data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def descriptions_enabled() -> bool:
    return os.getenv("IMAGE_DESCRIPTIONS", "on").lower() not in ("off", "0", "false", "no")


def _vision(messages: list[dict], max_tokens: int) -> dict:
    """One call to the vision model (see llm.py: key rotation, reasoning removed)."""
    from .llm import complete
    return complete(messages, max_tokens=max_tokens, kind="vision")


def answer_messages(question: str, passages: list[str], images: dict[int, bytes], user_photo: bytes | None,
                    history: list[dict] | None = None) -> list[dict]:
    from .answer import _history_messages
    content: list[dict] = []
    if user_photo:
        content += [{"type": "text", "text": "The user's photo:"},
                    {"type": "image_url", "image_url": {"url": data_url(user_photo)}}]
    for n, jpeg in sorted(images.items())[:4]:
        content += [{"type": "text", "text": f"Photo for passage [{n}]:"},
                    {"type": "image_url", "image_url": {"url": data_url(jpeg)}}]
    ctx = "\n\n".join(f"[{i}] {p}" for i, p in enumerate(passages, 1)) or "(no passages)"
    content.append({"type": "text", "text": f"Passages:\n{ctx}\n\nQuestion: {question}"})
    return [{"role": "system", "content": ANSWER}, *_history_messages(history), {"role": "user", "content": content}]


def describe(jpeg: bytes, title: str) -> str:
    """Searchable text for one image. Raises ImageError if the vision model cannot be reached."""
    r = _vision([{"role": "user", "content": [{"type": "text", "text": f"{DESCRIBE}\nFile name: {title}"},
                                              {"type": "image_url", "image_url": {"url": data_url(jpeg)}}]}], 900)
    if not r.get("text"):
        raise ImageError(f"the image could not be described ({r.get('error', 'empty reply')})")
    return r["text"]


TRANSCRIBE = ("This is one page of a scanned document. Transcribe all of its text exactly, in reading order. Write "
              "tables as one row per line with ' | ' between cells. Do not add comments, summaries or descriptions. "
              "If the page has no text, reply with nothing.")
MAX_SCAN_PAGES = 40


def scanned_pdf_text(data: bytes, max_pages: int = MAX_SCAN_PAGES) -> str:
    """Text of a scanned PDF (pages that are pictures), read page by page by the vision model. Raises ImageError
    when there is nothing to read or the model is unavailable."""
    from pypdf import PdfReader
    reader, pages = PdfReader(io.BytesIO(data)), []
    if len(reader.pages) > max_pages:
        raise ImageError(f"this scanned PDF has {len(reader.pages)} pages; at most {max_pages} can be read. "
                         "Split it into smaller files.")
    for n, page in enumerate(reader.pages, 1):
        try:
            imgs = sorted(page.images, key=lambda i: len(i.data), reverse=True)
        except Exception:
            imgs = []
        if not imgs:
            continue
        r = _vision([{"role": "user", "content": [{"type": "text", "text": TRANSCRIBE},
                      {"type": "image_url", "image_url": {"url": data_url(prepare(imgs[0].data)["model"])}}]}], 1500)
        if r.get("text") is None:
            raise ImageError(f"page {n} could not be read ({r.get('error', 'no reply')})")
        if r["text"].strip():
            pages.append(f"Page {n}:\n{r['text'].strip()}")
    if not pages:
        raise ImageError("no text was found in this PDF, and its pages have no readable pictures")
    return "\n\n".join(pages)


def index_text(title: str, description: str | None, taken: str | None, width: int, height: int) -> str:
    head = f"Photo: {title}." + (f" Taken on {taken}." if taken else "") + f" Size {width} x {height} pixels."
    return head + ("\n\n" + description if description else "")


def answer_with_images(question: str, passages: list[str], images: dict[int, bytes], user_photo: bytes | None,
                       history: list[dict] | None = None) -> dict:
    """Grounded answer where passage n may come with its photo, and the user may have attached one of their own."""
    r = _vision(answer_messages(question, passages, images, user_photo, history), 700)
    return {"answer": r.get("text"), "error": r.get("error"), "model": r.get("model")}


def brief(jpeg: bytes) -> str:
    """A short description of a photo attached to a question, used as extra search words."""
    r = _vision([{"role": "user", "content": [
        {"type": "text", "text": "In one or two sentences, say what this photo shows and copy any short text in it. "
                                 "Plain text only."},
        {"type": "image_url", "image_url": {"url": data_url(jpeg)}}]}], 160)
    return r.get("text") or ""


class ImageStore:
    """Image files on disk: <root>/<workspace>/<document>.jpg."""

    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.getenv("FILES_DIR") or get_settings()["paths"].get("files", "data/files"))

    def _path(self, wid: str, slug: str) -> Path:
        if not (_SAFE.match(wid) and _SAFE.match(slug)):
            raise ValueError("bad id")
        return self.root / wid / f"{slug}.jpg"

    def save(self, wid: str, slug: str, jpeg: bytes) -> None:
        p = self._path(wid, slug)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_bytes(jpeg)
        tmp.replace(p)

    def get(self, wid: str, slug: str) -> bytes | None:
        try:
            p = self._path(wid, slug)
        except ValueError:
            return None
        return p.read_bytes() if p.is_file() else None

    def path(self, wid: str, slug: str) -> Path | None:
        try:
            p = self._path(wid, slug)
        except ValueError:
            return None
        return p if p.is_file() else None

    def delete(self, wid: str, slug: str) -> None:
        p = self.path(wid, slug)
        if p:
            p.unlink(missing_ok=True)

    def delete_all(self, wid: str) -> None:
        if _SAFE.match(wid):
            shutil.rmtree(self.root / wid, ignore_errors=True)
