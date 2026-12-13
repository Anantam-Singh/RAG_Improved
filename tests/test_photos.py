"""Photos: safe decoding, metadata removal, indexing through a (mocked) vision model, isolation and photo-aware answers."""
import io
from unittest.mock import patch

import pytest
from PIL import Image

from api import v1
from precisionrag import images as img
from tests.test_workspaces import HIT, client, new_ws, wait  # noqa: F401  (env fixture is autouse there)
from tests.test_workspaces import env  # noqa: F401


def photo(size=(1200, 800), fmt="JPEG", exif_date="2026:03:14 09:30:00", orientation=None) -> bytes:
    im = Image.new("RGB", size, (200, 30, 30))
    exif = Image.Exif()
    if exif_date:
        exif[306] = exif_date
    exif[0x8825] = {1: "N", 2: (51.0, 30.0, 0.0)}          # a GPS block, which must not survive
    if orientation:
        exif[274] = orientation
    b = io.BytesIO()
    im.save(b, fmt, exif=exif) if fmt in ("JPEG", "PNG", "WEBP") else im.save(b, fmt)
    return b.getvalue()


def test_prepare_resizes_rotates_and_strips_metadata():
    p = img.prepare(photo(size=(4000, 1000), orientation=6))         # 6 = rotate 90° when shown
    small = Image.open(io.BytesIO(p["model"]))
    assert max(small.size) == img.MODEL_SIDE and small.size[1] > small.size[0]   # rotated upright
    assert p["taken"] == "2026-03-14" and (p["width"], p["height"]) == (1000, 4000)
    for blob in (p["model"], p["store"]):
        assert not Image.open(io.BytesIO(blob)).getexif()                       # no GPS, no camera data


def test_transparent_png_becomes_a_white_backed_jpeg():
    im = Image.new("RGBA", (50, 50), (0, 0, 0, 0))
    b = io.BytesIO(); im.save(b, "PNG")
    out = Image.open(io.BytesIO(img.prepare(b.getvalue())["store"]))
    assert out.mode == "RGB" and out.getpixel((10, 10)) == (255, 255, 255)


def test_files_that_are_not_images_are_refused():
    with pytest.raises(img.ImageError):
        img.prepare(b"%PDF-1.7 definitely not a jpeg")


def test_store_rejects_path_tricks(tmp_path):
    st = img.ImageStore(tmp_path)
    with pytest.raises(ValueError):
        st.save("../ws", "x", b"1")
    assert st.get("ws_1", "../../etc/passwd") is None


DESC = "Summary: a damaged parcel.\nDetails: a crushed brown box.\nText in the image: FRAGILE, order 88123"


def test_photo_upload_is_described_indexed_and_served_only_to_its_workspace():
    ws, h = new_ws()
    with patch("precisionrag.images.describe", return_value=DESC) as d:
        r = client.post("/v1/documents", headers=h, files=[("files", ("Parcel damage.jpg", photo(), "image/jpeg"))])
        done = wait(r.json()["jobs"][0]["id"], h)
    assert done["status"] == "done" and done["kind"] == "photo" and d.called
    res = done["result"]
    assert res["photo"] and res["doc_id"] == "parcel-damage" and res["workspace"] == ws["id"]
    assert "Taken on 2026-03-14" in res["text"] and "order 88123" in res["text"]
    got = client.get("/v1/documents/parcel-damage/image", headers=h)
    assert got.status_code == 200 and got.headers["content-type"] == "image/jpeg"
    _, h2 = new_ws("Someone Else")
    assert client.get("/v1/documents/parcel-damage/image", headers=h2).status_code == 404
    assert client.get("/v1/documents/parcel-damage/image").status_code == 401


def test_photos_can_stay_local(monkeypatch):
    monkeypatch.setenv("IMAGE_DESCRIPTIONS", "off")
    _, h = new_ws()
    with patch("precisionrag.images.describe") as d:
        r = client.post("/v1/documents", headers=h, files=[("files", ("whiteboard.png", photo(fmt="PNG"), "image/png"))])
        done = wait(r.json()["jobs"][0]["id"], h)
    assert done["status"] == "done" and not d.called and done["result"]["text"].startswith("Photo: whiteboard.")


def test_a_broken_photo_fails_its_job_without_storing_anything():
    ws, h = new_ws()
    r = client.post("/v1/documents", headers=h, files=[("files", ("bad.jpg", b"nope", "image/jpeg"))])
    assert wait(r.json()["jobs"][0]["id"], h)["status"] == "error"
    assert v1.STATE["images"].get(ws["id"], "bad") is None


def test_deleting_removes_the_photo_file():
    ws, h = new_ws()
    v1.STATE["images"].save(ws["id"], "receipt", photo())
    v1.STATE["docs"].delete.return_value = {"status": "deleted"}
    client.delete("/v1/documents/receipt", headers=h)
    assert v1.STATE["images"].get(ws["id"], "receipt") is None
    v1.STATE["images"].save(ws["id"], "other", photo())
    client.delete("/v1/workspace", headers=h)
    assert v1.STATE["images"].get(ws["id"], "other") is None


PHOTO_HIT = {**HIT, "doc_id": "ws_x/parcel-damage", "title": "Parcel damage", "source": "photo", "text": DESC}


def test_answers_look_at_photo_sources():
    ws, h = new_ws()
    v1.STATE["images"].save(ws["id"], "parcel-damage", photo())
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [PHOTO_HIT], "params": {"answerable": True}, "timings_ms": {"total": 30}}
    with patch("precisionrag.llm.complete", return_value={"text": "The box is crushed [1]."}) as a:
        r = client.post("/v1/ask", headers=h, json={"question": "what state was the parcel in?", "follow_ups": False}).json()
    assert r["answer"] == "The box is crushed [1]." and r["sources"][0]["photo"] and a.call_args.kwargs["kind"] == "vision"
    labels = [p["text"] for p in a.call_args.args[0][-1]["content"] if p["type"] == "text"]
    assert "Photo for passage [1]:" in labels                  # photo of passage [1] was attached


def test_asking_with_your_own_photo():
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": False}, "timings_ms": {"total": 30}}
    attached = img.data_url(photo())
    with patch("precisionrag.images.brief", return_value="a cracked phone screen") as b, \
         patch("precisionrag.llm.complete", return_value={"text": "Your photo shows a cracked screen."}) as a:
        r = client.post("/v1/ask", headers=h, json={"question": "is this covered?", "image": attached}).json()
    queries = [c.args[0] for c in v1.STATE["retriever"].search.call_args_list]
    assert b.called and any("cracked phone screen" in q for q in queries) and "is this covered?" in queries
    assert r["with_photo"] and r["found"] is False and r["answer"].startswith("Your photo")
    content = a.call_args.args[0][-1]["content"]
    assert content[0]["text"] == "The user's photo:" and "[1] " in content[-1]["text"] and "[2]" not in content[-1]["text"]
    bad = client.post("/v1/ask", headers=h, json={"question": "x", "image": "data:image/jpeg;base64,!!!"})
    assert bad.status_code == 400


def test_a_photo_question_that_uses_a_passage_counts_as_found():
    _, h = new_ws()
    v1.STATE["retriever"].search.return_value.to_dict.return_value = {
        "hits": [HIT], "params": {"answerable": False}, "timings_ms": {"total": 30}}
    with patch("precisionrag.images.brief", return_value="a hotel bill"), \
         patch("precisionrag.llm.complete", return_value={"text": "Up to 180 euros a night [1]."}):
        r = client.post("/v1/ask", headers=h, json={"question": "is this bill within policy?", "image": img.data_url(photo())}).json()
    assert r["found"] is True and r["sources"][0]["title"] == "Travel Policy"
