"""People and teams: sign-up, sign-in, roles, invitations, and that nobody gets more than their role allows."""
from api import v1
from api.security import login_limit
from precisionrag.accounts import Accounts, check_password, hash_password
from tests.test_workspaces import client, new_ws, wait  # noqa: F401
from tests.test_workspaces import env  # noqa: F401  (autouse fixture: temp registry, mocked search)


def signup(email="ada@northwind.example", name="Ada", ws="Northwind Travel", **extra):
    login_limit.hits.clear()
    body = {"name": name, "email": email, "password": "correct horse 42", **({"workspace_name": ws} if ws else {}), **extra}
    r = client.post("/v1/auth/signup", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def as_user(session: dict, wid: str | None = None) -> dict:
    return {"Authorization": f"Bearer {session['token']}", "X-Workspace": wid or session["workspaces"][0]["id"]}


def test_passwords_are_salted_scrypt_hashes():
    a, b = hash_password("secret pass"), hash_password("secret pass")
    assert a != b and a.startswith("scrypt$") and check_password("secret pass", a) and not check_password("nope", a)


def test_signup_creates_an_admin_workspace_and_signs_in():
    s = signup()
    assert s["user"]["email"] == "ada@northwind.example" and s["workspaces"][0]["role"] == "admin"
    me = client.get("/v1/workspace", headers=as_user(s)).json()
    assert me["name"] == "Northwind Travel" and me["role"] == "admin" and "key_hint" in me
    raw = v1.STATE["registry"].path.read_bytes()
    assert s["token"].encode() not in raw and b"correct horse" not in raw      # only hashes are stored


def test_login_logout_and_wrong_passwords():
    signup()
    login_limit.hits.clear()
    bad = client.post("/v1/auth/login", json={"email": "ada@northwind.example", "password": "wrong"})
    assert bad.status_code == 401
    ok = client.post("/v1/auth/login", json={"email": "ADA@northwind.example", "password": "correct horse 42"}).json()
    assert client.get("/v1/me", headers={"Authorization": f"Bearer {ok['token']}"}).status_code == 200
    client.post("/v1/auth/logout", headers={"Authorization": f"Bearer {ok['token']}"})
    assert client.get("/v1/me", headers={"Authorization": f"Bearer {ok['token']}"}).status_code == 401


def test_duplicate_emails_and_weak_passwords_are_refused():
    signup()
    login_limit.hits.clear()
    dup = client.post("/v1/auth/signup", json={"name": "A", "email": "ada@northwind.example", "password": "another pass 1", "workspace_name": "X Co"})
    assert dup.status_code == 409
    weak = client.post("/v1/auth/signup", json={"name": "B", "email": "b@x.example", "password": "short", "workspace_name": "X Co"})
    assert weak.status_code == 400 and "8 characters" in weak.json()["detail"]


def test_login_attempts_are_rate_limited(monkeypatch):
    monkeypatch.setenv("LOGIN_RATE_PER_MIN", "3")
    login_limit.hits.clear()
    codes = [client.post("/v1/auth/login", json={"email": "x@y.example", "password": "p"}).status_code for _ in range(4)]
    assert codes == [401, 401, 401, 429]


def test_invitations_and_roles():
    admin = signup()
    wid = admin["workspaces"][0]["id"]
    link = client.post("/v1/workspace/invites", headers=as_user(admin), json={"role": "viewer"}).json()["token"]
    assert client.get(f"/v1/invites/{link}").json() == {**client.get(f"/v1/invites/{link}").json(), "workspace": "Northwind Travel", "role": "viewer"}
    bob = signup(email="bob@northwind.example", name="Bob", ws=None, invite=link)
    assert bob["workspaces"] == [{"id": wid, "name": "Northwind Travel", "role": "viewer"}]
    h = as_user(bob)
    # a viewer can read and ask, but not change anything
    assert client.get("/v1/documents", headers=h).status_code == 200
    assert client.post("/v1/documents/text", headers=h, json={"title": "x", "text": "y"}).status_code == 403
    assert client.delete("/v1/workspace", headers=h).status_code == 403
    assert "key_hint" not in client.get("/v1/workspace", headers=h).json()
    # promoted to editor, Bob can add documents
    client.patch(f"/v1/workspace/members/{bob['user']['id']}", headers=as_user(admin), json={"role": "editor"})
    job = client.post("/v1/documents/text", headers=h, json={"title": "Note", "text": "hello"}).json()["jobs"][0]
    assert wait(job["id"], h)["status"] == "done"
    # the last admin can't step down or leave
    r = client.patch(f"/v1/workspace/members/{admin['user']['id']}", headers=as_user(admin), json={"role": "viewer"})
    assert r.status_code == 400 and "at least one admin" in r.json()["detail"]
    # withdrawn links stop working
    inv_id = client.get("/v1/workspace/invites", headers=as_user(admin)).json()["invites"][0]["id"]
    client.delete(f"/v1/workspace/invites/{inv_id}", headers=as_user(admin))
    assert client.get(f"/v1/invites/{link}").status_code == 404


def test_members_never_reach_workspaces_they_are_not_in():
    a, b = signup(), signup(email="eve@other.example", name="Eve", ws="Other Co")
    assert client.get("/v1/documents", headers=as_user(b, a["workspaces"][0]["id"])).status_code == 404
    assert client.get("/v1/documents", headers={"Authorization": "Bearer sess_forged"}).status_code == 401


def test_signed_in_people_can_create_more_workspaces():
    s = signup()
    r = client.post("/v1/workspaces", headers={"Authorization": f"Bearer {s['token']}"}, json={"name": "Second Team"})
    assert r.status_code == 201 and "api_key" not in r.json() and r.json()["workspace"]["role"] == "admin"
    assert len(client.get("/v1/me", headers={"Authorization": f"Bearer {s['token']}"}).json()["workspaces"]) == 2


def test_a_key_only_workspace_can_be_claimed_by_signing_up():
    ws, key_headers = new_ws("Made With A Key")
    s = signup(email="owner@keyco.example", ws=None, workspace_key=key_headers["X-API-Key"])
    assert s["workspaces"] == [{"id": ws["id"], "name": "Made With A Key", "role": "admin"}]


def test_changing_the_password_signs_out_other_devices():
    s = signup()
    login_limit.hits.clear()
    other = client.post("/v1/auth/login", json={"email": "ada@northwind.example", "password": "correct horse 42"}).json()
    h = {"Authorization": f"Bearer {s['token']}"}
    assert client.patch("/v1/me", headers=h, json={"password": "new password 99", "current_password": "wrong"}).status_code == 400
    assert client.patch("/v1/me", headers=h, json={"password": "new password 99", "current_password": "correct horse 42"}).status_code == 200
    assert client.get("/v1/me", headers=h).status_code == 200
    assert client.get("/v1/me", headers={"Authorization": f"Bearer {other['token']}"}).status_code == 401


def test_deleting_a_workspace_removes_its_members(tmp_path):
    s = signup()
    client.delete("/v1/workspace", headers=as_user(s))
    assert client.get("/v1/me", headers={"Authorization": f"Bearer {s['token']}"}).json()["workspaces"] == []
    assert Accounts(v1.STATE["registry"].path).members(s["workspaces"][0]["id"]) == []


def test_password_reset_by_email(monkeypatch):
    from unittest.mock import patch
    from api.main import app  # noqa: F401
    sent = []
    assert client.post("/v1/auth/forgot", json={"email": "a@b.co"}).status_code == 503        # no SMTP set up
    monkeypatch.setenv("SMTP_HOST", "smtp.test"); monkeypatch.setenv("SMTP_FROM", "rag@test")
    monkeypatch.setenv("PUBLIC_URL", "https://rag.example.com/")
    r = client.post("/v1/auth/signup", json={"name": "Rita", "email": "rita@example.com", "password": "first password 1",
                                             "workspace_name": "Rita Co"})
    old = r.json()["token"]
    with patch("precisionrag.mail.send", side_effect=lambda to, subj, body: sent.append((to, body))):
        a = client.post("/v1/auth/forgot", json={"email": "RITA@example.com"})
        b = client.post("/v1/auth/forgot", json={"email": "nobody@example.com"})
    assert a.status_code == b.status_code == 202 and a.json() == b.json() and len(sent) == 1   # same reply either way
    to, body = sent[0]
    token = body.split("#/reset/")[1].split()[0]
    assert to == "rita@example.com" and "https://rag.example.com/ui/#/reset/rst_" in body
    assert client.post("/v1/auth/reset", json={"token": token, "password": "short"}).status_code == 400
    r = client.post("/v1/auth/reset", json={"token": token, "password": "second password 2"})
    assert r.status_code == 200 and r.json()["token"].startswith("sess_")
    assert client.get("/v1/me", headers={"Authorization": f"Bearer {old}"}).status_code == 401   # old devices out
    assert client.post("/v1/auth/reset", json={"token": token, "password": "third password 3"}).status_code == 400
    assert client.post("/v1/auth/login", json={"email": "rita@example.com", "password": "second password 2"}).status_code == 200
