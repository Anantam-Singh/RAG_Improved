"""Accounts for people: sign up, sign in, your profile, and the members and invitations of a workspace.

A sign-in returns a token; the web app sends it as `Authorization: Bearer <token>` together with `X-Workspace: <id>`.
"""
from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from pydantic import BaseModel, Field

from api import v1
from api.security import login_limit, require_signup_allowed
from precisionrag.accounts import ROLES, AccountError
from precisionrag.workspaces import clean_name

router = APIRouter(prefix="/v1", tags=["people"])


def acc():
    return v1.STATE["registry"].accounts


def me_session(authorization: str | None = Header(None)) -> dict:
    token = v1.bearer(authorization)
    user = acc().session_user(token) if token else None
    if user is None:
        raise HTTPException(401, "Please sign in.")
    return {"user": user, "token": token}


def _fail(e: AccountError, conflict: bool = False):
    raise HTTPException(409 if conflict else 400, str(e))


class Signup(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    email: str = Field(..., min_length=3, max_length=254)
    password: str = Field(..., min_length=1, max_length=200)
    workspace_name: str | None = Field(None, max_length=80, description="create a new workspace with this name")
    invite: str | None = Field(None, max_length=200, description="join the workspace of this invitation instead")
    workspace_key: str | None = Field(None, max_length=200, description="become admin of a workspace created earlier with an API key")


class Login(BaseModel):
    email: str = Field(..., max_length=254)
    password: str = Field(..., max_length=200)


class Profile(BaseModel):
    name: str | None = Field(None, max_length=80)
    password: str | None = Field(None, max_length=200)
    current_password: str | None = Field(None, max_length=200)


class Confirm(BaseModel):
    password: str = Field(..., max_length=200)


class NewInvite(BaseModel):
    role: str = Field("editor", pattern="^(viewer|editor|admin)$")
    days: int = Field(7, ge=1, le=30)


class RoleChange(BaseModel):
    role: str = Field(..., pattern="^(viewer|editor|admin)$")


def _signed_in(user: dict) -> dict:
    return {"token": acc().start_session(user["id"]), "user": user, "workspaces": acc().workspaces_of(user["id"])}


# ---------------------------------------------------------------------------------------------- sign up / in
@router.post("/auth/signup", status_code=201, dependencies=[Depends(login_limit)])
def signup(body: Signup, x_signup_token: str | None = Header(None)):
    """Creates your account and either a new workspace (`workspace_name`), or joins one (`invite`), or claims one
    made earlier with an API key (`workspace_key`)."""
    reg = v1.STATE["registry"]
    inv = acc().invite(body.invite) if body.invite else None
    if body.invite and inv is None:
        raise HTTPException(400, "This invitation link has expired or was withdrawn. Ask for a new one.")
    claim = reg.resolve(body.workspace_key) if body.workspace_key else None
    if body.workspace_key and claim is None:
        raise HTTPException(400, "That workspace key is not valid.")
    new_name = None
    if not inv and not claim:
        try:
            new_name = clean_name(body.workspace_name or "")
        except ValueError:
            raise HTTPException(400, "Give your workspace a name (2 to 80 characters), e.g. your company or team.")
        require_signup_allowed(x_signup_token)
    try:
        user = acc().create_user(body.email, body.password, body.name)
    except AccountError as e:
        _fail(e, conflict="already exists" in str(e))
    if inv:
        acc().accept_invite(body.invite, user["id"])
    if claim:
        acc().add_member(claim["id"], user["id"], "admin")
    if new_name:
        ws, _ = reg.create(new_name)
        acc().add_member(ws["id"], user["id"], "admin")
    return _signed_in(user)


@router.post("/auth/login", dependencies=[Depends(login_limit)])
def login(body: Login):
    user = acc().authenticate(body.email, body.password)
    if user is None:
        raise HTTPException(401, "The email or password is not correct.")
    return _signed_in(user)


class Forgot(BaseModel):
    email: str = Field(..., max_length=254)


class Reset(BaseModel):
    token: str = Field(..., max_length=200)
    password: str = Field(..., max_length=200)


@router.post("/auth/forgot", status_code=202, dependencies=[Depends(login_limit)])
def forgot(body: Forgot, request: Request, tasks: BackgroundTasks):
    """Emails a password-reset link valid for an hour. The reply is the same whether or not the address has an
    account, so it can't be used to find out who has one. Needs SMTP settings (see precisionrag/mail.py)."""
    from precisionrag import mail
    if not mail.enabled():
        raise HTTPException(503, "Password reset by email is not set up on this server. Ask its administrator.")
    r = acc().create_reset(body.email)
    if r:
        user, token = r
        link = f"{mail.public_url(str(request.base_url))}/ui/#/reset/{token}"
        # sent after the reply, so a known address doesn't answer more slowly than an unknown one
        tasks.add_task(_send_quietly, user["email"], "Reset your PrecisionRAG password",
                       f"Hello {user['name']},\n\nTo choose a new password, open this link within the next hour:\n\n"
                       f"{link}\n\nIf you did not ask for this, ignore this email: your password stays the same.\n")
    return {"status": "If an account exists for that address, an email with a reset link is on its way."}


def _send_quietly(to: str, subject: str, body: str) -> None:
    from precisionrag import mail
    try:
        mail.send(to, subject, body)
    except Exception as e:      # logged for the operator; the person simply asks again
        print(f"password reset email to {to.split('@')[-1]} failed: {type(e).__name__}")


@router.post("/auth/reset", dependencies=[Depends(login_limit)])
def reset(body: Reset):
    """Sets a new password with the emailed token, signs out every other device and signs this one in."""
    try:
        user = acc().reset_password(body.token, body.password)
    except AccountError as e:
        raise HTTPException(400, str(e))
    return _signed_in(user)


@router.post("/auth/logout")
def logout(s: dict = Depends(me_session)):
    acc().end_session(s["token"])
    return {"status": "signed out"}


# ---------------------------------------------------------------------------------------------- you
@router.get("/me")
def me(s: dict = Depends(me_session)):
    return {"user": s["user"], "workspaces": acc().workspaces_of(s["user"]["id"])}


@router.patch("/me")
def update_me(body: Profile, s: dict = Depends(me_session)):
    """Change your name, or your password (needs the current one; your other devices are signed out)."""
    try:
        return {"user": acc().update_user(s["user"]["id"], name=body.name, password=body.password,
                                          current_password=body.current_password, keep_session=s["token"])}
    except AccountError as e:
        _fail(e)


@router.delete("/me", dependencies=[Depends(login_limit)])
def delete_me(body: Confirm, s: dict = Depends(me_session)):
    """Deletes your account. Workspaces you share stay with their other members."""
    if acc().authenticate(s["user"]["email"], body.password) is None:
        raise HTTPException(400, "Your password is not correct.")
    try:
        acc().delete_user(s["user"]["id"])
    except AccountError as e:
        _fail(e)
    return {"status": "deleted"}


# ---------------------------------------------------------------------------------------------- invitations
@router.get("/invites/{token}")
def invite_info(token: str):
    """What an invitation link is for (shown on the join page before you sign in)."""
    inv = acc().invite(token)
    if inv is None:
        raise HTTPException(404, "This invitation link has expired or was withdrawn. Ask for a new one.")
    return {"workspace": inv["name"], "role": inv["role"], "expires_at": inv["expires_at"]}


@router.post("/invites/{token}/accept")
def accept_invite(token: str, s: dict = Depends(me_session)):
    try:
        return {"workspace": acc().accept_invite(token, s["user"]["id"])}
    except AccountError as e:
        raise HTTPException(404, str(e))


@router.get("/workspace/invites")
def list_invites(ws: dict = Depends(v1.admin)):
    return {"invites": acc().invites(ws["id"])}


@router.post("/workspace/invites", status_code=201)
def create_invite(body: NewInvite, ws: dict = Depends(v1.admin)):
    """An invitation link anyone can use to join with the given role, until it expires or is withdrawn."""
    inv, token = acc().create_invite(ws["id"], body.role, (ws.get("user") or {}).get("id"), body.days)
    return {"invite": inv, "token": token}


@router.delete("/workspace/invites/{invite_id}")
def revoke_invite(invite_id: str, ws: dict = Depends(v1.admin)):
    if not acc().revoke_invite(ws["id"], invite_id):
        raise HTTPException(404, "invitation not found")
    return {"status": "withdrawn"}


# ---------------------------------------------------------------------------------------------- members
@router.get("/workspace/members")
def members(ws: dict = Depends(v1.workspace)):
    return {"members": acc().members(ws["id"]), "roles": list(ROLES)}


@router.patch("/workspace/members/{user_id}")
def change_role(user_id: str, body: RoleChange, ws: dict = Depends(v1.admin)):
    try:
        acc().set_role(ws["id"], user_id, body.role)
    except AccountError as e:
        _fail(e)
    return {"members": acc().members(ws["id"])}


@router.delete("/workspace/members/{user_id}")
def remove_member(user_id: str, ws: dict = Depends(v1.workspace)):
    """Admins can remove anyone; everyone can remove themselves (leave the workspace)."""
    me_id = (ws.get("user") or {}).get("id")
    if ws["role"] != "admin" and user_id != me_id:
        raise HTTPException(403, "Only an admin can remove other members.")
    try:
        acc().remove_member(ws["id"], user_id)
    except AccountError as e:
        _fail(e)
    return {"status": "removed"}
