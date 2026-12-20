"""Logowanie przez Amazon Cognito (OAuth 2.0, authorization code) i sesja w ciasteczkach.

Przepływ:
    1. /api/auth/login przekierowuje do strony logowania Cognito (hosted UI).
    2. Cognito wraca na /api/auth/callback z jednorazowym kodem.
    3. Serwer wymienia kod na tokeny (z sekretem klienta, którego przeglądarka nie zna)
       i zapisuje je w ciasteczkach HttpOnly.

JavaScript nigdy nie widzi tokenów, więc nie wykradnie ich atak XSS, a zwykłe linki do
pobierania i przekierowania na S3 działają bez dodatkowych nagłówków. SameSite=Lax chroni
przed CSRF: przeglądarka nie dołącza ciasteczek do żądań POST/DELETE z innych stron.
"""

import base64
from dataclasses import dataclass
import json
import secrets
import threading
import time
import urllib.error
from urllib.parse import urlencode
import urllib.request

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
import jwt

ID_COOKIE = "stemsep_id"
REFRESH_COOKIE = "stemsep_refresh"
STATE_COOKIE = "stemsep_state"
# Tyle domyślnie żyje refresh token w Cognito; po tym czasie trzeba zalogować się ponownie
SESSION_MAX_AGE_S = 30 * 24 * 3600
# Krótki cache odświeżonych tokenów: równoległe żądania po starcie strony współdzielą jeden refresh
REFRESH_CACHE_TTL_S = 30.0
REFRESH_CACHE_MAX = 64


@dataclass(frozen=True)
class User:
    id: str  # "sub" z Cognito: stały identyfikator użytkownika
    email: str


class AuthError(Exception):
    pass


class CognitoAuth:
    def __init__(
        self,
        domain: str,
        region: str,
        user_pool_id: str,
        client_id: str,
        client_secret: str,
        public_url: str,
        jwks_client=None,
    ):
        """domain: adres hosted UI, np. https://stemsep-dev-123.auth.eu-central-1.amazoncognito.com"""
        self.domain = domain.rstrip("/")
        self.client_id = client_id
        self.client_secret = client_secret
        self.public_url = public_url.rstrip("/")
        self.redirect_uri = f"{self.public_url}/api/auth/callback"
        self.issuer = f"https://cognito-idp.{region}.amazonaws.com/{user_pool_id}"
        # Klucze publiczne puli; PyJWKClient pobiera je raz i trzyma w pamięci
        self.jwks = jwks_client or jwt.PyJWKClient(f"{self.issuer}/.well-known/jwks.json")
        # Ciasteczka Secure tylko przy HTTPS; przy http://localhost przeglądarka by ich nie odesłała
        self.secure_cookies = self.public_url.startswith("https://")
        self._refresh_lock = threading.Lock()
        self._refresh_inflight: dict[str, threading.Event] = {}
        # refresh_token -> (id_token, opcjonalny nowy refresh_token, czas wygaśnięcia w cache)
        self._refresh_cache: dict[str, tuple[str, str | None, float]] = {}

    def login_url(self, state: str) -> str:
        params = {
            "response_type": "code",
            "client_id": self.client_id,
            "redirect_uri": self.redirect_uri,
            "scope": "openid email",
            "state": state,
        }
        return f"{self.domain}/oauth2/authorize?{urlencode(params)}"

    def logout_url(self) -> str:
        params = {"client_id": self.client_id, "logout_uri": f"{self.public_url}/"}
        return f"{self.domain}/logout?{urlencode(params)}"

    def exchange_code(self, code: str) -> dict:
        return self._token(
            {"grant_type": "authorization_code", "code": code, "redirect_uri": self.redirect_uri}
        )

    def refresh(self, refresh_token: str) -> dict:
        return self._token({"grant_type": "refresh_token", "refresh_token": refresh_token})

    def _token(self, params: dict) -> dict:
        credentials = base64.b64encode(f"{self.client_id}:{self.client_secret}".encode()).decode()
        request = urllib.request.Request(
            f"{self.domain}/oauth2/token",
            data=urlencode(params).encode(),
            headers={
                "Authorization": f"Basic {credentials}",
                "Content-Type": "application/x-www-form-urlencoded",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                return json.load(response)
        except urllib.error.URLError as exc:
            raise AuthError(f"Cognito token request failed: {exc}") from exc

    def verify(self, id_token: str) -> User:
        """Sprawdza podpis, wystawcę, odbiorcę i ważność tokenu ID."""
        key = self.jwks.get_signing_key_from_jwt(id_token).key
        claims = jwt.decode(
            id_token, key, algorithms=["RS256"], audience=self.client_id, issuer=self.issuer
        )
        if claims.get("token_use") != "id":
            raise jwt.InvalidTokenError("Not an ID token")
        return User(id=claims["sub"], email=claims.get("email", ""))

    def _refresh_deduped(self, refresh_token: str) -> tuple[User, str, str | None]:
        """Odświeża sesję najwyżej raz dla równoległych żądań z tym samym refresh tokenem."""
        while True:
            now = time.monotonic()
            with self._refresh_lock:
                cached = self._refresh_cache.get(refresh_token)
                if cached is not None:
                    id_token, new_refresh, expires_at = cached
                    if now < expires_at:
                        return self.verify(id_token), id_token, new_refresh
                    del self._refresh_cache[refresh_token]

                inflight = self._refresh_inflight.get(refresh_token)
                if inflight is None:
                    event = threading.Event()
                    self._refresh_inflight[refresh_token] = event
                    break
            # Inny wątek już odświeża ten sam refresh token: poczekaj i odczytaj wynik z cache
            inflight.wait()

        try:
            tokens = self.refresh(refresh_token)
            id_token = tokens["id_token"]
            new_refresh = tokens.get("refresh_token")
            user = self.verify(id_token)
            with self._refresh_lock:
                if len(self._refresh_cache) >= REFRESH_CACHE_MAX:
                    self._prune_refresh_cache(time.monotonic())
                self._refresh_cache[refresh_token] = (
                    id_token,
                    new_refresh,
                    time.monotonic() + REFRESH_CACHE_TTL_S,
                )
            return user, id_token, new_refresh
        finally:
            with self._refresh_lock:
                self._refresh_inflight.pop(refresh_token, None)
                event.set()

    def _prune_refresh_cache(self, now: float) -> None:
        expired = [k for k, (_, _, exp) in self._refresh_cache.items() if exp <= now]
        for key in expired:
            del self._refresh_cache[key]
        if len(self._refresh_cache) >= REFRESH_CACHE_MAX:
            self._refresh_cache.clear()

    def user_from_cookies(
        self, cookies: dict[str, str]
    ) -> tuple[User | None, str | None, str | None]:
        """Zwraca użytkownika i nowe tokeny (ID, opcjonalnie refresh), gdy sesję odświeżono."""
        token = cookies.get(ID_COOKIE)
        if token:
            try:
                return self.verify(token), None, None
            except jwt.ExpiredSignatureError:
                pass  # token ID żyje godzinę; odświeżamy go refresh tokenem
            except jwt.PyJWTError:
                return None, None, None
        refresh_token = cookies.get(REFRESH_COOKIE)
        if not refresh_token:
            return None, None, None
        try:
            return self._refresh_deduped(refresh_token)
        except (AuthError, KeyError, jwt.PyJWTError):
            return None, None, None

    def set_cookie(self, response: Response, name: str, value: str, max_age: int) -> None:
        response.set_cookie(
            name,
            value,
            max_age=max_age,
            httponly=True,
            secure=self.secure_cookies,
            samesite="lax",
            path="/",
        )


def _login_error_page(message: str) -> Response:
    body = (
        "<!doctype html><meta charset='utf-8'><title>Login failed</title>"
        f"<p>{message} <a href='/'>Go back and log in again</a>.</p>"
    )
    response = HTMLResponse(body, status_code=400)
    response.delete_cookie(STATE_COOKIE, path="/")
    return response


def auth_router(auth: CognitoAuth) -> APIRouter:
    router = APIRouter(prefix="/api/auth")

    @router.get("/login")
    def login() -> Response:
        # Losowy state w ciasteczku: callback przyjmie tylko logowanie rozpoczęte w tej przeglądarce
        state = secrets.token_urlsafe(24)
        response = RedirectResponse(auth.login_url(state))
        auth.set_cookie(response, STATE_COOKIE, state, max_age=600)
        return response

    @router.get("/callback")
    def callback(request: Request, code: str = "", state: str = "") -> Response:
        expected = request.cookies.get(STATE_COOKIE, "")
        if not code or not expected or not secrets.compare_digest(state, expected):
            return _login_error_page("Login failed or expired.")
        try:
            tokens = auth.exchange_code(code)
            auth.verify(tokens["id_token"])
        except (AuthError, KeyError, jwt.PyJWTError):
            return _login_error_page("Login failed.")
        response = RedirectResponse("/", status_code=303)
        auth.set_cookie(response, ID_COOKIE, tokens["id_token"], SESSION_MAX_AGE_S)
        auth.set_cookie(response, REFRESH_COOKIE, tokens["refresh_token"], SESSION_MAX_AGE_S)
        response.delete_cookie(STATE_COOKIE, path="/")
        return response

    @router.get("/logout")
    def logout() -> Response:
        # Wylogowanie także z Cognito, inaczej następne logowanie przeszłoby bez hasła
        response = RedirectResponse(auth.logout_url())
        for name in (ID_COOKIE, REFRESH_COOKIE):
            response.delete_cookie(name, path="/")
        return response

    return router
