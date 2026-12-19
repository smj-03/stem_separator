"""Upodabnia stronę logowania Cognito do aplikacji (kolory, logo, kwadratowe rogi).

Stronę logowania serwuje Cognito, więc nie sięga do niej frontend/src/index.css. Wygląd
zmienia się tylko przez ustawienia "managed login branding", a te działają dopiero w nowszej
wersji strony (ManagedLoginVersion=2). Czcionki i treści Cognito nie pozwala zmienić.

Uruchamia go aws_setup.sh; po zmianie kolorów lub logo wystarczy:

    make dev_login_style     # pula dev (.env.aws.dev)
    make aws_login_style     # produkcja (.env.aws)

Powrót do poprzedniej strony logowania:

    aws cognito-idp update-user-pool-domain --user-pool-id <id> --domain <prefiks> \\
        --managed-login-version 1
"""

import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import boto3

PUBLIC_DIR = Path(__file__).resolve().parents[1] / "frontend" / "public"

# Te same kolory co w frontend/src/index.css, w formacie Cognito (RRGGBBAA bez #)
INK = "000000ff"
PAPER = "ffffffff"
CHASSIS = "d9d9d9ff"
STRIP = "ecececff"
MUTED = "555555ff"
LILAC = "7665b1ff"
LILAC_DARK = "5f4f9cff"
GREEN = "31ba8aff"
BUTTER = "e8c547ff"
DANGER_INK = "b3261eff"
DANGER_TINT = "f8dcd9ff"
TRANSPARENT = "00000000"

FONT = "Helvetica Neue, Helvetica, Arial, sans-serif"


def form_background() -> bytes:
    """Duża fala, a pod nią napis, na górze formularza logowania.

    Zwykłe logo formularza Cognito zmniejsza do 60 px wysokości, dlatego rysujemy je w tle
    formularza. SVG nie ma własnych wymiarów, więc przyjmuje rozmiar formularza, a logo trzyma
    się jego górnej krawędzi niezależnie od wysokości strony. Do nagłówka jest 119 px.
    """
    svg = (PUBLIC_DIR / "logo.svg").read_text()
    width, height = map(float, re.search(r'viewBox="0 0 (\S+) (\S+)"', svg).groups())
    paths = svg[svg.index(">") + 1 : svg.rindex("</svg>")]
    scale = 68 / height
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">'
        f'<svg y="12" width="100%" height="92" viewBox="0 0 160 92">'
        f'<g transform="translate({80 - width * scale / 2:.2f} 0) scale({scale:.5f})">{paths}</g>'
        f'<text x="80" y="85.5" text-anchor="middle" font-family="{FONT}" font-size="24" '
        f'font-weight="700" letter-spacing="-0.72">stemsep.</text></svg></svg>'
    ).encode()


# Puste logo: tylko rezerwuje miejsce, w którym widać logo z form_background()
FORM_LOGO_SPACER = (
    b'<svg xmlns="http://www.w3.org/2000/svg" width="60" height="60" viewBox="0 0 60 60">'
    b'<rect width="60" height="60" fill="none"/></svg>'
)


def footer() -> bytes:
    """Stopka aplikacji (34 px) narysowana na dole stopki Cognito.

    Cognito ma stopkę na sztywno wysoką na 80 px, więc sama stopka jest przezroczysta, a pasek
    jest tłem. Tło wypełnia stopkę i jest wyśrodkowane; przy tak szerokim obrazku o skali
    decyduje zawsze wysokość, więc pasek ma 34 px na każdym ekranie.
    """
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="6400" height="80" viewBox="0 0 6400 80">'
        f'<rect y="46" width="6400" height="34" fill="#ececec"/>'
        f'<rect y="46" width="6400" height="1" fill="#000000"/>'
        f'<text x="3200" y="67.5" text-anchor="middle" font-family="{FONT}" font-size="13" '
        f'fill="#555555">© 2026 Szymon Chwastek</text></svg>'
    ).encode()


def button(background: str, text: str) -> dict:
    return {"backgroundColor": background, "textColor": text}


def outlined(background: str) -> dict:
    return {"backgroundColor": background, "borderColor": INK, "textColor": INK}


def status(background: str, border: str) -> dict:
    return {"backgroundColor": background, "borderColor": border, "indicatorColor": border}


SETTINGS = {
    "categories": {
        "form": {
            "displayGraphics": False,
            "location": {"horizontal": "CENTER", "vertical": "CENTER"},
        },
        "global": {
            # Aplikacja ma tylko jasny motyw
            "colorSchemeMode": "LIGHT",
            "pageHeader": {"enabled": False},
            "pageFooter": {"enabled": True},
            "spacingDensity": "REGULAR",
        },
    },
    "componentClasses": {
        "buttons": {"borderRadius": 0.0},
        "divider": {"lightMode": {"borderColor": INK}},
        "dropDown": {
            "borderRadius": 0.0,
            "lightMode": {
                "defaults": {"itemBackgroundColor": PAPER},
                "hover": {
                    "itemBackgroundColor": STRIP,
                    "itemBorderColor": INK,
                    "itemTextColor": INK,
                },
                "match": {"itemBackgroundColor": STRIP, "itemTextColor": LILAC_DARK},
            },
        },
        "focusState": {"lightMode": {"borderColor": INK}},
        "input": {
            "borderRadius": 0.0,
            "lightMode": {
                "defaults": {"backgroundColor": PAPER, "borderColor": INK},
                "placeholderColor": MUTED,
            },
        },
        "inputDescription": {"lightMode": {"textColor": MUTED}},
        "inputLabel": {"lightMode": {"textColor": INK}},
        "link": {
            "lightMode": {
                "defaults": {"textColor": LILAC_DARK},
                "hover": {"textColor": INK},
            }
        },
        "optionControls": {
            "lightMode": {
                "defaults": {"backgroundColor": PAPER, "borderColor": INK},
                "selected": {"backgroundColor": LILAC, "foregroundColor": PAPER},
            }
        },
        "statusIndicator": {
            "lightMode": {
                "error": status(DANGER_TINT, DANGER_INK),
                "success": status(PAPER, GREEN),
                "warning": status(PAPER, BUTTER),
            }
        },
    },
    "components": {
        "alert": {
            "borderRadius": 0.0,
            "lightMode": {"error": {"backgroundColor": DANGER_TINT, "borderColor": INK}},
        },
        "favicon": {"enabledTypes": ["SVG"]},
        "form": {
            "borderRadius": 0.0,
            "backgroundImage": {"enabled": True},
            "lightMode": {"backgroundColor": PAPER, "borderColor": INK},
            "logo": {
                "enabled": True,
                "formInclusion": "IN",
                "location": "CENTER",
                "position": "TOP",
            },
        },
        "pageBackground": {"image": {"enabled": False}, "lightMode": {"color": CHASSIS}},
        "pageFooter": {
            "backgroundImage": {"enabled": True},
            "lightMode": {"background": {"color": TRANSPARENT}, "borderColor": TRANSPARENT},
            "logo": {"enabled": False},
        },
        "pageText": {
            "lightMode": {"headingColor": INK, "bodyColor": INK, "descriptionColor": MUTED}
        },
        "primaryButton": {
            "lightMode": {
                "defaults": button(LILAC, PAPER),
                "hover": button(LILAC_DARK, PAPER),
                "active": button(LILAC_DARK, PAPER),
            }
        },
        "secondaryButton": {
            "lightMode": {
                "defaults": outlined(PAPER),
                "hover": outlined(STRIP),
                "active": outlined(STRIP),
            }
        },
    },
}


def asset(category: str, svg: bytes) -> dict:
    return {"Category": category, "ColorMode": "LIGHT", "Extension": "SVG", "Bytes": svg}


def main() -> None:
    pool_id = os.environ["STEMSEP_COGNITO_POOL_ID"]
    client_id = os.environ["STEMSEP_COGNITO_CLIENT_ID"]
    domain = urlsplit(os.environ["STEMSEP_COGNITO_DOMAIN"]).hostname.split(".")[0]
    cognito = boto3.client("cognito-idp")

    style = {
        "UserPoolId": pool_id,
        "Settings": SETTINGS,
        "Assets": [
            asset("FORM_LOGO", FORM_LOGO_SPACER),
            asset("FORM_BACKGROUND", form_background()),
            asset("PAGE_FOOTER_BACKGROUND", footer()),
            asset("FAVICON_SVG", (PUBLIC_DIR / "favicon.svg").read_bytes()),
        ],
    }
    try:
        current = cognito.describe_managed_login_branding_by_client(
            UserPoolId=pool_id, ClientId=client_id
        )["ManagedLoginBranding"]
    except cognito.exceptions.ResourceNotFoundException:
        cognito.create_managed_login_branding(ClientId=client_id, **style)
    else:
        cognito.update_managed_login_branding(
            ManagedLoginBrandingId=current["ManagedLoginBrandingId"], **style
        )

    # Nową wersję strony włączamy dopiero, gdy styl już istnieje: bez niego logowanie nie działa
    description = cognito.describe_user_pool_domain(Domain=domain)["DomainDescription"]
    if description.get("ManagedLoginVersion") != 2:
        cognito.update_user_pool_domain(UserPoolId=pool_id, Domain=domain, ManagedLoginVersion=2)
    print(f"Login page styled: {os.environ['STEMSEP_COGNITO_DOMAIN']}")


if __name__ == "__main__":
    main()
