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

# Napis "stemsep." czcionką Pixelify Sans 600 (jak logo w aplikacji) jako kształt, bo obrazek
# na stronie Cognito nie może wczytać czcionki; 1000 jednostek = 1em, linia bazowa na y=0
WORDMARK = (
    "M0 11V-113H356V-163H89V-251H0V-374H89V-461H475V-337H118V-288H385V-200H475V-75H385V11Z"
    "M774 11V-75H686V-337H597V-461H686V-636H804V-461H1072V-337H804V-113H1043V-200H1162V-75"
    "H1072V11Z"
    "M1343 11V-75H1254V-374H1343V-461H1639V-374H1729V-251H1610V-337H1372V-288H1551V-163H1372"
    "V-113H1610V-201H1729V-76H1639V11Z"
    "M1851 11V-461H2148V-374H2207V-461H2416V-374H2504V11H2387V-337H2236V11H2118V-337H1969V11Z"
    "M2606 11V-113H2962V-163H2695V-251H2606V-374H2695V-461H3081V-337H2724V-288H2991V-200H3081"
    "V-75H2991V11Z"
    "M3272 11V-75H3183V-374H3272V-461H3568V-374H3658V-251H3539V-337H3301V-288H3480V-163H3301"
    "V-113H3539V-201H3658V-76H3568V11Z"
    "M3780 181V-374H3869V-461H4165V-374H4255V-75H4165V11H3898V181ZM3898 -113H4136V-337H3898Z"
    "M4377 0V-125H4495V0Z"
)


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
        f'<path transform="translate(20.67 85.5) scale(0.0264)" fill="#7665b1" d="{WORDMARK}"/>'
        f"</svg></svg>"
    ).encode()


# Puste logo: tylko rezerwuje miejsce, w którym widać logo z form_background()
FORM_LOGO_SPACER = (
    b'<svg xmlns="http://www.w3.org/2000/svg" width="60" height="60" viewBox="0 0 60 60">'
    b'<rect width="60" height="60" fill="none"/></svg>'
)


def page_background() -> bytes:
    """Ukośne paski tła, ten sam gradient co w index.css (okres 6 px pod kątem 45 stopni).

    SVG nie ma własnych wymiarów, więc wypełnia stronę bez skalowania pasków.
    """
    period = 6 / 2**0.5
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">'
        f'<linearGradient id="stripes" gradientUnits="userSpaceOnUse" spreadMethod="repeat" '
        f'x1="0" y1="0" x2="{period:.4f}" y2="{period:.4f}">'
        f'<stop offset="0" stop-color="#d9d9d9"/><stop offset="0.5833" stop-color="#d9d9d9"/>'
        f'<stop offset="0.6667" stop-color="#cccccc"/><stop offset="0.9167" stop-color="#cccccc"/>'
        f'<stop offset="1" stop-color="#d9d9d9"/></linearGradient>'
        f'<rect width="100%" height="100%" fill="url(#stripes)"/></svg>'
    ).encode()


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
        "pageBackground": {"image": {"enabled": True}, "lightMode": {"color": CHASSIS}},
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
            asset("PAGE_BACKGROUND", page_background()),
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
