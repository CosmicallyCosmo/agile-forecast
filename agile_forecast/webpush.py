"""Web Push: sends an encrypted message to one browser, through the push service of whoever makes it.

RFC 8291 encrypts the message, so that only that browser can read it, and RFC
8292 (VAPID) signs the request with a key of this server's. The browser takes
messages signed with that key only, so if it is lost, every subscription is over.

A subscription's endpoint is an address that a stranger gives and this server
posts to. So it has to be one of a known push service, and a redirect is not
followed. It is also a secret, and is never logged.
"""

import base64
import functools
import http.client
import json
import os
import re
import secrets
import ssl
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

SITE = "https://www.agiledashboard.co.uk"

# The push services that browsers use, looked up in December 2026.
SERVICES = (
    # Chrome and others made from it: components/push_messaging/push_messaging_constants.cc in
    # Chromium. The second is for versions before the stable one.
    "fcm.googleapis.com",
    "jmt17.google.com",
    # Firefox, Safari and Edge on Windows. These have many hosts.
    ".push.services.mozilla.com",
    ".push.apple.com",
    ".notify.windows.com",
)
# They are a few hundred characters long. Edge's are the longest.
LONGEST = 2048
HOST = r"https://([a-z0-9-]{1,63}(?:\.[a-z0-9-]{1,63})+)"
# One way only to write each address, or one device could be many subscribers. Edge's has a query, and no other.
ENDPOINT = re.compile(HOST + r"((?:/[A-Za-z0-9_:=-][A-Za-z0-9_:=.-]*)+)")
EDGE = re.compile(HOST + r"(/w/\?token=[A-Za-z0-9_.~%-]+)")

RECORD = 4096
SIGNED_FOR = 12 * 3600
TIMEOUT = 10


def encode(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def decode(text):
    if not isinstance(text, str) or not re.fullmatch(r"[A-Za-z0-9_-]*={0,2}", text):
        raise ValueError("Not base64url")
    text = text.rstrip("=")
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


# ------------------------------------------------------------ what a stranger gives


def split(endpoint):
    """The host and the rest of an endpoint of a known push service. Any other address is a ValueError."""
    found = isinstance(endpoint, str) and len(endpoint) <= LONGEST and (ENDPOINT.fullmatch(endpoint) or EDGE.fullmatch(endpoint))
    if not found or (found.re is EDGE) != found[1].endswith(".notify.windows.com") or not any(found[1].endswith(service) if service[0] == "." else found[1] == service for service in SERVICES):
        raise ValueError("Not the address of a known push service")
    return found[1], found[2]


def browser_key(p256dh):
    point = decode(p256dh)
    if len(point) != 65 or point[0] != 4:
        raise ValueError("Not an uncompressed point")
    # It has to be on the curve.
    return ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), point)


def browser_secret(auth):
    found = decode(auth)
    if len(found) != 16:
        raise ValueError("Not 16 bytes")
    return found


# ------------------------------------------------------------ this server's key


def server_key(path, may_make=True):
    """Made on first use. Of two programs that make one at the same time, both use the one that is there first."""
    path = Path(path)
    if not path.exists():
        if not may_make:
            raise FileNotFoundError("The key is missing, and there are subscribers who take messages signed with it only: see README.md")
        made = ec.generate_private_key(ec.SECP256R1())
        text = made.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        partial = path.with_name(f".{path.name}.{secrets.token_hex(8)}")
        try:
            with open(os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            os.link(partial, path)
        except FileExistsError:
            pass
        finally:
            partial.unlink(missing_ok=True)
    return serialization.load_pem_private_key(path.read_bytes(), None)


def point(key):
    return key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)


def signature(key, host, now):
    """The Authorization header for a push service: a JSON Web Token, signed with ES256."""
    parts = {"typ": "JWT", "alg": "ES256"}, {"aud": f"https://{host}", "exp": int(now) + SIGNED_FOR, "sub": SITE}
    signed = ".".join(encode(json.dumps(part, separators=(",", ":")).encode()) for part in parts)
    r, s = decode_dss_signature(key.sign(signed.encode(), ec.ECDSA(hashes.SHA256())))
    return f"vapid t={signed}.{encode(r.to_bytes(32, 'big') + s.to_bytes(32, 'big'))}, k={encode(point(key))}"


# ------------------------------------------------------------ the message


def _derive(length, salt, secret, info):
    return HKDF(hashes.SHA256(), length, salt, info).derive(secret)


def encrypt(message, p256dh, auth, ours=None, salt=None):
    """The body of the request, in one record. `ours` and `salt` are new for each message: only a test gives them."""
    theirs, ours, salt = browser_key(p256dh), ours or ec.generate_private_key(ec.SECP256R1()), salt or os.urandom(16)
    ends = theirs.public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint) + point(ours)
    secret = _derive(32, browser_secret(auth), ours.exchange(ec.ECDH(), theirs), b"WebPush: info\0" + ends)
    key = _derive(16, salt, secret, b"Content-Encoding: aes128gcm\0")
    nonce = _derive(12, salt, secret, b"Content-Encoding: nonce\0")
    # The 2 says that this is the last record.
    return salt + RECORD.to_bytes(4, "big") + bytes([65]) + point(ours) + AESGCM(key).encrypt(nonce, message + b"\2", None)


class Failed(Exception):
    """The push service did not take the message. `status` is None if it did not answer."""

    def __init__(self, status=None):
        super().__init__(f"The push service answered {status}" if status else "The push service did not answer")
        self.status = status


# Reading the certificates takes longer than all the rest.
trust = functools.cache(ssl.create_default_context)


def connect(host, timeout=TIMEOUT):
    return http.client.HTTPSConnection(host, timeout=timeout, context=trust())


def send(key, endpoint, p256dh, auth, message, tag, ttl, urgency, now, connect=connect):
    """Returns once the push service has the message, or raises Failed. A ValueError is for keys or an address that will not do."""
    host, rest = split(endpoint)
    headers = {
        "Authorization": signature(key, host, now),
        "Content-Encoding": "aes128gcm",
        "Content-Type": "application/octet-stream",
        "TTL": str(ttl),
        "Urgency": urgency,
        # A newer message takes the place of one that has not arrived.
        "Topic": tag,
    }
    body = encrypt(json.dumps(message, ensure_ascii=False).encode(), p256dh, auth)
    connection = connect(host)
    try:
        connection.request("POST", rest, body, headers)
        status = connection.getresponse().status
    except (OSError, ValueError, http.client.HTTPException):
        # Without its cause, which might name the address.
        raise Failed from None
    finally:
        connection.close()
    if not 200 <= status < 300:
        raise Failed(status)
