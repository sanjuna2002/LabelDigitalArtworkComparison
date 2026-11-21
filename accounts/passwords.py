"""Temporary passwords generated for admins to hand to users."""
import secrets

# No look-alike characters (0/O, 1/l/I), so a password read aloud or copied by hand survives.
UPPER = "ABCDEFGHJKLMNPQRSTUVWXYZ"
LOWER = "abcdefghijkmnpqrstuvwxyz"
DIGITS = "23456789"
ALPHABET = UPPER + LOWER + DIGITS


def generate_temporary_password(groups=3, size=4):
    """Return e.g. 'Kp7m-Xr4t-Wq9z': 12 random characters with an upper, a lower and a digit."""
    while True:
        chars = [secrets.choice(ALPHABET) for _ in range(groups * size)]
        if any(c in UPPER for c in chars) and any(c in LOWER for c in chars) and any(c in DIGITS for c in chars):
            return "-".join("".join(chars[i:i + size]) for i in range(0, len(chars), size))
