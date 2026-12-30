# Creating reusable URL features
import ipaddress
import re
from urllib.parse import urlparse

SCHEME_RE = re.compile(r'^[a-zA-Z][a-zA-Z0-9+.-]*://')
PERCENT_RE = re.compile(r'%[0-9a-fA-F]{2}')

FEATURE_NAMES = [
    'url_length',
    'hostname_length',
    'path_length',
    'query_length',
    'num_dots',
    'num_hyphens',
    'num_digits',
    'num_subdomains',
    'has_at_symbol',
    'has_percent_encoding',
    'num_percent_tokens',
    'is_ip_hostname',
    'is_https',
]

def is_ip_hostname(host: str) -> int:
    """Return 1 if host is a valid IPv4 or IPv6 address, else 0."""
    if not host:
        return 0
    try:
        ipaddress.ip_address(host.strip('[]'))
        return 1
    except ValueError:
        return 0

def extract_lexical_features(url: str) -> dict:
    """Extract 13 URL-only lexical features without making any HTTP requests."""
    url = str(url).strip()
    has_scheme = bool(SCHEME_RE.match(url))
    target = url if has_scheme else f"http://{url}"

    try:
        parsed = urlparse(target)
        scheme = parsed.scheme.lower() if has_scheme else ""
        host = (parsed.hostname or "").lower().strip()
        path = parsed.path or ""
        query = parsed.query or ""
    except ValueError:
        scheme, host, path, query = "", "", "", ""

    host_no_www = re.sub(r'^www\.', '', host)
    ip_flag = is_ip_hostname(host)

    # Approximate subdomain count based on dots in hostname (multi-part TLDs like .co.uk add +1)
    if ip_flag or not host_no_www:
        num_subdomains = 0
    else:
        num_subdomains = max(0, host_no_www.count('.') - 1)

    return {
        'url_length': len(url),
        'hostname_length': len(host),
        'path_length': len(path),
        'query_length': len(query),
        'num_dots': url.count('.'),
        'num_hyphens': url.count('-'),
        'num_digits': sum(ch.isdigit() for ch in url),
        'num_subdomains': num_subdomains,
        'has_at_symbol': int('@' in url),
        'has_percent_encoding': int(bool(PERCENT_RE.search(url))),
        'num_percent_tokens': len(PERCENT_RE.findall(url)),
        'is_ip_hostname': ip_flag,
        'is_https': int(scheme == 'https'),
    }
