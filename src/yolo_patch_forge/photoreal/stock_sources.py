"""Keyless, license-clean stock-photo discovery and polite downloading.

Openverse + Wikimedia Commons only, strict license allow-list, >=1500px, JPEG/PNG.
"""

from __future__ import annotations

import hashlib
import html
import io
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict

SourceName = Literal["openverse", "wikimedia"]
LicenseKind = Literal["cc0", "pdm", "by", "by-sa"]
QueryTag = Literal["casual", "graphic_tee"]


def _split(text: str) -> tuple[str, ...]:
    return tuple(part for part in text.split("|") if part)


USER_AGENT = (
    "YoloPatchForgeResearch/1.0 "
    "(https://github.com/yolo-patch-forge; research@localhost) python-urllib/3.12"
)
OPENVERSE_API = "https://api.openverse.org/v1/images/"
WIKIMEDIA_API = "https://commons.wikimedia.org/w/api.php"
MIN_SIDE = 1500
_LICENSE_URLS: dict[str, str] = {
    "cc0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "pdm": "https://creativecommons.org/publicdomain/mark/1.0/",
    "by": "https://creativecommons.org/licenses/by/4.0/",
    "by-sa": "https://creativecommons.org/licenses/by-sa/4.0/",
}
_HEADERS = {"User-Agent": USER_AGENT, "Accept": "application/json"}
_WM_BASE: dict[str, Any] = {
    "action": "query",
    "format": "json",
    "formatversion": "2",
    "prop": "imageinfo",
    "iiprop": "url|size|mime|extmetadata",
    "iiurlwidth": 2560,
}
_BLOCKED_HOSTS = _split(
    "unsplash.com|pexels.com|gettyimages|shutterstock|istockphoto|alamy|dreamstime|"
    "123rf|depositphotos|vecteezy|pixabay.com"
)
_BLOCKED_TEXT_RE = re.compile(
    r"\b(?:watermarks?|shutterstock|getty|istock|alamy|collages?|screenshots?|illustrat\w*|"
    r"drawings?|paintings?|cartoons?|statues?|sculptures?|mannequins?|dolls?|posters?|"
    r"diagrams?|maps?|monochrome|sepia|histori\w*|archiv\w*|vintage|"
    r"black[\s_-]+(?:and[\s_-]+)?white|19[2-6]0s)\b",
    re.IGNORECASE,
)
_REJECT_LICENSE_TOKENS = frozenset({"nc", "nd", "noncommercial", "noderiv"})
_REJECT_LICENSE_PHRASES = _split(
    "non-commercial|noncommercial|no derivative|fair use|copyright|all rights reserved"
)
_UNKNOWN_CREATORS = frozenset({"", "anonymous", "anon", "none", "n a"})


CASUAL_QUERIES = _split(
    "person wearing t-shirt portrait|man in sweater outdoors|woman in hoodie street|"
    "people casual clothing|wearing t-shirt|wearing sweater|wearing hoodie|"
    "wearing jacket portrait|casual portrait outdoors|street portrait person|"
    "standing shirt portrait|sweatshirt portrait|polo shirt portrait|denim jacket portrait|"
    "flannel shirt portrait|cardigan portrait|man casual portrait|woman casual portrait"
)
GRAPHIC_TEE_QUERIES = _split(
    "wearing graphic t-shirt -sale -store|person wearing printed t-shirt -sale -store|"
    "man wearing band t-shirt|woman wearing printed t-shirt|person wearing logo t-shirt|"
    "wearing slogan t-shirt|portrait wearing graphic tee|man wearing printed shirt|"
    "woman wearing printed sweatshirt|person wearing graphic hoodie"
)
WIKIMEDIA_CASUAL_CATEGORIES = _split(
    "Category:Men_wearing_white_T-shirts|Category:Women_wearing_white_T-shirts|"
    "Category:Men_wearing_white_shirts|Category:Women_wearing_white_shirts|"
    "Category:Portrait_photographs_of_men|Category:Portrait_photographs_of_women|"
    "Category:Men_wearing_jackets|Category:Women_wearing_jackets|"
    "Category:Men_wearing_sweaters|Category:Women_wearing_sweaters|"
    "Category:Men_wearing_T-shirts|Category:Women_wearing_T-shirts|"
    "Category:People_wearing_hoodies|Category:People_wearing_polo_shirts|"
    "Category:Self-portraits_of_men|Category:Self-portraits_of_women"
)
WIKIMEDIA_GRAPHIC_CATEGORIES = _split(
    "Category:T-shirts_with_text|Category:T-shirts_with_logos|"
    "Category:Graphic_T-shirts|Category:Printed_T-shirts|"
    "Category:People_wearing_printed_T-shirts|Category:People_wearing_graphic_T-shirts|"
    "Category:Slogan_T-shirts|Category:Band_T-shirts"
)


class StockCandidate(BaseModel):
    """One license-clean, high-resolution stock-photo candidate."""

    model_config = ConfigDict(extra="forbid")

    source: SourceName
    source_url: str
    image_url: str
    creator: str
    creator_key: str
    license: LicenseKind
    license_url: str
    attribution: str
    width: int
    height: int
    query_tag: QueryTag


def _clean_text(text: str) -> str:
    plain = re.sub(r"<[^>]+>", " ", html.unescape(text or ""))
    return " ".join(plain.split())


def normalize_license(name: str, url: str = "") -> LicenseKind | None:
    """Map a license label and/or URL onto the strict allow-list, else ``None``."""
    text = " ".join(html.unescape(name or "").lower().split())
    link = (url or "").lower()
    combined = f"{text} {link}"
    tokens = set(re.split(r"[^a-z0-9]+", combined))
    if tokens & _REJECT_LICENSE_TOKENS or any(p in combined for p in _REJECT_LICENSE_PHRASES):
        return None
    if any(m in combined for m in ("cc0", "cc-zero", "cc zero", "publicdomain/zero", "zero/1.0")):
        return "cc0"
    if any(m in combined for m in ("public domain", "publicdomain", "pdm")) or "pd-" in combined:
        return "pdm"
    if any(m in combined for m in ("by-sa", "by sa", "by_sa", "bysa")):
        return "by-sa"
    if any(m in combined for m in ("cc by", "cc-by", "licenses/by/")):
        return "by"
    return text if text in {"cc0", "pdm", "by", "by-sa"} else None


def normalize_creator_key(creator: str, fallback_seed: str) -> str:
    """Derive a stable lowercase creator key, or a unique anonymous key."""
    key = re.sub(r"[^\w]+", " ", _clean_text(creator).lower(), flags=re.UNICODE).strip()
    if key and not key.startswith("unknown") and key not in _UNKNOWN_CREATORS:
        return key
    seed = fallback_seed if "//" in fallback_seed else f"//{fallback_seed}"
    host = urllib.parse.urlsplit(seed).hostname or "anon"
    label = re.sub(r"[^a-z0-9]+", "", host.lower()) or "anon"
    digest = hashlib.sha256(fallback_seed.encode()).hexdigest()[:10]
    return f"anon_{label}_{digest}"


def compute_phash64(rgb_u8: np.ndarray) -> str:
    """Return a 64-bit DCT perceptual hash as 16 lowercase hex characters."""
    arr = np.asarray(rgb_u8, dtype=np.uint8)
    if arr.ndim == 3:
        arr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY)
    small = cv2.resize(arr, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    flat = cv2.dct(small)[:8, :8].flatten()
    return np.packbits(flat > float(np.median(flat[1:]))).tobytes().hex()


def phash_hamming(h1: str, h2: str) -> int:
    """Hamming distance between two 64-bit hex perceptual hashes."""
    return (int(h1.strip(), 16) ^ int(h2.strip(), 16)).bit_count()


def _reject(image_url: str, page_url: str, text: str, label: str) -> bool:
    """True when a URL pair, description, or format violates the source policy."""
    for url in (image_url, page_url):
        host = (urllib.parse.urlsplit(url or "").hostname or "").lower()
        if not host or any(bad in host for bad in _BLOCKED_HOSTS):
            return True
    if _BLOCKED_TEXT_RE.search(text):
        return True
    kind = label.strip().lower().split("/", 1)[-1].lstrip(".")
    if kind:
        return kind not in {"jpeg", "jpg", "pjpeg", "png"}
    suffix = Path(urllib.parse.urlsplit(image_url).path).suffix.lower()
    return suffix not in {".jpg", ".jpeg", ".png"}


def _retry_after(exc: urllib.error.HTTPError) -> float:
    try:
        return max(1.0, float(exc.headers.get("Retry-After") or 1))
    except (TypeError, ValueError):
        return 2.0


def _http_get_json(
    url: str, params: dict[str, Any], *, timeout_s: float = 25.0, attempts: int = 3
) -> dict[str, Any] | None:
    """Polite GET that retries 429/5xx/transient failures and never raises."""
    request = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", headers=_HEADERS)
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return payload if isinstance(payload, dict) else None
        except urllib.error.HTTPError as exc:
            if exc.code != 429 and not 500 <= exc.code < 600:
                return None
            wait = _retry_after(exc) if exc.code == 429 else 2.0**attempt
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            wait = 2.0**attempt
        if attempt < attempts - 1:
            time.sleep(min(wait, 30.0))
    return None


@dataclass
class _Pool:
    max_total: int
    max_per_creator: int
    items: list[StockCandidate] = field(default_factory=list)
    urls: set[str] = field(default_factory=set)
    creators: dict[str, int] = field(default_factory=dict)

    def full(self) -> bool:
        return len(self.items) >= self.max_total

    def add(self, cand: StockCandidate | None) -> bool:
        if cand is None or self.full() or cand.image_url in self.urls:
            return False
        seen = self.creators.get(cand.creator_key, 0)
        if seen >= self.max_per_creator:
            return False
        self.urls.add(cand.image_url)
        self.creators[cand.creator_key] = seen + 1
        self.items.append(cand)
        return True


def _openverse_candidate(row: dict[str, Any], query_tag: QueryTag) -> StockCandidate | None:
    kind = normalize_license(str(row.get("license") or ""), str(row.get("license_url") or ""))
    width, height = int(row.get("width") or 0), int(row.get("height") or 0)
    image_url = str(row.get("url") or "")
    page_url = str(row.get("foreign_landing_url") or "") or image_url
    title = _clean_text(str(row.get("title") or ""))
    tags = str([tag.get("name") for tag in row.get("tags") or [] if isinstance(tag, dict)])
    if kind is None or not image_url or min(width, height) < MIN_SIDE:
        return None
    text = f"{title} {tags} {row.get('description') or ''}"
    if _reject(image_url, page_url, text, str(row.get("filetype") or "")):
        return None
    creator = _clean_text(str(row.get("creator") or "")) or "unknown"
    license_url = str(row.get("license_url") or "") or _LICENSE_URLS[kind]
    attribution = _clean_text(str(row.get("attribution") or "")) or (
        f"{title or 'Untitled'} by {creator} ({kind}, {license_url})"
    )
    fields: dict[str, Any] = dict(source="openverse", source_url=page_url, image_url=image_url)
    fields |= dict(creator=creator, creator_key=normalize_creator_key(creator, page_url))
    fields |= dict(license=kind, license_url=license_url, attribution=attribution)
    fields |= dict(width=width, height=height, query_tag=query_tag)
    return StockCandidate.model_validate(fields)


def discover_openverse_candidates(
    queries: Sequence[str],
    query_tag: QueryTag,
    *,
    max_per_query: int = 20,
    max_total: int = 400,
    delay_s: float = 0.8,
    max_per_creator: int = 15,
) -> list[StockCandidate]:
    """Collect license-clean Openverse candidates, paginating politely."""
    pool = _Pool(max_total, max_per_creator)
    for query in queries:
        accepted = 0
        for page in range(1, max_per_query // 20 + 2):
            if pool.full() or accepted >= max_per_query:
                break
            time.sleep(delay_s)
            params: dict[str, Any] = dict(q=query, page=page, source="wikimedia", page_size=20)
            params |= dict(license="cc0,pdm,by,by-sa", license_type="commercial,modification")
            params |= {"category": "photograph"}
            results = (_http_get_json(OPENVERSE_API, params) or {}).get("results") or []
            if not results:
                break
            for row in results:
                if isinstance(row, dict) and pool.add(_openverse_candidate(row, query_tag)):
                    accepted += 1
            if len(results) < 20:
                break
    return pool.items


def _meta_value(meta: dict[str, Any], key: str) -> str:
    entry = meta.get(key)
    value = entry.get("value") if isinstance(entry, dict) else entry
    return _clean_text(str(value)) if value is not None else ""


def _wikimedia_candidate(page: dict[str, Any], query_tag: QueryTag) -> StockCandidate | None:
    infos = page.get("imageinfo")
    if not isinstance(infos, list) or not infos or not isinstance(infos[0], dict):
        return None
    info = infos[0]
    meta = info.get("extmetadata") or {}
    short, license_url = _meta_value(meta, "LicenseShortName"), _meta_value(meta, "LicenseUrl")
    kind = normalize_license(short, license_url) or normalize_license(
        _meta_value(meta, "UsageTerms"), license_url
    )
    width, height = int(info.get("width") or 0), int(info.get("height") or 0)
    tw, th = int(info.get("thumbwidth") or 0), int(info.get("thumbheight") or 0)
    thumb_url = str(info.get("thumburl") or "")
    use_thumb = bool(thumb_url) and min(tw, th) >= MIN_SIDE
    image_url = thumb_url if use_thumb else str(info.get("url") or "")
    if use_thumb:
        width, height = tw, th
    page_url = str(info.get("descriptionurl") or "") or image_url
    title = _clean_text(str(page.get("title") or ""))
    if kind is None or min(width, height) < MIN_SIDE or not image_url or not page_url:
        return None
    text = " ".join(_meta_value(meta, k) for k in ("ImageDescription", "ObjectName", "Categories"))
    if _reject(image_url, page_url, f"{title} {text}", str(info.get("mime") or "")):
        return None
    creator = _clean_text(_meta_value(meta, "Artist")) or "unknown"
    license_url = license_url or _LICENSE_URLS[kind]
    attribution = f"{title or 'Untitled'} by {creator} ({short or kind}, {license_url})"
    fields: dict[str, Any] = dict(source="wikimedia", source_url=page_url, image_url=image_url)
    fields |= dict(creator=creator, creator_key=normalize_creator_key(creator, page_url))
    fields |= dict(license=kind, license_url=license_url, attribution=attribution)
    fields |= dict(width=width, height=height, query_tag=query_tag)
    return StockCandidate.model_validate(fields)


def _iter_pages(base_params: dict[str, Any], cap: int, delay_s: float) -> Iterator[dict[str, Any]]:
    """Yield generator pages, following the API continuation offsets."""
    continuation: dict[str, Any] = {}
    for _ in range(max(1, (cap + 49) // 50 + 1)):
        time.sleep(delay_s)
        data = _http_get_json(WIKIMEDIA_API, {**_WM_BASE, **base_params, **continuation})
        if data is None:
            return
        pages = (data.get("query") or {}).get("pages") or []
        if not isinstance(pages, list) or not pages:
            return
        yield from pages
        continuation = data.get("continue") or {}
        if not continuation:
            return


def _subcategories(category: str, delay_s: float) -> list[str]:
    params: dict[str, Any] = {**_WM_BASE, "list": "categorymembers", "cmtitle": category}
    params |= {"cmtype": "subcat", "cmlimit": "200"}
    data = _http_get_json(WIKIMEDIA_API, params)
    time.sleep(delay_s)
    members = (data or {}).get("query", {}).get("categorymembers") or []
    titles = [str(item.get("title") or "") for item in members if isinstance(item, dict)]
    return [title for title in titles if title.startswith("Category:") and title != category]


def _collect(pool: _Pool, pages: Iterator[dict[str, Any]], cap: int, query_tag: QueryTag) -> None:
    accepted = 0
    for page in pages:
        accepted += int(pool.add(_wikimedia_candidate(page, query_tag)))
        if accepted >= cap or pool.full():
            return


def discover_wikimedia_candidates(
    queries: Sequence[str],
    categories: Sequence[str],
    query_tag: QueryTag,
    *,
    max_per_query: int = 120,
    max_per_category: int = 450,
    max_total: int = 2000,
    delay_s: float = 0.15,
    max_per_creator: int = 10,
    expand_subcategories: bool = False,
) -> list[StockCandidate]:
    """Collect Commons candidates from CirrusSearch and one level of subcategories."""
    pool = _Pool(max_total, max_per_creator)
    expanded = list(categories)
    if expand_subcategories and not pool.full():
        for category in categories:
            expanded.extend(_subcategories(category, delay_s))
    for category in expanded:
        params: dict[str, Any] = dict(generator="categorymembers", gcmtitle=category)
        params |= dict(gcmtype="file", gcmlimit="50")
        _collect(pool, _iter_pages(params, max_per_category, delay_s), max_per_category, query_tag)
        if pool.full():
            break
    for query in queries:
        if pool.full():
            break
        q_params: dict[str, Any] = dict(generator="search", gsrnamespace="6", gsrlimit="50")
        q_params |= dict(gsrsearch=f"{query} filetype:bitmap filew:>1500 fileh:>1500")
        _collect(pool, _iter_pages(q_params, max_per_query, delay_s), max_per_query, query_tag)
    return pool.items


def download_candidate_image(
    cand: StockCandidate,
    out_dir: Path,
    *,
    max_bytes: int = 25_000_000,
    timeout_s: float = 20.0,
) -> tuple[Path, str, str, int, int] | None:
    """Download, verify, EXIF-normalize, and save one candidate as a clean JPEG."""
    if _reject(cand.image_url, cand.source_url, "", "jpg"):
        return None
    request = urllib.request.Request(cand.image_url, headers={"User-Agent": USER_AGENT})
    payload = b""
    for attempt in range(3):
        if attempt > 0:
            time.sleep(1.5 * attempt)
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                length = int(response.headers.get("Content-Length") or 0)
                payload = response.read(max_bytes + 1) if length <= max_bytes else b""
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 2:
                retry = float(exc.headers.get("Retry-After") or (2.0 * (attempt + 1)))
                time.sleep(min(retry, 10.0))
                continue
            return None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            return None
    time.sleep(0.15)
    if not payload or len(payload) > max_bytes:
        return None
    try:
        with Image.open(io.BytesIO(payload)) as pil:
            exif_ori = pil.getexif().get(274, 1)
            img = ImageOps.exif_transpose(pil) if exif_ori != 1 else pil
            img.load()
            rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
            is_clean_jpeg = pil.format == "JPEG" and exif_ori == 1 and pil.mode == "RGB"
    except (Image.DecompressionBombError, OSError, ValueError):
        return None
    height, width = rgb.shape[:2]
    if min(width, height) < MIN_SIDE:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    if is_clean_jpeg:
        sha256 = hashlib.sha256(payload).hexdigest()
        saved_path = out_dir / f"stock_{sha256[:16]}.jpg"
        saved_path.write_bytes(payload)
    else:
        tmp_path = out_dir / f"stock_{hashlib.sha256(payload).hexdigest()[:16]}.tmp"
        Image.fromarray(rgb).save(tmp_path, format="JPEG", quality=95)
        sha256 = hashlib.sha256(tmp_path.read_bytes()).hexdigest()
        saved_path = out_dir / f"stock_{sha256[:16]}.jpg"
        tmp_path.replace(saved_path)
    return saved_path, sha256, compute_phash64(rgb), width, height
