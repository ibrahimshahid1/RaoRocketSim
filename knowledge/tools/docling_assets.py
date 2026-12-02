"""Recognize generated image/facsimile references without treating math as paths.

This intentionally inspects assets, not every Markdown link. Scientific OCR often
contains strings such as ``[M](x)`` which are not filesystem references. Targets
may contain escaped/balanced parentheses, angle brackets, titles, or URI escaping.
"""
from __future__ import annotations
import re
from urllib.parse import urlsplit,unquote

LINK=re.compile(r'(?P<image>!)?\[(?P<label>[^\]\n]*)\]\(')
IMAGE_SUFFIXES=('.png','.jpg','.jpeg','.webp','.gif','.svg','.tif','.tiff','.bmp')


def _target_span(text, start):
    while start < len(text) and text[start] in ' \t':
        start += 1
    if start >= len(text) or text[start] == '\n':
        return None
    if text[start] == '<':
        end = start + 1
        while end < len(text) and text[end] != '\n':
            if text[end] == '>' and text[end - 1] != '\\':
                return start + 1, end
            end += 1
        return None
    end, depth = start, 0
    while end < len(text):
        char = text[end]
        if char == '\\' and end + 1 < len(text):
            end += 2
            continue
        if char == '(':
            depth += 1
        elif char == ')':
            if depth == 0:
                return start, end
            depth -= 1
        elif char.isspace():
            return (start, end) if char != '\n' and depth == 0 else None
        end += 1
    return None


def _local_assets(text):
    for match in LINK.finditer(text):
        span = _target_span(text, match.end())
        if not span:
            continue
        raw = text[span[0]:span[1]]
        target = re.sub(r'\\([\\() <>])', r'\1', raw)
        try:
            uri = urlsplit(target)
        except ValueError:
            continue
        scheme=uri.scheme.lower()
        if scheme and scheme!='file':continue
        if uri.netloc and (scheme != 'file' or uri.netloc.lower() != 'localhost'):
            continue
        if target.startswith(('#','//')):continue
        path = unquote(uri.path)
        generated=(bool(match['image']) or match['label'].startswith('Original page ')
                   or path.lower().endswith(IMAGE_SUFFIXES)
                   or 'docling_import/' in path and '/images/' in path)
        if generated and path:
            yield span, path


def local_asset_targets(text):
    for _, path in _local_assets(text):
        yield path


def rewrite_local_asset_targets(text, rewrite):
    """Rewrite only the destination span, preserving labels, angle brackets/titles."""
    for (start, end), path in reversed(list(_local_assets(text))):
        text = text[:start] + rewrite(path) + text[end:]
    return text
