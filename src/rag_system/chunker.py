import re
from dataclasses import dataclass
from pathlib import Path

import frontmatter


@dataclass
class Chunk:
    file: str
    section: list[str]
    content: str
    metadata: dict


HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$", re.MULTILINE)


def _split_content(content: str, max_chunk_size: int) -> list[str]:
    """Split *content* into pieces no larger than *max_chunk_size*.

    Splits at the last whitespace before the limit. Pieces are stripped of
    leading/trailing whitespace. If a single non-whitespace run exceeds the
    limit, it is broken at the limit to guarantee progress.
    """
    if len(content) <= max_chunk_size:
        return [content] if content else []

    pieces: list[str] = []
    remaining = content
    while remaining:
        if len(remaining) <= max_chunk_size:
            pieces.append(remaining.strip())
            break

        split_at = max_chunk_size
        while split_at > 0 and not remaining[split_at].isspace():
            split_at -= 1
        if split_at == 0:
            split_at = max_chunk_size

        piece = remaining[:split_at].strip()
        if piece:
            pieces.append(piece)
        remaining = remaining[split_at:].lstrip()

    return pieces


def chunk_markdown_file(path: Path, max_chunk_size: int = 1024) -> list[Chunk]:
    text = path.read_text(encoding="utf-8")
    post = frontmatter.loads(text)
    body = post.content
    metadata = post.metadata or {}

    relative_file = str(path)

    headings = list(HEADING_RE.finditer(body))
    chunks: list[Chunk] = []

    # Preamble before the first heading, or the whole file when there are no headings.
    if not headings:
        stripped_body = body.strip()
        if stripped_body:
            for piece in _split_content(stripped_body, max_chunk_size):
                chunks.append(
                    Chunk(
                        file=relative_file,
                        section=[],
                        content=piece,
                        metadata=metadata,
                    )
                )
        return chunks

    preamble = body[: headings[0].start()].strip()
    if preamble:
        for piece in _split_content(preamble, max_chunk_size):
            chunks.append(
                Chunk(
                    file=relative_file,
                    section=[],
                    content=piece,
                    metadata=metadata,
                )
            )

    for i, match in enumerate(headings):
        start = match.start()
        end = headings[i + 1].start() if i + 1 < len(headings) else len(body)
        section_text = body[start:end].strip()
        level = len(match.group(1))
        title = match.group(2).strip()
        section = [f"{'#' * level} {title}"]
        content = section_text[len(match.group(0)) :].strip()

        if not content:
            continue

        for piece in _split_content(content, max_chunk_size):
            chunks.append(
                Chunk(
                    file=relative_file,
                    section=section,
                    content=piece,
                    metadata=metadata,
                )
            )

    return chunks
