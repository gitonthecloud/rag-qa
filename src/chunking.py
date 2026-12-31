import re


def chunk_by_length(text: str, max_chars: int = 800) -> list[str]:
    """
    Group paragraphs into chunks. A very long paragraph stays whole.
    Drawback: a subheading and corresponding text may end up in
    different chunks.
    """
    chunks, current = [], ""
    for para in (p.strip() for p in text.split("\n\n")):
        if current and len(current) + len(para) > max_chars:
            chunks.append(current)
            current = ""
        current = f"{current}\n\n{para}".strip()
    return chunks + ([current] if current else [])


def split_text(text: str, max_chars: int) -> list[str]:
    """Pack paragraphs up to max_chars, splitting long ones at sentence ends."""
    pieces = []  # (separator, text)
    for para in re.split(r"\n\s*\n", text.strip()):  # split texts (that may be separated by multiple blank lines) into paragraphs

        # Uses positive look-behind assertion (?<=...) to preserve punctuation
        parts = [para] if len(para) <= max_chars else re.split(r"(?<=[.!?])\s+", para)

        pieces += [("\n\n" if i == 0 else " ", part.strip()) for i, part in enumerate(parts)]

    result, current = [], ""
    for separator, piece in pieces:
        if current and len(current) + len(separator) + len(piece) > max_chars:
            result.append(current)
            current = ""
        current = current + separator + piece if current else piece
    return result + ([current] if current else [])

def chunk_by_headings(text: str, max_chars: int = 800) -> list[str]:
    """
    One chunk per heading section, prefixed with its parent headings.
    Drawback is no limit on text length, chunk may get very big.
    """
    chunks, headings, body = [], {}, []

    def flush():
        # Clear accumulated body text
        content = "\n".join(body).strip()
        if content:  # a heading with no text of its own gets no chunk
            context = [headings[level] for level in sorted(headings)]
            for _part in split_text(content, max_chars):
                chunks.append("\n".join(context + ["", content]).strip())
        body.clear()

    for line in text.splitlines():
        # match a string starting with 1 to 6 # char followed by a whitespace char.
        match = re.match(r"(#{1,6})\s", line)
        if match: # Found a heading
            flush()
            level = len(match.group(1))  # Number of hash = level

            # Preserves parent heading, removes existing sub-heading of same level,
            # removes child heading of that sub-heading as well,
            # add the newly found heading
            headings = {n: h for n, h in headings.items() if n < level}
            headings[level] = line.strip()
        else:
            body.append(line)
    flush()
    return chunks


