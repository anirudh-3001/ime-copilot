"""Images of original PDF pages, for the page viewer.

A page is rendered once from the stored original PDF (pdftoppm, part of Poppler) and cached as
a PNG next to the case's search index, so clicking a page link shows the page exactly as it
appears in the uploaded document. The same works for pages of the reference library (AMA Guides,
Colorado documents).
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

DPI = 110


class RenderError(RuntimeError):
    pass


def renderer_available() -> bool:
    return shutil.which("pdftoppm") is not None


def _render(pdf: Path, page_no: int, out: Path, dpi: int = DPI) -> Path:
    if not renderer_available():
        raise RenderError("Page images need Poppler: install it with 'brew install poppler' and restart the server.")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prefix = Path(tmp) / "p"
        res = subprocess.run(["pdftoppm", "-f", str(page_no), "-l", str(page_no), "-r", str(dpi), "-png",
                              "-singlefile", str(pdf), str(prefix)], capture_output=True)
        png = prefix.with_suffix(".png")
        if res.returncode != 0 or not png.exists():
            raise RenderError(f"Could not render page {page_no}.")
        tmp_out = out.with_suffix(".tmp")
        shutil.copyfile(png, tmp_out)
        tmp_out.replace(out)
    return out


def original_pdf(settings, case_id: str) -> Path:
    """A local path to the case's original PDF (copied once from cloud storage if needed)."""
    from .storage import LocalStorage, case_key, get_storage
    storage = get_storage(settings)
    key = case_key(case_id, "original.pdf")
    if isinstance(storage, LocalStorage):
        path = storage._path(key)
        if path.exists():
            return path
        raise RenderError("The original PDF of this case isn't stored; process the file again to view pages.")
    local = Path(settings.index_dir) / case_id / "original.pdf"
    if not local.exists():
        if not storage.exists(key):
            raise RenderError("The original PDF of this case isn't stored.")
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_bytes(storage.get(key))
    return local


def case_page_image(settings, case_id: str, page_no: int) -> Path:
    out = Path(settings.index_dir) / case_id / "page_images" / f"{page_no:05d}.png"
    if out.exists():
        return out
    return _render(original_pdf(settings, case_id), page_no, out)


def guide_page_image(settings, library: str, page: dict) -> Path:
    from .guides import LIBRARIES, guides_root, library_dir
    out = library_dir(settings) / "page_images" / library / f"{page['gid']:05d}.png"
    if out.exists():
        return out
    folder = guides_root(settings) / LIBRARIES[library]
    pdf = next((p for p in folder.rglob("*") if p.name == page["file"]), None)
    if pdf is None:
        raise RenderError(f"{page['file']} isn't in the guides folder any more.")
    return _render(pdf, page["pdf_page"], out)
