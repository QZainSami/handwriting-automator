"""
Structured input document parser for DOCX, PDF, Markdown, and plain text assignments.
Extracts prose paragraphs, headings, **bold** spans, fenced code blocks, Markdown/Word/PDF
tables, inline trees/graphs/arrays, and embedded vector/raster diagrams.
"""

from collections import defaultdict
import json
import os
from pathlib import Path
import re
from typing import Optional
import cv2
import numpy as np
from PIL import Image


def _import_pymupdf():
    try:
        import pymupdf as fitz  # Modern PyMuPDF (no deprecation FutureWarning)
        return fitz
    except ImportError:
        import fitz  # Legacy PyMuPDF fallback
        return fitz


def _default_workspace_dir() -> Path:
    env_ws = os.environ.get("HANDWRITING_WORKSPACE")
    if env_ws:
        return Path(env_ws).resolve()
    return Path(__file__).resolve().parent.parent


def find_input_document(requested_path: str = None, workspace_dir: Optional[Path] = None) -> Path:
    """
    Locates the input document. If requested_path exists, use it.
    Otherwise, automatically searches input_pdfs/ for .docx, assig.txt, .pdf, or .txt/.md.
    """
    ws = Path(workspace_dir).resolve() if workspace_dir else _default_workspace_dir()
    input_dir = ws / "input_pdfs"

    if requested_path:
        p = Path(requested_path)
        if not p.is_absolute():
            p = (ws / p).resolve()
        if p.exists() and p.is_file():
            return p
        print(f"[Notice] Specified input '{requested_path}' not found on disk.")

    if input_dir.exists():
        docx_files = sorted([p for p in input_dir.glob("*.docx") if not p.name.startswith("~$")])
        if docx_files:
            print(f"[Auto-Detector] Found Word document: {docx_files[0].name}")
            return docx_files[0]

        assig_txt = input_dir / "assig.txt"
        if assig_txt.exists():
            print(f"[Auto-Detector] Found competition document: {assig_txt.name}")
            return assig_txt

        pdfs = sorted(input_dir.glob("*.pdf"))
        if pdfs:
            print(f"[Auto-Detector] Found PDF document: {pdfs[0].name}")
            return pdfs[0]

        txts = sorted(list(input_dir.glob("*.txt")) + list(input_dir.glob("*.md")))
        if txts:
            print(f"[Auto-Detector] Found text document: {txts[0].name}")
            return txts[0]

    raise FileNotFoundError(
        f"No input document found in {input_dir}. Please place your .docx, .pdf, or .txt into {input_dir}."
    )


_SUP_MAP = {"⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4", "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9", "ⁿ": "n", "ⁱ": "i"}
_SUB_MAP = {"₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4", "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9", "ᵢ": "i", "ⱼ": "j", "ₖ": "k", "ₙ": "n"}


def _replace_unicode_scripts(text: str) -> str:
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹ⁿⁱ]+", lambda m: "^{" + "".join(_SUP_MAP[c] for c in m.group(0)) + "}", text)
    text = re.sub(r"[₀₁₂₃₄₅₆₇₈₉ᵢⱼₖₙ]+", lambda m: "_{" + "".join(_SUB_MAP[c] for c in m.group(0)) + "}", text)
    return text


def _normalize_extracted_line(text: str) -> str:
    """Normalizes quotes, tabs, math operators/scripts, spacing, and stray space before colons."""
    text = text.replace("\ufeff", "").replace("Ã¢â‚¬Â¢", "•")
    text = text.replace("“", "\"").replace("”", "\"").replace("‘", "'").replace("’", "'")
    text = text.replace("→", "->").replace("←", "<-").replace("−", "-").replace("–", "-").replace("—", "-")
    text = text.replace("≤", "<=").replace("≥", ">=").replace("≠", "!=")
    text = _replace_unicode_scripts(text)
    text = text.replace("\t", " ")
    text = " ".join(text.split())
    text = re.sub(r"\s+:", ":", text)
    return text.strip()


def _load_gui_api_config(cache_dir: Optional[Path] = None) -> Optional[dict]:
    """Loads optional AI Vision API settings from .cache/gui_config.json + protected secret store."""
    c_dir = Path(cache_dir).resolve() if cache_dir else (_default_workspace_dir() / ".cache")
    cfg_p = c_dir / "gui_config.json"
    if not cfg_p.exists():
        return None
    try:
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        prov = str(cfg.get("api_provider", "disabled")).strip().lower()
        raw_key = str(cfg.get("api_key", "")).strip()
        try:
            from gui.secret_store import load_api_key
            key = load_api_key(c_dir, fallback_plain=raw_key)
        except Exception:
            key = raw_key
        if prov in ("gemini", "openai", "ollama") and (key or prov == "ollama"):
            return {
                "provider": prov,
                "key": key,
                "model": str(cfg.get("api_model", "")).strip(),
                "base_url": str(cfg.get("api_base_url", "")).strip(),
            }
    except Exception:
        pass
    return None


def _classify_figure_with_ai(pil_img: Image.Image, api_cfg: Optional[dict], cache_dir: Optional[Path] = None) -> Optional[dict]:
    """If an AI Vision API is configured, parses a figure crop into [TREE], [GRAPH], [ARRAY], or [TABLE]."""
    if not api_cfg:
        return None
    c_dir = Path(cache_dir).resolve() if cache_dir else (_default_workspace_dir() / ".cache")
    tmp_p = c_dir / "_tmp_pdf_diagram.png"
    try:
        from gui.api_helper import image_to_diagram_spec
        c_dir.mkdir(parents=True, exist_ok=True)
        pil_img.save(str(tmp_p))
        spec = image_to_diagram_spec(
            api_cfg["provider"],
            api_cfg.get("key", ""),
            api_cfg.get("model", ""),
            tmp_p,
            base_url=api_cfg.get("base_url", ""),
        ).strip()
        up = spec.upper()
        if "|" in spec and "\n" in spec:
            clean_t = "\n".join(ln for ln in spec.splitlines() if ln.strip() and "[TABLE]" not in ln.upper() and "[/TABLE]" not in ln.upper())
            return {"type": "diagram", "kind": "table", "data": clean_t}
        for tag_k in ("TREE", "GRAPH", "ARRAY"):
            if f"[{tag_k}:" in up:
                start = spec.find(":") + 1
                end = spec.rfind("]") if "]" in spec else len(spec)
                payload = spec[start:end].strip()
                if payload:
                    return {"type": "diagram", "kind": tag_k.lower(), "data": payload}
    except Exception:
        pass
    finally:
        tmp_p.unlink(missing_ok=True)
    return None


def _parse_aligned_table_block(block_lines: list) -> Optional[dict]:
    """Converts consecutive tab/multi-space separated lines into {'headers': ..., 'rows': ...}."""
    split_rows = []
    for raw_ln in block_lines:
        cols = [c.strip() for c in re.split(r"\t+| {3,}", raw_ln.strip()) if c.strip()]
        split_rows.append(cols)
    if not split_rows:
        return None
    ncols = len(split_rows[0])
    if not (2 <= ncols <= 7):
        return None
    if any(len(r) != ncols for r in split_rows):
        return None
    if max(len(c) for r in split_rows for c in r) > 40:
        return None
    return {"headers": split_rows[0], "rows": split_rows[1:]}


def _extract_edges_if_graph(line: str) -> Optional[str]:
    """Returns canonical 'A -> B (w), ...' string if line is strictly graph edge list notation."""
    clean = re.sub(r"^(?:Graph|Directed\s+Graph|Undirected\s+Graph|Edges?)\s*:\s*", "", line.strip(), flags=re.IGNORECASE)
    parts = [p.strip() for p in re.split(r"[,;]+", clean) if p.strip()]
    if not parts:
        return None
    edge_re = re.compile(r"^([A-Za-z0-9_]+)\s*(->|-->|=>|--)\s*([A-Za-z0-9_]+)(?:\s*(?:\(\s*([^)]+)\s*\)|:\s*([0-9]+(?:\.[0-9]+)?)))?$")
    parsed = []
    for p in parts:
        m = edge_re.match(p)
        if not m:
            return None
        u, op, v, w1, w2 = m.groups()
        norm_op = "--" if op == "--" else "->"
        w = (w1 or w2)
        parsed.append(f"{u} {norm_op} {v}" + (f" ({w})" if w else ""))
    return ", ".join(parsed) if parsed else None


def _try_parse_inline_tree_or_array(raw: str) -> Optional[dict]:
    """Recognizes inline nested BST/tree syntax ([50, [30, ...], [70, ...]]) or labeled Array syntax."""
    import ast
    s = raw.strip()
    m_arr = re.match(r"^(?:Array|1D\s*Array|List|Arr)\s*[:=]\s*(\[[^\]]+\])\s*$", s, re.IGNORECASE)
    if m_arr:
        return {"type": "diagram", "kind": "array", "data": m_arr.group(1).strip()}

    m_tree = re.match(r"^(?:(?:Tree|BST|Binary\s+Tree)\s*[:=]\s*)?(\[.+\])\s*$", s, re.IGNORECASE)
    if m_tree and "[" in m_tree.group(1)[1:]:
        candidate = m_tree.group(1).strip()
        try:
            parsed = ast.literal_eval(candidate)
            if isinstance(parsed, list) and len(parsed) in (2, 3) and any(isinstance(ch, list) or ch is None for ch in parsed[1:]):
                return {"type": "diagram", "kind": "tree", "data": candidate}
        except Exception:
            pass
    return None


def _parse_text_sequence_to_items(raw_lines: list, diagram_mode: str = "auto") -> list:
    """
    Converts raw text lines into structured items ('text', 'code', or 'diagram' specs)
    supporting fenced blocks, inline tags, Markdown tables, graph edge lists, trees, and aligned columns.
    """
    detect_diagrams = (diagram_mode != "off")
    items = []
    i = 0
    n = len(raw_lines)
    while i < n:
        raw_orig = raw_lines[i]
        raw = raw_orig.strip()
        if not raw:
            i += 1
            continue

        m_fence = re.match(r"^```\s*(tree|graph|table|array)\b", raw, re.IGNORECASE)
        if m_fence:
            kind = m_fence.group(1).lower()
            block = []
            i += 1
            while i < n and not raw_lines[i].strip().startswith("```"):
                block.append(raw_lines[i])
                i += 1
            i += 1
            payload = "\n".join(block).strip()
            if payload:
                if detect_diagrams:
                    items.append({"type": "diagram", "kind": kind, "data": payload})
                else:
                    for b_ln in block:
                        cl = _normalize_extracted_line(b_ln)
                        if cl:
                            items.append({"type": "text", "text": cl})
            continue

        if raw.startswith("```"):
            lang = raw[3:].strip()
            code_lines = []
            i += 1
            while i < n and not raw_lines[i].strip().startswith("```"):
                code_lines.append(raw_lines[i].rstrip())
                i += 1
            i += 1
            if any(ln.strip() for ln in code_lines):
                items.append({"type": "code", "lang": lang, "lines": code_lines})
            continue

        m_tag = re.match(r"^\[(TREE|GRAPH|TABLE|ARRAY):\s*(.+)\]$", raw, re.IGNORECASE)
        if m_tag:
            if detect_diagrams:
                items.append({"type": "diagram", "kind": m_tag.group(1).lower(), "data": m_tag.group(2).strip()})
            else:
                items.append({"type": "text", "text": _normalize_extracted_line(m_tag.group(2))})
            i += 1
            continue

        if detect_diagrams and raw.startswith("|") and "|" in raw[1:]:
            tbl_lines = []
            j = i
            while j < n and raw_lines[j].strip().startswith("|"):
                tbl_lines.append(raw_lines[j].strip())
                j += 1
            if len(tbl_lines) >= 2:
                items.append({"type": "diagram", "kind": "table", "data": "\n".join(tbl_lines)})
                i = j
                continue

        if detect_diagrams:
            norm_arrow_line = _normalize_extracted_line(raw)
            single_or_multi = _extract_edges_if_graph(norm_arrow_line)
            if single_or_multi:
                edges_accum = [single_or_multi]
                j = i + 1
                while j < n:
                    nxt = raw_lines[j].strip()
                    if not nxt:
                        break
                    nxt_edges = _extract_edges_if_graph(_normalize_extracted_line(nxt))
                    if not nxt_edges:
                        break
                    edges_accum.append(nxt_edges)
                    j += 1
                combined = ", ".join(edges_accum)
                edge_count = combined.count("->") + combined.count("--")
                has_prefix = bool(re.match(r"^(?:Graph|Directed|Undirected|Edges?)\s*:", raw, re.IGNORECASE))
                if edge_count >= 2 or (has_prefix and edge_count >= 1) or (diagram_mode == "force" and edge_count >= 1):
                    items.append({"type": "diagram", "kind": "graph", "data": combined})
                    i = j
                    continue

            inline_ta = _try_parse_inline_tree_or_array(raw)
            if inline_ta is not None:
                items.append(inline_ta)
                i += 1
                continue

            min_rows = 2 if diagram_mode == "force" else 3
            if "\t" in raw_orig or re.search(r" {3,}", raw):
                cand_lines = []
                j = i
                while j < n and raw_lines[j].strip() and ("\t" in raw_lines[j] or re.search(r" {3,}", raw_lines[j].strip())):
                    cand_lines.append(raw_lines[j])
                    j += 1
                if len(cand_lines) >= min_rows:
                    parsed_tbl = _parse_aligned_table_block(cand_lines)
                    if parsed_tbl is not None:
                        items.append({"type": "diagram", "kind": "table", "data": parsed_tbl})
                        i = j
                        continue

        if re.match(r"^(={3,}|-{3,}|_{3,}|\*{3,})$", raw):
            if (raw.startswith("=") or raw.startswith("-")) and items and items[-1]["type"] == "text" and len(items[-1]["text"]) <= 85:
                items[-1]["is_heading"] = True
            i += 1
            continue

        m_md_hdr = re.match(r"^#{1,4}\s+(.+)$", raw)
        is_md_hdr = bool(m_md_hdr)
        raw_clean_src = m_md_hdr.group(1) if m_md_hdr else raw
        clean = _normalize_extracted_line(raw_clean_src)
        if clean:
            item = {"type": "text", "text": clean}
            if is_md_hdr:
                item["is_heading"] = True
            items.append(item)
        i += 1
    return items


def _extract_docx_items(doc_path: Path, diagram_mode: str = "auto", api_config: Optional[dict] = None) -> list:
    """
    Extracts structured document items (paragraphs + embedded Word tables + diagram blocks/figures)
    in exact document order from a .docx file.
    """
    import io
    import xml.etree.ElementTree as ET
    import zipfile

    W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    A_NS = "{http://schemas.openxmlformats.org/drawingml/2006/main}"
    R_NS = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
    items = []

    with zipfile.ZipFile(str(doc_path)) as z:
        rel_map = {}
        if "word/_rels/document.xml.rels" in z.namelist():
            rels_xml = ET.fromstring(z.read("word/_rels/document.xml.rels"))
            for rel in rels_xml:
                rid = rel.attrib.get("Id")
                tgt = rel.attrib.get("Target", "")
                if rid and tgt:
                    rel_map[rid] = f"word/{tgt.lstrip('/')}" if not tgt.startswith("word/") else tgt

        abs_map = {}
        num_map = {}
        if "word/numbering.xml" in z.namelist():
            num_xml = ET.fromstring(z.read("word/numbering.xml"))
            for abs_n in num_xml.findall(W + "abstractNum"):
                aid = abs_n.attrib.get(W + "abstractNumId")
                lvl_formats = {}
                for lvl in abs_n.findall(W + "lvl"):
                    ilvl = lvl.attrib.get(W + "ilvl", "0")
                    nf = lvl.find(W + "numFmt")
                    lvl_formats[ilvl] = nf.attrib.get(W + "val", "bullet") if nf is not None else "bullet"
                abs_map[aid] = lvl_formats

            for n in num_xml.findall(W + "num"):
                nid = n.attrib.get(W + "numId")
                aid_el = n.find(W + "abstractNumId")
                if aid_el is not None:
                    num_map[nid] = abs_map.get(aid_el.attrib.get(W + "val"), {})

        doc_xml = ET.fromstring(z.read("word/document.xml"))
        body = doc_xml.find(W + "body")
        if body is None:
            return items

        list_counters = defaultdict(int)
        pending_lines = []

        def flush_pending():
            nonlocal pending_lines
            if pending_lines:
                items.extend(_parse_text_sequence_to_items(pending_lines, diagram_mode=diagram_mode))
                pending_lines = []

        for child in list(body):
            tag = child.tag.split("}")[-1]
            if tag == "p":
                chunks = []
                in_bold = False
                for r in child.findall(".//" + W + "r"):
                    r_txt = "".join(t.text or "" for t in r.findall(".//" + W + "t"))
                    if not r_txt:
                        continue
                    rPr = r.find(W + "rPr")
                    b_el = rPr.find(W + "b") if rPr is not None else None
                    is_b = (b_el is not None) and (b_el.attrib.get(W + "val", "1") not in ("0", "false", "False"))
                    if is_b and not in_bold:
                        chunks.append("**")
                        in_bold = True
                    elif not is_b and in_bold:
                        chunks.append("**")
                        in_bold = False
                    chunks.append(r_txt)
                if in_bold:
                    chunks.append("**")
                raw_text = "".join(chunks) if chunks else "".join(t.text or "" for t in child.findall(".//" + W + "t"))
                clean = _normalize_extracted_line(raw_text)

                if diagram_mode != "off":
                    blips = child.findall(".//" + A_NS + "blip")
                    for blip in blips:
                        embed_id = blip.attrib.get(R_NS + "embed")
                        media_path = rel_map.get(embed_id, "") if embed_id else ""
                        if media_path and media_path in z.namelist():
                            try:
                                pil_fig = Image.open(io.BytesIO(z.read(media_path))).convert("RGB")
                                if pil_fig.width >= 90 and pil_fig.height >= 60:
                                    flush_pending()
                                    ai_item = _classify_figure_with_ai(pil_fig, api_config)
                                    items.append(ai_item or {"type": "diagram", "kind": "sketch_crop", "data": pil_fig})
                            except Exception:
                                pass

                if not clean:
                    continue

                pPr = child.find(W + "pPr")
                pStyle = pPr.find(W + "pStyle") if pPr is not None else None
                if pStyle is not None and "heading" in (pStyle.attrib.get(W + "val", "").lower()):
                    if not clean.startswith("#"):
                        clean = f"## {clean}"

                numPr = pPr.find(W + "numPr") if pPr is not None else None
                if numPr is not None:
                    nid_el = numPr.find(W + "numId")
                    ilvl_el = numPr.find(W + "ilvl")
                    nid = nid_el.attrib.get(W + "val") if nid_el is not None else None
                    ilvl = ilvl_el.attrib.get(W + "val", "0") if ilvl_el is not None else "0"
                    fmt = num_map.get(nid, {}).get(ilvl, "bullet")

                    if fmt == "bullet":
                        if not clean.startswith("•"):
                            clean = f"• {clean}"
                    elif fmt == "decimal":
                        list_counters[(nid, ilvl)] += 1
                        idx_val = list_counters[(nid, ilvl)]
                        if not re.match(r"^\d+\.", clean):
                            clean = f"{idx_val}. {clean}"
                    elif fmt == "lowerLetter":
                        list_counters[(nid, ilvl)] += 1
                        idx_val = list_counters[(nid, ilvl)]
                        letter = chr(ord("a") + (idx_val - 1) % 26)
                        if not re.match(r"^[a-z]\.", clean):
                            clean = f"{letter}. {clean}"
                    elif fmt == "upperLetter":
                        list_counters[(nid, ilvl)] += 1
                        idx_val = list_counters[(nid, ilvl)]
                        letter = chr(ord("A") + (idx_val - 1) % 26)
                        if not re.match(r"^[A-Z]\.", clean):
                            clean = f"{letter}. {clean}"

                pending_lines.append(clean)

            elif tag == "tbl":
                flush_pending()
                tbl_rows = []
                for tr in child.findall(W + "tr"):
                    row_cells = []
                    for tc in tr.findall(W + "tc"):
                        cell_parts = []
                        for cp in tc.findall(".//" + W + "p"):
                            txt = _normalize_extracted_line("".join(t.text or "" for t in cp.findall(".//" + W + "t")))
                            if txt:
                                cell_parts.append(txt)
                        row_cells.append(" ".join(cell_parts))
                    if any(row_cells):
                        tbl_rows.append(row_cells)
                if tbl_rows:
                    if diagram_mode == "off":
                        for r_cells in tbl_rows:
                            items.append({"type": "text", "text": " · ".join(c for c in r_cells if c)})
                    else:
                        items.append({
                            "type": "diagram",
                            "kind": "table",
                            "data": {"headers": tbl_rows[0], "rows": tbl_rows[1:]},
                        })

        flush_pending()

    return items


def _rect_overlap_ratio(r1, r2) -> float:
    inter = r1 & r2
    if inter.is_empty:
        return 0.0
    area1 = max(1e-3, r1.get_area())
    area2 = max(1e-3, r2.get_area())
    return inter.get_area() / min(area1, area2)


def _merge_figure_rects(rects: list) -> list:
    merged = list(rects)
    changed = True
    while changed:
        changed = False
        out = []
        while merged:
            cur = merged.pop(0)
            i = 0
            while i < len(merged):
                other = merged[i]
                if not (cur & other).is_empty or _rect_overlap_ratio(cur, other) > 0.15:
                    cur = cur | other
                    merged.pop(i)
                    changed = True
                else:
                    i += 1
            out.append(cur)
        merged = out
    return merged


def _extract_grid_table_from_clip(page, fig_rect, pil_img: Image.Image) -> Optional[dict]:
    """Detects horizontal + vertical table lines in a PDF clip and maps PDF words into table cells."""
    try:
        arr = np.array(pil_img.convert("L"))
        inv = ((250 - arr) > 35).astype(np.uint8) * 255
        h_px, w_px = inv.shape
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(30, w_px // 5), 1))
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(20, h_px // 5)))
        h_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, hk)
        v_lines = cv2.morphologyEx(inv, cv2.MORPH_OPEN, vk)

        ys_proj = np.where(np.sum(h_lines > 0, axis=1) > w_px * 0.25)[0]
        xs_proj = np.where(np.sum(v_lines > 0, axis=0) > h_px * 0.25)[0]
        if len(ys_proj) < 3 or len(xs_proj) < 3:
            return None

        def cluster_coords(vals, tol=8):
            groups = []
            for v in vals:
                if not groups or v - groups[-1][-1] > tol:
                    groups.append([v])
                else:
                    groups[-1].append(v)
            return [int(np.mean(g)) for g in groups]

        row_ys = cluster_coords(ys_proj)
        col_xs = cluster_coords(xs_proj)
        if len(row_ys) < 3 or len(col_xs) < 3:
            return None

        words = page.get_text("words", clip=fig_rect)
        if not words:
            return None

        sx = w_px / max(1e-3, fig_rect.width)
        sy = h_px / max(1e-3, fig_rect.height)
        grid = [[[] for _ in range(len(col_xs) - 1)] for _ in range(len(row_ys) - 1)]
        for wx0, wy0, wx1, wy1, wtxt, *_ in words:
            cx = (0.5 * (wx0 + wx1) - fig_rect.x0) * sx
            cy = (0.5 * (wy0 + wy1) - fig_rect.y0) * sy
            ri = next((r for r in range(len(row_ys) - 1) if row_ys[r] <= cy <= row_ys[r + 1]), None)
            ci = next((c for c in range(len(col_xs) - 1) if col_xs[c] <= cx <= col_xs[c + 1]), None)
            if ri is not None and ci is not None:
                grid[ri][ci].append((wy0, wx0, wtxt))

        rows = []
        for r in grid:
            row_vals = [" ".join(w[2] for w in sorted(cell)) for cell in r]
            if any(row_vals):
                rows.append(row_vals)
        if len(rows) >= 2 and any(c for r in rows for c in r):
            return {"headers": rows[0], "rows": rows[1:]}
    except Exception:
        pass
    return None


def _extract_pdf_items(doc_path: Path, diagram_mode: str = "auto", api_config: Optional[dict] = None) -> list:
    """
    Extracts ordered text, tables (via PyMuPDF find_tables & aligned columns), inline graphs/trees/arrays,
    and embedded PDF vector/image diagrams from PDF documents.
    """
    fitz = _import_pymupdf()

    doc = fitz.open(str(doc_path))
    try:
        if diagram_mode == "off":
            raw_lines = []
            for page in doc:
                raw_lines.extend(page.get_text("text").split("\n"))
            return _parse_text_sequence_to_items(raw_lines, diagram_mode="off")

        all_items = []
        for page in doc:
            p_rect = page.rect
            p_area = max(1.0, p_rect.get_area())
            placed = []
            excluded_rects = []

            try:
                tab_finder = page.find_tables()
                for tab in tab_finder.tables:
                    raw_rows = tab.extract()
                    clean_rows = []
                    for r in raw_rows:
                        cr = [_normalize_extracted_line(str(c or "")) for c in r]
                        if any(cr):
                            clean_rows.append(cr)
                    if clean_rows:
                        max_cols = max(len(r) for r in clean_rows)
                        non_empty_cols = [
                            ci for ci in range(max_cols)
                            if any(ci < len(r) and r[ci] for r in clean_rows)
                        ]
                        if non_empty_cols:
                            clean_rows = [[r[ci] if ci < len(r) else "" for ci in non_empty_cols] for r in clean_rows]
                    if len(clean_rows) >= 2 and max(len(r) for r in clean_rows) >= 2:
                        tb = fitz.Rect(tab.bbox)
                        placed.append((tb.y0, tb.x0, {
                            "type": "diagram",
                            "kind": "table",
                            "data": {"headers": clean_rows[0], "rows": clean_rows[1:]},
                        }))
                        excluded_rects.append(fitz.Rect(tb.x0 - 4, tb.y0 - 4, tb.x1 + 4, tb.y1 + 4))
            except Exception:
                pass

            cand_rects = []
            try:
                for d_box in page.cluster_drawings():
                    r = fitz.Rect(d_box)
                    if r.width >= 70 and r.height >= 50 and r.get_area() < 0.85 * p_area:
                        if not any(_rect_overlap_ratio(r, er) > 0.45 for er in excluded_rects):
                            cand_rects.append(r)
            except Exception:
                pass

            try:
                for im_info in page.get_image_info(xrefs=False):
                    bbox = im_info.get("bbox")
                    if not bbox:
                        continue
                    r = fitz.Rect(bbox)
                    if r.width >= 75 and r.height >= 55 and r.get_area() < 0.85 * p_area:
                        if not any(_rect_overlap_ratio(r, er) > 0.45 for er in excluded_rects):
                            cand_rects.append(r)
            except Exception:
                pass

            for fig_r in _merge_figure_rects(cand_rects):
                clip_r = fitz.Rect(
                    max(p_rect.x0, fig_r.x0 - 8),
                    max(p_rect.y0, fig_r.y0 - 8),
                    min(p_rect.x1, fig_r.x1 + 8),
                    min(p_rect.y1, fig_r.y1 + 8),
                )
                try:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2), clip=clip_r)
                    pil_fig = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                except Exception:
                    continue

                item_fig = _classify_figure_with_ai(pil_fig, api_config)
                if item_fig is None:
                    grid_tbl = _extract_grid_table_from_clip(page, clip_r, pil_fig)
                    if grid_tbl is not None:
                        item_fig = {"type": "diagram", "kind": "table", "data": grid_tbl}
                    else:
                        gray_f = cv2.cvtColor(np.array(pil_fig), cv2.COLOR_RGB2GRAY)
                        paper_est = float(np.percentile(gray_f, 94))
                        ink_px = float(np.count_nonzero((paper_est - gray_f) > 30.0))
                        ratio = ink_px / max(1.0, float(gray_f.size))
                        if 0.006 <= ratio <= 0.55:
                            item_fig = {"type": "diagram", "kind": "sketch_crop", "data": pil_fig}

                if item_fig is not None:
                    placed.append((clip_r.y0, clip_r.x0, item_fig))
                    excluded_rects.append(clip_r)

            prose_chars = 0
            blocks = sorted(page.get_text("blocks"), key=lambda b: (round(b[1] / 6.0), b[0]))
            pending_block_lines = []
            pending_anchor = None

            def flush_block_lines():
                nonlocal pending_block_lines, pending_anchor
                if pending_block_lines and pending_anchor is not None:
                    ay, ax = pending_anchor
                    for parsed_it in _parse_text_sequence_to_items(pending_block_lines, diagram_mode=diagram_mode):
                        placed.append((ay, ax, parsed_it))
                        ay += 0.01
                pending_block_lines = []
                pending_anchor = None

            for blk in blocks:
                if len(blk) < 5 or blk[6] != 0:
                    continue
                br = fitz.Rect(blk[:4])
                if any(_rect_overlap_ratio(br, er) > 0.50 for er in excluded_rects):
                    continue
                b_lines = [ln for ln in str(blk[4]).split("\n") if ln.strip()]
                if not b_lines:
                    continue
                if pending_anchor is not None and any(pending_anchor[0] < er.y0 < br.y0 for er in excluded_rects):
                    flush_block_lines()
                prose_chars += sum(len(ln.strip()) for ln in b_lines)
                if pending_anchor is None:
                    pending_anchor = (br.y0, br.x0)
                pending_block_lines.extend(b_lines)

            flush_block_lines()

            if prose_chars < 20 and not placed and (diagram_mode == "force" or api_config):
                inset = fitz.Rect(
                    p_rect.x0 + p_rect.width * 0.04,
                    p_rect.y0 + p_rect.height * 0.04,
                    p_rect.x1 - p_rect.width * 0.04,
                    p_rect.y1 - p_rect.height * 0.04,
                )
                try:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), clip=inset)
                    pil_pg = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    ai_it = _classify_figure_with_ai(pil_pg, api_config)
                    if ai_it is not None:
                        placed.append((inset.y0, inset.x0, ai_it))
                    elif diagram_mode == "force":
                        placed.append((inset.y0, inset.x0, {"type": "diagram", "kind": "sketch_crop", "data": pil_pg}))
                except Exception:
                    pass

            placed.sort(key=lambda pair: (pair[0], pair[1]))
            all_items.extend(it for _, _, it in placed)

        return all_items
    finally:
        doc.close()


def extract_document_items(doc_path: Path, diagram_mode: str = "auto", api_config: Optional[dict] = None) -> list:
    """
    Extracts structured items ('text', 'code', and inline 'diagram') from DOCX, PDF, TXT, or MD.
    """
    doc_path = Path(doc_path)
    suffix = doc_path.suffix.lower()
    if api_config is None and diagram_mode != "off":
        api_config = _load_gui_api_config()
    if suffix == ".docx":
        return _extract_docx_items(doc_path, diagram_mode=diagram_mode, api_config=api_config)
    elif suffix == ".pdf":
        return _extract_pdf_items(doc_path, diagram_mode=diagram_mode, api_config=api_config)
    else:
        with open(doc_path, "r", encoding="utf-8", errors="replace") as f:
            content = f.read().replace("\r\n", "\n")
        return _parse_text_sequence_to_items(content.split("\n"), diagram_mode=diagram_mode)


def extract_content_lines(doc_path: Path) -> list:
    """Backward-compatible wrapper returning extracted text lines cleanly."""
    return [it["text"] for it in extract_document_items(doc_path) if it["type"] == "text"]
