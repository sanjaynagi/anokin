"""Post-process Pandoc-generated DOCX files to match docs/coloured-template.typ.

Applies:
  - A4 page size (210 x 297 mm) and 2.0 cm left/right, 1.6 cm top/bottom margins
  - Continuous Word/Google Docs line numbers (suppressed on title, authors, headings,
    figures, captions, and tables)
  - Matching colour palette (#17476b title, #1f6fa8 H1, #3a7ca5 H2) and Georgia font
  - Full-width, content-proportioned tables with horizontal academic rules, shaded
    bold headers, compact padding, cantSplit rows, and keep-with-next titles
  - Images scaled cleanly to fit the 16.8 cm usable width (max height 20 cm), centered
    and kept with their captions
  - Centered muted page-number footer

Usage: python3 docs/style_docx.py docs/manuscript.docx [docs/supplement.docx ...]
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
CT_NS = "http://schemas.openxmlformats.org/package/2006/content-types"
REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

W = f"{{{W_NS}}}"
WP = f"{{{WP_NS}}}"
A = f"{{{A_NS}}}"

# Register common OOXML namespaces so ET preserves clean prefixes
for prefix, uri in [
    ("w", W_NS),
    ("r", R_NS),
    ("wp", WP_NS),
    ("a", A_NS),
    ("pic", PIC_NS),
    ("m", "http://schemas.openxmlformats.org/officeDocument/2006/math"),
    ("o", "urn:schemas-microsoft-com:office:office"),
    ("v", "urn:schemas-microsoft-com:vml"),
    ("w10", "urn:schemas-microsoft-com:office:word"),
    ("mc", "http://schemas.openxmlformats.org/markup-compatibility/2006"),
    ("w14", "http://schemas.microsoft.com/office/word/2010/wordml"),
    ("w15", "http://schemas.microsoft.com/office/word/2012/wordml"),
    ("wps", "http://schemas.microsoft.com/office/word/2010/wordprocessingShape"),
    ("wpg", "http://schemas.microsoft.com/office/word/2010/wordprocessingGroup"),
    ("wne", "http://schemas.microsoft.com/office/word/2006/wordml"),
    ("sl", "http://schemas.openxmlformats.org/schemaLibrary/2006/main"),
    ("wp14", "http://schemas.microsoft.com/office/word/2010/wordprocessingDrawing"),
]:
    ET.register_namespace(prefix, uri)

FONT_SERIF = "Georgia"
FONT_MONO = "Menlo"
COL_TITLE = "17476b"
COL_H1 = "1f6fa8"
COL_H2 = "3a7ca5"
COL_BODY = "1a1a1a"
COL_MUTED = "4b5563"
COL_RULE = "cbd5e1"
COL_HDR_BG = "eef4f8"

# A4: 210 x 297 mm; margins: L/R 2.0 cm, T/B 1.6 cm -> content width = 17.0 cm = 9638 twips
PAGE_W_TW = 11906
PAGE_H_TW = 16838
MAR_LR_TW = 1134   # 2.0 cm
MAR_TB_TW = 907    # 1.6 cm
CONTENT_W_TW = PAGE_W_TW - 2 * MAR_LR_TW  # 9638 twips (17.0 cm)
MAX_IMG_W_EMU = int(16.6 * 360000)        # 16.6 cm
MAX_IMG_H_EMU = int(19.5 * 360000)        # 19.5 cm


def el(tag: str, attrib: dict[str, str] | None = None, text: str | None = None) -> ET.Element:
    e = ET.Element(tag, attrib or {})
    if text is not None:
        e.text = text
    return e


def get_or_add(parent: ET.Element, tag: str) -> ET.Element:
    child = parent.find(tag)
    if child is None:
        child = ET.SubElement(parent, tag)
    return child


def set_rpr_font(rpr: ET.Element, font: str, size_half_pt: int | None = None,
                 color: str | None = None, bold: bool | None = None) -> None:
    rf = get_or_add(rpr, f"{W}rFonts")
    for k in ("ascii", "hAnsi", "cs", "eastAsia"):
        rf.set(f"{W}{k}", font)
    if size_half_pt is not None:
        get_or_add(rpr, f"{W}sz").set(f"{W}val", str(size_half_pt))
        get_or_add(rpr, f"{W}szCs").set(f"{W}val", str(size_half_pt))
    if color is not None:
        get_or_add(rpr, f"{W}color").set(f"{W}val", color)
    if bold is True:
        get_or_add(rpr, f"{W}b")
        get_or_add(rpr, f"{W}bCs")
    elif bold is False:
        for t in (f"{W}b", f"{W}bCs"):
            c = rpr.find(t)
            if c is not None:
                rpr.remove(c)


def set_ppr_spacing(ppr: ET.Element, before: int | None = None, after: int | None = None,
                    line: int | None = None, line_rule: str = "auto") -> None:
    sp = get_or_add(ppr, f"{W}spacing")
    if before is not None:
        sp.set(f"{W}before", str(before))
    if after is not None:
        sp.set(f"{W}after", str(after))
    if line is not None:
        sp.set(f"{W}line", str(line))
        sp.set(f"{W}lineRule", line_rule)


def suppress_line_nums(ppr: ET.Element) -> None:
    if ppr.find(f"{W}suppressLineNumbers") is None:
        ET.SubElement(ppr, f"{W}suppressLineNumbers")


def para_text(p: ET.Element) -> str:
    return "".join(t.text or "" for t in p.iter(f"{W}t")).strip()


def style_styles_xml(data: bytes) -> bytes:
    root = ET.fromstring(data)

    # Doc defaults: Georgia 9.5pt, dark charcoal, clean line spacing
    dd = get_or_add(root, f"{W}docDefaults")
    rpr_def = get_or_add(get_or_add(dd, f"{W}rPrDefault"), f"{W}rPr")
    set_rpr_font(rpr_def, FONT_SERIF, size_half_pt=19, color=COL_BODY)
    rf_def = rpr_def.find(f"{W}rFonts")
    if rf_def is not None:
        for attr in (f"{W}asciiTheme", f"{W}hAnsiTheme", f"{W}cstheme", f"{W}eastAsiaTheme"):
            rf_def.attrib.pop(attr, None)
    ppr_def = get_or_add(get_or_add(dd, f"{W}pPrDefault"), f"{W}pPr")
    set_ppr_spacing(ppr_def, before=0, after=100, line=276)

    style_specs = {
        "Normal": dict(font=FONT_SERIF, sz=19, color=COL_BODY, bold=False, before=0, after=100, line=276, jc="both"),
        "BodyText": dict(font=FONT_SERIF, sz=19, color=COL_BODY, bold=False, before=0, after=100, line=276, jc="both"),
        "FirstParagraph": dict(font=FONT_SERIF, sz=19, color=COL_BODY, bold=False, before=0, after=100, line=276, jc="both"),
        "Title": dict(font=FONT_SERIF, sz=30, color=COL_TITLE, bold=True, before=60, after=160, line=260, jc="center", noln=True, knext=True),
        "Subtitle": dict(font=FONT_SERIF, sz=22, color=COL_H1, bold=True, before=0, after=120, line=260, jc="center", noln=True, knext=True),
        "Author": dict(font=FONT_SERIF, sz=18, color=COL_MUTED, bold=False, before=0, after=180, line=260, jc="center", noln=True),
        "Heading1": dict(font=FONT_SERIF, sz=25, color=COL_H1, bold=True, before=300, after=100, line=250, jc="left", noln=True, knext=True),
        "Heading2": dict(font=FONT_SERIF, sz=21, color=COL_H2, bold=True, before=220, after=70, line=250, jc="left", noln=True, knext=True),
        "Heading3": dict(font=FONT_SERIF, sz=19, color=COL_TITLE, bold=True, before=160, after=50, line=250, jc="left", noln=True, knext=True),
        "ImageCaption": dict(font=FONT_SERIF, sz=17, color=COL_MUTED, bold=False, before=60, after=180, line=240, jc="left", noln=True),
        "Caption": dict(font=FONT_SERIF, sz=17, color=COL_MUTED, bold=False, before=60, after=180, line=240, jc="left", noln=True),
        "TableCaption": dict(font=FONT_SERIF, sz=18, color=COL_TITLE, bold=True, before=160, after=60, line=240, jc="left", noln=True, knext=True),
        "Compact": dict(font=FONT_SERIF, sz=17, color=COL_BODY, bold=False, before=20, after=30, line=230, jc="left"),
        "VerbatimChar": dict(font=FONT_MONO, sz=16, color="334155"),
        "SourceCode": dict(font=FONT_MONO, sz=16, color="334155"),
        "Hyperlink": dict(color=COL_H1),
    }

    for st in root.findall(f"{W}style"):
        sid = st.get(f"{W}styleId", "")
        if sid not in style_specs:
            continue
        spec = style_specs[sid]
        rpr = get_or_add(st, f"{W}rPr")
        if "font" in spec:
            set_rpr_font(rpr, spec["font"], spec.get("sz"), spec.get("color"), spec.get("bold"))
        elif "color" in spec:
            get_or_add(rpr, f"{W}color").set(f"{W}val", spec["color"])
        # Remove distracting theme colour overrides
        col_el = rpr.find(f"{W}color")
        if col_el is not None and "color" in spec:
            for attr in (f"{W}themeColor", f"{W}themeTint", f"{W}themeShade"):
                col_el.attrib.pop(attr, None)
        rf_el = rpr.find(f"{W}rFonts")
        if rf_el is not None and "font" in spec:
            for attr in (f"{W}asciiTheme", f"{W}hAnsiTheme", f"{W}cstheme", f"{W}eastAsiaTheme"):
                rf_el.attrib.pop(attr, None)

        if st.get(f"{W}type") == "paragraph":
            ppr = get_or_add(st, f"{W}pPr")
            set_ppr_spacing(ppr, spec.get("before"), spec.get("after"), spec.get("line"))
            if "jc" in spec:
                get_or_add(ppr, f"{W}jc").set(f"{W}val", spec["jc"])
            if spec.get("noln"):
                suppress_line_nums(ppr)
            if spec.get("knext"):
                get_or_add(ppr, f"{W}keepNext")
            # Remove unwanted bottom borders on Title/Heading styles
            pbdr = ppr.find(f"{W}pBdr")
            if pbdr is not None and sid in ("Title", "Subtitle", "Heading1", "Heading2"):
                ppr.remove(pbdr)
            # Remove blanket italics on captions so only species/stats italics stand out
            if sid in ("ImageCaption", "Caption", "TableCaption"):
                for itag in (f"{W}i", f"{W}iCs"):
                    iel = rpr.find(itag)
                    if iel is not None:
                        rpr.remove(iel)

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def set_table_borders(tbl_pr: ET.Element) -> None:
    old = tbl_pr.find(f"{W}tblBorders")
    if old is not None:
        tbl_pr.remove(old)
    borders = ET.SubElement(tbl_pr, f"{W}tblBorders")
    ET.SubElement(borders, f"{W}top", {f"{W}val": "single", f"{W}sz": "10", f"{W}space": "0", f"{W}color": COL_TITLE})
    ET.SubElement(borders, f"{W}bottom", {f"{W}val": "single", f"{W}sz": "10", f"{W}space": "0", f"{W}color": COL_TITLE})
    ET.SubElement(borders, f"{W}insideH", {f"{W}val": "single", f"{W}sz": "4", f"{W}space": "0", f"{W}color": COL_RULE})
    for side in ("left", "right", "insideV"):
        ET.SubElement(borders, f"{W}{side}", {f"{W}val": "none", f"{W}sz": "0", f"{W}space": "0", f"{W}color": "auto"})


def style_table(tbl: ET.Element) -> None:
    rows = tbl.findall(f"{W}tr")
    if not rows:
        return
    ncols = max(len(r.findall(f"{W}tc")) for r in rows)
    if ncols == 0:
        return

    # Content-weighted column widths summing to CONTENT_W_TW
    col_lens = [6.0] * ncols
    for r_idx, row in enumerate(rows):
        for c_idx, tc in enumerate(row.findall(f"{W}tc")):
            txt = " ".join(para_text(p) for p in tc.findall(f"{W}p"))
            # Weight longest word + moderate weight for total length
            words = txt.split() or [""]
            score = max(min(len(txt), 42) * 0.65, min(max(len(w) for w in words), 18) * 1.15)
            # Header words shouldn't wrap terribly either
            if r_idx == 0:
                score = max(score, min(len(txt), 28) * 0.8)
            if c_idx == 0:
                score = max(score, 15.0)
            col_lens[c_idx] = max(col_lens[c_idx], score)

    total = sum(col_lens)
    widths = [max(560, int(CONTENT_W_TW * w / total)) for w in col_lens]
    # Re-adjust last/widest column so sum equals CONTENT_W_TW exactly
    diff = CONTENT_W_TW - sum(widths)
    widest = max(range(ncols), key=lambda i: widths[i])
    widths[widest] += diff

    tbl_pr = get_or_add(tbl, f"{W}tblPr")
    tbl_w = get_or_add(tbl_pr, f"{W}tblW")
    tbl_w.set(f"{W}w", str(CONTENT_W_TW))
    tbl_w.set(f"{W}type", "dxa")
    tbl_lay = get_or_add(tbl_pr, f"{W}tblLayout")
    tbl_lay.set(f"{W}type", "fixed")
    set_table_borders(tbl_pr)

    cm = get_or_add(tbl_pr, f"{W}tblCellMar")
    for side, val in [("top", "55"), ("bottom", "55"), ("left", "70"), ("right", "70")]:
        get_or_add(cm, f"{W}{side}").set(f"{W}w", val)
        get_or_add(cm, f"{W}{side}").set(f"{W}type", "dxa")

    grid = tbl.find(f"{W}tblGrid")
    if grid is not None:
        grid.clear()
    else:
        grid = ET.Element(f"{W}tblGrid")
        tbl.insert(1, grid)
    for w in widths:
        ET.SubElement(grid, f"{W}gridCol", {f"{W}w": str(w)})

    # Slightly tighter font for wide tables (7-8+ columns)
    font_sz = 15 if ncols >= 7 else 16

    for r_idx, row in enumerate(rows):
        tr_pr = get_or_add(row, f"{W}trPr")
        get_or_add(tr_pr, f"{W}cantSplit")
        if r_idx == 0:
            get_or_add(tr_pr, f"{W}tblHeader").set(f"{W}val", "on")

        for c_idx, tc in enumerate(row.findall(f"{W}tc")):
            tc_pr = get_or_add(tc, f"{W}tcPr")
            tc_w = get_or_add(tc_pr, f"{W}tcW")
            tc_w.set(f"{W}w", str(widths[c_idx]))
            tc_w.set(f"{W}type", "dxa")
            get_or_add(tc_pr, f"{W}vAlign").set(f"{W}val", "center" if r_idx == 0 else "top")

            if r_idx == 0:
                shd = get_or_add(tc_pr, f"{W}shd")
                shd.set(f"{W}val", "clear")
                shd.set(f"{W}color", "auto")
                shd.set(f"{W}fill", COL_HDR_BG)
                # Slightly thicker rule beneath header row
                tc_bdr = get_or_add(tc_pr, f"{W}tcBorders")
                get_or_add(tc_bdr, f"{W}bottom").attrib.update({
                    f"{W}val": "single", f"{W}sz": "8", f"{W}space": "0", f"{W}color": COL_H1,
                })

            for p in tc.findall(f"{W}p"):
                ppr = get_or_add(p, f"{W}pPr")
                suppress_line_nums(ppr)
                get_or_add(ppr, f"{W}jc").set(f"{W}val", "left")
                set_ppr_spacing(ppr, before=10, after=10, line=220)
                for r in p.findall(f"{W}r"):
                    rpr = get_or_add(r, f"{W}rPr")
                    set_rpr_font(
                        rpr, FONT_SERIF, size_half_pt=font_sz,
                        color=COL_TITLE if r_idx == 0 else COL_BODY,
                        bold=True if r_idx == 0 else None,
                    )


def scale_drawing(p: ET.Element) -> bool:
    drawings = list(p.iter(f"{W}drawing"))
    if not drawings:
        return False
    for d in drawings:
        ext = d.find(f".//{WP}extent")
        if ext is None:
            continue
        cx = int(ext.get("cx", "0"))
        cy = int(ext.get("cy", "0"))
        if cx <= 0 or cy <= 0:
            continue
        scale = min(MAX_IMG_W_EMU / cx, MAX_IMG_H_EMU / cy)
        ncx, ncy = int(cx * scale), int(cy * scale)
        ext.set("cx", str(ncx))
        ext.set("cy", str(ncy))
        # Update inner a:xfrm/a:ext too so Word & LibreOffice agree
        for aext in d.iter(f"{A}ext"):
            aext.set("cx", str(ncx))
            aext.set("cy", str(ncy))
    return True


def make_footer_xml() -> bytes:
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="{W_NS}">
  <w:p>
    <w:pPr>
      <w:jc w:val="center"/>
      <w:suppressLineNumbers/>
      <w:spacing w:before="0" w:after="0"/>
    </w:pPr>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="{FONT_SERIF}" w:hAnsi="{FONT_SERIF}" w:cs="{FONT_SERIF}"/>
        <w:color w:val="{COL_MUTED}"/>
        <w:sz w:val="16"/><w:szCs w:val="16"/>
      </w:rPr>
      <w:fldChar w:fldCharType="begin"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="{FONT_SERIF}" w:hAnsi="{FONT_SERIF}" w:cs="{FONT_SERIF}"/>
        <w:color w:val="{COL_MUTED}"/>
        <w:sz w:val="16"/><w:szCs w:val="16"/>
      </w:rPr>
      <w:instrText xml:space="preserve"> PAGE </w:instrText>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="{FONT_SERIF}" w:hAnsi="{FONT_SERIF}" w:cs="{FONT_SERIF}"/>
        <w:color w:val="{COL_MUTED}"/>
        <w:sz w:val="16"/><w:szCs w:val="16"/>
      </w:rPr>
      <w:fldChar w:fldCharType="separate"/>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="{FONT_SERIF}" w:hAnsi="{FONT_SERIF}" w:cs="{FONT_SERIF}"/>
        <w:color w:val="{COL_MUTED}"/>
        <w:sz w:val="16"/><w:szCs w:val="16"/>
      </w:rPr>
      <w:t>1</w:t>
    </w:r>
    <w:r>
      <w:rPr>
        <w:rFonts w:ascii="{FONT_SERIF}" w:hAnsi="{FONT_SERIF}" w:cs="{FONT_SERIF}"/>
        <w:color w:val="{COL_MUTED}"/>
        <w:sz w:val="16"/><w:szCs w:val="16"/>
      </w:rPr>
      <w:fldChar w:fldCharType="end"/>
    </w:r>
  </w:p>
</w:ftr>'''.encode("utf-8")


def style_document_xml(data: bytes, footer_rid: str) -> bytes:
    root = ET.fromstring(data)
    body = root.find(f"{W}body")
    children = list(body)

    for idx, ch in enumerate(children):
        if ch.tag == f"{W}tbl":
            style_table(ch)
            # Keep preceding Table title paragraph attached to table & suppress line numbers
            if idx > 0 and children[idx - 1].tag == f"{W}p":
                prev = children[idx - 1]
                pt = para_text(prev)
                if pt.startswith(("Table ", "Supplementary Table ")):
                    ppr = get_or_add(prev, f"{W}pPr")
                    get_or_add(ppr, f"{W}keepNext")
                    suppress_line_nums(ppr)
                    set_ppr_spacing(ppr, before=200, after=60, line=235)
                    get_or_add(ppr, f"{W}jc").set(f"{W}val", "left")
        elif ch.tag == f"{W}p":
            txt = para_text(ch)
            ppr = get_or_add(ch, f"{W}pPr")
            ps = ppr.find(f"{W}pStyle")
            sname = ps.get(f"{W}val", "") if ps is not None else ""

            if scale_drawing(ch):
                suppress_line_nums(ppr)
                get_or_add(ppr, f"{W}jc").set(f"{W}val", "center")
                get_or_add(ppr, f"{W}keepNext")
                set_ppr_spacing(ppr, before=180, after=60)
            elif sname in ("ImageCaption", "Caption") or txt.startswith(("Figure ", "Supplementary Figure ")):
                suppress_line_nums(ppr)
                get_or_add(ppr, f"{W}jc").set(f"{W}val", "left")
                set_ppr_spacing(ppr, before=40, after=180, line=235)
                for r in ch.findall(f"{W}r"):
                    set_rpr_font(get_or_add(r, f"{W}rPr"), FONT_SERIF, size_half_pt=17, color=COL_MUTED)
            elif txt.startswith("Note:") and idx > 0 and children[idx - 1].tag == f"{W}tbl":
                suppress_line_nums(ppr)
                get_or_add(ppr, f"{W}jc").set(f"{W}val", "left")
                set_ppr_spacing(ppr, before=40, after=160, line=225)
                for r in ch.findall(f"{W}r"):
                    set_rpr_font(get_or_add(r, f"{W}rPr"), FONT_SERIF, size_half_pt=16, color=COL_MUTED)
            elif txt.startswith(("^1^", "1 Kenya", "2 Department", "* Corresponding")) or (
                idx <= 5 and ("Kenya Medical Research Institute" in txt or "Liverpool School of Tropical Medicine" in txt or "Corresponding author:" in txt)
            ):
                suppress_line_nums(ppr)
                get_or_add(ppr, f"{W}jc").set(f"{W}val", "center")
                set_ppr_spacing(ppr, before=0, after=40, line=230)
                for r in ch.findall(f"{W}r"):
                    set_rpr_font(get_or_add(r, f"{W}rPr"), FONT_SERIF, size_half_pt=16, color=COL_MUTED)
            elif sname == "Author":
                suppress_line_nums(ppr)
                get_or_add(ppr, f"{W}jc").set(f"{W}val", "center")
                set_ppr_spacing(ppr, before=40, after=100, line=245)
            elif sname == "Title":
                suppress_line_nums(ppr)
                get_or_add(ppr, f"{W}jc").set(f"{W}val", "center")
                set_ppr_spacing(ppr, before=0, after=140, line=260)

    # Page setup, footer reference, and continuous line numbers in sectPr (OOXML schema order!)
    sect = body.find(f"{W}sectPr")
    if sect is None:
        sect = ET.SubElement(body, f"{W}sectPr")
    for tag in (f"{W}footerReference", f"{W}pgSz", f"{W}pgMar", f"{W}lnNumType"):
        for old in list(sect.findall(tag)):
            sect.remove(old)

    existing_children = list(sect)
    sect.clear()
    sect.append(el(f"{W}footerReference", {f"{W}type": "default", f"{{{R_NS}}}id": footer_rid}))
    for old_ch in existing_children:
        if old_ch.tag == f"{W}footnotePr":
            sect.append(old_ch)
    sect.append(el(f"{W}pgSz", {f"{W}w": str(PAGE_W_TW), f"{W}h": str(PAGE_H_TW)}))
    sect.append(el(f"{W}pgMar", {
        f"{W}top": str(MAR_TB_TW), f"{W}right": str(MAR_LR_TW),
        f"{W}bottom": str(MAR_TB_TW + 180), f"{W}left": str(MAR_LR_TW),
        f"{W}header": "450", f"{W}footer": "450", f"{W}gutter": "0",
    }))
    sect.append(el(f"{W}lnNumType", {
        f"{W}countBy": "1", f"{W}restart": "continuous", f"{W}distance": "220",
    }))
    for old_ch in existing_children:
        if old_ch.tag not in (f"{W}footnotePr", f"{W}footerReference", f"{W}pgSz", f"{W}pgMar", f"{W}lnNumType"):
            sect.append(old_ch)

    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def add_footer_registration(rels_data: bytes, ct_data: bytes) -> tuple[bytes, bytes, str]:
    ET.register_namespace("", REL_NS)
    rels = ET.fromstring(rels_data)
    existing_ids = {r.get("Id", "") for r in rels}
    n = 1
    while f"rIdFtr{n}" in existing_ids:
        n += 1
    rid = f"rIdFtr{n}"
    ET.SubElement(rels, f"{{{REL_NS}}}Relationship", {
        "Id": rid,
        "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer",
        "Target": "footer1.xml",
    })
    rels_out = ET.tostring(rels, encoding="utf-8", xml_declaration=True)

    ET.register_namespace("", CT_NS)
    ct = ET.fromstring(ct_data)
    if not any(e.get("PartName") == "/word/footer1.xml" for e in ct):
        ET.SubElement(ct, f"{{{CT_NS}}}Override", {
            "PartName": "/word/footer1.xml",
            "ContentType": "application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml",
        })
    ct_out = ET.tostring(ct, encoding="utf-8", xml_declaration=True)
    return rels_out, ct_out, rid


def process_docx(path: Path) -> None:
    with zipfile.ZipFile(path, "r") as zin:
        items = {name: zin.read(name) for name in zin.namelist()}

    rels_b, ct_b, footer_rid = add_footer_registration(
        items["word/_rels/document.xml.rels"], items["[Content_Types].xml"]
    )
    items["word/_rels/document.xml.rels"] = rels_b
    items["[Content_Types].xml"] = ct_b
    items["word/footer1.xml"] = make_footer_xml()
    items["word/styles.xml"] = style_styles_xml(items["word/styles.xml"])
    items["word/document.xml"] = style_document_xml(items["word/document.xml"], footer_rid)

    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".docx", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for name, data in items.items():
                zout.writestr(name, data)
        shutil.move(str(tmp_path), str(path))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
    print(f"Styled {path}")


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        process_docx(Path(arg))
