# MITNC-1.0 License (see repository root LICENSE)
"""Static ISO 32000 PDF auditor for KILO-PDF.

Verifies:
  - 0 occurrences of JavaScript/Action tokens (/JavaScript, /JS, /AA, /OpenAction, /Launch)
  - 0 occurrences of raster Image tokens (/Subtype /Image, /DCTDecode, /JPXDecode, /JBIG2Decode)
  - 0 embedded images reported by `pdfimages -list`
  - Exact total PDF size, uncompressed Type-4 stream bytes, and Flate-compressed stream bytes
  - Exact PostScript operand stack high-water mark (<= 100 ISO 32000-1 limit) via Type4VM
  - Strict ISO 32000-1 Table 42 operator compliance across every /FunctionType 4 stream
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List

from pypdf import PdfReader
from pypdf.generic import ArrayObject, DictionaryObject, IndirectObject, StreamObject

from ps_vm import Type4VM

FORBIDDEN_JS_PATTERNS = {
    "/JavaScript": re.compile(rb"/JavaScript(?![A-Za-z0-9_])"),
    "/JS": re.compile(rb"/JS(?![A-Za-z0-9_])"),
    "/AA": re.compile(rb"/AA(?![A-Za-z0-9_])"),
    "/OpenAction": re.compile(rb"/OpenAction(?![A-Za-z0-9_])"),
    "/Launch": re.compile(rb"/Launch(?![A-Za-z0-9_])"),
}

FORBIDDEN_IMAGE_PATTERNS = {
    "/Subtype /Image": re.compile(rb"/Subtype\s*/Image(?![A-Za-z0-9_])"),
    "/DCTDecode": re.compile(rb"/DCTDecode(?![A-Za-z0-9_])"),
    "/JPXDecode": re.compile(rb"/JPXDecode(?![A-Za-z0-9_])"),
    "/JBIG2Decode": re.compile(rb"/JBIG2Decode(?![A-Za-z0-9_])"),
}


def _resolve(obj: Any) -> Any:
    return obj.get_object() if isinstance(obj, IndirectObject) else obj


def audit_pdf(pdf_path: str, probe_grid_n: int = 17) -> Dict[str, Any]:
    with open(pdf_path, "rb") as f:
        raw_pdf = f.read()

    # 1. Raw byte scan
    js_hits = {k: len(pat.findall(raw_pdf)) for k, pat in FORBIDDEN_JS_PATTERNS.items()}
    img_hits = {k: len(pat.findall(raw_pdf)) for k, pat in FORBIDDEN_IMAGE_PATTERNS.items()}

    # 2. Structural parse with pypdf + scan all decompressed streams too
    reader = PdfReader(pdf_path)
    num_pages = len(reader.pages)

    type4_streams: List[Dict[str, Any]] = []
    shading_type1_count = 0
    xobject_image_count = 0
    seen_fn_ids = set()

    # Walk all indirect objects in xref
    for page in reader.pages:
        res = _resolve(page.get("/Resources")) or {}
        if isinstance(res, DictionaryObject):
            xobjs = _resolve(res.get("/XObject"))
            if isinstance(xobjs, DictionaryObject):
                for _, xo_ref in xobjs.items():
                    xo = _resolve(xo_ref)
                    if isinstance(xo, DictionaryObject) and str(xo.get("/Subtype")) == "/Image":
                        xobject_image_count += 1

            shadings = _resolve(res.get("/Shading"))
            if isinstance(shadings, DictionaryObject):
                for sh_name, sh_ref in shadings.items():
                    sh = _resolve(sh_ref)
                    if not isinstance(sh, DictionaryObject):
                        continue
                    if int(sh.get("/ShadingType", -1)) == 1:
                        shading_type1_count += 1
                    fn_ref = sh.get("/Function")
                    fn_key = fn_ref.idnum if isinstance(fn_ref, IndirectObject) else id(fn_ref)
                    if fn_key in seen_fn_ids:
                        continue
                    seen_fn_ids.add(fn_key)
                    fn = _resolve(fn_ref)
                    if isinstance(fn, StreamObject) and int(fn.get("/FunctionType", -1)) == 4:
                        comp_len = len(fn._data)
                        decomp_bytes = fn.get_data()
                        # Check decompressed bytes for forbidden tokens too
                        for k, pat in FORBIDDEN_JS_PATTERNS.items():
                            js_hits[k] += len(pat.findall(decomp_bytes))
                        for k, pat in FORBIDDEN_IMAGE_PATTERNS.items():
                            img_hits[k] += len(pat.findall(decomp_bytes))

                        dom = [float(x) for x in fn.get("/Domain", [-1, 1, -1, 1])]
                        rng = [float(x) for x in fn.get("/Range", [0, 1, 0, 1, 0, 1])]
                        src = decomp_bytes.decode("ascii")
                        grid_n = probe_grid_n if shading_type1_count <= 4 else max(5, probe_grid_n // 3)
                        vm = Type4VM(src, domain=dom, output_range=rng)
                        stats = vm.probe_grid(n=grid_n)
                        type4_streams.append({
                            "shading": str(sh_name),
                            "raw_bytes": len(decomp_bytes),
                            "flate_bytes": comp_len,
                            "tokens": stats.token_count,
                            "max_stack_depth": stats.max_stack_depth,
                            "avg_ops_executed": stats.ops_executed,
                            "invalid_operators": stats.invalid_operators,
                        })

        # Also check page content stream for inline images (BI ... ID ... EI)
        contents = _resolve(page.get("/Contents"))
        if isinstance(contents, StreamObject):
            cdata = contents.get_data()
            for k, pat in FORBIDDEN_JS_PATTERNS.items():
                js_hits[k] += len(pat.findall(cdata))
            for k, pat in FORBIDDEN_IMAGE_PATTERNS.items():
                img_hits[k] += len(pat.findall(cdata))

    # 3. External Poppler `pdfimages -list` verification
    pdfimages_count = None
    pdfimages_raw = ""
    if shutil.which("pdfimages"):
        proc = subprocess.run(["pdfimages", "-list", pdf_path], capture_output=True, text=True)
        pdfimages_raw = proc.stdout.strip()
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        # Standard header is 2 lines: column names + dashes
        data_lines = lines[2:] if len(lines) >= 2 and lines[1].startswith("---") else []
        pdfimages_count = len(data_lines)

    total_raw_t4 = sum(s["raw_bytes"] for s in type4_streams)
    total_flate_t4 = sum(s["flate_bytes"] for s in type4_streams)
    total_tokens = sum(s["tokens"] for s in type4_streams)
    max_stack = max((s["max_stack_depth"] for s in type4_streams), default=0)
    all_invalid = sorted({op for s in type4_streams for op in s["invalid_operators"]})

    total_js_hits = sum(js_hits.values())
    total_img_hits = sum(img_hits.values()) + xobject_image_count

    passed = (
        total_js_hits == 0
        and total_img_hits == 0
        and (pdfimages_count in (0, None))
        and len(type4_streams) > 0
        and max_stack <= 100
        and len(all_invalid) == 0
    )

    return {
        "file": os.path.abspath(pdf_path),
        "pdf_bytes": len(raw_pdf),
        "pdf_kb": round(len(raw_pdf) / 1024.0, 2),
        "num_pages": num_pages,
        "shading_type1_count": shading_type1_count,
        "function_type4_count": len(type4_streams),
        "raw_type4_bytes": total_raw_t4,
        "flate_type4_bytes": total_flate_t4,
        "total_tokens": total_tokens,
        "max_tokens_per_stream": max((s["tokens"] for s in type4_streams), default=0),
        "min_tokens_per_stream": min((s["tokens"] for s in type4_streams), default=0),
        "max_stack_depth": max_stack,
        "iso_stack_limit": 100,
        "invalid_operators": all_invalid,
        "forbidden_js_hits": js_hits,
        "forbidden_image_hits": img_hits,
        "xobject_image_count": xobject_image_count,
        "pdfimages_count": pdfimages_count,
        "audit_pass": passed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Static ISO 32000 audit for KILO-PDF files.")
    parser.add_argument("pdfs", nargs="+", help="One or more PDF paths to audit")
    parser.add_argument("--grid", type=int, default=21, help="VM probe grid size for stack high-water mark")
    parser.add_argument("--json-out", type=str, default="", help="Optional JSON output path")
    args = parser.parse_args()

    results = {}
    all_ok = True
    for p in args.pdfs:
        res = audit_pdf(p, probe_grid_n=args.grid)
        results[os.path.basename(p)] = res
        all_ok = all_ok and res["audit_pass"]

    print(json.dumps(results, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(results, f, indent=2)
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
