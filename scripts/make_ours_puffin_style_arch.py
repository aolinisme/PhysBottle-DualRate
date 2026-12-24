"""Refined Puffin-Style (ICLR/CVPR Restraint Palette) Architecture Diagram for PhysBottle-DualRate:
  - Strict Puffin color discipline:
      * ALL arrows: crisp black (#1A1A1A)
      * ALL text-bearing module boxes & pill badges: sleek Puffin light gray (#DCDCDC / #E5E7EB) with crisp black text (#111111)
      * ALL section headers & captions: clean black/charcoal (#111111)
      * ONLY the rounded token squares & soft trapezoid attention/flow fans carry gentle pastel accents!
  - Fixed all 3 user-marked spots:
      1. Smooth, spacious black rounded connector from Panel 2 g_fused cleanly into PhysBottle-Adapter (zero cramping on border/text)
      2. Replaced blurry Matplotlib 3D sphere with an infinitely sharp pure-vector SVG 3D S^2 globe (soft radial lighting + crisp vectors)
      3. Symmetrical black downward arrows connecting Panel 3 gray boxes cleanly down to Aerial & KITTI outputs!

Outputs all 4 synchronized formats (Vector SVG, Vector PDF, 300-DPI HD PNG, and 100% Editable Draw.io).
"""
import base64
import html
import math
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).parent
ASSETS = ROOT / "drawio_assets"
ASSETS.mkdir(exist_ok=True)
OUT_DIR = ROOT / "paper_figures_vector"
OUT_DIR.mkdir(exist_ok=True)
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")


def b64_uri(path: Path, mime: str, drawio_mode: bool = False) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime},{b64}" if drawio_mode else f"data:{mime};base64,{b64}"


def build_crisp_vector_s2_sphere_svg() -> Path:
    """Create a mathematically exact, textbook-grade pure-vector SVG 3D unit sphere S^2
    using true 3D orthographic projection (azimuth=32 deg, elev=20 deg):
      - Right-handed 3D coordinate axes (x, y, z): subtle translucent shafts inside the glass
        sphere (0 -> 1) and crisp darker solid shafts outside (1 -> 1.34) for true 3D depth!
      - Exact projected equator (solid front / dashed back) & subtle meridian
      - Exact unit-length 3D vectors g_pred, g_vlm, and g_fused = slerp(g_pred, g_vlm, 0.62)
        with generous 2D length (0.79-0.89 R), strictly on the front hemisphere, well clear of z-axis!
      - Proper mathematical subscripts strictly OUTSIDE the sphere boundary (zero overlap)!
    """
    cx, cy, R = 132.0, 142.0, 69.0
    az = math.radians(32.0)
    el = math.radians(20.0)

    # Orthonormal camera screen basis in 3D world (x, y, z)
    e_u = np.array([-math.sin(az), math.cos(az), 0.0])
    e_v = np.array([-math.cos(az) * math.sin(el), -math.sin(az) * math.sin(el), math.cos(el)])
    e_d = np.array([math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)])

    def proj(x, y, z):
        p = np.array([x, y, z], dtype=float)
        u = float(np.dot(p, e_u))
        v = float(np.dot(p, e_v))
        depth = float(np.dot(p, e_d))
        return cx + R * u, cy - R * v, depth

    def path_from_3d(pts_3d):
        pts2 = [proj(*p) for p in pts_3d]
        return "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts2)

    # Exact projected equator split cleanly into front (depth >= 0) and back (depth < 0)
    ts_eq = np.linspace(0, 2 * np.pi, 180)
    eq_front, eq_back = [], []
    cur_f, cur_b = [], []
    for t in ts_eq:
        px, py, dp = proj(math.cos(t), math.sin(t), 0.0)
        if dp >= 0:
            cur_f.append((px, py))
            if cur_b:
                eq_back.append(cur_b); cur_b = []
        else:
            cur_b.append((px, py))
            if cur_f:
                eq_front.append(cur_f); cur_f = []
    if cur_f: eq_front.append(cur_f)
    if cur_b: eq_back.append(cur_b)

    def segs_to_svg(segs, stroke, sw, dash=""):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out = []
        for s in segs:
            if len(s) >= 2:
                d = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in s)
                out.append(f'<path d="{d}" fill="none" stroke="{stroke}" stroke-width="{sw}"{da}/>')
        return "\n  ".join(out)

    # Subtle meridian in x-z plane (front/back)
    mer_f, mer_b = [], []
    cf, cb = [], []
    for t in ts_eq:
        px, py, dp = proj(math.cos(t), 0.0, math.sin(t))
        if dp >= 0:
            cf.append((px, py))
            if cb: mer_b.append(cb); cb = []
        else:
            cb.append((px, py))
            if cf: mer_f.append(cf); cf = []
    if cf: mer_f.append(cf)
    if cb: mer_b.append(cb)

    # Construct mathematically exact 3D unit vectors on the front upper hemisphere
    # (projected 2D length 0.79-0.89 R, depth > 0.45, cleanly separated from +z axis!)
    def unit_from_uv(u, v):
        d = math.sqrt(max(1e-6, 1.0 - u * u - v * v))
        vec = u * e_u + v * e_v + d * e_d
        return vec / np.linalg.norm(vec)

    g_pred = unit_from_uv(-0.58, 0.66)
    g_vlm = unit_from_uv(0.76, 0.46)
    # Exact spherical linear interpolation (geodesic great-circle arc on S^2!)
    omega = math.acos(float(np.clip(np.dot(g_pred, g_vlm), -1.0, 1.0)))
    def slerp(t):
        return (math.sin((1 - t) * omega) * g_pred + math.sin(t * omega) * g_vlm) / math.sin(omega)
    g_fused = slerp(0.62)
    arc_pts = [slerp(t) for t in np.linspace(0.0, 1.0, 36)]
    arc_d = path_from_3d(arc_pts)

    # Shorten arrow shafts slightly (0.91) so sharp arrowheads land right at the surface dot!
    def vec_line(v, col, mid, sw=2.3):
        x0, y0, _ = proj(0, 0, 0)
        xt, yt, _ = proj(*(v * 0.91))
        xs, ys, _ = proj(*v)
        return (
            f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{xt:.1f}" y2="{yt:.1f}" stroke="{col}" stroke-width="{sw}" stroke-linecap="round" marker-end="url(#{mid})"/>\n  '
            f'<circle cx="{xs:.1f}" cy="{ys:.1f}" r="3.1" fill="{col}" stroke="#FFFFFF" stroke-width="0.9"/>'
        )

    # Right-handed 3D axes split at unit sphere surface (inner subtle + outer crisp)
    o_pt = proj(0, 0, 0)
    ux1, ux2 = proj(1.0, 0, 0), proj(1.92, 0, 0)
    uy1, uy2 = proj(0, 1.0, 0), proj(0, 1.34, 0)
    uz1, uz2 = proj(0, 0, 1.0), proj(0, 0, 1.34)

    def axis_svg(p1, p2):
        return (
            f'<line x1="{o_pt[0]:.1f}" y1="{o_pt[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}" stroke="#78909C" stroke-width="1.1" stroke-opacity="0.72"/>\n  '
            f'<line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" stroke="#455A64" stroke-width="1.3" marker-end="url(#aAxis)"/>'
        )

    p_pr = proj(*g_pred); p_vl = proj(*g_vlm); p_fu = proj(*g_fused)

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="264" height="264" viewBox="0 0 264 264">
  <defs>
    <radialGradient id="sphereGrad" cx="36%" cy="30%" r="70%">
      <stop offset="0%" stop-color="#FFFFFF"/>
      <stop offset="56%" stop-color="#EEF5F5"/>
      <stop offset="100%" stop-color="#D4E4E3"/>
    </radialGradient>
    <marker id="aAxis" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="4.8" markerHeight="4.8" orient="auto">
      <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#455A64"/>
    </marker>
    <marker id="aOrg" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M 0 1.3 L 9.5 5 L 0 8.7 z" fill="#E65100"/>
    </marker>
    <marker id="aBlu" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M 0 1.3 L 9.5 5 L 0 8.7 z" fill="#1565C0"/>
    </marker>
    <marker id="aGrn" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.0" markerHeight="5.0" orient="auto">
      <path d="M 0 1.3 L 9.5 5 L 0 8.7 z" fill="#1B5E20"/>
    </marker>
  </defs>
  <rect width="264" height="264" fill="#FFFFFF"/>
  <!-- 3D Shaded Unit Sphere -->
  <circle cx="{cx:.1f}" cy="{cy:.1f}" r="{R:.1f}" fill="url(#sphereGrad)" stroke="#78909C" stroke-width="1.45"/>
  <!-- Back hidden arcs (dashed) -->
  {segs_to_svg(eq_back, "#90A4AE", 1.05, "3.2,3.2")}
  {segs_to_svg(mer_b, "#B0BEC5", 0.85, "2.8,3.2")}
  <!-- Subtle front meridian & solid front equator -->
  {segs_to_svg(mer_f, "#B0BEC5", 0.9, "")}
  {segs_to_svg(eq_front, "#607D8B", 1.3, "")}
  <!-- Right-handed 3D Coordinate Axes (x, y, z) -->
  {axis_svg(ux1, ux2)}
  {axis_svg(uy1, uy2)}
  {axis_svg(uz1, uz2)}
  <text x="{ux2[0]-10:.1f}" y="{ux2[1]+10:.1f}" font-family="Times New Roman, serif" font-size="14.5" font-style="italic" font-weight="bold" fill="#455A64">x</text>
  <text x="{uy2[0]+5:.1f}" y="{uy2[1]+6:.1f}" font-family="Times New Roman, serif" font-size="14.5" font-style="italic" font-weight="bold" fill="#455A64">y</text>
  <text x="{uz2[0]-13:.1f}" y="{uz2[1]+2:.1f}" font-family="Times New Roman, serif" font-size="14.5" font-style="italic" font-weight="bold" fill="#455A64">z</text>
  <!-- Origin dot -->
  <circle cx="{o_pt[0]:.1f}" cy="{o_pt[1]:.1f}" r="3.0" fill="#263238"/>
  <!-- Exact spherical geodesic great-circle arc on S^2 -->
  <path d="{arc_d}" fill="none" stroke="#1A1A1A" stroke-width="1.65" stroke-dasharray="3.5,2.5"/>
  <!-- Exact unit-length gravity vectors -->
  {vec_line(g_pred, "#E65100", "aOrg", 2.3)}
  {vec_line(g_vlm, "#1565C0", "aBlu", 2.3)}
  {vec_line(g_fused, "#1B5E20", "aGrn", 2.6)}
  <!-- Clean mathematical subscript labels strictly OUTSIDE sphere rim & clear of z-axis -->
  <text x="74" y="84" font-family="Arial, Helvetica, sans-serif" font-size="14.5" font-weight="bold" fill="#E65100" text-anchor="end">g<tspan dy="3.5" font-size="10">pred</tspan></text>
  <text x="163" y="68" font-family="Arial, Helvetica, sans-serif" font-size="14.5" font-weight="bold" fill="#1B5E20" text-anchor="start">g<tspan dy="3.5" font-size="10">fused</tspan></text>
  <text x="200" y="103" font-family="Arial, Helvetica, sans-serif" font-size="14.5" font-weight="bold" fill="#1565C0" text-anchor="start">g<tspan dy="3.5" font-size="10">vlm</tspan></text>
  <text x="{cx+37:.1f}" y="{cy+45:.1f}" font-family="Times New Roman, serif" font-size="16" font-style="italic" font-weight="bold" fill="#546E7A">S²</text>
</svg>"""
    out = ASSETS / "ours_s2_sphere.svg"
    out.write_text(svg, encoding="utf-8")
    return out


def build_svg_and_drawio():
    s2_svg_path = build_crisp_vector_s2_sphere_svg()

    W, H = 1260, 520

    u_img_svg = b64_uri(ASSETS / "aerial_image.png", "image/png", False)
    u_cam_svg = b64_uri(ASSETS / "cam_params_left.svg", "image/svg+xml", False)
    u_fl_svg = b64_uri(ASSETS / "ours_flow_2x2.png", "image/png", False)
    u_s2_svg = b64_uri(s2_svg_path, "image/svg+xml", False)
    u_aer_svg = b64_uri(ASSETS / "ours_aerial_out.png", "image/png", False)
    u_kit_svg = b64_uri(ASSETS / "ours_kitti_out.png", "image/png", False)

    u_img_dio = b64_uri(ASSETS / "aerial_image.png", "image/png", True)
    u_cam_dio = b64_uri(ASSETS / "cam_params_left.svg", "image/svg+xml", True)
    u_fl_dio = b64_uri(ASSETS / "ours_flow_2x2.png", "image/png", True)
    u_s2_dio = b64_uri(s2_svg_path, "image/svg+xml", True)
    u_aer_dio = b64_uri(ASSETS / "ours_aerial_out.png", "image/png", True)
    u_kit_dio = b64_uri(ASSETS / "ours_kitti_out.png", "image/png", True)

    els = [f'<rect x="0" y="0" width="{W}" height="{H}" fill="#FFFFFF"/>']

    # Synchronized 1:1 Draw.io XML tree
    mxfile = ET.Element("mxfile", host="app.diagrams.net", type="device")
    diag = ET.SubElement(mxfile, "diagram", id="ours-puffin-refined", name="PhysBottle-DualRate (Refined Puffin Style)")
    model = ET.SubElement(
        diag, "mxGraphModel",
        dx="1300", dy="580", grid="1", gridSize="5", guides="1", tooltips="1",
        connect="1", arrows="1", fold="1", page="1", pageScale="1",
        pageWidth=str(W + 20), pageHeight=str(H + 20), math="0", shadow="0",
    )
    droot = ET.SubElement(model, "root")
    ET.SubElement(droot, "mxCell", id="0")
    ET.SubElement(droot, "mxCell", id="1", parent="0")
    cid = [10]

    def nid():
        cid[0] += 1
        return str(cid[0])

    def dbox(x, y, w, h, val, style):
        i = nid()
        c = ET.SubElement(droot, "mxCell", id=i, value=val, style=style, vertex="1", parent="1")
        ET.SubElement(c, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h), **{"as": "geometry"})
        return i

    def fmt_svg(s: str) -> str:
        t = html.escape(s)
        for base, sub in [("g", "vlm"), ("R", "eff"), ("g", "fused"), ("g", "ref"), ("ρ", "vert")]:
            t = t.replace(f"{base}_{sub}", f'{base}<tspan baseline-shift="sub" font-size="72%">{sub}</tspan>')
        return t

    def fmt_dio(s: str) -> str:
        t = s.replace("\n", "<br/>")
        for base, sub in [("g", "vlm"), ("R", "eff"), ("g", "fused"), ("g", "ref"), ("ρ", "vert")]:
            t = t.replace(f"{base}_{sub}", f"{base}<sub>{sub}</sub>")
        return t

    def rrect(x, y, w, h, fill, stroke="none", sw=1.2, rx=8, dash="", label="", fsize=10.5, fcol="#111111", fbold=False, fitalic=False):
        da = f' stroke-dasharray="{dash}"' if dash else ""
        els.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" ry="{rx}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{da}/>')
        if label:
            txt(x + w / 2, y + h / 2, label, size=fsize, color=fcol, weight="bold" if fbold else "normal", style="italic" if fitalic else "normal", add_dio=False)
        arc = int(min(50, max(6, round(rx * 100.0 / max(1, min(w, h))))))
        st = f"rounded=1;whiteSpace=wrap;html=1;arcSize={arc};fillColor={fill};strokeColor={stroke};strokeWidth={sw};fontFamily=Arial;fontSize={fsize};fontColor={fcol};"
        if dash:
            st += f"dashed=1;dashPattern={dash.replace(',', ' ')};"
        if fbold:
            st += "fontStyle=1;"
        elif fitalic:
            st += "fontStyle=2;"
        dbox(x, y, w, h, fmt_dio(label), st)

    def txt(x, y, s, size=10.5, color="#111111", weight="normal", style="normal", anchor="middle", add_dio=True, w_dio=160, h_dio=24):
        lines = s.split("\n")
        if len(lines) == 1:
            els.append(f'<text x="{x}" y="{y}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="{weight}" font-style="{style}" fill="{color}" text-anchor="{anchor}" dominant-baseline="central">{fmt_svg(s)}</text>')
        else:
            lh = size * 1.25
            y0 = y - (len(lines) - 1) * lh / 2.0
            for idx, ln in enumerate(lines):
                els.append(f'<text x="{x}" y="{y0 + idx*lh:.1f}" font-family="Arial, Helvetica, sans-serif" font-size="{size}" font-weight="{weight}" font-style="{style}" fill="{color}" text-anchor="{anchor}" dominant-baseline="central">{fmt_svg(ln)}</text>')
        if add_dio:
            fs = 1 if weight == "bold" else (2 if style == "italic" else 0)
            st = f"text;html=1;align={anchor if anchor != 'middle' else 'center'};verticalAlign=middle;strokeColor=none;fillColor=none;fontFamily=Arial;fontSize={size};fontColor={color};fontStyle={fs};"
            dbox(x - w_dio / 2, y - h_dio / 2, w_dio, h_dio, fmt_dio(s), st)

    def tok_group(x0, y0, n, fill, stroke, dashed=False, w=24, h=28, gap=6):
        dash = "4,3" if dashed else ""
        for k in range(n):
            rrect(x0 + k * (w + gap), y0, w, h, fill, stroke, sw=1.5, rx=5, dash=dash)

    def poly_fan(pts, fill, opacity=0.50):
        pstr = " ".join(f"{x},{y}" for x, y in pts)
        els.append(f'<polygon points="{pstr}" fill="{fill}" fill-opacity="{opacity}"/>')
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x0, y0, ww, hh = min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)
        rel = " ".join(f"{p[0]-x0},{p[1]-y0}" for p in pts)
        fsvg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{ww}" height="{hh}" viewBox="0 0 {ww} {hh}"><polygon points="{rel}" fill="{fill}" fill-opacity="{opacity}"/></svg>'
        uri = "data:image/svg+xml," + base64.b64encode(fsvg.encode()).decode("ascii")
        dbox(x0, y0, ww, hh, "", f"shape=image;imageAspect=0;aspect=fixed;image={uri};")

    def img_item(x, y, w, h, uri_svg, uri_dio):
        els.append(f'<image x="{x}" y="{y}" width="{w}" height="{h}" href="{uri_svg}" preserveAspectRatio="xMidYMid meet"/>')
        dbox(x, y, w, h, "", f"shape=image;verticalLabelPosition=bottom;verticalAlign=top;imageAspect=0;aspect=fixed;image={uri_dio};")

    # ALL arrows strictly crisp black (#1A1A1A)!
    BLK = "#1A1A1A"

    def line_arrow(x1, y1, x2, y2, sw=1.5, dashed=False):
        da = ' stroke-dasharray="5,3"' if dashed else ""
        els.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{BLK}" stroke-width="{sw}"{da} marker-end="url(#arr_blk)"/>')
        i = nid()
        st = f"endArrow=classic;endFill=1;html=1;strokeColor={BLK};strokeWidth={sw};" + ("dashed=1;dashPattern=5 3;" if dashed else "")
        c = ET.SubElement(droot, "mxCell", id=i, value="", style=st, edge="1", parent="1")
        g = ET.SubElement(c, "mxGeometry", relative="1", **{"as": "geometry"})
        ET.SubElement(g, "mxPoint", x=str(x1), y=str(y1), **{"as": "sourcePoint"})
        ET.SubElement(g, "mxPoint", x=str(x2), y=str(y2), **{"as": "targetPoint"})

    def rounded_path_arrow(pts, r=8, sw=1.5, dashed=False):
        """Draw crisp orthogonal path with smooth rounded corners (SVG Q bends) in pure black."""
        d_parts = [f"M {pts[0][0]},{pts[0][1]}"]
        for k in range(1, len(pts) - 1):
            p0, p1, p2 = pts[k - 1], pts[k], pts[k + 1]
            v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
            v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
            l1, l2 = math.hypot(v1x, v1y), math.hypot(v2x, v2y)
            rr = min(r, l1 / 2.2, l2 / 2.2)
            ax, ay = p1[0] - rr * v1x / l1, p1[1] - rr * v1y / l1
            bx, by = p1[0] + rr * v2x / l2, p1[1] + rr * v2y / l2
            d_parts.append(f"L {ax:.1f},{ay:.1f} Q {p1[0]},{p1[1]} {bx:.1f},{by:.1f}")
        d_parts.append(f"L {pts[-1][0]},{pts[-1][1]}")
        da = ' stroke-dasharray="5,3"' if dashed else ""
        els.append(f'<path d="{" ".join(d_parts)}" fill="none" stroke="{BLK}" stroke-width="{sw}"{da} marker-end="url(#arr_blk)"/>')

        i = nid()
        st = f"edgeStyle=orthogonalEdgeStyle;rounded=1;endArrow=classic;endFill=1;html=1;strokeColor={BLK};strokeWidth={sw};" + ("dashed=1;dashPattern=5 3;" if dashed else "")
        c = ET.SubElement(droot, "mxCell", id=i, value="", style=st, edge="1", parent="1")
        g = ET.SubElement(c, "mxGeometry", relative="1", **{"as": "geometry"})
        ET.SubElement(g, "mxPoint", x=str(pts[0][0]), y=str(pts[0][1]), **{"as": "sourcePoint"})
        ET.SubElement(g, "mxPoint", x=str(pts[-1][0]), y=str(pts[-1][1]), **{"as": "targetPoint"})
        if len(pts) > 2:
            arr = ET.SubElement(g, "Array", **{"as": "points"})
            for px, py in pts[1:-1]:
                ET.SubElement(arr, "mxPoint", x=str(px), y=str(py))

    # Puffin sleek neutral gray style for ALL text-bearing boxes & pill labels!
    GRAY_BOX = "#DCDCDC"
    GRAY_LIGHT = "#E6E8EC"
    GRAY_STROKE = "#BDBDBD"

    # =========================================================================
    # SECTION TITLES (Clean black/charcoal Puffin aesthetic)
    # =========================================================================
    txt(201, 16, "Low-Rate Physical Bottleneck (0.25–2 Hz)", size=13.5, weight="bold", color="#111111", w_dio=340)
    txt(620, 16, "High-Rate Motion & S²-AKF Fusion (20–30 Hz)", size=13.5, weight="bold", color="#111111", w_dio=360)
    txt(1055, 16, "Refinement & Edge Distillation (Ours)", size=13.5, weight="bold", color="#111111", w_dio=320)

    # 3 Balanced Puffin-Style Light-Gray Rounded Outer Containers (generous 24px gap between Panel 2 & 3!)
    rrect(10, 62, 382, 282, "none", "#B0B0B0", sw=1.25, rx=16)
    rrect(410, 62, 418, 282, "none", "#B0B0B0", sw=1.25, rx=16)
    rrect(854, 62, 396, 282, "none", "#B0B0B0", sw=1.25, rx=16)

    # =========================================================================
    # PANEL 1: Low-Rate Physical Bottleneck (x=10..392)
    # =========================================================================
    poly_fan([(260, 148), (350, 148), (374, 166), (26, 166)], "#F3B6F0", 0.50)
    poly_fan([(26, 192), (374, 192), (374, 208), (26, 208)], "#F3B6F0", 0.42)

    txt(305, 106, "2-DoF Physical Bottleneck", size=10.2, weight="bold", color="#111111", w_dio=150)
    txt(305, 91, "Unit Gravity g_vlm & R_eff", size=8.8, color="#444444", w_dio=155)
    tok_group(264, 118, 3, "#8FD98F", "#2E7D32", w=24, h=28, gap=6)

    # Gray Engine Bar
    rrect(26, 166, 348, 26, GRAY_BOX, "none", rx=8, label="Puffin-World-Caption LLM (1.66B · Frozen)", fsize=11, fbold=True, fcol="#111111")

    # Pastel Token Row
    tok_group(28, 208, 3, "#E89AE8", "#9C27B0", w=23, h=28, gap=5)
    txt(68, 248, "Prompt Tokens", size=10, color="#111111", w_dio=90)

    tok_group(140, 208, 3, "#FBC29E", "#E67E22", w=23, h=28, gap=5)
    txt(180, 248, "Image Tokens", size=10, color="#111111", w_dio=90)

    tok_group(264, 208, 3, "#C5CAE9", "#3F51B5", dashed=True, w=23, h=28, gap=5)
    txt(304, 250, "Zero-GT Gate Cues\n(vFoV · ρ_vert · NIS)", size=9.2, color="#222222", w_dio=115, h_dio=28)

    # Gray Tokenizer / Encoder Row (ALL Puffin gray fill + black text!)
    rrect(24, 288, 88, 30, GRAY_BOX, "none", rx=7, label="Text Tokenizer", fsize=10, fcol="#111111")
    rrect(126, 284, 108, 38, GRAY_BOX, "none", rx=7, label="C-RADIOv3-H\nVision Encoder", fsize=10, fcol="#111111")
    rrect(248, 284, 114, 38, GRAY_BOX, "none", rx=7, label="Confidence Gating\n→ Covariance R_eff", fsize=9.5, fcol="#111111")

    line_arrow(68, 288, 68, 259)
    line_arrow(180, 284, 180, 259)
    line_arrow(305, 284, 305, 266)

    # Bottom Gallery for Panel 1
    rrect(16, 368, 106, 62, "#FFFFFF", "#222222", sw=1.2, rx=7,
          label="Predict absolute\ncamera Roll, Pitch,\nand vertical FoV.", fsize=8.8, fcol="#111111", fitalic=True)
    rrect(16, 438, 106, 36, GRAY_LIGHT, "#666666", sw=1.0, rx=7, dash="4,3",
          label="× Diffusion Branch\nPruned (No Gen.)", fsize=8.4, fbold=True, fcol="#111111")
    line_arrow(68, 368, 68, 321)

    img_item(136, 374, 88, 88, u_img_svg, u_img_dio)
    txt(180, 478, "Undistorted Frame\n(Pinhole Remap)", size=9.8, color="#111111", w_dio=110, h_dio=26)
    line_arrow(180, 374, 180, 325)

    img_item(246, 360, 120, 110, u_cam_svg, u_cam_dio)
    txt(306, 484, "Explicit Camera Physics\n(Roll · Pitch · vFoV)", size=9.6, color="#111111", w_dio=130, h_dio=26)
    line_arrow(305, 360, 305, 325)

    # =========================================================================
    # PANEL 2: High-Rate Motion & S^2-AKF Manifold Fusion (x=410..828)
    # =========================================================================
    poly_fan([(448, 148), (558, 148), (594, 166), (426, 166)], "#FAD0B4", 0.52)
    poly_fan([(426, 192), (594, 192), (594, 208), (426, 208)], "#FAD0B4", 0.42)
    poly_fan([(676, 148), (770, 148), (810, 166), (608, 166)], "#B2DFDB", 0.56)
    poly_fan([(608, 192), (810, 192), (810, 208), (608, 208)], "#B2DFDB", 0.44)

    # Top Outputs of Panel 2
    txt(502, 106, "6-Axis Instant Dynamics", size=10.0, weight="bold", color="#111111", w_dio=150)
    txt(502, 91, "Gyro ω & Accel f (Pure Flow)", size=8.8, color="#444444", w_dio=155)
    tok_group(460, 118, 3, "#FBC29E", "#E65100", w=24, h=28, gap=6)

    txt(722, 106, "Drift-Free Gravity g_fused", size=10.2, weight="bold", color="#111111", w_dio=155)
    txt(722, 91, "Immune to High-G Accel", size=8.8, color="#444444", w_dio=145)
    tok_group(680, 118, 3, "#80CBC4", "#00695C", w=24, h=28, gap=6)

    # Gray Engine Bars
    rrect(426, 166, 168, 26, GRAY_BOX, "none", rx=8, label="Causal Flow-TCN (316K)", fsize=10.5, fbold=True, fcol="#111111")
    rrect(608, 166, 204, 26, GRAY_BOX, "none", rx=8, label="S²-AKF Manifold Filter", fsize=10.8, fbold=True, fcol="#111111")
    line_arrow(594, 179, 606, 179, sw=1.6)

    # Pastel Token Row
    tok_group(436, 208, 3, "#FFE0B2", "#EF6C00", w=23, h=28, gap=5)
    txt(476, 248, "33-d Flow (32+dt)", size=9.5, color="#111111", w_dio=102)

    tok_group(524, 208, 2, "#FFE082", "#F57F17", dashed=True, w=23, h=28, gap=5)
    txt(550, 250, "or MEMS\nReal Gyro", size=9.2, color="#222222", w_dio=70, h_dio=26)

    tok_group(626, 208, 3, "#B2DFDB", "#00796B", w=23, h=28, gap=5)
    txt(666, 250, "Propagation\nRot(-ω·dt)·g", size=9.2, color="#222222", w_dio=88, h_dio=26)

    tok_group(726, 208, 3, "#A5D6A7", "#2E7D32", w=23, h=28, gap=5)
    txt(766, 250, "Adaptive Update\nK = P⁻/(P⁻+R_eff)", size=9.2, color="#222222", w_dio=104, h_dio=26)

    # Gray Operator Boxes (ALL Puffin gray + black text!)
    rrect(428, 284, 150, 38, GRAY_BOX, "none", rx=7, label="2×2 Zoned Farneback\n(2.65 ms · 378 FPS)", fsize=9.5, fcol="#111111")
    rrect(616, 284, 192, 38, GRAY_BOX, "none", rx=7, label="Closed-Form S² Manifold\n(P50 0.076 ms · Zero Params)", fsize=9.5, fcol="#111111")

    line_arrow(503, 284, 503, 260)
    line_arrow(712, 284, 712, 265)

    # Bottom Gallery for Panel 2 (Real 2x2 Flow + Brand-New Pure-Vector 3D S^2 Globe!)
    img_item(457, 368, 92, 92, u_fl_svg, u_fl_dio)
    txt(503, 478, "2×2 Zoned Optical Flow\n(Appearance-Invariant)", size=9.8, color="#111111", w_dio=135, h_dio=26)
    line_arrow(503, 368, 503, 325)

    img_item(655, 362, 114, 114, u_s2_svg, u_s2_dio)
    txt(712, 486, "3D Unit Sphere S²\n(Gravity Manifold)", size=9.8, color="#111111", w_dio=125, h_dio=26)
    line_arrow(712, 362, 712, 325)

    # =========================================================================
    # PANEL 3: Refinement & Edge Distillation (x=854..1250)
    # =========================================================================
    poly_fan([(896, 148), (988, 148), (1034, 166), (874, 166)], "#E1BEE7", 0.54)
    poly_fan([(874, 192), (1034, 192), (1034, 208), (874, 208)], "#E1BEE7", 0.44)
    poly_fan([(1086, 148), (1180, 148), (1232, 166), (1048, 166)], "#BCE4FA", 0.54)
    poly_fan([(1048, 192), (1232, 192), (1232, 208), (1048, 208)], "#BCE4FA", 0.44)

    # Top outputs of Panel 3
    txt(944, 106, "Refined 2-DoF Tilt g_ref", size=10.0, weight="bold", color="#111111", w_dio=148)
    txt(944, 91, "Isolated 4.91° / 7.30°", size=8.8, color="#444444", w_dio=145)
    tok_group(902, 118, 3, "#CE93D8", "#8E24AA", w=24, h=28, gap=6)

    txt(1138, 106, "EdgeGravityNet (3.22M)", size=10.0, weight="bold", color="#111111", w_dio=150)
    txt(1138, 91, "32.8 MB · 96.9 FPS (516×)", size=8.8, color="#444444", w_dio=155)
    tok_group(1096, 118, 3, "#99D6F7", "#0288D1", dashed=True, w=24, h=28, gap=6)

    # Gray Engine Bars (Generous 20px left margin from Panel 3 border x=854 -> starts at x=874!)
    rrect(874, 166, 162, 26, GRAY_BOX, "none", rx=8, label="PhysBottle-Adapter (30.5K)", fsize=9.8, fbold=True, fcol="#111111")
    rrect(1048, 166, 184, 26, GRAY_BOX, "none", rx=8, label="MobileNetV3 Student", fsize=10.2, fbold=True, fcol="#111111")

    # Pastel Token Row
    tok_group(886, 208, 3, "#E1BEE7", "#8E24AA", w=23, h=28, gap=5)
    txt(926, 250, "42-d Pure-Physics\n[flow, g, dg/dt, ω]", size=9.2, color="#222222", w_dio=105, h_dio=26)

    tok_group(986, 208, 2, "#C8E6C9", "#2E7D32", w=23, h=28, gap=5)
    txt(1012, 250, "Residual\nΔg ∈ S²", size=9.2, color="#222222", w_dio=65, h_dio=26)

    tok_group(1066, 208, 3, "#B3E5FC", "#0288D1", dashed=True, w=23, h=28, gap=5)
    txt(1106, 250, "Equivariant Aug.\n(Flip · Roll ±22°)", size=9.2, color="#222222", w_dio=100, h_dio=26)

    tok_group(1166, 208, 2, "#B3E5FC", "#0277BD", w=23, h=28, gap=5)
    txt(1192, 250, "30 Hz\nEdge Out", size=9.2, color="#222222", w_dio=62, h_dio=26)

    # Gray Summary Boxes inside Panel 3 (ALL Puffin gray + black text!)
    rrect(874, 284, 162, 38, GRAY_BOX, "none", rx=7, label="1.92 ms · 521 FPS\nPure-Physics Residual", fsize=9.4, fcol="#111111")
    rrect(1048, 284, 184, 38, GRAY_BOX, "#888888", sw=1.0, rx=7, dash="4,3", label="GT-Free Distill (1,022 Fr.)\nCPU 40.1 FPS Real-Time", fsize=9.3, fcol="#111111")

    line_arrow(955, 284, 955, 266)
    line_arrow(1140, 284, 1140, 266)

    # Bottom Gallery for Panel 3 — Symmetrical black downward arrows starting cleanly from gray boxes (y=322)!
    img_item(878, 368, 92, 92, u_aer_svg, u_aer_dio)
    txt(924, 478, "Aerial High-G Output\n(VI 0.91° · PV 4.91°)", size=9.2, color="#111111", w_dio=138, h_dio=26)
    line_arrow(924, 322, 924, 365, sw=1.5)

    img_item(996, 372, 152, 86, u_kit_svg, u_kit_dio)
    txt(1072, 478, "KITTI Road Zero-IMU Output\n(0.81° vs HW VQF 3.88°, 4.8×)", size=9.2, color="#111111", w_dio=165, h_dio=26)
    line_arrow(1072, 322, 1072, 369, sw=1.5)

    # 3 Sleek Gray Application Pills on far bottom-right (gray fill + crisp black text!)
    rrect(1164, 372, 86, 26, GRAY_BOX, "none", rx=6, label="2-DoF Tilt", fsize=9.0, fbold=True, fcol="#111111")
    rrect(1164, 403, 86, 26, GRAY_BOX, "none", rx=6, label="Virtual IMU", fsize=9.0, fbold=True, fcol="#111111")
    rrect(1164, 434, 86, 26, GRAY_BOX, "none", rx=6, label="Fault Backup", fsize=9.0, fbold=True, fcol="#111111")

    # =========================================================================
    # INTER-PANEL CONNECTORS — ALL PURE BLACK, SMOOTH ROUNDED ELBOWS, ZERO CROSSINGS!
    # =========================================================================
    # 1. Inner Top Channel (y=72, solid black): Panel 1 Bottleneck -> Panel 2 S^2-AKF
    rounded_path_arrow([(324, 82), (324, 72), (622, 72), (622, 163)], r=8, sw=1.6)
    rrect(448, 63, 108, 18, GRAY_LIGHT, GRAY_STROKE, sw=0.9, rx=7, label="g_vlm & R_eff", fsize=8.8, fbold=True, fcol="#111111")

    # 2. Outer Top Rail (y=41, dashed black): Panel 1 Bottleneck -> Panel 3 EdgeGravityNet
    rounded_path_arrow([(292, 82), (292, 41), (1138, 41), (1138, 80)], r=10, sw=1.6, dashed=True)
    rrect(612, 31, 232, 20, GRAY_LIGHT, GRAY_STROKE, sw=0.9, rx=8, label="GT-Free Offline Labels (1,022 Fr.)", fsize=9.2, fbold=True, fcol="#111111")

    # 3. Clean Spacious Rounded Black Connector (Red Box #1 fixed!): Panel 2 g_fused -> Panel 3 PhysBottle-Adapter!
    #    Turns cleanly right at x=841 (exact center of the 26px inter-panel gap between x=828 & x=854!)
    #    and enters PhysBottle-Adapter cleanly at x=871, y=179 with zero overlap on border or text!
    rounded_path_arrow([(766, 132), (841, 132), (841, 179), (871, 179)], r=9, sw=1.6)

    defs = """<defs>
      <marker id="arr_blk" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#1A1A1A"/>
      </marker>
    </defs>"""

    svg_text = f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">{defs}\n' + "\n".join(els) + "\n</svg>"
    svg_path = OUT_DIR / "fig_ours_puffin_style_arch.svg"
    pdf_path = OUT_DIR / "fig_ours_puffin_style_arch.pdf"
    html_path = OUT_DIR / "_tmp_ours_render.html"
    svg_path.write_text(svg_text, encoding="utf-8")

    html_doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><style>
    @page {{ size: {W}px {H}px; margin: 0; }}
    html, body {{ margin: 0; padding: 0; width: {W}px; height: {H}px; overflow: hidden; background: white; }}
    svg {{ display: block; width: {W}px; height: {H}px; }}
    </style></head><body>{svg_text}</body></html>"""
    html_path.write_text(html_doc, encoding="utf-8")

    subprocess.run(
        [str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf_path}", html_path.as_uri()],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    html_path.unlink(missing_ok=True)
    subprocess.run(["pdftoppm", "-png", "-r", "300", "-singlefile", str(pdf_path), str(OUT_DIR / "fig_ours_puffin_style_arch_hd")], check=True)

    tree = ET.ElementTree(mxfile)
    ET.indent(tree, space="  ")
    out_dio = ROOT / "PhysBottle_DualRate_PuffinStyle_Editable.drawio"
    tree.write(out_dio, encoding="utf-8", xml_declaration=True)
    print(f"Updated SVG   : {svg_path} ({svg_path.stat().st_size/1024:.1f} KB)")
    print(f"Updated PDF   : {pdf_path} ({pdf_path.stat().st_size/1024:.1f} KB)")
    print(f"Updated HD PNG: {OUT_DIR / 'fig_ours_puffin_style_arch_hd.png'}")
    print(f"Updated Drawio: {out_dio} ({out_dio.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    build_svg_and_drawio()
