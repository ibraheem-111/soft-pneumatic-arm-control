"""Write draw.io block diagrams of the controllers in compare_m2_controllers.py.

Pages this script draws, from the code:
  - "MPC M2 submission (IEEE)": the controller of notebooks/Soft_robotic_arm_MPC_M2sim.ipynb (make_sim,
    trajectory preview), in IEEE style (black lines, Times New Roman, no colour) for the report
  - "MPC M2 submission (Simulink)": the same controller drawn as a Simulink model (gain paths, Sum,
    Saturation, Unit Delay, Mux, ports), and "...: Offset estimator", the inside of that subsystem
  - "MPC M3 make_sim (IEEE)", "(Simulink)", "...: Offset estimator": the same three pages for the M3 controller
    (notebooks/Soft_robotic_arm_MPC_M3sim.ipynb); the state adds the tip velocity (backward difference)
  - "3 input MPC (detailed)": the three-input version for make_calibrated_sim (DelayPreviewMPC in section
    10 of the same notebook), IEEE style, with the dead-time predictor and its correction buffer
  - "SMC known ref", "NDOSMC known ref": delay-aware SMC (lambda = 8 and 4, observer off) and NDOSMC
  - "MPC on M2", "MPC on F": MPC with the reference known (make_calibrated_sim)
  - "Simple: ..." pages, one per model (M2, M3, F) and per MPC (M2/M3 on make_sim, M2/M3/F on
    make_calibrated_sim): words in blocks, large type, no equations, for the report; each links to its
    equations (EQ_URL)
The plant is drawn as one block (it is the simulator); G/(tau s + 1), H and a/(s + a) are the controller's
internal model (M2), listed in the page notes.
The last four pages (softarm.controllers.DelayAwareNDOSMC, DelayMPC, KalmanDelayMPC) (softarm.controllers.DelayAwareNDOSMC, DelayMPC, KalmanDelayMPC): blue blocks run in the
controller every 10 ms, dashed blocks are models the controller runs internally, grey is the simulator.
Signals are in mm (tip) and psi (pressure).

controllers.drawio also holds pages edited by hand in diagrams.net ("simplest_MPC_representation",
"simplified_MPC", "3 input MPC diagram"). The script merges by page name: it replaces only the pages
listed above and keeps every other page, and its position, unchanged. A hand edit to one of the pages
listed above is overwritten when the script runs, except for pages in HAND_EDITED ("3 input MPC (detailed)"),
which a full run skips; --only regenerates them explicitly.

Writes docs/diagrams/controllers.drawio (open with draw.io / diagrams.net, or the VS Code
Draw.io Integration extension).

Usage:
    uv run python scripts/draw_controller_diagrams.py                 # merge into docs/diagrams/controllers.drawio
    uv run python scripts/draw_controller_diagrams.py --out <path>    # merge into (or create) another file
    uv run python scripts/draw_controller_diagrams.py --only M3       # replace or add only pages whose name contains M3
"""

import re
import sys
from html import escape, unescape
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "docs" / "diagrams" / "controllers.drawio"

BASE = "rounded=1;whiteSpace=wrap;html=1;fontSize=13;arcSize=8;"
CTRL = BASE + "fillColor=#DCEAF7;strokeColor=#1F4E79;"
MODEL = BASE + "fillColor=#FFFFFF;strokeColor=#1F4E79;dashed=1;"
PLANT = BASE + "fillColor=#E6E6E6;strokeColor=#333333;fontStyle=0;"
TEXT = "text;html=1;whiteSpace=wrap;align=center;verticalAlign=middle;fontSize=13;"
NOTE = "text;html=1;whiteSpace=wrap;align=left;verticalAlign=top;fontSize=12;fontColor=#333333;"
TITLE = "text;html=1;align=left;verticalAlign=middle;fontSize=20;fontStyle=1;"
SUM = "ellipse;whiteSpace=wrap;html=1;fontSize=16;fillColor=#FFFFFF;strokeColor=#1F4E79;"
GROUP = ("rounded=1;whiteSpace=wrap;html=1;fillColor=none;strokeColor=#7F7F7F;dashed=1;dashPattern=8 4;"
         "verticalAlign=top;align=left;spacingLeft=8;fontSize=12;fontColor=#555555;arcSize=3;")
EDGE = ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;strokeWidth=1.5;"
        "fontSize=12;jumpStyle=arc;jumpSize=10;labelBackgroundColor=#FFFFFF;")
PORT = {"l": (0, 0.5), "r": (1, 0.5), "t": (0.5, 0), "b": (0.5, 1)}
# R_u (mm²/psi²) of the make_sim submission controllers, as in their notebooks' controller cells
R_U = {"M2": "0.1", "M3": "0.01"}


class Page:
    def __init__(self, name: str, title: str):
        self.name, self.cells, self.n = name, [], 0
        self.box("title", title, 20, 10, 1500, 40, TITLE)

    def _id(self) -> str:
        self.n += 1
        return f"c{self.n}"

    def box(self, key: str, label: str, x, y, w, h, style=CTRL) -> str:
        self.cells.append(f'<mxCell id="{key}" value="{escape(label)}" style="{style}" vertex="1" parent="1">'
                          f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
        return key

    def sum(self, key: str, x, y) -> str:
        return self.box(key, "Σ", x, y, 44, 44, SUM)

    def edge(self, a: str, b: str, label: str = "", out: str | tuple = "r", inn: str | tuple = "l",
             pts: tuple = (), style: str = "", lx: float = 0.0) -> None:
        ox, oy = PORT.get(out, out) if isinstance(out, str) else out
        ix, iy = PORT.get(inn, inn) if isinstance(inn, str) else inn
        s = EDGE + f"exitX={ox};exitY={oy};exitDx=0;exitDy=0;entryX={ix};entryY={iy};entryDx=0;entryDy=0;" + style
        geo = '<mxGeometry relative="1" as="geometry"'
        geo += f' x="{lx}">' if lx else ">"
        if pts:
            geo += "<Array as=\"points\">" + "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in pts) + "</Array>"
        geo += "</mxGeometry>"
        self.cells.append(f'<mxCell id="{self._id()}" value="{escape(label)}" style="{s}" edge="1" parent="1" '
                          f'source="{a}" target="{b}">{geo}</mxCell>')

    def xml(self) -> str:
        body = "".join(self.cells)
        return (f'<diagram name="{escape(self.name)}" id="{escape(self.name.replace(" ", "_"))}">'
                '<mxGraphModel dx="1600" dy="900" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
                'arrows="1" fold="1" page="1" pageScale="1" pageWidth="1654" pageHeight="900" math="0" shadow="0">'
                f'<root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}</root></mxGraphModel></diagram>')


# --------------------------------------------------------------- IEEE-style page (report figure)

FONT = "fontFamily=Times New Roman;fontColor=#000000;"
I_BLOCK = "rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#000000;strokeWidth=1;fontSize=14;" + FONT
I_TEXT = "text;html=1;align=center;verticalAlign=middle;fontSize=14;" + FONT
I_NOTE = "text;html=1;align=left;verticalAlign=top;whiteSpace=wrap;fontSize=12;" + FONT
I_DOT = "ellipse;html=1;fillColor=#000000;strokeColor=#000000;"
I_GROUP = ("rounded=0;html=1;fillColor=none;dashed=1;dashPattern=6 4;strokeColor=#000000;strokeWidth=1;"
           "verticalAlign=top;align=left;spacingLeft=6;spacingTop=2;fontSize=12;" + FONT)
I_EDGE = ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;endFill=1;endSize=7;strokeColor=#000000;"
          "strokeWidth=1;fontSize=13;labelBackgroundColor=#FFFFFF;" + FONT)
I_SUM = "ellipse;html=1;fillColor=#FFFFFF;strokeColor=#000000;strokeWidth=1;" + FONT
I_SIGN = "text;html=1;align=center;verticalAlign=middle;fontSize=12;" + FONT


class IEEEPage(Page):
    """Black on white, Times New Roman, no title (the caption goes in the report)."""

    edge_style = I_EDGE

    def __init__(self, name: str, width: int, height: int):
        self.name, self.cells, self.n, self.size = name, [], 0, (width, height)

    def dot(self, key: str, cx, cy, r=3) -> None:
        self.box(key, "", cx - r, cy - r, 2 * r, 2 * r, I_DOT)

    def link(self, a: str, b: str, label: str = "", out="r", inn="l", pts=(), lx=0.0, ly=0.0, arrow=True,
             style: str = "") -> None:
        ox, oy = PORT[out] if isinstance(out, str) else out
        ix, iy = PORT[inn] if isinstance(inn, str) else inn
        s = (self.edge_style + f"exitX={ox};exitY={oy};exitDx=0;exitDy=0;entryX={ix};entryY={iy};entryDx=0;entryDy=0;"
             + style)
        if not arrow:
            s += "endArrow=none;"
        geo = '<mxGeometry relative="1" as="geometry"' + (f' x="{lx}" y="{ly}">' if (lx or ly) else ">")
        if pts:
            geo += '<Array as="points">' + "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in pts) + "</Array>"
        self.cells.append(f'<mxCell id="{self._id()}" value="{escape(label)}" style="{s}" edge="1" parent="1" '
                          f'source="{a}" target="{b}">{geo}</mxGeometry></mxCell>')

    def junction(self, key: str, cx, cy, signs, r=12) -> None:
        """Summing junction; signs: list of (text, dx, dy) placed relative to the centre."""
        self.box(key, "", cx - r, cy - r, 2 * r, 2 * r, I_SUM)
        for j, (t, dx, dy) in enumerate(signs):
            self.box(f"{key}_s{j}", t, cx + dx - 6, cy + dy - 7, 12, 14, I_SIGN)

    def limiter(self, key: str, x, y, w=80, h=64) -> None:
        """Saturation block [0, 9] psi with the limiter glyph."""
        self.box(key, "<br><br>[0, 9] psi", x, y, w, h, I_BLOCK)
        cx, cy = x + w / 2, y + h / 2 - 8
        self.line([(cx - 22, cy), (cx + 22, cy)], width=0.6, arrow=True)
        self.line([(cx, cy + 14), (cx, cy - 16)], width=0.6, arrow=True)
        self.line([(cx - 20, cy + 10), (cx - 9, cy + 10), (cx + 9, cy - 10), (cx + 20, cy - 10)])

    def line(self, points, width=1.5, arrow=False) -> None:
        """Free line through points (not attached to blocks); used for glyphs."""
        (x0, y0), (x1, y1) = points[0], points[-1]
        mids = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points[1:-1])
        end = "endArrow=classic;endSize=3;" if arrow else "endArrow=none;"
        self.cells.append(f'<mxCell id="{self._id()}" style="{end}html=1;strokeColor=#000000;rounded=0;'
                          f'strokeWidth={width};" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
                          f'<mxPoint x="{x0}" y="{y0}" as="sourcePoint"/><mxPoint x="{x1}" y="{y1}" as="targetPoint"/>'
                          + (f'<Array as="points">{mids}</Array>' if mids else "") + "</mxGeometry></mxCell>")

    def xml(self) -> str:
        w, h = self.size
        return (f'<diagram name="{escape(self.name)}" id="{escape(self.name.replace(" ", "_"))}">'
                f'<mxGraphModel dx="{w}" dy="{h}" grid="1" gridSize="10" guides="1" tooltips="1" connect="1" '
                f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{w}" pageHeight="{h}" math="0" shadow="0" '
                f'background="#FFFFFF"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{"".join(self.cells)}'
                '</root></mxGraphModel></diagram>')


def submission_page(m3: bool = False) -> IEEEPage:
    """The submitted controller: MPC with trajectory preview on M2 identified on make_sim (controller cell of
    notebooks/Soft_robotic_arm_MPC_M2sim.ipynb). No dead time on this plant; four segments in opposing pairs.
    m3: the same controller on M3 (notebooks/Soft_robotic_arm_MPC_M3sim.ipynb): the state adds the tip velocity,
    a backward difference of the measured tip."""
    p = IEEEPage("MPC M3 make_sim (IEEE)" if m3 else "MPC M2 submission (IEEE)", 1450, 545 if m3 else 470)
    i = lambda s: f"<i>{s}</i>"          # noqa: E731
    sub = lambda s: f"<sub>{s}</sub>"    # noqa: E731
    db = "<span style=\"text-decoration:overline\"><i>δ</i></span>"                       # applied correction
    y0, y1 = 70, 270                     # forward path, feedback row

    p.box("ref", f"{i('r')}({i('t')})", 0, y0 - 15, 40, 30, I_TEXT)
    p.box("prev", f"Reference preview<br>{i('R')}{sub(i('k'))} = [ {i('r')}({i('t')}{sub(i('k'))} + {i('i')}Δ{i('t')}) ], "
                  f"{i('i')} = 1 … {i('N')}<sub>p</sub>", 60, y0 - 32, 190, 64, I_BLOCK)
    p.box("mpc", f"Unconstrained MPC (first move)<br>{i('δ')}{sub(i('k'))} = {i('g')}{sub(i('r'))}{i('R')}{sub(i('k'))} + "
                 f"{i('g')}{sub(i('x'))}{i('X')}{sub(i('k'))} + {i('g')}{sub(i('w'))}{i('w')}{sub(i('k'))} + "
                 f"{i('g')}{sub(i('u'))}{db}{sub(i('k') + '−1')}", 300, y0 - 38, 270, 76, I_BLOCK)
    p.box("alloc", f"Pair allocation<br>4.5 + {i('P')}{i('δ')}{sub(i('k'))}", 610, y0 - 32, 120, 64, I_BLOCK)
    p.limiter("sat", 770, y0 - 32)
    p.box("plant", "Plant (<span style=\"font-family:Courier New\">make_sim</span>)", 930, y0 - 25, 260, 50, I_BLOCK)
    p.box("y", i("y"), 1395, y0 - 15, 30, 30, I_TEXT)
    p.dot("utap", 885, y0)
    p.dot("ytap", 1350, y0)
    p.link("ref", "prev")
    p.link("prev", "mpc", f"{i('R')}{sub(i('k'))}", ly=-12)
    p.link("mpc", "alloc", f"{i('δ')}{sub(i('k'))}", ly=-12)
    p.link("alloc", "sat")
    p.link("sat", "utap", f"{i('u')}{sub(i('k'))}", ly=-12, arrow=False)
    p.link("utap", "plant")
    p.link("plant", "ytap", arrow=False)
    p.link("ytap", "y")

    yd = f"<i>ẏ</i>{sub(i('k'))}"
    p.box("state", f"State<br>{i('X')}{sub(i('k'))} = ( {i('y')}{sub(i('k'))}, " + (f"{yd}, " if m3 else "")
          + f"{i('p')}{sub(i('k'))} − 4.5 )", 90, y1 - 30, 190, 60, I_BLOCK)
    p.box("offset", f"Offset estimator<br>{i('e')}{sub(i('k'))} = {i('y')}{sub(i('k'))} − {i('C')}({i('A')}{i('X')}"
                    f"{sub(i('k') + '−1')} + {i('B')}{db}{sub(i('k') + '−1')})<br>{i('w')}{sub(i('k'))} = "
                    f"{i('w')}{sub(i('k') + '−1')} + {i('α')}({i('e')}{sub(i('k'))} − {i('w')}{sub(i('k') + '−1')})",
          360, y1 - 42, 300, 84, I_BLOCK)
    p.box("z1", f"{i('z')}<sup>−1</sup>", 740, y1 - 22, 50, 44, I_BLOCK)
    p.box("rec", f"Applied correction<br>{db}{sub(i('k'))} = ½ ( {i('u')}{sub('1')} − {i('u')}{sub('3')}, "
                 f"{i('u')}{sub('2')} − {i('u')}{sub('4')} )", 830, y1 - 30, 200, 60, I_BLOCK)
    p.dot("dtap", 700, y1)
    yp, yy = (400, 445) if m3 else (360, 385)                # measurement buses
    if m3:                                                    # tip velocity from the measured tip
        p.box("vel", f"Backward difference<br>{yd} = ( {i('y')}{sub(i('k'))} − {i('y')}{sub(i('k') + '−1')} ) / Δ{i('t')}",
              55, 320, 150, 56, I_BLOCK)
        p.link("ytap", "vel", f"{i('y')}{sub(i('k'))} (tip position)", out="b", inn="b",
               pts=[(1350, yy), (130, yy)], lx=0.55, ly=-12)
        p.link("vel", "state", f"{i('y')}{sub(i('k'))}, {yd}", out="t", inn=(40 / 190, 1))
    else:
        p.link("ytap", "state", f"{i('y')}{sub(i('k'))} (tip position)", out="b", inn=(0.3, 1),
               pts=[(1350, yy), (147, yy)], lx=0.55, ly=-12)
    p.link("plant", "state", f"{i('p')}{sub(i('k'))} (segment pressure sensors)", out=(0.5, 1), inn=(0.7, 1),
           pts=[(1060, yp), (223, yp)], lx=0.25, ly=-12)
    p.link("utap", "rec", out="b", inn=(0.275, 0), pts=[(885, y1 - 30)])
    p.link("rec", "z1", f"{db}{sub(i('k'))}", out="l", inn="r", ly=-12)
    p.link("z1", "dtap", out="l", inn="r", arrow=False)
    p.link("dtap", "offset", f"{db}{sub(i('k') + '−1')}", out="l", inn="r", ly=14)
    p.link("state", "offset", f"{i('X')}{sub(i('k'))}", out="r", inn="l", ly=-12)
    p.link("state", "mpc", f"{i('X')}{sub(i('k'))}", out="t", inn=(0.15, 1), pts=[(185, 180), (340, 180)], lx=0.85)
    p.link("offset", "mpc", f"{i('w')}{sub(i('k'))}", out="t", inn=(0.55, 1), pts=[(510, 195), (448, 195)], lx=0.6)
    p.link("dtap", "mpc", f"{db}{sub(i('k') + '−1')}", out="t", inn=(0.9, 1), pts=[(700, 165), (543, 165)], lx=0.3)
    if m3:
        mech = (f"{i('y')}{sub(i('i'))} = {i('ω')}{sub(i('i'))}²/({i('s')}² + 2{i('ζ')}{sub(i('i'))}{i('ω')}{sub(i('i'))}{i('s')} + "
                f"{i('ω')}{sub(i('i'))}²) ({i('H')}{i('p')}){sub(i('i'))}; {i('τ')} = 0.60 s, {i('G')} = 1, "
                f"{i('ω')}{sub(i('x'))} = 7.08, {i('ω')}{sub(i('y'))} = 7.10 rad/s, {i('ζ')}{sub(i('x'))} = 0.70, "
                f"{i('ζ')}{sub(i('y'))} = 0.70, pressure map {i('H')} ∈ ℝ<sup>2×4</sup> (≈ 1.79 mm/psi, M3's own fit).")
    else:
        mech = (f"{i('y')}{sub(i('i'))} = {i('a')}{sub(i('i'))}/({i('s')} + {i('a')}{sub(i('i'))}) "
                f"({i('H')}{i('p')}){sub(i('i'))}; {i('τ')} = 0.60 s, {i('G')} = 1, {i('a')}{sub(i('x'))} = 4.66 s⁻¹, "
                f"{i('a')}{sub(i('y'))} = 4.69 s⁻¹, pressure map {i('H')} ∈ ℝ<sup>2×4</sup> (≈ 1.84 mm/psi).")
    p.box("note", f"Δ{i('t')} = 10 ms; prediction horizon {i('N')}<sub>p</sub> = 100 steps (1 s); "
                  f"{i('R')}{sub(i('u'))} = {R_U['M3' if m3 else 'M2']} mm²/psi²; "
                  f"{i('P')} = [1 0 −1 0; 0 1 0 −1]<sup>T</sup> maps ({i('δ')}{sub(i('x'))}, {i('δ')}{sub(i('y'))}) to S1–S4; "
                  f"{i('α')} = 1 − e<sup>−Δ<i>t</i>/0.5 s</sup>; each segment command drives its five pouches. "
                  f"Controller's internal model ({'M3' if m3 else 'M2'}, in {i('A')}, {i('B')}, {i('C')} and the gains): "
                  f"{i('p')} = {i('G')}/({i('τ')}{i('s')} + 1) {i('u')}, " + mech,
          90, 475 if m3 else 400, 1240, 40, I_NOTE)
    return p


# ------------------------------------------------------------- Simulink-style pages (same controller)

SF = "fontFamily=Helvetica;fontColor=#000000;"
S_BLOCK = "rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#000000;strokeWidth=1;shadow=1;fontSize=12;" + SF
S_GAIN = "triangle;direction={d};html=1;fillColor=#FFFFFF;strokeColor=#000000;strokeWidth=1;shadow=1;fontSize=12;" + SF
S_SUM = "ellipse;html=1;fillColor=#FFFFFF;strokeColor=#000000;strokeWidth=1;shadow=1;" + SF
S_PORT = "rounded=1;arcSize=40;html=1;fillColor=#FFFFFF;strokeColor=#000000;strokeWidth=1;shadow=1;fontSize=10;" + SF
S_MUX = "rounded=0;html=1;fillColor=#000000;strokeColor=#000000;"
S_NAME = "text;html=1;align=center;verticalAlign=top;fontSize=11;" + SF
S_SIGN = "text;html=1;align=center;verticalAlign=middle;fontSize=11;fontStyle=1;" + SF
S_NOTE = "text;html=1;align=left;verticalAlign=top;whiteSpace=wrap;fontSize=11;" + SF
S_GROUP = ("rounded=0;html=1;fillColor=none;dashed=1;dashPattern=6 4;strokeColor=#555555;verticalAlign=top;align=left;"
           "spacingLeft=6;fontSize=11;fontColor=#333333;fontFamily=Helvetica;")
S_EDGE = ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=5;strokeColor=#000000;"
          "strokeWidth=1;fontSize=11;fontStyle=2;labelBackgroundColor=#FFFFFF;" + SF)


def frac(num: str, den: str) -> str:
    """Stacked fraction (Transfer Fcn block label)."""
    cell = "padding:0 5px;text-align:center"
    return (f'<table style="border-collapse:collapse;margin:auto"><tr><td style="border-bottom:1px solid #000;{cell}">'
            f"{num}</td></tr><tr><td style=\"{cell}\">{den}</td></tr></table>")


class SimulinkPage(IEEEPage):
    """Simulink look: white blocks with shadows, block names underneath, triangle gains, port blocks."""
    edge_style = S_EDGE

    def block(self, key, label, x, y, w, h, name="", style=S_BLOCK):
        self.box(key, label, x, y, w, h, style)
        if name:
            self.box(key + "_name", name, x - 30, y + h + 2, w + 60, 16, S_NAME)

    def gain(self, key, label, x, y, name="", facing="east", w=50, h=40):
        pad = "spacingRight=14;" if facing == "east" else "spacingLeft=18;"
        self.block(key, label, x, y, w, h, name, S_GAIN.format(d=facing) + pad)

    def port(self, key, number, x, y, name):
        self.block(key, str(number), x, y, 30, 16, name, S_PORT)

    def sum(self, key, cx, cy, signs, r=12):
        """Round Sum block; signs: list of (text, dx, dy) placed relative to the centre."""
        self.box(key, "", cx - r, cy - r, 2 * r, 2 * r, S_SUM)
        for j, (t, dx, dy) in enumerate(signs):
            self.box(f"{key}_s{j}", t, cx + dx - 6, cy + dy - 7, 12, 14, S_SIGN)

    def saturation(self, key, x, y, name, size=50):
        self.block(key, "", x, y, size, size, name)
        cx, cy = x + size / 2, y + size / 2
        self.line([(cx - 18, cy), (cx + 18, cy)], width=0.6, arrow=True)
        self.line([(cx, cy + 16), (cx, cy - 18)], width=0.6, arrow=True)
        self.line([(cx - 16, cy + 9), (cx - 7, cy + 9), (cx + 7, cy - 9), (cx + 16, cy - 9)])


def simulink_page(m3: bool = False) -> SimulinkPage:
    """The submitted MPC (M2 on make_sim) drawn as a Simulink model: the control law as four gain paths
    into a Sum, the offset estimator as a subsystem (next page), the plant (the simulator) as one block.
    m3: the M3 version; the measured state gains the tip velocity (Unit Delay, Sum, 1/dt gain)."""
    p = SimulinkPage(f"MPC {'M3 make_sim' if m3 else 'M2 submission'} (Simulink)", 1300 if m3 else 1150,
                     680 if m3 else 600)
    i = lambda s: f"<i>{s}</i>"          # noqa: E731
    sub = lambda s: f"<sub>{s}</sub>"    # noqa: E731
    db = "<span style=\"text-decoration:overline\"><i>δ</i></span>"

    # control law: delta_k = g_r R_k + g_x X_k + g_w w_k + g_u dbar_{k-1}
    p.port("in_r", 1, 20, 52, f"{i('r')}({i('t')})")
    p.block("prev", "Reference<br>preview", 80, 35, 120, 50,
            f"{i('R')}{sub(i('k'))} = {i('r')}({i('t')}{sub(i('k'))} + {i('i')}Δ{i('t')}), {i('i')} = 1…{i('N')}<sub>p</sub>")
    for key, lab, yc in (("gr", "g<sub>r</sub>", 60), ("gx", "g<sub>x</sub>", 120), ("gw", "g<sub>w</sub>", 180),
                         ("gu", "g<sub>u</sub>", 240)):
        p.gain(key, i(lab), 240, yc - 20)
    p.block("sumd", "", 330, 40, 24, 220, "Sum")
    for j, yc in enumerate((60, 120, 180, 240)):
        p.box(f"sumd_s{j}", "+", 332, yc - 7, 12, 14, S_SIGN)
    p.link("in_r", "prev")
    p.link("prev", "gr", f"{i('R')}{sub(i('k'))}", ly=-10)
    for key, frac_y in (("gr", 0.0909), ("gx", 0.3636), ("gw", 0.6364), ("gu", 0.9091)):
        p.link(key, "sumd", inn=(0, frac_y))

    # allocation, bias, saturation
    p.gain("P", i("P"), 385, 130, "Pair allocation")
    p.block("c45", "4.5", 455, 80, 40, 26)
    p.box("c45_name", "Bias (psi)", 395, 85, 58, 16, S_NAME)
    p.sum("sumb", 475, 150, [("+", -18, -8), ("+", -8, -18)])
    p.saturation("sat", 520, 125, "Saturation [0, 9] psi")
    p.link("sumd", "P", f"{i('δ')}{sub(i('k'))}", ly=-10)
    p.link("P", "sumb")
    p.link("c45", "sumb", out="b", inn="t")
    p.link("sumb", "sat")

    # plant: the simulator, one block with two measured outputs (p and y)
    p.dot("utap", 605, 150)
    p.block("plant", "Plant<br>(<span style=\"font-family:Courier New\">make_sim</span>)", 640, 120, 300, 60)
    p.dot("ytap", 975, 150)
    p.port("out_y", 1, 1005, 142, i("y"))
    p.link("sat", "utap", f"{i('u')}{sub(i('k'))}", ly=-10, arrow=False)
    p.link("utap", "plant")
    p.link("plant", "ytap", arrow=False)
    p.link("ytap", "out_y")

    # applied correction and its delay
    p.gain("Pt", "½<i>P</i><sup>T</sup>", 545, 276, "Applied correction", facing="west", w=60, h=48)
    p.block("zd", frac("1", i("z")), 470, 280, 40, 40, "Unit Delay")
    p.dot("dtap", 450, 300)
    p.link("utap", "Pt", out="b", inn="r", pts=[(605, 300)])
    p.link("Pt", "zd", f"{db}{sub(i('k'))}", out="l", inn="r", ly=-10)
    p.link("zd", "dtap", out="l", inn="r", arrow=False)
    p.link("dtap", "gu", f"{db}{sub(i('k') + '−1')}", out="l", inn="l", pts=[(230, 300), (230, 240)], lx=-0.3, ly=-10)

    if m3:   # measured state X = (y, ydot, p - 4.5), ydot = (y_k - y_{k-1}) / dt
        p.block("bias", f"{i('u')} − 4.5", 850, 470, 80, 30, "Bias")
        p.box("mux", "", 1200, 365, 6, 140, S_MUX)
        p.box("mux_name", "Mux", 1173, 507, 60, 16, S_NAME)
        p.dot("vtap", 975, 385)
        p.dot("vtap2", 1075, 385)
        p.link("ytap", "vtap", out="b", inn="t", arrow=False)
        p.link("vtap", "vtap2", f"{i('y')}{sub(i('k'))}", arrow=False, ly=-10)
        p.link("vtap2", "mux", inn=(0, 0.143))
        p.block("zv", frac("1", i("z")), 1000, 420, 40, 40, "Unit Delay")
        p.sum("sv", 1075, 440, [("+", -8, -18), ("−", -18, -8)])
        p.gain("dt", f"1/Δ{i('t')}", 1110, 420, "Backward difference", w=55)
        p.link("vtap", "zv", out="b", inn="l", pts=[(975, 440)])
        p.link("zv", "sv")
        p.link("vtap2", "sv", out="b", inn="t")
        p.link("sv", "dt")
        p.link("dt", "mux", "<i>ẏ</i>" + sub(i("k")), inn=(0, 0.536), lx=0, ly=-10)
        p.link("plant", "bias", f"{i('p')}{sub(i('k'))}", out=(0.383, 1), inn="l", pts=[(755, 485)], lx=0.5, ly=-10)
        p.link("bias", "mux", inn=(0, 0.857))
        p.dot("xtap", 470, 560)
        p.link("mux", "xtap", f"{i('X')}{sub(i('k'))}", out="r", inn="r", pts=[(1230, 435), (1230, 560)], lx=0.3,
               ly=-10, arrow=False)
    else:    # measured state X = (y, p - 4.5)
        p.block("bias", f"{i('u')} − 4.5", 850, 420, 80, 30, "Bias")
        p.box("mux", "", 1060, 380, 6, 70, S_MUX)
        p.box("mux_name", "Mux", 1033, 452, 60, 16, S_NAME)
        p.link("ytap", "mux", f"{i('y')}{sub(i('k'))}", out="b", inn=(0, 0.214), pts=[(975, 395)], lx=0.6, ly=-10)
        p.link("plant", "bias", f"{i('p')}{sub(i('k'))}", out=(0.383, 1), inn="l", pts=[(755, 435)], lx=0.5, ly=-10)
        p.link("bias", "mux", inn=(0, 0.786))
        p.dot("xtap", 470, 500)
        p.link("mux", "xtap", f"{i('X')}{sub(i('k'))}", out="r", inn="r", pts=[(1085, 415), (1085, 500)], lx=0.3,
               ly=-10, arrow=False)
    p.link("xtap", "gx", out="l", inn="l", pts=[(200, 500), (200, 120)])

    # offset estimator subsystem
    p.block("off", "Offset<br>estimator", 300, 370, 130, 70, "Offset estimator (subsystem, next page)")
    p.link("dtap", "off", out="b", inn=(1, 0.214), pts=[(450, 385)])
    p.link("xtap", "off", out="t", inn=(1, 0.786), pts=[(470, 425)])
    p.link("off", "gw", f"{i('w')}{sub(i('k'))}", out="l", inn="l", pts=[(220, 405), (220, 180)], lx=-0.4, ly=-10)

    model = (f"M3): {i('G')} = 1, {i('τ')} = 0.60 s, {i('ω')}<sub>x</sub> = 7.08, {i('ω')}<sub>y</sub> = 7.10 rad/s, "
             f"{i('ζ')}<sub>x</sub> = {i('ζ')}<sub>y</sub> = 0.70, pressure map {i('H')} ∈ ℝ<sup>2×4</sup>. "
             f"The velocity is 0 at the first step." if m3 else
             f"M2): {i('G')} = 1, {i('τ')} = 0.60 s, {i('a')}<sub>x</sub> = 4.66, "
             f"{i('a')}<sub>y</sub> = 4.69 s⁻¹, pressure map {i('H')} ∈ ℝ<sup>2×4</sup>.")
    p.box("note", f"Fixed-step discrete, Δ{i('t')} = 10 ms. {i('g')}<sub>r</sub>, {i('g')}<sub>x</sub>, {i('g')}<sub>w</sub>, "
                  f"{i('g')}<sub>u</sub>: first block row of the closed-form MPC solution (prediction horizon {i('N')}<sub>p</sub> = 100 steps, "
                  f"{i('R')}<sub>u</sub> = {R_U['M3' if m3 else 'M2']}). {i('P')} = [1 0 −1 0; 0 1 0 −1]<sup>T</sup>. Each segment command drives "
                  f"its five pouches. Controller's internal model (" + model, 20, 610 if m3 else 530, 1100, 40, S_NOTE)
    return p


def simulink_offset_page(m3: bool = False) -> SimulinkPage:
    """Inside the offset estimator subsystem: e_k = y_k - C(A X_{k-1} + B dbar_{k-1}), w_k = low-pass(e_k).
    m3: the same subsystem for the M3 controller (X has 8 entries; A, B, C are M3's)."""
    p = SimulinkPage(f"MPC {'M3 make_sim' if m3 else 'M2 submission'} (Simulink): Offset estimator", 760, 300)
    i = lambda s: f"<i>{s}</i>"          # noqa: E731
    sub = lambda s: f"<sub>{s}</sub>"    # noqa: E731
    p.port("in_x", 1, 20, 112, f"{i('X')}{sub(i('k'))}")
    p.port("in_d", 2, 20, 202, f"<span style=\"text-decoration:overline\"><i>δ</i></span>{sub(i('k') + '−1')}")
    p.dot("xt", 90, 120)
    p.block("sel", f"{i('y')} = {i('X')}(1:2)", 170, 25, 90, 30, "Selector")
    p.block("zx", frac("1", i("z")), 130, 100, 40, 40, "Unit Delay")
    p.gain("A", i("A"), 200, 100)
    p.gain("B", i("B"), 200, 190)
    p.sum("s1", 300, 165, [("+", -10, -18), ("+", -10, 18)])
    p.gain("C", i("C"), 340, 145)
    p.sum("s2", 450, 165, [("−", -18, -8), ("+", -8, -18)])
    p.block("lp", frac(i("α"), f"1 − (1 − {i('α')}) {i('z')}<sup>−1</sup>"), 500, 140, 130, 50, "Discrete Filter (0.5 s)")
    p.port("out_w", 1, 680, 157, f"{i('w')}{sub(i('k'))}")
    p.link("in_x", "xt", arrow=False)
    p.link("xt", "zx")
    p.link("zx", "A")
    p.link("xt", "sel", out="t", inn="l", pts=[(90, 40)])
    p.link("A", "s1", out="r", inn="t", pts=[(300, 120)])
    p.link("in_d", "B")
    p.link("B", "s1", out="r", inn="b", pts=[(300, 210)])
    p.link("s1", "C")
    p.link("C", "s2", f"ŷ{sub(i('k') + '|' + i('k') + '−1')}", ly=-10)
    p.link("sel", "s2", f"{i('y')}{sub(i('k'))}", out="r", inn="t", pts=[(450, 40)], lx=0.3, ly=-10)
    p.link("s2", "lp", f"{i('e')}{sub(i('k'))}", ly=-10)
    p.link("lp", "out_w")
    p.box("note", f"{i('A')}, {i('B')}, {i('C')}: the model ({'M3' if m3 else 'M2'}) discretised with a zero-order hold "
                  f"at 10 ms; {i('α')} = 1 − e<sup>−0.01/0.5</sup>.", 20, 250, 700, 30, S_NOTE)
    return p


def three_input_page() -> IEEEPage:
    """The three-input MPC for make_calibrated_sim (DelayPreviewMPC, section 10 of
    notebooks/Soft_robotic_arm_MPC_M2sim.ipynb), IEEE style. Same law as the submission, plus a prediction
    across the 0.5 s dead time from the buffered corrections; no pair allocation (S2-S4 commanded directly)."""
    p = IEEEPage("3 input MPC (detailed)", 1300, 610)
    jump = "jumpStyle=arc;jumpSize=8;"
    i = lambda s: f"<i>{s}</i>"          # noqa: E731
    sub = lambda s: f"<sub>{s}</sub>"    # noqa: E731
    db = "<span style=\"text-decoration:overline\"><i>δ</i></span>"
    xh = "<i>X̂</i>"
    kN, kk = sub(f"{i('k')}+{i('N')}"), sub(f"{i('k')}|{i('k')}−{i('N')}")
    y0 = 70

    p.box("ref", f"{i('r')}({i('t')})", 0, y0 - 15, 40, 30, I_TEXT)
    p.box("prev", f"Reference preview<br>{i('R')}{sub(i('k'))} = [ {i('r')}({i('t')}{sub(i('k'))} + ({i('N')} + {i('i')})Δ{i('t')}) ], "
                  f"{i('i')} = 1 … {i('N')}<sub>p</sub>", 60, y0 - 32, 240, 64, I_BLOCK)
    p.box("mpc", f"Unconstrained MPC (first move)<br>{i('δ')}{sub(i('k'))} = {i('g')}{sub(i('r'))}{i('R')}{sub(i('k'))} + "
                 f"{i('g')}{sub(i('x'))}{xh}{kN} + {i('g')}{sub(i('w'))}{i('w')}{sub(i('k'))} + "
                 f"{i('g')}{sub(i('u'))}{db}{sub(i('k') + '−1')}", 340, y0 - 38, 340, 76, I_BLOCK)
    p.junction("sum", 730, y0, [("+", -18, -10), ("+", 10, -20)])
    p.box("c45", "4.5", 710, 0, 40, 20, I_TEXT)
    p.limiter("sat", 780, y0 - 32)
    p.dot("utap", 900, y0)
    p.box("plant", "Plant<br>(<span style=\"font-family:Courier New\">make_calibrated_sim</span>)", 940, y0 - 25, 220, 50, I_BLOCK)
    p.dot("ytap", 1210, y0)
    p.box("y", i("y"), 1240, y0 - 15, 30, 30, I_TEXT)
    p.link("ref", "prev")
    p.link("prev", "mpc", f"{i('R')}{sub(i('k'))}", ly=-12)
    p.link("mpc", "sum", f"{i('δ')}{sub(i('k'))}", ly=-12)
    p.link("c45", "sum", out="b", inn="t")
    p.link("sum", "sat")
    p.link("sat", "utap", f"{i('u')}{sub(i('k'))}", ly=-12, arrow=False)
    p.link("utap", "plant")
    p.link("plant", "ytap", arrow=False)
    p.link("ytap", "y")

    # corrections: applied value, buffer of the last N, dead-time prediction
    p.box("rec", f"Applied correction<br>{db}{sub(i('k'))} = {i('u')}{sub(i('k'))} − 4.5", 860, 212, 200, 56, I_BLOCK)
    p.box("buf", f"Buffer<br>{i('z')}<sup>−1</sup> … {i('z')}<sup>−{i('N')}</sup>", 680, 212, 120, 56, I_BLOCK)
    p.box("pred", f"Dead-time predictor<br>{xh}{kN} = {i('A')}<sup>{i('N')}</sup>{i('X')}{sub(i('k'))} + "
                  f"Σ<sub>{i('i')}=0</sub><sup>{i('N')}−1</sup> {i('A')}<sup>{i('N')}−1−{i('i')}</sup>{i('B')}{db}"
                  f"{sub(i('k') + '−' + i('N') + '+' + i('i'))}", 230, 208, 330, 64, I_BLOCK)
    p.box("state", f"State<br>{i('X')}{sub(i('k'))} = ( {i('y')}{sub(i('k'))} − {i('y')}<sub>0</sub>, "
                   f"{i('p')}{sub(i('k'))} − {i('p')}<sub>0</sub> )", 40, 350, 190, 60, I_BLOCK)
    p.box("zN", f"{i('z')}<sup>−{i('N')}</sup>", 400, 358, 60, 44, I_BLOCK)
    p.box("offset", f"Offset estimator<br>{i('e')}{sub(i('k'))} = {i('y')}{sub(i('k'))} − {i('C')}{xh}{kk}<br>"
                    f"{i('w')}{sub(i('k'))} = {i('w')}{sub(i('k') + '−1')} + {i('α')}({i('e')}{sub(i('k'))} − "
                    f"{i('w')}{sub(i('k') + '−1')})", 540, 338, 340, 84, I_BLOCK)
    p.link("utap", "rec", out="b", inn=(0.2, 0))
    p.link("rec", "buf", f"{db}{sub(i('k'))}", out="l", inn="r", ly=-12)
    p.link("buf", "pred", f"{db}{sub(i('k') + '−' + i('N') + ' … ' + i('k') + '−1')}", out="l", inn="r", lx=-0.1, ly=-12)
    p.link("buf", "mpc", f"{db}{sub(i('k') + '−1')}", out="t", inn=(0.912, 1), pts=[(740, 160), (650, 160)], lx=-0.2)
    p.link("state", "pred", f"{i('X')}{sub(i('k'))}", out="t", inn="l", pts=[(135, 240)], lx=-0.3)
    p.link("pred", "mpc", f"{xh}{kN}", out=(0.515, 0), inn=(0.176, 1))
    p.link("pred", "zN", f"{xh}{kN}", out=(0.606, 1), inn="t")
    p.link("zN", "offset", f"{xh}{kk}", out="r", inn="l", ly=-14)
    p.link("offset", "mpc", f"{i('w')}{sub(i('k'))}", out=(0.103, 0), inn=(0.691, 1), lx=-0.55, style=jump)

    yp, yy = 470, 500                                        # measurement buses
    p.dot("ybr", 840, yy)
    p.link("plant", "state", f"{i('p')}{sub(i('k'))} (S2–S4 segment pressure sensors)", out=(0.864, 1), inn=(0.789, 1),
           pts=[(1130, yp), (190, yp)], lx=0.6, ly=-12)
    p.link("ytap", "state", f"{i('y')}{sub(i('k'))} (tip position {i('x')}, {i('y')}, {i('z')})", out="b", inn=(0.263, 1),
           pts=[(1210, yy), (90, yy)], lx=0.5, ly=-12)
    p.link("ybr", "offset", f"{i('y')}{sub(i('k'))}", out="t", inn=(0.882, 1), lx=0.5, style=jump)
    p.box("note", f"Δ{i('t')} = 10 ms; dead time {i('N')} = 50 steps (0.5 s); prediction horizon {i('N')}<sub>p</sub> = 100 steps "
                  f"(1 s); {i('R')}{sub(i('u'))} = 10<sup>−5</sup> mm²/psi²; {i('α')} = 1 − e<sup>−Δ<i>t</i>/0.5 s</sup>. "
                  f"{i('u')}, {i('δ')}, {db} ∈ ℝ³ (segments S2–S4; S1 is a sealed reservoir), each segment command drives "
                  f"its five pouches; {i('y')} = tip ({i('x')}, {i('y')}, {i('z')}) in mm. {i('y')}<sub>0</sub>, {i('p')}<sub>0</sub>: "
                  f"tip and pressures at the first step. The {i('z')} row of {i('R')}{sub(i('k'))} is set to "
                  f"{i('C')}{xh}{kN} + {i('w')} ({i('z')} is predicted, not tracked); {i('w')} = 0 for the first {i('N')} steps. "
                  f"The 0.5 s transport delay is inside the plant. Controller's internal model (M2, identified on "
                  f"<span style=\"font-family:Courier New\">make_calibrated_sim</span>): {i('τ')} = 0.60 s, "
                  f"{i('G')} = (1.12, 1.10, 1.16), {i('a')} = (4.77, 4.70, 15.49) s⁻¹, pressure map {i('H')} ∈ ℝ<sup>3×3</sup>.",
          40, 535, 1220, 56, I_NOTE)
    return p


LEGEND = ("Blue: computed by the controller every 10 ms. Dashed: model run inside the controller. "
          "Grey: the simulator (make_calibrated_sim). Tip q in mm from the settled pose; pressures in psi.")
PLANT_LABEL = ("<b>Plant</b>: make_calibrated_sim<br>dead time T = 0.5 s<br>→ pneumatic lag τ ≈ 0.6 s<br>"
               "→ pouches → MuJoCo arm")


def smc_page(name: str, title: str, observer: bool, note: str) -> Page:
    """Delay-aware (ND)OSMC: look-ahead on the known reference, Smith predictor on M2, lag inverse."""
    p = Page(name, title)
    p.box("grp", "Controller (every 10 ms, per axis x, y, z)", 110, 70, 1300, 560, GROUP)
    p.box("ref", "Known trajectory<br>r(t), all t", 150, 95, 150, 60, TEXT)
    p.box("look", "<b>Look-ahead</b><br>r(t+T), ṙ(t+T) read from the trajectory<br>T = 0.5 s (N = 50 steps)",
          480, 90, 290, 70)
    p.edge("ref", "look")
    d_term = " − d̂" if observer else ""
    eta = "η = Φ e<sup>−l₁t</sup> + ε / l₁" if observer else "η = ε"
    p.box("law", f"<b>Sliding-mode law</b><br>σ = q̂ − r(t+T)<br>v = [ṙ(t+T) + a q̂ − λσ − η sat(σ/μ){d_term}] / b"
          f"<br>{eta}", 450, 200, 350, 110)
    p.edge("look", "law", "r(t+T), ṙ(t+T)", "b", "t")
    p.box("alloc", "<b>Allocation</b><br>p<sub>des</sub> = H⁻¹ v", 860, 220, 120, 70)
    p.box("laginv", "<b>Lag inverse</b><br>p<sub>cmd</sub> = p<sub>des</sub> + τ ṗ<sub>des</sub>", 1050, 220, 140, 70)
    p.box("cmd", "<b>Command</b><br>u = 4.5 + p<sub>cmd</sub> / G<br>clip 0–9 psi", 1240, 215, 150, 80)
    p.box("plant", PLANT_LABEL, 1480, 200, 200, 110, PLANT)
    p.box("out", "tip q", 1700, 235, 50, 40, TEXT)
    p.edge("law", "alloc", "v")
    p.edge("alloc", "laginv", "p<sub>des</sub>")
    p.edge("laginv", "cmd")
    p.edge("cmd", "plant", "u (S2–S4)")
    p.edge("plant", "out")
    p.box("model", "<b>Delay-free M2</b> (Smith predictor)<br>τ ṗ<sub>m</sub> = −p<sub>m</sub> + G (u − 4.5)<br>"
          "ẋ<sub>m</sub> = −a x<sub>m</sub> + b H p<sub>m</sub>", 1050, 380, 290, 90, MODEL)
    p.edge("cmd", "model", "u sent", "b", (0.9, 0))
    p.box("delay", "<b>Delay</b> z<sup>−N</sup><br>N = 50", 720, 480, 120, 60, MODEL)
    p.sum("sum", 603, 380)
    p.edge("model", "sum", "+ x<sub>m</sub>(t)", "l", "r")
    p.edge("model", "delay", "", (0.3, 1), "r", pts=((1137, 510),))
    p.edge("delay", "sum", "− x<sub>m</sub>(t−T)", "l", "b", pts=((625, 510),))
    p.edge("plant", "sum", "+ q (measured tip)", "b", "l", pts=((1580, 600), (560, 600), (560, 402)), lx=-0.3)
    p.edge("sum", "law", "q̂ = q + x<sub>m</sub>(t) − x<sub>m</sub>(t−T)  ≈ q(t+T)", "t", (0.5, 1), lx=0)
    if observer:
        p.box("ndob", "<b>Disturbance observer</b> (NDOB)<br>d̂ = z + l₁ q̂<br>ż = l₁ (a q̂ − b v<sub>m</sub> − d̂)",
              150, 360, 260, 90)
        p.edge("sum", "ndob", "q̂", (0, 0), "r", pts=((570, 370), (570, 405)))
        p.edge("model", "ndob", "v<sub>m</sub> = H p<sub>m</sub>", (0.1, 1), "b",
               pts=((1079, 570), (280, 570)))
        p.edge("ndob", "law", "d̂", "t", "l", pts=((280, 255),))
    p.box("note", note + "<br><br>" + LEGEND, 110, 650, 1300, 110, NOTE)
    return p


def mpc_m2_page() -> Page:
    p = Page("MPC on M2", "MPC on M2, reference known")
    p.box("grp", "Controller (every 10 ms; state X = (y, p) ∈ ℝ⁶, input u ∈ ℝ³)", 60, 70, 1250, 560, GROUP)
    p.box("ref", "Known trajectory<br>r(k), all k", 560, 85, 150, 50, TEXT)
    p.box("win", "<b>Reference window</b><br>r(k+N) … r(k+N+N<sub>p</sub>−1)<br>N<sub>p</sub> = 25 / 100 / 300 steps = 0.25 / 1 / 3 s",
          760, 80, 320, 70)
    p.edge("ref", "win")
    p.box("mpc", "<b>Unconstrained MPC</b> (closed form, first move only)<br>"
          "min Σ<sub>i</sub> ‖C X(k+N+1+i) + w − r(k+N+i)‖² + R<sub>u</sub> Σ<sub>i</sub> ‖Δu(k+i)‖²<br>"
          "u(k) = g<sub>r</sub> r + g<sub>x</sub> X(k+N) + g<sub>w</sub> w + g<sub>u</sub> u(k−1)",
          640, 190, 470, 110)
    p.edge("win", "mpc", "r(k+N … k+N+N<sub>p</sub>−1)", "b", (0.75, 0))
    p.box("cmd", "<b>Command</b><br>u<sub>cmd</sub> = 4.5 + u(k)<br>clip 0–9 psi", 1150, 205, 140, 80)
    p.box("plant", PLANT_LABEL, 1360, 190, 200, 110, PLANT)
    p.box("out", "tip y", 1580, 225, 50, 40, TEXT)
    p.edge("mpc", "cmd")
    p.edge("cmd", "plant", "u (S2–S4)")
    p.edge("plant", "out")
    p.box("state", "<b>Measured state</b> X(k)<br>y = tip − settled tip (mm)<br>"
          "p = S2–S4 segment pressure − settled (psi)", 90, 380, 270, 90)
    p.box("pred", "<b>Delay predictor</b> (M2, zero-order hold, 10 ms)<br>"
          "X(k+N) = A<sup>N</sup> X(k) + Σ<sub>i</sub> A<sup>N−1−i</sup> B u(k−N+i)<br>N = 50", 480, 380, 380, 90)
    p.box("buf", "<b>Command buffer</b><br>u(k−N) … u(k−1)<br>(clipped, as applied)", 960, 385, 200, 80, MODEL)
    p.box("off", "<b>Model-error offset</b><br>w ← w + α [(y(k) − ŷ(k | k−N)) − w]<br>"
          "ŷ(k | k−N) = C X(k) predicted N steps ago<br>α: low-pass, 0.5 s", 90, 190, 320, 100)
    p.edge("state", "pred", "X(k)")
    p.edge("buf", "pred", "", "l", "r")
    p.edge("cmd", "buf", "u(k) applied", "b", (0.75, 0), pts=((1220, 340), (1110, 340)))
    p.edge("pred", "mpc", "X(k+N)", (0.6, 0), (0.25, 1), pts=((708, 340), (757, 340)))
    p.edge("state", "off", "y(k)", (0.3, 0), (0.3, 1))
    p.edge("pred", "off", "C X(k+N), stored", (0.1, 0), (0.85, 1), pts=((518, 330), (362, 330)))
    p.edge("off", "mpc", "w", "r", "l")
    p.edge("plant", "state", "tip, segment pressures (S2–S4)", "b", "b",
           pts=((1460, 580), (225, 580)), lx=-0.3)
    p.box("note", "Code: softarm.controllers.DelayMPC on softarm.models.M2. M2: τ ṗ = −p + G u(t−T), ẏ = −Λ y + Λ H p "
          "(docs/figures/task_space_model.json). R<sub>u</sub> tuned per horizon on a 5 mm, 0.07 Hz circle "
          "(chosen 10⁻⁵ mm²/psi²; also run at R<sub>u</sub> = 1 and 10). Clipping is not in the optimisation; "
          "the clipped command enters the buffer.<br><br>" + LEGEND, 60, 650, 1250, 110, NOTE)
    return p


def mpc_f_page() -> Page:
    p = Page("MPC on F", "MPC on F (frequency-identified model), reference known")
    p.box("grp", "Controller (every 10 ms), one copy per planar channel: x and y; model F per channel "
          "(models/sysid_calibrated_v2.json)", 60, 70, 1250, 560, GROUP)
    p.box("ref", "Known trajectory<br>r(k), all k", 560, 85, 150, 50, TEXT)
    p.box("win", "<b>Reference window</b><br>r(k+d) … r(k+d+N<sub>p</sub>−1)<br>N<sub>p</sub> = 300 steps = 3 s, d = 50",
          760, 80, 300, 70)
    p.edge("ref", "win")
    p.box("mpc", "<b>Unconstrained MPC</b> (closed form, first move only)<br>"
          "min Σ<sub>i</sub> (C x(k+d+1+i) + o − r(k+d+i))² + ρ Σ<sub>i</sub> Δu(k+i)²<br>"
          "ρ = 10⁻⁵ m²/psi²", 640, 190, 440, 100)
    p.edge("win", "mpc", "r(k+d … k+d+N<sub>p</sub>−1)", "b", (0.75, 0))
    p.box("map", "<b>Channels → segments</b><br>S2 = 4.5 + u<sub>y</sub>/2<br>S3 = 4.5 − u<sub>x</sub><br>"
          "S4 = 4.5 − u<sub>y</sub>/2<br>clip 0–9 psi", 1120, 180, 160, 120)
    p.box("plant", PLANT_LABEL, 1360, 185, 200, 110, PLANT)
    p.box("out", "tip y", 1580, 220, 50, 40, TEXT)
    p.edge("mpc", "map", "u<sub>x</sub>, u<sub>y</sub>")
    p.edge("map", "plant", "S2–S4")
    p.edge("plant", "out")
    p.box("chan", "<b>Channel pressures</b><br>p<sub>x</sub> = −mean(S3 pouches)<br>"
          "p<sub>y</sub> = mean(S2 − S4 pouches)<br>(5 pouches each)", 90, 400, 220, 100)
    p.box("kf", "<b>Kalman filter</b> on [x; tip offset o]<br>measurements: tip, channel pressure<br>"
          "x<sub>1</sub> = channel pressure", 350, 400, 270, 100)
    p.box("pred", "<b>Delay predictor</b><br>x(k+d) = A<sub>d</sub><sup>d</sup> x(k) + Σ<sub>i</sub> "
          "A<sub>d</sub><sup>d−1−i</sup> B<sub>d</sub> u(k−d+i)", 660, 405, 300, 90)
    p.box("buf", "<b>Command buffer</b><br>applied channel commands<br>u<sub>x</sub> = 4.5 − S3, "
          "u<sub>y</sub> = S2 − S4", 1010, 405, 220, 90, MODEL)
    p.edge("chan", "kf", "p<sub>x</sub>, p<sub>y</sub>")
    p.edge("kf", "pred", "x(k)")
    p.edge("buf", "pred", "", "l", "r")
    p.edge("buf", "kf", "u(k−d) (time update)", "b", "b", pts=((1120, 540), (485, 540)))
    p.edge("map", "buf", "applied (after clip)", "b", (0.75, 0), pts=((1200, 350), (1175, 350)))
    p.edge("pred", "mpc", "x(k+d)", "t", (0.3, 1), pts=((810, 340), (772, 340)))
    p.edge("kf", "mpc", "offset o", "t", (0.05, 1), pts=((485, 340), (662, 340)))
    p.edge("plant", "chan", "pouch pressures", "b", "b", pts=((1460, 590), (200, 590)), lx=-0.4)
    p.edge("plant", "kf", "tip x, y", (0.2, 1), (0.25, 1), pts=((1400, 570), (417, 570)), lx=-0.3)
    p.box("note", "Code: softarm.controllers.KalmanDelayMPC(preview=\"oracle\") with the true "
          "future reference, as built by softarm.controllers.known_reference. F: per-channel state-space model "
          "x<sub>n+1</sub> = A<sub>d</sub> x<sub>n</sub> + B<sub>d</sub> u<sub>n−d</sub> identified from "
          "frequency responses (scripts/sysid_frf.py). Unlike M2, F does not model z and treats x and y "
          "as independent channels.<br><br>" + LEGEND, 60, 650, 1250, 110, NOTE)
    return p


# ------------------------------------------------ simple report pages (words in blocks, big text, no equations)

EQ_URL = "https://claude.ai/artifact/UzKNX4RatGbgRBQ925Mqqq"     # the equations, one section per page (#anchor)
B_FS, E_FS = 24, 22                                               # block and signal font sizes (px)
R_BLOCK = ("rounded=0;whiteSpace=wrap;html=1;fillColor=#FFFFFF;strokeColor=#000000;strokeWidth=1.5;"
           f"fontSize={B_FS};" + FONT)
R_TEXT = f"text;html=1;align=center;verticalAlign=middle;fontSize={B_FS};" + FONT
R_LINK = "text;html=1;align=left;verticalAlign=middle;fontSize=18;" + FONT
R_EDGE = ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=classic;endFill=1;endSize=9;strokeColor=#000000;"
          f"strokeWidth=1.5;fontSize={E_FS};labelBackgroundColor=#FFFFFF;jumpStyle=arc;jumpSize=12;" + FONT)


class ReportPage(IEEEPage):
    """Few blocks, words only, large type, for a report figure; the equations sit behind the link at the bottom."""
    edge_style = R_EDGE

    def link_box(self, anchor: str, y: float) -> None:
        url = f"{EQ_URL}#{anchor}"
        self.box("eq", f'Equations: <a href="{url}">{url}</a>', 20, y, self.size[0] - 40, 30, R_LINK)


def simple_model_page(model: str) -> ReportPage:
    """Model structure as a chain of named blocks: command -> (dead time) -> actuator -> pressure -> tip."""
    mech = {"M2": "Arm mechanics<br>(first order)", "M3": "Arm mechanics<br>(second order)",
            "F": "Tip dynamics<br>(second order,<br>from frequency<br>response)"}[model]
    p = ReportPage(f"Simple: {model} model", 1500, 330)
    sub = lambda s: f"<sub>{s}</sub>"    # noqa: E731
    y0 = 110
    p.box("u", "<i>u</i>" if model != "F" else "<i>ν</i>", 10, y0 - 20, 40, 40, R_TEXT)
    p.box("dead", "Dead time<br><i>T</i>", 90, y0 - 50, 170, 100, R_BLOCK)
    p.box("lag", "Pneumatic lag", 320, y0 - 50, 200, 100, R_BLOCK)
    if model == "F":
        p.box("mech", mech, 640, y0 - 70, 260, 140, R_BLOCK)
        last = "mech"
    else:
        p.box("map", "Pressure-to-tip<br>map <i>H</i>", 640, y0 - 50, 230, 100, R_BLOCK)
        p.box("mech", mech, 940, y0 - 50, 240, 100, R_BLOCK)
        last = "mech"
    p.box("y", "<i>y</i>", 1000 if model == "F" else 1300, y0 - 20, 40, 40, R_TEXT)
    p.dot("ptap", 580, y0, 4)
    p.link("u", "dead")
    p.link("dead", "lag")
    p.link("lag", "ptap", "<i>p</i>", arrow=False, ly=-18)
    p.link("ptap", "map" if model != "F" else "mech")
    if model != "F":
        p.link("map", "mech")
    p.link(last, "y")
    p.box("pout", "<i>p</i> (measured)", 500, 200, 160, 30, R_TEXT.replace(f"fontSize={B_FS}", f"fontSize={E_FS}"))
    p.link("ptap", "pout", out="b", inn="t")
    note = ("Dead time <i>T</i> = 0.5 s on <span style=\"font-family:Courier New\">make_calibrated_sim</span>, "
            "none on <span style=\"font-family:Courier New\">make_sim</span>.")
    if model == "F":
        note = "One model per channel (x, y); <i>ν</i> is the channel command. Dead time 0.5 s."
    p.box("note", note, 20, 245, 1460, 30, R_LINK)
    p.link_box({"M2": "m2-model", "M3": "m3-model", "F": "f-model"}[model], 285)
    return p


def simple_mpc_page(model: str, plant: str) -> ReportPage:
    """The MPC loop as named blocks. plant: "make_sim" (4 segments, pair allocation, no dead time) or
    "make_calibrated_sim" (3 segments, dead time, predictor). model F uses a Kalman filter instead of a measured state."""
    sim = plant == "make_sim"
    kal = model == "F"
    p = ReportPage(f"Simple: MPC {model} {plant}", 1500, 760)
    sub = lambda s: f"<sub>{s}</sub>"    # noqa: E731
    y0 = 105
    p.box("r", "<i>r</i>(<i>t</i>)", 0, y0 - 20, 50, 40, R_TEXT)
    p.box("prev", "Reference<br>preview", 80, y0 - 50, 180, 100, R_BLOCK)
    p.box("mpc", f"MPC<br>({model})", 320, y0 - 50, 160, 100, R_BLOCK)
    alloc = "Pair<br>allocation" if sim else ("Channels to<br>segments" if kal else "Bias<br>+4.5 psi")
    p.box("alloc", alloc, 540, y0 - 50, 180, 100, R_BLOCK)
    p.box("sat", "Saturation<br>0–9 psi", 770, y0 - 50, 170, 100, R_BLOCK)
    p.box("plant", f"Plant<br><span style=\"font-family:Courier New;font-size:19px\">{plant}</span>", 1010, y0 - 50, 300, 100,
          R_BLOCK)
    p.box("y", "<i>y</i>", 1440, y0 - 20, 40, 40, R_TEXT)
    p.dot("utap", 975, y0, 4)
    p.dot("ytap", 1380, y0, 4)
    p.link("r", "prev")
    p.link("prev", "mpc")
    p.link("mpc", "alloc", "<i>δ</i>" if not kal else "<i>ν</i>", ly=-20)
    p.link("alloc", "sat")
    p.link("sat", "utap", arrow=False)
    p.link("utap", "plant", "<i>u</i>", ly=-20)
    p.link("plant", "ytap", arrow=False)
    p.link("ytap", "y")

    y1, y2, bus = 330, 500, 640                  # feedback rows and the measurement bus
    p.box("mem", "Unit delay" if sim else "Command<br>buffer", 790, y1 - 45, 200, 90, R_BLOCK)
    p.box("state", "Kalman filter" if kal else ("Measured state<br>(tip, velocity,<br>pressure)" if model == "M3"
                                                 else "Measured state<br>(tip, pressure)"),
          1100, y1 - 55, 230, 110, R_BLOCK)
    p.link("utap", "mem", out="b", inn="t", pts=[(975, y1 - 70), (890, y1 - 70)])
    p.link("plant", "state", "<i>p</i>", out=(0.3, 1), inn=(0.2, 0), lx=0, ly=-14)
    p.link("ytap", "state", out="b", inn="r", pts=[(1380, y1)])
    p.dot("ytap2", 1380, y1, 4)
    if sim:
        p.dot("xtap", 640, y2, 4)
        p.link("state", "xtap", "<i>X</i>", out="b", inn="r", pts=[(1215, y2)], lx=0.3, ly=-18, arrow=False)
        p.link("xtap", "mpc", out="t", inn=(0.75, 1), pts=[(640, 200), (440, 200)])
        src = "xtap"
    else:
        p.box("pred", "Dead-time<br>predictor", 540, y2 - 50, 200, 100, R_BLOCK)
        p.link("state", "pred", "<i>X</i>" if not kal else "<i>x̂</i>", out="b", inn="r", pts=[(1215, y2)], lx=0.3, ly=-18)
        p.link("mem", "pred", out="b", inn=(0.75, 0))
        p.link("pred", "mpc", "<i>X̂</i>" if not kal else "<i>x̂</i>, offset", out=(0.25, 0), inn=(0.75, 1),
               pts=[(590, 200), (440, 200)], lx=0.5, ly=-16)
        src = "pred"
    if not kal:
        p.box("off", "Offset<br>estimator", 180, y2 - 50, 200, 100, R_BLOCK)
        p.link(src, "off", out="l", inn="r")
        p.link("off", "mpc", "<i>w</i>", out="t", inn=(0.25, 1), lx=0.4, ly=-16)
        p.link("ytap2", "off", "<i>y</i>", out="b", inn="b", pts=[(1380, bus), (280, bus)], lx=0.9, ly=-18)
        if sim:
            p.link("mem", "off", out="b", inn=(0.85, 0), pts=[(890, 430), (350, 430)])
    else:
        p.link("mem", "state", "", out="r", inn="l")
    p.box("note", ("Each segment command drives its five pouches. " if sim else "")
          + ("Three segments S2–S4; S1 is sealed. " if not sim and not kal else "")
          + ("One filter, predictor and MPC per channel (x, y). " if kal else "")
          + "Dead time 0.5 s." * (not sim) + " The MPC is unconstrained and solved in closed form; only the first move is applied.",
          20, 675, 1460, 30, R_LINK)
    p.link_box("mpc-make-sim" if sim else ("mpc-f" if kal else "mpc-calibrated"), 712)
    return p


# Generated pages later edited by hand; a full run skips them so the hand edits survive.
HAND_EDITED = {"3 input MPC (detailed)"}

# A page generated here that is missing from the file goes after this page (or at the end).
PLACE_AFTER = {"MPC M2 submission (Simulink)": "MPC M2 submission (IEEE)",
               "MPC M2 submission (Simulink): Offset estimator": "MPC M2 submission (Simulink)",
               "3 input MPC (detailed)": "3 input MPC diagram",
               "MPC M3 make_sim (IEEE)": "MPC M2 submission (Simulink): Offset estimator",
               "MPC M3 make_sim (Simulink)": "MPC M3 make_sim (IEEE)",
               "MPC M3 make_sim (Simulink): Offset estimator": "MPC M3 make_sim (Simulink)"}


def merge(existing: str, pages: list) -> list[str]:
    """Pages of the existing file, with the generated ones replaced by name (or inserted); hand pages kept as is."""
    blocks = re.findall(r"<diagram\b.*?</diagram>", existing, flags=re.S)
    names = [unescape(re.search(r'name="([^"]*)"', b).group(1)) for b in blocks]
    for page in pages:
        if page.name in names:
            blocks[names.index(page.name)] = page.xml()
            continue
        anchor = PLACE_AFTER.get(page.name)
        at = names.index(anchor) + 1 if anchor in names else len(blocks)
        blocks.insert(at, page.xml())
        names.insert(at, page.name)
    return blocks


def main() -> None:
    pages = [
        submission_page(),
        simulink_page(),
        simulink_offset_page(),
        submission_page(m3=True),
        simulink_page(m3=True),
        simulink_offset_page(m3=True),
        three_input_page(),
        smc_page("SMC known ref", "Delay-aware SMC (M2), reference known",
                 False,
                 "Code: softarm.controllers.DelayAwareNDOSMC(observer=False, exact_preview=True), fed r(t+T) by "
                 "softarm.controllers.Ahead. Rows: λ = 8 s⁻¹ and λ = 4 s⁻¹; μ = 1 mm, ε = 1. "
                 "a, b, H, G, τ from M2 (docs/figures/task_space_model.json); the observer is off (d̂ = 0)."),
        smc_page("NDOSMC known ref", "Delay-aware NDOSMC (M2), reference known",
                 True,
                 "Code: softarm.controllers.DelayAwareNDOSMC(exact_preview=True) with the observer on. "
                 "Nikoletta's gains: λ = 4 s⁻¹, l₁ = 0.1, l₂ = 0, μ = 1 mm, Φ = 1, ε = 1. Same structure as the "
                 "SMC page plus the observer, which acts on the predicted tip q̂."),
        mpc_m2_page(),
        mpc_f_page(),
        *[simple_model_page(m) for m in ("M2", "M3", "F")],
        simple_mpc_page("M2", "make_sim"),
        simple_mpc_page("M3", "make_sim"),
        simple_mpc_page("M2", "make_calibrated_sim"),
        simple_mpc_page("M3", "make_calibrated_sim"),
        simple_mpc_page("F", "make_calibrated_sim"),
    ]
    args = sys.argv[1:]
    out = Path(args[args.index("--out") + 1]) if "--out" in args else OUT
    if "--only" in args:
        pages = [p for p in pages if args[args.index("--only") + 1] in p.name]
    else:                    # pages since edited by hand in diagrams.net: regenerate only on request (--only)
        pages = [p for p in pages if p.name not in HAND_EDITED]
    blocks = merge(out.read_text() if out.exists() else "", pages)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('<mxfile host="Electron" agent="scripts/draw_controller_diagrams.py">'
                   + "".join(blocks) + "</mxfile>\n")
    print(f"wrote {out} ({len(blocks)} pages, {len(pages)} generated)")


if __name__ == "__main__":
    main()
