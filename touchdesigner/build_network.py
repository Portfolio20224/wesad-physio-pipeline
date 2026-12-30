"""Builds the OSC demo network in TouchDesigner (run INSIDE TouchDesigner).

How to run
1. Open TouchDesigner, new project (the network /project1 is used).
2. Add a Text DAT (Tab -> DAT -> Text), open it, paste this whole file.
3. Right-click the Text DAT -> Run Script (or select it and press Ctrl+R).
4. Start the stream:  python realtime_sim.py --subject S2,S3,S10 --osc 127.0.0.1:9000 --speed 5 --start 1500
5. Open the viewer of the 'out' TOP (or right-click -> View) to watch.

What it draws
- one disc per participant, side by side (Layout TOP):
  size and colour follow the arousal (blue = calm, orange = aroused);
  the disc fades while the pulse is frozen (/physio/<p>/frozen = 1);
- the background of every tile follows the GROUP arousal
  (/physio/group/arousal_mean): deep blue -> warm red;
- the label shows the participant id, and "gelé" while frozen.

Channel names: OSC In turns '/physio/S2/arousal' into a channel whose
segments are joined by '/' or '_' depending on settings, so the network
selects channels by pattern ('*arousal'), never by exact name. Channels
appear in the order messages first arrive: participant i = the i-th
'*arousal' channel. Before any message arrives, discs show a neutral 0.5.

Every parameter is set through a helper that prints what could not be set
instead of stopping: if your TouchDesigner version names a parameter
differently, the textport (Alt+T) lists it and the rest still builds.
Run it again at any time: it deletes and rebuilds its own operators.
"""

N_PARTICIPANTS = 3  # discs to draw (extra discs stay neutral)
PORT = 9000  # same port as realtime_sim.py --osc
SMOOTH_S = 1.5  # Lag CHOP: seconds to glide between two 5 s updates
TILE = 512  # resolution of each tile (pixels)

root = op('/project1')  # noqa: F821  (op, oscinCHOP, ... are TouchDesigner globals)
built = []


def make(op_type, name, x, y):
    old = root.op(name)
    if old is not None:
        old.destroy()
    o = root.create(op_type, name)
    o.nodeX, o.nodeY = x, y
    built.append(name)
    return o


def setp(o, **values):
    for key, value in values.items():
        try:
            getattr(o.par, key).val = value
        except Exception as exc:  # parameter missing in this TD version
            print(f'[build] {o.name}: could not set {key} = {value!r} ({exc})')


def expr(o, key, expression):
    try:
        p = getattr(o.par, key)
        p.expr = expression
        p.mode = ParMode.EXPRESSION  # noqa: F821
    except Exception as exc:
        print(f'[build] {o.name}: could not set expression on {key} ({exc})')


def chan(chop_name, i, default):
    """Expression: value of the i-th channel of a CHOP, or a default while it does not exist yet."""
    return f"(op('{chop_name}')[{i}].eval() if op('{chop_name}').numChans > {i} else {default})"


# --- Inputs: OSC -> one Select + Lag per kind of value -------------------------
osc = make(oscinCHOP, 'osc_in', -800, 200)  # noqa: F821
setp(osc, port=PORT)

lags = {}
for row, (kind, pattern, smooth) in enumerate([
    ('arousal', '*arousal', SMOOTH_S),  # per participant; not '*arousal_mean', not '*arousal_terms'
    ('frozen', '*frozen', 0.3),
    ('group', '*arousal_mean', SMOOTH_S),
]):
    sel = make(selectCHOP, f'sel_{kind}', -600, 300 - 150 * row)  # noqa: F821
    setp(sel, chop=osc.path, channames=pattern)
    lag = make(lagCHOP, f'lag_{kind}', -400, 300 - 150 * row)  # noqa: F821
    lag.inputConnectors[0].connect(sel)
    setp(lag, lagunit='seconds', lag1=smooth, lag2=smooth)
    lags[kind] = lag.name

g = chan(lags['group'], 0, 0.5)

# --- One tile per participant: disc + label ------------------------------------
layout = make(layoutTOP, 'layout', 600, 0)  # noqa: F821
for i in range(N_PARTICIPANTS):
    a = chan(lags['arousal'], i, 0.5)
    f = chan(lags['frozen'], i, 0)
    y = 300 - 200 * i

    disc = make(circleTOP, f'disc_{i}', 0, y)  # noqa: F821
    setp(disc, resolutionw=TILE, resolutionh=TILE, bgalpha=1)
    for key in ('radiusx', 'radiusy'):
        expr(disc, key, f'0.10 + 0.28 * {a}')
    expr(disc, 'fillcolorr', f'0.15 + 0.85 * {a}')
    expr(disc, 'fillcolorg', f'0.45 - 0.10 * {a}')
    expr(disc, 'fillcolorb', f'1.0 - 0.85 * {a}')
    expr(disc, 'fillalpha', f'1.0 - 0.75 * {f}')
    expr(disc, 'bgcolorr', f'0.04 + 0.26 * {g}')
    expr(disc, 'bgcolorg', '0.06')
    expr(disc, 'bgcolorb', f'0.22 - 0.16 * {g}')

    label = make(textTOP, f'label_{i}', 0, y - 90)  # noqa: F821
    setp(label, resolutionw=TILE, resolutionh=TILE, bgalpha=0, fontcolorr=1, fontcolorg=1, fontcolorb=1)
    name_expr = (
        f"(op('{lags['arousal']}')[{i}].name.replace('_', '/').split('/')[-2] "
        f"if op('{lags['arousal']}').numChans > {i} else 'P{i + 1}')"
    )
    expr(label, 'text', f"{name_expr} + ('  ·  gelé' if {f} > 0.5 else '')")

    tile = make(compositeTOP, f'tile_{i}', 250, y)  # noqa: F821
    setp(tile, operand='add')  # white text added on the disc: input order does not matter
    disc.outputConnectors[0].connect(tile)
    label.outputConnectors[0].connect(tile)
    tile.outputConnectors[0].connect(layout)

out = make(nullTOP, 'out', 800, 0)  # noqa: F821
out.inputConnectors[0].connect(layout)

print(f'[build] built {len(built)} operators in {root.path}: ' + ', '.join(built))
print(f'[build] listening for OSC on port {PORT}; view the TOP "out".')
