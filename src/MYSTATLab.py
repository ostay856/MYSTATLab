#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
MYSTATLab - battery testing with the MYSTAT potentiostat/galvanostat, and the
analysis of the data it (or another cycler) records.

    python MYSTATLab.py              the window (PyQt5, pyqtgraph; pyusb for the MYSTAT)
    python MYSTATLab.py --demo       the window with a simulated MYSTAT and cell
    python MYSTATLab.py --help       the command line: analyze, analyses, check, predict, example
    import MYSTATLab                 the analysis, recipe and ESC functions, no window

One file, in sections (search for the banners):
    THEME, device control, CELL LIBRARY, SCRIPT SKELETONS, END CONDITIONS,
    RECIPES, ESC MODEL (Plett), ANALYSIS ENGINE, DEMO CELL AND EXAMPLE DATA,
    COMMAND LINE, SCRIPT STEP FIELDS, RUN CONTROL, and - only when run as a
    program - the window: Library, Experimentation, Analysis, WORKSPACE.

Based on the MYSTAT control program by Thomas Dobbelaere, modified by Matthew
Yates and Paul Irving, and modified into MYSTATLab by Owen Stayton (2026).
License: GPL-3.0 (see LICENSE.txt).

The ESC model code derives from esctoolbox-python
(https://github.com/batterysim/esctoolbox-python), a Python version of Gregory
Plett's MATLAB ESC toolbox, used under the MIT License:

    Copyright (c) 2017 batterysim

    Permission is hereby granted, free of charge, to any person obtaining a
    copy of this software and associated documentation files (the
    "Software"), to deal in the Software without restriction, including
    without limitation the rights to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the Software, and to
    permit persons to whom the Software is furnished to do so, subject to
    the following conditions:

    The above copyright notice and this permission notice shall be included
    in all copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
    OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
    MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
    IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
    CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
    TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
    SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
"""

import sys, platform
import time, datetime, timeit
import os.path
import collections
import copy
import glob, json, re, tempfile
import logging
import pandas
import numpy as np
from scipy.optimize import nnls, minimize_scalar
from scipy.signal import dlsim, dlti

_logger = logging.getLogger("MYSTATLab")

MYSTATLAB_VERSION = "1.0.0rc4"

# The GUI, the USB driver and cellpy are imported only if present, so the
# analysis, recipe and ESC functions can be used with "import MYSTATLab" (or the
# command line) on a machine without them. The GUI refuses to start without Qt.
try:
    from PyQt5 import QtCore, QtGui, QtWidgets
    import pyqtgraph
except ImportError as _qt_exc:
    QtCore = QtGui = QtWidgets = pyqtgraph = None
    _QT_IMPORT_ERROR = _qt_exc
try:
    import usb.core, usb.util
except ImportError:
    usb = None
try:
    import cellpy                      # dQ/dV and dV/dQ, other cyclers' files
    from cellpy import ica
except ImportError:
    cellpy = ica = None

usb_vid = "0xa0a0" # Default USB vendor ID, can also be adjusted in the GUI
usb_pid = "0x0002" # Default USB product ID, can also be adjusted in the GUI
UNIT_ARG = ""            # --unit NAME: the MYSTAT this window is meant for
unit_info = {}           # the connected unit: name, serial, port, how it was identified
calibration_device = None    # the calibration last read from (or saved to) the unit's flash
_range_on_device = None  # the current range last sent to the unit
_unit_port_lock = ""     # lock file held for the connected unit's USB port
_shared_serials = set()  # USB serial numbers seen on more than one unit
current_range_list = ["200 mA", u"20 mA", u"200 \u00b5A", u"2 \u00b5A"]
shunt_calibration = [1.,1.,1.,1.] # Fine adjustment for shunt resistors, containing values of R1/1ohm, R2/10ohm, R3/1kohm, R4/100kohm (can also be adjusted in the GUI)
currentrange = 0 # Default current range (expressed as index in current_range_list)
units_list = ["Potential (V)", "Current (mA)", "DAC Code"]
dev = None # Global object which is reserved for the USB device
current_offset = 0. # Current offset in DAC counts
potential_offset = 0. # Potential offset in DAC counts
potential = 0. # Measured potential in V
current = 0. # Measured current in mA
# -- Live plot channels --------------------------------------------------------
# One buffer per plottable quantity, filled from the same place the CSV row is
# written so the graph and the file can never disagree. The window length is
# user-selectable, so the deques are rebuilt rather than fixed at 200.
CUSTOM_PLOT_CHANNELS = [
    ("time_s",        "Time",             "s"),
    ("voltage_V",     "Voltage",          "V"),
    ("current_mA",    "Current",          "mA"),
    ("charge_Ah",     "Charge capacity",  "Ah"),
    ("discharge_Ah",  "Discharge capacity", "Ah"),
    ("energy_chg_Wh", "Charge energy",    "Wh"),
    ("energy_dis_Wh", "Discharge energy", "Wh"),
    ("power_W",       "Average power",    "W"),
]
CUSTOM_PLOT_WINDOWS = [("30 s", 30), ("5 min", 300), ("30 min", 1800),
                       ("1 h", 3600), ("Full run", 0)]
custom_plot_maxlen = 4000          # samples retained; 0 in the table = unlimited
custom_plot_buffers = {k: collections.deque(maxlen=custom_plot_maxlen)
                       for k, _lbl, _u in CUSTOM_PLOT_CHANNELS}


def custom_plot_reset(maxlen=None):
    """Clear the channel buffers, optionally resizing them."""
    global custom_plot_buffers, custom_plot_maxlen
    if maxlen is not None:
        custom_plot_maxlen = maxlen
    custom_plot_buffers = {
        k: collections.deque(maxlen=(custom_plot_maxlen or None))
        for k, _lbl, _u in CUSTOM_PLOT_CHANNELS}


def custom_plot_append(**values):
    """Append one sample. Unknown keys are ignored."""
    for k, v in values.items():
        buf = custom_plot_buffers.get(k)
        if buf is not None:
            buf.append(v)


last_potential_values = collections.deque(maxlen=200)
last_current_values = collections.deque(maxlen=200)
raw_potential = 0 # Measured potential in ADC counts
raw_current = 0 # Measured current in ADC counts
last_raw_potential_values = collections.deque(maxlen=200)
last_raw_current_values = collections.deque(maxlen=200)
custom_parameters = {} # Dictionary to hold the custom program parameters
# -- Cycle data model ---------------------------------------------------------
# ccycles holds the full list of cycles. Each entry is {"name": str, "steps": list}.
# selected_cycle_idx is the cycle currently shown in the GUI editor.
# csteps is kept as a *live alias* to ccycles[selected_cycle_idx]["steps"], so all
# the existing in-place edit functions (append/pop/clear/extend/index) keep working
# unchanged. Only _select_cycle() may rebind csteps via 'global'.
# custom_currentcycle is the cycle that is currently *running* during a measurement,
# which is independent of selected_cycle_idx (the user may browse other cycles
# during a run; the runner auto-switches the displayed cycle at cycle boundaries).
ccycles = [{"name": "Cycle 1", "steps": []}]
selected_cycle_idx = 0
csteps = ccycles[0]["steps"]
custom_currentcycle = 0
custom_lines = 0
custom_directory, custom_base = "", ""
overcounter, undercounter, skipcounter = 0, 0, 0 # Global counters used for automatic current ranging
time_of_last_adcread = 0.
adcread_interval = 0.09 # ADC sampling interval (in seconds)
logging_enabled = False # Enable logging of potential and current in idle mode (can be adjusted in the GUI)
output_interval = 180.0
run_log_interval_s = 5.0   # data interval of the program in the step editor (from its script)
last_write_time = 0.0
charge_capacity = 0.0
discharge_capacity = 0.0

if platform.system() != "Windows":
    # On Linux/OSX, use the Qt timer
    busyloop_interval = 0
    qt_timer_period = 1e3*adcread_interval # convert to ms
else:
    # On MS Windows, system timing is inaccurate, so use a busy loop instead
    busyloop_interval = adcread_interval
    qt_timer_period = 0


class States:
    """Expose a named list of states to be used as a simple state machine."""
    NotConnected, Idle_Init, Idle, Measuring_Offset, Measuring_Custom, Paused_Custom = range(6)
    
state = States.NotConnected # Initial state

def current_to_string(currentrange, current_in_mA):
    """Format the measured current into a string with appropriate units and number of significant digits."""
    abs_value = abs(current_in_mA)
    if currentrange == 0:
        if abs_value <= 99.995:
            return u"%+6.2f mA"%current_in_mA
        else:
            return u"%+6.1f mA"%current_in_mA
    elif currentrange == 1:
        if abs_value <= 9.9995:
            return u"%+6.3f mA"%current_in_mA
        else:
            return u"%+6.2f mA"%current_in_mA
    elif currentrange == 2:
        if abs_value < 9.9995e-2:
            return u"%+06.2f \u00b5A"%(current_in_mA*1e3)
        else:
            return u"%+6.1f \u00b5A"%(current_in_mA*1e3)
    elif currentrange == 3:
        return u"%+6.3f \u00b5A"%(current_in_mA*1e3)
        
def potential_to_string(potential_in_V):
    """Format the measured potential into a string with appropriate units and number of significant digits."""
    return u"%+6.3f V"%potential_in_V

def twocomplement_to_decimal(msb, middlebyte, lsb):
    """Convert a 22-bit two-complement ADC value consisting of three bytes to a signed integer (see MCP3550 datasheet for details)."""
    ovh = (msb > 63) and (msb < 128) # Check for overflow high (B22 set)
    ovl = (msb > 127) # Check for overflow low (B23 set)
    combined_value = (msb%64)*2**16+middlebyte*2**8+lsb # Get rid of overflow bits
    if not ovh and not ovl:
        if msb > 31: # B21 set -> negative number
            answer = combined_value - 2**22
        else:
            answer = combined_value
    else: # overflow
        if msb > 127: # B23 set -> negative number
            answer = combined_value - 2**22
        else:
            answer = combined_value
    return answer

def decimal_to_dac_bytes(value):
    """Convert a floating-point number, ranging from -2**19 to 2**19-1, to three data bytes in the proper format for the DAC1220."""
    code = 2**19 + int(round(value)) # Convert the (signed) input value to an unsigned 20-bit integer with zero at midway
    code = np.clip(code, 0, 2**20 - 1) # If the input exceeds the boundaries of the 20-bit integer, clip it
    byte1 = code // 2**12
    byte2 = (code % 2**12) // 2**4
    byte3 = (code - byte1*2**12 - byte2*2**4)*2**4
    return bytes([byte1,byte2,byte3])
    
def dac_bytes_to_decimal(dac_bytes):
    """Convert three data bytes in the DAC1220 format to a 20-bit number ranging from -2**19 to 2**19-1."""
    code = 2**12*dac_bytes[0]+2**4*dac_bytes[1]+dac_bytes[2]/2**4
    return code - 2**19
    


def make_groupbox_indicator(title_name, default_text):
    """Make a GUI box (used for the potential, current, and status indicators)."""
    label = QtWidgets.QLabel(text=default_text, alignment=QtCore.Qt.AlignCenter)
    box = QtWidgets.QGroupBox(title=title_name, flat=False)
    format_box_for_display(box)
    layout = QtWidgets.QVBoxLayout()
    layout.addWidget(label, 0, alignment=QtCore.Qt.AlignCenter)
    layout.setSpacing(0)
    layout.setContentsMargins(30,3,30,0)
    box.setLayout(layout)
    return label, box

def add_my_tab(tab_frame, tab_name):
    """Add a tab to the tab view."""
    widget = QtWidgets.QWidget()
    tab_frame.addTab(widget, tab_name)
    return widget

# =============================================================================
# THEME  -  "bench light" palette
# -----------------------------------------------------------------------------
# One set of named colours for the whole program. Widgets never carry their own
# hex colours; they take a role from here, so the look can be changed in one
# place. Charge and discharge have fixed colours (blue / amber) everywhere a
# current is shown, which makes the sign convention (+ = charge) visible.
# =============================================================================

THEME = {
    "window":    "#F3F4F1",   # window background
    "panel":     "#FFFFFF",   # panels, inputs, graph
    "ink":       "#1F2A30",   # text
    "muted":     "#5E6A70",   # secondary text
    "rule":      "#D6DBD5",   # borders and grid lines
    "rule_dark": "#B9C0B8",   # input borders
    "select":    "#DCE7EC",   # selection background
    "trace":     "#1C5D7A",   # voltage / primary trace, accent
    "charge":    "#2E67B1",   # + current
    "discharge": "#C47A12",   # - current
    "ok":        "#2F7D4F",   # running
    "warn":      "#C47A12",   # paused / note
    "fault":     "#B3261E",   # error
}


def theme_qss():
    """Style sheet for the parts Fusion + palette do not cover. Kept short on
    purpose: combo boxes, line edits and scroll bars are left to Fusion so
    their arrows and handles keep drawing correctly."""
    t = THEME
    return """
QWidget { color: %(ink)s; }
QGroupBox { background: %(panel)s; border: 1px solid %(rule)s; border-radius: 3px;
            margin-top: 1.1em; padding-top: 4px; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px;
                   color: %(muted)s; }
QGroupBox[role="param"]::title { color: %(ink)s; font-weight: bold; }
QTabWidget::pane { border: 1px solid %(rule)s; background: %(window)s; top: -1px; }
QTabBar::tab { background: %(window)s; border: 1px solid %(rule)s; border-bottom: none;
               padding: 5px 12px; margin-right: 2px; color: %(muted)s; }
QTabBar::tab:selected { background: %(panel)s; color: %(ink)s;
                        border-top: 2px solid %(trace)s; }
QPushButton, QToolButton { background: %(panel)s; border: 1px solid %(rule_dark)s;
                           border-radius: 3px; padding: 4px 10px; }
QPushButton:hover, QToolButton:hover { border-color: %(trace)s; }
QPushButton:pressed, QToolButton:pressed, QPushButton:checked { background: %(select)s; }
QPushButton:disabled, QToolButton:disabled { color: #9AA3A6; border-color: %(rule)s; }
QPushButton[role="primary"], QToolButton[role="primary"] { background: %(trace)s;
    color: #FFFFFF; border-color: %(trace)s; font-weight: bold; }
QToolButton[role="stop"] { background: %(fault)s; color: #FFFFFF; border-color: %(fault)s;
    font-weight: bold; }
QPushButton[role="primary"]:disabled { background: %(rule)s; border-color: %(rule)s; }
QToolButton::menu-button { border-left: 1px solid %(rule)s; width: 18px; }
QMenuBar { background: %(window)s; border-bottom: 1px solid %(rule)s; }
QMenuBar::item:selected { background: %(select)s; }
QMenu { background: %(panel)s; border: 1px solid %(rule_dark)s; }
QMenu::item:selected { background: %(select)s; color: %(ink)s; }
QSplitter::handle { background: %(rule)s; }
QSplitter::handle:horizontal { width: 3px; }
QSplitter::handle:vertical { height: 3px; }
QPlainTextEdit#log { background: %(panel)s; border: none; border-top: 1px solid %(rule)s;
                     color: %(muted)s; }
QListWidget#rail { background: %(window)s; border: none; border-right: 1px solid %(rule)s;
                   outline: 0; }
QListWidget#rail::item { padding: 10px 14px; color: %(muted)s; }
QListWidget#rail::item:selected { background: %(panel)s; color: %(ink)s;
                                  border-left: 3px solid %(trace)s; }
QWidget#strip { background: %(panel)s; border-top: 1px solid %(rule)s;
                border-bottom: 1px solid %(rule)s; }
QLabel[role="muted"] { color: %(muted)s; }
QLabel[role="value"] { color: %(trace)s; font-weight: bold; }
QLabel[role="note"] { color: %(warn)s; font-weight: bold; }
QLabel[role="ok"] { color: %(ok)s; }
QLabel[role="fault"] { color: %(fault)s; font-weight: bold; }
""" % t


def apply_theme(app):
    """Fusion style + palette + style sheet. Called once, right after the
    QApplication is created."""
    try:
        app.setStyle("Fusion")
        t = THEME
        pal = QtGui.QPalette()
        C = QtGui.QColor
        pal.setColor(QtGui.QPalette.Window, C(t["window"]))
        pal.setColor(QtGui.QPalette.WindowText, C(t["ink"]))
        pal.setColor(QtGui.QPalette.Base, C(t["panel"]))
        pal.setColor(QtGui.QPalette.AlternateBase, C(t["window"]))
        pal.setColor(QtGui.QPalette.Text, C(t["ink"]))
        pal.setColor(QtGui.QPalette.Button, C(t["panel"]))
        pal.setColor(QtGui.QPalette.ButtonText, C(t["ink"]))
        pal.setColor(QtGui.QPalette.Highlight, C(t["trace"]))
        pal.setColor(QtGui.QPalette.HighlightedText, C("#FFFFFF"))
        pal.setColor(QtGui.QPalette.ToolTipBase, C(t["panel"]))
        pal.setColor(QtGui.QPalette.ToolTipText, C(t["ink"]))
        if hasattr(QtGui.QPalette, "PlaceholderText"):     # Qt >= 5.12
            pal.setColor(QtGui.QPalette.PlaceholderText, C("#8A9497"))
        app.setPalette(pal)
        app.setStyleSheet(theme_qss())
    except Exception as exc:          # never let styling stop the program
        _logger.warning("Theme not applied: %s", exc)


def set_role(widget, role):
    """Give a widget a style role from the theme (re-polished at once)."""
    widget.setProperty("role", role)
    try:
        widget.style().unpolish(widget)
        widget.style().polish(widget)
    except Exception:
        pass


def current_color(mA):
    """Charge blue / discharge amber / ink for ~0."""
    if mA > 1e-6:
        return THEME["charge"]
    if mA < -1e-6:
        return THEME["discharge"]
    return THEME["ink"]


_readout_last_sign = None


def _readout_color_current(mA):
    """Colour the current readout by direction; only restyles on a sign change."""
    global _readout_last_sign
    sign = (mA > 1e-6) - (mA < -1e-6)
    if sign != _readout_last_sign:
        _readout_last_sign = sign
        try:
            current_monitor.setStyleSheet("color: %s;" % current_color(mA))
        except NameError:
            pass


def format_box_for_display(box):
    """Indicator boxes (readouts). Styling comes from the theme style sheet."""
    set_role(box, "display")


def format_box_for_parameter(box):
    """Parameter boxes. Styling comes from the theme style sheet."""
    set_role(box, "param")

def make_foldable_box(title):
    """A parameter box whose contents fold away under the arrow in its header.
    Returns (box, body): put the contents in body. It starts open every time
    the window opens; the arrow closes and reopens it."""
    box = QtWidgets.QGroupBox("")
    format_box_for_parameter(box)
    outer = QtWidgets.QVBoxLayout(box)
    outer.setContentsMargins(3, 3, 3, 3)
    outer.setSpacing(2)
    btn = QtWidgets.QToolButton()
    btn.setCheckable(True)
    btn.setAutoRaise(True)
    btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    btn.setText(title)
    btn.setChecked(True)
    btn.setArrowType(QtCore.Qt.DownArrow)
    body = QtWidgets.QWidget()

    def _toggled(on):
        btn.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
        body.setVisible(bool(on))
    btn.toggled.connect(_toggled)
    outer.addWidget(btn)
    outer.addWidget(body)
    box.fold_button = btn
    return box, body

def make_label_entry(parent, labelname):
    """Make a labelled input field for parameter input."""
    hbox = QtWidgets.QHBoxLayout()
    label = QtWidgets.QLabel(text=labelname)
    entry = QtWidgets.QLineEdit()
    hbox.addWidget(label)
    hbox.addWidget(entry)
    parent.addLayout(hbox)
    return entry

def custom_size_font(fontsize):
    """Return the default Qt font with a custom point size."""
    myfont = QtGui.QFont()
    myfont.setPointSize(fontsize)
    return myfont

def log_message(message):
    """Log a string to the message log (the logger when there is no window)."""
    box = globals().get("statustext")
    if box is None:
        _logger.info(message)
        return
    box.appendPlainText(datetime.datetime.now().strftime("[%Y-%m-%d %H:%M:%S] ")+message)
    box.ensureCursorVisible()

def find_mystat_units():
    """
    The MYSTATs plugged in, without talking to them: [{"port", "usb_serial",
    "manufacturer", "product", "vid_pid", "dev" or "make"}]. Units held by
    another MYSTATLab window are listed but their descriptors are not read.
    """
    if DEMO_MODE:
        name = UNIT_ARG or "DEMO"
        return [{"port": "demo:" + name, "usb_serial": "DEMO-" + _sanitize_name(name),
                 "manufacturer": DemoMystat.manufacturer, "product": DemoMystat.product,
                 "vid_pid": "demo", "make": (lambda: DemoMystat(unit=name))}]
    vid = int(str(hardware_usb_vid.text()), 0)
    pid = int(str(hardware_usb_pid.text()), 0)
    busy = ports_in_use()
    out = []
    for d in usb.core.find(find_all=True, idVendor=vid, idProduct=pid) or []:
        item = {"port": usb_port_text(getattr(d, "bus", "?"), getattr(d, "port_numbers", None),
                                      getattr(d, "address", "?")),
                "dev": d, "vid_pid": "0x%04x:0x%04x" % (vid, pid),
                "usb_serial": "", "manufacturer": "", "product": ""}
        if item["port"] not in busy:
            for key, attr in (("usb_serial", "serial_number"), ("manufacturer", "manufacturer"),
                              ("product", "product")):
                try:
                    item[key] = str(getattr(d, attr) or "")
                except Exception:
                    pass                        # no permission, or no string descriptor
            try:
                # reading the strings opened the device: close it again, or on
                # Windows the window meant for this unit could not open it
                usb.util.dispose_resources(d)
            except Exception:
                pass
        out.append(item)
    return out


def _unit_choose(free, busy):
    """The unit to connect to, from those not held by another window; None if
    cancelled. Asks only when there is a choice."""
    records = list_units()
    shared = _shared_serials
    hints = [unit_hint(u, records, shared) for u in free]
    if UNIT_ARG:
        hit = [u for u, h in zip(free, hints) if h.rstrip("?") == UNIT_ARG]
        if len(hit) == 1:
            return hit[0]
    if len(free) == 1:
        return free[0]
    labels = ["%s  (USB port %s%s)" % (h or "unit not recognised yet", u["port"],
                                       ", serial %s" % u["usb_serial"] if u["usb_serial"] else "")
              for u, h in zip(free, hints)]
    ident_item = "Which is which? Identify one by unplugging it..."
    note = ""
    if busy:
        note = "\n(In use by other MYSTATLab windows: %s.)" % ", ".join(
            sorted(h.get("unit") or p for p, h in busy.items()))
    text, ok = QtWidgets.QInputDialog.getItem(
        mainwidget, "Connect", "Several MYSTATs are plugged in. Which one should this "
        "window use?%s" % note, labels + [ident_item], 0, False)
    if not ok:
        return None
    if text == ident_item:
        return _unit_identify_by_unplug(free)
    return free[labels.index(text)] if text in labels else None


def _unit_identify_by_unplug(free):
    """Find a unit by watching which one disappears when it is unplugged."""
    if not _lib_ask("Identify a MYSTAT", "Unplug the MYSTAT you want this window to use "
                    "(leave the others plugged in), then click Yes."):
        return None
    now = {u["port"] for u in find_mystat_units()}
    gone = [u for u in free if u["port"] not in now]
    if len(gone) != 1:
        _lib_msg("Identify a MYSTAT", "%d units disappeared; expected exactly one. Plug "
                 "everything back in and try again." % len(gone), "warn")
        return None
    port = gone[0]["port"]
    if not _lib_ask("Identify a MYSTAT", "That is the unit on USB port %s. Plug it back "
                    "into the same port, wait a moment, then click Yes." % port):
        return None
    again = [u for u in find_mystat_units() if u["port"] == port]
    if not again:
        _lib_msg("Identify a MYSTAT", "No MYSTAT found on USB port %s. Was it plugged "
                 "into another port? Connect again to choose." % port, "warn")
        return None
    return again[0]


def _unit_ask_name(ident, records, prompt=None):
    """A new, unused name for a unit from the user; "" if cancelled."""
    taken = {r.get("name") for r in records}
    default = UNIT_ARG if UNIT_ARG and UNIT_ARG not in taken else next_unit_name(records)
    for _try in range(5):
        text, ok = QtWidgets.QInputDialog.getText(
            mainwidget, "Name this MYSTAT", prompt or (
                "MYSTATLab has not seen this MYSTAT before (USB port %s%s).\n"
                "Give it a name - use the label on its box - so every run records "
                "which unit made it:" % (ident.get("usb_port", "?"),
                                         ", serial %s" % ident["usb_serial"]
                                         if ident.get("usb_serial") else "")),
            text=default)
        if not ok or not str(text).strip():
            return ""
        name = _sanitize_name(str(text).strip(), "")
        if name and name not in taken:
            return name
        _lib_msg("Name this MYSTAT", "'%s' is already the name of another unit." % name,
                 "warn")
        default = name
    return ""


def _unit_identify(chosen):
    """After Connect: which registered unit this is, named by the user if new.
    Sets unit_info and updates the registry (last seen, calibration history)."""
    global unit_info
    ident = {"usb_serial": chosen.get("usb_serial", ""), "usb_port": chosen["port"],
             "manufacturer": chosen.get("manufacturer", ""),
             "product": chosen.get("product", ""), "vid_pid": chosen.get("vid_pid", ""),
             "calibration": dict(calibration_device) if calibration_device else None}
    records = list_units()
    rec, how, why = match_unit(ident, records, _shared_serials)
    source = "read at connect"
    if rec is not None and how == "confirm":
        if _lib_ask("Which MYSTAT is this?", "This may be %s: %s.\n\nIs it %s?%s"
                    % (rec["name"], why, rec["name"],
                       "\n\n(If it was recalibrated, answer Yes: the new calibration "
                       "is added to its history.)" if "calibration" in why else "")):
            why = "confirmed by the user: " + why
            source = "read at connect (confirmed: recalibrated)"
        else:
            rec = None
    if rec is None:
        name = _unit_ask_name(ident, records)
        if name:
            rec = new_unit_record(name, ident)
            why = "named at connect"
    if rec is not None:
        unit_seen(rec, ident)
        if rec.get("usb_serial") and rec["usb_serial"] in _shared_serials:
            rec["serial_shared"] = True
        unit_note_calibration(rec, ident["calibration"], source)
        try:
            save_unit(rec)
        except Exception as exc:
            log_message("Could not save the unit record: %s" % exc)
    unit_info = {"name": rec["name"] if rec else "", "usb_serial": ident["usb_serial"],
                 "vid_pid": ident["vid_pid"], "manufacturer": ident["manufacturer"],
                 "product": ident["product"], "usb_port": ident["usb_port"],
                 "identified_by": why if rec else "not named"}
    if _unit_port_lock:
        lock_acquire(_unit_port_lock, port=ident["usb_port"], unit=unit_info["name"])
    if UNIT_ARG and unit_info["name"] and unit_info["name"] != UNIT_ARG:
        _lib_msg("Connect", "This window was started for %s, but the MYSTAT connected is "
                 "%s." % (UNIT_ARG, unit_info["name"]), "warn")
    log_message("Connected to %s (%s)." % (unit_info["name"] or "an unnamed MYSTAT",
                                          unit_info["identified_by"]))
    _unit_refresh_display()
    seq_load_pointer()                  # this unit's sequence, if it had one


def unit_record_calibration(source):
    """After calibration is saved to the unit: add it to the unit's history."""
    if not unit_info.get("name") or not calibration_device:
        return
    rec = load_unit(unit_info["name"])
    if rec is None:
        return
    if unit_note_calibration(rec, calibration_device, source):
        try:
            save_unit(rec)
            log_message("Calibration of %s recorded in its history." % rec["name"])
        except Exception as exc:
            log_message("Could not save the unit record: %s" % exc)


def unit_rename():
    """Name or rename the connected unit (Device page)."""
    global unit_info
    if dev is None:
        not_connected_errormessage()
        return
    records = list_units()
    old = unit_info.get("name", "")
    ident = {"usb_serial": unit_info.get("usb_serial", ""), "usb_port": unit_info.get("usb_port", ""),
             "manufacturer": unit_info.get("manufacturer", ""),
             "product": unit_info.get("product", ""),
             "calibration": dict(calibration_device) if calibration_device else None}
    name = _unit_ask_name(ident, records, prompt=(
        "New name for %s (runs already recorded keep the old name):" % old if old else
        "Name for this MYSTAT - use the label on its box:"))
    if not name:
        return
    rec = load_unit(old) if old else None
    if rec is None:
        rec = new_unit_record(name, ident)
    else:
        rec.setdefault("previous_names", []).append({"name": old, "until": _now_str()})
    rec["name"] = name
    try:
        save_unit(rec)
        if old and os.path.abspath(unit_file(old)) != os.path.abspath(unit_file(name)):
            os.remove(unit_file(old))
    except Exception as exc:
        _lib_msg("Rename", "Could not save the unit record: %s" % exc, "err")
        return
    unit_info["name"] = name
    unit_info["identified_by"] = "renamed from %s" % old if old else "named on the Device page"
    if _unit_port_lock:
        lock_acquire(_unit_port_lock, port=unit_info.get("usb_port", ""), unit=name)
    log_message("This MYSTAT is now named %s." % name)
    _unit_refresh_display()


def window_title():
    t = "MYSTATLab %s" % MYSTATLAB_VERSION
    if unit_info.get("name"):
        t += "  -  %s" % unit_info["name"]
    elif UNIT_ARG:
        t += "  -  %s (not connected)" % UNIT_ARG
    if DEMO_MODE:
        t += "  -  DEMO (simulated MYSTAT, no measurements)"
    return t


def _unit_refresh_display():
    try:
        if dev is None:
            hardware_device_info_text.setText("Unit: not connected")
        else:
            cd = calibration_device or {}
            hardware_device_info_text.setText(
                "Unit: %s\nIdentified by: %s\nManufacturer: %s\nProduct: %s\n"
                "Serial #: %s\nUSB port: %s\nCalibration stored on the unit: %s" % (
                    unit_info.get("name") or "(not named - Rename to name it)",
                    unit_info.get("identified_by", ""), unit_info.get("manufacturer", ""),
                    unit_info.get("product", ""), unit_info.get("usb_serial", "") or "-",
                    unit_info.get("usb_port", ""),
                    "complete" if calibration_complete(cd) else "incomplete or none"))
        win.setWindowTitle(window_title())
    except NameError:
        pass
    try:
        runctl_refresh()
    except NameError:
        pass


def connect_disconnect_usb():
    """Toggle the USB device between connected and disconnected states."""
    global dev, state, unit_info, calibration_device, _range_on_device, _unit_port_lock
    if dev is not None: # If the device is already connected, then this function should disconnect it
        if not isinstance(dev, DemoMystat):
            try:
                usb.util.dispose_resources(dev)
            except Exception:
                pass
        dev = None
        state = States.NotConnected
        if _unit_port_lock:
            lock_release(_unit_port_lock)
        _unit_port_lock = ""
        log_message("USB Interface disconnected (%s)." % (unit_info.get("name") or "unnamed unit"))
        unit_info, calibration_device, _range_on_device = {}, None, None
        hardware_usb_connectButton.setText("Connect")
        _unit_refresh_display()
        return
    # Otherwise, try to connect
    if not DEMO_MODE and usb is None:
        QtWidgets.QMessageBox.critical(mainwidget, "USB driver missing",
                                       "pyusb is not installed (pip install pyusb).")
        return
    try:
        units = find_mystat_units()
    except ValueError:
        QtWidgets.QMessageBox.critical(mainwidget, "USB", "The VID and PID must be numbers "
                                       "(e.g. 0xa0a0).")
        return
    except Exception as exc:
        QtWidgets.QMessageBox.critical(mainwidget, "USB", "Could not list USB devices: %s" % exc)
        return
    busy = ports_in_use()
    free = [u for u in units if u["port"] not in busy]
    _shared_serials.update(mark_shared_serials([u["usb_serial"] for u in units], list_units()))
    if not units:
        QtWidgets.QMessageBox.critical(mainwidget, "USB Device Not Found", "No USB device was found with VID %s and PID %s. Verify the vendor/product ID and check the USB connection."%(hardware_usb_vid.text(), hardware_usb_pid.text()))
        return
    if not free:
        QtWidgets.QMessageBox.critical(mainwidget, "MYSTAT in use", "Every MYSTAT plugged in is "
                                       "used by another MYSTATLab window (%s)." % ", ".join(
                                           sorted(h.get("unit") or p for p, h in busy.items())))
        return
    chosen = _unit_choose(free, busy)
    if chosen is None:
        return
    lock = port_lock_path(chosen["port"])
    ok_, holder = lock_acquire(lock, port=chosen["port"])
    if not ok_:
        QtWidgets.QMessageBox.critical(mainwidget, "MYSTAT in use", "The MYSTAT on USB port %s "
                                       "is used by another MYSTATLab window (%s, process %s)."
                                       % (chosen["port"], holder.get("unit") or "unnamed",
                                          holder.get("pid")))
        return
    _unit_port_lock = lock
    dev = chosen["make"]() if "make" in chosen else chosen["dev"]
    unit_info, calibration_device, _range_on_device = {}, None, None
    if DEMO_MODE:
        log_message("DEMO: connected to a simulated MYSTAT with the demo cell (%s). "
                    "Readings are simulated, not measured." % DEMO_CELL_ID)
    hardware_usb_connectButton.setText("Disconnect")
    log_message("USB Interface connected (port %s)." % chosen["port"])
    try:
        get_calibration()
    except ValueError:
        pass # In case the device is not yet calibrated
    except Exception as exc:
        dev = None
        lock_release(lock)
        _unit_port_lock = ""
        hardware_usb_connectButton.setText("Connect")
        QtWidgets.QMessageBox.critical(mainwidget, "USB", "Could not talk to the MYSTAT on USB "
                                       "port %s: %s\n\nIs another program using it?"
                                       % (chosen["port"], exc))
        return
    try:
        set_cell_status(False) # Cell off
        set_control_mode(False) # Potentiostatic control
        set_current_range() # Read current range from GUI
        state = States.Idle_Init # Start idle mode
    except ValueError:
        pass
    _unit_identify(chosen)

def not_connected_errormessage():
    """Generate an error message stating that the device is not connected."""
    QtWidgets.QMessageBox.critical(mainwidget, "Not connected", "This command cannot be executed because the USB device is not connected. Press the \"Connect\" button and try again.")
    
def check_state(desired_states):
    """Check if the current state is in a given list. If so, return True; otherwise, show an error message and return False."""
    if state not in desired_states:
        if state == 0:
            not_connected_errormessage()
        else:
            QtWidgets.QMessageBox.critical(mainwidget, "Error", "This command cannot be executed in the current state.")
        return False
    else:
        return True

def send_command(command_string, expected_response, log_msg=None):
    """Send a command string to the USB device and check the response; optionally logs a message to the message log."""
    if dev is not None: # Make sure it's connected
        dev.write(0x01,command_string) # 0x01 = write address of EP1
        response = bytes(dev.read(0x81,64)) # 0x81 = read address of EP1
        if response != expected_response:
            QtWidgets.QMessageBox.critical(mainwidget, "Unexpected Response", "The command \"%s\" resulted in an unexpected response. The expected response was \"%s\"; the actual response was \"%s\""%(command_string,expected_response.decode("ascii"),response.decode("ascii")))
        else:
            if log_msg != None:
                log_message(log_msg)
        return True
    else:
        not_connected_errormessage()
        return False
        
cell_relay_on = False      # last commanded relay state (for open-circuit steps)


def set_cell_status(cell_on_boolean):
    """Switch the cell connection (True = cell on, False = cell off)."""
    global cell_relay_on
    cell_relay_on = bool(cell_on_boolean)
    if cell_on_boolean:
        if send_command(b'CELL ON', b'OK'):
            cell_status_monitor.setText("CELL ON")
    else:
        if send_command(b'CELL OFF', b'OK'):
            cell_status_monitor.setText("CELL OFF")

def set_control_mode(galvanostatic_boolean):
    """Switch the control mode (True = galvanostatic, False = potentiostatic)."""
    if galvanostatic_boolean:
        if send_command(b'GALVANOSTATIC', b'OK'):
            control_mode_monitor.setText("GALVANOSTATIC")
    else:
        if send_command(b'POTENTIOSTATIC', b'OK'):
            control_mode_monitor.setText("POTENTIOSTATIC")

def set_current_range(by=""):
    """Switch the current range based on the GUI dropdown selection."""
    global currentrange, _range_on_device
    index = hardware_manual_control_range_dropdown.currentIndex()
    commandstring = [b'RANGE 1',b'RANGE 2',b'RANGE 3',b'RANGE 4'][index]
    if send_command(commandstring, b'OK'):
        current_range_monitor.setText(current_range_list[index])
        currentrange = index
        if _range_on_device is not None and index != _range_on_device and run_record is not None:
            run_event("current range", **{
                "from": MYSTAT_CONVERSION["ranges"][_range_on_device],
                "to": MYSTAT_CONVERSION["ranges"][index],
                "by": (by or "step") if isinstance(by, str) else "Device page",
                "cycle": custom_currentcycle + 1, "step": custom_currentstep + 1})
        _range_on_device = index

def auto_current_range():
    """Automatically switch the current range based on the measured current; returns a number of measurements to skip (to suppress artifacts)."""
    global currentrange, overcounter, undercounter
    if currentrange == 0:
        relativecurrent = abs(current/(2000.))
    elif currentrange == 1:
        relativecurrent = abs(current/(20.))
    elif currentrange == 2:
        relativecurrent = abs(current/(0.2))
    elif currentrange == 3:
        relativecurrent = abs(current/(0.002))
    if relativecurrent > 1.05 and currentrange != 0: # Switch to higher current range (if possible) after three detections
        overcounter += 1
    else:
        overcounter = 0
    if relativecurrent < 0.0095 and currentrange != 3: # Switch to lower current range (if possible) after three detections
        undercounter += 1
    else:
        undercounter = 0
    if overcounter > 3:
        currentrange -= 1
        hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
        set_current_range("auto range")
        overcounter = 0
        return 2 # Skip next two measurements to suppress artifacts
    elif undercounter > 3:
        currentrange += 1
        hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
        set_current_range("auto range")
        undercounter = 0
        return 2 # Skip next two measurements to suppress artifacts
    else:
        return 0
        
def current_range_from_current(current):
    """Return the current range that best corresponds to a given current."""
    current = abs(current)
    if current <= 0.002:
        return 3 # Lowest current range (2 uA)
    elif current <= 0.2:
        return 2 # Intermediate current range (200 uA)
    elif current <= 20.:
        return 1 # Intermediate current range (20 mA)
    else:
        return 0 # Highest current range (200 mA)


def _cal_device_update(**values):
    """Keep calibration_device (what the unit's flash holds) up to date."""
    global calibration_device
    cal = dict(calibration_device or calibration_record())
    cal.update(values)
    calibration_device = calibration_record(**{k: cal.get(k) for k in (
        "potential_offset", "current_offset", "shunt", "dac_offset", "dac_gain")})


def calibration_in_use():
    """The offsets and shunt factors MYSTATLab converts readings with now (the
    Device page fields), and the DAC calibration held by the unit."""
    cd = calibration_device or {}
    return calibration_record(potential_offset, current_offset, list(shunt_calibration),
                              cd.get("dac_offset"), cd.get("dac_gain"))


def set_offset():
    """Save offset values to the device's flash memory."""
    if send_command(b'OFFSETSAVE '+decimal_to_dac_bytes(potential_offset)+decimal_to_dac_bytes(current_offset), b'OK', "Offset values saved to flash memory."):
        _cal_device_update(potential_offset=potential_offset, current_offset=current_offset)

def get_offset():
    """Retrieve offset values from the device's flash memory."""
    global potential_offset, current_offset
    if dev is not None: # Make sure it's connected
        dev.write(0x01,b'OFFSETREAD') # 0x01 = write address of EP1
        response = bytes(dev.read(0x81,64)) # 0x81 = read address of EP1
        if response != bytes([255,255,255,255,255,255]): # If no offset value has been stored, all bits will be set
            potential_offset = dac_bytes_to_decimal(response[0:3])
            current_offset = dac_bytes_to_decimal(response[3:6])    
            hardware_calibration_potential_offset.setText("%d"%potential_offset)
            hardware_calibration_current_offset.setText("%d"%current_offset)    
            _cal_device_update(potential_offset=potential_offset, current_offset=current_offset)
            log_message("Offset values read from flash memory.")
        else:
            _cal_device_update(potential_offset=None, current_offset=None)
            log_message("No offset values were found in flash memory.")
    else:
        not_connected_errormessage()

def float_to_twobytes(value):
    """Convert a floating-point number ranging from -2^15 to 2^15-1 to a 16-bit representation stored in two bytes."""
    code = 2**15 + int(round(value))
    code = np.clip(code, 0, 2**16 - 1) # If the code exceeds the boundaries of a 16-bit integer, clip it
    byte1 = code // 2**8
    byte2 = code % 2**8
    return bytes([byte1,byte2])

def twobytes_to_float(bytes_in):
    """Convert two bytes to a number ranging from -2^15 to 2^15-1."""
    code = 2**8*bytes_in[0]+bytes_in[1]
    return float(code - 2**15)

def set_shunt_calibration():
    """Save shunt calibration values to the device's flash memory."""
    if send_command(b'SHUNTCALSAVE '+float_to_twobytes((shunt_calibration[0]-1.)*1e5)+float_to_twobytes((shunt_calibration[1]-1.)*1e5)+float_to_twobytes((shunt_calibration[2]-1.)*1e5)+float_to_twobytes((shunt_calibration[3]-1.)*1e5), b'OK', "Shunt calibration values saved to flash memory."):
        # as the flash stores it (steps of 1e-5)
        _cal_device_update(shunt=[1. + twobytes_to_float(float_to_twobytes((x - 1.) * 1e5)) / 1e5
                                  for x in shunt_calibration])

def get_shunt_calibration():
    """Retrieve shunt calibration values from the device's flash memory."""
    if dev is not None: # Make sure it's connected
        dev.write(0x01,b'SHUNTCALREAD') # 0x01 = write address of EP1
        response = bytes(dev.read(0x81,64)) # 0x81 = read address of EP1
        if response != bytes([255,255,255,255,255,255]): # If no calibration value has been stored, all bits are set
            for i in range(0,4):
                shunt_calibration[i] = 1.+twobytes_to_float(response[2*i:2*i+2])/1e5 # Yields an adjustment range from 0.672 to 1.328
                hardware_calibration_shuntvalues[i].setText("%.4f"%shunt_calibration[i])
            _cal_device_update(shunt=list(shunt_calibration))
            log_message("Shunt calibration values read from flash memory.")
        else:
            _cal_device_update(shunt=None)
            log_message("No shunt calibration values were found in flash memory.")
    else:
        not_connected_errormessage()

def zero_offset():
    """Calculate offset values in order to zero the potential and current."""
    if not check_state([States.Idle]):
        return # Device needs to be in the idle state for this
    pot_offs = int(round(np.average(list(last_raw_potential_values)))) # Average potential offset
    cur_offs = int(round(np.average(list(last_raw_current_values)))) # Average current offset
    hardware_calibration_potential_offset.setText("%d"%pot_offs)
    hardware_calibration_current_offset.setText("%d"%cur_offs)
    offset_changed_callback()

def offset_changed_callback():
    """Set the potential and current offset from the input fields."""
    global potential_offset, current_offset
    _before = calibration_in_use()
    try:
        potential_offset = int(hardware_calibration_potential_offset.text())
        hardware_calibration_potential_offset.setStyleSheet("")
    except ValueError: # If the input field cannot be interpreted as a number, color it red
        hardware_calibration_potential_offset.setStyleSheet("QLineEdit { background: red; }")
    try:
        current_offset = int(hardware_calibration_current_offset.text())
        hardware_calibration_current_offset.setStyleSheet("")
    except ValueError: # If the input field cannot be interpreted as a number, color it red
        hardware_calibration_current_offset.setStyleSheet("QLineEdit { background: red; }")
    _cal_edit_event(_before)

def _cal_edit_event(before):
    """A calibration value changed during a run: the record says so."""
    if run_record is None:
        return
    diff = calibration_diff(before, calibration_in_use())
    if diff:
        run_event("calibration changed", changed=diff,
                  note="edited on the Device page during the run")

def shunt_calibration_changed_callback():
    """Set the shunt calibration values from the input fields."""
    _before = calibration_in_use()
    for i in range(0,4):
        try:
            shunt_calibration[i] = float(hardware_calibration_shuntvalues[i].text())
            hardware_calibration_shuntvalues[i].setStyleSheet("")
        except ValueError: # If the input field cannot be interpreted as a number, color it red
            hardware_calibration_shuntvalues[i].setStyleSheet("QLineEdit { background: red; }")
    _cal_edit_event(_before)

def set_dac_calibration():
    """Save DAC calibration values to the DAC and the device's flash memory."""
    try:
        dac_offset = int(hardware_calibration_dac_offset.text())
        hardware_calibration_dac_offset.setStyleSheet("")
    except ValueError: # If the input field cannot be interpreted as a number, color it red
        hardware_calibration_dac_offset.setStyleSheet("QLineEdit { background: red; }")
        return
    try:
        dac_gain = int(hardware_calibration_dac_gain.text())
        hardware_calibration_dac_gain.setStyleSheet("")
    except ValueError: # If the input field cannot be interpreted as a number, color it red
        hardware_calibration_dac_gain.setStyleSheet("QLineEdit { background: red; }")
        return
    if send_command(b'DACCALSET '+decimal_to_dac_bytes(dac_offset)+decimal_to_dac_bytes(dac_gain-2**19), b'OK', "DAC calibration saved to flash memory."):
        _cal_device_update(dac_offset=dac_offset, dac_gain=dac_gain)

def get_dac_calibration():
    """Retrieve DAC calibration values from the device's flash memory."""
    if dev is not None: # Make sure it's connected
        dev.write(0x01,b'DACCALGET') # 0x01 = write address of EP1
        response = bytes(dev.read(0x81,64)) # 0x81 = write address of EP1
        if response != bytes([255,255,255,255,255,255]): # If no calibration value has been stored, all bits are set
            dac_offset = dac_bytes_to_decimal(response[0:3])
            dac_gain = dac_bytes_to_decimal(response[3:6])+2**19
            hardware_calibration_dac_offset.setText("%d"%dac_offset)
            hardware_calibration_dac_gain.setText("%d"%dac_gain)
            _cal_device_update(dac_offset=dac_offset, dac_gain=dac_gain)
            log_message("DAC calibration read from flash memory.")
        else:
            _cal_device_update(dac_offset=None, dac_gain=None)
            log_message("No DAC calibration values were found in flash memory.")
    else:
        not_connected_errormessage()

def set_calibration():
    """Save all calibration values to the device's flash memory."""
    set_dac_calibration()
    set_offset()
    set_shunt_calibration()
    unit_record_calibration("saved to the unit from the Device page")

def get_calibration():
    """Retrieve all calibration values from the device's flash memory."""
    get_dac_calibration()
    get_offset()
    get_shunt_calibration()

def dac_calibrate():
    """Activate the automatic DAC1220 calibration function and retrieve the results."""
    send_command(b'DACCAL', b'OK', "DAC calibration performed.")
    get_dac_calibration()
    unit_record_calibration("DAC auto-calibration")

def set_output(value_units_index, value):
    """Output data to the DAC; units can be either V (index 0), mA (index 1), or raw counts (index 2)."""
    if value_units_index == 0:
        send_command(b'DACSET '+decimal_to_dac_bytes(value/13.4*2.**19+int(round(potential_offset/4.))), b'OK')
    elif value_units_index == 1:
        if currentrange == 0:
            send_command(b'DACSET '+decimal_to_dac_bytes(value/(250./shunt_calibration[currentrange])*2.**19+int(round(current_offset/4.))), b'OK')
        if currentrange == 1:
            send_command(b'DACSET '+decimal_to_dac_bytes(value/(25./shunt_calibration[currentrange])*2.**19+int(round(current_offset/4.))), b'OK')
        if currentrange == 2:
            send_command(b'DACSET '+decimal_to_dac_bytes(value/(0.25/shunt_calibration[currentrange])*2.**19+int(round(current_offset/4.))), b'OK')
        if currentrange == 3:
            send_command(b'DACSET '+decimal_to_dac_bytes(value/(0.0025/shunt_calibration[currentrange])*2.**19+int(round(current_offset/4.))), b'OK')
    elif value_units_index == 2:
        send_command(b'DACSET '+decimal_to_dac_bytes(value), b'OK')

def set_output_from_gui():
    """Output data to the DAC from the GUI input field (hardware tab, manual control)."""
    value_units_index = hardware_manual_control_output_dropdown.currentIndex()
    if value_units_index == 0: # Potential (V)
        try:
            value = float(hardware_manual_control_output_entry.text())        
        except ValueError:
            QtWidgets.QMessageBox.critical(mainwidget, "Not a number", "The value you have entered is not a floating-point number.")
            return
    elif value_units_index == 1: # Current (mA)
        try:
            value = float(hardware_manual_control_output_entry.text())
        except ValueError:
            QtWidgets.QMessageBox.critical(mainwidget, "Not a number", "The value you have entered is not a floating-point number.")
            return
    elif value_units_index == 2: # DAC Code
        try:
            value = int(hardware_manual_control_output_entry.text())
        except ValueError:
            QtWidgets.QMessageBox.critical(mainwidget, "Not a number", "The value you have entered is not an integer number.")
            return
    else:
        return
    set_output(value_units_index, value)

def wait_for_adcread():
    """Wait for the duration specified in the busyloop_interval."""
    if busyloop_interval == 0:
        return # On Linux/Mac, system timing is used instead of the busyloop
    else:
        time.sleep(busyloop_interval/2.) # Sleep for some time to prevent wasting too many CPU cycles
        app.processEvents() # Update the GUI
        while timeit.default_timer() < time_of_last_adcread + busyloop_interval:
            pass # Busy loop (this is the only way to get accurate timing on MS Windows)

def read_potential_current():
    """Read the most recent potential and current values from the device's ADC."""
    global potential, current, raw_potential, raw_current, time_of_last_adcread
    wait_for_adcread()
    time_of_last_adcread = timeit.default_timer()
    dev.write(0x01,b'ADCREAD') # 0x01 = write address of EP1
    response = bytes(dev.read(0x81,64)) # 0x81 = read address of EP1
    if response != b'WAIT': # 'WAIT' is received if a conversion has not yet finished
        raw_potential = twocomplement_to_decimal(response[0], response[1], response[2])
        raw_current = twocomplement_to_decimal(response[3], response[4], response[5])
        potential = (raw_potential-potential_offset)/2097152.*13.4 # Calculate potential in V, compensating for offset
        if currentrange == 0:# Calculate current in mA, taking current range into account and compensating for offset
            current = (raw_current-current_offset)/2097152.*250./(shunt_calibration[currentrange])
        elif currentrange == 1:
            current = (raw_current-current_offset)/2097152.*25./(shunt_calibration[currentrange])
        elif currentrange == 2:
            current = (raw_current-current_offset)/2097152.*0.25/(shunt_calibration[currentrange])
        elif currentrange == 3:
            current = (raw_current-current_offset)/2097152.*0.0025/(shunt_calibration[currentrange])
        potential_monitor.setText(potential_to_string(potential))
        current_monitor.setText(current_to_string(currentrange, current))
        _readout_color_current(current)
        if logging_enabled: # If enabled, all measurements are appended to an output file (even in idle mode)
            try:
                # tab-separated: time (s), potential (V), current (A)
                with open(hardware_log_filename.text(), 'a') as _hlf:
                    _hlf.write("%.2f\t%e\t%e\n" % (time_of_last_adcread, potential, current*1e-3))
            except Exception:
                QtWidgets.QMessageBox.critical(mainwidget, "Logging error!", "Logging error!")
                hardware_log_checkbox.setChecked(False) # Disable logging in case of file errors

def idle_init():
    """Enter the Idle state."""
    global state
    state = States.Idle

def update_live_graph():
    """Keep the last 200 readings (used by the offset calibration)."""
    last_potential_values.append(potential)
    last_current_values.append(current)
    last_raw_potential_values.append(raw_potential)
    last_raw_current_values.append(raw_current)

def choose_file(file_entry_field, questionstring, file_filter="CSV files (*.csv)"):
    """Open a file dialog and write the path of the selected file to a given entry field."""
    filedialog = QtWidgets.QFileDialog()
    file_entry_field.setText(filedialog.getSaveFileName(mainwidget, questionstring, "", file_filter, options=QtWidgets.QFileDialog.DontConfirmOverwrite)[0])

def emergency_shutdown():
    '''Sets 0 mA and switches the cell off if the current is above 220 mA.'''
    global current, state
    if np.absolute(current) > 220.:
        if state in (States.Measuring_Custom, States.Paused_Custom):
            # The run stays resumable (status unchanged); the record says why
            # it stopped.
            run_event("emergency shutdown", I_mA=round(float(current), 2),
                      cycle=custom_currentcycle + 1, step=custom_currentstep + 1,
                      unit=unit_info.get("name", ""))
            try:
                custom_outputfile_raw.close()
            except Exception:
                pass
        if state != States.Idle:
            state = States.Idle
        set_control_mode(True)
        set_output(1,0.)
        set_cell_status(False)      # and open the cell relay
        try:
            runctl_refresh()
        except NameError:
            pass
        QtWidgets.QMessageBox.critical(mainwidget, "Warning!", "The current exceeded the "
                                       "MYSTAT's maximum (200 mA)%s. The output was set to "
                                       "0 mA and the cell switched off." % (
                                           " on %s" % unit_info["name"]
                                           if unit_info.get("name") else ""))
        
def validate_file(filename):
    """Check if a filename can be written to. If so, return True."""
    if os.path.isfile(filename):
        if QtWidgets.QMessageBox.question(mainwidget, "File exists", "The specified output file already exists. Do you want to overwrite it?", QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            return False
    try:
        tryfile = open(filename, 'w', 1)
        tryfile.close()
        return True
    except IOError:
        QtWidgets.QMessageBox.critical(mainwidget, "File error", "The specified output file path is not valid.")
        return False


def toggle_logging(checkbox_state):
    """Enable or disable logging of measurements to a file based on the state of a checkbox (2 means checked)."""
    global logging_enabled
    logging_enabled = (checkbox_state == 2)








        

    





# -- Custom App Step Modes ------------------------------------------------------
# Steps are stored as dicts in the global csteps list.  Each dict always has a
# 'mode' key plus the keys relevant to that mode:
#
#  0  PS-Timed         Potentiostatic, hold voltage V for duration T (s)
#  1  PS-UntilI        Potentiostatic, hold voltage V until I < Imin or I > Imax (mA)
#  2  PS-Timed+I       Potentiostatic, hold voltage V for T (s) OR until |I| > Icut (mA)
#  3  GS-Timed         Galvanostatic,  hold current I (mA) for duration T (s)
#  4  GS-UntilV        Galvanostatic,  hold current I (mA) until V < Vmin or V > Vmax
#  5  GS-Timed+V       Galvanostatic,  hold current I (mA) for T (s) OR until V limit
#  6  Auto-I V-Hold    Auto-adjust I (mA) each cycle to drive V toward Vtgt (V)
#  7  Dynamic          Play back a time-varying current profile (e.g. UDDS)
#  8  Dither           Potentiostatic chirp: V(t) = V + amp*sin(t^p / (pi*K))
# ------------------------------------------------------------------------------

CUSTOM_MODE_NAMES = [
    "PS - Hold V, Timed",            # 0
    "PS - Hold V, Until I limit",    # 1
    "GS - Hold I, Timed",            # 2
    "GS - Hold I, Until V limit",    # 3
    "Auto-I V-Hold",                 # 4
    "Dynamic - Current Profile",     # 5
    "Dither",                        # 6
    "Waveform Profile (V or I)",     # 7
    "Open circuit (cell off), Timed",  # 8
]

# Mode 8 is the state the MYSTAT is left in by Connect: cell relay open,
# potentiostatic, nothing driven - the voltage is still measured and logged.
# Unlike a 0 mA rest (mode 2) the cell is not connected to the output at all.
MODE_OPEN_CIRCUIT = 8


def mode_table_compatible(saved):
    """A script stamped with an older, shorter mode table is still valid when
    that table is the start of the current one (modes are only ever added at
    the end)."""
    saved = list(saved or [])
    return saved == list(CUSTOM_MODE_NAMES)[:len(saved)]



dither_current = 0.0   # Persists the live current setpoint used during Auto-I V-Hold (Mode 6) steps
chirp_v_set = 0.0      # Persists the live commanded voltage during Dither (Mode 8) steps
ramp_current = 0.0     # Persists the live current setpoint used during acclimate ramps
dyn_profile_current = 0.0  # Live current setpoint during dynamic profile playback
dyn_profile_index = 0      # Current index into the profile array
dyn_profile_loop = 0       # Current loop number
dyn_check_active = False   # True while the 0 mA end-of-loop check rest is running
dyn_check_start = 0.0      # elapsed_step at which the current check rest began
dyn_check_sum = 0.0        # running sum of voltage samples during the check
dyn_check_n = 0            # number of voltage samples in the check
dyn_check_total = 0.0      # cumulative time spent in checks (excluded from profile clock)

# Mode 7 (Waveform Profile) playback state - independent of the mode 5 globals
wf_output_value = 0.0      # value currently commanded (mA or V per control mode)
wf_index = 0               # index into the waveform
wf_loop = 0                # completed loop count

# Built-in UDDS drive-cycle profile (1370 points, 1-second intervals, in Amps)
UDDS_PROFILE_RAW = [
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.3823, -1.1017, -1.665, -2.4526, -3.0432, -3.4383, -0.87647, -1.452, -4.2781,
    -2.0705, -1.647, -0.64251, 0.14223, 0.37147, 0.36196, 0.24336, 0.34419, 2.4679, 1.5457,
    -0.30511, -0.65534, -0.66836, -0.92799, -1.7388, -3.1551, -3.5063, -3.1505, -0.82876, -0.12776,
    -0.30059, 1.1905, 2.1659, 1.5575, 0.89464, -0.32348, -2.7903, -3.4132, -3.2937, -3.2237,
    -2.3216, -1.2673, -1.0965, -0.72262, 0.15334, -0.33218, -0.90025, -0.71607, -0.33563, -0.33391,
    -0.52211, -1.4833, -1.5151, -0.74571, 0.020392, 0.28835, -0.72262, -1.3119, -1.7349, -0.55755,
    0.019866, -1.3512, -1.7852, -2.2523, -2.9827, -2.1935, -1.7884, -1.3548, -1.3703, -1.3858,
    -0.68596, -0.21285, -0.44478, -0.44267, -0.90906, -1.6235, 0.16859, 0.32817, 0.16728, -1.3394,
    -1.8217, -1.6176, -1.1622, -0.93103, -0.45544, 0.33149, 0.48776, -0.89095, -1.36, -1.8485,
    -1.8822, -2.1615, -1.7077, -1.2296, -0.23701, 0.3395, 4.4929, 4.3138, 3.7936, 3.2689,
    2.7403, 2.2084, 1.6737, 1.137, 0.59869, 0.085033, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.47836, -1.3745, -2.2717, -3.1708, -4.0726, -4.9781,
    -4.3107, -4.242, -3.4213, -1.7636, 0.57323, 0.42559, 0.15373, -1.1013, -0.92045, -0.92857,
    -1.3343, -3.4217, 0.58854, 2.973, 1.2641, 3.3805, 1.4032, 0.20697, -1.5836, -1.0826,
    -2.4753, -4.007, -4.6195, -6.1285, -7.7414, -8.1, -8.0412, -3.9809, -6.8127, -4.6643,
    -6.1143, -5.6994, -6.6014, -4.3592, -4.0983, -3.8153, -1.2973, -0.56509, -0.92339, -0.55629,
    -1.275, -1.275, -1.275, -1.275, -2.0026, -2.0145, -3.133, -3.549, -3.6042, -2.8938,
    -3.3107, -3.7442, -3.0116, -3.4409, -4.2896, -5.5916, -5.3019, -3.7188, -2.9154, -2.0874,
    -1.2441, -0.3946, -1.6469, -2.4918, -2.9308, -3.3822, -2.5546, -3.4336, -2.597, -3.048,
    -2.1945, -1.7627, -0.8885, -1.7514, -1.7514, -1.7514, -1.7514, -1.7514, -1.3155, -0.44259,
    -0.43275, 0.87939, 0.2977, 0.013865, -0.78989, -0.36725, -1.1847, -2.8391, -2.0262, -2.0323,
    -1.6202, -0.37023, 0.026224, 0.032187, 0.038006, 0.32219, -2.7272, 0.046469, -1.1104, -0.70643,
    -0.69949, -1.8847, -2.2901, -2.7052, -3.1323, -3.5738, -3.6188, -3.6641, -5.3994, -3.7926,
    -2.5475, -3.425, -1.7234, -0.86004, 0.58487, 0.87977, 1.4534, 2.005, 1.705, -1.4865,
    -1.4865, 0.058571, 1.6788, -1.0316, -1.7999, -1.0316, 0.077192, -1.0116, -1.3895, -1.3895,
    0.082977, 0.34729, 0.35004, 1.3653, 1.8437, 1.8126, 2.0148, 1.9724, 1.7075, 1.8882,
    3.0867, 2.3685, 2.8514, 2.0018, 1.7549, 1.1898, 0.99389, -0.4469, 0.32885, 1.1074,
    1.8155, 3.3544, 3.7144, 1.2401, 0.75275, 0.32267, 1.1542, 1.0565, 2.0254, 0.87715,
    1.2532, 1.0066, 0.46804, 0.013265, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.07764, -0.74987, -1.6462,
    -2.5439, -3.4437, -4.0769, -4.2553, -4.5258, -2.6161, -3.3372, -3.3417, -3.7456, -4.8804,
    -2.5459, -2.6183, -1.9433, -2.483, -2.8012, -3.1415, -1.0687, -1.6105, -0.54526, -0.014916,
    -1.3365, -2.978, -2.2154, -0.85065, -0.85065, -0.85065, -0.85065, -0.85065, -1.1292, -1.6943,
    -1.1457, -0.58575, 0.16687, 1.1121, 1.2719, 0.52887, 3.1005, 3.377, 4.3765, 3.1279,
    2.7857, 2.5347, 2.3162, 1.5639, 1.6575, 1.1207, 0.58236, 0.0742, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.31331, -1.1844, -2.0813, -2.9799, -3.881, -4.7856, -5.6946,
    -5.2363, -1.7063, -4.4486, -3.8734, -2.9184, -0.89817, -0.43639, 0.0089279, 0.16693, 0.32043,
    0.76828, 3.8207, 3.7461, 3.221, 2.6921, 2.1599, 1.625, 1.0881, 0.5497, 0.05413,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.45558, -1.3745,
    -2.2717, -3.1708, -4.0726, -4.9781, -5.888, -6.8034, -3.5019, -3.4646, -6.262, -4.4483,
    -2.2988, -3.9448, -1.6216, -2.1869, -2.2225, -0.57542, -1.1292, -1.1333, -0.29941, -0.022905,
    -1.6718, -0.85065, 0.16759, -0.5627, -0.56018, -0.28527, -0.82431, -0.82431, -0.82431, -0.82431,
    -0.82431, -0.28182, -1.0887, -1.0927, -1.6438, -0.019472, -0.28182, -0.81781, -0.81781, -0.2784,
    -0.27502, -0.53791, 1.2533, 2.0837, 2.6435, 2.79, 3.1452, 3.4663, 2.722, 2.9169,
    2.386, 1.6347, 1.3044, 0.8545, 0.33829, -0.0098498, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.08804, -0.48757, -0.80215, -0.5981, -1.3176, -0.95787, -0.90648, -1.4385, -2.3578,
    -2.6141, -2.5478, -2.2113, -2.0568, -1.8477, -2.1004, -2.2006, -1.9315, -1.8103, -1.284,
    -0.72262, -0.53212, -0.53212, -0.53212, -0.53212, -0.53212, -1.7063, -0.94488, -0.95308, 0.15706,
    0.15563, -0.14882, -0.53212, -0.53212, 0.41548, 1.285, 3.4443, 2.9169, 2.386, 1.8522,
    1.3161, 0.77824, 0.2393, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.45558,
    -1.3745, -2.2717, -2.9673, -1.9811, -1.9604, -1.6067, -0.34844, -0.34844, -1.0169, -0.63179,
    -0.36328, -0.090511, 0.20459, -0.21707, 0.020477, -0.86094, -0.48059, -0.2184, 0.10987, -0.21176,
    -0.33797, -0.46627, -0.86094, -1.1529, -1.6198, -1.4026, -1.9214, -1.694, -0.59916, -0.60222,
    -1.1034, -1.125, -1.1466, -0.64251, -0.47113, -0.47113, -0.82093, -2.2711, -3.1427, -2.3133,
    -1.5727, -1.6049, 0.86501, 3.9201, 3.3965, 2.8688, 2.3376, 1.8035, 1.2672, 0.72928,
    0.19085, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.18804, -0.71272, -1.7006, -1.8527,
    -2.2432, -1.8007, -1.7646, -3.1102, -3.3766, -2.6051, -2.4425, -2.4006, -2.7092, -2.0606,
    -1.1303, -1.3455, -0.75904, -0.76239, -0.56272, -0.96954, -0.77247, -0.57051, 0.2981, 0.29373,
    2.1094, 2.2958, 2.7808, 1.6913, 1.3327, 1.8176, 1.4091, 0.99899, 0.48191, 0.15567,
    0.063899, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.10842, -0.41524, -0.424, -1.0072, -1.8005, -1.8702,
    -2.3537, -1.4766, -2.4627, -0.72077, -0.084784, -0.33797, -2.6237, -1.8225, -1.7653, -2.6702,
    -2.1505, -0.47113, 0.14223, -1.5019, -1.5438, -0.85239, 0.87906, 0.72699, 0.91902, 2.2745,
    2.3887, 1.9526, 1.5143, 1.0081, 0.38814, 0.22325, 0.060746, 0.064513, -0.039162, -0.44724,
    -1.3474, -2.0934, -2.6944, -1.8007, -2.6141, -2.9627, -2.6996, -3.4276, -3.2091, -3.0634,
    -2.4535, -2.5557, -1.8141, -1.6438, -1.2433, -1.4768, -1.2784, -0.6267, 0.013617, -0.40005,
    -0.1812, 0.31052, 0.59421, 1.4089, 2.2354, 2.0566, 2.3918, 2.0978, 1.104, 1.5447,
    1.6384, 1.2013, 0.69665, 0.12186, -0.056714, 0.010689, -0.026772, -0.3823, -1.293, -2.1901,
    -3.0889, -3.4943, -2.5175, -1.6107, -1.9929, -2.2701, -2.5778, -2.5581, -3.844, -3.5196,
    -2.6585, -1.6698, -1.2634, -1.9453, -0.63498, -0.63498, -0.41191, 0.013006, -0.18476, -0.61849,
    -0.61849, -0.40005, 0.45995, -0.38653, -0.5969, -0.5969, -0.5969, -0.5969, -0.5969, -0.80995,
    -1.4595, -1.7025, -4.0161, -3.0236, -3.1295, -3.2362, -0.75465, -2.2988, -1.8181, -1.5776,
    -0.53063, -0.26508, -0.78582, -0.52344, -0.009477, 0.34711, -0.50229, 0.34398, 0.34122, -0.47732,
    0.00097878, -0.46848, 0.99389, 0.49016, -0.43431, -0.66301, -0.66301, -0.66301, 0.009295, -0.42606,
    -0.65171, -0.1971, 0.16618, 0.62011, 0.31209, 0.59797, 1.693, 1.9829, 1.7237, 1.3793,
    1.0787, -0.39579, -1.7653, -1.6856, -1.2526, -1.4532, -1.4949, -1.5368, -1.9487, -2.4027,
    -2.5046, -1.778, -0.57312, -0.98611, -0.99443, -1.0028, -1.8649, -1.2533, -2.1529, -0.85528,
    -0.85881, -0.86236, -0.41592, 0.92351, 0.45863, 0.30649, 1.2814, 0.69556, 0.28468, -1.0917,
    -1.1061, -1.3175, -0.94079, -1.5534, -2.0001, -1.8431, -1.2383, -1.9086, -1.9527, -1.0877,
    -0.41793, -0.41592, -0.41391, 0.16535, 0.16444, -0.39615, -0.61034, 0.16319, 0.16211, 0.44655,
    -1.4022, -1.6373, -1.2383, -1.0364, -0.17885, -1.0364, -0.61034, -0.61034, 0.015336, 0.016132,
    0.30567, 0.018052, -0.36778, -0.57051, -0.57051, -0.16214, -0.36228, -0.56272, 0.019494, 0.020046,
    -0.5473, -1.1448, -0.35504, 0.020221, 0.81994, 1.045, 1.2379, 0.37304, -0.45003, -0.61761,
    -1.9952, -1.8973, -1.5929, -0.88021, -0.88821, -1.4706, -0.9164, -0.72918, -0.73248, -0.93264,
    0.020721, -0.14882, -0.53212, -0.53212, 0.02147, -0.14398, -0.14208, -0.51467, -0.89222, -1.477,
    -0.53212, 0.15334, -0.52211, 0.28094, -1.2617, -1.6707, -1.5151, 0.29016, 1.0656, 2.1015,
    1.8141, 2.8747, 2.4505, 1.917, 1.3812, 0.8435, 0.30467, -0.02856, -0.030392, -0.030392,
    -0.18804, -1.0214, -1.9181, -2.8163, -3.7169, -3.2264, -1.8973, -2.4753, -2.1637, -1.9398,
    -2.2006, -3.2394, -4.0561, -3.0617, -1.8867, -1.2684, -0.84121, -0.62396, -0.62396, 0.7612,
    -0.17539, 0.016639, 0.16096, 0.018271, 0.2981, 0.019866, 0.29106, 1.1984, 2.1015, 0.25507,
    -0.44771, -0.95046, -1.6547, -1.3514, -0.12861, -0.47826, -0.83269, 0.023436, -0.47588, -0.47588,
    -1.9059, -1.4139, -1.6353, -0.90428, -1.1061, -1.3175, -0.74239, -0.34967, 0.28926, 0.8047,
    0.14963, 0.27228, 0.023311, 0.14417, 0.26025, 0.13972, 0.91902, 2.7501, 2.5472, 2.0142,
    1.4787, 0.94137, 0.4027, -0.0098498, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.08804, -0.63625, -1.5647, -2.4622, -3.3618, -3.9993, -2.4115,
    -2.6168, -3.3259, -2.535, -2.3014, -2.0174, -2.0866, -2.3606, -1.1888, -1.8358, -1.6633,
    -1.4768, 0.014498, 0.31052, 0.30649, -0.58362, 0.58474, 2.0454, 2.1462, 0.84235, 0.69524,
    2.383, 2.3887, 1.7567, 0.5699, 0.12297, 0.17032, 0.10805, 0.052427, 0.049051, -0.11819,
    -0.31949, -0.32626, 0.0015535, -0.11819, 0.13224, 0.27642, 0.5346, 0.10933, 0.2177, 0.101,
    -0.0098498, -0.030963, -0.049998, -0.13434, -0.4762, -1.456, -2.1961, -2.6914, -1.5118, -0.83995,
    -2.0712, -3.1025, -3.1752, -2.0008, -0.76289, -0.60529, -0.60836, -0.94583, -1.8207, -1.3514,
    -1.9315, -1.8103, -1.477, -0.33911, -0.33737, -0.91235, -1.3119, -1.3343, -0.95308, -1.3681,
    -0.97781, -1.1938, -0.78941, -0.58362, -0.58362, -0.3752, -0.37333, -0.57836, 0.018271, -0.36594,
    0.15843, 0.29373, 0.81994, 1.045, 2.0566, 1.3474, 2.2157, 1.0891, 1.3734, 1.9818,
    1.4462, 0.90875, 0.37002, -0.018215, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.204,
    -1.0486, -1.9453, -2.8436, -3.7443, -4.6483, -4.2253, -3.681, -1.3826, 0.27032, 0.26533,
    2.5088, 2.949, 2.4183, 1.8846, 1.3486, 0.81087, 0.27199, -0.030607, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.032304, -0.13034, -0.45905,
    -1.2727, -2.2445, -2.0712, -1.1183, -0.36591, 0.080774, -0.45677, -0.56509, -0.26925, -1.2159,
    -2.0035, -2.207, -2.5551, -2.0142, -2.4552, -1.2587, -0.95046, -0.45468, 0.023867, 0.023891,
    -0.9366, -0.95046, -0.7937, -0.28946, -0.11953, -0.11795, -0.44771, -0.28167, 1.1268, 0.33928,
    0.023247, -0.99678, -0.70976, -0.71729, 0.23346, 1.6945, 1.5115, 1.683, 1.6606, 0.81581,
    0.62847, 0.44062, 0.18947, 0.10343, -0.0216, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.070736, -0.047935, -0.047935, -0.047935, -0.047935, -0.11322, -0.31856, -0.36126,
    -0.45592, -0.69531, -1.0924, -1.5758, -0.60872, 0.37739, 0.33712, 0.25589, -0.93339, -1.8833,
    -3.1416, -3.893, -3.883, -2.7543, -1.7614, -1.1358, -1.8632, -1.5648, -1.4202, -1.2617,
    -0.51963, 0.27999, 0.2752, -0.49509, -0.49509, -0.49509, -0.49509, -0.49509, -1.4139, -0.69336,
    -1.2617, -0.90025, -1.1013, -1.3119, -0.93671, -0.74571, -1.1497, -0.9613, -2.2085, -2.2787,
    -1.6894, -2.1691, -0.86236, -0.41592, 1.0735, 4.2195, 3.6985, 3.1731, 2.6438, 2.1113,
    1.5763, 1.0392, 0.50071, 0.028015, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392,
    -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.030392, -0.11977, -0.88564,
    -1.7821, -2.6801, -1.9564, -2.3575, -2.4115, -2.3841, -2.1329, -1.6352, -2.0306, -1.4463,
    -0.79757, -0.97831, 0.14173, 0.13972, 0.25086, 0.35555, 0.239, 0.12877, 0.83321, 0.69193,
    0.65352, 0.61481, 0.95819, 1.8067, 1.3678, 0.8718, 0.4758, 0.12072, -0.030392, -0.030392,
]

def normalize_profile(raw_profile, peak_mA):
    """Scale a raw current profile so its peak absolute value equals peak_mA.
    Returns the normalized list in mA."""
    if not raw_profile:
        return []
    max_abs = max(abs(v) for v in raw_profile)
    if max_abs == 0:
        return [0.0] * len(raw_profile)
    scale = peak_mA / max_abs
    return [v * scale for v in raw_profile]



# -- Step helper utilities ------------------------------------------------------

def _custom_step_summary(step):
    """Return a short one-line description of a step dict for the table view."""
    base = _custom_step_summary_base(step)
    if step.get('ends'):
        base += "  " + ends_text(step)
    lbl  = step.get('label')
    return ("%s | %s" % (lbl, base)) if lbl else base


def _custom_step_summary_base(step):
    """Mode-specific part of the step summary."""
    m = step['mode']
    if m == MODE_OPEN_CIRCUIT:
        return "cell off  t=%.1fs" % step['duration']
    if m == 0:
        return "V=%.3fV  t=%.1fs" % (step['value'], step['duration'])
    elif m == 1:
        return "V=%.3fV  I:[%.2f,%.2f]mA" % (step['value'], step['imin'], step['imax'])
    elif m == 2:
        s = "I=%.3fmA  t=%.1fs" % (step['value'], step['duration'])
        if step.get('acclimate'):
            s += "  ramp:%.2f->%.2fmA@%.2f/s" % (step['acclimate_start'], step['value'], step['acclimate_rate'])
        return s
    elif m == 3:
        s = "I=%.3fmA  V:[%.3f,%.3f]V" % (step['value'], step['vmin'], step['vmax'])
        if step.get('acclimate'):
            s += "  ramp:%.2f->%.2fmA@%.2f/s" % (step['acclimate_start'], step['value'], step['acclimate_rate'])
        return s
    elif m == 4:
        return "Vtgt=%.3fV  I:[%.2f,%.2f]mA  step=%.3fmA" % (step['value'], step['imin'], step['imax'], step['dither_step'])
    elif m == 5:
        npts = len(step.get('profile_data', []))
        pmin = min(step.get('profile_data', [0])); pmax = max(step.get('profile_data', [0]))
        s = "Profile %dpts [%.1f,%.1f]mA  V:[%.2f,%.2f]V" % (npts, pmin, pmax, step.get('vmin',0), step.get('vmax',0))
        if step.get('check_enable'):
            s += "  chk %.0fs@0mA" % step.get('check_duration', 0.0)
        return s
    elif m == 7:
        n = len(step.get('profile_data', []))
        lo = min(step.get('profile_data', [0])); hi = max(step.get('profile_data', [0]))
        if step.get('control', 'I') == 'V':
            return "PS waveform %dpts [%.3f,%.3f]V  dt=%.2fs  I:[%.2f,%.2f]mA  loops=%s" % (
                n, lo, hi, step.get('profile_interval', 1.0),
                step.get('imin', 0), step.get('imax', 0),
                step.get('max_loops', 0) or "inf")
        return "GS waveform %dpts [%.3f,%.3f]mA  dt=%.2fs  V:[%.3f,%.3f]V  loops=%s" % (
            n, lo, hi, step.get('profile_interval', 1.0),
            step.get('vmin', 0), step.get('vmax', 0),
            step.get('max_loops', 0) or "inf")
    elif m == 6:
        return "Vc=%.4fV  amp=%.4fV  K=%g  p=%g  t=%.0fs  rng=%s" % (
            step['value'], step.get('amplitude', 0.01),
            step.get('chirp_K', 4440.0), step.get('chirp_exp', 1.9),
            step.get('duration', 0.0),
            current_range_list[step.get('curr_range', 1)])
    return ""


def _custom_refresh_table():
    """Repopulate the step list QTableWidget from the csteps list."""
    custom_step_table.setRowCount(len(csteps))
    for idx, step in enumerate(csteps):
        custom_step_table.setItem(idx, 0, QtWidgets.QTableWidgetItem(str(idx + 1)))
        custom_step_table.setItem(idx, 1, QtWidgets.QTableWidgetItem(CUSTOM_MODE_NAMES[step['mode']]))
        custom_step_table.setItem(idx, 2, QtWidgets.QTableWidgetItem(_custom_step_summary(step)))
    custom_step_table.resizeColumnsToContents()
    # Keep the "Steps" count column of the cycles table in sync.
    # Guarded against the cycles table not yet existing during initial GUI build.
    global _cycles_table_updating
    try:
        custom_cycles_table  # noqa: F821
    except NameError:
        return
    if 0 <= selected_cycle_idx < custom_cycles_table.rowCount():
        _cycles_table_updating = True
        try:
            count_item = QtWidgets.QTableWidgetItem("%d" % len(csteps))
            count_item.setFlags(count_item.flags() & ~QtCore.Qt.ItemIsEditable)
            custom_cycles_table.setItem(selected_cycle_idx, 2, count_item)
        finally:
            _cycles_table_updating = False


def _custom_read_editor():
    """The step in the editor (mode fields). End conditions are written in
    Library > Scripts; this editor does not edit them."""
    return _custom_read_editor_mode()


def _custom_read_editor_mode():
    """Read editor widget fields for the currently selected mode.
    Returns a step dict on success, or None if a field cannot be parsed."""
    mode = custom_mode_dropdown.currentIndex()
    try:
        if mode == 0:
            return {'mode': 0,
                    'value':    float(custom_f_ps_v.text()),
                    'duration': float(custom_f_ps_t.text())}
        elif mode == 1:
            return {'mode': 1,
                    'value': float(custom_f_psi_v.text()),
                    'imin':  float(custom_f_psi_imin.text()),
                    'imax':  float(custom_f_psi_imax.text())}
        elif mode == 2:
            d = {'mode': 2,
                    'value':    float(custom_f_gs_i.text()),
                    'duration': float(custom_f_gs_t.text()),
                    'acclimate': custom_f_gs_accl_cb.isChecked()}
            if d['acclimate']:
                d['acclimate_start'] = float(custom_f_gs_accl_start.text())
                d['acclimate_rate']  = float(custom_f_gs_accl_rate.text())
            return d
        elif mode == 3:
            d = {'mode': 3,
                    'value': float(custom_f_gsv_i.text()),
                    'vmin':  float(custom_f_gsv_vmin.text()),
                    'vmax':  float(custom_f_gsv_vmax.text()),
                    'acclimate': custom_f_gsv_accl_cb.isChecked()}
            if d['acclimate']:
                d['acclimate_start'] = float(custom_f_gsv_accl_start.text())
                d['acclimate_rate']  = float(custom_f_gsv_accl_rate.text())
            return d
        elif mode == 4:
            return {'mode': 4,
                    'value':        float(custom_f_dith_vtgt.text()),
                    'imin':         float(custom_f_dith_imin.text()),
                    'imax':         float(custom_f_dith_imax.text()),
                    'dither_step':  float(custom_f_dith_step.text()),
                    'dither_tol':   float(custom_f_dith_tol.text()),
                    'duration':     float(custom_f_dith_t.text())}
        elif mode == 5:
            peak = float(custom_f_dyn_peak.text())
            interval = float(custom_f_dyn_interval.text())
            raw = getattr(custom_f_dyn_peak, '_raw_profile', None)
            if raw is None or len(raw) == 0:
                QtWidgets.QMessageBox.critical(mainwidget, 'No Profile',
                    'Load a current profile (UDDS or file) before adding this step.')
                return None
            return {'mode': 5,
                    'profile_data': normalize_profile(raw, peak),
                    'profile_raw':  list(raw),
                    'profile_interval': interval,
                    'peak_mA':      peak,
                    'vmin':         float(custom_f_dyn_vmin.text()),
                    'vmax':         float(custom_f_dyn_vmax.text()),
                    'max_loops':    int(custom_f_dyn_loops.text()),
                    'check_enable': custom_f_dyn_chk_cb.isChecked(),
                    'check_duration': float(custom_f_dyn_chk_dur.text())}
        elif mode == 7:
            raw = getattr(custom_f_wf_interval, '_raw_profile', None)
            if raw is None or len(raw) == 0:
                QtWidgets.QMessageBox.critical(mainwidget, 'No Waveform',
                    'Load a waveform file before adding this step.')
                return None
            ctrl = 'V' if custom_f_wf_ctrl.currentIndex() == 1 else 'I'
            d = {'mode': 7,
                 'control':          ctrl,
                 'profile_data':     list(raw),
                 'profile_raw':      list(raw),
                 'profile_interval': float(custom_f_wf_interval.text()),
                 'max_loops':        int(custom_f_wf_loops.text())}
            if ctrl == 'V':
                d['imin'] = float(custom_f_wf_imin.text())
                d['imax'] = float(custom_f_wf_imax.text())
            else:
                d['vmin'] = float(custom_f_wf_vmin.text())
                d['vmax'] = float(custom_f_wf_vmax.text())
            return d
        elif mode == MODE_OPEN_CIRCUIT:
            return {'mode': MODE_OPEN_CIRCUIT,
                    'duration': float(custom_f_oc_t.text())}
        elif mode == 6:
            return {'mode': 6,
                    'value':        float(custom_f_chirp_v.text()),
                    'amplitude':    float(custom_f_chirp_amp.text()),
                    'chirp_K':      float(custom_f_chirp_K.text()),
                    'chirp_exp':    float(custom_f_chirp_exp.text()),
                    'duration':     float(custom_f_chirp_t.text()),
                    'curr_range':   custom_f_chirp_range.currentIndex()}
    except ValueError:
        QtWidgets.QMessageBox.critical(mainwidget, "Input Error",
            "One or more fields could not be read as a number. Please check your entries.")
        return None


def _custom_populate_editor(step):
    """Fill the editor widgets with the values from a step dict."""
    m = step['mode']
    custom_mode_dropdown.setCurrentIndex(m)   # also triggers stack page change
    if m == 0:
        custom_f_ps_v.setText("%.4f" % step.get('value', 0))
        custom_f_ps_t.setText("%.2f"  % step.get('duration', 0))
    elif m == 1:
        custom_f_psi_v.setText("%.4f"    % step.get('value', 0))
        custom_f_psi_imin.setText("%.4f" % step.get('imin', 0))
        custom_f_psi_imax.setText("%.4f" % step.get('imax', 0))
    elif m == 2:
        custom_f_gs_i.setText("%.4f" % step.get('value', 0))
        custom_f_gs_t.setText("%.2f"  % step.get('duration', 0))
        custom_f_gs_accl_cb.setChecked(step.get('acclimate', False))
        custom_f_gs_accl_start.setText("%.4f" % step.get('acclimate_start', 0))
        custom_f_gs_accl_rate.setText("%.4f" % step.get('acclimate_rate', 0.5))
    elif m == 3:
        custom_f_gsv_i.setText("%.4f"   % step.get('value', 0))
        custom_f_gsv_vmin.setText("%.4f" % step.get('vmin', 0))
        custom_f_gsv_vmax.setText("%.4f" % step.get('vmax', 0))
        custom_f_gsv_accl_cb.setChecked(step.get('acclimate', False))
        custom_f_gsv_accl_start.setText("%.4f" % step.get('acclimate_start', 0))
        custom_f_gsv_accl_rate.setText("%.4f" % step.get('acclimate_rate', 0.5))
    elif m == 4:
        custom_f_dith_vtgt.setText("%.4f" % step.get('value', 0))
        custom_f_dith_imin.setText("%.4f" % step.get('imin', -1))
        custom_f_dith_imax.setText("%.4f" % step.get('imax', 1))
        custom_f_dith_step.setText("%.4f" % step.get('dither_step', 0.01))
        custom_f_dith_tol.setText("%.4f"  % step.get('dither_tol', 0.005))
        custom_f_dith_t.setText("%.2f"    % step.get('duration', 0))
    elif m == 5:
        custom_f_dyn_peak.setText("%.4f" % step.get('peak_mA', 10.0))
        custom_f_dyn_interval.setText("%.2f" % step.get('profile_interval', 1.0))
        custom_f_dyn_vmin.setText("%.4f" % step.get('vmin', 0))
        custom_f_dyn_vmax.setText("%.4f" % step.get('vmax', 0))
        custom_f_dyn_loops.setText("%d" % step.get('max_loops', 0))
        custom_f_dyn_chk_cb.setChecked(step.get('check_enable', False))
        custom_f_dyn_chk_dur.setText("%.2f" % step.get('check_duration', 0.0))
        raw = step.get('profile_raw', step.get('profile_data', []))
        custom_f_dyn_peak._raw_profile = raw
        _dyn_update_preview()
    elif m == 7:
        ctrl = step.get('control', 'I')
        custom_f_wf_ctrl.setCurrentIndex(1 if ctrl == 'V' else 0)
        custom_f_wf_interval.setText("%.2f" % step.get('profile_interval', 1.0))
        custom_f_wf_loops.setText("%d" % step.get('max_loops', 0))
        custom_f_wf_vmin.setText("%.4f" % step.get('vmin', 0.0))
        custom_f_wf_vmax.setText("%.4f" % step.get('vmax', 0.0))
        custom_f_wf_imin.setText("%.4f" % step.get('imin', 0.0))
        custom_f_wf_imax.setText("%.4f" % step.get('imax', 0.0))
        custom_f_wf_interval._raw_profile = step.get(
            'profile_raw', step.get('profile_data', []))
        _wf_update_preview()
    elif m == MODE_OPEN_CIRCUIT:
        custom_f_oc_t.setText("%.2f" % step.get('duration', 600.0))
    elif m == 6:
        custom_f_chirp_v.setText("%.4f"   % step.get('value', 3.6))
        custom_f_chirp_amp.setText("%.4f" % step.get('amplitude', 0.01))
        custom_f_chirp_K.setText("%g"     % step.get('chirp_K', 4440.0))
        custom_f_chirp_exp.setText("%g"   % step.get('chirp_exp', 1.9))
        custom_f_chirp_t.setText("%.2f"   % step.get('duration', 1800.0))
        custom_f_chirp_range.setCurrentIndex(step.get('curr_range', 1))


# -- GUI callback functions for step builder ------------------------------------

def custom_gui_mode_changed(index):
    """Switch the stacked editor page and refresh the inline help label."""
    custom_editor_stack.setCurrentIndex(index)



def custom_gui_add_step():
    """Append a new step built from the editor fields to csteps."""
    step = _custom_read_editor()
    if step is None:
        return
    csteps.append(step)
    _custom_refresh_table()
    custom_step_table.selectRow(len(csteps) - 1)
    custom_run_info_label.setText("Step %d added. Total: %d step(s)." % (len(csteps), len(csteps)))


def custom_gui_update_step():
    """Overwrite the selected row in csteps with the current editor field values."""
    row = custom_step_table.currentRow()
    if row < 0 or row >= len(csteps):
        QtWidgets.QMessageBox.critical(mainwidget, "No Selection",
            "Select a step in the list first, then press Update.")
        return
    step = _custom_read_editor()
    if step is None:
        return
    # End conditions come from the Library script and are kept as they were.
    if csteps[row].get("ends"):
        step["ends"] = copy.deepcopy(csteps[row]["ends"])
    csteps[row] = step
    _custom_refresh_table()
    custom_step_table.selectRow(row)
    custom_run_info_label.setText("Step %d updated." % (row + 1))


def custom_gui_remove_step():
    """Delete the currently selected step."""
    row = custom_step_table.currentRow()
    if row < 0 or row >= len(csteps):
        return
    csteps.pop(row)
    _custom_refresh_table()
    custom_run_info_label.setText("%d step(s) remaining." % len(csteps))


def custom_gui_move_up():
    row = custom_step_table.currentRow()
    if row <= 0:
        return
    csteps[row - 1], csteps[row] = csteps[row], csteps[row - 1]
    _custom_refresh_table()
    custom_step_table.selectRow(row - 1)


def custom_gui_move_down():
    row = custom_step_table.currentRow()
    if row < 0 or row >= len(csteps) - 1:
        return
    csteps[row], csteps[row + 1] = csteps[row + 1], csteps[row]
    _custom_refresh_table()
    custom_step_table.selectRow(row + 1)


def custom_gui_clear_all():
    if QtWidgets.QMessageBox.question(
            mainwidget, "Clear All Steps",
            "Remove all steps from the list?",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No) == QtWidgets.QMessageBox.Yes:
        csteps.clear()
        _custom_refresh_table()
        custom_run_info_label.setText("Step list cleared.")


def custom_gui_row_selected():
    """When the user clicks a row, load that step into the editor fields."""
    row = custom_step_table.currentRow()
    if row < 0 or row >= len(csteps):
        return
    _custom_populate_editor(csteps[row])


# -- Cycle management helpers and GUI callbacks --------------------------------
# All of the cycle-list logic lives here. The cycles QTableWidget and its
# buttons are constructed in the GUI section further down. These helpers do
# not touch any non-custom globals.

# Guard flag to suppress itemChanged signals while we repaint the cycles table
# programmatically (otherwise editing the rename column triggers loops).
_cycles_table_updating = False


def _sanitize_for_filename(s):
    """Make a string safe for use inside a CSV filename. Falls back to 'cycle'."""
    out = []
    for c in s:
        if c.isalnum() or c in "._-":
            out.append(c)
        else:
            out.append("_")
    cleaned = "".join(out).strip("_.")
    return cleaned if cleaned else "cycle"


def _default_cycle_name():
    """Return a unique 'Cycle N' name not already used by another cycle."""
    used = {c["name"] for c in ccycles}
    n = len(ccycles) + 1
    while ("Cycle %d" % n) in used:
        n += 1
    return "Cycle %d" % n


def _refresh_cycle_header_label():
    """Update the 'Editing: Cycle X - Name' label above the step table."""
    try:
        if 0 <= selected_cycle_idx < len(ccycles):
            cyc = ccycles[selected_cycle_idx]
            custom_cycle_label.setText(
                "Editing:  Cycle %d - %s" % (selected_cycle_idx + 1, cyc["name"]))
        else:
            custom_cycle_label.setText("Editing:  (no cycle)")
    except NameError:
        # Called before the GUI label exists (during initial setup); harmless.
        pass


def _refresh_cycles_table():
    """Repopulate the cycles QTableWidget from ccycles. Selection follows
    selected_cycle_idx. Suppresses the itemChanged signal during repaint."""
    global _cycles_table_updating
    try:
        custom_cycles_table  # noqa: F821 - check existence
    except NameError:
        return  # GUI not built yet
    _cycles_table_updating = True
    try:
        custom_cycles_table.setRowCount(len(ccycles))
        for idx, cyc in enumerate(ccycles):
            num_item = QtWidgets.QTableWidgetItem(str(idx + 1))
            num_item.setFlags(num_item.flags() & ~QtCore.Qt.ItemIsEditable)
            name_item = QtWidgets.QTableWidgetItem(cyc["name"])
            # name_item is editable by default - that's how rename works
            count_item = QtWidgets.QTableWidgetItem("%d" % len(cyc["steps"]))
            count_item.setFlags(count_item.flags() & ~QtCore.Qt.ItemIsEditable)
            custom_cycles_table.setItem(idx, 0, num_item)
            custom_cycles_table.setItem(idx, 1, name_item)
            custom_cycles_table.setItem(idx, 2, count_item)
        if 0 <= selected_cycle_idx < len(ccycles):
            custom_cycles_table.selectRow(selected_cycle_idx)
    finally:
        _cycles_table_updating = False


def _select_cycle(idx):
    """Switch the displayed cycle. Re-aliases csteps to that cycle's step list,
    refreshes the cycles table, the step table, and the header label."""
    global csteps, selected_cycle_idx
    if idx < 0 or idx >= len(ccycles):
        return
    selected_cycle_idx = idx
    csteps = ccycles[idx]["steps"]
    _refresh_cycles_table()
    _custom_refresh_table()
    _refresh_cycle_header_label()




# -- Cycles table button callbacks ---------------------------------------------

def custom_gui_cycle_selected():
    """Single-click on a cycle row: switch the displayed cycle."""
    if _cycles_table_updating:
        return
    row = custom_cycles_table.currentRow()
    if row < 0 or row >= len(ccycles):
        return
    if row != selected_cycle_idx:
        _select_cycle(row)


def custom_gui_cycle_renamed(item):
    """itemChanged handler - fires when the user edits a cycle's name in place."""
    global _cycles_table_updating
    if _cycles_table_updating:
        return
    if item.column() != 1:
        return
    row = item.row()
    if 0 <= row < len(ccycles):
        new_name = item.text().strip()
        if new_name:
            ccycles[row]["name"] = new_name
            _refresh_cycle_header_label()
        else:
            # Restore old name if blanked out
            _cycles_table_updating = True
            try:
                item.setText(ccycles[row]["name"])
            finally:
                _cycles_table_updating = False


def custom_gui_cycle_add():
    """Append an empty new cycle and select it."""
    global selected_cycle_idx, csteps
    ccycles.append({"name": _default_cycle_name(), "steps": []})
    selected_cycle_idx = len(ccycles) - 1
    csteps = ccycles[selected_cycle_idx]["steps"]
    _refresh_cycles_table()
    _custom_refresh_table()
    _refresh_cycle_header_label()
    custom_run_info_label.setText("Cycle added. %d cycle(s) total." % len(ccycles))


def custom_gui_cycle_remove():
    """Delete the currently selected cycle. Always leaves at least one cycle."""
    global selected_cycle_idx, csteps
    row = custom_cycles_table.currentRow()
    if row < 0 or row >= len(ccycles):
        return
    if len(ccycles) == 1:
        # Don't drop the last cycle - clear its steps instead.
        ccycles[0]["steps"].clear()
        ccycles[0]["name"] = "Cycle 1"
        selected_cycle_idx = 0
        csteps = ccycles[0]["steps"]
        custom_run_info_label.setText(
            "Last cycle cannot be removed; cleared its steps and reset its name.")
    else:
        if QtWidgets.QMessageBox.question(
                mainwidget, "Remove Cycle",
                "Remove cycle %d ('%s') and its %d step(s)?"
                % (row + 1, ccycles[row]["name"], len(ccycles[row]["steps"])),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
            return
        ccycles.pop(row)
        if selected_cycle_idx >= len(ccycles):
            selected_cycle_idx = len(ccycles) - 1
        elif selected_cycle_idx > row:
            selected_cycle_idx -= 1
        csteps = ccycles[selected_cycle_idx]["steps"]
        custom_run_info_label.setText("Cycle removed. %d cycle(s) remaining." % len(ccycles))
    _refresh_cycles_table()
    _custom_refresh_table()
    _refresh_cycle_header_label()


def custom_gui_cycle_move_up():
    global selected_cycle_idx
    row = custom_cycles_table.currentRow()
    if row <= 0 or row >= len(ccycles):
        return
    ccycles[row - 1], ccycles[row] = ccycles[row], ccycles[row - 1]
    if selected_cycle_idx == row:
        selected_cycle_idx = row - 1
    elif selected_cycle_idx == row - 1:
        selected_cycle_idx = row
    _refresh_cycles_table()
    _refresh_cycle_header_label()


def custom_gui_cycle_move_down():
    global selected_cycle_idx
    row = custom_cycles_table.currentRow()
    if row < 0 or row >= len(ccycles) - 1:
        return
    ccycles[row], ccycles[row + 1] = ccycles[row + 1], ccycles[row]
    if selected_cycle_idx == row:
        selected_cycle_idx = row + 1
    elif selected_cycle_idx == row + 1:
        selected_cycle_idx = row
    _refresh_cycles_table()
    _refresh_cycle_header_label()


def custom_gui_cycle_clear_all():
    """Remove every cycle and leave a single empty 'Cycle 1' behind."""
    global selected_cycle_idx, csteps
    if QtWidgets.QMessageBox.question(
            mainwidget, "Clear All Cycles",
            "Remove all cycles and their steps?\n\n"
            "A single empty cycle will remain.",
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No) != QtWidgets.QMessageBox.Yes:
        return
    ccycles.clear()
    ccycles.append({"name": "Cycle 1", "steps": []})
    selected_cycle_idx = 0
    csteps = ccycles[0]["steps"]
    _refresh_cycles_table()
    _custom_refresh_table()
    _refresh_cycle_header_label()
    custom_run_info_label.setText("All cycles cleared.")


# -- Core custom program logic --------------------------------------------------

def _fmt_elapsed(secs):
    """Format a number of seconds as HH:MM:SS."""
    secs = max(0, int(secs))
    return "%02d:%02d:%02d" % (secs // 3600, (secs % 3600) // 60, secs % 60)


def _live_sequence_text():
    """'Sequence <name>  script i / n  -  <script>' while a sequence is running
    or waiting between scripts, else ""."""
    st = seq_state
    if not st or st.get("status") not in ("running", "waiting", "halted"):
        return ""
    items = st.get("items") or []
    if not items:
        return ""
    i = min(max(int(st.get("index", 0)), 0), len(items) - 1)
    text = "Sequence '%s'  script %d / %d  -  %s" % (st.get("name", ""), i + 1,
                                                   len(items), items[i].get("name", ""))
    if st.get("status") != "running":
        text += "  (%s)" % st.get("status")
    return text


def _live_sequence_refresh():
    """Show or hide the sequence row of the Live Status box."""
    try:
        t = _live_sequence_text()
        custom_live_seq_label.setText(t)
        custom_live_seq_label.setVisible(bool(t))
    except Exception:
        pass


def _custom_refresh_live_display():
    """Refresh the Live Status widgets in the custom tab.
    Safe to call every update cycle -- wrapped in try/except so it never
    crashes the measurement loop if the GUI state is inconsistent."""
    try:
        # Always pull from the *running* cycle's steps, not the displayed cycle.
        running_steps = ccycles[custom_currentcycle]["steps"]
        step  = running_steps[custom_currentstep]
        m     = step["mode"]
        total = len(running_steps)
        ncyc  = len(ccycles)
        cyc_name = ccycles[custom_currentcycle]["name"]
        now   = timeit.default_timer()

        _live_sequence_refresh()
        # Cycle indicator (added)
        custom_live_cycle_label.setText(
            "Cycle  %d / %d  -  %s" % (custom_currentcycle + 1, ncyc, cyc_name))
        # Step index & mode
        custom_live_step_label.setText(
            "Step  %d / %d" % (custom_currentstep + 1, total))
        custom_live_mode_label.setText(CUSTOM_MODE_NAMES[m])

        # Optional per-step label (set by the C-rate builder, and available to
        # any other builder that wants to annotate its steps).
        _lbl = step.get("label")
        if _lbl:
            custom_live_note_label.setText(_lbl)
            custom_live_note_label.setVisible(True)
        else:
            custom_live_note_label.setVisible(False)

        # Setpoint
        if m in [0, 1]:
            custom_live_setpoint_label.setText(
                "Setpoint   %+.4f V" % step["value"])
            custom_live_dither_label.setVisible(False)
        elif m in [2, 3]:
            custom_live_setpoint_label.setText(
                "Setpoint   %+.4f mA" % step["value"])
            if step.get("acclimate", False):
                custom_live_dither_label.setText(
                    "Ramp I     %+.4f mA" % ramp_current)
                custom_live_dither_label.setVisible(True)
            else:
                custom_live_dither_label.setVisible(False)
        elif m == 4:
            custom_live_setpoint_label.setText(
                "Target V   %+.4f V" % step["value"])
            custom_live_dither_label.setText(
                "Live I     %+.4f mA" % dither_current)
            custom_live_dither_label.setVisible(True)
        elif m == 5:
            npts = len(step.get('profile_data', []))
            if dyn_check_active:
                custom_live_setpoint_label.setText("Profile    0 mA (check)")
                custom_live_dither_label.setText(
                    "Loop %d  |  0 mA check" % (dyn_profile_loop + 1))
            else:
                custom_live_setpoint_label.setText(
                    "Profile    %+.4f mA" % dyn_profile_current)
                custom_live_dither_label.setText(
                    "Loop %d  |  Pt %d/%d" % (dyn_profile_loop + 1, dyn_profile_index + 1, npts))
            custom_live_dither_label.setVisible(True)
        elif m == 7:
            npts = len(step.get('profile_data', []))
            if step.get('control', 'I') == 'V':
                custom_live_setpoint_label.setText(
                    "Waveform   %+.4f V" % wf_output_value)
            else:
                custom_live_setpoint_label.setText(
                    "Waveform   %+.4f mA" % wf_output_value)
            custom_live_dither_label.setText(
                "Loop %d  |  Pt %d/%d" % (wf_loop + 1, wf_index + 1, npts))
            custom_live_dither_label.setVisible(True)
        elif m == MODE_OPEN_CIRCUIT:
            custom_live_setpoint_label.setText("Open circuit (cell off)")
            custom_live_dither_label.setVisible(False)
        elif m == 6:
            custom_live_setpoint_label.setText(
                "Vc         %+.4f V" % step["value"])
            custom_live_dither_label.setText(
                "Cmd V      %+.4f V" % chirp_v_set)
            custom_live_dither_label.setVisible(True)

        # Elapsed timers (Total = elapsed within the current cycle, not the run)
        total_elapsed = now - custom_starttime
        step_elapsed  = now - custom_currentstepstarttime
        custom_live_time_label.setText(
            "Cycle elapsed %s   |   Step %s"
            % (_fmt_elapsed(total_elapsed), _fmt_elapsed(step_elapsed)))

        # Highlight the running row only when the displayed cycle matches the
        # running cycle. Otherwise the user is browsing and we don't want to
        # disturb their selection.
        if selected_cycle_idx == custom_currentcycle:
            custom_step_table.selectRow(custom_currentstep)

    except Exception:
        pass    # Never let a display glitch kill the measurement loop


def _custom_write_run_metadata(out_dir):
    """
    Write run_metadata.json into the run directory.

    The ESC post-processing reads test_type, cell_id and the per-script
    temperatures from here. They used to be recorded only when a builder box on
    the Custom tab was checked, so a run started from a Library script carried
    none of them and the ESC stage could not tell what to fit. They now come
    from the Experimentation tab: the selected cell, the applied script's test
    type, and the temperatures entered for this run.
    """
    import json as _json, time as _time

    test_type = _active_test_type()
    t_test, t_ref = _exp_temperatures().get("test"), _exp_temperatures().get("ref")
    if test_type == "OCV":
        temps = {"S1": t_test, "S2": t_ref, "S3": t_test, "S4": t_ref}
    elif test_type == "Dynamic":
        temps = {"S1": t_test, "S2": t_ref, "S3": t_ref}
    else:
        temps = {"run": t_test}

    try:
        script_name = exp_loaded_script.get("name", "")
    except NameError:
        script_name = ""

    meta = {
        "schema_version": 2,
        "created": _time.strftime("%Y-%m-%d %H:%M:%S"),
        "output_directory": out_dir,
        "cell_id": _selected_cell_id(),
        "test_type": test_type,
        "script": script_name,
        "script_temperatures_C": temps,
    }
    with open(os.path.join(out_dir, "run_metadata.json"), "w") as _f:
        _json.dump(meta, _f, indent=2)



# =============================================================================
# CELL LIBRARY AND PROTOCOL STORAGE
# -----------------------------------------------------------------------------
# Layout under the data root:
#
#   <root>/protocols/<name>.json          shared, usable by any cell
#   <root>/cells/<cell_id>/cell.json      optional facts about the cell
#   <root>/cells/<cell_id>/runs/<run>/    one experiment
#         protocol.json                   exactly what was run
#         run_metadata.json
#         csv/                            raw per-cycle CSVs
#         analysis/                       post-processing output
#
# Protocols are global rather than per-cell so a protocol you like is reusable
# immediately; the selector merely ORDERS them by what this cell has run before.
# =============================================================================

PROTOCOL_SCHEMA_VERSION = 2
CELL_SCHEMA_VERSION = 1
CSV_DIRNAME = "csv"

data_root = ""          # set from the GUI; "" means "ask on first use"


def _sanitize_name(text, fallback="unnamed"):
    """Make a string safe to use as a folder or file name."""
    s = "".join(ch if (ch.isalnum() or ch in "-_.") else "_"
                for ch in str(text).strip())
    s = s.strip("._") or fallback
    return s[:64]


def _root_dir():
    return data_root if data_root else os.getcwd()


def protocols_dir(create=False):
    d = os.path.join(_root_dir(), "protocols")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def cells_dir(create=False):
    d = os.path.join(_root_dir(), "cells")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def cell_dir(cell_id, create=False):
    d = os.path.join(cells_dir(create=create), _sanitize_name(cell_id, "cell"))
    if create:
        os.makedirs(os.path.join(d, "runs"), exist_ok=True)
    return d


def list_cells():
    """Known cell IDs, from the folders that exist."""
    d = cells_dir()
    if not os.path.isdir(d):
        return []
    return sorted(n for n in os.listdir(d)
                  if os.path.isdir(os.path.join(d, n)))


def load_cell_facts(cell_id):
    """Read cell.json, or an empty record if there is none."""
    p = os.path.join(cell_dir(cell_id), "cell.json")
    if os.path.isfile(p):
        try:
            with open(p) as f:
                return json.load(f)
        except Exception:
            pass
    return {"schema_version": CELL_SCHEMA_VERSION, "cell_id": str(cell_id)}


def save_cell_facts(cell_id, facts):
    d = cell_dir(cell_id, create=True)
    facts = dict(facts)
    facts.setdefault("schema_version", CELL_SCHEMA_VERSION)
    facts["cell_id"] = str(cell_id)
    with open(os.path.join(d, "cell.json"), "w") as f:
        json.dump(facts, f, indent=2)




def cell_scripts_dir(cell_id, create=False):
    """Scripts saved against one specific cell, alongside the global library."""
    d = os.path.join(cell_dir(cell_id, create=create), "scripts")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def list_cell_scripts(cell_id):
    d = cell_scripts_dir(cell_id)
    if not cell_id or not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, n) for n in os.listdir(d)
                  if n.lower().endswith(".json"))


def cell_runs(cell_id):
    """Run directories for a cell, newest first."""
    d = os.path.join(cell_dir(cell_id), "runs")
    if not os.path.isdir(d):
        return []
    runs = [os.path.join(d, n) for n in os.listdir(d)
            if os.path.isdir(os.path.join(d, n))]
    return sorted(runs, key=lambda p: os.path.basename(p), reverse=True)


# ---- protocols --------------------------------------------------------------



# Cell facts that a script's steps can depend on. A change to any of these
# after a script was saved makes that script stale.
STALENESS_KEYS = ("nominal_capacity_Ah", "vmin", "vmax")


def protocol_staleness(payload, cell_facts):
    """
    Compare a script's recorded cell facts against the cell's current facts.

    Returns a list of human-readable differences; empty means up to date. This
    is advisory - the caller decides whether to warn, re-resolve, or proceed.
    """
    rec = (payload or {}).get("resolved_from")
    if not rec:
        return []
    old = rec.get("facts", {}) or {}
    out = []
    for k in STALENESS_KEYS:
        o, n = old.get(k), (cell_facts or {}).get(k)
        if o in (None, "") or n in (None, ""):
            continue
        try:
            if abs(float(o) - float(n)) > 1e-9:
                out.append("%s: script used %g, cell now says %g"
                           % (k, float(o), float(n)))
        except (TypeError, ValueError):
            if str(o) != str(n):
                out.append("%s: script used '%s', cell now says '%s'" % (k, o, n))
    return out


def save_protocol_file(path, payload):
    d = os.path.dirname(os.path.abspath(path))
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    return path


def load_protocol_file(path):
    """
    Read a protocol file. Returns (payload, warnings).

    A mode-table mismatch is returned as a warning rather than silently
    accepted; the caller decides whether to proceed.
    """
    with open(path) as f:
        payload = json.load(f)
    warnings = []
    saved_modes = payload.get("mode_names")
    if saved_modes and not mode_table_compatible(saved_modes):
        warnings.append(
            "This protocol was saved with a different mode table. Step mode "
            "numbers may no longer mean the same thing.")
    sv = payload.get("schema_version")
    # 1: original protocols, 2: + post-processing/staleness, 3: scripts with
    # skeleton expressions. All load; only an unknown version is flagged.
    if sv not in (None, 1, 2, 3):
        # v1 files have no postprocess/resolved_from blocks; they still load,
        # so older protocols are not orphaned.
        warnings.append("Unknown script format version %s; it may not load "
                        "correctly." % sv)
    payload.setdefault("postprocess", {})
    rec = payload.get("resolved_from")
    if rec:
        stale = protocol_staleness(payload, load_cell_facts(rec.get("cell_id", "")))
        if stale:
            warnings.append("Cell facts have changed since this script was "
                            "saved:\n  " + "\n  ".join(stale))
    return payload, warnings


def list_protocols():
    d = protocols_dir()
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, n) for n in os.listdir(d)
                  if n.lower().endswith(".json"))


def recommend_protocols(cell_id):
    """
    Order the protocol library for this cell.

    Protocols this cell has run before come first (most recent first), then the
    rest alphabetically. Nothing is hidden - this only changes the order.
    """
    all_p = list_protocols()
    if not cell_id:
        return all_p
    used = []
    for run in cell_runs(cell_id):
        p = os.path.join(run, "protocol.json")
        if not os.path.isfile(p):
            continue
        try:
            with open(p) as f:
                nm = json.load(f).get("name", "")
            if nm and nm not in used:
                used.append(nm)
        except Exception:
            pass
    def key(path):
        nm = os.path.splitext(os.path.basename(path))[0]
        return (used.index(nm), "") if nm in used else (len(used), nm.lower())
    return sorted(all_p, key=key)



# =============================================================================
# INSTRUMENTS  -  which MYSTAT is which, and several of them at once
# -----------------------------------------------------------------------------
# Every MYSTAT has the same USB IDs, so a unit is recognised by, in order:
#   1. its USB serial number - only when no other unit reports the same one;
#   2. its calibration as stored in its own flash (offsets, shunt factors, DAC
#      offset and gain), which is measured per unit and so differs between
#      units; a unit that was recalibrated is confirmed by the user;
#   3. the USB port it was last plugged into (a tie-breaker, always confirmed).
# The user names each unit once (the label on its box). The registry, one JSON
# file per unit in <data folder>/instruments/, keeps the name, the identifiers
# and a dated history of the unit's calibration; it travels with the data.
#
# Several units run as several MYSTATLab windows (one process per unit). Their
# coordination is local to the computer, in <settings folder>/units/:
#   port-<port>.lock      the window that holds the unit on that USB port
#   win-<token>.json      each window's status, rewritten every few seconds
#   win-<token>.request   a request from another window (stop, pause, show)
# and a cell being tested holds cells/<cell>/.running.lock in the data folder,
# so one cell cannot be started on two units.
# =============================================================================

INSTRUMENT_SCHEMA_VERSION = 1
INSTRUMENT_KIND = "MYSTATLab MYSTAT unit"
# Files written before the rename say "palstat ..." in place of "MYSTATLab ...".
_LEGACY_KINDS = {"palstat MYSTAT unit": "MYSTATLab MYSTAT unit",
                 "palstat sequence plan": "MYSTATLab sequence plan",
                 "palstat sequence": "MYSTATLab sequence",
                 "palstat ESC model": "MYSTATLab ESC model"}


def _kind(rec):
    """A record's kind, with kinds written under the old name mapped to the new."""
    k = rec.get("kind") if isinstance(rec, dict) else None
    return _LEGACY_KINDS.get(k, k)
UNIT_STATUS_EVERY_S = 2.0           # status file rewritten this often
UNIT_STATUS_STALE_S = 20.0          # older than this: the window is not responding
UNIT_REQUEST_MAX_AGE_S = 120.0      # older requests are ignored
CELL_LOCK_OTHER_HOST_STALE_S = 900.0
# Conversion constants of the MYSTAT's ADC and DAC as MYSTATLab uses them.
MYSTAT_CONVERSION = {"V_full_scale": 13.4, "adc_counts": 2097152, "dac_counts": 524288,
                     "I_full_scale_mA": [250.0, 25.0, 0.25, 0.0025],
                     "ranges": ["200 mA", "20 mA", "200 uA", "2 uA"]}
RANGE_FULL_SCALE_MA = (200.0, 20.0, 0.2, 0.002)
_CAL_KEYS = ("potential_offset", "current_offset", "dac_offset", "dac_gain")

_unit_token = "%d-%s" % (os.getpid(), os.urandom(4).hex())
_real_time = time.time      # status and request times are wall-clock times


def unit_token():
    """This window's identity in the coordination files (one per process)."""
    return _unit_token


def instruments_dir(create=False):
    d = os.path.join(_root_dir(), "instruments")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def units_runtime_dir(create=False):
    """Local coordination folder (locks, status, requests) next to the settings."""
    d = os.path.join(os.path.dirname(settings_path()), "units")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def usb_port_text(bus, port_numbers=None, address=None):
    """'1-4.2' for bus 1, ports (4, 2); without port numbers the bus address,
    which changes when the unit is plugged in again."""
    if port_numbers:
        return "%s-%s" % (bus, ".".join(str(p) for p in port_numbers))
    return "%s-addr%s" % (bus, address)


# ---- calibration -------------------------------------------------------------

def calibration_record(potential_offset=None, current_offset=None, shunt=None,
                       dac_offset=None, dac_gain=None):
    """A calibration as stored with runs and in the registry (None = not stored)."""
    def _i(x):
        return None if x is None else int(round(float(x)))
    return {"potential_offset": _i(potential_offset), "current_offset": _i(current_offset),
            "shunt": None if shunt is None else [round(float(s), 6) for s in shunt],
            "dac_offset": _i(dac_offset), "dac_gain": _i(dac_gain)}


def calibration_complete(cal):
    """True when every value is stored, so the calibration can identify a unit."""
    if not cal:
        return False
    if any(cal.get(k) is None for k in _CAL_KEYS):
        return False
    sh = cal.get("shunt")
    return bool(sh) and len(sh) == 4 and all(s is not None for s in sh)


def same_calibration(a, b):
    if not a or not b:
        return False
    if any(a.get(k) != b.get(k) for k in _CAL_KEYS):
        return False
    sa, sb = a.get("shunt") or [], b.get("shunt") or []
    return len(sa) == len(sb) and all(abs(float(x) - float(y)) < 5e-6
                                      for x, y in zip(sa, sb))


def calibration_diff(old, new):
    """What changed, as short text items ('current_offset -88 -> -91')."""
    out = []
    old, new = old or {}, new or {}
    for k in _CAL_KEYS:
        if old.get(k) != new.get(k):
            out.append("%s %s -> %s" % (k, old.get(k), new.get(k)))
    so, sn = old.get("shunt") or [None] * 4, new.get("shunt") or [None] * 4
    for i in range(4):
        a = so[i] if i < len(so) else None
        b = sn[i] if i < len(sn) else None
        if (a is None) != (b is None) or (a is not None and abs(a - b) >= 5e-6):
            out.append("shunt R%d %s -> %s" % (i + 1, a, b))
    return out


# ---- the registry ------------------------------------------------------------

def unit_file(name):
    return os.path.join(instruments_dir(), _sanitize_name(name, "unit") + ".json")


def list_units():
    """Every registered unit, as records, by name."""
    d = instruments_dir()
    out = []
    if not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        if not f.endswith(".json"):
            continue
        try:
            with open(os.path.join(d, f)) as fh:
                rec = json.load(fh)
        except Exception:
            continue
        if isinstance(rec, dict) and _kind(rec) == INSTRUMENT_KIND and rec.get("name"):
            out.append(rec)
    return out


def load_unit(name):
    try:
        with open(unit_file(name)) as fh:
            rec = json.load(fh)
        return rec if _kind(rec) == INSTRUMENT_KIND else None
    except Exception:
        return None


def save_unit(rec):
    instruments_dir(create=True)
    rec = dict(rec)
    rec["schema_version"] = INSTRUMENT_SCHEMA_VERSION
    rec["kind"] = INSTRUMENT_KIND
    atomic_write_json(unit_file(rec["name"]), rec)
    return rec


def new_unit_record(name, ident):
    now = _now_str()
    rec = {"schema_version": INSTRUMENT_SCHEMA_VERSION, "kind": INSTRUMENT_KIND,
           "name": str(name), "usb_serial": ident.get("usb_serial") or "",
           "serial_shared": False, "manufacturer": ident.get("manufacturer") or "",
           "product": ident.get("product") or "", "first_seen": now, "last_seen": now,
           "last_port": ident.get("usb_port") or "", "calibration": None,
           "calibration_history": [], "notes": ""}
    unit_note_calibration(rec, ident.get("calibration"), "first seen")
    return rec


def unit_note_calibration(rec, cal, source):
    """Record the unit's calibration if it differs from the last one recorded.
    Returns True if something was added."""
    if not cal:
        return False
    if rec.get("calibration") is not None and same_calibration(rec["calibration"], cal):
        return False
    if rec.get("calibration") is None and not any(v is not None for k, v in cal.items()
                                                 if k != "shunt") and not cal.get("shunt"):
        return False
    entry = {"t": _now_str(), "source": source, "calibration": dict(cal)}
    if rec.get("calibration") is not None:
        entry["changed"] = calibration_diff(rec["calibration"], cal)
    rec.setdefault("calibration_history", []).append(entry)
    rec["calibration"] = dict(cal)
    return True


def unit_seen(rec, ident):
    """Update a record with what was read at Connect (not its calibration)."""
    rec["last_seen"] = _now_str()
    if ident.get("usb_port"):
        rec["last_port"] = ident["usb_port"]
    for k in ("manufacturer", "product"):
        if ident.get(k):
            rec[k] = ident[k]
    if ident.get("usb_serial") and not rec.get("usb_serial"):
        rec["usb_serial"] = ident["usb_serial"]
    return rec


def mark_shared_serials(serials, records):
    """Serials reported by more than one plugged-in unit cannot identify a unit;
    the records that hold one are marked (and saved). Returns the shared set."""
    seen, shared = set(), set()
    for s in serials:
        if not s:
            continue
        (shared if s in seen else seen).add(s)
    for r in records:
        if r.get("usb_serial") in shared and not r.get("serial_shared"):
            r["serial_shared"] = True
            try:
                save_unit(r)
            except Exception:
                pass
    return shared


def match_unit(ident, records, shared_serials=()):
    """
    Which registered unit a connected MYSTAT is.

    ident: {"usb_serial", "usb_port", "calibration", ...} as read at Connect.
    Returns (record or None, how, why): how is "sure" (no question needed),
    "confirm" (ask the user: it may be this unit) or "" (unknown unit).
    """
    cal = ident.get("calibration")
    serial = ident.get("usb_serial") or ""
    bad_serials = set(shared_serials) | {r.get("usb_serial") for r in records
                                         if r.get("serial_shared")}
    serial_ok = bool(serial) and serial not in bad_serials
    by_cal = ([r for r in records if same_calibration(r.get("calibration"), cal)]
              if calibration_complete(cal) else [])
    if len(by_cal) == 1:
        r = by_cal[0]
        if serial_ok and r.get("usb_serial") and r["usb_serial"] != serial:
            return r, "confirm", ("its calibration matches %s, but its USB serial is %s, "
                                  "not %s as recorded" % (r["name"], serial, r["usb_serial"]))
        return r, "sure", "its calibration matches"
    by_serial = [r for r in records if serial_ok and r.get("usb_serial") == serial]
    if len(by_serial) == 1:
        r = by_serial[0]
        if calibration_complete(cal) and r.get("calibration") is not None \
                and not same_calibration(r["calibration"], cal):
            last = (r.get("calibration_history") or [{}])[-1].get("t", "?")
            return r, "confirm", ("it has %s's USB serial, but its calibration differs from "
                                  "the one recorded on %s (%s)"
                                  % (r["name"], last, "; ".join(
                                      calibration_diff(r["calibration"], cal)[:4])))
        return r, "sure", "its USB serial matches"
    port = ident.get("usb_port") or ""
    by_port = [r for r in records if port and r.get("last_port") == port]
    if len(by_port) == 1:
        return by_port[0], "confirm", ("it is on the USB port %s last used by %s; neither its "
                                       "serial nor its calibration identifies it"
                                       % (port, by_port[0]["name"]))
    return None, "", ""


def unit_hint(ident, records, shared_serials=()):
    """A likely name for a unit before it is opened (serial or port only)."""
    serial = ident.get("usb_serial") or ""
    bad = set(shared_serials) | {r.get("usb_serial") for r in records if r.get("serial_shared")}
    if serial and serial not in bad:
        hit = [r for r in records if r.get("usb_serial") == serial]
        if len(hit) == 1:
            return hit[0]["name"]
    hit = [r for r in records if ident.get("usb_port") and r.get("last_port") == ident["usb_port"]]
    return hit[0]["name"] + "?" if len(hit) == 1 else ""


def next_unit_name(records):
    names = {r.get("name") for r in records}
    k = 1
    while "MYSTAT-%d" % k in names:
        k += 1
    return "MYSTAT-%d" % k


def instrument_block(unit, cal_in_use, cal_device, range_index, interval_s, demo=False):
    """The 'instrument' entry of a run's record: which unit, and how its readings
    were converted to volts and milliamps."""
    out = {"name": unit.get("name", ""), "usb_serial": unit.get("usb_serial", ""),
           "vid_pid": unit.get("vid_pid", ""), "manufacturer": unit.get("manufacturer", ""),
           "product": unit.get("product", ""), "usb_port": unit.get("usb_port", ""),
           "identified_by": unit.get("identified_by", ""),
           "calibration_at_start": dict(cal_in_use or {}),
           "calibration_on_device": dict(cal_device) if cal_device else None,
           "calibration_matches_device": bool(cal_device) and all(
               (cal_in_use or {}).get(k) == cal_device.get(k)
               for k in ("potential_offset", "current_offset", "shunt")),
           "current_range_at_start": MYSTAT_CONVERSION["ranges"][range_index]
           if 0 <= int(range_index) < 4 else None,
           "conversion": copy.deepcopy(MYSTAT_CONVERSION),
           "sample_interval_s": interval_s, "MYSTATLab_version": MYSTATLAB_VERSION}
    if demo:
        out["simulated"] = True
    return out


# ---- locks -------------------------------------------------------------------

def _pid_alive(pid):
    """Whether a process exists. Never signals it (os.kill(pid, 0) would end the
    process on Windows)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    if sys.platform.startswith("win"):
        try:
            import ctypes
            k = ctypes.WinDLL("kernel32", use_last_error=True)
            h = k.OpenProcess(0x1000, False, pid)      # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return ctypes.get_last_error() == 5     # access denied: it exists
            code = ctypes.c_ulong()
            ok_ = k.GetExitCodeProcess(h, ctypes.byref(code))
            k.CloseHandle(h)
            return bool(ok_) and code.value == 259       # STILL_ACTIVE
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _lock_read(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def _holder_alive(info):
    """Whether the window that wrote a lock or status file (on this computer)
    still runs. A process has one token, so this process's id with another
    token means the writer died and its id was reused."""
    pid = info.get("pid")
    if str(pid) == str(os.getpid()):
        return info.get("token") == unit_token()
    return _pid_alive(pid)


def lock_holder(path, other_host_stale_s=None):
    """The live holder of a lock file (its content), or None if free or stale."""
    info = _lock_read(path)
    if info is None:
        return None
    if info.get("host") == platform.node():
        return info if _holder_alive(info) else None
    if other_host_stale_s is None:
        return info
    try:
        age = time.time() - os.path.getmtime(path)
    except OSError:
        return None
    return info if age < other_host_stale_s else None


def lock_acquire(path, other_host_stale_s=None, **fields):
    """Take a lock file for this window. Returns (True, None) or (False, holder)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    mine = {"token": unit_token(), "pid": os.getpid(), "host": platform.node(),
            "t": _now_str()}
    mine.update(fields)
    for _attempt in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            holder = lock_holder(path, other_host_stale_s)
            if holder is not None and holder.get("token") != unit_token():
                return False, holder
            try:
                os.remove(path)                 # stale, or ours: take it again
            except OSError:
                pass
            continue
        with os.fdopen(fd, "w") as fh:
            json.dump(mine, fh)
        return True, None
    return False, _lock_read(path)


def lock_release(path, stale_too=False, other_host_stale_s=None):
    """Remove a lock file if this window holds it (or, with stale_too, if the
    window that held it no longer exists)."""
    info = _lock_read(path)
    if info is None:
        return
    mine = info.get("token") == unit_token()
    if mine or (stale_too and lock_holder(path, other_host_stale_s) is None):
        try:
            os.remove(path)
        except OSError:
            pass


def port_lock_path(port):
    return os.path.join(units_runtime_dir(), "port-%s.lock" % _sanitize_name(port, "port"))


def cell_lock_path(cell_id):
    return os.path.join(cell_dir(cell_id), ".running.lock")


def ports_in_use():
    """{port: holder} for units held by other live windows on this computer."""
    out = {}
    d = units_runtime_dir()
    if not os.path.isdir(d):
        return out
    for f in os.listdir(d):
        if f.startswith("port-") and f.endswith(".lock"):
            h = lock_holder(os.path.join(d, f))
            if h is not None and h.get("token") != unit_token():
                out[h.get("port", f[5:-5])] = h
    return out


# ---- status and requests between windows -----------------------------------

def _status_path(token):
    return os.path.join(units_runtime_dir(), "win-%s.json" % token)


def _request_path(token):
    return os.path.join(units_runtime_dir(), "win-%s.request" % token)


def write_unit_status(status):
    """Publish this window's status for the other windows' Channels panel."""
    st = dict(status)
    st.update({"token": unit_token(), "pid": os.getpid(), "host": platform.node(),
               "t_epoch": _real_time()})
    try:
        units_runtime_dir(create=True)
        atomic_write_json(_status_path(unit_token()), st)
    except Exception:
        pass


def remove_unit_status():
    for p in (_status_path(unit_token()), _request_path(unit_token())):
        try:
            os.remove(p)
        except OSError:
            pass


def read_unit_statuses():
    """Every window's status, this one first. Files of windows that no longer
    exist are removed; a window that stopped writing is marked not responding."""
    d = units_runtime_dir()
    out = []
    if not os.path.isdir(d):
        return out
    now = _real_time()
    for f in sorted(os.listdir(d)):
        if not (f.startswith("win-") and f.endswith(".json")):
            continue
        p = os.path.join(d, f)
        st = _lock_read(p)
        if not st:
            continue
        if st.get("host") == platform.node() and not _holder_alive(st):
            for q in (p, p[:-5] + ".request"):
                try:
                    os.remove(q)
                except OSError:
                    pass
            continue
        st["responding"] = (now - float(st.get("t_epoch", 0))) < UNIT_STATUS_STALE_S
        st["mine"] = st.get("token") == unit_token()
        out.append(st)
    out.sort(key=lambda s: (not s["mine"], str(s.get("unit") or "~"), s.get("token", "")))
    return out


UNIT_REQUESTS = ("stop", "stop_step", "stop_cycle", "pause", "resume", "show")


def send_unit_request(token, action):
    """Ask another window to do something; it acts within a second or two."""
    if action not in UNIT_REQUESTS:
        raise ValueError("unknown request %s" % action)
    units_runtime_dir(create=True)
    atomic_write_json(_request_path(token), {"action": action, "t_epoch": _real_time(),
                                             "from_token": unit_token(),
                                             "from_pid": os.getpid()})


def take_unit_request():
    """The pending request for this window (and remove it), or None."""
    p = _request_path(unit_token())
    req = _lock_read(p)
    if req is None:
        return None
    try:
        os.remove(p)
    except OSError:
        pass
    if _real_time() - float(req.get("t_epoch", 0)) > UNIT_REQUEST_MAX_AGE_S:
        return None
    return req if req.get("action") in UNIT_REQUESTS else None






# =============================================================================
# RUN SEQUENCES  -  several scripts on one cell, one after another
# -----------------------------------------------------------------------------
# A sequence is a list of library scripts (for example: empty the cell, OCV
# test, dynamic test, HPPC, rate test, cycling). Each script becomes its own
# run, with its own run folder, protocol.json and analyses, exactly as if it
# had been started by hand; the next one starts when the previous one has
# completed and its analyses have finished (so a model fitted from one run is
# there for the next run's live SOC and analyses).
#
# Every script is resolved against the cell and checked when the sequence
# starts; what runs is exactly what was checked. A stop, a safety stop or an
# emergency shutdown halts the sequence; Continue goes on.
#
# Files:
#   <data folder>/sequences/<name>.json        a saved plan (the list of scripts)
#   cells/<cell>/sequences/<time>_<name>.json  one execution of a plan: the
#                                              resolved scripts, which run each
#                                              became, status and events
# =============================================================================

SEQUENCE_PLAN_KIND = "MYSTATLab sequence plan"
SEQUENCE_RUN_KIND = "MYSTATLab sequence"
SEQUENCE_SCHEMA_VERSION = 1
SEQUENCE_WAIT_FOR_ANALYSIS_S = 1800.0   # longest wait for the previous run's analyses


def sequences_dir(create=False):
    d = os.path.join(_root_dir(), "sequences")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def cell_sequences_dir(cell_id, create=False):
    d = os.path.join(cell_dir(cell_id, create=create), "sequences")
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def _rel_to_root(path):
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(_root_dir()))
    except ValueError:
        return path                                   # another drive (Windows)
    return path if rel.startswith("..") else rel


def _abs_from_root(path):
    return path if os.path.isabs(path) else os.path.join(_root_dir(), path)


def sequence_plan(name, script_paths):
    """A plan: a name and the scripts in order (paths kept relative to the data
    folder, so a data folder can be moved)."""
    return {"kind": SEQUENCE_PLAN_KIND, "schema_version": SEQUENCE_SCHEMA_VERSION,
            "name": str(name), "created": _now_str(),
            "scripts": [{"name": os.path.splitext(os.path.basename(p))[0],
                         "path": _rel_to_root(p)} for p in script_paths]}


def save_sequence_plan(plan, name=None):
    sequences_dir(create=True)
    path = os.path.join(sequences_dir(), _sanitize_name(name or plan["name"], "sequence")
                        + ".json")
    atomic_write_json(path, plan)
    return path


def list_sequence_plans():
    d = sequences_dir()
    if not os.path.isdir(d):
        return []
    return sorted(os.path.join(d, f) for f in os.listdir(d) if f.endswith(".json"))


def load_sequence_plan(path):
    """(plan, [script paths that exist], [names of scripts that are missing])."""
    with open(path) as f:
        plan = json.load(f)
    if _kind(plan) != SEQUENCE_PLAN_KIND:
        raise ValueError("%s is not a MYSTATLab sequence" % os.path.basename(path))
    found, missing = [], []
    for s_ in plan.get("scripts", []):
        p = _abs_from_root(s_.get("path", ""))
        (found if os.path.isfile(p) else missing).append(p if os.path.isfile(p)
                                                         else s_.get("name", p))
    return plan, found, missing


def resolve_sequence(script_paths, facts, cell_id=""):
    """
    Read, resolve and check every script of a sequence for one cell.
    Returns (items, errors, notes). An item holds everything its run needs:
    name, path, concrete cycles, analyses, temperatures, test type.
    """
    items, errors, notes = [], [], []
    lim = cell_safety(facts or {})
    for k, path in enumerate(script_paths, 1):
        tag = "%d. %s" % (k, os.path.splitext(os.path.basename(path))[0])
        try:
            payload, warns = read_script(path)
        except Exception as exc:
            errors.append("%s: cannot read it (%s)" % (tag, exc))
            continue
        saved_modes = payload.get("mode_names")
        if saved_modes and not mode_table_compatible(saved_modes):
            errors.append("%s: written for a different mode table; rebuild it in the "
                          "Library" % tag)
            continue
        cycles = payload.get("cycles") or []
        if not cycles or not any(c.get("steps") for c in cycles):
            errors.append("%s: has no steps" % tag)
            continue
        if script_has_expressions(cycles):
            req = script_requirements(cycles)
            if req and not cell_id:
                errors.append("%s: a skeleton - needs a cell (%s)" % (tag, ", ".join(req)))
                continue
            concrete, _report, res_err = resolve_script(cycles, facts or {})
            if res_err:
                errors += ["%s: %s" % (tag, e) for e in res_err]
                continue
        else:
            concrete = copy.deepcopy(cycles)
            rec = payload.get("resolved_from") or {}
            if rec.get("cell_id") and cell_id and rec["cell_id"] != cell_id:
                notes.append("%s: saved for cell %s, used for %s" % (tag, rec["cell_id"],
                                                                      cell_id))
        bad = validate_steps(concrete)
        if bad:
            errors += ["%s: %s" % (tag, e) for e in bad]
            continue
        sp = safety_problems(concrete, lim) if lim else []
        if sp:
            errors += ["%s: beyond the cell's safety limits: %s" % (tag, x) for x in sp[:3]]
            continue
        pp = payload.get("postprocess") or {}
        names = [c.get("name", "") for c in concrete]
        notes += ["%s: %s" % (tag, w) for w in warns if "mode table" not in w]
        items.append({"name": payload.get("name") or os.path.splitext(
                          os.path.basename(path))[0],
                      "path": _rel_to_root(path), "cycles": concrete, "postprocess": pp,
                      "analyses": post_analyses(pp, names),
                      "temperatures": dict(payload.get("temperatures") or {}),
                      "log_interval_s": script_log_interval(payload),
                      "live_soc": bool(payload.get("live_soc", False)),
                      "test_type": infer_test_type(concrete),
                      "kind": "skeleton" if script_requirements(cycles) else "concrete"})
    return items, errors, notes


def simulate_sequence(items, model, soc0=0.5, temp=None, cell=None):
    """Run the scripts of a sequence on a cell model, one after another, the
    cell's state carried from each to the next. Returns a list of
    {name, duration_s, soc_start_pct, soc_end_pct, warnings}; a first step
    that 'ends at once' means the script starts in a state it does not expect."""
    if temp is None:
        temps = ((model or {}).get("dyn") or {}).get("temps") or [25.0]
        temp = float(temps[0])
    sim = _EscCell(model, temp, soc0)
    out = []
    for it in items:
        z0 = sim.z
        steps, _trace, warns = simulate_script(it["cycles"], model, temp=temp, cell=cell,
                                               max_points=1, sim=sim)
        out.append({"name": it["name"], "duration_s": float(steps["duration_s"].sum())
                    if len(steps) else 0.0, "soc_start_pct": 100.0 * z0,
                    "soc_end_pct": 100.0 * sim.z, "warnings": list(warns)})
    return out


def new_sequence_state(name, cell_id, unit, items, plan_path=""):
    return {"kind": SEQUENCE_RUN_KIND, "schema_version": SEQUENCE_SCHEMA_VERSION,
            "name": str(name), "cell_id": cell_id, "unit": unit or "",
            "plan": _rel_to_root(plan_path) if plan_path else "",
            "created": _now_str(), "status": "ready", "index": 0, "stop_after_run": False,
            "items": [dict(it, status="pending", run="") for it in items], "events": []}


def sequence_event(state, kind, **fields):
    ev = {"t": _now_str(), "kind": kind}
    ev.update(fields)
    state.setdefault("events", []).append(ev)


def save_sequence_state(state, path):
    atomic_write_json(path, state)


def load_sequence_state(path):
    with open(path) as f:
        st = json.load(f)
    if _kind(st) != SEQUENCE_RUN_KIND:
        raise ValueError("%s is not a MYSTATLab sequence record" % os.path.basename(path))
    return st


def sequence_next_index(state):
    """The first script not yet completed, or None."""
    for i, it in enumerate(state.get("items", [])):
        if it.get("status") not in ("completed", "skipped"):
            return i
    return None



# =============================================================================
# CUSTOM-MODE LIVE PLOT
# -----------------------------------------------------------------------------
# Two y-axes are available because voltage (~3.8 V) and current (+/-100 mA) on a
# single linear axis squash the voltage trace into a flat line - the 200 mV of
# behaviour that the measurement exists to capture becomes invisible. The right
# axis can be set to <none> for a single-axis view.
# =============================================================================

custom_plot_widget = None
_custom_plot_right_vb = None
_custom_plot_left_curve = None
_custom_plot_right_curve = None
_custom_plot_left_neg = None
_custom_plot_right_neg = None
graph_shown = False            # live graph visible? (WORKSPACE section)
CURRENT_CHANNELS = ("current_mA",)


def _signed_split(xs, ys):
    """(x, y>=0 or nan, y<=0 or nan) so a current trace can be two colours."""
    xa = np.asarray(xs, dtype=float)
    ya = np.asarray(ys, dtype=float)
    pos = np.where(ya >= 0, ya, np.nan)
    neg = np.where(ya <= 0, ya, np.nan)
    return xa, pos, neg


def _custom_channel_label(key):
    for k, lbl, unit in CUSTOM_PLOT_CHANNELS:
        if k == key:
            return lbl, unit
    return key, ""


def _custom_plot_build():
    """Create the plot widget and its two view boxes."""
    global custom_plot_widget, _custom_plot_right_vb
    global _custom_plot_left_curve, _custom_plot_right_curve
    global _custom_plot_left_neg, _custom_plot_right_neg

    custom_plot_widget = pyqtgraph.PlotWidget()
    pi = custom_plot_widget.getPlotItem()
    pi.showGrid(x=True, y=True, alpha=0.25)
    # Downsampling is essential: a full run at ~11 Hz over many hours is
    # millions of points, which cannot be redrawn live without it.
    pi.setDownsampling(auto=True, mode="peak")
    pi.setClipToView(True)

    _custom_plot_left_curve = pi.plot(pen=pyqtgraph.mkPen(THEME["trace"], width=1.5))
    # A current channel is drawn as two curves, + (charge, blue) and
    # - (discharge, amber); the unused one stays empty for other channels.
    _custom_plot_left_neg = pi.plot(pen=pyqtgraph.mkPen(THEME["discharge"], width=1.5))

    # Second view box for the right-hand axis.
    _custom_plot_right_vb = pyqtgraph.ViewBox()
    pi.showAxis("right")
    pi.scene().addItem(_custom_plot_right_vb)
    pi.getAxis("right").linkToView(_custom_plot_right_vb)
    _custom_plot_right_vb.setXLink(pi)
    _custom_plot_right_curve = pyqtgraph.PlotCurveItem(
        pen=pyqtgraph.mkPen(THEME["charge"], width=1.5))
    _custom_plot_right_vb.addItem(_custom_plot_right_curve)
    _custom_plot_right_neg = pyqtgraph.PlotCurveItem(
        pen=pyqtgraph.mkPen(THEME["discharge"], width=1.5))
    _custom_plot_right_vb.addItem(_custom_plot_right_neg)

    def _sync_views():
        # The second ViewBox does not follow the main one automatically; its
        # geometry has to be re-applied whenever the plot is resized.
        _custom_plot_right_vb.setGeometry(pi.vb.sceneBoundingRect())
        _custom_plot_right_vb.linkedViewChanged(pi.vb, _custom_plot_right_vb.XAxis)

    pi.vb.sigResized.connect(_sync_views)
    _sync_views()
    return custom_plot_widget


def _custom_plot_axis_keys():
    """(x_key, left_key, right_key) from the selectors; right may be None."""
    try:
        x = str(custom_plot_x_combo.currentData())
        left = str(custom_plot_y1_combo.currentData())
        rd = custom_plot_y2_combo.currentData()
        right = None if rd in (None, "", "none") else str(rd)
    except NameError:
        x, left, right = "time_s", "voltage_V", "current_mA"
    return x, left, right


def _custom_update_plot():
    """Redraw the live curves from the channel buffers.

    Skipped while the graph is hidden: the buffers keep filling, so showing
    the graph again draws the full history at once."""
    if custom_plot_widget is None or not graph_shown:
        return
    try:
        xk, lk, rk = _custom_plot_axis_keys()
        xs = list(custom_plot_buffers.get(xk, []))
        ls = list(custom_plot_buffers.get(lk, []))
        n = min(len(xs), len(ls))
        if n < 2:
            return
        if lk in CURRENT_CHANNELS:
            xa, pos, neg = _signed_split(xs[:n], ls[:n])
            _custom_plot_left_curve.setData(xa, pos, connect="finite")
            _custom_plot_left_neg.setData(xa, neg, connect="finite")
        else:
            _custom_plot_left_curve.setData(xs[:n], ls[:n])
            _custom_plot_left_neg.setData([], [])

        if rk:
            rs = list(custom_plot_buffers.get(rk, []))
            m = min(len(xs), len(rs))
            if rk in CURRENT_CHANNELS:
                xa, pos, neg = _signed_split(xs[:m], rs[:m])
                _custom_plot_right_curve.setData(xa, pos, connect="finite")
                _custom_plot_right_neg.setData(xa, neg, connect="finite")
            else:
                _custom_plot_right_curve.setData(xs[:m], rs[:m])
                _custom_plot_right_neg.setData([], [])
            _custom_plot_right_vb.setVisible(True)
            _custom_plot_right_vb.enableAutoRange(axis=pyqtgraph.ViewBox.YAxis)
        else:
            _custom_plot_right_curve.setData([], [])
            _custom_plot_right_neg.setData([], [])
            _custom_plot_right_vb.setVisible(False)
    except Exception:
        pass          # a plotting failure must never interrupt a run


def _custom_plot_apply_axes():
    """Re-label the axes and clear stale curves after a selector change."""
    if custom_plot_widget is None:
        return
    xk, lk, rk = _custom_plot_axis_keys()
    pi = custom_plot_widget.getPlotItem()
    xl, xu = _custom_channel_label(xk)
    ll, lu = _custom_channel_label(lk)
    pi.setLabel("bottom", xl, units=xu)
    pi.setLabel("left", ll, units=lu)
    if rk:
        rl, ru = _custom_channel_label(rk)
        pi.setLabel("right", rl, units=ru)
        pi.showAxis("right")
    else:
        pi.hideAxis("right")
    _custom_update_plot()


def _custom_plot_apply_window():
    """Resize the channel buffers to the selected window length."""
    try:
        seconds = int(custom_plot_window_combo.currentData())
    except Exception:
        return
    if seconds <= 0:
        maxlen = 0                       # unlimited: full run
    else:
        # adcread_interval is the sampling period; keep a little headroom
        maxlen = max(200, int(seconds / max(adcread_interval, 1e-3)) + 50)
    custom_plot_reset(maxlen)
    _custom_update_plot()



# =============================================================================
# SCRIPT SKELETONS
# -----------------------------------------------------------------------------
# A script is a program of cycles and steps. Any numeric step field may hold
# either a number or an EXPRESSION, written with a leading "=" as in a
# spreadsheet:
#
#     value : "=-C/30"        C/30 discharge  (MYSTAT current: + = charge)
#     vmin  : "=vmin"         the cell's lower voltage limit
#     vmax  : "=vmax - 0.05"
#
# Variables, taken from the cell's facts:
#     C     1C current in mA  (= nominal capacity [Ah] x 1000)
#     Q     nominal capacity in Ah
#     vmin  lower voltage limit, V
#     vmax  upper voltage limit, V
#     mass  mass in mg
#
# A script with any expression is a SKELETON; resolving it against a cell
# substitutes the values and yields a CONCRETE program. Resolution reports
# every substitution so the operator sees exactly what current and voltage
# will be commanded before starting.
#
# Expressions are evaluated by walking the Python AST with a whitelist of
# node types - never with eval() - because the results are commanded into a
# lithium cell. Only numbers, the variables above, + - * / ** and parentheses
# are accepted.
# =============================================================================

import ast as _ast
import operator as _op

SCRIPT_SCHEMA_VERSION = 3

SKELETON_VARIABLES = {
    "C":    ("1C current", "mA"),
    "Q":    ("nominal capacity", "Ah"),
    "vmin": ("lower voltage limit", "V"),
    "vmax": ("upper voltage limit", "V"),
    "mass": ("mass", "mg"),
}

_SAFE_BINOPS = {_ast.Add: _op.add, _ast.Sub: _op.sub, _ast.Mult: _op.mul,
                _ast.Div: _op.truediv, _ast.Pow: _op.pow}
_SAFE_UNARY = {_ast.USub: _op.neg, _ast.UAdd: _op.pos}


class SkeletonError(ValueError):
    """An expression that cannot be evaluated against the given cell."""


def is_expression(v):
    return isinstance(v, str) and v.strip().startswith("=")


def _expr_names(text):
    """Variable names an expression refers to."""
    try:
        tree = _ast.parse(text.strip().lstrip("="), mode="eval")
    except SyntaxError:
        return set()
    return {n.id for n in _ast.walk(tree) if isinstance(n, _ast.Name)}


def eval_expression(text, env):
    """Evaluate "=..." against env (a dict of variable -> number)."""
    body = str(text).strip()
    if body.startswith("="):
        body = body[1:]
    try:
        tree = _ast.parse(body, mode="eval")
    except SyntaxError as exc:
        raise SkeletonError("cannot parse '%s': %s" % (text, exc.msg))

    def _ev(node):
        if isinstance(node, _ast.Expression):
            return _ev(node.body)
        if isinstance(node, _ast.Constant) and isinstance(node.value, (int, float)) \
                and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, _ast.Name):
            if node.id not in SKELETON_VARIABLES:
                raise SkeletonError("unknown variable '%s' (allowed: %s)"
                                    % (node.id, ", ".join(SKELETON_VARIABLES)))
            if env.get(node.id) is None:
                raise SkeletonError("'%s' needs the cell's %s, which is not set"
                                    % (text, SKELETON_VARIABLES[node.id][0]))
            return float(env[node.id])
        if isinstance(node, _ast.BinOp) and type(node.op) in _SAFE_BINOPS:
            a, b = _ev(node.left), _ev(node.right)
            if isinstance(node.op, _ast.Div) and b == 0:
                raise SkeletonError("division by zero in '%s'" % text)
            return _SAFE_BINOPS[type(node.op)](a, b)
        if isinstance(node, _ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
            return _SAFE_UNARY[type(node.op)](_ev(node.operand))
        raise SkeletonError("'%s' uses something other than numbers, "
                            "variables and + - * / ** ( )" % text)
    return _ev(tree)


def skeleton_env(facts):
    """Variables available to expressions, from a cell's facts."""
    f = facts or {}
    q = f.get("nominal_capacity_Ah")
    try:
        q = float(q) if q not in (None, "") else None
    except (TypeError, ValueError):
        q = None
    def _num(k):
        try:
            v = f.get(k)
            return float(v) if v not in (None, "") else None
        except (TypeError, ValueError):
            return None
    return {"C": q * 1000.0 if q is not None else None, "Q": q,
            "vmin": _num("vmin"), "vmax": _num("vmax"), "mass": _num("mass_mg")}


# =============================================================================
# END CONDITIONS  -  extra ways a step can end ("whichever comes first")
# -----------------------------------------------------------------------------
# A step may carry "ends": a list of conditions checked every reading on top
# of the mode's own ending. Each ends the step when met; "then": "end_cycle"
# also skips the rest of the cycle (e.g. a GITT pulse that reaches vmin).
# Values may be skeleton expressions ("=Q*0.1", "=vmin") like any step field.
#
#   time     step time reaches value                       s
#   charge   charge moved in this step reaches value       Ah
#   v_above  voltage rises above value                     V
#   v_below  voltage falls below value                     V
#   i_below  |current| falls below value                   mA
#   settled  |dV/dt| below value over the last window_s    mV/h (window_s s)
# Nothing has a default: every value (and the settling window) is entered.
# =============================================================================

END_KINDS = (
    ("time", "step time reaches", "s"),
    ("charge", "charge passed in the step reaches", "Ah"),
    ("v_above", "voltage rises above", "V"),
    ("v_below", "voltage falls below", "V"),
    ("i_below", "|current| falls below", "mA"),
    ("settled", "voltage settles: |dV/dt| below", "mV/h"),
)
END_KIND_KEYS = tuple(k for k, _l, _u in END_KINDS)
END_THEN = ("next", "end_cycle")


class EndsEditor:
    """
    A small editor for a step's end conditions: a list plus one input row
    (condition, value, settling window, then) and Add / Remove. Used in
    Library > Scripts (numbers or expressions). `ends` is the list being
    edited; on_change is called after every change.
    """

    def __init__(self, title, allow_expr, on_change=None):
        self.allow_expr = allow_expr
        self.on_change = on_change
        self.ends = []
        self.box = QtWidgets.QGroupBox(title)
        format_box_for_parameter(self.box)
        v = QtWidgets.QVBoxLayout(self.box)
        v.setSpacing(3)
        self.list = QtWidgets.QListWidget()
        self.list.setMaximumHeight(70)
        v.addWidget(self.list)
        r1 = QtWidgets.QHBoxLayout()
        self.kind = QtWidgets.QComboBox()
        for k, lbl, unit in END_KINDS:
            self.kind.addItem("%s (%s)" % (lbl, unit), k)
        r1.addWidget(self.kind, 1)
        v.addLayout(r1)
        r2 = QtWidgets.QHBoxLayout()
        self.value = QtWidgets.QLineEdit()
        self.value.setPlaceholderText("value" + (" or =expression" if allow_expr else ""))
        self.window = QtWidgets.QLineEdit()
        self.window.setPlaceholderText("window (s)")
        self.window.setToolTip("Settling only: the time span the dV/dt fit uses.")
        self.window.setEnabled(False)
        self.then = QtWidgets.QComboBox()
        self.then.addItem("then next step", "next")
        self.then.addItem("then skip rest of cycle", "end_cycle")
        r2.addWidget(self.value, 1)
        r2.addWidget(self.window)
        r2.addWidget(self.then)
        v.addLayout(r2)
        r3 = QtWidgets.QHBoxLayout()
        self.add_btn = QtWidgets.QPushButton("Add condition")
        self.del_btn = QtWidgets.QPushButton("Remove selected")
        r3.addWidget(self.add_btn)
        r3.addWidget(self.del_btn)
        v.addLayout(r3)
        self.kind.currentIndexChanged.connect(
            lambda *_: self.window.setEnabled(self.kind.currentData() == "settled"))
        self.add_btn.clicked.connect(lambda *_: self.add())
        self.del_btn.clicked.connect(lambda *_: self.remove())

    def _val(self, text, what):
        t = str(text).strip()
        if not t:
            raise ValueError("enter the %s" % what)
        if t.startswith("="):
            if not self.allow_expr:
                raise ValueError("expressions are written in the Library; enter a number here")
            eval_expression(t, {k: 1.0 for k in SKELETON_VARIABLES})
            return t
        return float(t)

    def add(self):
        k = self.kind.currentData()
        try:
            e = {"kind": k, "value": self._val(self.value.text(), "value")}
            if k == "settled":
                e["window_s"] = self._val(self.window.text(), "settling window (s)")
        except (ValueError, SkeletonError) as exc:
            _lib_msg("End condition", str(exc), "warn")
            return
        if self.then.currentData() == "end_cycle":
            e["then"] = "end_cycle"
        prob = step_problem({"mode": 0, "value": 0.0, "duration": 1.0, "ends": [e]})
        if prob:
            _lib_msg("End condition", prob[1], "warn")
            return
        self.ends.append(e)
        self.value.setText("")
        self.window.setText("")
        self.refresh()
        if self.on_change:
            self.on_change()

    def remove(self):
        r = self.list.currentRow()
        if 0 <= r < len(self.ends):
            del self.ends[r]
            self.refresh()
            if self.on_change:
                self.on_change()

    def set(self, ends):
        """Edit this list (the same list object, so changes land in place)."""
        self.ends = ends if ends is not None else []
        self.refresh()

    def refresh(self):
        self.list.clear()
        for e in self.ends:
            self.list.addItem(ends_text({"ends": [e]})[3:])


def _step_values(st):
    """Every value of a step, including those inside its end conditions."""
    for k, v in st.items():
        if k == "ends":
            for e in v or []:
                for kk, vv in e.items():
                    yield kk, vv
        else:
            yield k, v


def ends_text(st):
    """Short text for a step's end conditions ('' when there are none)."""
    out = []
    for e in st.get("ends") or []:
        k, v = e.get("kind"), e.get("value")
        unit = dict((a, c) for a, _b, c in END_KINDS).get(k, "")
        vt = v if isinstance(v, str) else "%g" % float(v)
        txt = {"time": "t>=%s s", "charge": "Q>=%s Ah", "v_above": "V>%s",
               "v_below": "V<%s", "i_below": "|I|<%s mA",
               "settled": "dV/dt<%s mV/h"}.get(k, k + " %s") % vt
        if k == "settled":
            w = e.get("window_s")
            txt += " over %s s" % (w if isinstance(w, str) else "%g" % float(w or 0))
        if e.get("then") == "end_cycle":
            txt += " (end cycle)"
        out.append(txt)
    return ("or " + ", ".join(out)) if out else ""


def script_requirements(cycles):
    """Which variables a script needs; empty means it is already concrete."""
    need = set()
    for cyc in cycles or []:
        for st in cyc.get("steps", []):
            for _k, v in _step_values(st):
                if is_expression(v):
                    need |= _expr_names(v)
    return sorted(need & set(SKELETON_VARIABLES))


def resolve_script(cycles, facts):
    """
    Substitute a cell's facts into a script.

    Returns (concrete_cycles, report_lines, errors). Nothing is returned as
    concrete if any expression fails - a half-resolved program must never be
    runnable.
    """
    env = skeleton_env(facts)
    out, report, errors = [], [], []
    for ci, cyc in enumerate(cycles or []):
        new_steps = []
        for si, st in enumerate(cyc.get("steps", [])):
            ns = dict(st)
            m = ns.get("mode", 0)
            label = "%s / step %d (%s)" % (cyc.get("name", "Cycle %d" % (ci + 1)),
                                          si + 1, CUSTOM_MODE_NAMES[m]
                                          if 0 <= m < len(CUSTOM_MODE_NAMES) else m)
            for k, v in st.items():
                if not is_expression(v):
                    continue
                try:
                    val = eval_expression(v, env)
                except SkeletonError as exc:
                    errors.append("%s, %s: %s" % (label, k, exc))
                    continue
                if k == "max_loops":
                    val = int(round(val))
                ns[k] = val
                report.append("%s: %s = %s -> %g" % (label, k, v.strip(), val))
            if st.get("ends"):
                new_ends = []
                for ei, e in enumerate(st["ends"]):
                    ne = dict(e)
                    for k, v in e.items():
                        if not is_expression(v):
                            continue
                        try:
                            ne[k] = eval_expression(v, env)
                        except SkeletonError as exc:
                            errors.append("%s, end condition %d %s: %s" % (label, ei + 1, k, exc))
                            continue
                        report.append("%s: end condition %d (%s) %s = %s -> %g"
                                      % (label, ei + 1, e.get("kind"), k, v.strip(), ne[k]))
                    new_ends.append(ne)
                ns["ends"] = new_ends
            # A dynamic profile's data is scaled to peak_mA; if the peak was an
            # expression, the stored profile must be rescaled with the resolved
            # value or it would still reflect the placeholder.
            if m == 5 and ns.get("profile_raw") and not is_expression(ns.get("peak_mA")):
                try:
                    ns["profile_data"] = normalize_profile(ns["profile_raw"],
                                                           float(ns["peak_mA"]))
                except Exception as exc:
                    errors.append("%s: could not scale profile: %s" % (label, exc))
            new_steps.append(ns)
        out.append({"name": cyc.get("name", "Cycle %d" % (ci + 1)),
                    "steps": new_steps})
    if errors:
        return None, report, errors
    return out, report, errors


ESC_CYCLE_NAMES = {"OCV": ["OCV S1", "OCV S2", "OCV S3", "OCV S4"],
                   "Dynamic": ["Dynamic S1", "Dynamic S2", "Dynamic S3"]}


def infer_test_type(cycles):
    """
    "OCV" or "Dynamic" when the cycle names are the ESC set, else "".

    The ESC analysis needs exactly these names to find its CSV files, so the
    names decide the test type; there is no separate setting to disagree
    with them.
    """
    names = {c.get("name", "") for c in cycles or []}
    hits = [t for t, need in ESC_CYCLE_NAMES.items() if set(need) <= names]
    return hits[0] if len(hits) == 1 else ""


def esc_naming_note(cycles, run_esc):
    """A warning when ESC is wanted (or half-named for) but cannot run."""
    names = {c.get("name", "") for c in cycles or []}
    if infer_test_type(cycles):
        return ""
    partial = [t for t, need in ESC_CYCLE_NAMES.items() if names & set(need)]
    if partial:
        t = partial[0]
        miss = [n for n in ESC_CYCLE_NAMES[t] if n not in names]
        return ("cycles look like an ESC %s test but %s %s missing; the ESC "
                "analysis needs all of %s" % (t, ", ".join(miss),
                                              "is" if len(miss) == 1 else "are",
                                              ", ".join(ESC_CYCLE_NAMES[t])))
    if run_esc:
        return ("ESC analysis is on but no cycles are named OCV S1-S4 or Dynamic "
                "S1-S3, so the ESC stage will be skipped")
    return ""


# How often a run writes a data row (s), unless the script sets its own. A row
# is also written at the first and last reading of every step.
LOG_INTERVAL_DEFAULT_S = 5.0
LOG_INTERVAL_MIN_S = 0.1
LOG_INTERVAL_MAX_S = 3600.0


def script_log_interval(payload):
    """The data interval (s) a script asks for; the default for older scripts."""
    try:
        v = float((payload or {}).get("log_interval_s"))
    except (TypeError, ValueError):
        return LOG_INTERVAL_DEFAULT_S
    if not (LOG_INTERVAL_MIN_S <= v <= LOG_INTERVAL_MAX_S):
        return LOG_INTERVAL_DEFAULT_S
    return v


def script_payload(name, cycles, postprocess=None, description="",
                   cell_id="", cell_facts=None, test_type="", temperatures=None,
                   log_interval_s=None, live_soc=False):
    """A script file. Kind is derived: skeleton if any expression is present."""
    req = script_requirements(cycles)
    payload = {
        "schema_version": SCRIPT_SCHEMA_VERSION,
        "kind": "skeleton" if req else "concrete",
        "name": str(name),
        # OCV / Dynamic tells the ESC post-processing which model to fit. It
        # follows the cycle names (the test_type argument is kept only so old
        # callers still work).
        "test_type": infer_test_type(cycles),
        # Suggested test/reference temperatures from the builder; the values
        # actually recorded for a run are the ones set on Experimentation.
        "temperatures": dict(temperatures or {}),
        "description": str(description or ""),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode_names": list(CUSTOM_MODE_NAMES),
        "requires": req,
        "postprocess": dict(postprocess or {}),
        # how often a data row is written, and whether SOC is estimated live
        "log_interval_s": script_log_interval({"log_interval_s": log_interval_s}),
        "live_soc": bool(live_soc),
        "cycles": copy.deepcopy(cycles),
    }
    if cell_id:
        payload["resolved_from"] = {
            "cell_id": str(cell_id),
            "resolved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "facts": {k: v for k, v in (cell_facts or {}).items()
                      if k in STALENESS_KEYS},
        }
    return payload




def script_has_expressions(cycles):
    for cyc in cycles or []:
        for st in cyc.get("steps", []):
            if any(is_expression(v) for _k, v in _step_values(st)):
                return True
    return False


def read_script(path):
    """Load any script version into the v3 shape. Returns (payload, warnings)."""
    payload, warnings = load_protocol_file(path)
    # the ESC test type follows the cycle names, whatever an older file says
    payload["test_type"] = infer_test_type(payload.get("cycles"))
    payload.setdefault("temperatures", {})
    payload.setdefault("kind", "skeleton"
                       if script_requirements(payload.get("cycles")) else "concrete")
    payload.setdefault("description", "")
    payload.setdefault("postprocess", {})
    payload["log_interval_s"] = script_log_interval(payload)
    payload["live_soc"] = bool(payload.get("live_soc", False))
    payload["requires"] = script_requirements(payload.get("cycles"))
    return payload, warnings



# =============================================================================
# RECIPES  -  scripts written as plain text
# -----------------------------------------------------------------------------
# A recipe is a script written one step per line in plain words:
#
#     script "OCV test"
#     cycle "OCV S1"
#       rest 2 h
#       discharge at C/30 until vmin
#       rest 2 h
#
# parse_recipe() compiles a recipe into exactly the schema-v3 script the
# Library editor saves, so resolving against a cell, staleness, Apply and the
# runner are all unchanged. The language itself is documented for people in
# RECIPE_GUIDE.md and for AI models in RECIPE_AI_PROMPT.md.
#
# Nothing in a recipe is executed. Numbers are read through the unit tables
# below; anything that depends on the cell (C, Q, vmin, vmax, mass) becomes a
# "=..." expression that eval_expression() checks now and resolves later.
#
# Every step verb maps to exactly one MYSTAT mode:
#     rest / charge|discharge ... for     -> 2  GS - Hold I, Timed
#     charge|discharge ... until          -> 3  GS - Hold I, Until V limit
#     hold ... for                        -> 0  PS - Hold V, Timed
#     hold ... until ... current          -> 1  PS - Hold V, Until I limit
#     auto-hold                           -> 4  Auto-I V-Hold
#     play current profile                -> 5  Dynamic - Current Profile
#     dither                              -> 6  Dither
#     play current|voltage waveform       -> 7  Waveform Profile (V or I)
#     apply                               -> 2 or 3 with a signed current
# =============================================================================

import re as _re


class RecipeError(ValueError):
    """A recipe line that cannot be compiled. Message is for the operator."""


_RQ_NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_RQ_UNUM = r"(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"

# unit -> factor into the field's base unit (mA, V, s)
_RQ_CURRENT_UNITS = {"a": 1000.0, "ma": 1.0, "ua": 1e-3, "\u00b5a": 1e-3,
                     "na": 1e-6}
_RQ_VOLTAGE_UNITS = {"v": 1.0, "mv": 1e-3}
_RQ_TIME_UNITS = {"s": 1.0, "sec": 1.0, "secs": 1.0, "second": 1.0,
                  "seconds": 1.0, "min": 60.0, "mins": 60.0, "minute": 60.0,
                  "minutes": 60.0, "h": 3600.0, "hr": 3600.0, "hrs": 3600.0,
                  "hour": 3600.0, "hours": 3600.0}

_RQ_UNIT_NAMES = {"current": "mA, uA or A", "voltage": "V or mV",
                  "time": "s, min or h", "charge": "mAh, Ah, or N% of Q"}

# Mode 6 current range index -> ASCII name (current_range_list uses a micro sign)
_RQ_RANGE_NAMES = ["200 mA", "20 mA", "200 uA", "2 uA"]

# Maximum steps after loops are unrolled; a typo like "repeat 10000" is caught.
RECIPE_MAX_STEPS = 5000

# Mode 1 and the waveform modes need a bound on the side the operator did not
# state. 200 mA is the largest range; the runner's 215 mA guard sits above it.
_RQ_I_RAIL = 200.0
_RQ_V_RAIL = 12.0


def _rq_fmt(x):
    """Compact number text that reads back to (almost exactly) the same float."""
    s = "%.10g" % float(x)
    return "0" if s in ("-0", "+0") else s


def _rq_check_expr(body):
    """Raise RecipeError unless body is a valid skeleton expression."""
    try:
        eval_expression("=" + body, {k: 1.0 for k in SKELETON_VARIABLES})
    except SkeletonError as exc:
        msg = str(exc)
        m = _re.search(r"unknown variable '(\w+)'", msg)
        if m and _re.fullmatch(r"\s*\w+\s*", body):
            msg += (". If '%s' is a loop placeholder like {rate}, the line must "
                    "be inside its 'for each' block." % m.group(1))
        raise RecipeError(msg)


def _rq_expr(body, scale=1.0):
    body = body.strip()
    _rq_check_expr(body)
    if scale != 1.0:
        body = "(%s)*%s" % (body, _rq_fmt(scale))
    return "=" + body


def _rq_is_simple(body):
    """True for a product/quotient of names and numbers: safe to prefix '-'."""
    return bool(_re.fullmatch(r"\s*[\w.]+(?:\s*[*/]\s*[\w.]+)*\s*", body))


def _rq_neg(v):
    if is_expression(v):
        body = v.strip()[1:].strip()
        if body.startswith("-") and _rq_is_simple(body[1:]):
            return "=" + body[1:].strip()
        return "=-" + body if _rq_is_simple(body) else "=-(%s)" % body
    return -float(v)


def _rq_strip_sign(text):
    t = text.strip()
    if t[:1] in "+-":
        return t[0], t[1:].strip()
    return "", t


def _rq_unit_value(text, units, what):
    """'<number> <unit>' or '{expr} <unit>' -> float or '=expr' in base units."""
    t = text.strip()
    m = _re.fullmatch(r"\{(.+)\}\s*([^\W\d_]+)", t, _re.U)
    if m:
        u = m.group(2).lower()
        if u not in units:
            raise RecipeError("'%s' is not a %s unit (use %s)"
                              % (m.group(2), what, _RQ_UNIT_NAMES[what]))
        return _rq_expr(m.group(1), units[u])
    m = _re.fullmatch(r"\{\s*(.+?)\s*\}", t)
    if m:
        if _re.fullmatch(r"\w+", m.group(1)) and m.group(1) not in SKELETON_VARIABLES:
            raise RecipeError("{%s} is a loop placeholder used outside its 'for each' "
                              "block" % m.group(1))
        raise RecipeError("a formula needs its unit after the braces, e.g. {%s} %s"
                          % (m.group(1), {"current": "mA", "voltage": "V",
                                          "time": "s", "charge": "mAh"}[what]))
    m = _re.fullmatch(r"(%s)\s*([^\W\d_]+)" % _RQ_NUM, t, _re.U)
    if m:
        u = m.group(2).lower()
        if u not in units:
            raise RecipeError("'%s' is not a %s unit (use %s)"
                              % (m.group(2), what, _RQ_UNIT_NAMES[what]))
        return float(m.group(1)) * units[u]
    if _re.fullmatch(_RQ_NUM, t):
        raise RecipeError("'%s' needs a unit, e.g. '%s %s'"
                          % (t, t, {"current": "mA", "voltage": "V",
                                    "time": "s", "charge": "mAh"}[what]))
    raise RecipeError("cannot read '%s' as a %s" % (t, what))


def _rq_current(text, signed=False):
    """Current in mA. C-rates (C/30, 0.5C, 2C, C) become expressions."""
    sign, t = _rq_strip_sign(text)
    if sign and not signed:
        raise RecipeError("write the size of the current without a sign ('%s'); "
                          "charge/discharge already sets the direction" % text.strip())
    tl = t.replace(" ", "").lower()
    val = None
    m = _re.fullmatch(r"c/(%s)" % _RQ_UNUM, tl)
    if m:
        if float(m.group(1)) == 0:
            raise RecipeError("C/0 is not a current")
        val = "=C/%s" % _rq_fmt(float(m.group(1)))
    elif tl == "c" or tl == "1c":
        val = "=C"
    else:
        m = _re.fullmatch(r"(%s)\*?c" % _RQ_UNUM, tl)
        if m:
            val = "=%s*C" % _rq_fmt(float(m.group(1)))
    if val is None:
        val = _rq_unit_value(t, _RQ_CURRENT_UNITS, "current")
    return _rq_neg(val) if sign == "-" else val


def _rq_voltage(text):
    """Voltage in V: '3.7 V', '3700 mV', 'vmax', 'vmin + 50 mV', '{expr} V'."""
    t = text.strip()
    m = _re.fullmatch(r"(vmin|vmax)(?:\s*([+-])\s*(%s)\s*(mv|v))?" % _RQ_UNUM,
                      t, _re.I)
    if m:
        name = m.group(1).lower()
        if not m.group(2):
            return "=" + name
        off = float(m.group(3)) * _RQ_VOLTAGE_UNITS[m.group(4).lower()]
        return "=%s%s%s" % (name, m.group(2), _rq_fmt(off))
    return _rq_unit_value(t, _RQ_VOLTAGE_UNITS, "voltage")


def _rq_time(text):
    """Duration in s. Accepts several parts: '1 h 30 min'."""
    t = text.strip()
    if t.startswith("{"):
        return _rq_unit_value(t, _RQ_TIME_UNITS, "time")
    parts = _re.findall(r"(%s)\s*([^\W\d_]+)" % _RQ_UNUM, t, _re.U)
    rebuilt = "".join(a + b for a, b in parts)
    if not parts or rebuilt != _re.sub(r"\s+", "", t):
        return _rq_unit_value(t, _RQ_TIME_UNITS, "time")   # raises a clear error
    total = 0.0
    for num, unit in parts:
        u = unit.lower()
        if u not in _RQ_TIME_UNITS:
            raise RecipeError("'%s' is not a time unit (use s, min or h)" % unit)
        total += float(num) * _RQ_TIME_UNITS[u]
    return total


def _rq_positive(v, what):
    if not is_expression(v) and float(v) <= 0:
        raise RecipeError("%s must be greater than zero" % what)
    return v


def _rq_split(text, sep=","):
    """Split on sep outside quotes, braces and brackets."""
    out, buf, depth, quote = [], [], 0, ""
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in "\"'":
            quote = ch
        elif ch in "{[(":
            depth += 1
        elif ch in "}])":
            depth -= 1
        if ch == sep and depth == 0:
            out.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    out.append("".join(buf).strip())
    return [p for p in out if p]


def _rq_unquote(text):
    t = text.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        return t[1:-1]
    return t


def _rq_other_bound(given, side):
    """
    The voltage bound on the side a step was not told about.

    Same convention as the OCV/Dynamic/C-rate builders: 1 V beyond the cell's
    opposite limit when the stated bound is written with vmin/vmax, so it
    never trips. A plain-number bound gets the 12 V rail instead, because the
    cell's limits are not known.
    """
    if is_expression(given) and ({"vmin", "vmax"} & _expr_names(given)):
        return "=vmin-1" if side == "low" else "=vmax+1"
    return -_RQ_V_RAIL if side == "low" else _RQ_V_RAIL


def _rq_profile_source(text, kind):
    """
    Profile/waveform data: built-in UDDS, a file, or inline values.

    kind 'profile' (mode 5, shape only - it is rescaled to the peak),
    'I' (waveform in mA) or 'V' (waveform in V).
    """
    t = text.strip()
    if _re.fullmatch(r"(?:built-?in\s+)?udds", t, _re.I):
        if kind != "profile":
            raise RecipeError("UDDS is a current profile; use "
                              "'play current profile UDDS'")
        return list(UDDS_PROFILE_RAW), "UDDS"
    m = _re.fullmatch(r"values\s*\[(.*)\]\s*([^\W\d_]*)", t, _re.I | _re.U | _re.S)
    if m:
        try:
            vals = [float(x) for x in _rq_split(m.group(1))]
        except ValueError:
            raise RecipeError("values [...] must be plain numbers separated by commas")
        if not vals:
            raise RecipeError("values [...] is empty")
        unit = m.group(2).lower()
        if kind == "profile":
            if unit:
                raise RecipeError("a current profile is only a shape (it is scaled "
                                  "to 'peak'), so its values take no unit")
        else:
            units = _RQ_CURRENT_UNITS if kind == "I" else _RQ_VOLTAGE_UNITS
            if not unit:
                raise RecipeError("give the waveform values a unit: values [...] %s"
                                  % ("mA" if kind == "I" else "V"))
            if unit not in units:
                raise RecipeError("'%s' is not a %s unit" % (
                    unit, "current" if kind == "I" else "voltage"))
            base = _RQ_CURRENT_UNITS["ma"] if kind == "I" else 1.0
            vals = [v * units[unit] / base for v in vals]
        return vals, None
    path = _rq_unquote(t)
    cands = [path]
    if not os.path.isabs(path):
        if data_root:
            cands += [os.path.join(data_root, path),
                      os.path.join(data_root, "profiles", path)]
    for p in cands:
        if os.path.isfile(p):
            try:
                return _parse_profile_file(p), None
            except Exception as exc:
                raise RecipeError("could not read profile file '%s': %s" % (p, exc))
    raise RecipeError("profile '%s' not found. Use UDDS, values [...], or a file "
                      "path (full path, or relative to the data folder)" % path)


# ------------------------------------------------------------------ options --
# Each option is a comma-separated clause after the step's main words.

_RQ_OPT = {
    "label":      r"label\s+(.+)",
    "stop_below": r"stop\s+below\s+(.+)",
    "stop_above": r"stop\s+above\s+(.+)",
    "until":      r"until\s+(.+)",
    "ramp":       r"ramp\s+from\s+(.+?)\s+at\s+(.+?)\s*(?:/\s*s|per\s+s(?:ec(?:ond)?)?)",
    "every":      r"every\s+(.+)",
    "peak":       r"(?:scale\s+)?peak(?:\s+to)?\s+(.+)",
    "loop":       r"loop\s+(?:(\d+)\s*(?:times?|x)?|(forever|until\s+voltage(?:\s+limit)?))",
    "check":      r"check\s+(.+?)(?:\s+at\s+0\s*ma)?(?:\s+after\s+each\s+loop)?",
    "between":    r"current\s+between\s+(.+?)\s+and\s+(.+)",
    "leaves":     r"stop\s+if\s+current\s+leaves\s+(.+?)\s+to\s+(.+)",
    "step":       r"(?:current\s+)?step\s+(.+)",
    "tolerance":  r"tol(?:erance)?\s+(.+)",
    "K":          r"k\s*=?\s*(%s)" % _RQ_NUM,
    "exponent":   r"exp(?:onent)?\s*=?\s*(%s)" % _RQ_NUM,
    "range":      r"(?:current\s+)?range\s+(.+)",
}

_RQ_OPT_HELP = {
    "label": "label \"text\"", "stop_below": "stop below <voltage>",
    "stop_above": "stop above <voltage>", "until": "until <voltage>",
    "ramp": "ramp from <current> at <current>/s", "every": "every <time>",
    "peak": "peak <current>", "loop": "loop <N> times | loop forever",
    "check": "check <time> at 0 mA", "between": "current between <I> and <I>",
    "leaves": "stop if current leaves <I> to <I>", "step": "step <current>",
    "tolerance": "tolerance <voltage>", "K": "K <number>",
    "exponent": "exponent <number>", "range": "range 200 mA|20 mA|200 uA|2 uA",
}


def _rq_options(parts, allowed):
    got = {}
    for p in parts:
        for key in allowed:
            m = _re.fullmatch(_RQ_OPT[key], p.strip(), _re.I | _re.S)
            if m:
                if key in got:
                    raise RecipeError("'%s' is given twice" % key.replace("_", " "))
                got[key] = m
                break
        else:
            raise RecipeError("don't understand '%s' here. This step accepts: %s"
                              % (p, "; ".join(_RQ_OPT_HELP[k] for k in allowed)))
    return got


def _rq_apply_label(st, opts):
    if "label" in opts:
        st["label"] = _rq_unquote(opts["label"].group(1))


def _rq_apply_ramp(st, opts, direction):
    """Acclimate ramp for modes 2/3. direction +1/-1, or 0 for signed text."""
    if "ramp" not in opts:
        return
    start_txt, rate_txt = opts["ramp"].group(1), opts["ramp"].group(2)
    sign, _ = _rq_strip_sign(start_txt)
    if direction == 0 or sign:
        start = _rq_current(start_txt, signed=True)
    else:
        start = _rq_current(start_txt)
        if direction < 0:
            start = _rq_neg(start)
    rate = _rq_positive(_rq_current(rate_txt), "ramp rate")
    st["acclimate"] = True
    st["acclimate_start"] = start
    st["acclimate_rate"] = rate


# -------------------------------------------------------------------- steps --

_RQ_CHARGE_UNITS = {"ah": 1.0, "mah": 1e-3, "uah": 1e-6, "\u00b5ah": 1e-6}


def _rq_charge(text):
    """Charge in Ah: '5 mAh', '0.01 Ah', '{Q/10} Ah', '10% of Q'."""
    t = text.strip()
    m = _re.fullmatch(r"(%s)\s*%%\s*of\s*(?:q|capacity|the\s+capacity)" % _RQ_UNUM, t, _re.I)
    if m:
        frac = float(m.group(1)) / 100.0
        if frac <= 0:
            raise RecipeError("a percentage of Q must be greater than zero")
        return "=Q*%s" % _rq_fmt(frac)
    return _rq_unit_value(t, _RQ_CHARGE_UNITS, "charge")


def _rq_end(text):
    """One 'or ...' option -> an end-condition dict."""
    t = text.strip()
    e = {}
    m = _re.search(r"\s+then\s+(?:end|skip)\s+(?:the\s+)?(?:rest\s+of\s+(?:the\s+)?)?cycle$",
                   t, _re.I)
    if m:
        e["then"] = "end_cycle"
        t = t[:m.start()].strip()
    m = _re.fullmatch(r"or\s+when\s+settled\s+below\s+(%s)\s*mv/h\s+over\s+(.+)" % _RQ_UNUM,
                      t, _re.I)
    if m:
        e.update(kind="settled", value=_rq_positive(float(m.group(1)), "settling rate"),
                 window_s=_rq_positive(_rq_time(m.group(2)), "settling window"))
        return e
    if _re.match(r"or\s+when\s+settled", t, _re.I):
        raise RecipeError("write settling as: or when settled below 1 mV/h over 10 min "
                          "(both the rate and the window are needed)")
    m = _re.fullmatch(r"or\s+when\s+current\s+(?:falls\s+|drops\s+)?below\s+(.+)", t, _re.I)
    if m:
        e.update(kind="i_below", value=_rq_positive(_rq_current(m.group(1)), "current"))
        return e
    m = _re.fullmatch(r"or\s+after\s+(.+?)\s+(?:has\s+)?passed", t, _re.I)
    if m:
        e.update(kind="charge", value=_rq_positive(_rq_charge(m.group(1)), "charge"))
        return e
    m = _re.fullmatch(r"or\s+after\s+(.+)", t, _re.I)
    if m:
        body = m.group(1).strip()
        if _re.search(r"(?:\bu?m?ah\b|\u00b5ah|%\s*of)", body, _re.I):
            e.update(kind="charge", value=_rq_positive(_rq_charge(body), "charge"))
        else:
            e.update(kind="time", value=_rq_positive(_rq_time(body), "time"))
        return e
    m = _re.fullmatch(r"or\s+(?:when\s+)?(?:(?:the\s+)?voltage\s+)?(?:rises\s+|goes\s+)?above\s+(.+)",
                      t, _re.I)
    if m:
        e.update(kind="v_above", value=_rq_voltage(m.group(1)))
        return e
    m = _re.fullmatch(r"or\s+(?:when\s+)?(?:(?:the\s+)?voltage\s+)?(?:falls\s+|drops\s+|goes\s+)?below\s+(.+)",
                      t, _re.I)
    if m:
        e.update(kind="v_below", value=_rq_voltage(m.group(1)))
        return e
    raise RecipeError("don't understand '%s'. End conditions: or after <time>; "
                      "or after <charge> passed (mAh, Ah, or N%% of Q); or above <V>; "
                      "or below <V>; or when current below <I>; or when settled below "
                      "<rate> mV/h over <time>; any of them + 'then end cycle'" % t)


def _rq_step(text):
    """Compile one step line (with any 'or ...' end conditions)."""
    parts = _rq_split(text)
    ors = [p for p in parts[1:] if _re.match(r"or\s", p, _re.I)]
    others = [parts[0]] + [p for p in parts[1:] if not _re.match(r"or\s", p, _re.I)]
    st = _rq_step_core(", ".join(others))
    if ors:
        st["ends"] = [_rq_end(p) for p in ors]
    return st


def _rq_step_core(text):
    """Compile one step line into a step dict. Raises RecipeError."""
    parts = _rq_split(text)
    main, rest = parts[0], parts[1:]
    ml = main.lower()

    # open circuit for <t>   (cell relay open, voltage logged)
    m = _re.fullmatch(r"(?:rest\s+at\s+)?open[\s-]+circuit(?:\s+for)?\s+(.+)", main, _re.I)
    if m:
        opts = _rq_options(rest, ["label"])
        st = {"mode": MODE_OPEN_CIRCUIT,
              "duration": _rq_positive(_rq_time(m.group(1)), "open-circuit time")}
        _rq_apply_label(st, opts)
        return st

    # rest <time>
    m = _re.fullmatch(r"rest(?:\s+for)?\s+(.+)", main, _re.I)
    if m:
        opts = _rq_options(rest, ["label"])
        st = {"mode": 2, "value": 0.0,
              "duration": _rq_positive(_rq_time(m.group(1)), "rest time")}
        _rq_apply_label(st, opts)
        return st

    # charge|discharge at <I> for <t> / until <V>
    m = _re.fullmatch(r"(charge|discharge)\s+at\s+(.+?)\s+(for|until)\s+(.+)",
                      main, _re.I)
    if m:
        direction = 1 if m.group(1).lower() == "charge" else -1
        cur = _rq_positive(_rq_current(m.group(2)), "current")
        val = cur if direction > 0 else _rq_neg(cur)
        if m.group(3).lower() == "for":
            opts = _rq_options(rest, ["ramp", "label"])
            st = {"mode": 2, "value": val,
                  "duration": _rq_positive(_rq_time(m.group(4)), "duration")}
        else:
            target = _rq_voltage(m.group(4))
            other_key = "stop_below" if direction > 0 else "stop_above"
            opts = _rq_options(rest, [other_key, "ramp", "label"])
            if direction > 0:
                lo = (_rq_voltage(opts["stop_below"].group(1))
                      if "stop_below" in opts else _rq_other_bound(target, "low"))
                st = {"mode": 3, "value": val, "vmin": lo, "vmax": target}
            else:
                hi = (_rq_voltage(opts["stop_above"].group(1))
                      if "stop_above" in opts else _rq_other_bound(target, "high"))
                st = {"mode": 3, "value": val, "vmin": target, "vmax": hi}
        _rq_apply_ramp(st, opts, direction)
        _rq_apply_label(st, opts)
        return st

    # apply <signed I> for <t> / until voltage leaves <V> to <V>
    m = _re.fullmatch(r"apply\s+(.+?)\s+until\s+voltage\s+leaves\s+(.+?)\s+to\s+(.+)",
                      main, _re.I)
    if m:
        opts = _rq_options(rest, ["ramp", "label"])
        st = {"mode": 3, "value": _rq_current(m.group(1), signed=True),
              "vmin": _rq_voltage(m.group(2)), "vmax": _rq_voltage(m.group(3))}
        _rq_apply_ramp(st, opts, 0)
        _rq_apply_label(st, opts)
        return st
    m = _re.fullmatch(r"apply\s+(.+?)\s+for\s+(.+)", main, _re.I)
    if m:
        opts = _rq_options(rest, ["ramp", "label"])
        st = {"mode": 2, "value": _rq_current(m.group(1), signed=True),
              "duration": _rq_positive(_rq_time(m.group(2)), "duration")}
        _rq_apply_ramp(st, opts, 0)
        _rq_apply_label(st, opts)
        return st

    # hold <V> until current leaves <I> to <I>
    m = _re.fullmatch(r"hold\s+(.+?)\s+until\s+current\s+leaves\s+(.+?)\s+to\s+(.+)",
                      main, _re.I)
    if m:
        opts = _rq_options(rest, ["label"])
        st = {"mode": 1, "value": _rq_voltage(m.group(1)),
              "imin": _rq_current(m.group(2), signed=True),
              "imax": _rq_current(m.group(3), signed=True)}
        _rq_apply_label(st, opts)
        return st
    # hold <V> until [charge|discharge] current falls below <I>
    m = _re.fullmatch(r"hold\s+(.+?)\s+until\s+(?:the\s+)?(charge\s+|discharge\s+)?"
                      r"current\s+(?:falls|drops|decays|is)\s+(?:to\s+)?below\s+(.+)",
                      main, _re.I)
    if m:
        opts = _rq_options(rest, ["label"])
        v = _rq_voltage(m.group(1))
        word = (m.group(2) or "").strip().lower()
        if not word:
            names = _expr_names(v) if is_expression(v) else set()
            if names == {"vmax"}:
                word = "charge"
            elif names == {"vmin"}:
                word = "discharge"
            else:
                raise RecipeError("say 'until charge current falls below ...' or "
                                  "'until discharge current falls below ...' - "
                                  "the direction cannot be guessed from %s"
                                  % m.group(1).strip())
        lim = _rq_positive(_rq_current(m.group(3)), "current limit")
        if word == "charge":
            st = {"mode": 1, "value": v, "imin": lim, "imax": _RQ_I_RAIL}
        else:
            st = {"mode": 1, "value": v, "imin": -_RQ_I_RAIL, "imax": _rq_neg(lim)}
        _rq_apply_label(st, opts)
        return st
    # hold <V> for <t>
    m = _re.fullmatch(r"hold\s+(.+?)\s+for\s+(.+)", main, _re.I)
    if m:
        opts = _rq_options(rest, ["label"])
        st = {"mode": 0, "value": _rq_voltage(m.group(1)),
              "duration": _rq_positive(_rq_time(m.group(2)), "duration")}
        _rq_apply_label(st, opts)
        return st
    if ml.startswith("hold"):
        raise RecipeError("a hold needs 'for <time>' or 'until charge|discharge "
                          "current falls below <current>'; add ', or after <time>' "
                          "or ', or when current below <current>' for a second limit")

    # auto-hold <V> for <t>
    m = _re.fullmatch(r"(?:auto-?\s*hold|settle\s+at)\s+(.+?)\s+for\s+(.+)", main, _re.I)
    if m:
        opts = _rq_options(rest, ["between", "step", "tolerance", "label"])
        d = SCRIPT_MODE_DEFAULTS[4]
        st = {"mode": 4, "value": _rq_voltage(m.group(1)),
              "imin": d["imin"], "imax": d["imax"],
              "dither_step": d["dither_step"], "dither_tol": d["dither_tol"],
              "duration": _rq_positive(_rq_time(m.group(2)), "duration")}
        if "between" in opts:
            st["imin"] = _rq_current(opts["between"].group(1), signed=True)
            st["imax"] = _rq_current(opts["between"].group(2), signed=True)
        if "step" in opts:
            st["dither_step"] = _rq_positive(_rq_current(opts["step"].group(1)),
                                             "current step")
        if "tolerance" in opts:
            st["dither_tol"] = _rq_positive(_rq_voltage(opts["tolerance"].group(1)),
                                            "tolerance")
        _rq_apply_label(st, opts)
        return st
    if _re.match(r"(?:auto-?\s*hold|settle)\b", ml):
        raise RecipeError("auto-hold needs a time: 'auto-hold 3.7 V for 1 h'")

    # dither around <V> by <V> for <t>
    m = _re.fullmatch(r"dither\s+(?:around\s+)?(.+?)\s+by\s+(.+?)\s+for\s+(.+)",
                      main, _re.I)
    if m:
        opts = _rq_options(rest, ["K", "exponent", "range", "label"])
        st = {"mode": 6, "value": _rq_voltage(m.group(1)),
              "amplitude": _rq_positive(_rq_voltage(m.group(2)), "amplitude"),
              "chirp_K": 4440.0, "chirp_exp": 1.9,
              "duration": _rq_positive(_rq_time(m.group(3)), "duration"),
              "curr_range": 1}
        if "K" in opts:
            st["chirp_K"] = _rq_positive(float(opts["K"].group(1)), "K")
        if "exponent" in opts:
            st["chirp_exp"] = _rq_positive(float(opts["exponent"].group(1)), "exponent")
        if "range" in opts:
            name = _re.sub(r"\s+", " ", opts["range"].group(1).strip().lower())
            name = name.replace("\u00b5", "u")
            names = [n.lower() for n in _RQ_RANGE_NAMES]
            if name not in names:
                raise RecipeError("range must be one of: %s" % ", ".join(_RQ_RANGE_NAMES))
            st["curr_range"] = names.index(name)
        _rq_apply_label(st, opts)
        return st
    if ml.startswith("dither"):
        raise RecipeError("write a dither as: dither around 3.7 V by 10 mV for 30 min")

    # play current profile <source> [every <t>]
    m = _re.fullmatch(r"play\s+(?:current\s+)?profile\s+(.+?)(?:\s+every\s+(.+))?",
                      main, _re.I | _re.S)
    if m:
        opts = _rq_options(rest, ["peak", "until", "stop_below", "stop_above",
                                  "loop", "check", "every", "label"])
        raw, _src = _rq_profile_source(m.group(1), "profile")
        every = m.group(2) or (opts["every"].group(1) if "every" in opts else None)
        if m.group(2) and "every" in opts:
            raise RecipeError("'every' is given twice")
        if "peak" not in opts:
            raise RecipeError("a profile needs 'peak <current>', e.g. peak C/2. "
                              "The profile is scaled so its largest |value| is the peak.")
        peak = _rq_positive(_rq_current(opts["peak"].group(1)), "peak")
        if "until" in opts and "stop_below" in opts:
            raise RecipeError("use either 'until' or 'stop below', not both")
        low_m = opts.get("until") or opts.get("stop_below")
        if low_m is None:
            raise RecipeError("a profile needs a lower voltage stop: 'until vmin' "
                              "or 'stop below 3.0 V'")
        lo = _rq_voltage(low_m.group(1))
        hi = (_rq_voltage(opts["stop_above"].group(1)) if "stop_above" in opts
              else _rq_other_bound(lo, "high"))
        st = {"mode": 5,
              "profile_data": (normalize_profile(raw, float(peak))
                               if not is_expression(peak) else list(raw)),
              "profile_raw": list(raw),
              "profile_interval": (_rq_positive(_rq_time(every), "interval")
                                   if every else 1.0),
              "peak_mA": peak, "vmin": lo, "vmax": hi,
              "max_loops": 0, "check_enable": False, "check_duration": 0.0}
        if "loop" in opts:
            st["max_loops"] = int(opts["loop"].group(1)) if opts["loop"].group(1) else 0
        if "check" in opts:
            st["check_enable"] = True
            st["check_duration"] = _rq_positive(_rq_time(opts["check"].group(1)),
                                                "check time")
        _rq_apply_label(st, opts)
        return st

    # play current|voltage waveform <source> [every <t>]
    m = _re.fullmatch(r"play\s+(current|voltage)\s+waveform\s+(.+?)(?:\s+every\s+(.+))?",
                      main, _re.I | _re.S)
    if m:
        ctrl = "I" if m.group(1).lower() == "current" else "V"
        allowed = ["loop", "every", "label"]
        allowed += (["stop_below", "stop_above"] if ctrl == "I"
                    else ["leaves", "between"])
        opts = _rq_options(rest, allowed)
        raw, _src = _rq_profile_source(m.group(2), ctrl)
        every = m.group(3) or (opts["every"].group(1) if "every" in opts else None)
        if m.group(3) and "every" in opts:
            raise RecipeError("'every' is given twice")
        st = {"mode": 7, "control": ctrl, "profile_data": list(raw),
              "profile_raw": list(raw),
              "profile_interval": (_rq_positive(_rq_time(every), "interval")
                                   if every else 1.0),
              "max_loops": 1}
        if "loop" in opts:
            st["max_loops"] = int(opts["loop"].group(1)) if opts["loop"].group(1) else 0
        if ctrl == "I":
            if "stop_below" not in opts and "stop_above" not in opts:
                raise RecipeError("a current waveform needs voltage stops: "
                                  "'stop below <V>' and/or 'stop above <V>'")
            if "stop_below" in opts:
                st["vmin"] = _rq_voltage(opts["stop_below"].group(1))
            if "stop_above" in opts:
                st["vmax"] = _rq_voltage(opts["stop_above"].group(1))
            if "vmin" not in st:
                st["vmin"] = _rq_other_bound(st["vmax"], "low")
            if "vmax" not in st:
                st["vmax"] = _rq_other_bound(st["vmin"], "high")
        else:
            w = opts.get("leaves") or opts.get("between")
            if w is None or ("leaves" in opts and "between" in opts):
                raise RecipeError("a voltage waveform needs one current window: "
                                  "'stop if current leaves -50 mA to 50 mA'")
            st["imin"] = _rq_current(w.group(1), signed=True)
            st["imax"] = _rq_current(w.group(2), signed=True)
        _rq_apply_label(st, opts)
        return st

    if ml.startswith("play"):
        raise RecipeError("write 'play current profile ...', 'play current waveform ...' "
                          "or 'play voltage waveform ...'")
    if _re.match(r"(charge|discharge)\b", ml):
        raise RecipeError("write '%s at <current> for <time>' or '%s at <current> "
                          "until <voltage>'" % ((ml.split()[0],) * 2))
    if ml.startswith("apply"):
        raise RecipeError("write 'apply <+/-current> for <time>' or 'apply "
                          "<+/-current> until voltage leaves <V> to <V>'")
    import difflib as _dl
    first = ml.split()[0] if ml.split() else ""
    near = _dl.get_close_matches(first, ["rest", "charge", "discharge", "hold",
                                         "auto-hold", "dither", "play", "apply",
                                         "cycle", "repeat", "script", "type",
                                         "temps", "post", "end", "interval",
                                         "live"], n=1, cutoff=0.7)
    raise RecipeError("unknown step '%s'.%s Steps start with: rest, open circuit, "
                      "charge, discharge, hold, auto-hold, dither, play, apply"
                      % (first, " Did you mean '%s'?" % near[0] if near else ""))


# ------------------------------------------------------------- lines/blocks --

def _rq_clean_lines(text):
    out = []
    raw_lines = str(text).replace("\t", "    ").splitlines()
    # A whole AI reply may be pasted: if it has ``` fences, only the fenced
    # part is the recipe. Line numbers still count from the top of the paste.
    fenced = any(r.strip().startswith("```") for r in raw_lines)
    inside = False
    for ln, raw in enumerate(raw_lines, 1):
        if raw.strip().startswith("```"):
            inside = not inside
            continue
        if fenced and not inside:
            continue
        s, quote = [], ""
        for ch in raw:                       # strip a '#' comment outside quotes
            if quote:
                if ch == quote:
                    quote = ""
            elif ch in "\"'":
                quote = ch
            elif ch == "#":
                break
            s.append(ch)
        s = "".join(s).strip()
        s = _re.sub(r"^(?:[-*\u2022]\s+|\d+[.)]\s+)", "", s)       # list bullets
        s = _re.sub(r"^(?:and\s+then|then|next|finally)\s*,?\s+", "", s, flags=_re.I)
        s = _re.sub(r"[.;:]+$", "", s).strip()
        if s:
            out.append((ln, s))
    return out


def _rq_expand(lines, errors):
    """Unroll 'repeat N times' and 'for each x in a, b' blocks (closed by 'end')."""
    count = [0]

    def block(i, opener):
        items = []
        while i < len(lines):
            ln, s = lines[i]
            if _re.fullmatch(r"end(?:\s+(?:repeat|for|for\s+each|loop|block))?", s, _re.I):
                if opener is None:
                    errors.append("line %d: 'end' without a 'repeat' or 'for each' "
                                  "before it" % ln)
                    i += 1
                    continue
                return items, i + 1
            m = _re.fullmatch(r"repeat\s+(\d+)\s*(?:times?|x)?", s, _re.I)
            f = _re.fullmatch(r"for\s+each\s+(\w+)\s+in\s+(.+)", s, _re.I)
            if m or f:
                body, i = block(i + 1, ln)
                if m:
                    n = int(m.group(1))
                    if n < 1:
                        errors.append("line %d: repeat needs at least 1" % ln)
                        continue
                    for k in range(1, n + 1):
                        items += [(bl, bs.replace("{n}", str(k))) for bl, bs in body]
                        count[0] += len(body)
                        if count[0] > RECIPE_MAX_STEPS:
                            raise RecipeError("line %d: loops expand to more than "
                                              "%d lines" % (ln, RECIPE_MAX_STEPS))
                else:
                    var = f.group(1)
                    vals = _rq_split(f.group(2))
                    if not vals:
                        errors.append("line %d: 'for each' has no values" % ln)
                        continue
                    for k, v in enumerate(vals, 1):
                        items += [(bl, bs.replace("{%s}" % var, _rq_unquote(v)))
                                  for bl, bs in body]
                        count[0] += len(body)
                        if count[0] > RECIPE_MAX_STEPS:
                            raise RecipeError("line %d: loops expand to more than "
                                              "%d lines" % (ln, RECIPE_MAX_STEPS))
                continue
            items.append((ln, s))
            i += 1
        if opener is not None:
            errors.append("line %d: this block has no matching 'end'" % opener)
        return items, i

    try:
        items, _ = block(0, None)
    except RecipeError as exc:
        errors.append(str(exc))
        return []
    return items


def _rq_post(text):
    cfg = {}
    for it in _re.split(r"[,;]|\s+and\s+", text):
        t = _re.sub(r"\s+", " ", it.strip().lower())
        if not t:
            continue
        m = _re.fullmatch(r"(?:esc|esc model)(?: (with|without) hysteresis)?"
                          r"(?: (?:and )?(\d+) (?:poles|rc pairs))?", t)
        if m:
            cfg["run_esc"] = True
            if m.group(1):
                cfg["esc_do_hyst"] = m.group(1) == "with"
            if m.group(2):
                cfg["esc_numpoles"] = int(m.group(2))
            continue
        m = _re.fullmatch(r"(\d+) (?:poles?|rc pairs?)|(?:poles|rc pairs) (\d+)", t)
        if m:
            cfg["esc_numpoles"] = int(m.group(1) or m.group(2))
            continue
        if t in ("hysteresis", "with hysteresis"):
            cfg["esc_do_hyst"] = True
        elif t in ("no hysteresis", "without hysteresis"):
            cfg["esc_do_hyst"] = False
        elif t in ("dqdv", "dq/dv", "ica", "differential capacity"):
            cfg["do_dqdv"] = True
        elif t in ("dvdq", "dv/dq", "dva", "differential voltage"):
            cfg["do_dvdq"] = True
        elif t in ("summary", "cycle summary"):
            cfg["do_summary"] = True
        elif t in ("step table", "steps", "step summary"):
            cfg["do_step_table"] = True
        elif t in ("ir", "find ir", "internal resistance", "resistance", "pulse",
                   "pulses", "hppc", "dcir", "pulse resistance"):
            cfg["find_ir"] = True
        elif t in ("rate", "rates", "rate capability", "c-rate", "c rate"):
            cfg["do_rate"] = True
        elif t in ("gitt", "titration"):
            cfg["do_gitt"] = True
        elif t in ("relaxation", "rests", "relax"):
            cfg["do_relax"] = True
        elif t in ("accuracy", "control accuracy", "noise"):
            cfg["do_accuracy"] = True
        elif t == "none":
            pass
        else:
            raise RecipeError("unknown analysis '%s'. Use: summary, rate, dqdv, dvdq, "
                              "pulse (or ir), gitt, relaxation, accuracy, esc [with|without "
                              "hysteresis] [N poles], none" % it.strip())
    return cfg


_RQ_POST_FULL = {"run_esc": False, "esc_do_hyst": True, "esc_numpoles": 3,
                 "do_dqdv": False, "do_dvdq": False, "do_summary": False,
                 "do_step_table": False, "find_ir": False, "do_rate": False,
                 "do_gitt": False, "do_relax": False, "do_accuracy": False}


def parse_recipe(text):
    """
    Compile recipe text into a script payload.

    Returns (payload, errors, notes). payload is None when there are errors;
    every error names its line so it can be fixed (or pasted back to an AI).
    """
    errors, notes = [], []
    lines = _rq_expand(_rq_clean_lines(text), errors)
    head = {"name": "", "desc": [], "temps": {}, "post": None, "interval": None,
            "live_soc": False}
    cycles, cur = [], None
    nsteps = 0
    for ln, s in lines:
        sl = s.lower()
        try:
            m = _re.fullmatch(r"(?:script|name)\s*:?\s+(.+)", s, _re.I)
            if m:
                head["name"] = _rq_unquote(m.group(1))
                continue
            m = _re.fullmatch(r"(?:test\s+)?type\s*:?\s+(\w+)(?:\s+test)?", s, _re.I)
            if m:
                # The ESC test type comes from the cycle names (infer_test_type);
                # a 'type' line from an older recipe is accepted and ignored.
                notes.append("line %d: 'type' is not needed - the ESC test type "
                             "comes from the cycle names" % ln)
                continue
            m = _re.fullmatch(r"(?:description|note|notes)\s*:?\s+(.+)", s, _re.I)
            if m:
                head["desc"].append(_rq_unquote(m.group(1)))
                continue
            deg = r"\s*(?:\u00b0\s*)?(?:c|degc|deg\s*c)?"
            m = _re.fullmatch(r"temp(?:erature)?s?\s*:?\s+(%s)%s\s*/\s*(%s)%s"
                              % (_RQ_NUM, deg, _RQ_NUM, deg), s, _re.I)
            if m:
                head["temps"] = {"test": float(m.group(1)), "ref": float(m.group(2))}
                continue
            m = _re.fullmatch(r"(test|reference|ref)\s+temp(?:erature)?\s*:?\s+(%s)%s"
                              % (_RQ_NUM, deg), s, _re.I)
            if m:
                key = "test" if m.group(1).lower() == "test" else "ref"
                head["temps"][key] = float(m.group(2))
                continue
            if _re.match(r"temp", sl):
                raise RecipeError("write temperatures as: temps 25 C / 25 C "
                                  "(test / reference)")
            m = (_re.fullmatch(r"(?:data\s+|log\s+|record\s+)?interval\s*:?\s+(.+)",
                               s, _re.I)
                 or _re.fullmatch(r"record\s+every\s+(.+)", s, _re.I))
            if m:
                v = _rq_time(m.group(1))
                if is_expression(v):
                    raise RecipeError("the data interval is a fixed time, e.g. "
                                      "'interval 1 s'")
                v = float(v)
                if not (LOG_INTERVAL_MIN_S <= v <= LOG_INTERVAL_MAX_S):
                    raise RecipeError("the data interval must be between %g s and %g s"
                                      % (LOG_INTERVAL_MIN_S, LOG_INTERVAL_MAX_S))
                head["interval"] = v
                continue
            m = _re.fullmatch(r"live\s+soc(?:\s*:?\s*(on|off|yes|no))?", s, _re.I)
            if m:
                head["live_soc"] = (m.group(1) or "on").lower() in ("on", "yes")
                continue
            m = _re.fullmatch(r"(?:post(?:-?processing)?|analysis|analyze|analyse)"
                              r"\s*:?\s+(.+)", s, _re.I)
            if m:
                if head["post"] is None:
                    head["post"] = {}
                head["post"].update(_rq_post(m.group(1)))
                continue
            m = _re.fullmatch(r"cycle\s*:?\s+(.+)", s, _re.I)
            if m:
                cur = {"name": _rq_unquote(m.group(1)), "steps": [], "_line": ln}
                cycles.append(cur)
                ph = _re.search(r"\{(\w+)\}", cur["name"])
                if ph:
                    raise RecipeError("{%s} in the cycle name is a loop placeholder "
                                      "used outside its 'for each' block" % ph.group(1))
                continue
            if _re.fullmatch(r"(?:repeat|for\s+each)\b.*", s, _re.I):
                raise RecipeError("could not read this loop. Write 'repeat 3 times' "
                                  "or 'for each rate in 0.2C, 0.5C' and close it "
                                  "with 'end'")
            st = _rq_step(s)
            if cur is None:
                cur = {"name": "Cycle 1", "steps": [], "_line": ln}
                cycles.append(cur)
                notes.append("line %d: steps before any 'cycle' line went into "
                             "'Cycle 1'" % ln)
            cur["steps"].append(st)
            nsteps += 1
        except (ValueError, OverflowError) as exc:     # RecipeError included
            errors.append("line %d: %s\n    %s" % (ln, exc, s))
            if cur is not None:
                cur["_bad"] = True

    for c in cycles:
        if not c["steps"] and not c.get("_bad"):
            errors.append("line %d: cycle '%s' has no steps" % (c["_line"], c["name"]))
    if not cycles and not errors:
        errors.append("no steps found")
    seen = set()
    for c in cycles:
        if c["name"] in seen:
            notes.append("cycle name '%s' is used more than once; each cycle "
                         "writes its own CSV, so give them different names"
                         % c["name"])
        seen.add(c["name"])
    if errors:
        return None, errors, notes

    clean = [{"name": c["name"], "steps": c["steps"]} for c in cycles]
    if not head["name"]:
        notes.append("no script name - add a line: script \"my test\"")
    post = {}
    if head["post"] is not None:
        post = dict(_RQ_POST_FULL)
        post.update(head["post"])
    temps = head["temps"]
    if temps and len(temps) == 1:
        notes.append("only one temperature given; set both with: temps 25 C / 25 C")
    payload = script_payload(head["name"], clean, postprocess=post,
                             description=" ".join(head["desc"]),
                             temperatures=temps, log_interval_s=head["interval"],
                             live_soc=head["live_soc"])
    return payload, errors, notes


# ---------------------------------------------------------------- checking --

def _rq_num(step, key, default):
    """A step field as a float, or None if it is still an expression."""
    v = step.get(key, default)
    if is_expression(v):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def step_problem(step):
    """
    First hardware/consistency problem with one step, as (title, message), or
    None. Shared by the run-start check and the recipe checker. Fields that are
    still expressions are skipped - they are checked after resolving.
    """
    m = step.get("mode")
    n = lambda k, d=0: _rq_num(step, k, d)

    def _lt(a, b):          # True only when both are known and a >= b fails
        return a is not None and b is not None and a >= b

    if m in [0, 1]:
        v = n("value")
        if v is not None and abs(v) > 12:
            return ("Voltage Error", "Target voltage must be within [-12, 12] V.")
    if m in [2, 3]:
        v = n("value")
        if v is not None and abs(v) > 200:
            return ("Current Error", "Target current must be within [-200, 200] mA.")
        if step.get("acclimate", False):
            r = n("acclimate_rate")
            if r is not None and r <= 0:
                return ("Acclimate Error",
                        "Acclimate ramp rate must be a positive value in mA/s.")
            a = n("acclimate_start")
            if a is not None and abs(a) > 200:
                return ("Acclimate Error",
                        "Acclimate start current must be within [-200, 200] mA.")
            if a is not None and v is not None and a == v:
                return ("Acclimate Error",
                        "Acclimate start current must differ from target current.")
    if m in [0, 2, 8]:
        d = n("duration")
        if d is not None and d <= 0:
            return ("Duration Error", "Duration must be a positive number of seconds.")
    if m == 3:
        lo, hi = n("vmin"), n("vmax")
        if _lt(lo, hi):
            return ("Voltage Window Error", "Vmin must be strictly less than Vmax.")
        if (lo is not None and abs(lo) > 12) or (hi is not None and abs(hi) > 12):
            return ("Voltage Window Error", "Vmin and Vmax must each be within [-12, 12] V.")
    if m == 1:
        if _lt(n("imin"), n("imax")):
            return ("Current Window Error", "Imin must be strictly less than Imax.")
    if m == 5:
        if len(step.get("profile_data", [])) == 0:
            return ("Profile Error", "No current profile loaded for this step.")
        if _lt(n("vmin"), n("vmax")):
            return ("Voltage Window Error", "Vmin must be strictly less than Vmax.")
        iv = n("profile_interval")
        if iv is not None and iv <= 0:
            return ("Interval Error", "Profile interval must be a positive number of seconds.")
        if not is_expression(step.get("peak_mA")) and \
                max(abs(v) for v in step["profile_data"]) > 200:
            return ("Current Error", "Normalized profile peak exceeds 200 mA.")
    if m == 4:
        if _lt(n("imin"), n("imax")):
            return ("V-Hold Current Error", "Imin must be strictly less than Imax.")
        s = n("dither_step")
        if s is not None and s <= 0:
            return ("V-Hold Step Error", "I step size must be a positive value in mA.")
        t = n("dither_tol")
        if t is not None and t <= 0:
            return ("V-Hold Tolerance Error", "Tolerance must be a positive value in V.")
    if m == 7:
        if not step.get("profile_data"):
            return ("Profile Error", "No waveform loaded for this step.")
        iv = n("profile_interval")
        if iv is not None and iv < adcread_interval:
            return ("Interval Error",
                    "Update interval must be at least %.2f s (the ADC sampling "
                    "interval). Below that the waveform advances faster than the "
                    "instrument can sample and points would be skipped."
                    % adcread_interval)
        if step.get("control", "I") == "V":
            lo, hi = n("imin"), n("imax")
            if _lt(lo, hi):
                return ("Current Bound Error", "Imin must be less than Imax.")
            if lo is not None and hi is not None and max(abs(lo), abs(hi)) > 200.0:
                return ("Current Bound Error",
                        "Current bounds must be within +/-200 mA (hardware range limit).")
        else:
            if _lt(n("vmin"), n("vmax")):
                return ("Voltage Bound Error", "Vmin must be less than Vmax.")
            pk = max(abs(v) for v in step["profile_data"])
            if pk > 200.0:
                return ("Current Limit Exceeded",
                        "Waveform peak is %.1f mA, beyond the 200 mA hardware limit." % pk)
    for ei, e in enumerate(step.get("ends") or []):
        k = e.get("kind")
        tag = "End Condition %d" % (ei + 1)
        if k not in END_KIND_KEYS:
            return (tag + " Error", "Unknown end condition '%s'." % k)
        if e.get("then", "next") not in END_THEN:
            return (tag + " Error", "'then' must be next or end_cycle.")
        if e.get("value") in (None, ""):
            return (tag + " Error", "The %s condition needs a value." % k)
        try:
            v = None if is_expression(e["value"]) else float(e["value"])
        except (TypeError, ValueError):
            return (tag + " Error", "The %s value is not a number." % k)
        if k in ("time", "charge", "i_below", "settled") and v is not None and v <= 0:
            return (tag + " Error", "The %s value must be greater than zero." % k)
        if k in ("v_above", "v_below") and v is not None and abs(v) > 12:
            return (tag + " Error", "Voltage conditions must be within [-12, 12] V.")
        if k == "settled":
            w = e.get("window_s")
            if w in (None, ""):
                return (tag + " Error", "A settling condition needs its time window.")
            try:
                wv = None if is_expression(w) else float(w)
            except (TypeError, ValueError):
                return (tag + " Error", "The settling window is not a number.")
            if wv is not None and wv <= 0:
                return (tag + " Error", "The settling window must be greater than zero.")
    if m == 6:
        a = n("amplitude")
        if a is not None and a <= 0:
            return ("Dither Amplitude Error", "Amplitude must be a positive value in V.")
        d = n("duration")
        if d is not None and d <= 0:
            return ("Dither Duration Error", "Duration must be a positive value in s.")
        k = n("chirp_K")
        if k is not None and k <= 0:
            return ("Dither K Error", "K must be a positive value.")
        p = n("chirp_exp")
        if p is not None and p <= 0:
            return ("Dither Exponent Error", "Exponent must be a positive value.")
        v = n("value")
        if v is not None and a is not None and abs(v) + a > 12.0:
            return ("Dither Range Error", "|V center| + Amplitude must be <= 12 V (DAC rail).")
    return None


def validate_steps(cycles):
    """Every step problem in a program, as readable lines (empty = all good)."""
    out = []
    for ci, cyc in enumerate(cycles or []):
        if not cyc.get("steps"):
            out.append("cycle %d '%s': has no steps" % (ci + 1, cyc.get("name", "")))
        for si, st in enumerate(cyc.get("steps", [])):
            p = step_problem(st)
            if p:
                out.append("cycle %d '%s' step %d: %s - %s"
                           % (ci + 1, cyc.get("name", ""), si + 1, p[0], p[1]))
    return out


def _rq_hours(sec):
    if sec >= 3600:
        return "%.2f h" % (sec / 3600.0)
    if sec >= 60:
        return "%.1f min" % (sec / 60.0)
    return "%.0f s" % sec


def recipe_summary(cycles, facts=None):
    """Dry-run lines for a CONCRETE program: time, peak current, how steps end."""
    q = None
    try:
        q = float((facts or {}).get("nominal_capacity_Ah"))
    except (TypeError, ValueError):
        q = None
    lines, total_t, open_steps = [], 0.0, 0
    for ci, cyc in enumerate(cycles):
        t_fixed, peak, opens, bound = 0.0, 0.0, 0, 0.0
        for st in cyc.get("steps", []):
            m = st.get("mode")
            if m in (0, 2, 4, 6, 8):
                t_fixed += float(st.get("duration", 0))
            if m in (2, 3):
                peak = max(peak, abs(float(st.get("value", 0))))
                if st.get("acclimate"):
                    peak = max(peak, abs(float(st.get("acclimate_start", 0))))
            if m == 3:
                opens += 1
                i = abs(float(st.get("value", 0)))
                if q and i > 0:
                    bound += q * 1000.0 / i * 3600.0
            if m == 1:
                opens += 1
            if m == 4:
                peak = max(peak, abs(float(st.get("imin", 0))),
                           abs(float(st.get("imax", 0))))
            if m in (5, 7):
                n = len(st.get("profile_data", []))
                loops = int(st.get("max_loops", 0) or 0)
                if m == 5 or st.get("control", "I") == "I":
                    peak = max([peak] + [abs(v) for v in st.get("profile_data", [])])
                if loops > 0:
                    t_fixed += loops * n * float(st.get("profile_interval", 1.0))
                else:
                    opens += 1
        txt = "%s: %d step(s), timed %s" % (cyc.get("name", "Cycle %d" % (ci + 1)),
                                             len(cyc.get("steps", [])), _rq_hours(t_fixed))
        if opens:
            txt += " + %d step(s) that end on a limit" % opens
            if bound:
                txt += " (at most ~%s if a full capacity passes)" % _rq_hours(bound)
        txt += ", peak %.4g mA" % peak
        lines.append(txt)
        total_t += t_fixed
        open_steps += opens
    lines.append("Total timed: %s%s" % (_rq_hours(total_t),
                 ", plus %d limit-ended step(s)" % open_steps if open_steps else ""))
    return lines


def check_recipe(payload, facts=None, cell_id=""):
    """Errors and report lines for a compiled recipe, against a cell if given."""
    cycles = payload.get("cycles") or []
    errors, report = [], []
    note = esc_naming_note(cycles, (payload.get("postprocess") or {}).get("run_esc"))
    if note:
        report.append("NOTE - " + note)
    req = script_requirements(cycles)
    errors += validate_steps(cycles)
    if errors:
        return errors, report
    if req and not facts:
        report.append("Skeleton - uses the cell's %s; the actual currents and voltages "
                      "depend on the cell (preview it on a cell)." % ", ".join(req))
        return errors, report
    concrete = cycles
    if script_has_expressions(cycles):
        concrete, res_report, res_err = resolve_script(cycles, facts or {})
        if res_err:
            return ["cannot resolve for %s: %s" % (cell_id or "this cell", e)
                    for e in res_err], report
        errors += validate_steps(concrete)
        if errors:
            return ["for %s, %s" % (cell_id or "this cell", e) for e in errors], report
        report.append("Checked against %s." % (cell_id or "the cell"))
    report += recipe_summary(concrete, facts)
    return errors, report


# =============================================================================
# RUNNER  -  executing the program in the step editor, step by step
# -----------------------------------------------------------------------------
# custom_start() opens the run, custom_update() runs on every reading (about
# 11 per second), custom_step_exec() sets the instrument up for a step.
# =============================================================================

def _selected_cell_id():
    """The cell ID chosen on the Experimentation tab, or "" when none."""
    try:
        t = str(exp_cell_combo.currentText()).strip()
    except NameError:
        return ""
    return "" if (not t or t.startswith("<")) else t


def _active_test_type():
    """Test type of the script applied on Experimentation ("" if none)."""
    try:
        return str(exp_loaded_script.get("test_type", "") or "")
    except NameError:
        return ""


def _current_protocol_name():
    try:
        if exp_loaded_script.get("name"):
            return exp_loaded_script["name"]
    except NameError:
        pass
    return "unsaved"






def custom_getparams():
    """Build custom_parameters from the GUI step list and output path. Returns True on success."""
    global custom_parameters, custom_directory, custom_base
    try:
        if len(ccycles) == 0:
            QtWidgets.QMessageBox.critical(mainwidget, "No Cycles",
                "Add at least one cycle before starting the custom program.")
            return False
        # Every cycle must have at least one step.
        for cidx, cyc in enumerate(ccycles):
            if len(cyc["steps"]) == 0:
                QtWidgets.QMessageBox.critical(mainwidget, "Empty Cycle",
                    "Cycle %d ('%s') has no steps. Add steps to it or remove the cycle."
                    % (cidx + 1, cyc["name"]))
                return False

        date_time_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        custom_base = "run"

        # Run directory:
        #   <root>/cells/<cell>/runs/<cell>_<type>_<timestamp>/   with a cell
        #   <root>/runs/no-cell_<type>_<timestamp>/                without one
        cell_id = _selected_cell_id()
        test_type = _active_test_type()
        if cell_id:
            seq_tag = ""
            if _seq_run_info:                 # a sequence's run: its position and script
                seq_tag = "seq%02d_%s_" % (_seq_run_info["index"],
                                           _sanitize_name(_seq_run_info["script"])[:24])
            run_name = "%s_%s%s%s" % (_sanitize_name(cell_id), seq_tag,
                                      (test_type + "_") if test_type else "",
                                      date_time_str)
            out_dir = os.path.join(cell_dir(cell_id, create=True), "runs", run_name)
        else:
            out_dir = os.path.join(_root_dir(), "runs", "no-cell_%s%s" % (
                (test_type + "_") if test_type else "", date_time_str))
        # Never reuse a run folder: a second run in the same second (or on
        # another day at the same time) would otherwise write into it.
        _base_dir, _k = out_dir, 2
        while os.path.exists(out_dir):
            out_dir = "%s_%d" % (_base_dir, _k)
            _k += 1
        os.makedirs(out_dir, exist_ok=True)
        os.makedirs(os.path.join(out_dir, CSV_DIRNAME), exist_ok=True)
        custom_directory = out_dir

        # Save the protocol that is about to run, so any past run can be
        # reloaded and repeated.
        try:
            save_protocol_file(os.path.join(out_dir, "protocol.json"),
                               script_payload(_current_protocol_name(), ccycles,
                                              postprocess=_postproc_collect_cfg(),
                                              cell_id=cell_id,
                                              cell_facts=load_cell_facts(cell_id)
                                              if cell_id else None,
                                              test_type=test_type,
                                              temperatures=_exp_temperatures(),
                                              log_interval_s=run_log_interval_s,
                                              live_soc=_live_soc_wanted()))
        except Exception as _pexc:
            log_message("Could not write protocol.json: %s" % _pexc)

        # Write the run metadata (cell ID, per-script temperatures, builder
        # parameters) alongside the CSVs. Failure here must never stop a test,
        # so it is reported but swallowed.
        try:
            _custom_write_run_metadata(out_dir)
        except Exception as _meta_exc:
            log_message("Could not write run metadata: %s" % _meta_exc)

        # Per-cycle filenames are built on demand in _custom_open_cycle_csv().
        # Keep these for diagnostic logging only.
        custom_parameters['outdir']     = custom_directory
        custom_parameters['numcycles']  = len(ccycles)
        custom_parameters['numsamples'] = 1
        custom_parameters['batchsize']  = 10
        return True
    except Exception as exc:
        QtWidgets.QMessageBox.critical(mainwidget, "Parameter Error", str(exc))
        return False


def _custom_cycle_csv_path(cycle_idx):
    """Construct the CSV path for cycle cycle_idx in the run directory."""
    cyc = ccycles[cycle_idx]
    fname_safe = _sanitize_for_filename(cyc["name"])
    # Fixed for the whole run (and restored on resume), so later cycles keep
    # the same file prefix even if the selected cell changes meanwhile.
    base = custom_run_base or _sanitize_name(_selected_cell_id()) or custom_base
    csv_dir = os.path.join(custom_directory, CSV_DIRNAME)
    if not os.path.isdir(csv_dir):
        csv_dir = custom_directory          # pre-library layout
    return os.path.join(
        csv_dir,
        "%s_cycle%02d_%s.csv" % (base, cycle_idx + 1, fname_safe))


def _custom_open_cycle_csv(cycle_idx):
    """Open the CSV file for the given cycle index, write the header, and
    return the open file handle. Caller is responsible for closing it."""
    path = _custom_cycle_csv_path(cycle_idx)
    f = open(path, 'w', 1, encoding='utf-8')
    f.write("Cycle_Index,Data_Points,Test_Time(s),Step_Index,Date_Time,"
            "Voltage(V),Current(mA),Charge_Capacity(Ah),"
            "Discharge_Capacity(Ah),Charge_Energy(Wh),Discharge_Energy(Wh),"
            "Avg_Power(W),Step_Mode,Step_Config,Current_Range(mA)\n")
    return f, path


def custom_validate_parameters(steps_list=None, cycle_label=""):
    """Validate all steps in a step list. Returns True if everything looks safe.

    Defaults: validates the currently-displayed cycle (csteps).
    When called from _validate_all_cycles(), steps_list and cycle_label are
    supplied so that error dialogs identify which cycle has the problem.

    The checks themselves live in step_problem() (RECIPES section), which the
    recipe checker also uses, so a recipe is held to exactly the rules a run
    start applies. The first problem is shown, as before."""
    if steps_list is None:
        steps_list = csteps
    prefix = (cycle_label + " ") if cycle_label else ""
    for idx, step in enumerate(steps_list):
        lbl = prefix + "Step %d" % (idx + 1)
        prob = step_problem(step)
        if prob:
            QtWidgets.QMessageBox.critical(mainwidget, lbl + " - " + prob[0], prob[1])
            return False
    return True


def _validate_all_cycles():
    """Validate every cycle's steps before a run. Returns True if all pass."""
    if len(ccycles) == 0:
        QtWidgets.QMessageBox.critical(mainwidget, "No Cycles",
            "Add at least one cycle before starting the custom program.")
        return False
    for cidx, cyc in enumerate(ccycles):
        if len(cyc["steps"]) == 0:
            QtWidgets.QMessageBox.critical(mainwidget, "Empty Cycle",
                "Cycle %d ('%s') has no steps. Add steps to it or remove the cycle."
                % (cidx + 1, cyc["name"]))
            return False
        if not custom_validate_parameters(cyc["steps"],
                                          "Cycle %d" % (cidx + 1)):
            return False
    return True


def custom_step_exec():
    """Apply hardware settings for the current step. Call when entering a new step."""
    global custom_currentstepstarttime, currentrange, dither_current, ramp_current
    global dyn_profile_current, dyn_profile_index, dyn_profile_loop
    global dyn_check_active, dyn_check_start, dyn_check_sum, dyn_check_n, dyn_check_total
    global wf_output_value, wf_index, wf_loop
    global chirp_v_set
    custom_currentstepstarttime = timeit.default_timer()
    step = ccycles[custom_currentcycle]["steps"][custom_currentstep]
    m    = step['mode']
    _ends_reset()

    if m in [0, 1]:                             # -- Potentiostatic modes
        set_control_mode(False)
        set_output(0, step['value'])

    elif m in [2, 3]:                            # -- Galvanostatic modes (rests are 0 mA)
        set_control_mode(True)
        target_curr = step['value']
        # Select current range based on whichever is larger: target or acclimate start
        range_curr = target_curr
        if step.get('acclimate', False):
            range_curr = max(abs(target_curr), abs(step.get('acclimate_start', 0)))
            ramp_current = step['acclimate_start']
        else:
            ramp_current = target_curr
        currentrange = current_range_from_current(range_curr)
        hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
        set_current_range()
        set_output(1, ramp_current)

    elif m == 5:                                 # -- Dynamic profile mode
        set_control_mode(True)
        dyn_profile_current = step['profile_data'][0]
        dyn_profile_index = 0
        dyn_profile_loop = 0
        dyn_check_active = False
        dyn_check_start = 0.0
        dyn_check_sum = 0.0
        dyn_check_n = 0
        dyn_check_total = 0.0
        _peak = max(abs(v) for v in step['profile_data'])
        currentrange = current_range_from_current(_peak)
        hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
        set_current_range()
        set_output(1, dyn_profile_current)

    elif m == 4:                                 # -- Auto-I V-Hold (bang-bang)
        set_control_mode(True)
        dither_current = 0.0                     # start at zero; servo loop takes over
        # Select the smallest range that covers the full current window -
        # using range 0 (200 mA) caused a 10x ADC scaling artifact on transition.
        _dith_peak = max(abs(step.get('imin', 0.0)), abs(step.get('imax', 0.0)))
        currentrange = current_range_from_current(_dith_peak)
        hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
        set_current_range()
        set_output(1, dither_current)

    elif m == 7:                                 # -- Waveform Profile (V or I)
        wf_index = 0
        wf_loop = 0
        _wf_data = step.get('profile_data', [0.0])
        wf_output_value = _wf_data[0]
        if step.get('control', 'I') == 'V':
            set_control_mode(False)               # potentiostatic
            currentrange = current_range_from_current(
                max(abs(step.get('imin', 0.0)), abs(step.get('imax', 0.0))))
            hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
            set_current_range()
            set_output(0, wf_output_value)
        else:
            set_control_mode(True)                # galvanostatic
            currentrange = current_range_from_current(max(abs(v) for v in _wf_data))
            hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
            set_current_range()
            set_output(1, wf_output_value)

    elif m == 6:                                 # -- Dither (potentiostatic chirp)
        set_control_mode(False)
        # sin(0)=0 so the chirp starts at V_center exactly.
        chirp_v_set = step['value']
        # Use the per-step current range (default 20 mA) to read the small response current.
        currentrange = step.get('curr_range', 1)
        hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
        set_current_range()
        set_output(0, chirp_v_set)

    elif m == MODE_OPEN_CIRCUIT:                 # -- Open circuit: as after Connect
        set_cell_status(False)
        set_control_mode(False)

    _custom_cell_for_step()
    _custom_refresh_live_display()
    time.sleep(0.2)


def _custom_cell_for_step():
    """Relay on for every step except open circuit (only switched on change)."""
    try:
        m = ccycles[custom_currentcycle]["steps"][custom_currentstep]["mode"]
    except Exception:
        return
    want = m != MODE_OPEN_CIRCUIT
    if want != cell_relay_on:
        set_cell_status(want)


def custom_start():
    """Initialize and launch the custom program."""
    global state, custom_starttime, custom_outputfile_raw, custom_currentstep
    global custom_currentstepstarttime, charge_capacity, discharge_capacity
    global charge_energy, discharge_energy, custom_prev_time, custom_prev_current
    global power_accum_Ws, power_accum_s
    global custom_prev_voltage, custom_data_points, custom_date_time
    global custom_lines, custom_step_index, output_interval, last_write_time
    global custom_currentcycle, custom_run_base

    if not check_state([States.Idle]):
        return
    custom_run_base = ""
    if not _end_step_attach():
        return
    if not custom_getparams():
        _end_step_detach()
        return
    custom_run_base = _sanitize_name(_selected_cell_id()) or custom_base
    # Validate every cycle's steps before opening any files.
    if not _validate_all_cycles():
        _end_step_detach()
        return
    # Cell safety limits: only those entered in the cell's record.
    global run_safety, run_safety_source, _safety_count
    _cid = _selected_cell_id()
    run_safety = cell_safety(load_cell_facts(_cid)) if _cid else {}
    run_safety_source = _cid
    _safety_count = {}
    _sp = safety_problems(ccycles, run_safety)
    if _sp:
        QtWidgets.QMessageBox.critical(mainwidget, "Safety limits",
            "This program goes beyond cell %s's safety limits (%s):\n\n%s\n\n"
            "Change the steps or the limits (Library > Cells)."
            % (_cid, safety_text(run_safety), "\n".join(_sp[:12])
               + ("\n..." if len(_sp) > 12 else "")))
        run_safety = {}
        _end_step_detach()
        return
    # Pre-flight check: each cycle's CSV path must be writable.
    for cidx in range(len(ccycles)):
        if not validate_file(_custom_cycle_csv_path(cidx)):
            _end_step_detach()
            return
    # One cell, one unit: another MYSTATLab window may be testing this cell.
    if _cid:
        ok_, holder = lock_acquire(cell_lock_path(_cid), CELL_LOCK_OTHER_HOST_STALE_S,
                                   unit=unit_info.get("name", ""), run=custom_directory)
        if not ok_:
            QtWidgets.QMessageBox.critical(mainwidget, "Cell in use",
                "Cell %s is being tested by another MYSTATLab window (%s, run %s, "
                "started %s)." % (_cid, holder.get("unit") or "an unnamed MYSTAT",
                                  os.path.basename(str(holder.get("run", ""))),
                                  holder.get("t", "?")))
            run_safety = {}
            _end_step_detach()
            return

    set_cell_status(False)

    # Open cycle 0's CSV and write its header.
    custom_currentcycle = 0
    custom_outputfile_raw, _path0 = _custom_open_cycle_csv(custom_currentcycle)

    custom_currentstep = 0
    # Auto-switch the displayed cycle to the running one so the user sees it.
    _select_cycle(custom_currentcycle)
    custom_step_exec()

    custom_starttime = timeit.default_timer()
    output_interval = script_log_interval({"log_interval_s": run_log_interval_s})
    last_write_time       = 0.0
    custom_data_points    = 0.0
    custom_date_time      = datetime.datetime.now()
    charge_capacity       = 0.0
    discharge_capacity    = 0.0
    charge_energy         = 0.0
    discharge_energy      = 0.0
    custom_prev_time      = None
    custom_prev_current   = None
    custom_prev_voltage   = None
    power_accum_Ws        = 0.0
    power_accum_s         = 0.0
    custom_lines               = 0
    _ends_reset()                         # counters start from the zeroed totals

    _custom_cell_for_step()
    log_message("Custom program started. %d cycle(s). Output dir: %s"
                % (len(ccycles), custom_directory))
    log_message("Cycle 1/%d ('%s') -> %s"
                % (len(ccycles), ccycles[0]["name"], _path0))
    state = States.Measuring_Custom
    run_begin(_path0)
    _live_soc_start(custom_directory, _selected_cell_id())
    if run_safety:
        log_message("Safety limits for %s: %s." % (run_safety_source, safety_text(run_safety)))
    else:
        log_message("No safety limits set%s: only the step limits and the MYSTAT's "
                    "limits apply." % (" for cell %s" % run_safety_source
                                       if run_safety_source else " (no cell selected)"))


_row_forced = False      # write a row at the next reading (first of a step)

# ---- live SOC estimate (optional) -------------------------------------------
# With "Estimate SOC live" ticked and a dynamic ESC model of the cell, a
# SocFilter follows every reading. Its estimate is shown in the live box and
# written to soc_estimate.csv in the run folder (one row per data row). It can
# never stop or change a run: any error turns it off for the rest of the run.
live_soc = None


def _live_soc_wanted():
    """The Live SOC tick box next to Start (filled from the script)."""
    try:
        return bool(livesoc_check.isChecked())
    except NameError:
        return False


def _live_soc_start(run_dir, cell_id):
    global live_soc
    live_soc = None
    try:
        if not _live_soc_wanted():
            return
    except NameError:
        return
    try:
        models = [m for _p, m in list_cell_models(cell_dir(cell_id)) if m.get("dyn")] \
            if cell_id else []
        if not models:
            log_message("Live SOC: no dynamic ESC model for this cell (fit one in the "
                        "Analysis tab); no estimate this run.")
            return
        m = models[0]
        temp = float((m.get("temperatures_C") or [25.0])[0])
        f = SocFilter(m, temp, soc0=soc_of_ocv(m, potential, temp), sigma_soc0=0.10)
        out = open(os.path.join(run_dir, "soc_estimate.csv"), "w", encoding="utf-8")
        out.write("Cycle_Index,Test_Time(s),Step_Index,SOC_estimate,SOC_3sigma,"
                  "Voltage_model(V)\n")
        live_soc = {"f": f, "t": None, "file": out, "v": potential, "model": m.get("name")}
        log_message("Live SOC: Kalman filter on model '%s', starting at %.1f %% (from the "
                    "voltage; the first minutes settle)." % (m.get("name"), 100 * f.soc))
    except Exception as exc:
        log_message("Live SOC off: %s" % exc)
        live_soc = None


def _live_soc_step(t_now):
    global live_soc
    if live_soc is None:
        return
    try:
        dt = 0.0 if live_soc["t"] is None else t_now - live_soc["t"]
        live_soc["t"] = t_now
        live_soc["v"] = live_soc["f"].step(dt, -current / 1000.0, potential)
    except Exception as exc:
        log_message("Live SOC off: %s" % exc)
        _live_soc_stop()


def _live_soc_row(elapsed_time):
    if live_soc is None:
        return
    try:
        f = live_soc["f"]
        live_soc["file"].write("%d,%e,%d,%.5f,%.5f,%.5f\n" % (
            custom_currentcycle + 1, elapsed_time, custom_currentstep + 1,
            f.soc, f.bound, live_soc["v"]))
        custom_live_soc_label.setText("SOC (filter): %.1f %% +/- %.1f %%"
                                      % (100 * f.soc, 100 * f.bound))
    except Exception:
        pass


def _live_soc_stop():
    global live_soc
    if live_soc is not None:
        try:
            live_soc["file"].close()
        except Exception:
            pass
    live_soc = None


def _custom_write_row(elapsed_time):
    """Write one CSV row with the present reading and feed the live graph."""
    global power_accum_Ws, power_accum_s, custom_data_points, custom_lines
    # Mean power since the last row (signed: + = charge, like the current).
    power_avg_W = (power_accum_Ws / power_accum_s) if power_accum_s > 0 else 0.0
    power_accum_Ws = 0.0
    power_accum_s = 0.0
    custom_data_points += 1
    _cur_step = ccycles[custom_currentcycle]["steps"][custom_currentstep]
    _step_mode_str = CUSTOM_MODE_NAMES[_cur_step['mode']].replace('"', "'")
    _step_cfg_str = _custom_step_summary(_cur_step).replace('"', "'")
    custom_outputfile_raw.write(
        '%d,%d,%e,%d,%s,%e,%e,%e,%e,%e,%e,%e,"%s","%s",%g\n' % (
            custom_currentcycle + 1,
            custom_data_points, elapsed_time,
            custom_currentstep + 1, custom_date_time,
            potential, current,
            charge_capacity, discharge_capacity,
            charge_energy, discharge_energy, power_avg_W,
            _step_mode_str, _step_cfg_str,
            RANGE_FULL_SCALE_MA[currentrange] if 0 <= currentrange < 4 else -1))
    # The live graph takes the values just written, so graph and file agree.
    custom_plot_append(time_s=elapsed_time, voltage_V=potential,
                       current_mA=current, charge_Ah=charge_capacity,
                       discharge_Ah=discharge_capacity,
                       energy_chg_Wh=charge_energy,
                       energy_dis_Wh=discharge_energy,
                       power_W=power_avg_W)
    _custom_update_plot()
    _live_soc_row(elapsed_time)
    custom_lines += 1


def custom_update():
    """Called periodically while the custom program is running."""
    global state, custom_currentstep, custom_currentstepstarttime, custom_lines
    global custom_outputfile_raw, custom_directory, custom_base
    global last_write_time, output_interval
    global charge_capacity, discharge_capacity, charge_energy, discharge_energy
    global custom_prev_time, custom_prev_current, custom_prev_voltage
    global power_accum_Ws, power_accum_s
    global custom_data_points, custom_date_time, custom_step_index, dither_current
    global ramp_current, chirp_v_set
    global dyn_profile_current, dyn_profile_index, dyn_profile_loop
    global dyn_check_active, dyn_check_start, dyn_check_sum, dyn_check_n, dyn_check_total
    global wf_output_value, wf_index, wf_loop
    global custom_currentcycle, custom_starttime, custom_skip_request
    global _row_forced

    # Pull a stable reference to the running cycle's steps (used throughout).
    running_steps = ccycles[custom_currentcycle]["steps"]

    elapsed_time = timeit.default_timer() - custom_starttime
    read_potential_current()
    if safety_tick():
        return
    _live_soc_step(timeit.default_timer())

    # -- E-stop preempt ---------------------------------------------------------
    # The global emergency_shutdown() at the end of periodic_update halts the
    # whole run when |current| > 220 mA. To honor the user's spec ("on E-stop,
    # advance to the next step"), we preempt at 215 mA - slightly below the
    # hardware threshold - and force a step advance. Note: if the cell cannot
    # respond in time and current still exceeds 220 mA when emergency_shutdown
    # runs *this same tick*, the run will still halt (we cannot prevent that
    # without modifying the global E-stop, which is outside the custom module).
    estop_advance = False
    if abs(current) > 215.0:
        estop_advance = True
        log_message("Custom: over-current %.1f mA on cycle %d step %d - advancing step."
                    % (current, custom_currentcycle + 1, custom_currentstep + 1))

    # -- Capacity / energy / power integration (trapezoidal) -------------------
    if (custom_prev_time is not None and custom_prev_current is not None
            and custom_prev_voltage is not None):
        dt    = elapsed_time - custom_prev_time
        I_avg = (current   + custom_prev_current) / 2.0     # mA
        dQ_Ah = I_avg * dt / 3_600_000.0                    # mA.s -> Ah

        # Power/energy are integrated from the PRODUCT signal p = v*i, formed
        # at each sample before averaging. Averaging v and i separately and
        # multiplying is not equivalent: mean(v*i) = mean(v)*mean(i) + cov(v,i),
        # and under a dynamic profile that covariance term is significant.
        p_now  = potential           * (current             / 1000.0)   # W
        p_prev = custom_prev_voltage * (custom_prev_current / 1000.0)   # W
        dE_Ws  = (p_now + p_prev) / 2.0 * dt                # trapezoid on p, J
        dE_Wh  = dE_Ws / 3600.0

        if I_avg > 0:
            charge_capacity    += dQ_Ah
            charge_energy      += abs(dE_Wh)
        elif I_avg < 0:
            discharge_capacity += abs(dQ_Ah)
            discharge_energy   += abs(dE_Wh)

        power_accum_Ws += dE_Ws
        power_accum_s  += dt

    custom_prev_time    = elapsed_time
    custom_prev_current = current
    custom_prev_voltage = potential
    custom_date_time    = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # -- Refresh live status display every cycle --------------------------------
    _custom_refresh_live_display()

    # -- Data rows: every output_interval, and at both ends of every step -----
    due = elapsed_time - last_write_time >= output_interval
    wrote = False
    if due or _row_forced:
        _custom_write_row(elapsed_time)
        wrote = True
        _row_forced = False
        if due:
            # Advance the write grid by exactly one nominal interval so the
            # sample period does not drift upward (resetting to elapsed_time
            # made every gap >= output_interval, biasing the mean above nominal).
            last_write_time += output_interval
            if elapsed_time - last_write_time >= output_interval:
                last_write_time = elapsed_time      # resync after a long stall

    # -- Step transition logic --------------------------------------------------
    elapsed_step = timeit.default_timer() - custom_currentstepstarttime
    step         = running_steps[custom_currentstep]
    m            = step['mode']
    advance      = estop_advance  # E-stop preempt overrides per-mode logic
    # Why the step ended, for the run record (refined per mode below).
    why = {0: "time", 1: "current limit", 2: "time", 3: "voltage limit",
           4: "time", 5: "voltage limit", 6: "time", 7: "limit",
           MODE_OPEN_CIRCUIT: "time"}.get(m, "end")
    if estop_advance:
        why = "over-current"
    elif custom_skip_request:
        advance, why = True, "skipped by user"
    custom_skip_request = False

    if m == 0 or m == MODE_OPEN_CIRCUIT:     # PS-Timed / open circuit (timed)
        advance = advance or (elapsed_step >= step['duration'])

    elif m == 1:   # PS-UntilI  (stop when current leaves [imin, imax])
        advance = advance or (current < step['imin']) or (current > step['imax'])

    elif m == 2:   # GS-Timed
        if step.get('acclimate', False):
            target_i = step['value']
            start_i  = step['acclimate_start']
            rate     = step['acclimate_rate']
            if start_i < target_i:
                ramp_current = min(target_i, start_i + rate * elapsed_step)
            else:
                ramp_current = max(target_i, start_i - rate * elapsed_step)
            set_output(1, ramp_current)
        advance = advance or (elapsed_step >= step['duration'])

    elif m == 3:   # GS-UntilV  (stop when voltage leaves [vmin, vmax])
        if step.get('acclimate', False):
            target_i = step['value']
            start_i  = step['acclimate_start']
            rate     = step['acclimate_rate']
            if start_i < target_i:
                ramp_current = min(target_i, start_i + rate * elapsed_step)
            else:
                ramp_current = max(target_i, start_i - rate * elapsed_step)
            set_output(1, ramp_current)
        advance = advance or (potential < step['vmin']) or (potential > step['vmax'])

    elif m == 5:   # Dynamic profile - play back current waveform
        profile  = step['profile_data']
        interval = step.get('profile_interval', 1.0)
        npts     = len(profile)
        total_profile_time = npts * interval
        chk_on   = bool(step.get('check_enable', False))
        chk_dur  = float(step.get('check_duration', 0.0))

        if dyn_check_active:
            # -- 0 mA hold at the end of a loop --------------------------------
            set_output(1, 0.0)
            dyn_check_sum += potential
            dyn_check_n   += 1
            if (elapsed_step - dyn_check_start) >= chk_dur:
                mean_v = (dyn_check_sum / dyn_check_n) if dyn_check_n > 0 else potential
                log_message("Custom: 0 mA check after loop %d - mean V = %.4f V (Vmin = %.4f V)"
                            % (dyn_profile_loop + 1, mean_v, step['vmin']))
                if mean_v < step['vmin']:
                    advance = True                      # rested voltage below Vmin -> done
                    if why != "over-current" and why != "skipped by user":
                        why = "rested voltage below vmin"
                else:
                    # resume playback; exclude the check time from the profile clock
                    dyn_check_total += (elapsed_step - dyn_check_start)
                    dyn_check_active = False
                    dyn_check_sum = 0.0
                    dyn_check_n   = 0
                    dyn_profile_current = profile[dyn_profile_index]
                    set_output(1, dyn_profile_current)
                    run_checkpoint()
        else:
            # -- Normal profile playback ---------------------------------------
            effective = elapsed_step - dyn_check_total
            pos_in_profile = effective % total_profile_time
            new_index = min(int(pos_in_profile / interval), npts - 1)
            new_loop  = int(effective / total_profile_time)

            if chk_on and chk_dur > 0.0 and new_loop != dyn_profile_loop:
                # Loop boundary reached - begin the 0 mA check hold
                dyn_profile_loop = new_loop
                dyn_check_active = True
                dyn_check_start  = elapsed_step
                dyn_check_sum    = 0.0
                dyn_check_n      = 0
                set_output(1, 0.0)
                run_checkpoint()
            else:
                if new_index != dyn_profile_index or new_loop != dyn_profile_loop:
                    dyn_profile_index = new_index
                    dyn_profile_loop  = new_loop
                    dyn_profile_current = profile[dyn_profile_index]
                    set_output(1, dyn_profile_current)

            # Termination on voltage.
            # With the 0 mA check enabled the rested-voltage test is the sole
            # end-of-test criterion, so the instantaneous Vmin test is dropped -
            # transient dips under load would otherwise stop the run early.
            # Vmax is always kept as over-voltage protection.
            if chk_on:
                advance = advance or (potential > step['vmax'])
            else:
                advance = advance or (potential < step['vmin']) or (potential > step['vmax'])

            # Termination: max loops
            max_loops = step.get('max_loops', 0)
            if max_loops > 0 and new_loop >= max_loops:
                if not advance:
                    why = "loops done"
                advance = True

    elif m == 4:   # Auto-I V-Hold - bang-bang current to drive V to target
        target_v   = step['value']
        tol        = step.get('dither_tol', 0.005)
        step_size  = step.get('dither_step', 0.01)
        i_min      = step.get('imin', -200.0)
        i_max      = step.get('imax',  200.0)

        if potential > target_v + tol:
            dither_current = max(i_min, dither_current - step_size)
            set_output(1, dither_current)
        elif potential < target_v - tol:
            dither_current = min(i_max, dither_current + step_size)
            set_output(1, dither_current)

        dur = step.get('duration', 0)
        if dur > 0:
            advance = advance or (elapsed_step >= dur)

    elif m == 7:   # Waveform Profile - play back a V or I waveform from file
        wave     = step['profile_data']
        interval = step.get('profile_interval', 1.0)
        npts     = len(wave)
        total    = npts * interval
        ctrl     = step.get('control', 'I')

        new_index = min(int((elapsed_step % total) / interval), npts - 1)
        new_loop  = int(elapsed_step / total)
        if new_index != wf_index or new_loop != wf_loop:
            wf_index = new_index
            wf_loop  = new_loop
            wf_output_value = wave[wf_index]
            if ctrl == 'V':
                set_output(0, wf_output_value)
            else:
                set_output(1, wf_output_value)

        if ctrl == 'V':
            # Potentiostatic: current is measured, not commanded, so the
            # current bounds are the only thing limiting it.
            auto_current_range()
            advance = advance or (current < step['imin']) or (current > step['imax'])
        else:
            advance = advance or (potential < step['vmin']) or (potential > step['vmax'])

        max_loops = step.get('max_loops', 0)
        if max_loops > 0 and new_loop >= max_loops:
            if not advance:
                why = "loops done"
            advance = True

    elif m == 6:   # Dither - potentiostatic chirp V(t) = Vc + amp*sin(t^p/(pi*K))
        t   = elapsed_step
        amp = step.get('amplitude', 0.01)
        K   = step.get('chirp_K', 4440.0)
        p   = step.get('chirp_exp', 1.9)
        chirp_v_set = step['value'] + amp * np.sin(t**p / (np.pi * K))
        set_output(0, chirp_v_set)
        advance = advance or (elapsed_step >= step.get('duration', 0))

    # -- Extra end conditions (whichever comes first) --------------------------
    end_then = "next"
    if step.get("ends"):
        _hit = _ends_check(step, elapsed_step)
        if _hit is not None and not advance:
            advance, why, end_then = True, _hit[0], _hit[1]

    # -- Advance to next step, next cycle, or finish ---------------------------
    if advance:
        # the step's last reading is always in the file, and the next step's
        # first reading will be too
        if not wrote:
            _custom_write_row(elapsed_time)
        _row_forced = True
        run_event("step end", cycle=custom_currentcycle + 1,
                  step=custom_currentstep + 1, reason=why,
                  then=end_then,
                  duration_s=round(elapsed_step, 1),
                  V=round(potential, 4), I_mA=round(current, 4))
        last_step = custom_currentstep + 1 >= len(running_steps)
        last_cycle = custom_currentcycle + 1 >= len(ccycles)
        if end_then == "end_cycle" and not last_step:
            _pos = _end_step_position()
            run_event("rest of cycle skipped", cycle=custom_currentcycle + 1,
                      after_step=custom_currentstep + 1)
            if (last_cycle and _pos is not None and _pos[0] == custom_currentcycle
                    and custom_stop_request is None):
                # the run's ending step still runs
                custom_currentstep = _pos[1]
                custom_step_exec()
                run_checkpoint()
                return
            last_step = True
        if last_step and last_cycle:
            # all cycles complete (or the ending step after a user stop)
            custom_stop(interrupted=bool(custom_stopped_early),
                        how=custom_stopped_early or "now")
        elif custom_stop_request == "step" or (custom_stop_request == "cycle" and last_step):
            _custom_end_or_stop("after this %s" % custom_stop_request)
        elif not last_step:
            custom_currentstep += 1
            custom_step_exec()                      # next step in this cycle
            run_checkpoint()
        else:
            _custom_advance_cycle()                 # next cycle
            run_checkpoint()
    elif timeit.default_timer() - run_last_checkpoint >= RUN_CHECKPOINT_EVERY_S:
        run_checkpoint()


def _custom_advance_cycle(to_cycle=None, to_step=0):
    """Close the current cycle's CSV, turn the cell off briefly, open the next
    cycle's CSV, reset per-cycle state (timers, capacity, energy, data points),
    turn the cell back on, and start step 0 of the new cycle.

    Per-cycle reset semantics agreed with the user: Test_Time, Data_Points,
    Charge/Discharge_Capacity, Charge/Discharge_Energy, and the prev_*
    integrator state all reset to zero at each cycle boundary."""
    global custom_outputfile_raw, custom_currentcycle, custom_currentstep
    global custom_starttime, last_write_time, custom_data_points
    global charge_capacity, discharge_capacity, charge_energy, discharge_energy
    global custom_prev_time, custom_prev_current, custom_prev_voltage
    global power_accum_Ws, power_accum_s
    global custom_lines

    # Close out the just-finished cycle's CSV.
    try:
        custom_outputfile_raw.close()
    except Exception:
        pass

    # Brief safety gap with cell off between cycles (per user spec).
    set_cell_status(False)
    time.sleep(0.2)

    # Advance the cycle index (or jump to to_cycle) and open its CSV.
    custom_currentcycle = custom_currentcycle + 1 if to_cycle is None else to_cycle
    custom_outputfile_raw, _path = _custom_open_cycle_csv(custom_currentcycle)
    log_message("Cycle %d/%d ('%s') -> %s"
                % (custom_currentcycle + 1, len(ccycles),
                   ccycles[custom_currentcycle]["name"], _path))

    # Reset per-cycle state.
    custom_currentstep    = to_step
    custom_starttime      = timeit.default_timer()
    last_write_time       = 0.0
    custom_data_points    = 0.0
    charge_capacity       = 0.0
    discharge_capacity    = 0.0
    charge_energy         = 0.0
    discharge_energy      = 0.0
    custom_prev_time      = None
    custom_prev_current   = None
    custom_prev_voltage   = None
    power_accum_Ws        = 0.0
    power_accum_s         = 0.0
    custom_lines          = 0

    # Auto-switch the displayed cycle to the running one so the table follows.
    _select_cycle(custom_currentcycle)

    # Execute the step; it switches the cell back on unless it is open circuit.
    custom_step_exec()




# =============================================================================
# ESC MODEL (Plett) - parameterisation and forward simulation
# -----------------------------------------------------------------------------
# Derived from esctoolbox-python (github.com/batterysim/esctoolbox-python, MIT
# License, Copyright (c) 2017 batterysim), the Python version of Dr. Gregory
# Plett's MATLAB ESC toolbox. Its OCV and dynamic pipelines lived in separate
# folders, both with a funcs.py and models.py; here they are namespaced:
#
#   _EscOcv*   OCV pipeline  - eta, Q, OCV0/OCVrel, SOC0/SOCrel
#   _EscDyn*   dynamic pipeline - R0, RC pairs, hysteresis
#
# Drivers: esc_run_ocv(), esc_run_dynamic(), esc_simulate(). Changed from the
# reference: a least-squares dynamic fit (the subspace method is kept as an
# option), the fixes listed in CHANGELOG.md, one-temperature handling, and the
# forward simulation, validation and SOC filter built on the fitted model.
# The recovery of known parameters is tested on simulated data
# (tests/test_analysis.py).
# =============================================================================

class _EscOcvScript:
    """
    Script or experiment performed on the battery cell.
    """

    def __init__(self, csvdata):
        """
        Initialize the script measurements.
        """
        columns = ['Discharge_Capacity(Ah)', 'Charge_Capacity(Ah)', 'Step_Index', 'Voltage(V)']
        if isinstance(csvdata, pandas.DataFrame):
            df = csvdata
        else:
            df = pandas.read_csv(csvdata, usecols=columns, encoding='latin-1')
        self.disAh = df['Discharge_Capacity(Ah)'].values
        self.chgAh = df['Charge_Capacity(Ah)'].values
        self.step = df['Step_Index'].values
        self.voltage = df['Voltage(V)'].values


class _EscOcvData:
    """
    Object to store battery measurements from script or experiment for a
    certain temperature.
    """

    def __init__(self, csvfiles):
        """
        Initialize with list of CSV data files.
        """
        self.s1 = _EscOcvScript(csvfiles[0])
        self.s2 = _EscOcvScript(csvfiles[1])
        self.s3 = _EscOcvScript(csvfiles[2])
        self.s4 = _EscOcvScript(csvfiles[3])


class _EscFileData:
    """
    Calculated data from file.
    """

    def __init__(self, disV, disZ, chgV, chgZ, rawocv, temp):
        self.disV = disV
        self.disZ = disZ
        self.chgV = chgV
        self.chgZ = chgZ
        self.rawocv = rawocv
        self.temp = temp


class _EscModelOcv:
    """
    Model representing OCV results.
    """

    def __init__(self, OCV0, OCVrel, SOC, OCV, SOC0, SOCrel, OCVeta, OCVQ):
        # Coerce to arrays: the model is often rebuilt from a JSON dict, whose
        # values are plain lists, and the interpolation in OCVfromSOCtemp
        # indexes these with integer arrays.
        self.OCV0 = np.asarray(OCV0)
        self.OCVrel = np.asarray(OCVrel)
        self.SOC = np.asarray(SOC)
        self.OCV = np.asarray(OCV)
        self.SOC0 = np.asarray(SOC0)
        self.SOCrel = np.asarray(SOCrel)
        self.OCVeta = np.asarray(OCVeta)
        self.OCVQ = np.asarray(OCVQ)




# --- dynamic pipeline classes ---
class _EscDynData:
    """
    Data from battery script tests. Requires the _EscDynScript class which reads the
    csv file and assigns the data to class attributes.
    """

    def __init__(self, temp, csvfiles):
        """
        Initialize from script data.
        """
        self.temp = temp
        self.s1 = _EscDynScript(csvfiles[0])
        self.s2 = _EscDynScript(csvfiles[1])
        self.s3 = _EscDynScript(csvfiles[2])


class _EscDynScript:
    """
    Object to represent script data.
    """

    def __init__(self, csvfile):
        """
        Initialize with data from csv file.

        Adapted for Neware/MYSTAT CSV exports:
          - latin-1 encoding (files contain non-UTF-8 bytes)
          - column names differ from the original A123 space-delimited format
          - current logged in mA  -> converted to A
          - current sign: +ve = charge in this rig, but Plett's code assumes
            +ve = discharge, so the sign is FLIPPED here
          - sample period ~0.95 s -> resampled onto a uniform 1 s grid, because
            processDynamic assumes dt = 1 s (tk = arange(len(vk)))
        """
        if isinstance(csvfile, pandas.DataFrame):
            df = csvfile
        else:
            df = pandas.read_csv(csvfile, encoding='latin-1')

        time    = df['Test_Time(s)'].values.astype(float)
        step    = df['Step_Index'].values
        current = -df['Current(mA)'].values.astype(float) / 1000.0   # mA->A, flip sign
        voltage = df['Voltage(V)'].values.astype(float)
        chgAh   = df['Charge_Capacity(Ah)'].values.astype(float)
        disAh   = df['Discharge_Capacity(Ah)'].values.astype(float)

        # Resample onto a uniform 1 s grid (Plett's discretization assumes dt=1s).
        tu = np.arange(time[0], time[-1], 1.0)
        current = np.interp(tu, time, current)
        voltage = np.interp(tu, time, voltage)
        chgAh   = np.interp(tu, time, chgAh)
        disAh   = np.interp(tu, time, disAh)
        step    = np.interp(tu, time, step.astype(float)).round().astype(int)
        time    = tu

        self.time = time
        self.step = step
        self.current = current
        self.voltage = voltage
        self.chgAh = chgAh
        self.disAh = disAh



class _EscModelDyn:
    """
    Model representing results from the dynamic calculations.
    """
    # pylint: disable=too-many-instance-attributes

    def __init__(self):
        self.temps = None
        self.etaParam = None
        self.QParam = None
        self.GParam = None
        self.M0Param = None
        self.MParam = None
        self.R0Param = None
        self.RCParam = None
        self.RParam = None
        self.SOC = None
        self.OCV0 = None
        self.OCVrel = None




# --- dynamic pipeline maths ---
def OCVfromSOCtemp(soc, temp, model):
    """ OCV function """
    SOC = model.SOC          # force to be column vector
    OCV0 = model.OCV0        # force to be column vector
    OCVrel = model.OCVrel    # force to be column vector

    # if soc is scalar then make it a vector
    soccol = np.asarray(soc)
    if soccol.ndim == 0:
        soccol = soccol[None]

    tempcol = temp * np.ones(np.size(soccol))

    diffSOC = SOC[1] - SOC[0]           # spacing between SOC points - assume uniform
    ocv = np.zeros(np.size(soccol))     # initialize output to zero
    I1, = np.where(soccol <= SOC[0])    # indices of socs below model-stored data
    I2, = np.where(soccol >= SOC[-1])   # and of socs above model-stored data
    I3, = np.where((soccol > SOC[0]) & (soccol < SOC[-1]))   # the rest of them
    I6 = np.isnan(soccol)               # if input is "not a number" for any locations

    # for voltages less than lowest stored soc datapoint, extrapolate off
    # low end of table
    # (.size, not .any(): an index array holding only 0 is "false" - with
    # .any() an SOC at index 0 of the input got no value, i.e. 0 V)
    if I1.size:
        dv = (OCV0[1] + tempcol*OCVrel[1]) - (OCV0[0] + tempcol*OCVrel[0])
        ocv[I1] = (soccol[I1] - SOC[0])*dv[I1]/diffSOC + OCV0[0] + tempcol[I1]*OCVrel[0]

    # for voltages greater than highest stored soc datapoint, extrapolate off
    # high end of table
    if I2.size:
        dv = (OCV0[-1] + tempcol*OCVrel[-1]) - (OCV0[-2] + tempcol*OCVrel[-2])
        ocv[I2] = (soccol[I2] - SOC[-1])*dv[I2]/diffSOC + OCV0[-1] + tempcol[I2]*OCVrel[-1]

    # for normal soc range, manually interpolate (10x faster than "interp1")
    I4 = (soccol[I3] - SOC[0])/diffSOC  # using linear interpolation
    I5 = np.floor(I4)
    I5 = I5.astype(int)
    I45 = I4 - I5
    omI45 = 1 - I45
    ocv[I3] = OCV0[I5]*omI45 + OCV0[I5+1]*I45
    ocv[I3] = ocv[I3] + tempcol[I3]*(OCVrel[I5]*omI45 + OCVrel[I5+1]*I45)
    ocv[I6] = 0     # replace NaN SOCs with zero voltage
    return ocv


def SISOsubid(y, u, n):
    """
    Identify state-space "A" matrix from input-output data.
    y: vector of measured outputs
    u: vector of measured inputs
    n: number of poles in solution
    A: discrete-time state-space state-transition matrix.

    Theory from "Subspace Identification for Linear Systems Theory - Implementation
    - Applications" Peter Van Overschee / Bart De Moor (VODM) Kluwer Academic
      Publishers, 1996. Combined algorithm: Figure 4.8 page 131 (robust). Robust
      implementation: Figure 6.1 page 169.

    Code adapted from "subid.m" in "Subspace Identification for Linear Systems"
    toolbox on MATLAB CENTRAL file exchange, originally by Peter Van Overschee,
    Dec. 1995
    """
    
    ny = len(y)
    i = 2*n
    twoi = 4*n

    # Determine the number of columns in the Hankel matrices
    j = ny - twoi + 1

    # Make Hankel matrices Y and U
    Y = np.zeros((twoi, j))
    U = np.zeros((twoi, j))

    for k in range(2*i):
        Y[k] = y[k:k+j]
        U[k] = u[k:k+j]

    # Compute the R factor
    UY = np.concatenate((U, Y))     # combine U and Y into one array
    _, r = np.linalg.qr(UY.T)       # QR decomposition
    R = r.T                         # transpose of upper triangle

    # STEP 1: Calculate oblique and orthogonal projections
    # ------------------------------------------------------------------

    Rf = R[-i:]                                 # future outputs
    Rp = np.concatenate((R[:i], R[2*i:3*i]))    # past inputs and outputs
    Ru = R[i:twoi, :twoi]                       # future inputs

    RfRu = np.linalg.lstsq(Ru.T, Rf[:, :twoi].T, rcond=None)[0].T
    RfRuRu = RfRu.dot(Ru)
    tm1 = Rf[:, :twoi] - RfRuRu
    tm2 = Rf[:, twoi:4*i]
    Rfp = np.concatenate((tm1, tm2), axis=1)    # perpendicular future outputs

    RpRu = np.linalg.lstsq(Ru.T, Rp[:, :twoi].T, rcond=None)[0].T
    RpRuRu = RpRu.dot(Ru)
    tm3 = Rp[:, :twoi] - RpRuRu
    tm4 = Rp[:, twoi:4*i]
    Rpp = np.concatenate((tm3, tm4), axis=1)    # perpendicular past inputs and outputs

    # The oblique projection is computed as (6.1) in VODM, page 166.
    # obl/Ufp = Yf/Ufp * pinv(Wp/Ufp) * (Wp/Ufp)
    # The extra projection on Ufp (Uf perpendicular) tends to give
    # better numerical conditioning (see algo on VODM page 131)

    # Funny rank check (SVD takes too long)
    # This check is needed to avoid rank deficiency warnings

    nmRpp = np.linalg.norm(Rpp[:, 3*i-3:-i], ord='fro')
    if nmRpp < 1e-10:
        # oblique projection as (Rfp*pinv(Rpp')') * Rp
        Ob = Rfp.dot(np.linalg.pinv(Rpp.T).T).dot(Rp)
    else:
        # oblique projection as (Rfp/Rpp) * Rp
        Ob = (np.linalg.lstsq(Rpp.T, Rfp.T, rcond=None)[0].T).dot(Rp)

    # STEP 2: Compute weighted oblique projection and its SVD
    #         Extra projection of Ob on Uf perpendicular
    # ------------------------------------------------------------------

    ObRu = np.linalg.lstsq(Ru.T, Ob[:, :twoi].T, rcond=None)[0].T
    ObRuRu = ObRu.dot(Ru)
    tm5 = Ob[:, :twoi] - ObRuRu
    tm6 = Ob[:, twoi:4*i]
    WOW = np.concatenate((tm5, tm6), axis=1)

    U, S, _ = np.linalg.svd(WOW, full_matrices=False)
    ss = S       # In np.linalg.svd S is already the diagonal, generally ss = diag(S)

    # STEP 3: Partitioning U into U1 and U2 (the latter is not used)
    # ------------------------------------------------------------------

    U1 = U[:, :n]       # determine U1

    # STEP 4: Determine gam = Gamma(i) and gamm = Gamma(i-1)
    # ------------------------------------------------------------------

    gam = U1 @ np.diag(np.sqrt(ss[:n]))
    gamm = gam[0:(i-1),:]
    gam_inv = np.linalg.pinv(gam)               # pseudo inverse of gam
    gamm_inv = np.linalg.pinv(gamm)             # pseudo inverse of gamm

    # STEP 5: Determine A matrix (also C, which is not used)
    # ------------------------------------------------------------------

    tm7 = np.concatenate((gam_inv @ R[3*i:4*i, 0:3*i], np.zeros((n,1))), axis=1)
    tm8 = R[i:twoi, 0:3*i+1]
    Rhs = np.vstack((tm7, tm8))
    tm9 = gamm_inv @ R[3*i+1:4*i, 0:3*i+1]
    tm10 = R[3*i:3*i+1, 0:3*i+1]
    Lhs = np.vstack((tm9, tm10))
    sol = np.linalg.lstsq(Rhs.T, Lhs.T, rcond=None)[0].T    # solve least squares for [A; C]
    A = sol[0:n, 0:n]                           # extract A

    return A


def minfn(data, model, theTemp, doHyst):
    """
    Using an assumed value for gamma (already stored in the model), find optimum
    values for remaining cell parameters, and compute the RMS error between true
    and predicted cell voltage
    """

    alltemps = [d.temp for d in data]
    ind, = np.where(np.array(alltemps) == theTemp)[0]

    G = abs(model.GParam[ind])

    Q = abs(model.QParam[ind])
    eta = abs(model.etaParam[ind])
    RC = abs(model.RCParam[ind])
    numpoles = len(RC)

    ik = data[ind].s1.current.copy()
    vk = data[ind].s1.voltage.copy()
    tk = np.arange(len(vk))
    etaik = ik.copy()
    etaik[ik < 0] = etaik[ik < 0] * eta

    hh = 0*ik
    sik = 0*ik
    fac = np.exp(-abs(G * etaik/(3600*Q)))

    for k in range(1, len(ik)):
        hh[k] = (fac[k-1]*hh[k-1]) - ((1-fac[k-1])*np.sign(ik[k-1]))
        sik[k] = np.sign(ik[k])
        if abs(ik[k]) < Q/100:
            sik[k] = sik[k-1]

    # First modeling step: Compute error with model = OCV only
    vest1 = data[ind].OCV
    verr = vk - vest1

    # Second modeling step: Compute time constants in "A" matrix
    y = -np.diff(verr)
    u = np.diff(etaik)
    A = SISOsubid(y, u, numpoles)

    # Modify results to ensure real, preferably distinct, between 0 and 1

    eigA = np.linalg.eigvals(A)
    # The perturbation that makes complex eigenvalues distinct is seeded, so the
    # same data always gives the same parameters (the unseeded original made
    # repeated fits of one data set disagree).
    eigAr = eigA + 0.001 * np.random.default_rng(0).normal(size=eigA.shape)
    eigA[eigA != np.conj(eigA)] = abs(eigAr[eigA != np.conj(eigA)]) # Make sure real
    eigA = np.real(eigA)                                            # Make sure real
    eigA[eigA<0] = abs(eigA[eigA<0])    # Make sure in range 
    eigA[eigA>1] = 1 / eigA[eigA>1]
    RCfact = np.sort(eigA)
    RCfact = RCfact[-numpoles:]
    RC = -1 / np.log(RCfact)

    # Difference from Plett's MATLAB toolbox: it raises the model order until
    # enough real eigenvalues in (0, 1) appear; here complex or out-of-range
    # eigenvalues are folded into (0, 1) instead, which always returns
    # `numpoles` time constants.

    # Simulate the R-C filters to find R-C currents
    stsp = dlti(np.diag(RCfact), np.vstack(1-RCfact), np.eye(numpoles), np.zeros((numpoles, 1))) 
    [tout, vrcRaw, xout] = dlsim(stsp, etaik)

    # Third modeling step: Hysteresis parameters
    if doHyst:
        H = np.column_stack((hh, sik, -etaik, -vrcRaw))
        W = nnls(H, verr)
        M = W[0][0]
        M0 = W[0][1]
        R0 = W[0][2]
        Rfact = W[0][3:].T
    else:
        H = np.column_stack((-etaik, -vrcRaw))
        W = np.linalg.lstsq(H,verr, rcond=None)[0]
        M = 0
        M0 = 0
        R0 = W[0]
        Rfact = W[1:].T

    idx, = np.where(np.array(model.temps) == data[ind].temp)[0]
    model.R0Param[idx] = R0
    model.M0Param[idx] = M0
    model.MParam[idx] = M
    model.RCParam[idx] = RC.T
    model.RParam[idx] = Rfact.T

    vest2 = vest1 + M*hh + M0*sik - R0*etaik - vrcRaw @ Rfact.T
    verr = vk - vest2

    # The reference implementation drew diagnostic figures here. They are
    # removed: minfn runs inside the gamma optimisation loop, so this created
    # a new pair of figures on every trial (never shown - plt.show() was
    # commented out), which leaks figure objects inside a GUI process.

    # Compute RMS error only on data roughly in 5% to 95% SOC
    v1 = OCVfromSOCtemp(0.95, data[ind].temp, model)[0]
    v2 = OCVfromSOCtemp(0.05, data[ind].temp, model)[0]
    N1 = np.where(vk < v1)[0][0]
    N2 = np.where(vk < v2)[0][0]

    rmserr = np.sqrt(np.mean(verr[N1:N2]**2))
    cost = np.sum(rmserr)
    _logger.debug("ESC dynamic fit: RMS error = %.2f mV", cost * 1000)

    return cost, model


def optfn(x, data, model, theTemp, doHyst):
    """
    This minfn works for the enhanced self-correcting cell model
    """

    idx, = np.where(np.array(model.temps) == theTemp)
    model.GParam[idx] = abs(x)

    cost, _ = minfn(data, model, theTemp, doHyst)
    return cost


def processDynamic(data, modelocv, numpoles, doHyst, method="ls"):
    """
    Technical note: PROCESSDYNAMIC assumes that specific Arbin test scripts have
    been executed to generate the input files.  "makeMATfiles.m" converts the raw
    Excel data files into "MAT" format where the MAT files have fields for time,
    step, current, voltage, chgAh, and disAh for each script run.

    The results from three scripts are required at every temperature.
    The steps in each script file are assumed to be:
    Script 1 (thermal chamber set to test temperature):
        Step 1: Rest @ 100% SOC to acclimatize to test temperature
        Step 2: Discharge @ 1C to reach ca. 90% SOC
        Step 3: Repeatedly execute dynamic profiles (and possibly intermediate
        rests) until SOC is around 10%
    Script 2 (thermal chamber set to 25 degC):
        Step 1: Rest ca. 10% SOC to acclimatize to 25 degC
        Step 2: Discharge to min voltage (ca. C/3)
        Step 3: Rest
        Step 4: Constant voltage at vmin until current small (ca. C/30)
        Steps 5-7: Dither around vmin
        Step 8: Rest
    Script 3 (thermal chamber set to 25 degC):
        Step 2: Charge @ 1C to max voltage
        Step 3: Rest
        Step 4: Constant voltage at vmax until current small (ca. C/30)
        Steps 5-7: Dither around vmax
        Step 8: Rest

    All other steps (if present) are ignored by PROCESSDYNAMIC. The time step
    between data samples must be uniform -- we assume a 1s sample period in this
    code.

    The inputs:
    - data: An array, with one entry per temperature to be processed.
        One of the array entries must be at 25 degC. The fields of "data" are:
        temp (the test temperature), script1, script 2, and script 3, where the
        latter comprise data collected from each script.  The sub-fields of
        these script structures that are used by PROCESSDYNAMIC are the
        vectors: current, voltage, chgAh, and disAh
    - model: The output from processOCV, comprising the OCV model
    - numpoles: The number of R-C pairs in the model
    - doHyst: 0 if no hysteresis model desired; 1 if hysteresis desired

    The output:
    - model: A modified model, which now contains the dynamic fields filled in.
    """

    # used by minimize_scalar later on
    options = {
        'xatol': 1e-08, 
        'maxiter': 1e5, 
        'disp': 0
    }

    # Step 1: Compute capacity and coulombic efficiency for every test
    # ------------------------------------------------------------------

    alltemps = [d.temp for d in data]
    alletas = np.zeros(len(alltemps))
    allQs = np.zeros(len(alltemps))

    # Plett's procedure takes eta at 25 C as the reference. A single-temperature
    # data set at another temperature (no thermal chamber) is its own reference.
    t_ref = 25 if any(np.isclose(alltemps, 25)) else alltemps[0]
    ind25, = np.where(np.isclose(alltemps, t_ref))[0]
    not25, = np.where(~np.isclose(alltemps, t_ref))

    k = ind25

    totDisAh = data[k].s1.disAh[-1] + data[k].s2.disAh[-1] + data[k].s3.disAh[-1]
    totChgAh = data[k].s1.chgAh[-1] + data[k].s2.chgAh[-1] + data[k].s3.chgAh[-1]
    eta25 = totDisAh/totChgAh
    data[k].eta = eta25
    alletas[k] = eta25
    data[k].s1.chgAh = data[k].s1.chgAh * eta25
    data[k].s2.chgAh = data[k].s2.chgAh * eta25
    data[k].s3.chgAh = data[k].s3.chgAh * eta25

    Q25 = data[k].s1.disAh[-1] + data[k].s2.disAh[-1] - data[k].s1.chgAh[-1] - data[k].s2.chgAh[-1]
    data[k].Q = Q25
    allQs[k] = Q25

    eta25 = np.mean(alletas[ind25])

    for k in not25:
        data[k].s2.chgAh = data[k].s2.chgAh*eta25
        data[k].s3.chgAh = data[k].s3.chgAh*eta25
        eta = (data[k].s1.disAh[-1] + data[k].s2.disAh[-1] + data[k].s3.disAh[-1] - data[k].s2.chgAh[-1] - data[k].s3.chgAh[-1])/data[k].s1.chgAh[-1]

        data[k].s1.chgAh = eta*data[k].s1.chgAh
        data[k].eta = eta
        alletas[k] = eta

        Q = data[k].s1.disAh[-1] + data[k].s2.disAh[-1] - data[k].s1.chgAh[-1] - data[k].s2.chgAh[-1]
        data[k].Q = Q
        allQs[k] = Q

    modeldyn = _EscModelDyn()
    modeldyn.temps = alltemps
    modeldyn.etaParam = alletas
    modeldyn.QParam = allQs

    # Step 2: Compute OCV for "discharge portion" of test
    # ------------------------------------------------------------------

    for k, _ in enumerate(data):
        etaParam = modeldyn.etaParam[k]
        etaik = data[k].s1.current.copy()
        etaik[etaik < 0] = etaParam*etaik[etaik < 0]
        data[k].Z = 1 - np.cumsum(etaik) * 1/(data[k].Q * 3600)
        data[k].OCV = OCVfromSOCtemp(data[k].Z, alltemps[k], modelocv)

    # Step 3: Now, optimize!
    # ------------------------------------------------------------------

    modeldyn.GParam = np.zeros(len(modeldyn.temps))   # gamma hysteresis parameter
    modeldyn.M0Param = np.zeros(len(modeldyn.temps))  # M0 hysteresis parameter
    modeldyn.MParam = np.zeros(len(modeldyn.temps))   # M hysteresis parameter
    modeldyn.R0Param = np.zeros(len(modeldyn.temps))  # R0 ohmic resistance parameter
    modeldyn.RCParam = np.zeros((len(modeldyn.temps), numpoles))  # time constant
    modeldyn.RParam = np.zeros((len(modeldyn.temps), numpoles))   # Rk

    modeldyn.SOC = modelocv.SOC        # copy SOC values from OCV model
    modeldyn.OCV0 = modelocv.OCV0      # copy OCV0 values from OCV model
    modeldyn.OCVrel = modelocv.OCVrel  # copy OCVrel values from OCV model

    for theTemp in range(len(modeldyn.temps)):
        temp = modeldyn.temps[theTemp]
        _logger.info("ESC dynamic fit: processing %g C", temp)

        if method == "ls":
            _esc_dyn_ls(data, modeldyn, theTemp, numpoles, doHyst)
        elif doHyst:
            g = abs(minimize_scalar(optfn, bounds=(1, 250), args=(data, modeldyn, temp, doHyst), method='bounded', options=options).x)
            _logger.info("ESC dynamic fit: hysteresis rate gamma = %.4g", g)
            # as in Plett's code: the parameters are those at the optimum gamma
            # (the port left those of the optimiser's last trial)
            modeldyn.GParam[theTemp] = g
            minfn(data, modeldyn, temp, doHyst)
        else:
            modeldyn.GParam[theTemp] = 0
            minfn(data, modeldyn, temp, doHyst)
    return modeldyn


def _esc_dyn_ls(data, model, idx, numpoles, doHyst):
    """
    Dynamic parameters by least squares (MYSTATLab's default).

    Plett's procedure finds the RC time constants by subspace identification on
    the differenced voltage error and then optimises gamma alone. On data with
    sensor noise, or with hysteresis left in the error, the slow time constants
    are lost (they leave little trace in a differenced signal). Here gamma and
    the time constants are optimised together (Nelder-Mead on their logs),
    with M, M0, R0 and the R's solved by non-negative least squares at every
    trial - the same output equation and the same 5-95 % SOC error measure as
    Plett's, and the least squares use that same range. The subspace result is
    one of the starting points.
    """
    from scipy.optimize import minimize
    from scipy.signal import lfilter
    d = data[0] if len(data) == 1 else data[idx]
    Q = abs(model.QParam[idx]); eta = abs(model.etaParam[idx])
    ik = d.s1.current.copy(); vk = d.s1.voltage.copy()
    etaik = np.where(ik < 0, ik * eta, ik)
    verr = vk - d.OCV
    sik = np.zeros_like(ik)
    for k in range(1, len(ik)):
        sik[k] = sik[k - 1] if abs(ik[k]) < Q / 100 else np.sign(ik[k])
    v1 = OCVfromSOCtemp(0.95, d.temp, model)[0]
    v2 = OCVfromSOCtemp(0.05, d.temp, model)[0]
    below1, below2 = np.where(vk < v1)[0], np.where(vk < v2)[0]
    N1 = below1[0] if below1.size else 0
    N2 = below2[0] if below2.size else len(vk)
    if N2 - N1 < 100:
        N1, N2 = 0, len(vk)
    sgn = np.sign(ik)

    def hyst(G):
        fac = np.exp(-np.abs(G * etaik / (3600 * Q)))
        hh = np.zeros_like(ik)
        for k in range(1, len(ik)):
            hh[k] = fac[k - 1] * hh[k - 1] - (1 - fac[k - 1]) * sgn[k - 1]
        return hh

    def solve(x):
        # gamma kept in Plett's range (1-250): with gamma -> 0 and M -> infinity
        # the hysteresis term turns into a drift in charge that fits anything
        G = float(np.exp(np.clip(x[0], 0.0, np.log(250.0)))) if doHyst else 0.0
        taus = np.exp(np.clip(x[1:] if doHyst else x, np.log(0.5), np.log(2e4)))
        a = np.exp(-1.0 / taus)
        vrc = np.column_stack([lfilter([0.0, 1 - aj], [1.0, -aj], etaik) for aj in a])
        cols = ([hyst(G), sik] if doHyst else []) + [-etaik, -vrc]
        H = np.column_stack(cols)
        # fitted where it is scored: between 95 % and 5 % SOC, where the OCV
        # model is trustworthy (near empty a small SOC error is a large OCV error)
        w, _ = nnls(H[N1:N2], verr[N1:N2])
        e = verr - H @ w
        return float(np.sqrt(np.mean(e[N1:N2] ** 2))), G, taus, w

    # starting points: the subspace estimate and a few spreads of time constants
    try:
        minfn(data, model, d.temp, doHyst)
        sub = np.clip(np.abs(np.asarray(model.RCParam[idx], float)), 1.0, 1e4)
    except Exception:
        sub = None
    spreads = [np.geomspace(10.0, 1000.0, numpoles), np.geomspace(3.0, 300.0, numpoles),
               np.geomspace(30.0, 3000.0, numpoles)]
    if sub is not None and np.all(np.isfinite(sub)):
        spreads.insert(0, np.sort(sub))
    starts = []
    for taus in spreads:
        for G in ([10.0, 60.0, 200.0] if doHyst else [None]):
            x = np.log(np.concatenate([[G], taus])) if doHyst else np.log(taus)
            starts.append((solve(x)[0], x))
    starts.sort(key=lambda t: t[0])
    best = None
    for _c, x0 in starts[:2]:
        res = minimize(lambda x: solve(x)[0], x0, method="Nelder-Mead",
                       options={"xatol": 1e-3, "fatol": 1e-7, "maxiter": 400 * len(x0)})
        if best is None or res.fun < best.fun:
            best = res
    rms, G, taus, w = solve(best.x)
    order = np.argsort(taus)
    if doHyst:
        M, M0, R0, Rk = w[0], w[1], w[2], w[3:]
    else:
        M, M0, R0, Rk = 0.0, 0.0, w[0], w[1:]
    model.GParam[idx] = G
    model.MParam[idx] = M
    model.M0Param[idx] = M0
    model.R0Param[idx] = R0
    model.RCParam[idx] = taus[order]
    model.RParam[idx] = np.asarray(Rk)[order]
    _logger.info("ESC dynamic fit (least squares): RMS %.2f mV, gamma %.4g", rms * 1000, G)
    return rms


# --- ESC drivers -------------------------------------------------------------

ESC_SOC_GRID = None          # built lazily; np.arange(0, 1.005, 0.005)


def _esc_soc_grid():
    global ESC_SOC_GRID
    if ESC_SOC_GRID is None:
        ESC_SOC_GRID = np.arange(0, 1 + 0.005, 0.005).round(decimals=3)
    return ESC_SOC_GRID


def esc_run_ocv(campaign_files, temps, minV, maxV, t_ref=25.0):
    """
    Parameterize the OCV model from a set of four-script campaigns.

    campaign_files : {temperature: [S1, S2, S3, S4]} as absolute paths, in that
                     order - S1 slow discharge, S2 finish discharge, S3 slow
                     charge, S4 finish charge. The ORDER matters: the pipeline
                     treats position 0 as the discharge sweep and position 2 as
                     the charge sweep.
    temps          : sequence of campaign temperatures; one must equal t_ref.
    minV, maxV     : the cell's voltage window.

    Returns (model_dict, info_dict). Raises ValueError if t_ref is absent,
    because eta at the other temperatures is derived from eta at t_ref.
    """
    temps = np.asarray(list(temps), dtype=float)
    if not np.any(np.isclose(temps, t_ref)):
        raise ValueError("one campaign must be at the reference temperature "
                         "(%g C); eta at other temperatures is derived from it"
                         % t_ref)

    SOC = _esc_soc_grid()
    eta = np.zeros(len(temps))
    Q = np.zeros(len(temps))
    data = np.zeros(len(temps), dtype=object)
    filedata = np.zeros(len(temps), dtype=object)

    for idx, T in enumerate(temps):
        files = campaign_files[_esc_key(campaign_files, T)]
        data[idx] = _EscOcvData([f if isinstance(f, pandas.DataFrame) else str(f)
                                 for f in files])

    # ---- reference temperature: eta then Q -------------------------------
    k = int(np.where(np.isclose(temps, t_ref))[0][0])
    p = data[k]
    totDis = p.s1.disAh[-1] + p.s2.disAh[-1] + p.s3.disAh[-1] + p.s4.disAh[-1]
    totChg = p.s1.chgAh[-1] + p.s2.chgAh[-1] + p.s3.chgAh[-1] + p.s4.chgAh[-1]
    eta_ref = totDis / totChg
    eta[k] = eta_ref
    for s in (p.s1, p.s2, p.s3, p.s4):
        s.chgAh = s.chgAh * eta_ref
    Q_ref = p.s1.disAh[-1] + p.s2.disAh[-1] - p.s1.chgAh[-1] - p.s2.chgAh[-1]
    Q[k] = Q_ref
    filedata[k] = _esc_ocv_curve(p, Q_ref, temps[k])

    # ---- other temperatures ----------------------------------------------
    for k2 in np.where(~np.isclose(temps, t_ref))[0]:
        d = data[k2]
        d.s2.chgAh = d.s2.chgAh * eta_ref
        d.s4.chgAh = d.s4.chgAh * eta_ref
        eta[k2] = ((d.s1.disAh[-1] + d.s2.disAh[-1] + d.s3.disAh[-1]
                    + d.s4.disAh[-1] - d.s2.chgAh[-1] - d.s4.chgAh[-1])
                   / (d.s1.chgAh[-1] + d.s3.chgAh[-1]))
        d.s1.chgAh = d.s1.chgAh * eta[k2]
        d.s3.chgAh = d.s3.chgAh * eta[k2]
        Q[k2] = (d.s1.disAh[-1] + d.s2.disAh[-1]
                 - d.s1.chgAh[-1] - d.s2.chgAh[-1])
        filedata[k2] = _esc_ocv_curve(d, Q_ref, temps[k2])

    # ---- OCV0 / OCVrel ----------------------------------------------------
    pos = temps > 0
    Vraw = np.vstack([filedata[i].rawocv for i in np.where(pos)[0]])
    H = np.ones([int(pos.sum()), 2])
    H[:, 1] = temps[pos]
    OCV0 = np.zeros(len(SOC))
    OCVrel = np.zeros(len(SOC))
    for j in range(len(SOC)):
        if H.shape[0] < 2:
            # one temperature: no temperature dependence can be fitted, so it is
            # zero rather than an arbitrary split of the curve
            OCV0[j], OCVrel[j] = Vraw[0, j], 0.0
            continue
        X = np.linalg.lstsq(H, Vraw[:, j], rcond=None)
        OCV0[j], OCVrel[j] = X[0][0], X[0][1]

    model = _EscModelOcv(OCV0, OCVrel, SOC, 0, 0, 0, 0, 0)

    # ---- SOC0 / SOCrel (inverse model) ------------------------------------
    z = np.arange(-0.1, 1.1, 0.01)
    v = np.arange(minV - 0.01, maxV + 0.02, 0.01).round(decimals=2)
    socs = np.zeros((len(temps), len(v)))
    for i, _ in enumerate(temps):
        v1 = OCVfromSOCtemp(z, temps[i], model)
        socs[i, :] = np.interp(v, v1, z)

    SOC0 = np.zeros(len(v))
    SOCrel = np.zeros(len(v))          # separate array - aliasing bug fix
    H2 = np.ones([len(temps), 2])
    H2[:, 1] = temps
    for j in range(len(v)):
        if H2.shape[0] < 2:
            SOC0[j], SOCrel[j] = socs[0, j], 0.0
            continue
        X = np.linalg.lstsq(H2, socs[:, j], rcond=None)
        SOC0[j], SOCrel[j] = X[0][0], X[0][1]

    model = _EscModelOcv(OCV0, OCVrel, SOC, v, SOC0, SOCrel, eta, Q)
    out = {k2: v2.tolist() for k2, v2 in model.__dict__.items()
           if isinstance(v2, np.ndarray)}
    info = {"eta": eta.tolist(), "Q_Ah": Q.tolist(),
            "temperatures_C": temps.tolist(),
            "voltage_window": [minV, maxV],
            # IR-corrected sweeps, for plotting (not part of the model)
            "branches": {float(temps[i]): {"disZ": filedata[i].disZ.tolist(),
                                           "disV": filedata[i].disV.tolist(),
                                           "chgZ": filedata[i].chgZ.tolist(),
                                           "chgV": filedata[i].chgV.tolist(),
                                           "rawocv": filedata[i].rawocv.tolist()}
                         for i in range(len(temps))}}
    return out, info


def _esc_key(d, T):
    """Find the dict key matching temperature T, tolerating int/float keys."""
    for k in d:
        if np.isclose(float(k), float(T)):
            return k
    raise KeyError("no campaign for temperature %g" % T)


def _esc_ocv_curve(p, Q_ref, temp):
    """IR-corrected charge/discharge branches and the stitched raw OCV."""
    SOC = _esc_soc_grid()
    indD = np.where(p.s1.step == 2)[0]
    indC = np.where(p.s3.step == 2)[0]

    IR1Da = p.s1.voltage[indD[0] - 1] - p.s1.voltage[indD[0]]
    IR2Da = p.s1.voltage[indD[-1] + 1] - p.s1.voltage[indD[-1]]
    IR1Ca = p.s3.voltage[indC[0]] - p.s3.voltage[indC[0] - 1]
    IR2Ca = p.s3.voltage[indC[-1]] - p.s3.voltage[indC[-1] + 1]
    # bound each drop by twice its partner from the opposite sweep, so one
    # noisy endpoint cannot produce an unphysical correction
    IR1D = min(IR1Da, 2 * IR2Ca); IR2D = min(IR2Da, 2 * IR1Ca)
    IR1C = min(IR1Ca, 2 * IR2Da); IR2C = min(IR2Ca, 2 * IR1Da)

    blendD = np.linspace(0, 1, len(indD))
    disV = p.s1.voltage[indD] + (IR1D + (IR2D - IR1D) * blendD)
    disZ = 1 - p.s1.disAh[indD] / Q_ref
    disZ = disZ + (1 - disZ[0])

    blendC = np.linspace(0, 1, len(indC))
    chgV = p.s3.voltage[indC] - (IR1C + (IR2C - IR1C) * blendC)
    chgZ = p.s3.chgAh[indC] / Q_ref
    chgZ = chgZ - chgZ[0]

    dV50 = np.interp(0.5, chgZ, chgV) - np.interp(0.5, disZ[::-1], disV[::-1])
    i = np.where(chgZ < 0.5)[0]
    vC, zC = chgV[i] - chgZ[i] * dV50, chgZ[i]
    i = np.where(disZ > 0.5)[0]
    vD, zD = disV[i] + (1 - disZ[i]) * dV50, disZ[i]
    rawocv = np.interp(SOC, np.concatenate([zC, zD[::-1]]),
                            np.concatenate([vC, vD[::-1]]))
    return _EscFileData(p.s1.voltage[indD], disZ, p.s3.voltage[indC], chgZ,
                        rawocv, temp)


def esc_run_dynamic(script_files, temp, modelocv_dict, numpoles=3, doHyst=1, method="ls"):
    """
    Parameterize the dynamic ESC model.

    script_files  : [S1, S2, S3] absolute paths for one temperature.
    modelocv_dict : the OCV model dict from esc_run_ocv(), SAME CELL.
    Returns (model_dict, info_dict).
    """
    mo = _EscModelOcv(modelocv_dict['OCV0'], modelocv_dict['OCVrel'],
                      modelocv_dict['SOC'], modelocv_dict['OCV'],
                      modelocv_dict['SOC0'], modelocv_dict['SOCrel'],
                      modelocv_dict['OCVeta'], modelocv_dict['OCVQ'])
    data = np.zeros(1, dtype=object)
    data[0] = _EscDynData(float(temp), [f if isinstance(f, pandas.DataFrame) else str(f)
                                        for f in script_files])
    md = processDynamic(data, mo, int(numpoles), int(doHyst), method=method)
    out = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
           for k, v in md.__dict__.items()}
    info = {"temperature_C": float(temp), "numpoles": int(numpoles),
            "doHyst": int(doHyst), "method": method}
    return out, info


def esc_simulate(current_A, modelocv_dict, modeldyn_dict, temp=25.0, dt=1.0,
                 z0=1.0, i_temp=0):
    """
    Forward simulation: terminal voltage for an arbitrary current profile.

    current_A : current in amperes, POSITIVE = DISCHARGE (Plett's convention).
    z0        : starting SOC (1.0 = full). Set this to the profile's true
                starting SOC or the whole curve is offset.

    The efficiency-scaled current drives R0 and the RC branches, not the raw
    current - see the output equation in processDynamic.
    """
    mo = _EscModelOcv(modelocv_dict['OCV0'], modelocv_dict['OCVrel'],
                      modelocv_dict['SOC'], modelocv_dict['OCV'],
                      modelocv_dict['SOC0'], modelocv_dict['SOCrel'],
                      modelocv_dict['OCVeta'], modelocv_dict['OCVQ'])
    Q = modeldyn_dict['QParam'][i_temp]
    eta = modeldyn_dict['etaParam'][i_temp]
    R0 = modeldyn_dict['R0Param'][i_temp]
    R = np.atleast_1d(np.asarray(modeldyn_dict['RParam'][i_temp], dtype=float))
    tau = np.atleast_1d(np.asarray(modeldyn_dict['RCParam'][i_temp], dtype=float))
    G = modeldyn_dict['GParam'][i_temp]
    M = modeldyn_dict['MParam'][i_temp]
    M0 = modeldyn_dict['M0Param'][i_temp]

    ik = np.asarray(current_A, dtype=float)
    N = ik.size
    etaik = ik.copy()
    etaik[etaik < 0] *= eta

    z = np.zeros(N); z[0] = z0
    for k in range(1, N):
        z[k] = z[k - 1] - etaik[k - 1] * dt / (3600.0 * Q)

    iR = np.zeros((N, tau.size))
    alpha = np.exp(-dt / tau)
    for j in range(tau.size):
        for k in range(1, N):
            iR[k, j] = alpha[j] * iR[k - 1, j] + (1 - alpha[j]) * etaik[k - 1]

    h = np.zeros(N); s = np.zeros(N)
    for k in range(1, N):
        fac = np.exp(-abs(G * etaik[k - 1] * dt / (3600.0 * Q)))
        h[k] = fac * h[k - 1] - (1 - fac) * np.sign(ik[k - 1])
        s[k] = s[k - 1] if abs(ik[k]) < Q / 100.0 else np.sign(ik[k])

    ocv = OCVfromSOCtemp(z, temp, mo)
    v = ocv - R0 * etaik - iR @ R + M * h + M0 * s
    return v, z


# =============================================================================
# ANALYSIS ENGINE
# -----------------------------------------------------------------------------
# Everything in this section works on recorded data and needs no window. The
# Analysis tab, the analysis after a run and the command line all call these
# functions, and "import MYSTATLab" makes them available to a notebook.
#
#   data sets   load_run(), load_csv_folder(), load_table(), load_cellpy()
#               each returns a Dataset: one table of samples in one set of units
#   tables      step_table(), cycle_table()
#   analyses    ANALYSES (the list shown in the Analysis tab), run_analysis()
#   output      save_result(): CSV tables, figure, settings, re-plot script
#
# Units in every table: time s, voltage V, current mA (+ = charge),
# charge Ah, energy Wh, resistance ohm.
# =============================================================================

ANALYSIS_DIRNAME = "analysis"
MODELS_DIRNAME = "models"


def find_cycle_csvs(run_dir):
    """
    The run's raw cycle CSVs, sorted.

    Excludes anything already inside the analysis folder so re-running does not
    feed derived files back in.
    """
    sub = os.path.join(run_dir, CSV_DIRNAME)
    if os.path.isdir(sub):
        files = sorted(glob.glob(os.path.join(sub, "*.csv")))
        if files:
            return files
    # Pre-library layout: CSVs sat directly in the run folder. Kept so that
    # runs recorded before the cell library still analyse.
    files = sorted(glob.glob(os.path.join(run_dir, "*.csv")))
    return [f for f in files
            if ANALYSIS_DIRNAME not in os.path.relpath(f, run_dir).split(os.sep)]


def mystatlab_version():
    """Version string written into every result (see MYSTATLAB_VERSION)."""
    return MYSTATLAB_VERSION


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


class Dataset:
    """
    One recorded test.

    raw has one row per logged sample, with the columns
        cycle         cycle number (1, 2, ...)
        cycle_name    the cycle's name ("OCV S1", "Cycle 3", ...)
        step          step number within the cycle (1, 2, ...)
        time_s        time since the start of the data set
        test_time_s   time since the start of the cycle
        voltage_V, current_mA (+ = charge)
        q_chg_Ah, q_dis_Ah   charge and discharge capacity since the cycle began
        e_chg_Wh, e_dis_Wh   energy since the cycle began
        mode          the step's mode name ("" when unknown)
        config        the step's settings as MYSTATLab wrote them ("" when unknown)
    cell is the cell's record (capacity, voltage limits, ...) when known.
    """

    def __init__(self, name, raw, source="", kind="", cell=None, meta=None,
                 protocol=None, notes=None, cell_folder=None):
        self.name = str(name)
        # the cell's folder in a data library (cells/<cell>/), where its models go
        if cell_folder is None and kind == "MYSTATLab run":
            parent = os.path.dirname(os.path.abspath(source))
            if os.path.basename(parent) == "runs":
                cell_folder = os.path.dirname(parent)
        self.cell_folder = cell_folder
        self.raw = raw
        self.source = source
        self.kind = kind
        self.cell = dict(cell or {})
        self.meta = dict(meta or {})
        self.protocol = protocol
        self.notes = list(notes or [])

    @property
    def cycles(self):
        """[(cycle number, cycle name), ...] in recorded order."""
        if self.raw is None or not len(self.raw):
            return []
        first = self.raw.drop_duplicates("cycle")
        return [(int(c), str(n)) for c, n in zip(first["cycle"], first["cycle_name"])]

    def cycle(self, number):
        return self.raw[self.raw["cycle"] == number]

    @property
    def capacity_Ah(self):
        try:
            q = float(self.cell.get("nominal_capacity_Ah"))
            return q if q > 0 else None
        except (TypeError, ValueError):
            return None

    @property
    def cell_id(self):
        return str(self.cell.get("cell_id") or self.meta.get("cell_id") or "")

    @property
    def sample_period_s(self):
        """Median time between logged rows."""
        dt = np.diff(self.raw["test_time_s"].to_numpy(float))
        dt = dt[dt > 0]
        return float(np.median(dt)) if dt.size else float("nan")

    def __repr__(self):
        return "<Dataset %s: %d cycles, %d rows (%s)>" % (
            self.name, len(self.cycles), len(self.raw), self.kind)


# ---- MYSTATLab runs and MYSTAT CSV files ------------------------------------

_MYSTAT_COLS = {
    "Cycle_Index": "cycle", "Test_Time(s)": "test_time_s", "Step_Index": "step",
    "Voltage(V)": "voltage_V", "Current(mA)": "current_mA",
    "Charge_Capacity(Ah)": "q_chg_Ah", "Discharge_Capacity(Ah)": "q_dis_Ah",
    "Charge_Energy(Wh)": "e_chg_Wh", "Discharge_Energy(Wh)": "e_dis_Wh",
    "Step_Mode": "mode", "Step_Config": "config", "Date_Time": "date_time",
    "Current_Range(mA)": "current_range_mA",
}


def _read_mystat_csv(path):
    """One MYSTAT cycle CSV (utf-8; files from older versions are latin-1)."""
    try:
        df = pandas.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        df = pandas.read_csv(path, encoding="latin-1")
    missing = [c for c in ("Test_Time(s)", "Step_Index", "Voltage(V)", "Current(mA)")
               if c not in df.columns]
    if missing:
        raise ValueError("%s is not a MYSTAT cycle file (missing %s)"
                         % (os.path.basename(path), ", ".join(missing)))
    return df.rename(columns=_MYSTAT_COLS)


def _cycle_name_from_filename(path):
    """'<cell>_cycle03_OCV_S1.csv' -> (3, 'OCV_S1')."""
    base = os.path.splitext(os.path.basename(path))[0]
    m = re.search(r"_cycle(\d+)_(.*)$", base)
    if m:
        return int(m.group(1)), m.group(2)
    return None, base


def _stitch_cycles(frames):
    """Join per-cycle frames and add time_s (time since the data set began).

    Cycle start times come from the Date_Time column (1 s resolution); within a
    cycle the precise test time is used. A cycle that would start before the
    previous one ended (clock change, missing stamps) is placed right after it.
    """
    out, t_end, t0 = [], 0.0, None
    for df in frames:
        df = df.copy()
        tt = df["test_time_s"].to_numpy(float)
        start = None
        if "date_time" in df.columns:
            try:
                stamp = pandas.to_datetime(df["date_time"].iloc[0])
                if t0 is None:
                    t0 = stamp - pandas.Timedelta(seconds=float(tt[0]))
                start = (stamp - t0).total_seconds() - float(tt[0])
            except Exception:
                start = None
        if start is None or start < t_end:
            start = t_end
        df["time_s"] = start + tt
        t_end = float(df["time_s"].iloc[-1]) if len(df) else t_end
        out.append(df)
    raw = pandas.concat(out, ignore_index=True) if out else pandas.DataFrame()
    return _finish_raw(raw)


def _finish_raw(raw):
    """Fill missing standard columns and fix their types and order."""
    defaults = {"cycle": 1, "cycle_name": "Cycle 1", "step": 1, "q_chg_Ah": np.nan,
                "q_dis_Ah": np.nan, "e_chg_Wh": np.nan, "e_dis_Wh": np.nan,
                "mode": "", "config": ""}
    for k, v in defaults.items():
        if k not in raw.columns:
            raw[k] = v
    if "test_time_s" not in raw.columns:
        raw["test_time_s"] = raw["time_s"]
    for k in ("time_s", "test_time_s", "voltage_V", "current_mA", "q_chg_Ah",
              "q_dis_Ah", "e_chg_Wh", "e_dis_Wh"):
        raw[k] = pandas.to_numeric(raw[k], errors="coerce").astype(float)
    raw["cycle"] = pandas.to_numeric(raw["cycle"], errors="coerce").fillna(1).astype(int)
    raw["step"] = pandas.to_numeric(raw["step"], errors="coerce").fillna(1).astype(int)
    raw["cycle_name"] = raw["cycle_name"].astype(str)
    raw["mode"] = raw["mode"].fillna("").astype(str)
    raw["config"] = raw["config"].fillna("").astype(str)
    raw = raw.dropna(subset=["time_s", "voltage_V", "current_mA"]).reset_index(drop=True)
    if raw[["q_chg_Ah", "q_dis_Ah"]].isna().all().all():
        _integrate_capacity(raw)
    return raw[["cycle", "cycle_name", "step", "time_s", "test_time_s", "voltage_V",
                "current_mA", "q_chg_Ah", "q_dis_Ah", "e_chg_Wh", "e_dis_Wh", "mode",
                "config"]]


def _integrate_capacity(raw):
    """Charge and energy since each cycle began, by the trapezoid rule (in place)."""
    qc = np.zeros(len(raw)); qd = np.zeros(len(raw))
    ec = np.zeros(len(raw)); ed = np.zeros(len(raw))
    t = raw["time_s"].to_numpy(float)
    i = raw["current_mA"].to_numpy(float)
    v = raw["voltage_V"].to_numpy(float)
    cyc = raw["cycle"].to_numpy()
    for k in range(1, len(raw)):
        if cyc[k] != cyc[k - 1]:
            continue
        dt = t[k] - t[k - 1]
        ia = 0.5 * (i[k] + i[k - 1])
        dq = ia * dt / 3.6e6
        de = 0.5 * (i[k] * v[k] + i[k - 1] * v[k - 1]) * dt / 3.6e6
        qc[k], qd[k] = qc[k - 1], qd[k - 1]
        ec[k], ed[k] = ec[k - 1], ed[k - 1]
        if ia > 0:
            qc[k] += dq; ec[k] += abs(de)
        elif ia < 0:
            qd[k] -= dq; ed[k] += abs(de)
    raw["q_chg_Ah"], raw["q_dis_Ah"] = qc, qd
    raw["e_chg_Wh"], raw["e_dis_Wh"] = ec, ed


def _cell_for_run(run_dir, meta):
    """The cell record of a run: cells/<id>/cell.json above the run folder."""
    cid = str((meta or {}).get("cell_id") or "")
    here = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(run_dir))),
                        "cell.json")
    facts = _read_json(here)
    if facts is None and cid:
        try:
            facts = load_cell_facts(cid)
        except Exception:
            facts = None
    facts = dict(facts or {})
    if cid:
        facts.setdefault("cell_id", cid)
    return facts


def load_run(run_dir):
    """A MYSTATLab run folder (cells/<cell>/runs/<run>/) as a Dataset."""
    files = find_cycle_csvs(run_dir)
    if not files:
        raise ValueError("no cycle CSV files in %s" % run_dir)
    meta = _read_json(os.path.join(run_dir, "run_metadata.json")) or {}
    proto = _read_json(os.path.join(run_dir, "protocol.json"))
    names = [str(c.get("name", "")) for c in (proto or {}).get("cycles", [])]
    frames, notes = [], []
    for f in files:
        df = _read_mystat_csv(f)
        if not len(df):
            notes.append("%s has no rows (skipped)" % os.path.basename(f))
            continue
        num, fname = _cycle_name_from_filename(f)
        idx = int(df["cycle"].iloc[0]) if "cycle" in df.columns else (num or len(frames) + 1)
        df["cycle"] = idx
        df["cycle_name"] = names[idx - 1] if 0 < idx <= len(names) and names[idx - 1] else fname
        frames.append(df)
    frames.sort(key=lambda d: int(d["cycle"].iloc[0]))
    raw = _stitch_cycles(frames)
    if meta.get("status") and meta.get("status") != "completed":
        notes.append("the run's status is '%s'; the last cycle may be partial"
                     % meta.get("status"))
    if any(e.get("kind") in ("paused", "resumed") for e in meta.get("events", []) or []):
        notes.append("the run was paused or resumed; the data has a gap")
    return Dataset(os.path.basename(os.path.normpath(run_dir)), raw, source=run_dir,
                   kind="MYSTATLab run", cell=_cell_for_run(run_dir, meta), meta=meta,
                   protocol=proto, notes=notes)


def load_csv_folder(folder, cell=None):
    """A folder of MYSTAT cycle CSVs (no run record) as a Dataset."""
    files = sorted(glob.glob(os.path.join(folder, "*.csv")))
    frames = []
    for f in files:
        try:
            df = _read_mystat_csv(f)
        except ValueError:
            continue
        if not len(df):
            continue
        num, fname = _cycle_name_from_filename(f)
        df["cycle"] = num or len(frames) + 1
        df["cycle_name"] = fname
        frames.append(df)
    if not frames:
        raise ValueError("no MYSTAT cycle CSV files in %s" % folder)
    frames.sort(key=lambda d: int(d["cycle"].iloc[0]))
    return Dataset(os.path.basename(os.path.normpath(folder)), _stitch_cycles(frames),
                   source=folder, kind="MYSTAT CSV folder", cell=cell)


# ---- any table of time, voltage and current ---------------------------------

TABLE_FIELDS = (
    ("time", "Time", True),
    ("voltage", "Voltage", True),
    ("current", "Current", True),
    ("step", "Step number", False),
    ("cycle", "Cycle number", False),
)
_FIELD_WORDS = {
    "time": ("test_time", "test time", "testtime", "total time", "time/s", "time (s)",
             "time(s)", "time [s]", "elapsed", "time"),
    "voltage": ("voltage", "ewe", "potential", "volt", "u/v", "ecell", "v (v)"),
    "current": ("current", "<i>", "i/ma", "i (ma)", "amps", "i/a"),
    "step": ("step_index", "step index", "step id", "step", "ns"),
    "cycle": ("cycle_index", "cycle index", "cycle number", "cycle", "cyc#"),
}


def _norm_col(c):
    return re.sub(r"\s+", " ", str(c).strip().lower())


def guess_columns(columns):
    """{field: column or None} by the usual column names of battery cyclers."""
    cols = list(columns)
    out, used = {}, set()
    for field, _label, _req in TABLE_FIELDS:
        hit = None
        for word in _FIELD_WORDS[field]:
            for c in cols:
                n = _norm_col(c)
                if c in used:
                    continue
                if n == word or n.startswith(word) or (len(word) > 4 and word in n):
                    if field == "time" and ("step" in n or "date" in n):
                        continue
                    if field == "step" and "time" in n:
                        continue
                    if field == "cycle" and "time" in n:
                        continue
                    hit = c
                    break
            if hit:
                break
        out[field] = hit
        if hit:
            used.add(hit)
    return out


def _unit_scale(column, field):
    """Factor from the unit written in a column name to s / V / mA / Ah."""
    n = _norm_col(column)
    m = re.search(r"[\(\[/]\s*([a-z\u00b5]+)\s*[\)\]]?\s*$", n)
    unit = m.group(1) if m else ""
    if field == "time":
        return {"h": 3600.0, "hr": 3600.0, "hrs": 3600.0, "min": 60.0,
                "ms": 1e-3}.get(unit, 1.0)
    if field == "current":
        return {"a": 1000.0, "ua": 1e-3, "\u00b5a": 1e-3}.get(unit, 1.0)
    if field == "voltage":
        return {"mv": 1e-3}.get(unit, 1.0)
    return 1.0


def read_table(path):
    """A CSV / TXT / TSV (separator detected) or Excel file as a DataFrame."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xlsx", ".xls"):
        return pandas.read_excel(path)
    for enc in ("utf-8", "latin-1"):
        try:
            return pandas.read_csv(path, sep=None, engine="python", encoding=enc)
        except UnicodeDecodeError:
            continue
    raise ValueError("cannot read %s" % path)


def load_table(path, mapping=None, scales=None, charge_positive=True, name=None,
               cell=None):
    """
    Any table with time, voltage and current columns as a Dataset.

    mapping  {field: column}; missing fields are guessed from the column names
             (see guess_columns). Step and cycle numbers are optional: without a
             step column, steps are found from the current (rest / charge /
             discharge and current jumps).
    scales   {field: factor to s, V, mA, Ah}; by default read from the unit in
             the column name, e.g. "Current(A)" -> 1000.
    charge_positive  False if the file uses + = discharge.
    """
    df = read_table(path)
    m = guess_columns(df.columns)
    m.update({k: v for k, v in (mapping or {}).items() if v})
    missing = [lbl for f, lbl, req in TABLE_FIELDS if req and not m.get(f)]
    if missing:
        raise ValueError("could not find the %s column(s) in %s; columns are: %s"
                         % (", ".join(missing), os.path.basename(path),
                            ", ".join(map(str, df.columns))))
    sc = {f: _unit_scale(m[f], f) for f in m if m.get(f)}
    sc.update(scales or {})
    num = lambda f: pandas.to_numeric(df[m[f]], errors="coerce") * sc.get(f, 1.0)
    raw = pandas.DataFrame({"time_s": num("time"), "voltage_V": num("voltage"),
                            "current_mA": num("current") * (1 if charge_positive else -1)})
    raw["cycle"] = pandas.to_numeric(df[m["cycle"]], errors="coerce") if m.get("cycle") else 1
    if m.get("step"):
        raw["step"] = pandas.to_numeric(df[m["step"]], errors="coerce")
    raw = raw.dropna(subset=["time_s", "voltage_V", "current_mA"]).reset_index(drop=True)
    raw["cycle"] = raw["cycle"].fillna(1).astype(int)
    if "step" not in raw.columns:
        raw["step"] = infer_steps(raw["current_mA"].to_numpy(float), raw["cycle"].to_numpy())
    # Step numbers restart in every cycle, as in MYSTATLab files.
    raw["step"] = _renumber_steps(raw["cycle"].to_numpy(), raw["step"].fillna(-1).to_numpy())
    raw["cycle_name"] = ["Cycle %d" % c for c in raw["cycle"]]
    raw["test_time_s"] = raw["time_s"] - raw.groupby("cycle")["time_s"].transform("min")
    # Cyclers count capacity differently (per step, per cycle, signed); it is
    # recounted from the current so every source means the same thing.
    _integrate_capacity(raw)
    notes = ["charge and energy counted from the current"]
    raw = _finish_raw(raw)
    notes.append("columns used: " + ", ".join("%s=%s" % (f, c) for f, c in m.items() if c))
    return Dataset(name or os.path.splitext(os.path.basename(path))[0], raw,
                   source=path, kind="table", cell=cell, notes=notes)


def infer_steps(current_mA, cycles=None, jump_frac=0.2):
    """Step numbers from the current: a new step at every change between rest,
    charge and discharge, and at every current jump larger than jump_frac of the
    largest current."""
    i = np.asarray(current_mA, float)
    if not i.size:
        return np.array([], int)
    imax = float(np.nanmax(np.abs(i))) or 1.0
    thr = max(0.02, 0.002 * imax)
    regime = np.where(np.abs(i) < thr, 0, np.sign(i)).astype(int)
    step = np.ones(i.size, int)
    cyc = np.asarray(cycles) if cycles is not None else np.ones(i.size)
    for k in range(1, i.size):
        new = (regime[k] != regime[k - 1] or cyc[k] != cyc[k - 1]
               or abs(i[k] - i[k - 1]) > jump_frac * imax)
        step[k] = step[k - 1] + (1 if new else 0)
    return step


def _renumber_steps(cycles, steps):
    """1, 2, 3 ... within each cycle, a new number whenever the step changes."""
    out = np.ones(len(steps), int)
    for k in range(1, len(steps)):
        if cycles[k] != cycles[k - 1]:
            out[k] = 1
        else:
            out[k] = out[k - 1] + (1 if steps[k] != steps[k - 1] else 0)
    return out


# ---- other cyclers' files through cellpy ------------------------------------

CELLPY_INSTRUMENTS = (
    ("arbin_res", "Arbin .res"),
    ("maccor_txt", "Maccor .txt export"),
    ("neware_txt", "Neware .csv/.txt export"),
    ("neware_nda", "Neware .nda/.ndax"),
    ("biologics_mpr", "BioLogic .mpr"),
    ("pec_csv", "PEC .csv"),
)


def _unit_factor(units, key, table, default):
    try:
        u = units[key]
    except Exception:
        u = getattr(units, key, None)
    u = str(u or "").strip().lower().replace("\u00b5", "u")
    return table.get(u, default)


def load_cellpy(path, instrument, cell=None, **kwargs):
    """A file from another cycler, read by cellpy's loader for that instrument."""
    if cellpy is None:
        raise RuntimeError("reading %s files needs cellpy (pip install cellpy)"
                           % instrument)
    c = cellpy.get(path, instrument=instrument, auto_summary=False, **kwargs)
    r = c.data.raw
    units = getattr(c.data, "raw_units", {}) or {}
    ci = _unit_factor(units, "current", {"a": 1000.0, "ma": 1.0, "ua": 1e-3}, 1000.0)
    ct = _unit_factor(units, "time", {"s": 1.0, "sec": 1.0, "min": 60.0, "h": 3600.0,
                                      "hrs": 3600.0}, 1.0)
    tcol = r["test_time"]
    if pandas.api.types.is_timedelta64_dtype(tcol):
        t = tcol.dt.total_seconds()
    else:
        t = pandas.to_numeric(tcol, errors="coerce") * ct
    raw = pandas.DataFrame({
        "time_s": t.to_numpy(float),
        "voltage_V": pandas.to_numeric(r["voltage"], errors="coerce").to_numpy(float),
        "current_mA": pandas.to_numeric(r["current"], errors="coerce").to_numpy(float) * ci,
        "cycle": pandas.to_numeric(r.get("cycle_index", 1), errors="coerce"),
        "step": pandas.to_numeric(r.get("step_index", 1), errors="coerce"),
    })
    raw["cycle"] = raw["cycle"].fillna(1).astype(int)
    raw["step"] = _renumber_steps(raw["cycle"].to_numpy(), raw["step"].fillna(1).to_numpy())
    raw["cycle_name"] = ["Cycle %d" % c_ for c_ in raw["cycle"]]
    raw["test_time_s"] = raw["time_s"] - raw.groupby("cycle")["time_s"].transform("min")
    _integrate_capacity(raw)
    notes = ["read with cellpy %s (%s); charge and energy recounted from the current"
             % (getattr(cellpy, "__version__", "?"), instrument)]
    return Dataset(os.path.splitext(os.path.basename(path))[0], _finish_raw(raw),
                   source=path, kind="cellpy:" + instrument, cell=cell, notes=notes)


def load_dataset(source, **kwargs):
    """Pick the loader: a run folder, a folder of MYSTAT CSVs, or a table file."""
    if os.path.isdir(source):
        if (os.path.isfile(os.path.join(source, "run_metadata.json"))
                or os.path.isdir(os.path.join(source, CSV_DIRNAME))):
            return load_run(source)
        return load_csv_folder(source, cell=kwargs.get("cell"))
    instrument = kwargs.pop("instrument", None)
    if instrument:
        return load_cellpy(source, instrument, **kwargs)
    try:
        df = _read_mystat_csv(source)
        num, fname = _cycle_name_from_filename(source)
        df["cycle"] = num or 1
        df["cycle_name"] = fname
        return Dataset(fname, _stitch_cycles([df]), source=source, kind="MYSTAT CSV",
                       cell=kwargs.get("cell"))
    except ValueError:
        return load_table(source, **kwargs)

# ---- step and cycle tables ----------------------------------------------------

def _rest_threshold_mA(raw):
    """|current| below this counts as no current."""
    imax = float(np.nanmax(np.abs(raw["current_mA"]))) if len(raw) else 0.0
    return max(0.02, 0.002 * imax)


def _kind_from_mode(mode, i_mean, thr):
    m = (mode or "").lower()
    if not m:
        return None
    if m.startswith("open circuit"):
        return "open circuit"
    if m.startswith("gs"):
        if abs(i_mean) < thr:
            return "rest"
        return "charge" if i_mean > 0 else "discharge"
    if m.startswith("ps") or m.startswith("auto-i"):
        return "hold"
    if m.startswith("dynamic") or m.startswith("waveform"):
        return "profile"
    if m.startswith("dither"):
        return "dither"
    return None


def _kind_from_data(i, v, thr):
    if np.median(np.abs(i)) < thr:
        return "rest"
    im = float(np.mean(i))
    if np.ptp(i) <= 0.1 * abs(im) + 0.05 and np.all(np.sign(i) == np.sign(im)):
        return "charge" if im > 0 else "discharge"
    if np.ptp(v) < 0.01:
        return "hold"
    return "profile"


def step_table(ds):
    """
    One row per step (each contiguous block of rows with one cycle and step).

    Charge and energy per step are differences of the cycle counters between
    the last row of the step and the last row of the step before it.
    V_before_V / I_before_mA / dt_before_s describe the last row of the step
    before (in the same data set), which pulse analyses need.
    """
    raw = ds.raw
    if raw is None or not len(raw):
        return pandas.DataFrame()
    thr = _rest_threshold_mA(raw)
    key = raw["cycle"].astype(str) + ":" + raw["step"].astype(str)
    block = (key != key.shift()).cumsum().to_numpy()
    t = raw["time_s"].to_numpy(float)
    tt = raw["test_time_s"].to_numpy(float)
    v = raw["voltage_V"].to_numpy(float)
    i = raw["current_mA"].to_numpy(float)
    qc = raw["q_chg_Ah"].to_numpy(float); qd = raw["q_dis_Ah"].to_numpy(float)
    ec = raw["e_chg_Wh"].to_numpy(float); ed = raw["e_dis_Wh"].to_numpy(float)
    cyc = raw["cycle"].to_numpy(); stp = raw["step"].to_numpy()
    names = raw["cycle_name"].to_numpy(); modes = raw["mode"].to_numpy()
    rows = []
    edges = np.flatnonzero(np.diff(block)) + 1
    starts = np.concatenate([[0], edges]); ends = np.concatenate([edges, [len(raw)]]) - 1
    for a, b in zip(starts, ends):
        prev = a - 1 if a > 0 else None
        same_cycle_prev = prev is not None and cyc[prev] == cyc[a]
        q0c = qc[prev] if same_cycle_prev else 0.0
        q0d = qd[prev] if same_cycle_prev else 0.0
        e0c = ec[prev] if same_cycle_prev else 0.0
        e0d = ed[prev] if same_cycle_prev else 0.0
        seg_i, seg_v = i[a:b + 1], v[a:b + 1]
        im = float(np.mean(seg_i))
        kind = _kind_from_mode(modes[a], im, thr) or _kind_from_data(seg_i, seg_v, thr)
        rows.append({
            "cycle": int(cyc[a]), "cycle_name": names[a], "step": int(stp[a]),
            "kind": kind, "mode": modes[a],
            "t_start_s": t[a], "t_end_s": t[b],
            "test_time_start_s": tt[a],
            "duration_s": t[b] - t[a] + (t[a] - t[prev] if same_cycle_prev else 0.0),
            "rows": int(b - a + 1),
            "I_mean_mA": im, "I_min_mA": float(seg_i.min()), "I_max_mA": float(seg_i.max()),
            "V_start_V": v[a], "V_end_V": v[b],
            "V_min_V": float(seg_v.min()), "V_max_V": float(seg_v.max()),
            "q_chg_Ah": qc[b] - q0c, "q_dis_Ah": qd[b] - q0d,
            "e_chg_Wh": ec[b] - e0c, "e_dis_Wh": ed[b] - e0d,
            "V_before_V": v[prev] if prev is not None else np.nan,
            "I_before_mA": i[prev] if prev is not None else np.nan,
            "dt_before_s": t[a] - t[prev] if prev is not None else np.nan,
            "row_first": int(a), "row_last": int(b),
        })
    st = pandas.DataFrame(rows)
    st.insert(0, "dataset", ds.name)
    return st


def cycle_table(ds):
    """One row per cycle: capacity, efficiency, energy, average voltages."""
    raw = ds.raw
    rows = []
    st = step_table(ds)
    for c, name in ds.cycles:
        d = raw[raw["cycle"] == c]
        if not len(d):
            continue
        sd = st[(st["cycle"] == c) & (st["kind"] == "discharge")]
        i_dis = float(sd.loc[sd["q_dis_Ah"].idxmax(), "I_mean_mA"]) if len(sd) else np.nan
        qc, qd = float(d["q_chg_Ah"].iloc[-1]), float(d["q_dis_Ah"].iloc[-1])
        ec, ed = float(d["e_chg_Wh"].iloc[-1]), float(d["e_dis_Wh"].iloc[-1])
        # efficiency only for a cycle that charges and discharges about the
        # same charge (not for half-cycles such as OCV or dynamic scripts)
        both = qc > 0 and qd > 0 and 0.5 < qd / qc < 1.5
        rows.append({
            "dataset": ds.name, "cycle": c, "cycle_name": name,
            "t_start_s": float(d["time_s"].iloc[0]),
            "duration_s": float(d["time_s"].iloc[-1] - d["time_s"].iloc[0]),
            "q_chg_Ah": qc, "q_dis_Ah": qd,
            "coulombic_eff_pct": 100.0 * qd / qc if both else np.nan,
            "e_chg_Wh": ec, "e_dis_Wh": ed,
            "energy_eff_pct": 100.0 * ed / ec if both and ec > 0 else np.nan,
            "V_avg_chg_V": ec / qc if qc > 0 else np.nan,
            "V_avg_dis_V": ed / qd if qd > 0 else np.nan,
            "V_max_V": float(d["voltage_V"].max()), "V_min_V": float(d["voltage_V"].min()),
            "I_dis_mA": i_dis,
            "steps": int(d["step"].nunique()),
        })
    return pandas.DataFrame(rows)


def net_charge_Ah(ds):
    """Charge put into the cell since the data set began (Ah, + = charged)."""
    t = ds.raw["time_s"].to_numpy(float)
    i = ds.raw["current_mA"].to_numpy(float)
    if t.size < 2:
        return np.zeros(t.size)
    dq = 0.5 * (i[1:] + i[:-1]) * np.diff(t) / 3.6e6
    return np.concatenate([[0.0], np.cumsum(dq)])


def soc_trace(ds, capacity_Ah, soc_start_pct=None):
    """
    State of charge for every row by counting charge.

    With soc_start_pct (0-100) the data set starts at that SOC. Without it the
    cell is taken as full (100 %) at the point of the data set that holds the
    most charge - for an HPPC or GITT test that starts with a full charge,
    that is the end of the charge.
    """
    q = net_charge_Ah(ds)
    if not capacity_Ah or capacity_Ah <= 0:
        return None
    if soc_start_pct is None or soc_start_pct == "":
        return 1.0 + (q - np.max(q)) / capacity_Ah
    return float(soc_start_pct) / 100.0 + q / capacity_Ah


def _capacity(dsets, p):
    """Capacity for SOC: the 'capacity' setting, else the cell's rated capacity."""
    try:
        q = float(p.get("capacity_Ah"))
        if q > 0:
            return q, "the capacity setting"
    except (TypeError, ValueError):
        pass
    for ds in dsets:
        if ds.capacity_Ah:
            return ds.capacity_Ah, "the cell's rated capacity"
    return None, None


# ---- results -------------------------------------------------------------------

def new_result(key, title):
    return {"key": key, "title": title, "headline": [], "tables": [], "plots": [],
            "notes": [], "params": {}, "sources": [], "models": [],
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}


def plot_spec(title, xlabel, ylabel, series, xlog=False, ylog=False):
    """A plot as data: series are dicts name, x, y, style ('line' or 'points')."""
    return {"title": title, "xlabel": xlabel, "ylabel": ylabel,
            "series": [s for s in series if s is not None and len(s["x"])],
            "xlog": bool(xlog), "ylog": bool(ylog)}


def series(name, x, y, style="line"):
    x = np.asarray(x, float); y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    return {"name": str(name), "x": x[ok], "y": y[ok], "style": style}


def _fmt_q(ah):
    """Capacity with a readable unit."""
    if ah is None or not np.isfinite(ah):
        return "-"
    return "%.4g Ah" % ah if abs(ah) >= 1 else "%.4g mAh" % (ah * 1000.0)


def _fmt_t(s):
    s = float(s)
    if s >= 3600:
        return "%.2f h" % (s / 3600.0)
    if s >= 60:
        return "%.1f min" % (s / 60.0)
    return "%.1f s" % s


def _num_param(p, key, default=None):
    v = p.get(key, default)
    if v in (None, ""):
        return default
    try:
        return float(v)
    except (TypeError, ValueError):
        raise ValueError("'%s' must be a number (got '%s')" % (key, v))


def _c_label(rate):
    """0.2 -> 'C/5', 0.75 -> '0.75C', 1 -> '1C', 2 -> '2C' (two significant
    figures). C/n only where n is a whole number, as rates are usually written."""
    if not np.isfinite(rate) or rate <= 0:
        return ""
    rate = float("%.2g" % rate)
    if rate < 1:
        n = 1.0 / rate
        if abs(n - round(n)) < 0.02 * n:
            return "C/%d" % int(round(n))
    return "%gC" % rate

# ---- analyses: cycling -----------------------------------------------------------

def _slope_mV_per_h(t, v):
    """Least-squares dV/dt (mV/h) and its standard error."""
    t = np.asarray(t, float); v = np.asarray(v, float)
    if t.size < 4 or np.ptp(t) <= 0:
        return np.nan, np.nan
    tc = t - t.mean()
    sxx = float((tc * tc).sum())
    b = float((tc * (v - v.mean())).sum()) / sxx
    resid = v - v.mean() - b * tc
    se = np.sqrt(float((resid * resid).sum()) / (t.size - 2) / sxx)
    return b * 3.6e6, se * 3.6e6


def _drifting(slope, se, limit=1.0):
    """|slope| above the limit and clearly above its own noise."""
    return np.isfinite(slope) and abs(slope) > limit and abs(slope) > 3 * se


def an_summary(dsets, p):
    """Capacity, efficiency and energy per cycle, and the step table."""
    r = new_result("summary", "Capacity and efficiency")
    cyc = pandas.concat([cycle_table(ds) for ds in dsets], ignore_index=True)
    steps = pandas.concat([step_table(ds) for ds in dsets], ignore_index=True)
    if not len(cyc):
        raise ValueError("no cycles in the data")
    cyc.insert(0, "n", np.arange(1, len(cyc) + 1))
    qd = cyc["q_dis_Ah"].to_numpy(float)
    full = qd > 0.5 * np.nanmax(qd) if np.nanmax(qd) > 0 else np.zeros(len(qd), bool)
    r["headline"].append("%d cycle(s) in %d data set(s)" % (len(cyc), len(dsets)))
    if full.any():
        # Fade is only meaningful between cycles discharged at the same current:
        # use the largest group of full cycles with one discharge current.
        idis = np.abs(cyc["I_dis_mA"].to_numpy(float))
        groups = _group_currents(np.where(np.isfinite(idis), idis, 0.0), tol=0.05)
        groups = [[k for k in g if full[k]] for g in groups]
        best = max(groups, key=len) if groups else []
        first = qd[full][0]
        if len(best) >= 2:
            best = sorted(best)
            a, b = qd[best[0]], qd[best[-1]]
            r["headline"].append("Discharge capacity at %.3g mA: first %s, last %s "
                                 "(%.1f %% retained, %d cycles)" % (
                                     idis[best[0]], _fmt_q(a), _fmt_q(b), 100.0 * b / a,
                                     len(best)))
            if len(best) >= 3:
                n = cyc["n"].to_numpy(float)[best]
                slope = np.polyfit(n, qd[best], 1)[0]
                r["headline"].append("Fade: %.3g %% per 100 cycles (straight-line fit)"
                                     % (-100.0 * slope * 100.0 / a))
        else:
            r["headline"].append("Discharge capacity %s to %s (no two full cycles at the "
                                 "same current, so no fade)" % (_fmt_q(np.nanmin(qd[full])),
                                                                _fmt_q(np.nanmax(qd[full]))))
        if len({round(x, 1) for x in idis[full] if np.isfinite(x)}) > 1:
            r["notes"].append("Cycles were discharged at different currents; fade is "
                              "computed only within one current.")
        rated = next((ds.capacity_Ah for ds in dsets if ds.capacity_Ah), None)
        if rated:
            r["headline"].append("Rated %s: first full cycle gives %.1f %% of it"
                                 % (_fmt_q(rated), 100.0 * first / rated))
    ce = cyc["coulombic_eff_pct"].dropna()
    if len(ce):
        r["headline"].append("Coulombic efficiency: mean %.3f %%, min %.3f %% (%d cycles "
                             "with charge and discharge)" % (ce.mean(), ce.min(), len(ce)))
    ee = cyc["energy_eff_pct"].dropna()
    if len(ee):
        r["headline"].append("Energy efficiency: mean %.2f %%" % ee.mean())
    r["notes"].append("Coulombic efficiency is discharge / charge capacity within one "
                      "cycle; cycles with only a charge or only a discharge have none.")
    r["tables"] += [("cycles", cyc), ("steps", steps)]
    r["plots"].append(plot_spec("Capacity per cycle", "cycle", "capacity (Ah)", [
        series("discharge", cyc["n"], cyc["q_dis_Ah"], "points"),
        series("charge", cyc["n"], cyc["q_chg_Ah"], "points")]))
    if len(ce):
        r["plots"].append(plot_spec("Coulombic efficiency", "cycle", "efficiency (%)", [
            series("coulombic", cyc["n"], cyc["coulombic_eff_pct"], "points"),
            series("energy", cyc["n"], cyc["energy_eff_pct"], "points")]))
    return r


def _limit_ended_cc(steps, direction):
    """Constant-current steps of one direction that ran to a voltage limit."""
    s = steps[steps["kind"] == direction]
    if not len(s):
        return s
    by_mode = s["mode"].str.lower().str.contains("until v")
    if by_mode.any():
        return s[by_mode]
    q = s["q_dis_Ah" if direction == "discharge" else "q_chg_Ah"]
    return s[q >= 0.5 * q.max()]


def _group_currents(values, tol=0.1):
    """Cluster |currents| that differ by less than tol (relative)."""
    order = np.argsort(values)
    groups, cur = [], []
    for k in order:
        if cur and values[k] > values[cur[-1]] * (1 + tol) + 1e-6:
            groups.append(cur); cur = []
        cur.append(k)
    if cur:
        groups.append(cur)
    return groups


def an_rate(dsets, p):
    """Capacity against current (C-rate) from steps that ran to a voltage limit."""
    r = new_result("rate", "Rate capability")
    steps = pandas.concat([step_table(ds) for ds in dsets], ignore_index=True)
    rated, _src = _capacity(dsets, p)
    rows = []
    for direction, qcol in (("discharge", "q_dis_Ah"), ("charge", "q_chg_Ah")):
        s = _limit_ended_cc(steps, direction)
        if not len(s):
            continue
        cur = np.abs(s["I_mean_mA"].to_numpy(float))
        q = s[qcol].to_numpy(float)
        e = s["e_dis_Wh" if direction == "discharge" else "e_chg_Wh"].to_numpy(float)
        groups = _group_currents(cur)
        base = None
        for g in groups:
            i_m = float(np.mean(cur[g]))
            q_m = float(np.mean(q[g]))
            base = q_m if base is None else base
            rate = i_m / (rated * 1000.0) if rated else np.nan
            rows.append({"direction": direction,
                         "C_rate": rate, "C_label": _c_label(rate) if rated else "",
                         "I_mA": i_m, "steps": len(g), "q_mean_Ah": q_m,
                         "q_sd_Ah": float(np.std(q[g], ddof=1)) if len(g) > 1 else np.nan,
                         "retention_pct": 100.0 * q_m / base,
                         "V_avg_V": float(np.sum(e[g]) / np.sum(q[g])) if np.sum(q[g]) > 0 else np.nan})
    if not rows:
        raise ValueError("no constant-current steps that end on a voltage limit")
    tab = pandas.DataFrame(rows)
    for direction in ("discharge", "charge"):
        t = tab[tab["direction"] == direction]
        if len(t) >= 2:
            lo, hi = t.iloc[0], t.iloc[-1]
            r["headline"].append("%s: %s at %s is %.1f %% of %s at %s" % (
                direction.capitalize(), _fmt_q(hi["q_mean_Ah"]),
                hi["C_label"] or "%.3g mA" % hi["I_mA"], hi["retention_pct"],
                _fmt_q(lo["q_mean_Ah"]), lo["C_label"] or "%.3g mA" % lo["I_mA"]))
        elif len(t) == 1:
            r["headline"].append("%s: one current only (%.3g mA)" % (direction.capitalize(),
                                                                    t.iloc[0]["I_mA"]))
    if not rated:
        r["notes"].append("No rated capacity: C-rates are not given (set the cell's "
                          "capacity or the 'capacity' setting).")
    r["notes"].append("Counted: constant-current steps that end on a voltage limit. "
                      "A constant-voltage hold after a charge is not included.")
    r["tables"].append(("rate", tab))
    xs = "C_rate" if rated else "I_mA"
    r["plots"].append(plot_spec("Capacity against rate", "C-rate" if rated else "current (mA)",
                                "capacity (Ah)", [
        series(d, tab[tab["direction"] == d][xs], tab[tab["direction"] == d]["q_mean_Ah"],
               "points") for d in ("discharge", "charge")], xlog=True))
    return r


# ---- analyses: differential (cellpy) ----------------------------------------------

def _half_cycles(dsets, min_fraction):
    """(label, voltage, capacity, direction) for each constant-current charge or
    discharge step that moves at least min_fraction of the largest such step."""
    out = []
    for ds in dsets:
        st = step_table(ds)
        st = st[st["kind"].isin(["charge", "discharge"])]
        if not len(st):
            continue
        qmax = max(st["q_chg_Ah"].max(), st["q_dis_Ah"].max())
        for _, s in st.iterrows():
            d = s["kind"]
            q_step = s["q_chg_Ah"] if d == "charge" else s["q_dis_Ah"]
            if q_step < min_fraction * qmax or s["rows"] < 20:
                continue
            seg = ds.raw.iloc[int(s["row_first"]):int(s["row_last"]) + 1]
            col = "q_chg_Ah" if d == "charge" else "q_dis_Ah"
            q = seg[col].to_numpy(float) - seg[col].iloc[0]
            v = seg["voltage_V"].to_numpy(float)
            lbl = "%s%s c%d %s" % (ds.name + " " if len(dsets) > 1 else "",
                                   s["cycle_name"], s["cycle"], d)
            out.append((lbl, v, q, d, abs(float(s["I_mean_mA"]))))
    return out


def _peaks(x, y, n=4):
    from scipy.signal import find_peaks
    y = np.abs(np.asarray(y, float))
    if y.size < 5 or not np.isfinite(y).any():
        return []
    k, props = find_peaks(y, prominence=0.05 * np.nanmax(y))
    k = k[np.argsort(-y[k])][:n]
    return sorted((float(x[j]), float(y[j])) for j in k)


def an_ica(dsets, p):
    """dQ/dV and dV/dQ with cellpy, and the dQ/dV peaks of every curve."""
    if ica is None:
        raise RuntimeError("dQ/dV and dV/dQ need cellpy 2.1 or newer (pip install cellpy)")
    r = new_result("ica", "dQ/dV and dV/dQ")
    direction = str(p.get("direction") or "both")
    halves = _half_cycles(dsets, _num_param(p, "min_fraction", 0.3))
    if direction != "both":
        halves = [h for h in halves if h[3] == direction]
    if not halves:
        raise ValueError("no constant-current charge or discharge long enough")
    nmax = int(_num_param(p, "max_curves", 40))
    if len(halves) > nmax:
        pick = np.unique(np.linspace(0, len(halves) - 1, nmax).round().astype(int))
        r["notes"].append("%d curves found; %d evenly spaced ones are shown"
                          % (len(halves), len(pick)))
        halves = [halves[k] for k in pick]
    opts = {"voltage_resolution": _num_param(p, "voltage_resolution", 0.005),
            "voltage_fwhm": _num_param(p, "voltage_fwhm", 0.01)}
    ic_frames, dv_frames, peaks, s_ic, s_dv = [], [], [], [], []
    cur_of = {}
    for lbl, v, q, d, i_m in halves:
        cur_of[lbl] = i_m
        try:
            f = ica.dqdv((v, q), direction=d, **opts)
            g = ica.dvdq((v, q), direction=d)
        except Exception as exc:
            r["notes"].append("%s: %s" % (lbl, exc))
            continue
        f = f.assign(curve=lbl); g = g.assign(curve=lbl)
        ic_frames.append(f); dv_frames.append(g)
        s_ic.append(series(lbl, f["voltage"], f["dqdv"]))
        s_dv.append(series(lbl, g["capacity"], g["dvdq"]))
        for k, (pv, ph) in enumerate(_peaks(f["voltage"].to_numpy(), f["dqdv"].to_numpy())):
            peaks.append({"curve": lbl, "direction": d, "peak": k + 1,
                          "voltage_V": pv, "height_Ah_per_V": ph})
    if not ic_frames:
        raise ValueError("cellpy could not transform any curve (see notes)")
    pk = pandas.DataFrame(peaks)
    r["headline"].append("%d curve(s); settings: voltage step %g V, smoothing FWHM %g V"
                         % (len(ic_frames), opts["voltage_resolution"], opts["voltage_fwhm"]))
    for d in ("discharge", "charge"):
        dpk = pk[pk["direction"] == d] if len(pk) else pk
        if len(dpk) and dpk["curve"].nunique() >= 2:
            curves = list(dict.fromkeys(dpk["curve"]))
            a = dpk[dpk["curve"] == curves[0]].sort_values("height_Ah_per_V").iloc[-1]
            b = dpk[dpk["curve"] == curves[-1]].sort_values("height_Ah_per_V").iloc[-1]
            r["headline"].append("%s: main peak %.4f V -> %.4f V (%+.1f mV), height %+.1f %% "
                                 "(first to last curve)"
                                 % (d.capitalize(), a["voltage_V"], b["voltage_V"],
                                    1000 * (b["voltage_V"] - a["voltage_V"]),
                                    100 * (b["height_Ah_per_V"] / a["height_Ah_per_V"] - 1)))
            i1, i2 = cur_of.get(curves[0], 0), cur_of.get(curves[-1], 0)
            if min(i1, i2) > 0 and max(i1, i2) / min(i1, i2) > 1.1:
                r["notes"].append("%s: the first and last curves were measured at different "
                                  "currents (%.3g and %.3g mA), so the peak shift includes "
                                  "polarisation, not only ageing." % (d.capitalize(), i1, i2))
    r["notes"].append("Computed by cellpy.ica %s on each constant-current step; dQ/dV is "
                      "area-normalised to the step's capacity (Ah/V)."
                      % getattr(cellpy, "__version__", ""))
    r["tables"] += [("peaks", pk), ("dqdv", pandas.concat(ic_frames, ignore_index=True)),
                    ("dvdq", pandas.concat(dv_frames, ignore_index=True))]
    r["plots"].append(plot_spec("dQ/dV", "voltage (V)", "dQ/dV (Ah/V)", s_ic))
    r["plots"].append(plot_spec("dV/dQ", "capacity (Ah)", "dV/dQ (V/Ah)", s_dv))
    return r


# ---- analyses: pulses and relaxation -----------------------------------------

def _soc_for(dsets, ds, p):
    q, _src = _capacity(dsets, p)
    return soc_trace(ds, q, p.get("soc_start_pct"))


def an_pulse(dsets, p):
    """Resistance from short current pulses that follow a rest (HPPC, DCIR)."""
    r = new_result("pulse", "Pulse resistance (DCIR / HPPC)")
    max_s = _num_param(p, "max_pulse_s", 60.0)
    min_rest = _num_param(p, "min_rest_s", 10.0)
    rows = []
    for ds in dsets:
        st = step_table(ds)
        soc = _soc_for(dsets, ds, p)
        for k in range(1, len(st)):
            s, b = st.iloc[k], st.iloc[k - 1]
            if s["kind"] not in ("charge", "discharge") or s["duration_s"] > max_s:
                continue
            if b["kind"] not in ("rest", "open circuit") or b["duration_s"] < min_rest:
                continue
            seg = ds.raw.iloc[int(s["row_first"]):int(s["row_last"]) + 1]
            di = (s["I_mean_mA"] - b["I_mean_mA"]) / 1000.0
            if abs(di) < 1e-6:
                continue
            v0 = s["V_before_V"]
            row = {"dataset": ds.name, "cycle": s["cycle"], "cycle_name": s["cycle_name"],
                   "step": s["step"], "direction": s["kind"], "I_mA": s["I_mean_mA"],
                   "duration_s": s["duration_s"], "V_rest_V": v0,
                   "first_sample_after_s": s["dt_before_s"],
                   "R_first_ohm": (seg["voltage_V"].iloc[0] - v0) / di,
                   "R_end_ohm": (seg["voltage_V"].iloc[-1] - v0) / di,
                   "SOC_pct": 100.0 * soc[int(s["row_first"])] if soc is not None else np.nan}
            if k + 1 < len(st) and st.iloc[k + 1]["kind"] in ("rest", "open circuit"):
                a = st.iloc[k + 1]
                row["R_recovery_ohm"] = (seg["voltage_V"].iloc[-1] - a["V_start_V"]) / di
            rows.append(row)
    if not rows:
        raise ValueError("no pulses found (a charge or discharge of at most %g s right "
                         "after a rest of at least %g s)" % (max_s, min_rest))
    tab = pandas.DataFrame(rows)
    for d in ("discharge", "charge"):
        t = tab[tab["direction"] == d]
        if len(t):
            r["headline"].append("%s pulses: %d, R at first sample median %.4g ohm, at end "
                                 "of pulse median %.4g ohm" % (d.capitalize(), len(t),
                                 t["R_first_ohm"].median(), t["R_end_ohm"].median()))
    dt1 = tab["first_sample_after_s"].median()
    r["headline"].append("First sample of a pulse: median %.2f s after the rest's last" % dt1)
    if dt1 > 1.5:
        r["notes"].append("The first logged sample comes %.1f s into the pulse, so "
                          "'R_first' includes relaxation, not only the ohmic resistance. "
                          "Log at 1 s or faster for pulse tests." % dt1)
    r["notes"].append("R = (V - V_rest) / (I_pulse - I_rest); V_rest is the last sample "
                      "of the rest before the pulse.")
    if tab["SOC_pct"].isna().all():
        r["notes"].append("No capacity known, so no SOC (set the cell's capacity).")
    else:
        r["notes"].append(_soc_note(p))
    r["tables"].append(("pulses", tab))
    xs = "SOC_pct" if not tab["SOC_pct"].isna().all() else None
    x_of = (lambda t: t[xs]) if xs else (lambda t: np.arange(len(t)))
    r["plots"].append(plot_spec("Pulse resistance", "SOC (%)" if xs else "pulse",
                                "resistance (ohm)", [
        series("%s, first sample" % d, x_of(tab[tab["direction"] == d]),
               tab[tab["direction"] == d]["R_first_ohm"], "points")
        for d in ("discharge", "charge")] + [
        series("%s, end of pulse" % d, x_of(tab[tab["direction"] == d]),
               tab[tab["direction"] == d]["R_end_ohm"], "points")
        for d in ("discharge", "charge")]))
    return r


def _soc_note(p):
    if p.get("soc_start_pct") not in (None, ""):
        return "SOC counted from %s %% at the start of the data set." % p.get("soc_start_pct")
    return ("SOC counted from 100 % at the point of the data set with the most charge "
            "in the cell (set 'SOC at start' if the test does not begin full).")


def an_gitt(dsets, p):
    """GITT: every current pulse followed by a long rest (titration)."""
    r = new_result("gitt", "GITT")
    min_pulse = _num_param(p, "min_pulse_s", 60.0)
    min_rest = _num_param(p, "min_rest_s", 300.0)
    L_um = _num_param(p, "diffusion_length_um", None)
    rows = []
    for ds in dsets:
        st = step_table(ds)
        soc = _soc_for(dsets, ds, p)
        for k in range(len(st) - 1):
            s, a = st.iloc[k], st.iloc[k + 1]
            if s["kind"] not in ("charge", "discharge") or s["duration_s"] < min_pulse:
                continue
            if a["kind"] not in ("rest", "open circuit") or a["duration_s"] < min_rest:
                continue
            seg = ds.raw.iloc[int(s["row_first"]):int(s["row_last"]) + 1]
            rest = ds.raw.iloc[int(a["row_first"]):int(a["row_last"]) + 1]
            before_rest = k > 0 and st.iloc[k - 1]["kind"] in ("rest", "open circuit")
            e0 = s["V_before_V"] if before_rest else np.nan
            v1, vt = seg["voltage_V"].iloc[0], seg["voltage_V"].iloc[-1]
            e_rel = rest["voltage_V"].iloc[-1]
            tau = s["duration_s"]
            dEt = vt - v1
            dEs = e_rel - e0
            # straight-line check of V against sqrt(t) during the pulse
            ts = np.sqrt(np.maximum(seg["time_s"].to_numpy(float) - seg["time_s"].iloc[0], 0))
            vs = seg["voltage_V"].to_numpy(float)
            r2 = np.nan
            if len(ts) > 3 and np.ptp(ts) > 0:
                c = np.corrcoef(ts[1:], vs[1:])[0, 1]
                r2 = c * c
            tail = rest[rest["time_s"] >= rest["time_s"].iloc[-1] - min(600.0, 0.2 * a["duration_s"])]
            slope, slope_se = _slope_mV_per_h(tail["time_s"], tail["voltage_V"])
            row = {"dataset": ds.name, "cycle": s["cycle"], "step": s["step"],
                   "direction": s["kind"], "I_mA": s["I_mean_mA"], "tau_s": tau,
                   "E0_V": e0, "V_pulse_start_V": v1, "V_pulse_end_V": vt,
                   "E_relaxed_V": e_rel, "dEs_V": dEs, "dEt_V": dEt,
                   "IR_drop_V": v1 - e0, "sqrt_t_R2": r2,
                   "rest_end_slope_mV_per_h": slope, "slope_se_mV_per_h": slope_se,
                   "SOC_pct": 100.0 * soc[int(a["row_last"])] if soc is not None else np.nan}
            if L_um and np.isfinite(dEs) and abs(dEt) > 0:
                L_cm = L_um * 1e-4
                row["D_cm2_per_s"] = 4.0 * L_cm ** 2 / (np.pi * tau) * (dEs / dEt) ** 2
            rows.append(row)
    if not rows:
        raise ValueError("no titrations found (a charge or discharge of at least %g s "
                         "followed by a rest of at least %g s)" % (min_pulse, min_rest))
    tab = pandas.DataFrame(rows)
    r["headline"].append("%d titration(s); relaxed voltage %.4f to %.4f V"
                         % (len(tab), tab["E_relaxed_V"].min(), tab["E_relaxed_V"].max()))
    drift = sum(_drifting(a_, b_) for a_, b_ in zip(tab["rest_end_slope_mV_per_h"],
                                                     tab["slope_se_mV_per_h"]))
    if drift:
        r["headline"].append("%d rest(s) still drifting more than 1 mV/h at the end - the "
                             "relaxed voltage is not yet the OCV there" % drift)
    else:
        r["headline"].append("Every rest ends with drift below 1 mV/h (or within its noise)")
    if "D_cm2_per_s" in tab and tab["D_cm2_per_s"].notna().any():
        r["headline"].append("Diffusion coefficient: median %.3g cm2/s (L = %g um)"
                             % (tab["D_cm2_per_s"].median(), L_um))
        r["notes"].append("D = 4 L^2 / (pi tau) (dEs / dEt)^2 (Weppner and Huggins), valid "
                          "for tau << L^2 / D and V linear in sqrt(t) during the pulse "
                          "(see sqrt_t_R2).")
    else:
        r["notes"].append("Set 'diffusion length' (particle radius, um) to compute a "
                          "diffusion coefficient. It is not estimated here.")
    r["notes"].append(_soc_note(p))
    r["tables"].append(("titrations", tab))
    x = tab["SOC_pct"] if tab["SOC_pct"].notna().any() else np.arange(len(tab))
    xl = "SOC (%)" if tab["SOC_pct"].notna().any() else "titration"
    r["plots"].append(plot_spec("Relaxed voltage (pseudo-OCV)", xl, "voltage (V)", [
        series(d, x[tab["direction"] == d], tab[tab["direction"] == d]["E_relaxed_V"], "points")
        for d in ("discharge", "charge")]))
    if "D_cm2_per_s" in tab and tab["D_cm2_per_s"].notna().any():
        r["plots"].append(plot_spec("Diffusion coefficient", xl, "D (cm2/s)", [
            series(d, x[tab["direction"] == d], tab[tab["direction"] == d]["D_cm2_per_s"],
                   "points") for d in ("discharge", "charge")], ylog=True))
    return r


def an_relax(dsets, p):
    """How the voltage relaxes in every long rest: time constant, final drift."""
    from scipy.optimize import curve_fit
    r = new_result("relax", "Relaxation")
    min_rest = _num_param(p, "min_rest_s", 600.0)
    window = _num_param(p, "window_s", 600.0)
    rows = []
    for ds in dsets:
        st = step_table(ds)
        for k in range(len(st)):
            s = st.iloc[k]
            if s["kind"] not in ("rest", "open circuit") or s["duration_s"] < min_rest:
                continue
            seg = ds.raw.iloc[int(s["row_first"]):int(s["row_last"]) + 1]
            t = seg["time_s"].to_numpy(float) - seg["time_s"].iloc[0]
            v = seg["voltage_V"].to_numpy(float)
            tail = t >= t[-1] - window
            slope, slope_se = _slope_mV_per_h(t[tail], v[tail])
            row = {"dataset": ds.name, "cycle": s["cycle"], "cycle_name": s["cycle_name"],
                   "step": s["step"], "after": st.iloc[k - 1]["kind"] if k else "",
                   "duration_s": s["duration_s"], "V_start_V": v[0], "V_end_V": v[-1],
                   "dV_mV": 1000 * (v[-1] - v[0]), "end_slope_mV_per_h": slope,
                   "slope_se_mV_per_h": slope_se,
                   "tau_s": np.nan, "V_inf_V": np.nan, "fit_rms_mV": np.nan}
            if len(t) >= 6 and np.ptp(v) > 1e-4:
                try:
                    f = lambda tt, vi, a, tau: vi + a * np.exp(-tt / tau)
                    popt, _ = curve_fit(f, t, v, p0=(v[-1], v[0] - v[-1], max(t[-1] / 5, 1.0)),
                                        bounds=([-np.inf, -np.inf, 1e-3], [np.inf, np.inf, 1e7]),
                                        maxfev=5000)
                    row["V_inf_V"], row["tau_s"] = popt[0], popt[2]
                    row["fit_rms_mV"] = 1000 * np.sqrt(np.mean((f(t, *popt) - v) ** 2))
                except Exception:
                    pass
            rows.append(row)
    if not rows:
        raise ValueError("no rest of at least %g s" % min_rest)
    tab = pandas.DataFrame(rows)
    drifting = sum(_drifting(a_, b_) for a_, b_ in zip(tab["end_slope_mV_per_h"],
                                                        tab["slope_se_mV_per_h"]))
    r["headline"].append("%d rest(s); final drift median %.3g mV/h (over the last %g s)"
                         % (len(tab), tab["end_slope_mV_per_h"].abs().median(), window))
    r["headline"].append("%d of %d still drift more than 1 mV/h at the end (beyond "
                         "3 standard errors of the slope)" % (drifting, len(tab)))
    if tab["tau_s"].notna().any():
        r["headline"].append("Single-exponential time constant: median %s"
                             % _fmt_t(tab["tau_s"].median()))
    r["notes"].append("Fit: V(t) = V_inf + A exp(-t / tau). One exponential rarely fits a "
                      "whole rest; fit_rms_mV shows how well it does.")
    r["tables"].append(("rests", tab))
    r["plots"].append(plot_spec("Drift at the end of each rest", "rest",
                                "|dV/dt| (mV/h)", [series("end of rest", np.arange(1, len(tab) + 1),
                                tab["end_slope_mV_per_h"].abs(), "points")], ylog=True))
    return r


# ---- analyses: the instrument -----------------------------------------------------

def _protocol_step(ds, cycle, step):
    try:
        return ds.protocol["cycles"][int(cycle) - 1]["steps"][int(step) - 1]
    except Exception:
        return None


def _step_from_text(mode, config):
    """Set point of a step from the Step_Mode / Step_Config text MYSTATLab writes
    in every row (for data without a protocol.json)."""
    m_ = (mode or "").lower()
    num = lambda pat: (lambda mm: float(mm.group(1)) if mm else None)(re.search(pat, config or ""))
    if m_.startswith("open circuit"):
        return {"mode": MODE_OPEN_CIRCUIT}
    if m_.startswith("gs") and "waveform" not in m_:
        i = num(r"\bI=([-+\d.eE]+)mA")
        if i is None:
            return None
        st = {"mode": 3 if "until v" in m_ else 2, "value": i}
        rm = re.search(r"ramp:([-+\d.eE]+)->([-+\d.eE]+)mA@([-+\d.eE]+)/s", config or "")
        if rm:
            st.update(acclimate=True, acclimate_start=float(rm.group(1)),
                      acclimate_rate=float(rm.group(3)))
        return st
    if m_.startswith("ps") and "waveform" not in m_:
        v = num(r"\bV=([-+\d.eE]+)V")
        return None if v is None else {"mode": 1 if "until i" in m_ else 0, "value": v}
    if m_.startswith("auto-i"):
        v = num(r"Vtgt=([-+\d.eE]+)V")
        return None if v is None else {"mode": 4, "value": v}
    return None


def an_accuracy(dsets, p):
    """How closely the MYSTAT held each step's set current or voltage."""
    r = new_result("accuracy", "Control accuracy and noise")
    settle = _num_param(p, "settle_s", 2.0)
    rows = []
    for ds in dsets:
        if not ds.protocol:
            r["notes"].append("%s: no protocol.json; set points read from the step text "
                              "in the CSV rows" % ds.name)
        st = step_table(ds)
        for _, s in st.iterrows():
            sp = _protocol_step(ds, s["cycle"], s["step"]) if ds.protocol else \
                _step_from_text(s["mode"], ds.raw["config"].iat[int(s["row_first"])])
            if not sp or "mode" not in sp:
                continue
            m = int(sp["mode"])
            seg = ds.raw.iloc[int(s["row_first"]):int(s["row_last"]) + 1]
            t = seg["time_s"].to_numpy(float) - seg["time_s"].iloc[0] + (
                s["dt_before_s"] if np.isfinite(s["dt_before_s"]) else 0.0)
            skip = settle
            if m in (2, 3) and sp.get("acclimate"):
                rate = float(sp.get("acclimate_rate") or 0) or 1e9
                skip += abs(float(sp["value"]) - float(sp.get("acclimate_start", 0))) / rate
            keep = t >= skip
            if keep.sum() < 3:
                continue
            if m in (2, 3):
                what, unit, target = "current", "mA", float(sp["value"])
                meas = seg["current_mA"].to_numpy(float)[keep]
            elif m in (0, 1, 4):
                what, unit, target = "voltage", "mV", float(sp["value"]) * 1000.0
                meas = seg["voltage_V"].to_numpy(float)[keep] * 1000.0
            elif m == MODE_OPEN_CIRCUIT:
                what, unit, target = "current (cell off)", "mA", 0.0
                meas = seg["current_mA"].to_numpy(float)[keep]
            else:
                continue
            err = meas - target
            rows.append({"dataset": ds.name, "cycle": s["cycle"], "step": s["step"],
                         "mode": CUSTOM_MODE_NAMES[m] if m < len(CUSTOM_MODE_NAMES) else m,
                         "quantity": what, "unit": unit, "set_point": target,
                         "mean": float(meas.mean()), "error_mean": float(err.mean()),
                         "error_sd": float(err.std(ddof=1)) if err.size > 1 else np.nan,
                         "error_max_abs": float(np.abs(err).max()), "samples": int(err.size),
                         "error_pct_of_set": 100.0 * float(err.mean()) / target
                         if abs(target) > 1e-9 else np.nan})
    if not rows:
        raise ValueError("no steps with a set current or voltage")
    tab = pandas.DataFrame(rows)
    gs = tab[(tab["quantity"] == "current") & (tab["set_point"].abs() > 1e-9)]
    rest = tab[(tab["quantity"] == "current") & (tab["set_point"].abs() <= 1e-9)]
    ps = tab[tab["quantity"] == "voltage"]
    oc = tab[tab["quantity"] == "current (cell off)"]
    if len(gs):
        r["headline"].append("Set currents (%d steps): median |error| %.4g mA (%.3g %% of set "
                             "point), noise (sd) median %.3g mA"
                             % (len(gs), gs["error_mean"].abs().median(),
                                gs["error_pct_of_set"].abs().median(), gs["error_sd"].median()))
        w = gs.loc[gs["error_pct_of_set"].abs().idxmax()]
        if abs(w["error_pct_of_set"]) > 1.0:
            r["headline"].append("NOT HELD: %s cycle %d step %d set %.4g mA, measured %.4g mA on "
                                 "average (%+.1f %%)" % (w["dataset"], w["cycle"], w["step"],
                                                         w["set_point"], w["mean"],
                                                         w["error_pct_of_set"]))
    if len(rest):
        r["headline"].append("0 mA rests (%d): mean %.3g mA, noise (sd) median %.3g mA"
                             % (len(rest), rest["error_mean"].mean(), rest["error_sd"].median()))
    if len(ps):
        r["headline"].append("Held voltages (%d steps): median |error| %.3g mV, noise (sd) "
                             "median %.3g mV" % (len(ps), ps["error_mean"].abs().median(),
                                                 ps["error_sd"].median()))
        w = ps.loc[ps["error_mean"].abs().idxmax()]
        if abs(w["error_mean"]) > 10.0:
            r["headline"].append("NOT HELD: %s cycle %d step %d (%s) set %.4g V, measured %.4g V "
                                 "on average" % (w["dataset"], w["cycle"], w["step"], w["mode"],
                                                 w["set_point"] / 1000.0, w["mean"] / 1000.0))
    if len(oc):
        r["headline"].append("Cell off (%d steps): current reads %.3g mA on average"
                             % (len(oc), oc["error_mean"].mean()))
    r["notes"].append("This compares the MYSTAT's own readings with its set points: it "
                      "measures control error and noise, not absolute accuracy. For that, "
                      "measure the same steps with a calibrated meter.")
    r["notes"].append("The first %g s of each step are left out (settling)." % settle)
    r["tables"].append(("steps", tab))
    if len(gs):
        r["plots"].append(plot_spec("Current error against set point", "set current (mA)",
                                    "mean error (mA)", [series("steps", gs["set_point"],
                                    gs["error_mean"], "points")]))
    return r

# ---- ESC models: files ---------------------------------------------------------
#
# A model file is JSON:
#   {"kind": "MYSTATLab ESC model", "version": 1, "name", "cell_id", "created",
#    "temperatures_C", "fitted_on": [data sources], "ocv": {...},
#    "dyn": {...} or null, "info": {...}}
# "ocv" and "dyn" hold the fields of Plett's ESC toolbox (OCV0, OCVrel, SOC,
# ... and etaParam, QParam, GParam, M0Param, MParam, R0Param, RCParam, RParam),
# so export_model_mat() writes a .mat file his MATLAB code can load.
# Models of a library cell are kept in cells/<cell>/models/.

ESC_MODEL_KIND = "MYSTATLab ESC model"


def models_dir(cell_folder, create=False):
    d = os.path.join(cell_folder, MODELS_DIRNAME)
    if create:
        os.makedirs(d, exist_ok=True)
    return d


def make_model(ocv, dyn=None, cell_id="", name="", fitted_on=(), info=None,
               temperatures=()):
    return {"kind": ESC_MODEL_KIND, "version": 1, "name": name or "ESC model",
            "cell_id": cell_id, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "temperatures_C": [float(t) for t in temperatures],
            "fitted_on": [str(f) for f in fitted_on], "ocv": ocv, "dyn": dyn,
            "info": info or {}, "MYSTATLab": mystatlab_version()}


def load_model(path):
    """A model file, or an older modelocv.json (OCV only) from a run's analysis."""
    m = _read_json(path)
    if not isinstance(m, dict):
        raise ValueError("%s is not a model file" % path)
    if _kind(m) == ESC_MODEL_KIND:
        m["kind"] = ESC_MODEL_KIND
        m["_path"] = path
        return m
    if "OCV0" in m and "SOC0" in m:          # modelocv.json written by older MYSTATLab
        out = make_model(m, None, name="OCV model (%s)" % os.path.basename(
            os.path.dirname(os.path.dirname(path))), fitted_on=[path])
        out["_path"] = path
        return out
    raise ValueError("%s is not an ESC model" % path)


def save_model(model, path):
    m = {k: v for k, v in model.items() if not k.startswith("_")}
    with open(path, "w") as f:
        json.dump(m, f, indent=1, default=float)
    model["_path"] = path
    return path


def list_cell_models(cell_folder):
    """[(path, model)] for a cell folder, newest first: its models folder, then
    any modelocv.json left in its runs by older versions."""
    out = []
    if not cell_folder or not os.path.isdir(cell_folder):
        return out
    for f in sorted(glob.glob(os.path.join(models_dir(cell_folder), "*.json")),
                    key=os.path.getmtime, reverse=True):
        try:
            out.append((f, load_model(f)))
        except Exception:
            pass
    for run in sorted(glob.glob(os.path.join(cell_folder, "runs", "*")), reverse=True):
        f = os.path.join(run, ANALYSIS_DIRNAME, "modelocv.json")
        if os.path.isfile(f):
            try:
                out.append((f, load_model(f)))
            except Exception:
                pass
    return out


def store_model(model, cell_folder, out_dir=None):
    """Save a new model to the cell's models folder (and a copy in out_dir)."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    fname = "%s_%s.json" % (_sanitize_name(model.get("name", "model")), stamp)
    paths = []
    if out_dir:
        paths.append(save_model(model, os.path.join(out_dir, fname)))
    if cell_folder:
        try:
            paths.append(save_model(model, os.path.join(models_dir(cell_folder, create=True),
                                                        fname)))
        except Exception as exc:
            _logger.warning("could not store the model in %s: %s", cell_folder, exc)
    return paths


def export_model_mat(model, path):
    """The model as a MATLAB struct 'model' with Plett's ESC field names."""
    from scipy.io import savemat
    s = {}
    for part in ("ocv", "dyn"):
        for k, v in (model.get(part) or {}).items():
            if v is None or isinstance(v, (dict, str)):
                continue
            s[k] = np.asarray(v, dtype=float)
    s["name"] = str(model.get("name", ""))
    savemat(path, {"model": s})
    return path


def _model_temp_index(model, temp):
    temps = (model.get("dyn") or {}).get("temps") or [25.0]
    temps = np.asarray(temps, float)
    return int(np.argmin(np.abs(temps - float(temp))))


def model_params(model, temp=25.0):
    """The dynamic parameters at the model temperature nearest to temp."""
    dyn = model.get("dyn")
    if not dyn:
        raise ValueError("the model has no dynamic part (fit a Dynamic test first)")
    k = _model_temp_index(model, temp)
    g = lambda key: np.atleast_1d(np.asarray(dyn[key], float))[k]
    return {"Q": float(g("QParam")), "eta": float(g("etaParam")), "R0": float(g("R0Param")),
            "R": np.atleast_1d(np.asarray(dyn["RParam"], float)[k]),
            "tau": np.atleast_1d(np.asarray(dyn["RCParam"], float)[k]),
            "G": float(g("GParam")), "M": float(g("MParam")), "M0": float(g("M0Param"))}


def _ocv_obj(model):
    o = model["ocv"]
    return _EscModelOcv(o['OCV0'], o['OCVrel'], o['SOC'], o['OCV'], o['SOC0'],
                        o['SOCrel'], o['OCVeta'], o['OCVQ'])


def ocv_of_soc(model, soc, temp=25.0):
    return OCVfromSOCtemp(np.asarray(soc, float), float(temp), _ocv_obj(model))


def soc_of_ocv(model, v, temp=25.0):
    """Inverse of the OCV curve (for a rested voltage)."""
    z = np.linspace(-0.05, 1.05, 2201)
    ocv = ocv_of_soc(model, z, temp)
    order = np.argsort(ocv)
    return float(np.interp(float(v), ocv[order], z[order]))


# ---- ESC fits from data sets ---------------------------------------------------

def _norm_name(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def _find_roles(dsets, prefix, roles, p):
    """{role: (data set, cycle)} from a 'cycles' setting (e.g. 'S1=1, S2=2')
    or from cycle names such as 'OCV S1'."""
    out = {}
    spec = str(p.get("cycles") or "").strip()
    if spec:
        for part in re.split(r"[,;]", spec):
            if "=" not in part:
                raise ValueError("write the cycles as S1=1, S2=2, ... (got '%s')" % part)
            role, num = [x.strip() for x in part.split("=", 1)]
            role = role.upper()
            num = int(num)
            for ds in dsets:
                if num in [c for c, _n in ds.cycles]:
                    out[role] = (ds, num)
                    break
            else:
                raise ValueError("no cycle %d in the data" % num)
    else:
        for ds in dsets:
            for c, name in ds.cycles:
                n = _norm_name(name)
                for role in roles:
                    if n == _norm_name(prefix + " " + role) and role not in out:
                        out[role] = (ds, c)
    missing = [r_ for r_ in roles if r_ not in out]
    if missing:
        raise ValueError("cycles %s not found: name them '%s %s' (as MYSTATLab's builder "
                         "does) or set 'cycles', e.g. %s"
                         % (", ".join(missing), prefix, missing[0],
                            ", ".join("%s=%d" % (r_, k + 1) for k, r_ in enumerate(roles))))
    return out


def _esc_frame(ds, cycle, main=None):
    """One cycle in the column layout of MYSTATLab CSVs, for the ESC code.

    main = 'discharge' or 'charge' renumbers the steps so the longest such
    constant-current step is step 2 (the slow sweep the OCV fit reads), with
    1 before it and 3 after it."""
    d = ds.cycle(cycle)
    f = pandas.DataFrame({"Test_Time(s)": d["test_time_s"].to_numpy(float),
                          "Step_Index": d["step"].to_numpy(int),
                          "Current(mA)": d["current_mA"].to_numpy(float),
                          "Voltage(V)": d["voltage_V"].to_numpy(float),
                          "Charge_Capacity(Ah)": d["q_chg_Ah"].to_numpy(float),
                          "Discharge_Capacity(Ah)": d["q_dis_Ah"].to_numpy(float)})
    if main:
        st = step_table(Dataset("x", d.reset_index(drop=True), cell=ds.cell))
        cand = st[st["kind"] == main]
        if not len(cand):
            raise ValueError("cycle %d has no constant-current %s" % (cycle, main))
        best = cand.loc[(cand["q_dis_Ah"] if main == "discharge" else cand["q_chg_Ah"]).idxmax()]
        a, b = int(best["row_first"]), int(best["row_last"])
        if a == 0 or b == len(f) - 1:
            raise ValueError("cycle %d: the slow %s needs a rest before and after it"
                             % (cycle, main))
        idx = np.arange(len(f))
        f["Step_Index"] = np.where(idx < a, 1, np.where(idx <= b, 2, 3))
    return f


def _temps_from(dsets, p, keys):
    meta = {}
    for ds in dsets:
        meta.update(ds.meta.get("script_temperatures_C") or {})
    t_test = _num_param(p, "temp_test_C", None)
    t_ref = _num_param(p, "temp_ref_C", None)
    if t_test is None:
        t_test = float(meta.get(keys[0], 25.0) or 25.0)
    if t_ref is None:
        t_ref = float(meta.get(keys[1], t_test) or t_test)
    return t_test, t_ref


def _cell_window(dsets, frames):
    for ds in dsets:
        try:
            lo, hi = float(ds.cell.get("vmin")), float(ds.cell.get("vmax"))
            if hi > lo:
                return lo, hi, "the cell's limits"
        except (TypeError, ValueError):
            pass
    v = pandas.concat([f["Voltage(V)"] for f in frames])
    return float(v.min()) - 0.05, float(v.max()) + 0.05, "the measured range +/- 50 mV"


def an_esc_ocv(dsets, p):
    """Plett's OCV model from the four OCV scripts (S1-S4)."""
    r = new_result("esc_ocv", "ESC model: OCV")
    roles = _find_roles(dsets, "OCV", ["S1", "S2", "S3", "S4"], p)
    frames = [_esc_frame(*roles["S1"], main="discharge"), _esc_frame(*roles["S2"]),
              _esc_frame(*roles["S3"], main="charge"), _esc_frame(*roles["S4"])]
    t_test, t_ref = _temps_from(dsets, p, ("S1", "S2"))
    if abs(t_test - t_ref) > 1e-6:
        r["notes"].append("S1/S3 at %g C and S2/S4 at %g C: MYSTATLab fits one campaign, "
                          "so the model is for %g C only." % (t_test, t_ref, t_ref))
    lo, hi, wsrc = _cell_window(dsets, frames)
    model_ocv, info = esc_run_ocv({t_ref: frames}, [t_ref], lo, hi, t_ref=t_ref)
    branches = info.pop("branches", {})
    cid = next((ds.cell_id for ds in dsets if ds.cell_id), "")
    srcs = sorted({roles[k][0].source for k in roles})
    model = make_model(model_ocv, None, cell_id=cid, name="OCV %s" % (cid or "model"),
                       fitted_on=srcs, info=info, temperatures=[t_ref])
    r["models"].append(model)
    soc = np.asarray(model_ocv["SOC"], float)
    ocv = ocv_of_soc(model, soc, t_ref)
    r["headline"].append("Capacity Q = %s, coulombic efficiency eta = %.5f (at %g C)"
                         % (_fmt_q(info["Q_Ah"][0]), info["eta"][0], t_ref))
    r["headline"].append("OCV %.4f V at 0 %% to %.4f V at 100 %% SOC" % (ocv[0], ocv[-1]))
    r["notes"].append("SOC grid and inverse curve built over %.3f-%.3f V (%s)." % (lo, hi, wsrc))
    tab = pandas.DataFrame({"SOC": soc, "OCV_V": ocv})
    r["tables"] += [("ocv", tab), ("parameters", pandas.DataFrame(
        {"temperature_C": info["temperatures_C"], "eta": info["eta"], "Q_Ah": info["Q_Ah"]}))]
    sr = [series("OCV model", soc * 100, ocv)]
    for T, b in branches.items():
        sr.append(series("discharge (measured)", np.asarray(b["disZ"]) * 100, b["disV"]))
        sr.append(series("charge (measured)", np.asarray(b["chgZ"]) * 100, b["chgV"]))
    r["plots"].append(plot_spec("Open-circuit voltage", "SOC (%)", "voltage (V)", sr))
    return r


def _pick_model(dsets, p, need_dyn):
    path = str(p.get("model") or "").strip()
    if path:
        m = load_model(path)
    else:
        folder = next((ds.cell_folder for ds in dsets if ds.cell_folder), None)
        cid = next((ds.cell_id for ds in dsets if ds.cell_id), "")
        cands = [m for _f, m in list_cell_models(folder) if m.get("dyn") or not need_dyn]
        if not cands:
            raise ValueError("no %s model for cell '%s': fit one first or choose a model "
                             "file" % ("dynamic" if need_dyn else "OCV", cid or "?"))
        m = cands[0]
    if need_dyn and not m.get("dyn"):
        raise ValueError("model %s has no dynamic part" % m.get("name"))
    return m


def an_esc_dyn(dsets, p):
    """Plett's dynamic model (R0, RC pairs, hysteresis) from Dynamic S1-S3."""
    r = new_result("esc_dyn", "ESC model: dynamic")
    roles = _find_roles(dsets, "Dynamic", ["S1", "S2", "S3"], p)
    base = _pick_model(dsets, p, need_dyn=False)
    frames = [_esc_frame(*roles[k]) for k in ("S1", "S2", "S3")]
    t_test, _t_ref = _temps_from(dsets, p, ("S1", "S2"))
    poles = int(_num_param(p, "poles", 3))
    hyst = str(p.get("hysteresis", "yes")).lower() not in ("no", "false", "0")
    per = float(np.median(np.diff(frames[0]["Test_Time(s)"].to_numpy(float))))
    if per > 1.5:
        r["notes"].append("Data logged every %.1f s; the fit resamples to 1 s, so faster "
                          "dynamics are lost. Log at 1 s for dynamic tests." % per)
    md, info = esc_run_dynamic(frames, t_test, base["ocv"], numpoles=poles,
                               doHyst=1 if hyst else 0)
    cid = next((ds.cell_id for ds in dsets if ds.cell_id), "")
    srcs = sorted({roles[k][0].source for k in roles} | set(base.get("fitted_on", [])))
    model = make_model(base["ocv"], md, cell_id=cid, name="ESC %s" % (cid or "model"),
                       fitted_on=srcs, info=dict(base.get("info", {}), **info),
                       temperatures=[t_test])
    r["models"].append(model)
    pr = model_params(model, t_test)
    # in-sample check on the profile that was fitted
    d = frames[0]
    t = d["Test_Time(s)"].to_numpy(float)
    tu = np.arange(t[0], t[-1], 1.0)
    ik = np.interp(tu, t, -d["Current(mA)"].to_numpy(float) / 1000.0)
    vk = np.interp(tu, t, d["Voltage(V)"].to_numpy(float))
    vp, z = esc_simulate(ik, base["ocv"], md, temp=t_test, dt=1.0, z0=1.0)
    res = 1000.0 * (vk - vp)
    r["headline"].append("R0 = %.4g ohm; RC pairs: %s" % (pr["R0"], ", ".join(
        "%.3g ohm / %s" % (R_, _fmt_t(tau_)) for R_, tau_ in zip(pr["R"], pr["tau"]))))
    if hyst:
        r["headline"].append("Hysteresis: M = %.4g V, M0 = %.4g V, gamma = %.4g"
                             % (pr["M"], pr["M0"], pr["G"]))
    r["headline"].append("Fit on Dynamic S1 (in-sample): RMS %.2f mV, max %.1f mV"
                         % (np.sqrt(np.mean(res ** 2)), np.max(np.abs(res))))
    r["notes"].append("In-sample error only says the fit converged. Check the model on "
                      "data it was not fitted to with 'ESC model: validate'.")
    r["notes"].append("The fit assumes Dynamic S1 starts fully charged (SOC 100 %).")
    params = pandas.DataFrame([{"temperature_C": t_test, "Q_Ah": pr["Q"], "eta": pr["eta"],
                                "R0_ohm": pr["R0"], "M_V": pr["M"], "M0_V": pr["M0"],
                                "gamma": pr["G"],
                                **{"R%d_ohm" % (k + 1): v for k, v in enumerate(pr["R"])},
                                **{"tau%d_s" % (k + 1): v for k, v in enumerate(pr["tau"])}}])
    r["tables"] += [("parameters", params),
                    ("fit", pandas.DataFrame({"time_s": tu, "current_A_discharge": ik,
                                              "V_measured": vk, "V_model": vp,
                                              "error_mV": res, "SOC": z}))]
    r["plots"].append(plot_spec("Dynamic S1: measured and model", "time (s)", "voltage (V)",
                                [series("measured", tu, vk), series("model", tu, vp)]))
    r["plots"].append(plot_spec("Model error", "time (s)", "error (mV)",
                                [series("measured - model", tu, res)]))
    return r


def _profile_from(dsets, p):
    """The chosen cycles of each data set on a 1 s grid: a list of
    (data set, time s from its start, current A + = discharge, voltage V).
    Data sets are separate tests, so each is simulated from its own start."""
    want = str(p.get("cycles") or "").strip()
    nums = None
    if want:
        nums = set()
        for part in re.split(r"[,;\s]+", want):
            if "-" in part:
                a, b = part.split("-", 1)
                nums.update(range(int(a), int(b) + 1))
            elif part:
                nums.add(int(part))
    out = []
    for ds in dsets:
        d = ds.raw if nums is None else ds.raw[ds.raw["cycle"].isin(nums)]
        if len(d) < 2:
            continue
        t = d["time_s"].to_numpy(float)
        tu = np.arange(t[0], t[-1], 1.0)
        out.append((ds, tu - t[0],
                    np.interp(tu, t, -d["current_mA"].to_numpy(float) / 1000.0),
                    np.interp(tu, t, d["voltage_V"].to_numpy(float))))
    if not out:
        raise ValueError("no data in the chosen cycles")
    return out


def _model_temp(model, p):
    temp = _num_param(p, "temp_C", None)
    if temp is None:
        temp = float((model.get("temperatures_C") or [25.0])[0])
    return temp


def an_esc_validate(dsets, p):
    """Run a fitted model on recorded current and compare the voltage."""
    r = new_result("esc_validate", "ESC model: validate")
    model = _pick_model(dsets, p, need_dyn=True)
    temp = _model_temp(model, p)
    k = _model_temp_index(model, temp)
    soc0 = _num_param(p, "soc_start_pct", None)
    used = set(model.get("fitted_on", []))
    parts, per = [], []
    for ds, t, ik, vk in _profile_from(dsets, p):
        if soc0 is None:
            z0 = soc_of_ocv(model, vk[0], temp)
            r["notes"].append("%s: start SOC %.1f %% from the first voltage (%.4f V) on the "
                              "model's OCV curve - correct only if the cell was rested."
                              % (ds.name, 100 * z0, vk[0]))
        else:
            z0 = soc0 / 100.0
        vp, z = esc_simulate(ik, model["ocv"], model["dyn"], temp=temp, dt=1.0, z0=z0,
                             i_temp=k)
        err = 1000.0 * (vk - vp)
        per.append({"dataset": ds.name, "in_sample": ds.source in used,
                    "duration_h": (t[-1] - t[0]) / 3600.0, "start_SOC_pct": 100 * z0,
                    "rms_mV": float(np.sqrt(np.mean(err ** 2))),
                    "max_abs_mV": float(np.max(np.abs(err))), "mean_mV": float(np.mean(err))})
        parts.append(pandas.DataFrame({"dataset": ds.name, "time_s": t,
                                       "current_A_discharge": ik, "V_measured": vk,
                                       "V_model": vp, "error_mV": err, "SOC_model": z}))
    ts = pandas.concat(parts, ignore_index=True)
    err = ts["error_mV"].to_numpy()
    pd_ = pandas.DataFrame(per)
    r["headline"].append("RMS error %.2f mV, max %.1f mV, mean %+.2f mV over %s"
                         % (np.sqrt(np.mean(err ** 2)), np.max(np.abs(err)), np.mean(err),
                            _fmt_t(pd_["duration_h"].sum() * 3600.0)))
    ins = pd_[pd_["in_sample"]]["dataset"].tolist()
    r["headline"].append(("IN-SAMPLE: this data was used to fit the model (%s)" % ", ".join(ins))
                         if ins else "Out-of-sample: none of this data was used to fit the model")
    r["headline"].append("Model: %s (%s)" % (model.get("name"), os.path.basename(
        model.get("_path", "")) or "not saved"))
    z = ts["SOC_model"].to_numpy()
    bins = np.clip((z * 10).astype(int), 0, 9)
    band = []
    for b in range(10):
        m_ = bins == b
        if m_.sum() > 10:
            band.append({"SOC_band": "%d-%d %%" % (10 * b, 10 * b + 10), "samples": int(m_.sum()),
                         "rms_mV": float(np.sqrt(np.mean(err[m_] ** 2))),
                         "max_abs_mV": float(np.max(np.abs(err[m_])))})
    r["tables"] += [("by_dataset", pd_), ("by_soc", pandas.DataFrame(band)),
                    ("time_series", ts)]
    sv, sm, se = [], [], []
    for (name, g) in ts.groupby("dataset", sort=False):
        lbl = (" (%s)" % name) if len(per) > 1 else ""
        sv.append(series("measured" + lbl, g["time_s"], g["V_measured"]))
        sm.append(series("model" + lbl, g["time_s"], g["V_model"]))
        se.append(series("measured - model" + lbl, g["time_s"], g["error_mV"]))
    r["plots"].append(plot_spec("Measured and model voltage", "time (s)", "voltage (V)", sv + sm))
    r["plots"].append(plot_spec("Model error", "time (s)", "error (mV)", se))
    return r


# ---- state of charge with a sigma-point Kalman filter --------------------------

class SocFilter:
    """
    Plett's sigma-point Kalman filter for SOC on the ESC model (Battery
    Management Systems, Vol. II, ch. 3), one reading at a time.

    State: RC currents, hysteresis, SOC. Current is in A, + = discharge.
    sigma_soc0 is the uncertainty of soc0, sigma_v the voltage noise (V) and
    sigma_i the current noise (A, default 1 % of 1C) the filter assumes. The
    bounds hold only if these and the model are right; model error makes them
    too narrow.
    """

    def __init__(self, model, temp=25.0, soc0=1.0, sigma_soc0=0.10, sigma_v=0.005,
                 sigma_i=None):
        pr = model_params(model, temp)
        self.ocv = _ocv_obj(model)
        self.temp = float(temp)
        (self.Q, self.eta, self.R0, self.R, self.tau, self.G, self.M,
         self.M0) = (pr["Q"], pr["eta"], pr["R0"], pr["R"], pr["tau"], pr["G"],
                     pr["M"], pr["M0"])
        self.n = self.R.size
        nx = self.n + 2
        self.nx = nx
        self.xhat = np.zeros(nx); self.xhat[-1] = soc0
        self.SX = np.diag(np.concatenate([1e-6 * np.ones(self.n), [1e-6], [sigma_soc0 ** 2]]))
        self.SW = (sigma_i if sigma_i is not None else 0.01 * self.Q) ** 2
        self.SV = sigma_v ** 2
        na = nx + 2
        self.na = na
        self.h = np.sqrt(3.0)
        self.Wm = np.full(2 * na + 1, 1.0 / (2 * self.h ** 2))
        self.Wm[0] = (self.h ** 2 - na) / self.h ** 2
        self.s_prev = 0.0
        self.i_prev = None

    @property
    def soc(self):
        return float(self.xhat[-1])

    @property
    def bound(self):
        """3-sigma SOC bound."""
        return 3.0 * float(np.sqrt(max(self.SX[-1, -1], 0.0)))

    def step(self, dt, ik, vk):
        """One reading: dt (s) since the last, current ik (A, + = discharge),
        voltage vk (V). Returns the predicted voltage."""
        n, nx, na, h, Wm = self.n, self.nx, self.na, self.h, self.Wm
        Xa_mean = np.concatenate([self.xhat, [0.0, 0.0]])
        Sa = np.zeros((na, na))
        Sa[:nx, :nx] = self.SX; Sa[nx, nx] = self.SW; Sa[nx + 1, nx + 1] = self.SV
        try:
            S = np.linalg.cholesky(Sa)
        except np.linalg.LinAlgError:
            S = np.linalg.cholesky(Sa + 1e-12 * np.eye(na))
        X = np.column_stack([Xa_mean] + [Xa_mean + h * S[:, j] for j in range(na)]
                            + [Xa_mean - h * S[:, j] for j in range(na)])
        # state update with the previous current plus process noise
        if self.i_prev is not None and dt > 0:
            u = self.i_prev + X[nx, :]
            ue = np.where(u < 0, u * self.eta, u)
            A = np.exp(-dt / self.tau)
            Xx = X[:nx, :].copy()
            Xx[:n, :] = A[:, None] * X[:n, :] + (1 - A)[:, None] * ue[None, :]
            Ah = np.exp(-np.abs(ue * self.G * dt / (3600.0 * self.Q)))
            Xx[n, :] = Ah * X[n, :] + (Ah - 1) * np.sign(ue)
            Xx[n + 1, :] = X[n + 1, :] - ue * dt / (3600.0 * self.Q)
        else:
            Xx = X[:nx, :].copy()
        Xx[n + 1, :] = np.clip(Xx[n + 1, :], -0.05, 1.05)
        xhat = Xx @ Wm
        Xs = Xx - xhat[:, None]
        SX = (Wm * Xs) @ Xs.T
        # predicted voltage
        if abs(ik) > self.Q / 100.0:
            self.s_prev = np.sign(ik)
        ie = ik * self.eta if ik < 0 else ik
        Y = (OCVfromSOCtemp(Xx[n + 1, :], self.temp, self.ocv) + self.M0 * self.s_prev
             + self.M * Xx[n, :] - self.R @ Xx[:n, :] - self.R0 * ie + X[nx + 1, :])
        yhat = float(Y @ Wm)
        Ys = Y - yhat
        SY = float((Wm * Ys) @ Ys)
        SXY = (Wm * Xs) @ Ys
        # correct with the measured voltage
        L = SXY / SY
        rk = float(vk) - yhat
        if rk * rk > 100 * SY:          # an outlier reading moves nothing
            L = np.zeros_like(L)
        xhat = xhat + L * rk
        xhat[n + 1] = min(1.05, max(-0.05, xhat[n + 1]))
        SX = SX - np.outer(L, L) * SY
        SX = 0.5 * (SX + SX.T)
        w, V_ = np.linalg.eigh(SX)
        if w.min() < 0:                 # keep the covariance positive
            SX = V_ @ np.diag(np.maximum(w, 1e-12)) @ V_.T
        self.xhat, self.SX, self.i_prev = xhat, SX, float(ik)
        return yhat


def spkf_soc(t_s, current_A, voltage_V, model, temp=25.0, soc0=1.0, sigma_soc0=0.10,
             sigma_v=0.005, sigma_i=None):
    """SocFilter over a whole record. Returns (soc, soc_3sigma, v_predicted)."""
    f = SocFilter(model, temp, soc0, sigma_soc0, sigma_v, sigma_i)
    N = len(t_s)
    soc = np.zeros(N); bnd = np.zeros(N); vpred = np.zeros(N)
    for k in range(N):
        dt = float(t_s[k] - t_s[k - 1]) if k else 0.0
        vpred[k] = f.step(dt, float(current_A[k]), float(voltage_V[k]))
        soc[k], bnd[k] = f.soc, f.bound
    return soc, bnd, vpred


def an_soc(dsets, p):
    """SOC estimated from voltage and current (Kalman filter) against counted SOC."""
    r = new_result("soc", "SOC estimation")
    model = _pick_model(dsets, p, need_dyn=True)
    temp = _model_temp(model, p)
    pr = model_params(model, temp)
    ref0 = _num_param(p, "soc_start_pct", None)
    filt0 = _num_param(p, "filter_start_pct", None)
    ignore = _num_param(p, "ignore_first_s", 600.0)
    used = set(model.get("fitted_on", []))
    parts, per = [], []
    for ds, t, ik, vk in _profile_from(dsets, p):
        z_ocv = soc_of_ocv(model, vk[0], temp)
        zr0 = ref0 / 100.0 if ref0 is not None else z_ocv
        zf0 = filt0 / 100.0 if filt0 is not None else z_ocv
        ie = np.where(ik < 0, ik * pr["eta"], ik)
        zref = zr0 - np.concatenate([[0.0], np.cumsum(ie[:-1] * np.diff(t))]) / (3600.0 * pr["Q"])
        zest, bnd, vpred = spkf_soc(t, ik, vk, model, temp, soc0=zf0,
                                    sigma_soc0=_num_param(p, "sigma_soc0_pct", 10.0) / 100.0,
                                    sigma_v=_num_param(p, "sigma_v_mV", 5.0) / 1000.0,
                                    sigma_i=_num_param(p, "sigma_i_pct", 1.0) / 100.0 * pr["Q"])
        err = 100.0 * (zest - zref)
        settle = t >= t[0] + ignore
        per.append({"dataset": ds.name, "in_sample": ds.source in used,
                    "counted_start_pct": 100 * zr0, "filter_start_pct": 100 * zf0,
                    "counted_end_pct": 100 * zref[-1], "filter_end_pct": 100 * zest[-1],
                    "rms_err_pct": float(np.sqrt(np.mean(err[settle] ** 2))) if settle.any() else np.nan,
                    "max_err_pct": float(np.max(np.abs(err[settle]))) if settle.any() else np.nan,
                    "inside_bounds_pct": float(100 * (np.abs(zest - zref) <= bnd)[settle].mean())
                    if settle.any() else np.nan})
        parts.append(pandas.DataFrame(
            {"dataset": ds.name, "time_s": t, "current_A_discharge": ik, "V_measured": vk,
             "V_filter": vpred, "SOC_counted": zref, "SOC_filter": zest, "SOC_3sigma": bnd}))
    ts = pandas.concat(parts, ignore_index=True)
    pd_ = pandas.DataFrame(per)
    keep = ts["time_s"] >= ignore
    e = 100.0 * (ts["SOC_filter"] - ts["SOC_counted"])[keep]
    inside = ((ts["SOC_filter"] - ts["SOC_counted"]).abs() <= ts["SOC_3sigma"])[keep]
    r["headline"].append("SOC error after the first %s: RMS %.2f %%, max %.2f %%"
                         % (_fmt_t(ignore), np.sqrt(np.mean(e ** 2)) if len(e) else np.nan,
                            np.max(np.abs(e)) if len(e) else np.nan))
    r["headline"].append("Counted SOC inside the filter's 3-sigma bounds %.1f %% of the time"
                         % (100.0 * inside.mean() if len(inside) else np.nan))
    if len(per) == 1:
        q = per[0]
        r["headline"].append("Start: counted %.1f %%, filter %.1f %%; final: counted %.1f %%, "
                             "filter %.1f %%" % (q["counted_start_pct"], q["filter_start_pct"],
                                                 q["counted_end_pct"], q["filter_end_pct"]))
    if pd_["in_sample"].any():
        r["notes"].append("Some of this data was used to fit the model (in-sample): %s"
                          % ", ".join(pd_[pd_["in_sample"]]["dataset"]))
    if len(inside) and inside.mean() < 0.9:
        r["notes"].append("The bounds are too narrow for this data: they cover only the "
                          "noise the filter assumes, not model error. Raise 'current "
                          "noise' or 'voltage noise' for honest bounds.")
    r["notes"].append("Reference SOC is counted charge from the start SOC (%s) with the "
                      "model's Q and eta. It is only as good as that start and the current "
                      "measurement." % ("set" if ref0 is not None
                                         else "from the first voltage on the OCV curve"))
    r["tables"] += [("by_dataset", pd_), ("time_series", ts)]
    sr, se = [], []
    for name, g in ts.groupby("dataset", sort=False):
        lbl = (" (%s)" % name) if len(per) > 1 else ""
        sr += [series("counted" + lbl, g["time_s"], 100 * g["SOC_counted"]),
               series("filter" + lbl, g["time_s"], 100 * g["SOC_filter"])]
        if len(per) == 1:
            sr += [series("filter + 3 sigma", g["time_s"], 100 * (g["SOC_filter"] + g["SOC_3sigma"])),
                   series("filter - 3 sigma", g["time_s"], 100 * (g["SOC_filter"] - g["SOC_3sigma"]))]
        se.append(series("error" + lbl, g["time_s"], 100 * (g["SOC_filter"] - g["SOC_counted"])))
    r["plots"].append(plot_spec("State of charge", "time (s)", "SOC (%)", sr))
    r["plots"].append(plot_spec("SOC error", "time (s)", "filter - counted (%)", se))
    return r


# ---- running a script on a cell model (before it runs on the bench) ------------

MYSTAT_I_LIMIT_MA = 200.0


class _EscCell:
    """The ESC model stepped in time, driven by current or by voltage."""

    def __init__(self, model, temp, soc0):
        pr = model_params(model, temp)
        self.__dict__.update(pr)
        self.ocv = _ocv_obj(model)
        self.temp = float(temp)
        # OCV at this temperature on the model's SOC grid, for a fast lookup
        self._soc = np.asarray(self.ocv.SOC, float)
        self._ocvg = np.asarray(self.ocv.OCV0, float) + self.temp * np.asarray(self.ocv.OCVrel, float)
        self._dz = float(self._soc[1] - self._soc[0])
        self.z = float(soc0)
        self.iR = np.zeros(self.R.size)
        self.h = 0.0
        self.s = 0.0

    def ocv_now(self):
        """OCV at the present SOC (linear, and extrapolated past the ends of the
        table like OCVfromSOCtemp)."""
        g, z0, dz, z = self._ocvg, self._soc[0], self._dz, self.z
        x = (z - z0) / dz
        k = int(min(max(np.floor(x), 0), g.size - 2))
        return float(g[k] + (x - k) * (g[k + 1] - g[k]))

    def _eta(self, i):
        return i * self.eta if i < 0 else i

    def voltage(self, i):
        """Terminal voltage now for current i (A, + = discharge)."""
        s = np.sign(i) if abs(i) > self.Q / 100.0 else self.s
        return float(self.ocv_now() + self.M0 * s
                     + self.M * self.h - self.R @ self.iR - self.R0 * self._eta(i))

    def current_for(self, v_set):
        """Current (A, + = discharge) that gives terminal voltage v_set now.

        The instantaneous hysteresis M0*sign(i) can give two solutions (one
        charging, one discharging); the one that keeps the present sign wins,
        as the cell's state would."""
        base = (self.ocv_now() + self.M * self.h
                - float(self.R @ self.iR))
        thr = self.Q / 100.0
        i_dis = (base + self.M0 - v_set) / self.R0
        i_chg = (base - self.M0 - v_set) / (self.R0 * self.eta)
        ok_dis, ok_chg = i_dis > thr, i_chg < -thr
        if ok_dis and ok_chg:
            return i_chg if self.s < 0 else i_dis
        if ok_dis:
            return i_dis
        if ok_chg:
            return i_chg
        return (base + self.M0 * self.s - v_set) / self.R0

    def advance(self, i, dt):
        ie = self._eta(i)
        if abs(i) > self.Q / 100.0:
            self.s = np.sign(i)
        a = np.exp(-dt / self.tau)
        self.iR = a * self.iR + (1 - a) * ie
        f = np.exp(-abs(self.G * ie * dt / (3600.0 * self.Q)))
        self.h = f * self.h - (1 - f) * np.sign(i)
        self.z -= ie * dt / (3600.0 * self.Q)


def simulate_script(cycles, model, soc0=1.0, temp=25.0, dt=1.0, cell=None,
                    max_step_h=500.0, max_points=20000, sim=None):
    """
    Predict what a script does to a cell described by an ESC model.

    cycles are concrete (numbers, not expressions; see resolve_script). The
    simulation follows the runner's rules for every mode and end condition,
    with these simplifications: auto-hold (mode 4) is a constant-voltage hold
    within its current window, and the MYSTAT's 200 mA limit clamps current.
    sim continues from an earlier simulation's cell state (an _EscCell).
    Returns (steps DataFrame, trace DataFrame, warnings).
    """
    cell = cell or {}
    sim = sim or _EscCell(model, temp, soc0)
    lim = {k: float(cell[k]) for k in ("safety_vmin", "safety_vmax") if cell.get(k) not in (None, "")}
    t = 0.0
    trace, rows, warns = [], [], []
    stop = False

    def emit(v, i_mA):
        trace.append((t, v, i_mA, sim.z, ci + 1, si + 1))

    for ci, cyc in enumerate(cycles):
        si = 0
        steps = cyc.get("steps", [])
        while si < len(steps) and not stop:
            st = steps[si]
            m = int(st.get("mode", 0))
            t0, z0 = t, sim.z
            q_passed = 0.0
            reason, then = "", "next"
            settle = []
            clamp = False
            ends = st.get("ends") or []
            dur = float(st.get("duration", 0) or 0)
            prof = st.get("profile_data") or []
            interval = float(st.get("profile_interval", 1.0) or 1.0)
            h = min(dt, interval) if m in (5, 7) else dt
            chk = bool(st.get("check_enable")) and float(st.get("check_duration", 0) or 0) > 0
            chk_dur = float(st.get("check_duration", 0) or 0)
            in_check, chk_t0, chk_v, chk_off = False, 0.0, [], 0.0
            v_now = sim.voltage(0.0)
            while True:
                ts = t - t0
                # ---- current for this interval (mA, + = charge) ---------------
                if m == MODE_OPEN_CIRCUIT:
                    i_mA = 0.0
                elif m in (2, 3):
                    i_mA = float(st["value"])
                    if st.get("acclimate"):
                        a0, rate = float(st.get("acclimate_start", 0)), float(st.get("acclimate_rate", 0) or 0)
                        i_mA = min(i_mA, a0 + rate * ts) if a0 < i_mA else max(i_mA, a0 - rate * ts)
                elif m == 5:
                    if in_check:
                        i_mA = 0.0
                    else:
                        eff = ts - chk_off
                        loop = int(eff / (len(prof) * interval))
                        i_mA = float(prof[min(int((eff % (len(prof) * interval)) / interval),
                                              len(prof) - 1)])
                elif m == 7 and st.get("control", "I") != "V":
                    i_mA = float(prof[min(int((ts % (len(prof) * interval)) / interval),
                                          len(prof) - 1)])
                else:                                   # voltage control: 0, 1, 4, 6, 7(V)
                    if m == 6:
                        p_ = float(st.get("chirp_exp", 1.9)); K = float(st.get("chirp_K", 4440.0))
                        v_set = float(st["value"]) + float(st.get("amplitude", 0.01)) * np.sin(ts ** p_ / (np.pi * K))
                    elif m == 7:
                        v_set = float(prof[min(int((ts % (len(prof) * interval)) / interval),
                                               len(prof) - 1)])
                    else:
                        v_set = float(st["value"])
                    i_mA = -1000.0 * sim.current_for(v_set)
                    lo = float(st.get("imin", -MYSTAT_I_LIMIT_MA)) if m in (4,) else -MYSTAT_I_LIMIT_MA
                    hi = float(st.get("imax", MYSTAT_I_LIMIT_MA)) if m in (4,) else MYSTAT_I_LIMIT_MA
                    if i_mA < lo or i_mA > hi:
                        i_mA = min(hi, max(lo, i_mA))
                        clamp = True
                if abs(i_mA) > MYSTAT_I_LIMIT_MA:
                    i_mA = float(np.sign(i_mA)) * MYSTAT_I_LIMIT_MA
                    clamp = True
                v_now = sim.voltage(-i_mA / 1000.0)
                emit(v_now, i_mA)
                # ---- the runner's end tests ---------------------------------------
                done = False
                if lim.get("safety_vmin") is not None and v_now < lim["safety_vmin"]:
                    reason, stop, done = "SAFETY STOP: below %g V" % lim["safety_vmin"], True, True
                elif lim.get("safety_vmax") is not None and v_now > lim["safety_vmax"]:
                    reason, stop, done = "SAFETY STOP: above %g V" % lim["safety_vmax"], True, True
                elif m in (0, 2, 4, 6, MODE_OPEN_CIRCUIT) and dur > 0 and ts >= dur:
                    reason, done = "time", True
                elif m == 1 and (i_mA < float(st["imin"]) or i_mA > float(st["imax"])):
                    reason, done = "current limit", True
                elif m == 3 and (v_now < float(st["vmin"]) or v_now > float(st["vmax"])):
                    reason, done = "voltage limit", True
                elif m == 5:
                    if in_check and ts - chk_t0 >= chk_dur:
                        if np.mean(chk_v) < float(st["vmin"]):
                            reason, done = "rested voltage below vmin", True
                        else:
                            chk_off += ts - chk_t0
                            in_check, chk_v = False, []
                    elif in_check:
                        chk_v.append(v_now)
                    else:
                        eff = ts - chk_off
                        loop = int(eff / (len(prof) * interval))
                        if v_now > float(st["vmax"]) or (not chk and v_now < float(st["vmin"])):
                            reason, done = "voltage limit", True
                        elif int(st.get("max_loops", 0) or 0) > 0 and loop >= int(st["max_loops"]):
                            reason, done = "loops done", True
                        elif chk and loop > 0 and (eff - h) < loop * len(prof) * interval <= eff:
                            in_check, chk_t0, chk_v = True, ts, []
                elif m == 7:
                    if st.get("control", "I") == "V":
                        if i_mA < float(st.get("imin", -1e9)) or i_mA > float(st.get("imax", 1e9)):
                            reason, done = "current limit", True
                    elif v_now < float(st.get("vmin", -1e9)) or v_now > float(st.get("vmax", 1e9)):
                        reason, done = "voltage limit", True
                    if not done and int(st.get("max_loops", 0) or 0) > 0 and \
                            ts >= int(st["max_loops"]) * len(prof) * interval:
                        reason, done = "loops done", True
                if not done and ends:
                    for e in ends:
                        k = e.get("kind"); val = float(e.get("value"))
                        hit = ((k == "time" and ts >= val) or
                               (k == "charge" and q_passed >= val) or
                               (k == "v_above" and v_now > val) or
                               (k == "v_below" and v_now < val) or
                               (k == "i_below" and abs(i_mA) < val))
                        if k == "settled":
                            w = float(e.get("window_s", 0))
                            settle.append((ts, v_now))
                            settle[:] = [x for x in settle if x[0] >= ts - w]
                            if ts >= w and len(settle) >= 10:
                                ta = np.array([x[0] for x in settle]); va = np.array([x[1] for x in settle])
                                slope = np.polyfit(ta, va, 1)[0]
                                hit = abs(slope) * 3.6e6 < val
                        if hit:
                            reason, then, done = "%s %g" % (k, val), e.get("then", "next"), True
                            break
                if not done and ts >= max_step_h * 3600:
                    reason, done = "did not end within %g h" % max_step_h, True
                    warns.append("%s, step %d never ends on its own (stopped after %g h)"
                                 % (cyc.get("name"), si + 1, max_step_h))
                if done:
                    break
                sim.advance(-i_mA / 1000.0, h)
                q_passed += abs(i_mA) * h / 3.6e6
                t += h
            if clamp:
                warns.append("%s, step %d: current reaches the MYSTAT's %g mA limit"
                             % (cyc.get("name"), si + 1, MYSTAT_I_LIMIT_MA))
            if t - t0 < 2 * h and m not in (MODE_OPEN_CIRCUIT,) and reason not in ("time",):
                warns.append("%s, step %d ends at once (%s)" % (cyc.get("name"), si + 1, reason))
            rows.append({"cycle": ci + 1, "cycle_name": cyc.get("name", ""), "step": si + 1,
                         "step_text": _step_summary_text(st), "duration_s": t - t0,
                         "end_reason": reason, "V_end_V": v_now, "I_end_mA": i_mA,
                         "charge_moved_Ah": q_passed, "SOC_start_pct": 100 * z0,
                         "SOC_end_pct": 100 * sim.z})
            if then == "end_cycle":
                break
            si += 1
        if stop:
            break
    tr = np.array(trace) if trace else np.zeros((0, 6))
    if max_points and len(tr) > max_points:
        tr = tr[np.unique(np.linspace(0, len(tr) - 1, max_points).round().astype(int))]
    trace_df = pandas.DataFrame(tr, columns=["time_s", "voltage_V", "current_mA", "SOC",
                                             "cycle", "step"])
    trace_df[["cycle", "step"]] = trace_df[["cycle", "step"]].astype(int)
    return pandas.DataFrame(rows), trace_df, list(dict.fromkeys(warns))


def an_dryrun(dsets, p, script=None):
    """Predict a script's duration and voltages on a cell's ESC model."""
    r = new_result("dryrun", "Script on the cell model (prediction)")
    if script is None:
        raise ValueError("choose a script")
    model = _pick_model(dsets, p, need_dyn=True)
    temp = _num_param(p, "temp_C", None)
    if temp is None:
        temp = float((model.get("temperatures_C") or [25.0])[0])
    cell = dsets[0].cell if dsets else {}
    cycles = script.get("cycles", [])
    if script_has_expressions(cycles):
        cycles, _rep, errs = resolve_script(cycles, cell)
        if errs:
            raise ValueError("the script needs cell values: " + "; ".join(errs[:3]))
    soc0 = _num_param(p, "soc_start_pct", 100.0) / 100.0
    steps, trace, warns = simulate_script(cycles, model, soc0=soc0, temp=temp, cell=cell)
    total = float(steps["duration_s"].sum()) if len(steps) else 0.0
    r["headline"].append("Predicted duration %s (%d steps); SOC %.1f %% -> %.1f %%"
                         % (_fmt_t(total), len(steps), 100 * soc0,
                            steps["SOC_end_pct"].iloc[-1] if len(steps) else 100 * soc0))
    if len(trace):
        r["headline"].append("Voltage %.4f to %.4f V; current %.3g to %.3g mA"
                             % (trace["voltage_V"].min(), trace["voltage_V"].max(),
                                trace["current_mA"].min(), trace["current_mA"].max()))
    r["headline"].append("%d warning(s)" % len(warns) if warns else "No warnings")
    r["notes"] += warns
    r["notes"].append("Model %s at %g C. A prediction, not a measurement: an aged or "
                      "different cell, or another temperature, will differ."
                      % (model.get("name"), temp))
    r["tables"] += [("steps", steps), ("trace", trace)]
    r["plots"].append(plot_spec("Predicted voltage", "time (h)", "voltage (V)",
                                [series("voltage", trace["time_s"] / 3600, trace["voltage_V"])]))
    r["plots"].append(plot_spec("Predicted current and SOC", "time (h)", "value", [
        series("current (mA)", trace["time_s"] / 3600, trace["current_mA"]),
        series("SOC (%)", trace["time_s"] / 3600, 100 * trace["SOC"])]))
    return r

# ---- the list of analyses ---------------------------------------------------------
#
# Each entry: key, label, group, what it needs, its settings and a short help
# text (shown in the Analysis tab and by "MYSTATLab.py analyses"). A setting is
# (name, label, default, help); a default of "" means "work it out" (from the
# cell, the data or the model), as the help says.

_SOC_START = ("soc_start_pct", "SOC at start (%)", "",
              "blank: 100 % where the data set holds the most charge")
_CAPACITY = ("capacity_Ah", "Capacity (Ah)", "", "blank: the cell's rated capacity")
_MODEL = ("model", "Model file", "", "blank: the newest model of the cell")
_CYCLES = ("cycles", "Cycles", "", "blank: all; or e.g. 3-5, 8")

ANALYSES = [
    {"key": "summary", "label": "Capacity and efficiency", "group": "Cycling",
     "func": an_summary, "needs": ("data",), "params": [],
     "help": "Charge and discharge capacity, coulombic and energy efficiency and "
             "average voltages per cycle; fade across cycles and runs; step table."},
    {"key": "rate", "label": "Rate capability", "group": "Cycling",
     "func": an_rate, "needs": ("data",), "params": [_CAPACITY],
     "help": "Capacity against C-rate, from constant-current steps that end on a "
             "voltage limit."},
    {"key": "ica", "label": "dQ/dV and dV/dQ", "group": "Cycling",
     "func": an_ica, "needs": ("data", "cellpy"), "params": [
         ("direction", "Direction", "both", "both, charge or discharge"),
         ("voltage_resolution", "Voltage step (V)", 0.005, "grid of the dQ/dV curve"),
         ("voltage_fwhm", "Smoothing FWHM (V)", 0.01,
          "width of the gaussian smoothing; cellpy's default is 0.01 V"),
         ("min_fraction", "Shortest step (fraction)", 0.3,
          "steps moving less than this fraction of the largest step are skipped"),
         ("max_curves", "Most curves", 40, "evenly spaced curves beyond this")],
     "help": "Incremental capacity (dQ/dV) and differential voltage (dV/dQ) of every "
             "constant-current step, computed by cellpy, with the dQ/dV peaks."},
    {"key": "pulse", "label": "Pulse resistance (DCIR / HPPC)", "group": "Pulses and rests",
     "func": an_pulse, "needs": ("data",), "params": [
         ("max_pulse_s", "Longest pulse (s)", 60.0, ""),
         ("min_rest_s", "Shortest rest before (s)", 10.0, ""), _SOC_START, _CAPACITY],
     "help": "Resistance of short current pulses that follow a rest, at the first "
             "sample and at the end of the pulse, against SOC."},
    {"key": "gitt", "label": "GITT", "group": "Pulses and rests",
     "func": an_gitt, "needs": ("data",), "params": [
         ("min_pulse_s", "Shortest pulse (s)", 60.0, ""),
         ("min_rest_s", "Shortest rest after (s)", 300.0, ""),
         ("diffusion_length_um", "Diffusion length (um)", "",
          "particle radius; blank: no diffusion coefficient"), _SOC_START, _CAPACITY],
     "help": "Each titration (pulse, then rest): relaxed voltage, dEs, dEt, IR drop, "
             "how flat the end of the rest is, and the diffusion coefficient when a "
             "diffusion length is given."},
    {"key": "relax", "label": "Relaxation in rests", "group": "Pulses and rests",
     "func": an_relax, "needs": ("data",), "params": [
         ("min_rest_s", "Shortest rest (s)", 600.0, ""),
         ("window_s", "End window (s)", 600.0, "span for the final dV/dt")],
     "help": "For every long rest: voltage change, drift at the end (mV/h) and a "
             "single-exponential time constant. Shows whether rests were long enough."},
    {"key": "esc_ocv", "label": "ESC model: OCV", "group": "Cell model (ESC)",
     "func": an_esc_ocv, "needs": ("data",), "params": [
         ("cycles", "Cycles S1-S4", "", "blank: cycles named OCV S1..S4; or S1=1, S2=2, S3=3, S4=4"),
         ("temp_test_C", "Test temperature (C)", "", "blank: from the run record, else 25"),
         ("temp_ref_C", "Reference temperature (C)", "", "blank: from the run record")],
     "help": "Plett's OCV model (OCV against SOC, capacity, coulombic efficiency) from "
             "the four OCV scripts. Saved as a model of the cell."},
    {"key": "esc_dyn", "label": "ESC model: dynamic", "group": "Cell model (ESC)",
     "func": an_esc_dyn, "needs": ("data", "model"), "params": [
         ("cycles", "Cycles S1-S3", "", "blank: cycles named Dynamic S1..S3"),
         _MODEL, ("poles", "RC pairs", 3, ""),
         ("hysteresis", "Hysteresis", "yes", "yes or no"),
         ("temp_test_C", "Temperature (C)", "", "blank: from the run record, else 25")],
     "help": "Plett's dynamic model (R0, RC pairs, hysteresis) from the three dynamic "
             "scripts and an OCV model of the same cell. Saved as a model of the cell."},
    {"key": "esc_validate", "label": "ESC model: validate", "group": "Cell model (ESC)",
     "func": an_esc_validate, "needs": ("data", "model"), "params": [
         _MODEL, _CYCLES, ("soc_start_pct", "SOC at start (%)", "",
                           "blank: from the first voltage (cell must be rested)"),
         ("temp_C", "Temperature (C)", "", "blank: the model's")],
     "help": "Drive the model with recorded current and compare its voltage with the "
             "measured one. Says whether the data was used for the fit (in-sample)."},
    {"key": "soc", "label": "SOC estimation (Kalman filter)", "group": "Cell model (ESC)",
     "func": an_soc, "needs": ("data", "model"), "params": [
         _MODEL, _CYCLES,
         ("soc_start_pct", "Counted SOC at start (%)", "",
          "blank: from the first voltage on the OCV curve"),
         ("filter_start_pct", "Filter SOC at start (%)", "",
          "blank: the same; set it wrong to see the filter converge"),
         ("sigma_soc0_pct", "Start uncertainty (%)", 10.0,
          "how unsure the filter's start SOC is (1 sigma)"),
         ("sigma_v_mV", "Voltage noise (mV)", 5.0, "what the filter assumes"),
         ("sigma_i_pct", "Current noise (% of 1C)", 1.0, "what the filter assumes"),
         ("ignore_first_s", "Ignore first (s)", 600.0, "settling time left out of the error"),
         ("temp_C", "Temperature (C)", "", "blank: the model's")],
     "help": "Plett's sigma-point Kalman filter estimates SOC from voltage and current; "
             "compared with SOC from counting charge."},
    {"key": "accuracy", "label": "Control accuracy and noise", "group": "Instrument",
     "func": an_accuracy, "needs": ("data",), "params": [
         ("settle_s", "Settling time (s)", 2.0, "left out at the start of each step")],
     "help": "Measured against set current or voltage for every step of MYSTATLab runs: "
             "mean error, noise and largest deviation. Not absolute accuracy."},
    {"key": "dryrun", "label": "Script on the cell model", "group": "Cell model (ESC)",
     "func": an_dryrun, "needs": ("script", "model"), "params": [
         _MODEL, ("soc_start_pct", "SOC at start (%)", 100.0, ""),
         ("temp_C", "Temperature (C)", "", "blank: the model's")],
     "help": "Run a script on the cell's ESC model before the bench: duration, voltages, "
             "steps that end at once or never, and the 200 mA limit."},
]
ANALYSIS_BY_KEY = {a["key"]: a for a in ANALYSES}


def analysis_defaults(key):
    return {name: default for name, _lbl, default, _h in ANALYSIS_BY_KEY[key]["params"]}


def describe_analyses():
    """Plain-text list of the analyses and their settings."""
    out = []
    for a in ANALYSES:
        out.append("%-13s %s  [%s]" % (a["key"], a["label"], a["group"]))
        out.append("              " + a["help"])
        for name, lbl, default, hlp in a["params"]:
            out.append("              --set %s=%s   %s%s" % (name, default if default != "" else "",
                                                        lbl, (" - " + hlp) if hlp else ""))
    return "\n".join(out)


def run_analysis(key, dsets, params=None, script=None):
    """Run one analysis on a list of Datasets. Returns a result dict."""
    a = ANALYSIS_BY_KEY[key]
    p = analysis_defaults(key)
    p.update({k: v for k, v in (params or {}).items() if v is not None})
    if "script" in a["needs"]:
        res = a["func"](dsets, p, script=script)
    else:
        if not dsets:
            raise ValueError("choose some data first")
        res = a["func"](dsets, p)
    res["params"] = p
    res["sources"] = [ds.source for ds in dsets]
    for ds in dsets:
        res["notes"] += ["%s: %s" % (ds.name, n) for n in ds.notes]
    res["instruments"] = dataset_instruments(dsets)
    for it in res["instruments"]:
        bits = []
        if it.get("calibration_matches_device") is False:
            bits.append("its calibration in use differed from the unit's stored one")
        if it.get("calibration_changed_during_run"):
            bits.append("its calibration was changed during the run")
        res["notes"].append("%s: recorded on %s%s" % (
            it["dataset"], it.get("name") or "an unnamed MYSTAT",
            " (%s)" % "; ".join(bits) if bits else ""))
    return res


def dataset_instruments(dsets):
    """Which MYSTAT recorded each MYSTATLab run (from its run record)."""
    out = []
    for ds in dsets:
        inst = (getattr(ds, "meta", None) or {}).get("instrument")
        if not isinstance(inst, dict):
            continue
        out.append({"dataset": ds.name, "name": inst.get("name", ""),
                    "usb_serial": inst.get("usb_serial", ""),
                    "simulated": bool(inst.get("simulated")),
                    "calibration_matches_device": inst.get("calibration_matches_device"),
                    "calibration_changed_during_run": inst.get("calibration_changed_during_run")})
    return out


# ---- saving results ------------------------------------------------------------------

def environment_versions():
    v = {"MYSTATLab": mystatlab_version(), "python": sys.version.split()[0],
         "numpy": np.__version__, "pandas": pandas.__version__}
    try:
        import scipy
        v["scipy"] = scipy.__version__
    except Exception:
        pass
    if cellpy is not None:
        v["cellpy"] = getattr(cellpy, "__version__", "?")
    return v


def figure_from_spec(spec, size=(6.0, 4.0)):
    """A matplotlib figure of a plot spec (for saving). Built with the Agg
    canvas, not pyplot, so it is safe in the analysis thread next to Qt."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=size, dpi=100)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    for s_ in spec["series"]:
        if s_["style"] == "points":
            ax.plot(s_["x"], s_["y"], "o", ms=3.5, label=s_["name"])
        else:
            ax.plot(s_["x"], s_["y"], "-", lw=1.2, label=s_["name"])
    ax.set_xlabel(spec["xlabel"]); ax.set_ylabel(spec["ylabel"]); ax.set_title(spec["title"])
    if spec.get("xlog"):
        ax.set_xscale("log")
    if spec.get("ylog"):
        ax.set_yscale("log")
    if 1 < len(spec["series"]) <= 12:
        ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


_REPLOT = '''"""Re-draw the figures of this result from its CSV files (edit freely)."""
import csv, glob, os
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
for path in sorted(glob.glob(os.path.join(here, "plot*_data.csv"))):
    rows = list(csv.DictReader(open(path)))
    head = rows[0]
    fig, ax = plt.subplots(figsize=(6, 4))
    names = list(dict.fromkeys(r["series"] for r in rows))
    for name in names:
        pts = [r for r in rows if r["series"] == name]
        x = [float(r["x"]) for r in pts]
        y = [float(r["y"]) for r in pts]
        ax.plot(x, y, "o" if pts[0]["style"] == "points" else "-", ms=3.5, lw=1.2, label=name)
    ax.set_xlabel(head["xlabel"]); ax.set_ylabel(head["ylabel"]); ax.set_title(head["title"])
    if head["xlog"] == "True":
        ax.set_xscale("log")
    if head["ylog"] == "True":
        ax.set_yscale("log")
    if 1 < len(names) <= 12:
        ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path.replace("_data.csv", ".png"), dpi=300)
plt.show()
'''


def plot_long_table(spec):
    rows = []
    for s_ in spec["series"]:
        for x, y in zip(s_["x"], s_["y"]):
            rows.append((spec["title"], spec["xlabel"], spec["ylabel"], spec["xlog"],
                         spec["ylog"], s_["name"], s_["style"], x, y))
    return pandas.DataFrame(rows, columns=["title", "xlabel", "ylabel", "xlog", "ylog",
                                           "series", "style", "x", "y"])


def result_text(res):
    """The result as plain text (headline, notes, settings)."""
    lines = [res["title"], "=" * len(res["title"]), ""]
    lines += res["headline"] + [""]
    if res["notes"]:
        lines += ["Notes:"] + ["  - " + n for n in res["notes"]] + [""]
    if res["params"]:
        lines += ["Settings:"] + ["  %s = %s" % kv for kv in res["params"].items()] + [""]
    lines += ["Data:"] + ["  " + str(s_) for s_ in res["sources"]]
    return "\n".join(lines)


def save_result(res, out_dir, figures=True):
    """
    Write a result to <out_dir>/<key>_<date-time>/:
        summary.txt        headline, notes, settings, data
        result.json        the same plus software versions
        <table>.csv        every table
        plotN_data.csv     every plot's data; plotN.png / plotN.svg (matplotlib)
        replot.py          re-draws the figures from the CSV files
        <model>.json/.mat  models the analysis produced
    Returns the folder.
    """
    stamp = time.strftime("%Y%m%d-%H%M%S")
    d = os.path.join(out_dir, "%s_%s" % (res["key"], stamp))
    k = 2
    while os.path.exists(d):
        d = os.path.join(out_dir, "%s_%s_%d" % (res["key"], stamp, k)); k += 1
    os.makedirs(d)
    with open(os.path.join(d, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(result_text(res) + "\n")
    meta = {k_: res[k_] for k_ in ("key", "title", "headline", "notes", "params", "sources",
                                   "created")}
    meta["instruments"] = res.get("instruments", [])
    meta["software"] = environment_versions()
    meta["tables"] = [n for n, _t in res["tables"]]
    with open(os.path.join(d, "result.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, default=str)
    for name, tab in res["tables"]:
        tab.to_csv(os.path.join(d, "%s.csv" % _sanitize_name(name)), index=False)
    for n, spec in enumerate(res["plots"], 1):
        plot_long_table(spec).to_csv(os.path.join(d, "plot%d_data.csv" % n), index=False)
        if figures:
            try:
                fig = figure_from_spec(spec)
                fig.savefig(os.path.join(d, "plot%d.png" % n), dpi=300)
                fig.savefig(os.path.join(d, "plot%d.svg" % n))
            except Exception as exc:
                _logger.warning("figure %d not drawn: %s", n, exc)
    if res["plots"]:
        with open(os.path.join(d, "replot.py"), "w") as f:
            f.write(_REPLOT)
    for m in res["models"]:
        base = os.path.join(d, _sanitize_name(m.get("name", "model")))
        save_model(dict(m), base + ".json")
        try:
            export_model_mat(m, base + ".mat")
        except Exception as exc:
            _logger.warning("no .mat file: %s", exc)
    res["_saved_to"] = d
    return d


def load_result(folder):
    """A result saved by save_result(), back as a result dict."""
    meta = _read_json(os.path.join(folder, "result.json"))
    if not meta:
        raise ValueError("%s has no result.json" % folder)
    res = new_result(meta.get("key", "?"), meta.get("title", os.path.basename(folder)))
    for k in ("headline", "notes", "params", "sources", "created", "instruments"):
        if k in meta:
            res[k] = meta[k]
    for name in meta.get("tables", []):
        f = os.path.join(folder, "%s.csv" % _sanitize_name(name))
        if os.path.isfile(f):
            res["tables"].append((name, pandas.read_csv(f)))
    for f in sorted(glob.glob(os.path.join(folder, "plot*_data.csv")),
                    key=lambda x: int(re.sub(r"\D", "", os.path.basename(x)) or 0)):
        d = pandas.read_csv(f)
        if not len(d):
            continue
        h = d.iloc[0]
        sr = [series(n, g["x"], g["y"], str(g["style"].iloc[0]))
              for n, g in d.groupby("series", sort=False)]
        res["plots"].append(plot_spec(str(h["title"]), str(h["xlabel"]), str(h["ylabel"]),
                                      sr, xlog=str(h["xlog"]) == "True",
                                      ylog=str(h["ylog"]) == "True"))
    res["_saved_to"] = folder
    return res


def result_folder_for(dsets):
    """Where a result goes: the analysis folder of the (first) run or folder."""
    for ds in dsets:
        if ds.kind in ("MYSTATLab run", "MYSTAT CSV folder") and os.path.isdir(ds.source):
            return os.path.join(ds.source, ANALYSIS_DIRNAME)
    if dsets:
        return os.path.join(os.path.dirname(os.path.abspath(dsets[0].source)), ANALYSIS_DIRNAME)
    return os.path.join(os.getcwd(), ANALYSIS_DIRNAME)


def keep_models(res, dsets):
    """Store models a result produced with the cell (cells/<cell>/models/)."""
    folder = next((ds.cell_folder for ds in dsets if ds.cell_folder), None)
    saved = []
    for m in res["models"]:
        if folder:
            saved += store_model(m, folder)
    return saved


# ---- analysis after a run (the script's 'post' line) ---------------------------------

def post_analyses(pp, cycle_names):
    """Analysis keys for a script's post-processing record and cycle names."""
    pp = pp or {}
    keys = []
    if pp.get("do_summary") or pp.get("do_step_table"):
        keys.append("summary")
    if pp.get("do_rate"):
        keys.append("rate")
    if pp.get("do_dqdv") or pp.get("do_dvdq"):
        keys.append("ica")
    if pp.get("find_ir") or pp.get("do_pulse"):
        keys.append("pulse")
    if pp.get("do_gitt"):
        keys.append("gitt")
    if pp.get("do_relax"):
        keys.append("relax")
    if pp.get("do_accuracy"):
        keys.append("accuracy")
    if pp.get("run_esc"):
        kind = infer_test_type([{"name": n} for n in cycle_names])
        if kind == "OCV":
            keys.append("esc_ocv")
        elif kind == "Dynamic":
            keys.append("esc_dyn")
    return keys


def analyze_run(run_dir, cfg=None):
    """
    The analyses a script asks for, on a finished run; results go to
    <run>/analysis/. Returns a status dict (ok, written, errors, message).
    """
    status = {"ok": False, "written": [], "errors": [], "message": ""}
    try:
        ds = load_run(run_dir)
    except Exception as exc:
        status["errors"].append(str(exc))
        status["message"] = "Analysis: %s" % exc
        return status
    if cfg is None:
        cfg = (ds.protocol or {}).get("postprocess") or {}
    keys = post_analyses(cfg, [n for _c, n in ds.cycles])
    params = {"esc_dyn": {"poles": cfg.get("esc_numpoles", 3),
                          "hysteresis": "yes" if cfg.get("esc_do_hyst", True) else "no",
                          "model": cfg.get("esc_ocv_model_path", "")}}
    out = os.path.join(run_dir, ANALYSIS_DIRNAME)
    for key in keys:
        try:
            res = run_analysis(key, [ds], params.get(key))
            status["written"].append(save_result(res, out))
            keep_models(res, [ds])
            status.setdefault("headlines", []).append(
                "%s: %s" % (res["title"], res["headline"][0] if res["headline"] else ""))
        except Exception as exc:
            status["errors"].append("%s: %s" % (ANALYSIS_BY_KEY[key]["label"], exc))
    status["ok"] = bool(status["written"])
    if not keys:
        status["message"] = "No analysis requested by the script"
    elif status["ok"] and not status["errors"]:
        status["message"] = "Analysis done: %d result(s) in %s" % (len(status["written"]), out)
    elif status["ok"]:
        status["message"] = "Analysis done with %d problem(s)" % len(status["errors"])
    else:
        status["message"] = "Analysis failed: " + "; ".join(status["errors"][:2])
    return status

# END OF ANALYSIS ENGINE


_analysis_worker = None       # module-level handle keeps the thread alive


# =============================================================================
# RUN END  -  stopping a run, and the analysis after a completed one
# -----------------------------------------------------------------------------
# The post-run analysis itself is analyze_run() (ANALYSIS ENGINE); these
# functions connect it to the runner and the Experimentation tab.
# =============================================================================

run_postprocess = {}        # the analyses the program in the step editor asks for


def _postproc_collect_cfg():
    """The post-run analysis record of the program in the step editor."""
    return dict(run_postprocess)


def _postproc_apply_cfg(cfg):
    """Take a script's post-run analysis record (on Apply or Resume)."""
    global run_postprocess
    run_postprocess = dict(cfg or {})
    try:
        _postproc_refresh_indicator()
    except NameError:
        pass


def _run_options_from_script(script):
    """A script's data interval, analyses and live SOC become the program's. The
    tick boxes next to Start show them and can still be changed for one run."""
    global run_log_interval_s
    script = script or {}
    run_log_interval_s = script_log_interval(script)
    try:
        postrun_check.setChecked(True)        # disabled when there is nothing to run
        livesoc_check.setChecked(bool(script.get("live_soc", False)))
    except NameError:
        pass
    _postproc_apply_cfg(script.get("postprocess") or {})


def _pp_set_busy(flag):
    global _pp_busy
    _pp_busy = bool(flag)


def _postproc_on_finished(result, err=None):
    """Report the outcome of the analysis after a run."""
    _pp_set_busy(False)
    if err:
        result = {"ok": False, "message": "Analysis failed: %s" % err, "errors": [err]}
    msg = result.get("message", "Analysis finished.")
    pp_status_label.setText(msg)
    set_role(pp_status_label, "muted" if result.get("ok") else "fault")
    log_message(msg)
    for line in result.get("headlines", []):
        log_message("  " + line)
    for e in result.get("errors", []):
        log_message("  analysis: %s" % e)
    for folder in result.get("written", []):
        try:
            _an_add_result(load_result(folder))
        except Exception:
            pass


def _postproc_launch(run_dir):
    """After a completed run: the script's analyses, in the background."""
    if not postrun_check.isChecked() or not run_dir or not os.path.isdir(run_dir):
        return
    cfg = _postproc_collect_cfg()
    if not post_analyses(cfg, [c.get("name", "") for c in ccycles]):
        return
    pp_status_label.setText("Analysing the run...")
    set_role(pp_status_label, "muted")
    log_message("Analysis after the run started on %s" % run_dir)
    _pp_set_busy(True)
    run_job(lambda: analyze_run(run_dir, cfg), _postproc_on_finished)


def custom_stop(interrupted=True, how="now", status=None):
    """
    Stop the custom program and return to the state right after Connect.

    Cell off, potentiostatic, current range from the Device page, live idle
    graph - still connected. interrupted=False is a normal finish; `how` says
    which stop was used ("now", "after this step", "after this cycle").
    """
    global state, custom_stop_request
    if state not in (States.Measuring_Custom, States.Paused_Custom):
        check_state([States.Measuring_Custom])   # shows the usual message
        return
    set_cell_status(False)
    _live_soc_stop()
    # Guard close - _custom_advance_cycle already closes intermediate files,
    # and an interruption mid-transition could otherwise crash here.
    try:
        if custom_outputfile_raw and not custom_outputfile_raw.closed:
            custom_outputfile_raw.close()
    except Exception:
        pass
    if interrupted:
        msg = ("Custom program stopped (%s) on cycle %d/%d step %d."
               % (how, custom_currentcycle + 1, len(ccycles), custom_currentstep + 1))
    else:
        msg = "Custom program finished. %d cycle(s) complete." % len(ccycles)
    log_message(msg)
    _seq_info = (run_record or {}).get("sequence")
    _final = status or ("stopped" if interrupted else "completed")
    run_end(_final, how=how)
    custom_stop_request = None
    # Same sequence as the Connect button.
    try:
        set_control_mode(False)
        set_current_range()
    except Exception as exc:
        log_message("Could not reset control mode/range: %s" % exc)
    # Post-process only a run that completed: an interrupted run has a
    # partial final cycle, and summarising that produces misleading
    # per-cycle numbers.
    if not interrupted:
        try:
            _postproc_launch(custom_directory)
        except Exception as _pp_exc:
            log_message("Could not start the analysis after the run: %s" % _pp_exc)
    custom_run_info_label.setText(msg)
    # Reset live status display
    try:
        custom_live_cycle_label.setText("-")
    except NameError:
        pass
    custom_live_step_label.setText("-")
    custom_live_soc_label.setText("")
    custom_live_mode_label.setText("No program running")
    custom_live_note_label.setVisible(False)
    custom_live_setpoint_label.setText("-")
    custom_live_dither_label.setVisible(False)
    custom_live_time_label.setText("-")
    _live_sequence_refresh()
    state = States.Idle_Init
    _end_step_detach()
    runctl_refresh()
    seq_after_run(_seq_info, _final, custom_directory)


# =============================================================================
# RUN CONTROL  -  pause, skip, staged stops, run record, crash recovery
# -----------------------------------------------------------------------------
# Everything about a run's progress is kept in the run folder's existing
# run_metadata.json - no extra files per run:
#
#   "status"     running | paused | completed | stopped | interrupted
#   "checkpoint" where the run is (overwritten in place): cycle, step, when the
#                step started, cycle start time, CSV path, profile/servo state
#   "events"     what happened, in order: started, step end (with the reason),
#                paused, resumed, stopped, finished, interrupted
#
# The only other file is the per-user settings file (WORKSPACE section), which
# holds a pointer to the active run so an interrupted run can be found again.
# Charge/energy and the data-point count are NOT checkpointed: on resume they
# are read back from the last row of the cycle CSV, which is written line by
# line and therefore always the most recent truth.
# =============================================================================

# -- cell safety limits ------------------------------------------------------
# Optional, per cell, in cell.json. Only the limits the user entered for that
# cell are enforced - nothing is assumed or derived from vmin/vmax. Without
# them a run is bounded only by its own step limits and the MYSTAT's limits.

SAFETY_FIELDS = (
    ("safety_vmin", "Abort below", "V"),
    ("safety_vmax", "Abort above", "V"),
    ("safety_ichg_mA", "Max charge current", "mA"),
    ("safety_idis_mA", "Max discharge current", "mA"),
)
SAFETY_TRIP_SAMPLES = 3          # consecutive readings beyond a limit (~0.3 s)


def cell_safety(facts):
    """The safety limits set for a cell, as {key: float}; {} if none."""
    out = {}
    for k, _lbl, _u in SAFETY_FIELDS:
        v = (facts or {}).get(k)
        if v in (None, ""):
            continue
        try:
            out[k] = float(v)
        except (TypeError, ValueError):
            pass
    return out


def safety_text(lim):
    if not lim:
        return "none"
    parts = []
    if "safety_vmin" in lim:
        parts.append("V >= %g V" % lim["safety_vmin"])
    if "safety_vmax" in lim:
        parts.append("V <= %g V" % lim["safety_vmax"])
    if "safety_ichg_mA" in lim:
        parts.append("charge <= %g mA" % lim["safety_ichg_mA"])
    if "safety_idis_mA" in lim:
        parts.append("discharge <= %g mA" % lim["safety_idis_mA"])
    return ", ".join(parts)


def safety_problems(cycles, lim):
    """
    Steps of a CONCRETE program that would command something beyond the cell's
    safety limits. Voltage-controlled steps cannot be checked for current in
    advance (the cell decides it); those are caught while running.
    """
    if not lim:
        return []
    vlo, vhi = lim.get("safety_vmin"), lim.get("safety_vmax")
    ich, idis = lim.get("safety_ichg_mA"), lim.get("safety_idis_mA")
    out = []

    def num(x):
        try:
            return None if is_expression(x) else float(x)
        except (TypeError, ValueError):
            return None

    def chk_i(i, what):
        if i is None:
            return
        if i > 0 and ich is not None and i > ich + 1e-9:
            out.append("%s %.4g mA exceeds max charge current %g mA" % (what, i, ich))
        if i < 0 and idis is not None and -i > idis + 1e-9:
            out.append("%s %.4g mA exceeds max discharge current %g mA" % (what, -i, idis))

    def chk_v(v, what):
        if v is None:
            return
        if vlo is not None and v < vlo - 1e-9:
            out.append("%s %.4g V is below abort limit %g V" % (what, v, vlo))
        if vhi is not None and v > vhi + 1e-9:
            out.append("%s %.4g V is above abort limit %g V" % (what, v, vhi))

    for ci, cyc in enumerate(cycles or []):
        for si, st in enumerate(cyc.get("steps", [])):
            n0 = len(out)
            m = st.get("mode")
            if m in (2, 3):
                chk_i(num(st.get("value")), "current")
                if st.get("acclimate"):
                    chk_i(num(st.get("acclimate_start")), "ramp start")
                if m == 3:
                    i = num(st.get("value")) or 0.0
                    if i > 0:
                        chk_v(num(st.get("vmax")), "charge target")
                    elif i < 0:
                        chk_v(num(st.get("vmin")), "discharge target")
            elif m in (0, 1):
                chk_v(num(st.get("value")), "held voltage")
            elif m == 6:
                v, a = num(st.get("value")), num(st.get("amplitude")) or 0.0
                if v is not None:
                    chk_v(v + a, "dither peak")
                    chk_v(v - a, "dither trough")
            elif m == 4:
                chk_v(num(st.get("value")), "target voltage")
                chk_i(num(st.get("imax")), "current window top")
                chk_i(num(st.get("imin")), "current window bottom")
            elif m == 5 or (m == 7 and st.get("control", "I") == "I"):
                data = [float(x) for x in st.get("profile_data", []) or []]
                if data:
                    chk_i(max(data), "profile peak")
                    chk_i(min(data), "profile peak")
            elif m == 7:
                data = [float(x) for x in st.get("profile_data", []) or []]
                if data:
                    chk_v(max(data), "waveform voltage")
                    chk_v(min(data), "waveform voltage")
                chk_i(num(st.get("imax")), "current window top")
                chk_i(num(st.get("imin")), "current window bottom")
            for k in range(n0, len(out)):
                out[k] = "cycle %d '%s' step %d: %s" % (ci + 1, cyc.get("name", ""),
                                                        si + 1, out[k])
    return out


# -- per-user settings file ---------------------------------------------------
# One JSON file per user (not per data folder): the workspace layout and the
# pointer to the active run. Set MYSTATLAB_SETTINGS to use another path.

def settings_path():
    p = os.environ.get("MYSTATLAB_SETTINGS") or os.environ.get("PALSTAT_SETTINGS")
    if p:
        return p
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.expanduser("~/Library/Application Support")
    else:
        base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    path = os.path.join(base, "MYSTATLab", "settings.json")
    legacy = os.path.join(base, "palstat", "settings.json")   # before the rename
    if not os.path.exists(path) and os.path.exists(legacy):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(legacy) as src, open(path, "w") as dst:
                dst.write(src.read())
        except OSError:
            return legacy
    return path


_settings_cache = None


def settings_all():
    global _settings_cache
    if _settings_cache is None:
        try:
            with open(settings_path()) as f:
                _settings_cache = json.load(f)
            if not isinstance(_settings_cache, dict):
                _settings_cache = {}
        except Exception:
            _settings_cache = {}
    return _settings_cache


def settings_get(key, default=None):
    return settings_all().get(key, default)


def settings_set(key, value):
    """Set one key. The file is read again first: other MYSTATLab windows (one
    per MYSTAT) write their own keys to it."""
    global _settings_cache
    _settings_cache = None
    s = settings_all()
    s[key] = value
    try:
        path = settings_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        atomic_write_json(path, s)
    except Exception as exc:
        _logger.warning("Could not save settings: %s", exc)


run_safety = {}                     # limits in force for the active run
run_safety_source = ""
_safety_count = {}                  # consecutive readings beyond each limit


def _safety_violation():
    """The first limit currently exceeded for SAFETY_TRIP_SAMPLES readings in a
    row, as a message - or None."""
    if not run_safety:
        return None
    checks = (
        ("safety_vmin", potential < run_safety.get("safety_vmin", -1e9),
         "voltage %.4f V below the abort limit %g V"),
        ("safety_vmax", potential > run_safety.get("safety_vmax", 1e9),
         "voltage %.4f V above the abort limit %g V"),
        ("safety_ichg_mA", current > run_safety.get("safety_ichg_mA", 1e9),
         "charge current %.3f mA above the limit %g mA"),
        ("safety_idis_mA", -current > run_safety.get("safety_idis_mA", 1e9),
         "discharge current %.3f mA above the limit %g mA"),
    )
    for key, bad, fmt in checks:
        if key not in run_safety:
            continue
        if bad:
            _safety_count[key] = _safety_count.get(key, 0) + 1
            if _safety_count[key] >= SAFETY_TRIP_SAMPLES:
                val = potential if key in ("safety_vmin", "safety_vmax") else abs(current)
                return key, fmt % (val, run_safety[key])
        else:
            _safety_count[key] = 0
    return None


def safety_tick():
    """Called on every reading while a run is active (running or paused).
    Returns True if the run was stopped."""
    hit = _safety_violation()
    if hit is None:
        return False
    key, msg = hit
    run_event("safety stop", limit=key, detail=msg, cycle=custom_currentcycle + 1,
              step=custom_currentstep + 1, V=round(potential, 4), I_mA=round(current, 4))
    custom_stop(interrupted=True, how="safety stop: " + msg, status="safety stop")
    log_message("SAFETY STOP - %s. Cell off." % msg)
    try:
        QtWidgets.QMessageBox.critical(mainwidget, "Safety stop",
            "The run was stopped and the cell switched off:\n\n%s\n\n"
            "The limit comes from this cell's safety limits (Library > Cells)." % msg)
    except Exception:
        pass
    return True


# -- end conditions at run time ----------------------------------------------
step_chg0 = 0.0                     # cycle charge/discharge Ah when the step began
step_dis0 = 0.0
_settle_buf = collections.deque()   # (step time s, V) for settling conditions


def _ends_reset():
    """New step: charge counted from here, settling history cleared."""
    global step_chg0, step_dis0
    step_chg0, step_dis0 = charge_capacity, discharge_capacity
    _settle_buf.clear()


def _ends_check(step, t_step):
    """(reason, then) of the first end condition met, or None."""
    ends = step.get("ends") or []
    if not ends:
        return None
    settle = [e for e in ends if e.get("kind") == "settled"]
    if settle:
        _settle_buf.append((t_step, potential))
        keep = max(float(e.get("window_s", 0)) for e in settle)
        while _settle_buf and _settle_buf[0][0] < t_step - keep:
            _settle_buf.popleft()
    passed = (charge_capacity - step_chg0) + (discharge_capacity - step_dis0)
    for e in ends:
        k, then = e.get("kind"), e.get("then", "next")
        try:
            v = float(e.get("value"))
        except (TypeError, ValueError):
            continue
        if k == "time" and t_step >= v:
            return "time %g s" % v, then
        if k == "charge" and passed >= v:
            return "charge %.4g mAh passed" % (passed * 1000.0), then
        if k == "v_above" and potential > v:
            return "voltage above %g V" % v, then
        if k == "v_below" and potential < v:
            return "voltage below %g V" % v, then
        if k == "i_below" and abs(current) < v:
            return "current below %g mA" % v, then
        if k == "settled":
            w = float(e.get("window_s", 0))
            if t_step < w:
                continue
            pts = [(t, V) for t, V in _settle_buf if t >= t_step - w]
            if len(pts) < 10:
                continue
            ta = np.array([p_[0] for p_ in pts])
            va = np.array([p_[1] for p_ in pts])
            ta = ta - ta.mean()
            den = float((ta * ta).sum())
            if den <= 0:
                continue
            slope = float((ta * (va - va.mean())).sum()) / den     # V/s
            rate = abs(slope) * 1000.0 * 3600.0                   # mV/h
            if rate < v:
                return "settled (%.3g mV/h over %g s)" % (rate, w), then
    return None


RUN_CHECKPOINT_EVERY_S = 30.0
RESUME_VOLTAGE_JUMP_V = 0.15        # larger change since the last row -> ask
custom_stop_request = None          # None | "step" | "cycle"
custom_skip_request = False
custom_pause_started = None
custom_run_base = ""
run_record = None                   # mirror of run_metadata.json during a run
run_last_checkpoint = 0.0
_RUN_TIMED_MODES = (0, 2, 4, 6, 8)  # resume continues the remaining time
_RUN_LIMIT_MODES = (1, 3)           # resume restarts the step (ends on its limit)


def _now_str():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def atomic_write_json(path, obj):
    """Write JSON so a crash mid-write never leaves a half file behind."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    os.replace(tmp, path)


def run_meta_load(run_dir):
    p = os.path.join(run_dir, "run_metadata.json")
    with open(p) as f:
        return json.load(f)


def _run_flush():
    if run_record is None:
        return
    try:
        atomic_write_json(os.path.join(run_record["output_directory"],
                                       "run_metadata.json"), run_record)
    except Exception as exc:
        log_message("Could not update run_metadata.json: %s" % exc)


def run_event(kind, **fields):
    """Append one entry to the run's record."""
    if run_record is None:
        return
    ev = {"t": _now_str(), "kind": kind}
    ev.update(fields)
    run_record.setdefault("events", []).append(ev)
    _run_flush()


def _run_status(status):
    if run_record is not None:
        run_record["status"] = status
        _run_flush()


def run_checkpoint():
    """Record where the run is. Cheap; called on every step/cycle change, pause,
    profile check, and every RUN_CHECKPOINT_EVERY_S seconds."""
    global run_last_checkpoint
    run_last_checkpoint = timeit.default_timer()
    if run_record is None:
        return
    try:
        csv_path = custom_outputfile_raw.name
    except Exception:
        csv_path = ""
    run_record["checkpoint"] = {
        "t": _now_str(),
        "wall_epoch": time.time(),
        "cycle": custom_currentcycle,
        "step": custom_currentstep,
        "n_cycles": len(ccycles),
        "step_started_cycle_s": custom_currentstepstarttime - custom_starttime,
        "cycle_started_epoch": time.time() - (timeit.default_timer() - custom_starttime),
        "csv": csv_path,
        "run_base": custom_run_base,
        "output_interval": output_interval,
        "dyn_check_total": dyn_check_total,
        "dyn_check_active": bool(dyn_check_active),
        "dither_current": dither_current,
        "step_chg0": step_chg0,
        "step_dis0": step_dis0,
        "last_V": potential,
        "last_I_mA": current,
    }
    _run_flush()


def run_begin(first_csv):
    """Called once a run has really started (after validation)."""
    global run_record, custom_stop_request, custom_skip_request, custom_stopped_early
    custom_stop_request = None
    custom_skip_request = False
    custom_stopped_early = ""
    # A run that never ended and is now being superseded is closed as
    # interrupted, so it does not stay "running" in the record forever.
    _old, _old_meta = run_find_interrupted()
    if _old and os.path.abspath(_old) != os.path.abspath(custom_directory):
        _old_meta.setdefault("events", []).append(
            {"t": _now_str(), "kind": "interrupted",
             "note": "not resumed; a new run was started"})
        _old_meta["status"] = "interrupted"
        try:
            atomic_write_json(os.path.join(_old, "run_metadata.json"), _old_meta)
        except Exception:
            pass
    try:
        run_record = run_meta_load(custom_directory)
    except Exception:
        run_record = {"schema_version": 3, "output_directory": custom_directory}
    run_record["schema_version"] = 3
    run_record["output_directory"] = custom_directory
    run_record["status"] = "running"
    run_record["started"] = _now_str()
    run_record["events"] = []
    run_record["safety_limits"] = dict(run_safety)
    run_record["safety_source"] = run_safety_source
    run_record["instrument"] = instrument_block_now()
    if _seq_run_info:
        run_record["sequence"] = dict(_seq_run_info)
    _unit_keep_record()
    run_event("started", cycles=len(ccycles), csv=os.path.basename(first_csv),
              unit=unit_info.get("name", ""))
    run_checkpoint()
    settings_set(active_run_key(), custom_directory)
    runctl_refresh()


def instrument_block_now():
    """The 'instrument' entry for the run starting now."""
    return instrument_block(unit_info, calibration_in_use(), calibration_device,
                            currentrange, adcread_interval, demo=DEMO_MODE)


def _unit_keep_record():
    """The unit's record in this data folder (the data folder may have been
    chosen after Connect)."""
    name = unit_info.get("name")
    if not name or load_unit(name) is not None:
        return
    try:
        rec = new_unit_record(name, dict(unit_info, calibration=calibration_device))
        save_unit(rec)
    except Exception as exc:
        log_message("Could not save the unit record: %s" % exc)


last_run_info = {}                  # the last run of this window: folder, status, end


def run_end(status, how=""):
    """Final status for the record; clears the active-run pointer."""
    global run_record, last_run_info
    if run_record is not None:
        if status == "completed":
            run_event("finished")
        else:
            run_event("stopped", how=how, cycle=custom_currentcycle + 1,
                      step=custom_currentstep + 1)
        run_record["finished"] = _now_str()
        inst = run_record.get("instrument")
        if isinstance(inst, dict):
            now_cal = calibration_in_use()
            inst["calibration_at_end"] = now_cal
            inst["calibration_changed_during_run"] = bool(
                calibration_diff(inst.get("calibration_at_start"), now_cal))
        _run_status(status)
        last_run_info = {"run": os.path.basename(str(run_record.get("output_directory", ""))),
                         "status": status, "finished": run_record["finished"]}
        if _run_cell_lock(run_record):
            lock_release(_run_cell_lock(run_record))
        _clear_active_run(run_record.get("output_directory", custom_directory))
    settings_set(active_run_key(), "")
    run_record = None


# -- how a run ends -------------------------------------------------------------
custom_stopped_early = ""           # set when a user stop sent the run to its ending step
END_STEP_LABEL = "end: open circuit"


def _end_step_attach():
    """Append the chosen ending (an open-circuit step) to the last cycle for
    this run. Returns False if the entered time is not usable."""
    _end_step_detach()
    try:
        choice = custom_end_combo.currentData()
    except NameError:
        return True
    if choice != "oc":
        return True
    try:
        minutes = float(str(custom_end_minutes.text()).strip())
    except ValueError:
        minutes = -1
    if minutes <= 0:
        _lib_msg("Start", "Enter how many minutes the open-circuit ending should "
                 "last (more than 0).", "warn")
        return False
    if not ccycles or not ccycles[-1].get("steps"):
        return True                     # empty program: let validation report it
    ccycles[-1]["steps"].append({"mode": MODE_OPEN_CIRCUIT, "duration": minutes * 60.0,
                                 "label": END_STEP_LABEL, "end_step": True})
    try:
        _custom_refresh_table()
    except Exception:
        pass
    return True


def _end_step_detach():
    """Remove the run's ending step so the step editor holds the user's own
    program again."""
    removed = False
    for cyc in ccycles or []:
        n = len(cyc.get("steps", []))
        cyc["steps"] = [st for st in cyc.get("steps", []) if not st.get("end_step")]
        removed = removed or len(cyc["steps"]) != n
    if removed:
        try:
            _custom_refresh_table()
        except Exception:
            pass


def _end_step_position():
    """(cycle, step) of the ending step, or None."""
    if ccycles and ccycles[-1].get("steps") and ccycles[-1]["steps"][-1].get("end_step"):
        return len(ccycles) - 1, len(ccycles[-1]["steps"]) - 1
    return None


def _custom_end_or_stop(how):
    """A user stop: go to the ending step if there is one (and we are not in
    it yet), otherwise stop now."""
    global state, custom_stopped_early, custom_stop_request, custom_currentstep
    global custom_prev_time, custom_prev_current, custom_prev_voltage
    pos = _end_step_position()
    if pos is None or (custom_currentcycle, custom_currentstep) == pos:
        custom_stop(interrupted=True, how=how)
        return
    if state == States.Paused_Custom:
        state = States.Measuring_Custom
        custom_prev_time = custom_prev_current = custom_prev_voltage = None
    run_event("step end", cycle=custom_currentcycle + 1, step=custom_currentstep + 1,
              reason="stopped by user (%s)" % how,
              duration_s=round(timeit.default_timer() - custom_currentstepstarttime, 1),
              V=round(potential, 4), I_mA=round(current, 4))
    custom_stopped_early = how
    custom_stop_request = None
    ci, si = pos
    if ci == custom_currentcycle:
        custom_currentstep = si
        custom_step_exec()
    else:
        _custom_advance_cycle(to_cycle=ci, to_step=si)
    run_event("ending step", after=how)
    _run_status("running")
    run_checkpoint()
    log_message("Stopped (%s): open-circuit ending step running." % how)
    runctl_refresh()


def custom_stop_clicked():
    _custom_end_or_stop("now")


def _start_runs_sequence():
    """Start runs the sequence when the Sequence box holds scripts (and no
    sequence is under way); otherwise the chosen script or the step editor."""
    try:
        return bool(seq_plan_paths) and not _seq_showing_run()
    except NameError:
        return False


def custom_start_stop_clicked():
    """The one Start button: stop a run, start the sequence, or start the chosen
    script (loaded for the cell first if needed) / the step editor's program."""
    if state in (States.Measuring_Custom, States.Paused_Custom):
        custom_stop_clicked()
        return
    if _start_runs_sequence():
        seq_start()
        return
    try:
        if not _exp_prepare_start():
            return
    except NameError:
        pass
    custom_start()


def custom_request_stop(when):
    """Stop after the current step or cycle ends."""
    global custom_stop_request
    if state not in (States.Measuring_Custom, States.Paused_Custom):
        return
    custom_stop_request = when
    run_event("stop requested", when="after this " + when)
    log_message("Will stop after this %s." % when)
    runctl_refresh()


def custom_skip_step():
    global custom_skip_request
    if state != States.Measuring_Custom:
        return
    custom_skip_request = True        # handled on the next tick of custom_update


def custom_pause_toggle():
    if state == States.Measuring_Custom:
        custom_pause()
    elif state == States.Paused_Custom:
        custom_resume_paused()


def custom_pause():
    """Cell off and the step clock frozen."""
    global state, custom_pause_started
    if state != States.Measuring_Custom:
        return
    set_cell_status(False)
    custom_pause_started = timeit.default_timer()
    state = States.Paused_Custom
    run_checkpoint()
    run_event("paused", cycle=custom_currentcycle + 1, step=custom_currentstep + 1)
    _run_status("paused")
    log_message("Paused on cycle %d step %d (cell off)."
                % (custom_currentcycle + 1, custom_currentstep + 1))
    runctl_refresh()


def _custom_reapply_hardware():
    """Put the current step's control mode, range and live setpoint back on the
    instrument without resetting the step's timers or playback position."""
    global currentrange
    step = ccycles[custom_currentcycle]["steps"][custom_currentstep]
    m = step["mode"]

    def _rng(i_mA):
        global currentrange
        currentrange = current_range_from_current(i_mA)
        hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
        set_current_range()

    if m in (0, 1):
        set_control_mode(False)
        set_output(0, step["value"])
    elif m in (2, 3):
        set_control_mode(True)
        r = abs(step["value"])
        if step.get("acclimate", False):
            r = max(r, abs(step.get("acclimate_start", 0)))
        _rng(r)
        set_output(1, ramp_current)
    elif m == 5:
        set_control_mode(True)
        _rng(max(abs(v) for v in step["profile_data"]))
        set_output(1, 0.0 if dyn_check_active else dyn_profile_current)
    elif m == 4:
        set_control_mode(True)
        _rng(max(abs(step.get("imin", 0.0)), abs(step.get("imax", 0.0))))
        set_output(1, dither_current)
    elif m == 7:
        if step.get("control", "I") == "V":
            set_control_mode(False)
            _rng(max(abs(step.get("imin", 0.0)), abs(step.get("imax", 0.0))))
            set_output(0, wf_output_value)
        else:
            set_control_mode(True)
            _rng(max(abs(v) for v in step["profile_data"]))
            set_output(1, wf_output_value)
    elif m == 6:
        set_control_mode(False)
        currentrange = step.get("curr_range", 1)
        hardware_manual_control_range_dropdown.setCurrentIndex(currentrange)
        set_current_range()
        set_output(0, chirp_v_set)
    elif m == MODE_OPEN_CIRCUIT:
        set_control_mode(False)


def custom_resume_paused():
    """Continue the paused step where it stopped."""
    global state, custom_currentstepstarttime, custom_prev_time
    global custom_prev_current, custom_prev_voltage
    if state != States.Paused_Custom:
        return
    paused_s = timeit.default_timer() - custom_pause_started
    custom_currentstepstarttime += paused_s       # the step clock did not run
    # Nothing is integrated across the pause; the next sample starts afresh.
    custom_prev_time = custom_prev_current = custom_prev_voltage = None
    _settle_buf.clear()                           # relaxation restarts after a pause
    _custom_reapply_hardware()
    _custom_cell_for_step()
    state = States.Measuring_Custom
    run_event("resumed", after="pause", paused_s=round(paused_s, 1))
    _run_status("running")
    run_checkpoint()
    log_message("Resumed after a %.0f s pause." % paused_s)
    runctl_refresh()


# ------------------------------------------------------------ recovery ------

def active_run_key():
    """The settings key that points at this unit's running run. Each named
    MYSTAT has its own, so each window recovers its own interrupted run."""
    name = unit_info.get("name") or UNIT_ARG
    return "active_run@" + name if name else "active_run"


def _interrupted_at(key):
    global _settings_cache
    _settings_cache = None                       # another window may have written
    d = settings_get(key, "")
    if not d or not os.path.isdir(d):
        return None, None
    try:
        meta = run_meta_load(d)
    except Exception:
        return None, None
    if meta.get("status") in ("running", "paused"):
        return d, meta
    return None, None


def run_find_interrupted():
    """(run_dir, metadata) of a run of this unit that never ended, or (None, None).
    A run recorded under the unnamed pointer is offered too, unless it was made
    on another named unit."""
    key = active_run_key()
    d, meta = _interrupted_at(key)
    if d is None and key != "active_run":
        d, meta = _interrupted_at("active_run")
        if d is not None:
            made_on = ((meta.get("instrument") or {}).get("name") or "")
            if made_on and made_on != (unit_info.get("name") or UNIT_ARG):
                return None, None
    if d is not None:
        holder = lock_holder(_run_cell_lock(meta), CELL_LOCK_OTHER_HOST_STALE_S) \
            if _run_cell_lock(meta) else None
        if holder is not None and holder.get("token") != unit_token():
            return None, None                   # another window is running it
    return d, meta


def _run_cell_lock(meta):
    cid = (meta or {}).get("cell_id") or ""
    return cell_lock_path(cid) if cid else ""


def _clear_active_run(run_dir):
    """Clear whichever pointer points at run_dir."""
    for key in {active_run_key(), "active_run"}:
        if settings_get(key, "") and os.path.abspath(settings_get(key, "")) == \
                os.path.abspath(run_dir):
            settings_set(key, "")


def _csv_last_row(path, step_number):
    """
    The last data row of a cycle CSV as a dict, plus the last row that belongs
    to step_number (1-based) - or None for either if there is none.
    """
    last, last_step = None, None
    try:
        with open(path, encoding="utf-8") as f:
            next(f, None)                                  # header
            for line in f:
                parts = line.rstrip("\n").split(",")
                if len(parts) < 12:
                    continue                               # a torn last line
                try:
                    row = {"points": float(parts[1]), "time": float(parts[2]),
                           "step": int(parts[3]), "V": float(parts[5]),
                           "I": float(parts[6]), "chg_Ah": float(parts[7]),
                           "dis_Ah": float(parts[8]), "chg_Wh": float(parts[9]),
                           "dis_Wh": float(parts[10])}
                except ValueError:
                    continue
                last = row
                if row["step"] == step_number:
                    last_step = row
    except OSError:
        pass
    return last, last_step


def run_close_interrupted():
    """Mark an interrupted run as finished-by-interruption, without resuming."""
    d, meta = run_find_interrupted()
    if d is None:
        _lib_msg("Interrupted run", "There is no interrupted run.", "info")
        return
    meta.setdefault("events", []).append({"t": _now_str(), "kind": "interrupted",
                                          "note": "closed without resuming"})
    meta["status"] = "interrupted"
    meta["finished"] = _now_str()
    try:
        atomic_write_json(os.path.join(d, "run_metadata.json"), meta)
    except Exception as exc:
        log_message("Could not update %s: %s" % (d, exc))
        return
    _clear_active_run(d)
    if _run_cell_lock(meta):
        lock_release(_run_cell_lock(meta), stale_too=True,
                     other_host_stale_s=CELL_LOCK_OTHER_HOST_STALE_S)
    log_message("Closed interrupted run %s." % os.path.basename(d))
    seq_after_run(meta.get("sequence"), "interrupted", d)
    runctl_refresh()


def run_resume_interrupted():
    """Resume a run that ended without a stop (crash, power or USB loss)."""
    global state, ccycles, custom_currentcycle, custom_currentstep
    global custom_starttime, custom_currentstepstarttime, custom_outputfile_raw
    global custom_directory, custom_run_base, output_interval, last_write_time
    global custom_data_points, charge_capacity, discharge_capacity
    global charge_energy, discharge_energy, custom_prev_time, custom_prev_current
    global custom_prev_voltage, power_accum_Ws, power_accum_s, custom_lines
    global run_record, dyn_check_total, dyn_check_active, dyn_check_start
    global dyn_check_sum, dyn_check_n, dyn_profile_index, dyn_profile_loop
    global dyn_profile_current, wf_index, wf_loop, wf_output_value, dither_current
    global custom_stop_request, custom_skip_request

    d, meta = run_find_interrupted()
    if d is None:
        _lib_msg("Resume run", "There is no interrupted run to resume.", "info")
        return
    if state != States.Idle:
        _lib_msg("Resume run", "Connect the MYSTAT first (Device), then resume.", "warn")
        return
    ck = meta.get("checkpoint") or {}
    try:
        prot, _w = read_script(os.path.join(d, "protocol.json"))
        cycles = prot.get("cycles") or []
        ci, si = int(ck["cycle"]), int(ck["step"])
        step = cycles[ci]["steps"][si]
    except Exception as exc:
        _lib_msg("Resume run", "This run cannot be resumed: its protocol.json or "
                 "checkpoint is missing or does not match (%s)." % exc, "err")
        return
    if script_has_expressions(cycles):
        _lib_msg("Resume run", "protocol.json still holds unresolved expressions; "
                 "cannot resume.", "err")
        return

    # Where the data stopped, from the CSV itself.
    csv_path = ck.get("csv", "")
    last, last_in_step = _csv_last_row(csv_path, si + 1)
    read_potential_current()              # a fresh reading, cell still off
    v_now = potential
    facts = load_cell_facts(meta.get("cell_id", "")) if meta.get("cell_id") else {}
    try:
        vmin, vmax = float(facts.get("vmin")), float(facts.get("vmax"))
    except (TypeError, ValueError):
        vmin = vmax = None
    if vmin is not None and not (vmin - 0.05 <= v_now <= vmax + 0.05):
        _lib_msg("Resume run", "The cell reads %.3f V, outside %s's limits "
                 "(%.3f - %.3f V). Check the connections and the cell; the run "
                 "was not resumed." % (v_now, meta.get("cell_id"), vmin, vmax), "err")
        return
    lim = dict(meta.get("safety_limits") or {})
    if lim and ((("safety_vmin" in lim) and v_now < lim["safety_vmin"]) or
                (("safety_vmax" in lim) and v_now > lim["safety_vmax"])):
        _lib_msg("Resume run", "The cell reads %.3f V, beyond this run's safety limits "
                 "(%s). The run was not resumed." % (v_now, safety_text(lim)), "err")
        return
    v_last = last["V"] if last else ck.get("last_V")
    gap_s = time.time() - float(ck.get("wall_epoch", time.time()))
    mode_name = CUSTOM_MODE_NAMES[step["mode"]]
    how = ("continues with the time that was left" if step["mode"] in _RUN_TIMED_MODES
           else "restarts and ends on its limit" if step["mode"] in _RUN_LIMIT_MODES
           else "continues at its saved playback position")
    text = ("Resume %s at cycle %d/%d ('%s'), step %d (%s)?\n\n"
            "Last checkpoint: %s (%.1f h ago).\n"
            "Cell voltage now %.4f V; last recorded %s.\n"
            "The step %s. The time column keeps running, so the gap shows."
            % (os.path.basename(d), ci + 1, len(cycles), cycles[ci]["name"], si + 1,
               mode_name, ck.get("t", "?"), gap_s / 3600.0, v_now,
               "%.4f V" % v_last if v_last is not None else "unknown", how))
    if v_last is not None and abs(v_now - v_last) > RESUME_VOLTAGE_JUMP_V:
        text += ("\n\nWARNING: the voltage moved %.0f mV since the last row - more "
                 "than rest relaxation usually explains. Is this the same cell?"
                 % (1000 * abs(v_now - v_last)))
    inst0 = meta.get("instrument") or {}
    made_on, now_on = inst0.get("name", ""), unit_info.get("name", "")
    if made_on and made_on != now_on:
        text += ("\n\nWARNING: this run was recorded on %s; this window is connected to "
                 "%s. The rest of the run will be recorded on %s."
                 % (made_on, now_on or "an unnamed MYSTAT", now_on or "that unit"))
    cal_diff = calibration_diff(inst0.get("calibration_at_start"), calibration_in_use()) \
        if inst0.get("calibration_at_start") else []
    if cal_diff and made_on == now_on:
        text += ("\n\nNOTE: the calibration in use differs from the run's start (%s)."
                 % "; ".join(cal_diff[:4]))
    if not _lib_ask("Resume run", text):
        return
    if _run_cell_lock(meta):
        ok_, holder = lock_acquire(_run_cell_lock(meta), CELL_LOCK_OTHER_HOST_STALE_S,
                                   unit=now_on, run=d)
        if not ok_:
            _lib_msg("Resume run", "Cell %s is being tested by another MYSTATLab window "
                     "(%s)." % (meta.get("cell_id"), holder.get("unit") or "unnamed MYSTAT"),
                     "err")
            return

    # Program and its analyses exactly as they were.
    _exp_install_program(cycles)
    try:
        if prot.get("postprocess"):
            _postproc_apply_cfg(prot["postprocess"])
    except Exception:
        pass
    custom_directory = d
    custom_run_base = ck.get("run_base", "") or custom_run_base
    output_interval = float(ck.get("output_interval", 5.0))
    custom_currentcycle, custom_currentstep = ci, si
    custom_stop_request = None
    custom_skip_request = False
    _select_cycle(ci)

    # The cycle CSV is appended to; no new file.
    custom_outputfile_raw = open(csv_path, "a", 1, encoding="utf-8")
    now = timeit.default_timer()
    custom_starttime = now - (time.time() - float(ck["cycle_started_epoch"]))
    custom_data_points = last["points"] if last else 0.0
    charge_capacity = last["chg_Ah"] if last else 0.0
    discharge_capacity = last["dis_Ah"] if last else 0.0
    charge_energy = last["chg_Wh"] if last else 0.0
    discharge_energy = last["dis_Wh"] if last else 0.0
    custom_prev_time = custom_prev_current = custom_prev_voltage = None
    power_accum_Ws = power_accum_s = 0.0
    custom_lines = 0
    last_write_time = now - custom_starttime

    custom_step_exec()                    # mode, range, setpoint, playback reset
    global step_chg0, step_dis0
    # charge counted for this step continues across the interruption
    step_chg0 = float(ck.get("step_chg0", charge_capacity))
    step_dis0 = float(ck.get("step_dis0", discharge_capacity))
    m = step["mode"]
    if m not in _RUN_LIMIT_MODES and last_in_step is not None:
        done = max(0.0, last_in_step["time"] - float(ck.get("step_started_cycle_s", 0.0)))
        custom_currentstepstarttime = timeit.default_timer() - done
        if m == 5:
            dyn_check_total = float(ck.get("dyn_check_total", 0.0))
            interval = step.get("profile_interval", 1.0)
            total = len(step["profile_data"]) * interval
            eff = max(0.0, done - dyn_check_total)
            dyn_profile_loop = int(eff / total)
            dyn_profile_index = min(int((eff % total) / interval),
                                    len(step["profile_data"]) - 1)
            dyn_profile_current = step["profile_data"][dyn_profile_index]
            if ck.get("dyn_check_active"):
                dyn_check_active = True           # a pending check starts over
                dyn_check_start = done
                dyn_check_sum, dyn_check_n = 0.0, 0
        elif m == 7:
            interval = step.get("profile_interval", 1.0)
            total = len(step["profile_data"]) * interval
            wf_loop = int(done / total)
            wf_index = min(int((done % total) / interval), len(step["profile_data"]) - 1)
            wf_output_value = step["profile_data"][wf_index]
        elif m == 4:
            dither_current = float(ck.get("dither_current", 0.0))
        _custom_reapply_hardware()
    _custom_cell_for_step()

    global run_safety, run_safety_source, _safety_count
    run_safety = lim                      # the limits this run started with
    run_safety_source = meta.get("safety_source", "")
    _safety_count = {}
    run_record = meta
    run_record["status"] = "running"
    if not isinstance(run_record.get("instrument"), dict):
        run_record["instrument"] = instrument_block_now()
    elif made_on != now_on or cal_diff:
        run_record.setdefault("instrument_changes", []).append(
            {"t": _now_str(), "at": "resume", "instrument": instrument_block_now()})
    run_event("resumed", after="interruption", gap_s=round(gap_s, 1),
              cycle=ci + 1, step=si + 1, V_last=v_last, V_now=round(v_now, 4),
              unit=now_on)
    settings_set(active_run_key(), d)
    run_checkpoint()
    state = States.Measuring_Custom
    log_message("Resumed %s at cycle %d step %d after a %.1f h gap."
                % (os.path.basename(d), ci + 1, si + 1, gap_s / 3600.0))
    runctl_refresh()


def runctl_refresh():
    """Labels and enabled state of the run controls for the current state."""
    running = state == States.Measuring_Custom
    paused = state == States.Paused_Custom
    active = running or paused
    try:
        _n_seq = len(seq_plan_paths) if (not active and _start_runs_sequence()) else 0
        custom_start_button.setText("Stop" if active else
                                    "Start sequence (%d scripts)" % _n_seq if _n_seq else
                                    "Start")
        custom_start_button.setMenu(custom_stop_menu if active else None)
        set_role(custom_start_button, "stop" if active else "primary")
        custom_start_button.setToolTip(
            "Stop: goes to the ending step if one was chosen, else stops now.\n"
            "The arrow offers stop after this step or this cycle." if active else
            "Starts the scripts in the Sequence box, one after another." if _n_seq else
            "Starts the script chosen under 'Cell and script' (filled in from the\n"
            "cell first), or the program in the step editor if none is chosen.")
        custom_pause_button.setEnabled(active)
        custom_pause_button.setText("Resume" if paused else "Pause")
        custom_skip_button.setEnabled(running)
        custom_end_combo.setEnabled(not active)
        custom_end_minutes.setEnabled(not active and custom_end_combo.currentData() == "oc")
        d = None if active else run_find_interrupted()[0]
        custom_interrupted_row.setVisible(d is not None)
    except NameError:
        return
    try:
        busy = seq_blocking()
        custom_start_button.setEnabled(active or not busy)
        if busy and not active:
            custom_start_button.setToolTip("The sequence starts its next script itself. "
                                           "Halt or abandon it on the Sequence box first.")
        exp_apply_btn.setEnabled(not busy)
        exp_cell_combo.setEnabled(not busy)
    except NameError:
        pass


# ------------------------------------------------- several units at once ------
# Each MYSTATLab window publishes its status every few seconds and picks up
# requests (stop, pause, show) that another window's Channels panel left for it.
# Timed by the wall clock, not the run clock.

_wall = time.monotonic
_units_t_status = -1e9
_units_t_request = -1e9


def _unit_status_now():
    active = state in (States.Measuring_Custom, States.Paused_Custom)
    st = {"unit": unit_info.get("name", ""), "port": unit_info.get("usb_port", ""),
          "unit_arg": UNIT_ARG, "connected": dev is not None, "demo": bool(DEMO_MODE),
          "state": ("paused" if state == States.Paused_Custom else
                    "running" if state == States.Measuring_Custom else
                    "idle" if dev is not None else "not connected"),
          "data_root": _root_dir(), "last_run": dict(last_run_info)}
    if dev is not None:
        st["V"], st["I_mA"] = float(potential), float(current)
    if active:
        try:
            cyc = ccycles[custom_currentcycle]
            st.update({
                "cell": (run_record or {}).get("cell_id", "") or "",
                "script": (globals().get("exp_loaded_script") or {}).get("name", ""),
                "run": os.path.basename(os.path.normpath(custom_directory)),
                "cycle": custom_currentcycle + 1, "n_cycles": len(ccycles),
                "cycle_name": cyc.get("name", ""), "step": custom_currentstep + 1,
                "n_steps": len(cyc.get("steps", [])),
                "mode": CUSTOM_MODE_NAMES[cyc["steps"][custom_currentstep]["mode"]],
                "started": (run_record or {}).get("started", "")})
        except Exception:
            pass
    if seq_state is not None and seq_state.get("status") in ("running", "waiting", "halted"):
        st["sequence"] = "%s %d/%d (%s)" % (seq_state["name"], int(seq_state.get("index", 0)) + 1,
                                           len(seq_state["items"]), seq_state["status"])
    return st


def units_tick(force=False):
    """Publish this window's status and act on requests (every second or two)."""
    global _units_t_status, _units_t_request
    now = _wall()
    if force or now - _units_t_request >= 1.0:
        _units_t_request = now
        req = take_unit_request()
        if req is not None:
            _units_handle_request(req)
    if force or now - _units_t_status >= UNIT_STATUS_EVERY_S:
        _units_t_status = now
        write_unit_status(_unit_status_now())
        if run_record is not None and _run_cell_lock(run_record):
            try:
                os.utime(_run_cell_lock(run_record), None)   # still running here
            except OSError:
                pass
        try:
            units_refresh_panel()
        except NameError:
            pass


def _units_handle_request(req):
    """A request from another window's Channels panel."""
    a = req.get("action")
    active = state in (States.Measuring_Custom, States.Paused_Custom)
    log_message("Request from another MYSTATLab window: %s." % a)
    if a == "show":
        try:
            win.showNormal()
            win.raise_()
            win.activateWindow()
        except NameError:
            pass
        return
    if not active:
        return
    run_event("request from another window", action=a, from_pid=req.get("from_pid"))
    if a == "stop":
        _custom_end_or_stop("now")
    elif a in ("stop_step", "stop_cycle"):
        custom_request_stop("step" if a == "stop_step" else "cycle")
    elif a == "pause":
        custom_pause()
    elif a == "resume":
        custom_resume_paused()


# ------------------------------------------------------------ run sequences ----
# Execution of a sequence (see RUN SEQUENCES): which script runs, what happens
# when a run ends, and when the next one starts. The Sequence box on the
# Experimentation tab drives these.

seq_state = None            # this window's sequence record, or None
seq_path = ""               # its file
_seq_run_info = None        # set while the sequence starts one of its runs
_pp_busy = False            # the analysis after a run is still working
_seq_wait_since = 0.0


def sequence_key():
    """Settings key of this unit's sequence (like the active-run pointer)."""
    name = unit_info.get("name") or UNIT_ARG
    return "sequence@" + name if name else "sequence"


def seq_blocking():
    """A sequence owns the step editor: running, or about to start its next script."""
    return seq_state is not None and seq_state.get("status") in ("running", "waiting")


def seq_save():
    if seq_state is not None and seq_path:
        try:
            save_sequence_state(seq_state, seq_path)
        except Exception as exc:
            log_message("Could not save the sequence record: %s" % exc)


def _seq_refresh():
    try:
        seq_refresh_box()
    except NameError:
        pass
    try:
        runctl_refresh()
    except NameError:
        pass


def seq_load_pointer():
    """This unit's sequence from the settings (at start-up and after Connect).
    A sequence that was waiting for its next script when MYSTATLab closed is
    halted: it never starts a run by itself after a restart."""
    global seq_state, seq_path, _settings_cache
    _settings_cache = None
    p = settings_get(sequence_key(), "")
    if p and seq_state is not None and seq_path and \
            os.path.abspath(p) == os.path.abspath(seq_path):
        _seq_refresh()                  # already this window's (e.g. a reconnect)
        return
    seq_state, seq_path = None, ""
    if not p or not os.path.isfile(p):
        _seq_refresh()
        return
    try:
        st = load_sequence_state(p)
    except Exception:
        _seq_refresh()
        return
    seq_state, seq_path = st, p
    if st.get("status") == "waiting":
        st["status"] = "halted"
        st["halt_reason"] = "MYSTATLab was closed between two scripts"
        sequence_event(st, "halted", why=st["halt_reason"])
        seq_save()
    elif st.get("status") == "running":
        it = st["items"][int(st.get("index", 0))]
        # the data folder holding this record: <root>/cells/<cell>/sequences/<file>
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(p)))))
        meta = {}
        try:
            run = it.get("run", "")
            meta = run_meta_load(run if os.path.isabs(run) else os.path.join(root, run))
        except Exception:
            pass
        if meta.get("status") not in ("running", "paused"):
            st["status"] = "halted"
            st["halt_reason"] = "the run of %s ended outside the sequence (%s)" % (
                it.get("name"), meta.get("status", "no record"))
            sequence_event(st, "halted", why=st["halt_reason"])
            seq_save()
    _seq_refresh()


def seq_after_run(info, status, run_dir):
    """A run ended. If it was one of the sequence's: go on, or halt."""
    global seq_state, seq_path, _seq_wait_since
    if not info:
        return
    path = _abs_from_root(info.get("file", ""))
    if seq_state is None or os.path.abspath(path) != os.path.abspath(seq_path or ""):
        try:
            seq_state, seq_path = load_sequence_state(path), path
        except Exception as exc:
            log_message("The run belongs to a sequence whose record cannot be read (%s)."
                        % exc)
            return
    items = seq_state["items"]
    i = int(info.get("index", 1)) - 1
    name = items[i]["name"] if 0 <= i < len(items) else "?"
    if 0 <= i < len(items):
        items[i]["status"] = "completed" if status == "completed" else status
        items[i]["run"] = _rel_to_root(run_dir)
        items[i]["finished"] = _now_str()
    sequence_event(seq_state, "run ended", script=name, index=i + 1, status=status,
                   run=os.path.basename(os.path.normpath(run_dir)))
    nxt = sequence_next_index(seq_state)
    if status != "completed":
        seq_state["status"] = "halted"
        seq_state["halt_reason"] = "%s ended: %s" % (name, status)
    elif nxt is None:
        seq_state["status"] = "completed"
        seq_state["finished"] = _now_str()
        log_message("Sequence '%s' completed (%d runs)." % (seq_state["name"], len(items)))
    elif seq_state.get("stop_after_run"):
        seq_state["status"] = "halted"
        seq_state["stop_after_run"] = False
        seq_state["halt_reason"] = "stopped after %s, as asked" % name
    else:
        seq_state["status"] = "waiting"
        seq_state["index"] = nxt
        _seq_wait_since = _wall()
        log_message("Sequence: %s done; %s starts when the analysis has finished."
                    % (name, items[nxt]["name"]))
    if seq_state["status"] == "halted":
        sequence_event(seq_state, "halted", why=seq_state["halt_reason"])
        log_message("Sequence '%s' halted: %s. Continue or Abandon it on the Sequence box."
                    % (seq_state["name"], seq_state["halt_reason"]))
    elif seq_state["status"] == "completed":
        sequence_event(seq_state, "completed")
    seq_save()
    _seq_refresh()


def seq_tick():
    """Start the next script once the cell is idle and the analysis is done."""
    if seq_state is None or seq_state.get("status") != "waiting":
        return
    if dev is None or state != States.Idle or run_record is not None:
        return
    if _pp_busy and _wall() - _seq_wait_since < SEQUENCE_WAIT_FOR_ANALYSIS_S:
        return
    seq_start_item(int(seq_state["index"]))


def seq_start_item(i):
    """Put script i (as resolved when the sequence started) in the step editor,
    with its analyses and temperatures, and start it."""
    global _seq_run_info, exp_loaded_script
    it = seq_state["items"][i]
    cid = seq_state["cell_id"]
    try:
        k = exp_cell_combo.findText(cid)
        if k < 0:
            exp_refresh_cells()                     # the list may predate the cell
            k = exp_cell_combo.findText(cid)
        if k < 0:
            raise KeyError("cell %s is not in the data folder" % cid)
        exp_cell_combo.setCurrentIndex(k)
        _exp_install_program(it["cycles"])
        _run_options_from_script(it)
        tp = it.get("temperatures") or {}
        for key, w in (("test", exp_temp_test), ("ref", exp_temp_ref)):
            if tp.get(key) is not None:
                w.setText("%g" % float(tp[key]))
        exp_loaded_script = {"name": it["name"], "kind": it.get("kind", "concrete"),
                             "test_type": it.get("test_type", ""),
                             "temperatures": dict(tp), "cell": cid,
                             "path": _abs_from_root(it.get("path", ""))}
        exp_loaded_label.setText("Program: %s  (sequence '%s', %d of %d)" % (
            it["name"], seq_state["name"], i + 1, len(seq_state["items"])))
    except (KeyError, NameError) as exc:
        seq_state["status"] = "halted"
        seq_state["halt_reason"] = "%s could not be prepared (%s)" % (it["name"], exc)
        sequence_event(seq_state, "halted", why=seq_state["halt_reason"])
        seq_save()
        _seq_refresh()
        return
    _seq_run_info = {"file": _rel_to_root(seq_path), "name": seq_state["name"],
                     "index": i + 1, "count": len(seq_state["items"]), "script": it["name"]}
    try:
        custom_start()
    finally:
        _seq_run_info = None
    if state == States.Measuring_Custom:
        it["status"] = "running"
        it["run"] = _rel_to_root(custom_directory)
        it["started"] = _now_str()
        seq_state["status"] = "running"
        seq_state["index"] = i
        sequence_event(seq_state, "run started", script=it["name"], index=i + 1,
                       run=os.path.basename(os.path.normpath(custom_directory)))
        log_message("Sequence '%s': %d/%d %s started." % (seq_state["name"], i + 1,
                                                       len(seq_state["items"]), it["name"]))
    else:
        seq_state["status"] = "halted"
        seq_state["halt_reason"] = "%s did not start (see the message and the log)" % it["name"]
        sequence_event(seq_state, "halted", why=seq_state["halt_reason"])
    seq_save()
    _seq_refresh()


def units_shutdown():
    """The window closes: give up the unit and the status file."""
    global _unit_port_lock
    try:
        remove_unit_status()
        if _unit_port_lock:
            lock_release(_unit_port_lock)
            _unit_port_lock = ""
    except Exception:
        pass


##CUSTOM##






# =============================================================================
# DEMO CELL AND EXAMPLE DATA
# -----------------------------------------------------------------------------
# A made-up 50 mAh lithium-ion cell described by an ESC model. It drives
#   - the demo instrument ("python MYSTATLab.py --demo"): the window runs as with
#     a MYSTAT, but the readings come from this model in real time;
#   - "python MYSTATLab.py example DIR": a data folder with this cell and
#     simulated runs (OCV, dynamic, HPPC, GITT, rate) to try the analyses on.
# Everything it produces is marked as simulated.
# =============================================================================

DEMO_CELL_ID = "DEMO-50mAh"
DEMO_CELL = {"cell_id": DEMO_CELL_ID, "nominal_capacity_Ah": 0.05, "vmin": 3.0,
             "vmax": 4.2, "chemistry": "NMC/graphite (simulated demo cell)",
             "notes": "Not a real cell: MYSTATLab's built-in demo model."}


def _demo_ocv(z):
    """OCV of the demo cell (V) against SOC (0-1): smooth and increasing."""
    z = np.asarray(z, float)
    return (3.53 + 0.52 * z + 0.12 * z ** 2 - 0.45 * np.exp(-12.0 * z)
            - 0.02 * np.exp(-25.0 * (1.0 - z)) + 0.03 * np.tanh((z - 0.35) / 0.04)
            + 0.02 * np.tanh((z - 0.65) / 0.05))


def demo_model():
    """The demo cell's ESC model (one temperature, 25 C)."""
    soc = _esc_soc_grid()
    ocv0 = _demo_ocv(soc)
    v = np.arange(3.0 - 0.01, 4.2 + 0.02, 0.01).round(2)
    order = np.argsort(ocv0)
    soc0 = np.interp(v, ocv0[order], soc[order])
    ocv = {"OCV0": ocv0.tolist(), "OCVrel": [0.0] * soc.size, "SOC": soc.tolist(),
           "OCV": v.tolist(), "SOC0": soc0.tolist(), "SOCrel": [0.0] * v.size,
           "OCVeta": [0.998], "OCVQ": [0.05]}
    dyn = {"temps": [25.0], "etaParam": [0.998], "QParam": [0.05], "GParam": [60.0],
           "M0Param": [0.001], "MParam": [0.008], "R0Param": [0.6],
           "RCParam": [[15.0, 400.0]], "RParam": [[0.15, 0.25]],
           "SOC": soc.tolist(), "OCV0": ocv0.tolist(), "OCVrel": [0.0] * soc.size}
    return make_model(ocv, dyn, cell_id=DEMO_CELL_ID, name="Demo cell (true model)",
                      info={"simulated": True}, temperatures=[25.0])


class DemoMystat:
    """
    Stands in for the MYSTAT's USB device: answers the same commands
    (CELL ON/OFF, POTENTIOSTATIC/GALVANOSTATIC, RANGE n, DACSET, ADCREAD, the
    calibration reads and saves) with readings from the demo cell, advanced in
    real time. A named unit (--unit) has its own serial number and its own
    calibration in "flash" (offsets in the ADC counts, shunt factors), which
    the readings carry - so MYSTATLab's identification and conversion are
    exercised as with a real unit.
    """
    manufacturer = "MYSTATLab"
    product = "Demo MYSTAT (simulated cell - not a measurement)"
    serial_number = "DEMO"
    _FS = (250.0, 25.0, 0.25, 0.0025)          # mA at full DAC/ADC scale per range
    _flash = {}                                 # unit name -> stored calibration

    def __init__(self, soc=0.6, clock=None, seed=0, unit=None):
        self.cell = _EscCell(demo_model(), 25.0, soc)
        self.clock = clock or timeit.default_timer
        self.t_last = self.clock()
        self.on, self.gs, self.rng_i, self.code = False, False, 0, 0
        self.rng = np.random.default_rng(seed)
        self._reply = b"OK"
        self.i_now = 0.0
        self.unit = unit
        if unit:
            self.serial_number = "DEMO-" + _sanitize_name(unit)
            if unit not in DemoMystat._flash:
                h = [b for b in __import__("hashlib").sha256(unit.encode()).digest()]
                DemoMystat._flash[unit] = {
                    "pot": h[0] * 3 - 380, "cur": h[1] * 2 - 250,
                    "shunt": [1.0 + (h[2 + k] - 128) * 6e-5 for k in range(4)],
                    "dac_off": h[6] * 8 - 1000, "dac_gain": 524288 + h[7] * 40}
        self.flash = DemoMystat._flash.get(unit) if unit else None

    def _cal(self):
        """(potential offset, current offset, shunt factor of the range) in effect."""
        f = self.flash
        if not f:
            return 0.0, 0.0, 1.0
        return float(f["pot"]), float(f["cur"]), float(f["shunt"][self.rng_i])

    def _setpoint(self):
        pot, cur, sh = self._cal()
        if self.gs:
            return (self.code - int(round(cur / 4.0))) / 2.0 ** 19 * self._FS[self.rng_i] / sh
        return (self.code - int(round(pot / 4.0))) / 2.0 ** 19 * 13.4

    def _drive(self):
        """Current (mA, + = charge) the instrument would deliver now."""
        if not self.on:
            return 0.0
        lim = self._FS[self.rng_i]
        if self.gs:
            return max(-lim, min(lim, self._setpoint()))
        i = -1000.0 * self.cell.current_for(self._setpoint())
        return max(-lim, min(lim, i))

    def _advance(self):
        now = self.clock()
        dt = max(0.0, min(now - self.t_last, 60.0))
        self.t_last = now
        if dt > 0:
            self.cell.advance(-self.i_now / 1000.0, dt)
        self.i_now = self._drive()

    @staticmethod
    def _adc_bytes(value):
        code = int(round(value)) & ((1 << 22) - 1)        # 22-bit two's complement
        return bytes([code >> 16, (code >> 8) & 0xFF, code & 0xFF])

    def write(self, ep, data):
        data = bytes(data)
        self._advance()
        self._reply = b"OK"
        if data == b"CELL ON":
            self.on = True
        elif data == b"CELL OFF":
            self.on = False
        elif data == b"GALVANOSTATIC":
            self.gs = True
        elif data == b"POTENTIOSTATIC":
            self.gs = False
        elif data.startswith(b"RANGE "):
            self.rng_i = max(0, min(3, int(data[6:7]) - 1))
        elif data.startswith(b"DACSET "):
            self.code = dac_bytes_to_decimal(data[7:10])
        elif data in (b"OFFSETREAD", b"SHUNTCALREAD", b"DACCALGET") and not self.flash:
            self._reply = bytes([255] * 6)                 # nothing stored
        elif data == b"OFFSETREAD":
            self._reply = (decimal_to_dac_bytes(self.flash["pot"])
                           + decimal_to_dac_bytes(self.flash["cur"]))
        elif data == b"SHUNTCALREAD":
            self._reply = b"".join(float_to_twobytes((x - 1.0) * 1e5) for x in self.flash["shunt"])
        elif data == b"DACCALGET":
            self._reply = (decimal_to_dac_bytes(self.flash["dac_off"])
                           + decimal_to_dac_bytes(self.flash["dac_gain"] - 2 ** 19))
        elif data.startswith(b"OFFSETSAVE ") and self.flash is not None:
            self.flash["pot"] = int(round(dac_bytes_to_decimal(data[11:14])))
            self.flash["cur"] = int(round(dac_bytes_to_decimal(data[14:17])))
        elif data.startswith(b"SHUNTCALSAVE ") and self.flash is not None:
            self.flash["shunt"] = [1.0 + twobytes_to_float(data[13 + 2 * k:15 + 2 * k]) / 1e5
                                   for k in range(4)]
        elif data.startswith(b"DACCALSET ") and self.flash is not None:
            self.flash["dac_off"] = int(round(dac_bytes_to_decimal(data[10:13])))
            self.flash["dac_gain"] = int(round(dac_bytes_to_decimal(data[13:16]))) + 2 ** 19
        elif data == b"DACCAL" and self.flash is not None:
            self.flash["dac_off"] += int(self.rng.integers(-20, 21))    # a new calibration
            self.flash["dac_gain"] += int(self.rng.integers(-50, 51))
        elif data == b"ADCREAD":
            self.i_now = self._drive()
            pot, cur, sh = self._cal()
            v = self.cell.voltage(-self.i_now / 1000.0) + self.rng.normal(0, 2e-4)
            i = self.i_now + self.rng.normal(0, 2e-5 * self._FS[self.rng_i])
            self._reply = (self._adc_bytes(v / 13.4 * 2097152.0 + pot)
                           + self._adc_bytes(i / self._FS[self.rng_i] * sh * 2097152.0 + cur))

    def read(self, ep, n):
        return self._reply


# ---- example data folder -----------------------------------------------------------

EXAMPLE_RECIPES = {
    "OCV test": ("""script "OCV test"
temps 25 C / 25 C
post esc, summary
cycle "OCV S1"
  rest 2 h
  discharge at C/30 until vmin
  rest 2 h
cycle "OCV S2"
  rest 2 h
  discharge at C/30 until vmin
  rest 2 h
cycle "OCV S3"
  rest 2 h
  charge at C/30 until vmax
  rest 2 h
cycle "OCV S4"
  rest 2 h
  charge at C/30 until vmax
  hold vmax until charge current falls below C/100
  rest 2 h
""", 10.0),
    "Dynamic test": ("""script "Dynamic test"
temps 25 C / 25 C
post esc with hysteresis, 2 poles
cycle "Dynamic S1"
  rest 1 h
  discharge at 1C for 6 min
  play current profile UDDS every 1 s, peak C/2, until vmin, or after 70% of Q passed
cycle "Dynamic S2"
  rest 1 h
  discharge at C/30 until vmin
  rest 1 h
cycle "Dynamic S3"
  rest 1 h
  charge at C/3 until vmax
  hold vmax until charge current falls below C/100
  rest 1 h
""", 1.0),
    "HPPC": ("""script "HPPC"
post summary, ir
for each soc in 90, 70, 50, 30, 10
  cycle "HPPC {soc}pct"
    discharge at C/3 for 6 min
    rest 30 min
    discharge at 1C for 10 s, label "dis pulse {soc}"
    rest 40 s
    charge at 0.75C for 10 s, label "chg pulse {soc}"
    rest 40 s
end
""", 1.0),
    "GITT": ("""script "GITT"
cycle "GITT"
  repeat 8 times
    discharge at C/10 for 1 h, or below vmin then end cycle, label "pulse {n}"
    open circuit for 2 h, or when settled below 1 mV/h over 10 min
  end
""", 10.0),
    "Rate test": ("""script "Rate test"
post summary
for each rate in 0.2C, 0.5C, 1C, 2C
  repeat 2 times
    cycle "Rate {rate} r{n}"
      charge at C/5 until vmax
      hold vmax until charge current falls below C/50
      rest 10 min
      discharge at {rate} until vmin
      rest 10 min
  end
end
""", 5.0),
}


def _write_simulated_run(run_dir, name, payload, cycles, trace, interval, seed):
    """MYSTATLab run files from a simulated trace (1 s resolution)."""
    os.makedirs(os.path.join(run_dir, CSV_DIRNAME), exist_ok=True)
    rng = np.random.default_rng(seed)
    t0 = datetime.datetime(2026, 1, 5, 9, 0, 0)
    for c_idx, cyc in enumerate(cycles, 1):
        d = trace[trace["cycle"] == c_idx].reset_index(drop=True)
        if not len(d):
            continue
        t = d["time_s"].to_numpy(float); i = d["current_mA"].to_numpy(float)
        v = d["voltage_V"].to_numpy(float)
        tt = t - t[0]
        dq = np.concatenate([[0], 0.5 * (i[1:] + i[:-1]) * np.diff(t) / 3.6e6])
        de = np.concatenate([[0], 0.5 * (i[1:] * v[1:] + i[:-1] * v[:-1]) * np.diff(t) / 3.6e6])
        qc = np.cumsum(np.where(dq > 0, dq, 0)); qd = np.cumsum(np.where(dq < 0, -dq, 0))
        ec = np.cumsum(np.where(dq > 0, np.abs(de), 0)); ed = np.cumsum(np.where(dq < 0, np.abs(de), 0))
        stp = d["step"].to_numpy(int)
        # a row every `interval` seconds, plus the first and last row of every step
        keep = np.zeros(len(d), bool)
        keep[np.unique(np.searchsorted(tt, np.arange(0, tt[-1] + 1e-9, interval)))
             .clip(0, len(d) - 1)] = True
        # the runner's first reading of a step comes a moment after the step
        # begins; here it is the trace's second sample of the step (1 s in)
        chg = np.flatnonzero(np.diff(stp))
        keep[chg + 1] = False
        keep[chg] = True; keep[np.minimum(chg + 2, len(d) - 1)] = True
        keep[0] = True; keep[-1] = True
        path = os.path.join(run_dir, CSV_DIRNAME, "%s_cycle%02d_%s.csv"
                            % (DEMO_CELL_ID, c_idx, _sanitize_for_filename(cyc["name"])))
        with open(path, "w", encoding="utf-8") as f:
            f.write("Cycle_Index,Data_Points,Test_Time(s),Step_Index,Date_Time,"
                    "Voltage(V),Current(mA),Charge_Capacity(Ah),"
                    "Discharge_Capacity(Ah),Charge_Energy(Wh),Discharge_Energy(Wh),"
                    "Avg_Power(W),Step_Mode,Step_Config\n")
            n = 0
            for k in np.flatnonzero(keep):
                n += 1
                st = cyc["steps"][stp[k] - 1]
                vv = v[k] + rng.normal(0, 3e-4)
                ii = i[k] + rng.normal(0, 0.005)
                f.write('%d,%d,%e,%d,%s,%e,%e,%e,%e,%e,%e,%e,"%s","%s"\n' % (
                    c_idx, n, tt[k], stp[k],
                    (t0 + datetime.timedelta(seconds=float(t[k]))).strftime("%Y-%m-%d %H:%M:%S"),
                    vv, ii, qc[k], qd[k], ec[k], ed[k], vv * ii / 1000.0,
                    CUSTOM_MODE_NAMES[st["mode"]].replace('"', "'"),
                    _custom_step_summary(st).replace('"', "'")))
    with open(os.path.join(run_dir, "protocol.json"), "w") as f:
        json.dump(payload, f, indent=1)
    meta = {"schema_version": 2, "created": t0.strftime("%Y-%m-%d %H:%M:%S"),
            "output_directory": run_dir, "cell_id": DEMO_CELL_ID,
            "test_type": infer_test_type(cycles), "script": name,
            "script_temperatures_C": {"S1": 25.0, "S2": 25.0, "S3": 25.0, "S4": 25.0},
            "status": "completed", "events": [], "simulated": True,
            "note": "Simulated with MYSTATLab's demo cell model; not a measurement."}
    with open(os.path.join(run_dir, "run_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)


_PRECHARGE = """script "precharge"
cycle "precharge"
  charge at C/5 until vmax
  hold vmax until charge current falls below C/100
  rest 1 h
"""


def _compile_for_demo(text):
    payload, errors, _notes = parse_recipe(text)
    if errors:
        raise ValueError("example recipe: %s" % errors)
    cycles, _rep, errs = resolve_script(payload["cycles"], DEMO_CELL)
    if errs:
        raise ValueError("example recipe: %s" % errs)
    return dict(payload, cycles=cycles)


def write_example_library(root, names=None, log=print):
    """A data folder with the demo cell and simulated runs of EXAMPLE_RECIPES.
    Every run starts like a bench test: the cell is charged (CC-CV) and rested
    first, so the run begins in the state the end of a full charge leaves."""
    cdir = os.path.join(root, "cells", DEMO_CELL_ID)
    os.makedirs(os.path.join(cdir, "runs"), exist_ok=True)
    with open(os.path.join(cdir, "cell.json"), "w") as f:
        json.dump(dict(DEMO_CELL, schema_version=CELL_SCHEMA_VERSION), f, indent=2)
    model = demo_model()
    made = []
    for k, (name, (text, interval)) in enumerate(EXAMPLE_RECIPES.items()):
        if names and name not in names:
            continue
        payload = _compile_for_demo(text)
        cycles = payload["cycles"]
        cellsim = _EscCell(model, 25.0, 0.5)
        simulate_script(_compile_for_demo(_PRECHARGE)["cycles"], model, cell=DEMO_CELL,
                        max_points=1, sim=cellsim)
        steps, trace, warns = simulate_script(cycles, model, temp=25.0, cell=DEMO_CELL,
                                              max_points=0, sim=cellsim)
        run_dir = os.path.join(cdir, "runs", "2026-01-%02d_%s" % (5 + k, _sanitize_name(name)))
        _write_simulated_run(run_dir, name, payload, cycles, trace, interval, seed=k)
        made.append(run_dir)
        if log:
            log("%-13s %6.1f h simulated -> %s" % (name, trace["time_s"].iloc[-1] / 3600.0,
                                                   run_dir))
    return made


# =============================================================================
# COMMAND LINE
# -----------------------------------------------------------------------------
#   python MYSTATLab.py                       the window (needs PyQt5, pyqtgraph)
#   python MYSTATLab.py --demo                the window with a simulated MYSTAT
#   python MYSTATLab.py analyses              list the analyses and settings
#   python MYSTATLab.py analyze DATA... -a summary,ica [--set name=value ...]
#   python MYSTATLab.py check RECIPE.txt      compile a recipe, report problems
#   python MYSTATLab.py predict SCRIPT --model MODEL.json
#   python MYSTATLab.py example DIR           a data folder with simulated runs
# =============================================================================

DEMO_MODE = False
_CLI_COMMANDS = ("analyses", "analyze", "check", "predict", "example")


def _cli_parser():
    import argparse
    ap = argparse.ArgumentParser(prog="MYSTATLab.py", description=(
        "MYSTATLab %s - MYSTAT control and battery-test analysis. Without a command "
        "the window opens." % MYSTATLAB_VERSION))
    ap.add_argument("--version", action="version", version="MYSTATLab " + MYSTATLAB_VERSION)
    ap.add_argument("--demo", action="store_true",
                    help="open the window with a simulated MYSTAT and demo cell")
    ap.add_argument("--unit", default="", metavar="NAME",
                    help="the MYSTAT this window is for (several units: one window each)")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("analyses", help="list the analyses and their settings")
    a = sub.add_parser("analyze", help="analyse data without the window")
    a.add_argument("data", nargs="+", help="run folder(s), CSV folder(s) or file(s)")
    a.add_argument("-a", "--analysis", default="summary",
                   help="comma-separated keys (see 'analyses'), default summary")
    a.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="a setting of the analysis (repeatable)")
    a.add_argument("--instrument", help="read files with cellpy's loader, e.g. arbin_res")
    a.add_argument("--capacity", type=float, help="cell capacity (Ah) if not in the data")
    a.add_argument("--vmin", type=float); a.add_argument("--vmax", type=float)
    a.add_argument("--out", help="folder for results (default: the data's analysis folder)")
    a.add_argument("--no-figures", action="store_true", help="CSV only, no PNG/SVG")
    c = sub.add_parser("check", help="compile a recipe and report problems")
    c.add_argument("recipe")
    c.add_argument("--save", help="write the compiled script (.json) here")
    pr = sub.add_parser("predict", help="run a script on an ESC model")
    pr.add_argument("script", help="script .json or recipe .txt")
    pr.add_argument("--model", required=True, help="ESC model file (.json)")
    pr.add_argument("--soc", type=float, default=100.0, help="start SOC (%%)")
    pr.add_argument("--temp", type=float, help="temperature (C)")
    pr.add_argument("--capacity", type=float); pr.add_argument("--vmin", type=float)
    pr.add_argument("--vmax", type=float)
    pr.add_argument("--out", help="save the result in this folder")
    e = sub.add_parser("example", help="write a data folder with simulated runs")
    e.add_argument("folder")
    return ap


def _cli_cell(args, model=None):
    cell = {}
    for k, attr in (("nominal_capacity_Ah", "capacity"), ("vmin", "vmin"), ("vmax", "vmax")):
        if getattr(args, attr, None) is not None:
            cell[k] = getattr(args, attr)
    return cell


def _cli_print_result(res):
    print(result_text(res))


def cli_main(argv):
    """Handle a command line. Returns an exit code, or None to open the window."""
    global DEMO_MODE, UNIT_ARG
    argv = list(argv)
    if not argv:
        return None
    if argv[0] not in _CLI_COMMANDS and argv[0] not in ("--demo", "--version", "-h", "--help") \
            and not argv[0].startswith("--unit"):
        return None                       # e.g. Qt's own options: open the window
    try:
        args = _cli_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    if not args.cmd:
        DEMO_MODE = bool(args.demo)
        UNIT_ARG = _sanitize_name(args.unit, "") if args.unit else ""
        return None
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    try:
        if args.cmd == "analyses":
            print(describe_analyses())
            return 0
        if args.cmd == "example":
            write_example_library(args.folder)
            print("Open MYSTATLab, choose this folder as the data folder (Library > Cells), "
                  "and use the Analysis tab on cell %s." % DEMO_CELL_ID)
            return 0
        if args.cmd == "check":
            with open(args.recipe, encoding="utf-8") as f:
                payload, errors, notes = parse_recipe(f.read())
            for n in notes:
                print("note: %s" % n)
            if errors:
                for e_ in errors:
                    print(e_)
                return 1
            cyc = payload.get("cycles", [])
            print("OK: %d cycle(s), %d step(s)%s" % (
                len(cyc), sum(len(c.get("steps", [])) for c in cyc),
                "; needs the cell's " + ", ".join(script_requirements(cyc))
                if script_requirements(cyc) else ""))
            if args.save:
                with open(args.save, "w") as f:
                    json.dump(payload, f, indent=1)
                print("saved %s" % args.save)
            return 0
        if args.cmd == "predict":
            if args.script.lower().endswith(".json"):
                script = read_script(args.script)[0]
            else:
                with open(args.script, encoding="utf-8") as f:
                    script, errors, _n = parse_recipe(f.read())
                if errors:
                    print("\n".join(errors))
                    return 1
            model = load_model(args.model)
            ds = Dataset("cell", pandas.DataFrame(), cell=_cli_cell(args))
            p = {"model": args.model, "soc_start_pct": args.soc, "temp_C": args.temp}
            res = run_analysis("dryrun", [ds], p, script=script)
            res["sources"] = [args.script]
            _cli_print_result(res)
            if args.out:
                print("saved to %s" % save_result(res, args.out))
            return 0
        if args.cmd == "analyze":
            keys = [k.strip() for k in args.analysis.split(",") if k.strip()]
            bad = [k for k in keys if k not in ANALYSIS_BY_KEY]
            if bad:
                print("unknown analysis: %s (see 'MYSTATLab.py analyses')" % ", ".join(bad))
                return 2
            params = {}
            for kv in args.set:
                if "=" not in kv:
                    print("--set needs NAME=VALUE, got '%s'" % kv)
                    return 2
                k, v = kv.split("=", 1)
                params[k.strip()] = v.strip()
            cell = _cli_cell(args)
            dsets = []
            for src in args.data:
                ds = (load_cellpy(src, args.instrument, cell=cell) if args.instrument
                      else load_dataset(src, cell=cell))
                for k, v in cell.items():
                    ds.cell[k] = v
                dsets.append(ds)
            rc = 0
            for key in keys:
                try:
                    res = run_analysis(key, dsets, params)
                except Exception as exc:
                    print("%s: %s" % (ANALYSIS_BY_KEY[key]["label"], exc))
                    rc = 1
                    continue
                _cli_print_result(res)
                out = args.out or result_folder_for(dsets)
                print("-> %s\n" % save_result(res, out, figures=not args.no_figures))
                keep_models(res, dsets)
            return rc
    except Exception as exc:
        print("error: %s" % exc)
        return 1
    return 0


# =============================================================================
# SCRIPT STEP FIELDS  -  the fields of each mode, their defaults, summaries
# -----------------------------------------------------------------------------
# Used by the recipe compiler and by the Library editor.
# =============================================================================

SCRIPT_MODE_FIELDS = {
    0: [("value", "Voltage (V)"), ("duration", "Duration (s)")],
    1: [("value", "Voltage (V)"), ("imin", "I min (mA)"), ("imax", "I max (mA)")],
    2: [("value", "Current (mA)"), ("duration", "Duration (s)")],
    3: [("value", "Current (mA)"), ("vmin", "V min (V)"), ("vmax", "V max (V)")],
    4: [("value", "Target V (V)"), ("imin", "I min (mA)"), ("imax", "I max (mA)"),
        ("dither_step", "I step (mA)"), ("dither_tol", "Tolerance (V)"),
        ("duration", "Duration (s)")],
    5: [("peak_mA", "Peak I (mA)"), ("profile_interval", "Interval (s)"),
        ("vmin", "V min (V)"), ("vmax", "V max (V)"), ("max_loops", "Max loops"),
        ("check_duration", "0 mA check (s)")],
    6: [("value", "V center (V)"), ("amplitude", "Amplitude (V)"),
        ("chirp_K", "K"), ("chirp_exp", "Exponent"), ("duration", "Duration (s)"),
        ("curr_range", "Current range (0-3)")],
    7: [("control", "Control (V or I)"), ("profile_interval", "Interval (s)"),
        ("max_loops", "Max loops"), ("vmin", "V min (V)"), ("vmax", "V max (V)"),
        ("imin", "I min (mA)"), ("imax", "I max (mA)")],
    8: [("duration", "Duration (s)")],
}

# Defaults for a new step. Voltage limits default to the cell's own limits,
# since those are almost always cell-dependent - that is the point of a
# skeleton.
SCRIPT_MODE_DEFAULTS = {
    0: {"value": 3.7, "duration": 60.0},
    1: {"value": 3.7, "imin": -1.0, "imax": 1.0},
    2: {"value": 0.0, "duration": 60.0},
    3: {"value": "=-C/10", "vmin": "=vmin", "vmax": "=vmax"},
    4: {"value": 3.7, "imin": -5.0, "imax": 5.0, "dither_step": 0.1,
        "dither_tol": 0.005, "duration": 600.0},
    5: {"peak_mA": "=C/2", "profile_interval": 1.0, "vmin": "=vmin",
        "vmax": "=vmax", "max_loops": 0, "check_duration": 0.0},
    6: {"value": 3.7, "amplitude": 0.01, "chirp_K": 1.0, "chirp_exp": 1.0,
        "duration": 60.0, "curr_range": 1},
    7: {"control": "I", "profile_interval": 1.0, "max_loops": 1,
        "vmin": "=vmin", "vmax": "=vmax", "imin": -5.0, "imax": 5.0},
    8: {"duration": 600.0},
}

# Modes whose fields are all non-numeric apart from those listed.
_TEXT_FIELDS = {"control"}


def _parse_profile_file(fname):
    """One value per line; accepts 1 or 2 columns, whitespace or comma."""
    out = []
    with open(fname, "r") as fh:
        for line in fh:
            parts = line.replace(",", " ").split()
            if not parts:
                continue
            try:
                out.append(float(parts[1] if len(parts) >= 2 else parts[0]))
            except ValueError:
                continue            # header or comment line
    if not out:
        raise ValueError("no numeric data found")
    return out


def _step_summary_text(st):
    """One-line summary of a script step, showing expressions verbatim."""
    m = st.get("mode", 0)
    parts = []
    for k, lbl in SCRIPT_MODE_FIELDS.get(m, []):
        if k in st:
            v = st[k]
            parts.append("%s=%s" % (k, v if isinstance(v, str) else "%g" % v))
    if m in (5, 7):
        n = len(st.get("profile_raw", []) or [])
        parts.append("profile=%d pts" % n if n else "profile=NONE")
    if st.get("ends"):
        parts.append(ends_text(st))
    return "  ".join(parts)


if __name__ == "__main__":
    # Command-line use (analysis, demo) is handled before any window exists.
    _cli_rc = cli_main(sys.argv[1:])
    if _cli_rc is not None:
        sys.exit(_cli_rc)
    if QtWidgets is None:
        sys.exit("The MYSTATLab window needs PyQt5 and pyqtgraph "
                 "(pip install PyQt5 pyqtgraph): %s" % _QT_IMPORT_ERROR)
    # Set up the GUI - Main Window
    app = QtWidgets.QApplication([])
    apply_theme(app)
    win = QtWidgets.QMainWindow()
    win.setGeometry(300,300,1024,700)
    win.setWindowTitle(window_title())
    win.setWindowIcon(QtGui.QIcon('icon/icon.png'))

    potential_monitor, potential_monitor_box = make_groupbox_indicator("Measured potential","+#.### V")
    potential_monitor.setFont(QtGui.QFont("monospace", 32))
    current_monitor, current_monitor_box = make_groupbox_indicator("Measured current","+#.### mA")
    current_monitor.setFont(QtGui.QFont("monospace", 32))
    cell_status_monitor, cell_status_monitor_box = make_groupbox_indicator("Cell status","        ")
    cell_status_monitor.setFont(custom_size_font(14))
    control_mode_monitor, control_mode_monitor_box = make_groupbox_indicator("Control mode","             ")
    control_mode_monitor.setFont(custom_size_font(14))
    current_range_monitor, current_range_monitor_box = make_groupbox_indicator("Current range","     ")
    current_range_monitor.setFont(custom_size_font(14))
    # The five readouts live in one grid widget. The WORKSPACE section arranges
    # them: two rows (Classic) or one row (the strip in Rail / Two modes).
    readouts_widget = QtWidgets.QWidget()
    readouts_grid = QtWidgets.QGridLayout(readouts_widget)
    readouts_grid.setSpacing(4)
    readouts_grid.setContentsMargins(4, 4, 4, 4)
    READOUT_BOXES = (potential_monitor_box, current_monitor_box, cell_status_monitor_box,
                     control_mode_monitor_box, current_range_monitor_box)
    pyqtgraph.setConfigOptions(foreground=THEME["ink"], background=THEME["panel"],
                               antialias=True)

    # -- Custom-mode plot: control strip + its own plot widget --------------------
    _custom_plot_build()

    custom_plot_ctrl = QtWidgets.QWidget()
    _cpc = QtWidgets.QHBoxLayout(custom_plot_ctrl)
    _cpc.setContentsMargins(6, 2, 6, 2)
    _cpc.setSpacing(6)


    def _mk_channel_combo(default_key, allow_none=False):
        cb = QtWidgets.QComboBox()
        if allow_none:
            cb.addItem("<none>", "none")
        for k, lbl, unit in CUSTOM_PLOT_CHANNELS:
            cb.addItem("%s (%s)" % (lbl, unit) if unit else lbl, k)
        i = cb.findData(default_key)
        if i >= 0:
            cb.setCurrentIndex(i)
        return cb


    _cpc.addWidget(QtWidgets.QLabel("X:"))
    custom_plot_x_combo = _mk_channel_combo("time_s")
    _cpc.addWidget(custom_plot_x_combo)

    _cpc.addWidget(QtWidgets.QLabel("Y left:"))
    custom_plot_y1_combo = _mk_channel_combo("voltage_V")
    _cpc.addWidget(custom_plot_y1_combo)

    _cpc.addWidget(QtWidgets.QLabel("Y right:"))
    custom_plot_y2_combo = _mk_channel_combo("current_mA", allow_none=True)
    custom_plot_y2_combo.setToolTip(
        "Second y-axis. Set to <none> for a single shared axis.\n"
        "Voltage and current on one axis flattens the voltage trace.")
    _cpc.addWidget(custom_plot_y2_combo)

    _cpc.addWidget(QtWidgets.QLabel("Window:"))
    custom_plot_window_combo = QtWidgets.QComboBox()
    for _lbl, _sec in CUSTOM_PLOT_WINDOWS:
        custom_plot_window_combo.addItem(_lbl, _sec)
    custom_plot_window_combo.setCurrentIndex(1)          # 5 min
    custom_plot_window_combo.setToolTip(
        "How much history the live graph keeps.\n"
        "'Full run' retains everything and relies on downsampling.")
    _cpc.addWidget(custom_plot_window_combo)
    _cpc.addStretch(1)

    custom_plot_x_combo.currentIndexChanged.connect(lambda _=None: _custom_plot_apply_axes())
    custom_plot_y1_combo.currentIndexChanged.connect(lambda _=None: _custom_plot_apply_axes())
    custom_plot_y2_combo.currentIndexChanged.connect(lambda _=None: _custom_plot_apply_axes())
    custom_plot_window_combo.currentIndexChanged.connect(lambda _=None: _custom_plot_apply_window())

    # The live graph: its control strip above the plot.
    custom_plot_container = QtWidgets.QWidget()
    _cpv = QtWidgets.QVBoxLayout(custom_plot_container)
    _cpv.setContentsMargins(0, 0, 0, 0)
    _cpv.setSpacing(0)
    _cpv.addWidget(custom_plot_ctrl)
    _cpv.addWidget(custom_plot_widget)

    plot_stack = QtWidgets.QStackedWidget()      # one page; kept as the graph holder
    plot_stack.addWidget(custom_plot_container)

    tab_frame = QtWidgets.QTabWidget()
    # Resizable (the splitter that carries it is made in the WORKSPACE section).
    tab_frame.setMinimumWidth(305)
    tab_frame.resize(340, tab_frame.height())

    tabs = [None]*5
    tabs[0] = add_my_tab(tab_frame, "Hardware")
    # The former single "Custom" tab is split into Library (define cells, scripts
    # and analysis) and Experimentation (choose them and run). tabs[4] still holds
    # every custom widget; the two visible tabs take their group boxes by
    # reference, so no widget is recreated and every name stays valid.
    tabs[4] = QtWidgets.QWidget()
    library_tab = add_my_tab(tab_frame, "Library")
    experiment_tab = add_my_tab(tab_frame, "Experimentation")

    # Set up the GUI - Hardware tab
    hardware_vbox = QtWidgets.QVBoxLayout()
    hardware_vbox.setAlignment(QtCore.Qt.AlignTop)

    hardware_usb_box = QtWidgets.QGroupBox(title="USB Interface", flat=False)
    format_box_for_parameter(hardware_usb_box)
    hardware_usb_box_layout = QtWidgets.QVBoxLayout()
    hardware_usb_box.setLayout(hardware_usb_box_layout)
    hardware_usb_vid_pid_layout = QtWidgets.QHBoxLayout()
    hardware_usb_box_layout.addLayout(hardware_usb_vid_pid_layout)
    hardware_usb_vid = make_label_entry(hardware_usb_vid_pid_layout, "VID")
    hardware_usb_vid.setText(usb_vid)
    hardware_usb_pid = make_label_entry(hardware_usb_vid_pid_layout, "PID")
    hardware_usb_pid.setText(usb_pid)
    hardware_usb_connectButton = QtWidgets.QPushButton("Connect")
    hardware_usb_connectButton.clicked.connect(connect_disconnect_usb)
    hardware_usb_box_layout.addWidget(hardware_usb_connectButton)
    hardware_usb_box_layout.setSpacing(5)
    hardware_usb_box_layout.setContentsMargins(3,9,3,3)
    hardware_vbox.addWidget(hardware_usb_box)

    hardware_device_info_box = QtWidgets.QGroupBox(title="Device Information", flat=False)
    format_box_for_parameter(hardware_device_info_box)
    hardware_device_info_box_layout = QtWidgets.QVBoxLayout()
    hardware_device_info_box.setLayout(hardware_device_info_box_layout)
    hardware_device_info_text = QtWidgets.QLabel("Unit: not connected")
    hardware_device_info_text.setWordWrap(True)
    hardware_device_info_box_layout.addWidget(hardware_device_info_text)
    hardware_unit_rename_button = QtWidgets.QPushButton("Name / rename this unit...")
    hardware_unit_rename_button.setToolTip(
        "MYSTATLab recognises each MYSTAT by its USB serial (if unique), its stored\n"
        "calibration and its USB port, and records the name with every run.\n"
        "Use the label on the unit's box.")
    hardware_unit_rename_button.clicked.connect(lambda *_: unit_rename())
    hardware_device_info_box_layout.addWidget(hardware_unit_rename_button)
    hardware_device_info_box_layout.setSpacing(5)
    hardware_device_info_box_layout.setContentsMargins(3,9,3,3)
    hardware_vbox.addWidget(hardware_device_info_box)

    hardware_calibration_box = QtWidgets.QGroupBox(title="Calibration", flat=False)
    format_box_for_parameter(hardware_calibration_box)
    hardware_calibration_box_layout = QtWidgets.QVBoxLayout()
    hardware_calibration_box.setLayout(hardware_calibration_box_layout)
    hardware_calibration_dac_hlayout = QtWidgets.QHBoxLayout()
    hardware_calibration_box_layout.addLayout(hardware_calibration_dac_hlayout)
    hardware_calibration_dac_vlayout = QtWidgets.QVBoxLayout()
    hardware_calibration_dac_hlayout.addLayout(hardware_calibration_dac_vlayout)
    hardware_calibration_dac_offset = make_label_entry(hardware_calibration_dac_vlayout, "DAC Offset")
    hardware_calibration_dac_gain = make_label_entry(hardware_calibration_dac_vlayout, "DAC Gain")
    hardware_calibration_dac_calibrate_button = QtWidgets.QPushButton("Auto\nCalibrate")
    hardware_calibration_dac_calibrate_button.setMaximumHeight(100)
    hardware_calibration_dac_calibrate_button.clicked.connect(dac_calibrate)
    hardware_calibration_dac_hlayout.addWidget(hardware_calibration_dac_calibrate_button)

    hardware_calibration_offset_hlayout = QtWidgets.QHBoxLayout()
    hardware_calibration_box_layout.addLayout(hardware_calibration_offset_hlayout)
    hardware_calibration_offset_vlayout = QtWidgets.QVBoxLayout()
    hardware_calibration_offset_hlayout.addLayout(hardware_calibration_offset_vlayout)
    hardware_calibration_potential_offset = make_label_entry(hardware_calibration_offset_vlayout, "Pot. Offset")
    hardware_calibration_potential_offset.editingFinished.connect(offset_changed_callback)
    hardware_calibration_potential_offset.setText("0")
    hardware_calibration_current_offset = make_label_entry(hardware_calibration_offset_vlayout, "Curr. Offset")
    hardware_calibration_current_offset.editingFinished.connect(offset_changed_callback)
    hardware_calibration_current_offset.setText("0")
    hardware_calibration_adc_measure_button = QtWidgets.QPushButton("Auto\nZero")
    hardware_calibration_adc_measure_button.setMaximumHeight(100)
    hardware_calibration_adc_measure_button.clicked.connect(zero_offset)
    hardware_calibration_offset_hlayout.addWidget(hardware_calibration_adc_measure_button)

    hardware_calibration_shunt_resistor_layout = QtWidgets.QHBoxLayout()
    hardware_calibration_box_layout.addLayout(hardware_calibration_shunt_resistor_layout)
    hardware_calibration_shuntvalues = [make_label_entry(hardware_calibration_shunt_resistor_layout, "R%d"%i) for i in range(1,5)]
    for i in range(0,4):
        hardware_calibration_shuntvalues[i].editingFinished.connect(shunt_calibration_changed_callback)
        hardware_calibration_shuntvalues[i].setText("%.4f"%shunt_calibration[i])

    hardware_calibration_button_layout = QtWidgets.QHBoxLayout()
    hardware_calibration_get_button = QtWidgets.QPushButton("Load from device")
    hardware_calibration_get_button.clicked.connect(get_calibration)
    hardware_calibration_button_layout.addWidget(hardware_calibration_get_button)
    hardware_calibration_set_button = QtWidgets.QPushButton("Save to device")
    hardware_calibration_set_button.clicked.connect(set_calibration)
    hardware_calibration_button_layout.addWidget(hardware_calibration_set_button)

    hardware_calibration_box_layout.addLayout(hardware_calibration_button_layout)
    hardware_calibration_box_layout.setSpacing(3)
    hardware_calibration_box_layout.setContentsMargins(3,7,3,3)
    hardware_vbox.addWidget(hardware_calibration_box)

    hardware_manual_control_box = QtWidgets.QGroupBox(title="Manual Control", flat=False)
    format_box_for_parameter(hardware_manual_control_box)
    hardware_manual_control_box_layout = QtWidgets.QVBoxLayout()
    hardware_manual_control_box.setLayout(hardware_manual_control_box_layout)

    hardware_manual_control_cell_layout = QtWidgets.QHBoxLayout()
    hardware_manual_control_cell_layout.addWidget(QtWidgets.QLabel("Cell connection"))
    hardware_manual_control_cell_on_button = QtWidgets.QPushButton("On")
    hardware_manual_control_cell_on_button.clicked.connect(lambda: set_cell_status(True))
    hardware_manual_control_cell_layout.addWidget(hardware_manual_control_cell_on_button)
    hardware_manual_control_cell_off_button = QtWidgets.QPushButton("Off")
    hardware_manual_control_cell_off_button.clicked.connect(lambda: set_cell_status(False))
    hardware_manual_control_cell_layout.addWidget(hardware_manual_control_cell_off_button)
    hardware_manual_control_box_layout.addLayout(hardware_manual_control_cell_layout)

    hardware_manual_control_mode_layout = QtWidgets.QHBoxLayout()
    hardware_manual_control_mode_layout.addWidget(QtWidgets.QLabel("Mode"))
    hardware_manual_control_mode_potentiostat_button = QtWidgets.QPushButton("Potentiostatic")
    hardware_manual_control_mode_potentiostat_button.clicked.connect(lambda: set_control_mode(False))
    hardware_manual_control_mode_layout.addWidget(hardware_manual_control_mode_potentiostat_button)
    hardware_manual_control_mode_galvanostat_button = QtWidgets.QPushButton("Galvanostatic")
    hardware_manual_control_mode_galvanostat_button.clicked.connect(lambda: set_control_mode(True))
    hardware_manual_control_mode_layout.addWidget(hardware_manual_control_mode_galvanostat_button)
    hardware_manual_control_box_layout.addLayout(hardware_manual_control_mode_layout)

    hardware_manual_control_range_layout = QtWidgets.QHBoxLayout()
    hardware_manual_control_range_layout.addWidget(QtWidgets.QLabel("Current range"))
    hardware_manual_control_range_dropdown = QtWidgets.QComboBox()
    hardware_manual_control_range_dropdown.addItems(current_range_list)
    hardware_manual_control_range_layout.addWidget(hardware_manual_control_range_dropdown)
    hardware_manual_control_range_set_button = QtWidgets.QPushButton("Set")
    hardware_manual_control_range_set_button.clicked.connect(set_current_range)
    hardware_manual_control_range_layout.addWidget(hardware_manual_control_range_set_button)
    hardware_manual_control_box_layout.addLayout(hardware_manual_control_range_layout)

    hardware_manual_control_output_layout = QtWidgets.QHBoxLayout()
    hardware_manual_control_output_dropdown = QtWidgets.QComboBox()
    hardware_manual_control_output_dropdown.addItems(units_list)
    hardware_manual_control_output_layout.addWidget(hardware_manual_control_output_dropdown)
    hardware_manual_control_output_entry = QtWidgets.QLineEdit()
    hardware_manual_control_output_entry.returnPressed.connect(set_output_from_gui)
    hardware_manual_control_output_layout.addWidget(hardware_manual_control_output_entry)
    hardware_manual_control_output_set_button = QtWidgets.QPushButton("Set")
    hardware_manual_control_output_set_button.clicked.connect(set_output_from_gui)
    hardware_manual_control_output_layout.addWidget(hardware_manual_control_output_set_button)
    hardware_manual_control_box_layout.addLayout(hardware_manual_control_output_layout)

    hardware_manual_control_box_layout.setSpacing(5)
    hardware_manual_control_box_layout.setContentsMargins(3,9,3,3)

    hardware_vbox.addWidget(hardware_manual_control_box)

    hardware_log_box = QtWidgets.QGroupBox(title="Log to file", flat=False)
    format_box_for_parameter(hardware_log_box)
    hardware_log_box_layout = QtWidgets.QHBoxLayout()
    hardware_log_box.setLayout(hardware_log_box_layout)
    hardware_log_checkbox = QtWidgets.QCheckBox("Log")
    hardware_log_checkbox.stateChanged.connect(toggle_logging)
    hardware_log_box_layout.addWidget(hardware_log_checkbox)
    hardware_log_filename = QtWidgets.QLineEdit()
    hardware_log_box_layout.addWidget(hardware_log_filename)
    hardware_log_choose_button = QtWidgets.QPushButton("...")
    hardware_log_choose_button.setFixedWidth(32)
    hardware_log_choose_button.clicked.connect(lambda: choose_file(hardware_log_filename,"Choose where to save the log data"))
    hardware_log_box_layout.addWidget(hardware_log_choose_button)

    hardware_log_box_layout.setSpacing(5)
    hardware_log_box_layout.setContentsMargins(3,9,3,3)

    hardware_vbox.addWidget(hardware_log_box)

    hardware_vbox.setSpacing(6)
    hardware_vbox.setContentsMargins(3,3,3,3)

    tabs[0].setLayout(hardware_vbox)


    ########
    # Set up the GUI - Custom tab  (complete step-builder, no text file required)
    ########

    # -- Helper: one-line label + entry -------------------------------------------
    def _cfield(parent_layout, label_text, placeholder=""):
        row = QtWidgets.QHBoxLayout()
        lbl = QtWidgets.QLabel(label_text)
        lbl.setFixedWidth(100)
        ent = QtWidgets.QLineEdit()
        ent.setPlaceholderText(placeholder)
        row.addWidget(lbl)
        row.addWidget(ent)
        parent_layout.addLayout(row)
        return ent

    # -- Outer scroll area so the tab never clips ----------------------------------
    def _make_scroll_column():
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setFrameShape(QtWidgets.QFrame.NoFrame)
        inner = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(inner)
        v.setAlignment(QtCore.Qt.AlignTop)
        v.setSpacing(5)
        v.setContentsMargins(3, 3, 3, 3)
        sc.setWidget(inner)
        return sc, v


    library_scroll, library_vbox = _make_scroll_column()
    experiment_scroll, experiment_vbox = _make_scroll_column()

    # custom_vbox collects the Experimentation boxes while they are built; they
    # are moved into the Experimentation column once the whole window exists.
    LIBRARY_BOXES = ()
    custom_inner = QtWidgets.QWidget()
    custom_vbox = QtWidgets.QVBoxLayout(custom_inner)
    custom_vbox.setAlignment(QtCore.Qt.AlignTop)
    custom_vbox.setSpacing(5)
    custom_vbox.setContentsMargins(3, 3, 3, 3)

    # (There is no output-file box: a run is saved in its cell's folder, or in
    # <data folder>/runs/ without a cell. The data interval, the analyses after
    # the run and live SOC belong to the script; the two tick boxes next to Start
    # show them and can be changed for one run.)

    def _postproc_refresh_indicator():
        """Show what the program asks for, next to Start and in the live box."""
        names = [ANALYSIS_BY_KEY[k]["label"]
                 for k in post_analyses(run_postprocess, [c.get("name", "") for c in ccycles])]
        postrun_check.setEnabled(bool(names))
        bits = ["data every %g s" % script_log_interval({"log_interval_s": run_log_interval_s})]
        bits.append("analyses: " + (", ".join(names) if names else "none"))
        postrun_label.setText("From the script: " + "; ".join(bits) + ".")
        on = postrun_check.isChecked() and bool(names)
        custom_live_postproc_label.setText("Analysis after the run: %s"
                                           % (", ".join(names) if on else "off"))
        set_role(custom_live_postproc_label, "value" if on else "muted")


    # -- Cycles list ---------------------------------------------------------------
    # Each cycle holds its own ordered list of steps and produces its own CSV.
    # Single-click a row to swap the step editor to that cycle.
    # Double-click a name cell to rename inline.
    custom_cycles_box, _custom_cycles_body = make_foldable_box("Cycles")
    custom_cycles_layout = QtWidgets.QVBoxLayout()
    _custom_cycles_body.setLayout(custom_cycles_layout)

    custom_cycles_table = QtWidgets.QTableWidget(0, 3)
    custom_cycles_table.setHorizontalHeaderLabels(["#", "Name", "Steps"])
    custom_cycles_table.horizontalHeader().setStretchLastSection(False)
    custom_cycles_table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
    custom_cycles_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    custom_cycles_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    custom_cycles_table.setFixedHeight(110)
    custom_cycles_table.setColumnWidth(0, 30)
    custom_cycles_table.setColumnWidth(2, 60)
    # Single-click row swaps the displayed cycle; double-click on Name edits in place.
    custom_cycles_table.itemSelectionChanged.connect(custom_gui_cycle_selected)
    custom_cycles_table.itemChanged.connect(custom_gui_cycle_renamed)
    custom_cycles_layout.addWidget(custom_cycles_table)

    custom_cycles_btn_row = QtWidgets.QHBoxLayout()
    custom_btn_cycle_add    = QtWidgets.QPushButton("Add Cycle")
    custom_btn_cycle_remove = QtWidgets.QPushButton("Remove Cycle")
    custom_btn_cycle_up     = QtWidgets.QPushButton("\u25b2")
    custom_btn_cycle_down   = QtWidgets.QPushButton("\u25bc")
    custom_btn_cycle_clear  = QtWidgets.QPushButton("Clear All Cycles")
    for _btn, _fn in [(custom_btn_cycle_add,    custom_gui_cycle_add),
                      (custom_btn_cycle_remove, custom_gui_cycle_remove),
                      (custom_btn_cycle_up,     custom_gui_cycle_move_up),
                      (custom_btn_cycle_down,   custom_gui_cycle_move_down),
                      (custom_btn_cycle_clear,  custom_gui_cycle_clear_all)]:
        _btn.clicked.connect(_fn)
        custom_cycles_btn_row.addWidget(_btn)
    custom_cycles_layout.addLayout(custom_cycles_btn_row)
    custom_cycles_layout.setSpacing(4)
    custom_cycles_layout.setContentsMargins(0, 0, 0, 0)
    custom_vbox.addWidget(custom_cycles_box)

    # -- Step list -----------------------------------------------------------------
    custom_list_box, _custom_list_body = make_foldable_box("Step Sequence")
    custom_list_layout = QtWidgets.QVBoxLayout()
    _custom_list_body.setLayout(custom_list_layout)

    # Header label above the step table - always shows which cycle we're editing.
    custom_cycle_label = QtWidgets.QLabel("Editing:  Cycle 1 - Cycle 1")
    custom_cycle_label.setStyleSheet("color: %s; font-weight: bold; padding-bottom: 2px;" % THEME["trace"])
    custom_list_layout.addWidget(custom_cycle_label)

    custom_step_table = QtWidgets.QTableWidget(0, 3)
    custom_step_table.setHorizontalHeaderLabels(["#", "Mode", "Parameters"])
    custom_step_table.horizontalHeader().setStretchLastSection(True)
    custom_step_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    custom_step_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    custom_step_table.setFixedHeight(110)
    custom_step_table.setColumnWidth(0, 22)
    custom_step_table.setColumnWidth(1, 70)
    custom_step_table.itemSelectionChanged.connect(custom_gui_row_selected)
    custom_list_layout.addWidget(custom_step_table)

    custom_list_btn_row = QtWidgets.QHBoxLayout()
    custom_btn_up     = QtWidgets.QPushButton("\u25b2")
    custom_btn_down   = QtWidgets.QPushButton("\u25bc")
    custom_btn_remove = QtWidgets.QPushButton("Remove")
    custom_btn_clear  = QtWidgets.QPushButton("Clear All")
    for _btn, _fn in [(custom_btn_up,     custom_gui_move_up),
                      (custom_btn_down,   custom_gui_move_down),
                      (custom_btn_remove, custom_gui_remove_step),
                      (custom_btn_clear,  custom_gui_clear_all)]:
        _btn.clicked.connect(_fn)
        custom_list_btn_row.addWidget(_btn)
    custom_list_layout.addLayout(custom_list_btn_row)
    custom_list_layout.setSpacing(4)
    custom_list_layout.setContentsMargins(0, 0, 0, 0)
    custom_vbox.addWidget(custom_list_box)

    # -- Step editor ---------------------------------------------------------------
    custom_editor_box = QtWidgets.QGroupBox("Add / Edit Step")
    format_box_for_parameter(custom_editor_box)
    custom_editor_layout = QtWidgets.QVBoxLayout()
    custom_editor_box.setLayout(custom_editor_layout)

    # Mode selector row with inline '?' help button
    custom_mode_row = QtWidgets.QHBoxLayout()
    custom_mode_row.addWidget(QtWidgets.QLabel("Mode:"))
    custom_mode_dropdown = QtWidgets.QComboBox()
    custom_mode_dropdown.addItems(CUSTOM_MODE_NAMES)
    custom_mode_row.addWidget(custom_mode_dropdown)
    custom_editor_layout.addLayout(custom_mode_row)

    # Stacked pages - one per mode
    custom_editor_stack = QtWidgets.QStackedWidget()
    custom_mode_dropdown.currentIndexChanged.connect(custom_gui_mode_changed)

    # -- Page 0: PS - Hold V, Timed -----------------------------------------------
    _p0 = QtWidgets.QWidget(); _pl0 = QtWidgets.QVBoxLayout(_p0); _pl0.setContentsMargins(0,2,0,2)
    custom_f_ps_v = _cfield(_pl0, "Voltage (V):",      "e.g. 0.5")
    custom_f_ps_t = _cfield(_pl0, "Duration (s):",     "e.g. 60")
    custom_editor_stack.addWidget(_p0)

    # -- Page 1: PS - Hold V, Until I limit ---------------------------------------
    _p1 = QtWidgets.QWidget(); _pl1 = QtWidgets.QVBoxLayout(_p1); _pl1.setContentsMargins(0,2,0,2)
    custom_f_psi_v    = _cfield(_pl1, "Voltage (V):",   "e.g. 0.5")
    custom_f_psi_imin = _cfield(_pl1, "Imin (mA):",     "e.g. -10")
    custom_f_psi_imax = _cfield(_pl1, "Imax (mA):",     "e.g.  10")
    custom_editor_stack.addWidget(_p1)

    # -- Page 2: GS - Hold I, Timed -----------------------------------------------
    _p3 = QtWidgets.QWidget(); _pl3 = QtWidgets.QVBoxLayout(_p3); _pl3.setContentsMargins(0,2,0,2)
    custom_f_gs_i = _cfield(_pl3, "Current (mA):",  "e.g. 1.0")
    custom_f_gs_t = _cfield(_pl3, "Duration (s):", "e.g. 60")
    custom_f_gs_accl_cb = QtWidgets.QCheckBox("Acclimate (ramp to target)")
    _pl3.addWidget(custom_f_gs_accl_cb)
    custom_f_gs_accl_frame = QtWidgets.QWidget()
    _accl_lay3 = QtWidgets.QVBoxLayout(custom_f_gs_accl_frame)
    _accl_lay3.setContentsMargins(15, 0, 0, 0)
    custom_f_gs_accl_start = _cfield(_accl_lay3, "Start I (mA):", "e.g. 1.0")
    custom_f_gs_accl_rate  = _cfield(_accl_lay3, "Rate (mA/s):",  "e.g. 0.5")
    custom_f_gs_accl_frame.setVisible(False)
    custom_f_gs_accl_cb.toggled.connect(custom_f_gs_accl_frame.setVisible)
    _pl3.addWidget(custom_f_gs_accl_frame)
    custom_editor_stack.addWidget(_p3)

    # -- Page 3: GS - Hold I, Until V limit ---------------------------------------
    _p4 = QtWidgets.QWidget(); _pl4 = QtWidgets.QVBoxLayout(_p4); _pl4.setContentsMargins(0,2,0,2)
    custom_f_gsv_i    = _cfield(_pl4, "Current (mA):", "e.g. 1.0")
    custom_f_gsv_vmin = _cfield(_pl4, "Vmin (V):",     "e.g. 2.5")
    custom_f_gsv_vmax = _cfield(_pl4, "Vmax (V):",     "e.g. 4.2")
    custom_f_gsv_accl_cb = QtWidgets.QCheckBox("Acclimate (ramp to target)")
    _pl4.addWidget(custom_f_gsv_accl_cb)
    custom_f_gsv_accl_frame = QtWidgets.QWidget()
    _accl_lay4 = QtWidgets.QVBoxLayout(custom_f_gsv_accl_frame)
    _accl_lay4.setContentsMargins(15, 0, 0, 0)
    custom_f_gsv_accl_start = _cfield(_accl_lay4, "Start I (mA):", "e.g. 1.0")
    custom_f_gsv_accl_rate  = _cfield(_accl_lay4, "Rate (mA/s):",  "e.g. 0.5")
    custom_f_gsv_accl_frame.setVisible(False)
    custom_f_gsv_accl_cb.toggled.connect(custom_f_gsv_accl_frame.setVisible)
    _pl4.addWidget(custom_f_gsv_accl_frame)
    custom_editor_stack.addWidget(_p4)

    # -- Page 4: Auto-I V-Hold (bang-bang current to voltage target) --------------
    _p6 = QtWidgets.QWidget(); _pl6 = QtWidgets.QVBoxLayout(_p6); _pl6.setContentsMargins(0,2,0,2)
    custom_f_dith_vtgt = _cfield(_pl6, "Target V (V):",   "e.g. 3.0")
    custom_f_dith_imin = _cfield(_pl6, "Imin (mA):",      "e.g. -2.0")
    custom_f_dith_imax = _cfield(_pl6, "Imax (mA):",      "e.g.  2.0")
    custom_f_dith_step = _cfield(_pl6, "I step (mA):",    "e.g. 0.01")
    custom_f_dith_tol  = _cfield(_pl6, "Tolerance (V):",  "e.g. 0.005")
    custom_f_dith_t    = _cfield(_pl6, "Duration (s):",   "0 = unlimited")
    custom_editor_stack.addWidget(_p6)

    # -- Page 5: Dynamic - Current Profile ----------------------------------------
    _p7 = QtWidgets.QWidget(); _pl7 = QtWidgets.QVBoxLayout(_p7); _pl7.setContentsMargins(0,2,0,2)

    # Profile load buttons
    _dyn_btn_row = QtWidgets.QHBoxLayout()
    custom_btn_load_udds = QtWidgets.QPushButton('Load UDDS')
    custom_btn_load_file = QtWidgets.QPushButton('Load File...')
    _dyn_btn_row.addWidget(custom_btn_load_udds)
    _dyn_btn_row.addWidget(custom_btn_load_file)
    _pl7.addLayout(_dyn_btn_row)

    # Preview label
    custom_f_dyn_preview = QtWidgets.QLabel('No profile loaded')
    custom_f_dyn_preview.setWordWrap(True)
    custom_f_dyn_preview.setStyleSheet(
        'color: %s; font-style: italic; font-size: 9pt; border: 1px solid %s; '
        'padding: 4px; background: %s;' % (THEME["muted"], THEME["rule"], THEME["window"]))
    _pl7.addWidget(custom_f_dyn_preview)

    custom_f_dyn_peak     = _cfield(_pl7, 'Peak I (mA):',   'e.g. 16.67')
    custom_f_dyn_interval = _cfield(_pl7, 'Interval (s):',  '1.0')
    custom_f_dyn_interval.setText('1.0')
    custom_f_dyn_vmin     = _cfield(_pl7, 'Vmin (V):',      'e.g. 2.5')
    custom_f_dyn_vmax     = _cfield(_pl7, 'Vmax (V):',      'e.g. 4.2')
    custom_f_dyn_loops    = _cfield(_pl7, 'Max Loops:',     '0 = unlimited')
    custom_f_dyn_loops.setText('0')

    # End-of-loop 0 mA check: hold at zero current for a set time after each loop,
    # average the voltage, and end the step if that average falls below Vmin.
    custom_f_dyn_chk_cb = QtWidgets.QCheckBox('0 mA check after each loop')
    custom_f_dyn_chk_cb.setToolTip(
        'After every profile loop, hold at 0 mA for the given duration and average '
        'the measured voltage. If that average is below Vmin the step ends.\n'
        'While enabled, the instantaneous Vmin cut-off is disabled so that transient '
        'dips under load do not stop the run early; Vmax is still enforced.')
    _pl7.addWidget(custom_f_dyn_chk_cb)
    custom_f_dyn_chk_frame = QtWidgets.QWidget()
    _chk_lay = QtWidgets.QVBoxLayout(custom_f_dyn_chk_frame)
    _chk_lay.setContentsMargins(15, 0, 0, 0)
    custom_f_dyn_chk_dur = _cfield(_chk_lay, 'Hold (s):', 'e.g. 300')
    custom_f_dyn_chk_dur.setText('0')
    custom_f_dyn_chk_frame.setVisible(False)
    custom_f_dyn_chk_cb.toggled.connect(custom_f_dyn_chk_frame.setVisible)
    _pl7.addWidget(custom_f_dyn_chk_frame)

    # Raw profile storage (attached to a widget as attribute)
    custom_f_dyn_peak._raw_profile = None

    def _dyn_update_preview():
        raw = getattr(custom_f_dyn_peak, '_raw_profile', None)
        if raw is None or len(raw) == 0:
            custom_f_dyn_preview.setText('No profile loaded')
            return
        try:
            peak = float(custom_f_dyn_peak.text())
        except ValueError:
            peak = 0
        npts = len(raw)
        raw_min, raw_max = min(raw), max(raw)
        raw_peak = max(abs(raw_min), abs(raw_max))
        try:
            interval = float(custom_f_dyn_interval.text())
        except ValueError:
            interval = 1.0
        dur = npts * interval
        if peak > 0 and raw_peak > 0:
            scale = peak / raw_peak
            n_min = raw_min * scale
            n_max = raw_max * scale
            custom_f_dyn_preview.setText(
                'Profile: %d pts, %.1f s per loop\n'
                'Raw range: [%.2f, %.2f]\n'
                'After normalization: [%.4f, %.4f] mA'
                % (npts, dur, raw_min, raw_max, n_min, n_max))
        else:
            custom_f_dyn_preview.setText(
                'Profile: %d pts, %.1f s per loop\n'
                'Raw range: [%.2f, %.2f]\n'
                'Enter Peak I to see normalized range.'
                % (npts, dur, raw_min, raw_max))

    def _dyn_do_load_udds():
        custom_f_dyn_peak._raw_profile = list(UDDS_PROFILE_RAW)
        _dyn_update_preview()
        custom_run_info_label.setText('UDDS profile loaded (%d points).' % len(UDDS_PROFILE_RAW))

    def _dyn_do_load_file():
        fname, _ = QtWidgets.QFileDialog.getOpenFileName(
            mainwidget, 'Load Current Profile', '', 'Text files (*.txt *.csv);;All files (*)')
        if not fname:
            return
        try:
            profile = []
            with open(fname, 'r') as fh:
                for line in fh:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        profile.append(float(parts[1]))
                    elif len(parts) == 1:
                        profile.append(float(parts[0]))
            if len(profile) == 0:
                raise ValueError('No data points found')
            custom_f_dyn_peak._raw_profile = profile
            _dyn_update_preview()
            custom_run_info_label.setText('Loaded %d-point profile from %s.' % (len(profile), os.path.basename(fname)))
        except Exception as exc:
            QtWidgets.QMessageBox.critical(mainwidget, 'Load Error', str(exc))

    custom_btn_load_udds.clicked.connect(_dyn_do_load_udds)
    custom_btn_load_file.clicked.connect(_dyn_do_load_file)
    custom_f_dyn_peak.textChanged.connect(lambda: _dyn_update_preview())
    custom_f_dyn_interval.textChanged.connect(lambda: _dyn_update_preview())

    custom_editor_stack.addWidget(_p7)

    # -- Page 6: Dither (potentiostatic chirp) ------------------------------------
    _p8 = QtWidgets.QWidget(); _pl8 = QtWidgets.QVBoxLayout(_p8); _pl8.setContentsMargins(0,2,0,2)
    custom_f_chirp_v   = _cfield(_pl8, "V center (V):",  "e.g. 3.6")
    custom_f_chirp_amp = _cfield(_pl8, "Amplitude (V):", "default 0.01")
    custom_f_chirp_amp.setText("0.01")
    custom_f_chirp_K   = _cfield(_pl8, "K:",             "default 4440")
    custom_f_chirp_K.setText("4440")
    custom_f_chirp_K.setToolTip("Chirp timescale constant. Larger K -> lower frequencies. Default 4440 matches MATLAB reference.")
    custom_f_chirp_exp = _cfield(_pl8, "Exponent:",      "default 1.9")
    custom_f_chirp_exp.setText("1.9")
    custom_f_chirp_exp.setToolTip("Chirp growth exponent. >1 = frequency rises over time; =1 = fixed frequency. Default 1.9 matches MATLAB reference.")
    custom_f_chirp_t   = _cfield(_pl8, "Duration (s):",  "default 1800")
    custom_f_chirp_t.setText("1800")
    # Current range combo (inline since _cfield returns a QLineEdit)
    _chirp_range_row = QtWidgets.QHBoxLayout()
    _chirp_range_lbl = QtWidgets.QLabel("Current Range:"); _chirp_range_lbl.setFixedWidth(100)
    custom_f_chirp_range = QtWidgets.QComboBox()
    custom_f_chirp_range.addItems(current_range_list)
    custom_f_chirp_range.setCurrentIndex(1)   # default to 20 mA
    _chirp_range_row.addWidget(_chirp_range_lbl)
    _chirp_range_row.addWidget(custom_f_chirp_range)
    _pl8.addLayout(_chirp_range_row)
    custom_editor_stack.addWidget(_p8)

    # -- Page 7: Waveform Profile (V or I) ---------------------------------
    _p9 = QtWidgets.QWidget(); _pl9 = QtWidgets.QVBoxLayout(_p9); _pl9.setContentsMargins(0,2,0,2)

    # Control mode selector
    _wf_ctrl_row = QtWidgets.QHBoxLayout()
    _wf_ctrl_lbl = QtWidgets.QLabel("Control:"); _wf_ctrl_lbl.setFixedWidth(110)
    custom_f_wf_ctrl = QtWidgets.QComboBox()
    custom_f_wf_ctrl.addItems(["Galvanostatic (values = mA)",
                               "Potentiostatic (values = V)"])
    custom_f_wf_ctrl.setToolTip(
        "Galvanostatic: file values are commanded currents in mA.\n"
        "Potentiostatic: file values are commanded potentials in ABSOLUTE volts "
        "(never scaled).")
    _wf_ctrl_row.addWidget(_wf_ctrl_lbl)
    _wf_ctrl_row.addWidget(custom_f_wf_ctrl)
    _pl9.addLayout(_wf_ctrl_row)

    # Waveform file loading
    _wf_btn_row = QtWidgets.QHBoxLayout()
    custom_btn_wf_load = QtWidgets.QPushButton("Load waveform file...")
    _wf_btn_row.addWidget(custom_btn_wf_load)
    _pl9.addLayout(_wf_btn_row)

    custom_f_wf_preview = QtWidgets.QLabel("No waveform loaded")
    custom_f_wf_preview.setStyleSheet("color: %s; font-size: 9pt;" % THEME["muted"])
    custom_f_wf_preview.setWordWrap(True)
    _pl9.addWidget(custom_f_wf_preview)

    # Playback parameters
    custom_f_wf_interval = _cfield(_pl9, "Interval (s):", "time per point")
    custom_f_wf_interval.setText("1.0")
    custom_f_wf_interval.setToolTip(
        "How long each value in the file is held before advancing to the next. "
        "Must be at least the ADC sampling interval (%.2f s)." % adcread_interval)
    custom_f_wf_loops = _cfield(_pl9, "Max Loops:", "0 = unlimited")
    custom_f_wf_loops.setText("1")

    # Safety bounds - galvanostatic (voltage limits)
    custom_f_wf_gs_frame = QtWidgets.QWidget()
    _wf_gs_lay = QtWidgets.QVBoxLayout(custom_f_wf_gs_frame)
    _wf_gs_lay.setContentsMargins(0, 0, 0, 0)
    _wf_gs_hdr = QtWidgets.QLabel("Safety bounds - step ends if voltage leaves this window:")
    _wf_gs_hdr.setStyleSheet("color: %s; font-size: 9pt;" % THEME["muted"])
    _wf_gs_lay.addWidget(_wf_gs_hdr)
    custom_f_wf_vmin = _cfield(_wf_gs_lay, "Vmin (V):", "e.g. 3.0")
    custom_f_wf_vmax = _cfield(_wf_gs_lay, "Vmax (V):", "e.g. 4.1")
    _pl9.addWidget(custom_f_wf_gs_frame)

    # Safety bounds - potentiostatic (current limits)
    custom_f_wf_ps_frame = QtWidgets.QWidget()
    _wf_ps_lay = QtWidgets.QVBoxLayout(custom_f_wf_ps_frame)
    _wf_ps_lay.setContentsMargins(0, 0, 0, 0)
    _wf_ps_hdr = QtWidgets.QLabel("Safety bounds - step ends if current leaves this window:")
    _wf_ps_hdr.setStyleSheet("color: %s; font-size: 9pt;" % THEME["muted"])
    _wf_ps_lay.addWidget(_wf_ps_hdr)
    custom_f_wf_imin = _cfield(_wf_ps_lay, "Imin (mA):", "e.g. -150")
    custom_f_wf_imin.setText("-150")
    custom_f_wf_imax = _cfield(_wf_ps_lay, "Imax (mA):", "e.g. 150")
    custom_f_wf_imax.setText("150")
    custom_f_wf_ps_frame.setVisible(False)
    _pl9.addWidget(custom_f_wf_ps_frame)

    custom_f_wf_interval._raw_profile = None


    def _wf_update_preview():
        raw = getattr(custom_f_wf_interval, "_raw_profile", None)
        if raw is None or len(raw) == 0:
            custom_f_wf_preview.setText("No waveform loaded")
            return
        try:
            iv = float(custom_f_wf_interval.text())
        except ValueError:
            iv = 1.0
        unit = "V" if custom_f_wf_ctrl.currentIndex() == 1 else "mA"
        custom_f_wf_preview.setText(
            "Waveform: %d pts, %.1f s per loop\nRange: [%.4f, %.4f] %s"
            % (len(raw), len(raw) * iv, min(raw), max(raw), unit))


    def _wf_ctrl_changed(idx):
        """Show the safety bounds that apply to the selected control mode."""
        is_ps = (idx == 1)
        custom_f_wf_ps_frame.setVisible(is_ps)
        custom_f_wf_gs_frame.setVisible(not is_ps)
        _wf_update_preview()


    def _wf_do_load_file():
        fname, _ = QtWidgets.QFileDialog.getOpenFileName(
            mainwidget, "Load Waveform File", "", "Text files (*.txt *.csv);;All files (*)")
        if not fname:
            return
        try:
            wave = []
            with open(fname, "r") as fh:
                for line in fh:
                    parts = line.strip().replace(",", " ").split()
                    if len(parts) >= 2:
                        wave.append(float(parts[1]))
                    elif len(parts) == 1:
                        wave.append(float(parts[0]))
            if len(wave) == 0:
                raise ValueError("No data points found")
            custom_f_wf_interval._raw_profile = wave
            _wf_update_preview()
            custom_run_info_label.setText(
                "Loaded %d-point waveform from %s." % (len(wave), os.path.basename(fname)))
        except Exception as exc:
            QtWidgets.QMessageBox.critical(mainwidget, "Load Error", str(exc))


    custom_btn_wf_load.clicked.connect(_wf_do_load_file)
    custom_f_wf_ctrl.currentIndexChanged.connect(_wf_ctrl_changed)
    custom_f_wf_interval.textChanged.connect(lambda: _wf_update_preview())

    custom_editor_stack.addWidget(_p9)

    # -- Page 8: Open circuit (cell off), timed ------------------------------------
    _p10 = QtWidgets.QWidget(); _pl10 = QtWidgets.QVBoxLayout(_p10); _pl10.setContentsMargins(0,2,0,2)
    custom_f_oc_t = _cfield(_pl10, "Duration (s):", "e.g. 600")
    custom_f_oc_t.setText("600")
    custom_f_oc_t.setToolTip("Cell relay open (the state after Connect); the voltage\n"
                             "is still measured and logged. Use it for relaxation.")
    custom_editor_stack.addWidget(_p10)

    custom_editor_layout.addWidget(custom_editor_stack)


    custom_editor_btn_row = QtWidgets.QHBoxLayout()
    custom_btn_add    = QtWidgets.QPushButton("Add Step")
    custom_btn_update = QtWidgets.QPushButton("Update Selected")
    custom_btn_add.clicked.connect(custom_gui_add_step)
    custom_btn_update.clicked.connect(custom_gui_update_step)
    custom_editor_btn_row.addWidget(custom_btn_add)
    custom_editor_btn_row.addWidget(custom_btn_update)
    custom_editor_layout.addLayout(custom_editor_btn_row)

    custom_editor_layout.setSpacing(4)
    custom_editor_layout.setContentsMargins(3, 9, 3, 3)
    custom_vbox.addWidget(custom_editor_box)

    # -- Live Status box -----------------------------------------------------------
    custom_live_box = QtWidgets.QGroupBox("Live Status")
    format_box_for_parameter(custom_live_box)
    custom_live_layout = QtWidgets.QVBoxLayout()
    custom_live_box.setLayout(custom_live_layout)

    _mono = QtGui.QFont("Courier")
    _mono.setPointSize(10)

    # Sequence row: which script of a running sequence this is (hidden otherwise)
    custom_live_seq_label = QtWidgets.QLabel("")
    custom_live_seq_label.setFont(_mono)
    custom_live_seq_label.setWordWrap(True)
    custom_live_seq_label.setStyleSheet("color: %s; font-weight: bold;" % THEME["ink"])
    custom_live_seq_label.setVisible(False)
    custom_live_layout.addWidget(custom_live_seq_label)

    # Cycle index row (added for cycle support)
    custom_live_cycle_label = QtWidgets.QLabel("-")
    custom_live_cycle_label.setFont(_mono)
    custom_live_cycle_label.setStyleSheet("color: %s; font-weight: bold;" % THEME["ink"])
    custom_live_layout.addWidget(custom_live_cycle_label)

    # Step index row
    custom_live_step_label = QtWidgets.QLabel("-")
    custom_live_step_label.setFont(_mono)
    custom_live_step_label.setStyleSheet("color: %s; font-weight: bold;" % THEME["ink"])
    custom_live_layout.addWidget(custom_live_step_label)

    # Mode name row
    custom_live_mode_label = QtWidgets.QLabel("No program running")
    custom_live_mode_label.setWordWrap(True)
    custom_live_mode_label.setStyleSheet("color: %s; font-style: italic;" % THEME["muted"])
    custom_live_layout.addWidget(custom_live_mode_label)

    # Optional per-step note (e.g. "0.5C  rep 2/3  charge"); hidden when unused
    custom_live_note_label = QtWidgets.QLabel("-")
    custom_live_note_label.setFont(_mono)
    custom_live_note_label.setStyleSheet("color: %s; font-weight: bold;" % THEME["trace"])
    custom_live_note_label.setVisible(False)
    custom_live_layout.addWidget(custom_live_note_label)

    # Whether analysis will run when the program finishes, visible while running.
    custom_live_soc_label = QtWidgets.QLabel("")
    custom_live_soc_label.setFont(_mono)
    set_role(custom_live_soc_label, "value")
    custom_live_layout.addWidget(custom_live_soc_label)
    custom_live_postproc_label = QtWidgets.QLabel("Analysis after the run: off")
    custom_live_postproc_label.setFont(_mono)
    custom_live_postproc_label.setWordWrap(True)
    set_role(custom_live_postproc_label, "muted")
    custom_live_layout.addWidget(custom_live_postproc_label)
    # Sync once now that both the checkbox and this label exist (the toggled
    # signals connected earlier only fire on user interaction).
    try:
        _postproc_refresh_indicator()
    except Exception:
        pass

    # Separator line
    _sep = QtWidgets.QFrame()
    _sep.setFrameShape(QtWidgets.QFrame.HLine)
    _sep.setFrameShadow(QtWidgets.QFrame.Sunken)
    custom_live_layout.addWidget(_sep)

    # Setpoint row (voltage or current being injected)
    custom_live_setpoint_label = QtWidgets.QLabel("-")
    custom_live_setpoint_label.setFont(_mono)
    custom_live_setpoint_label.setStyleSheet("color: %s; font-weight: bold; font-size: 11pt;" % THEME["trace"])
    custom_live_layout.addWidget(custom_live_setpoint_label)

    # Dither live current row (hidden unless mode 6 is active)
    custom_live_dither_label = QtWidgets.QLabel("-")
    custom_live_dither_label.setFont(_mono)
    custom_live_dither_label.setStyleSheet("color: %s; font-weight: bold; font-size: 11pt;" % THEME["warn"])
    custom_live_dither_label.setVisible(False)
    custom_live_layout.addWidget(custom_live_dither_label)

    # Elapsed time row
    custom_live_time_label = QtWidgets.QLabel("-")
    custom_live_time_label.setFont(_mono)
    custom_live_time_label.setStyleSheet("color: %s;" % THEME["muted"])
    custom_live_layout.addWidget(custom_live_time_label)

    custom_live_layout.setSpacing(4)
    custom_live_layout.setContentsMargins(6, 10, 6, 6)
    custom_vbox.addWidget(custom_live_box)

    # Message label (start/stop/error feedback, separate from live status)
    custom_run_info_label = QtWidgets.QLabel("No program running.")
    custom_run_info_label.setWordWrap(True)
    custom_run_info_label.setStyleSheet("color: %s; font-style: italic;" % THEME["muted"])
    custom_vbox.addWidget(custom_run_info_label)

    # -- Run controls --------------------------------------------------------------
    # Start becomes Stop while a run is active (one button; its arrow offers
    # "stop after this step / cycle"). "When it ends" is chosen before Start: either
    # straight to cell off, or an open-circuit step of a set length appended as the
    # very last step, during which the voltage keeps being logged. A Stop during
    # the run goes to that ending step first. The WORKSPACE section places this
    # widget in the Experimentation column (Classic) or the status strip.
    runctl_widget = QtWidgets.QWidget()
    _rcv = QtWidgets.QVBoxLayout(runctl_widget)
    _rcv.setContentsMargins(0, 2, 0, 2)
    _rcv.setSpacing(3)
    _rc_end = QtWidgets.QHBoxLayout()
    _rc_end.setSpacing(4)
    _rc_end.addWidget(QtWidgets.QLabel("When it ends:"))
    custom_end_combo = QtWidgets.QComboBox()
    custom_end_combo.addItem("Cell off", "off")
    custom_end_combo.addItem("Open circuit, logging, for", "oc")
    custom_end_combo.setToolTip(
        "Cell off: the run ends in the state right after Connect.\n"
        "Open circuit: an extra last step with the cell relay open (the same\n"
        "state as after Connect) that keeps logging the voltage for the time\n"
        "given, then the run ends. Stopping early also goes to this step.")
    _rc_end.addWidget(custom_end_combo, 1)
    custom_end_minutes = QtWidgets.QLineEdit("10")
    custom_end_minutes.setMaximumWidth(60)
    custom_end_minutes.setEnabled(False)
    _rc_end.addWidget(custom_end_minutes)
    _rc_end.addWidget(QtWidgets.QLabel("min"))
    _rcv.addLayout(_rc_end)
    custom_end_combo.currentIndexChanged.connect(
        lambda *_: custom_end_minutes.setEnabled(custom_end_combo.currentData() == "oc"))

    _rc_opt = QtWidgets.QHBoxLayout()
    _rc_opt.setSpacing(8)
    postrun_check = QtWidgets.QCheckBox("Analyse after the run")
    postrun_check.setChecked(True)        # a resumed run is analysed as its script asks
    postrun_check.setToolTip("Runs the analyses the script asks for (its 'post' line, or\n"
                             "Library > Scripts > Analysis after the run) when the run\n"
                             "completes, not after a stop. Filled from the script; untick\n"
                             "to skip them for this run.")
    livesoc_check = QtWidgets.QCheckBox("Live SOC")
    livesoc_check.setToolTip("Follows the state of charge during the run with the cell's\n"
                             "newest dynamic ESC model (Kalman filter), shown in the live\n"
                             "box and saved as soc_estimate.csv. It never changes or stops\n"
                             "the run. Filled from the script ('live soc' line).")
    _rc_opt.addWidget(postrun_check)
    _rc_opt.addWidget(livesoc_check)
    _rc_opt.addStretch(1)
    _rcv.addLayout(_rc_opt)
    postrun_label = QtWidgets.QLabel("")
    postrun_label.setWordWrap(True)
    set_role(postrun_label, "muted")
    _rcv.addWidget(postrun_label)
    pp_status_label = QtWidgets.QLabel("")
    pp_status_label.setWordWrap(True)
    set_role(pp_status_label, "muted")
    _rcv.addWidget(pp_status_label)
    postrun_check.toggled.connect(lambda _=None: _postproc_refresh_indicator())
    try:
        _postproc_refresh_indicator()
    except Exception:
        pass

    _rc_btn = QtWidgets.QHBoxLayout()
    _rc_btn.setSpacing(4)
    custom_start_button = QtWidgets.QToolButton()
    custom_start_button.setText("Start")
    custom_start_button.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)
    custom_start_button.setSizePolicy(QtWidgets.QSizePolicy.Expanding,
                                      QtWidgets.QSizePolicy.Preferred)
    custom_start_button.setPopupMode(QtWidgets.QToolButton.MenuButtonPopup)
    set_role(custom_start_button, "primary")
    custom_start_button.clicked.connect(lambda *_: custom_start_stop_clicked())
    custom_stop_menu = QtWidgets.QMenu(custom_start_button)
    _act_stop_now = custom_stop_menu.addAction("Stop now")
    _act_stop_step = custom_stop_menu.addAction("Stop after this step")
    _act_stop_cycle = custom_stop_menu.addAction("Stop after this cycle")
    _act_stop_now.triggered.connect(lambda *_: custom_stop_clicked())
    _act_stop_step.triggered.connect(lambda *_: custom_request_stop("step"))
    _act_stop_cycle.triggered.connect(lambda *_: custom_request_stop("cycle"))
    custom_pause_button = QtWidgets.QPushButton("Pause")
    custom_pause_button.setToolTip("Cell off and the step clock frozen; Resume\n"
                                   "continues the same step where it stopped.")
    custom_pause_button.clicked.connect(lambda *_: custom_pause_toggle())
    custom_skip_button = QtWidgets.QPushButton("Skip step")
    custom_skip_button.setToolTip("End the current step now and go to the next one.")
    custom_skip_button.clicked.connect(lambda *_: custom_skip_step())
    for _b in (custom_start_button, custom_pause_button, custom_skip_button):
        _rc_btn.addWidget(_b)
    _rcv.addLayout(_rc_btn)

    # Shown only when a run never ended (crash, power or USB loss).
    custom_interrupted_row = QtWidgets.QWidget()
    _rc_int = QtWidgets.QHBoxLayout(custom_interrupted_row)
    _rc_int.setContentsMargins(0, 0, 0, 0)
    _rc_int.setSpacing(4)
    custom_resume_int_button = QtWidgets.QPushButton("Resume interrupted run")
    custom_resume_int_button.clicked.connect(lambda *_: run_resume_interrupted())
    custom_close_int_button = QtWidgets.QPushButton("Close it")
    custom_close_int_button.setToolTip("Mark the interrupted run as finished without resuming.")
    custom_close_int_button.clicked.connect(lambda *_: run_close_interrupted())
    _rc_int.addWidget(custom_resume_int_button, 1)
    _rc_int.addWidget(custom_close_int_button)
    custom_interrupted_row.setVisible(False)
    _rcv.addWidget(custom_interrupted_row)
    custom_vbox.addWidget(runctl_widget)

    # Mount the scroll area into the tab

    # =============================================================================
    # LIBRARY TAB  -  define cells and scripts (authoring only; nothing runs here)
    # =============================================================================

    # ---------------------------------------------------------------- state ------
    lib_script = {"name": "", "description": "", "cycles": [], "postprocess": {},
                  "test_type": "", "temperatures": {}, "_path": None,
                  "log_interval_s": 5.0, "live_soc": False}
    lib_cycle_idx = 0
    lib_step_idx = -1
    _lib_filling = False          # guards table-edit signals during programmatic fills

    library_widget = QtWidgets.QTabWidget()

    # =================================================================== CELLS ===
    _cells_page = QtWidgets.QWidget()
    _cells_scroll = QtWidgets.QScrollArea()
    _cells_scroll.setWidgetResizable(True)
    _cells_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    _cells_inner = QtWidgets.QWidget()
    _cv = QtWidgets.QVBoxLayout(_cells_inner)
    _cv.setAlignment(QtCore.Qt.AlignTop)
    _cells_scroll.setWidget(_cells_inner)
    QtWidgets.QVBoxLayout(_cells_page).addWidget(_cells_scroll)

    # data root
    _root_box = QtWidgets.QGroupBox("Data folder")
    format_box_for_parameter(_root_box)
    _rl = QtWidgets.QHBoxLayout(_root_box)
    lib_root_entry = QtWidgets.QLineEdit()
    lib_root_entry.setPlaceholderText("(current folder)")
    lib_root_entry.setReadOnly(True)
    lib_root_btn = QtWidgets.QPushButton("Choose...")
    _rl.addWidget(lib_root_entry)
    _rl.addWidget(lib_root_btn)
    _cv.addWidget(_root_box)

    # cell list
    _clist_box = QtWidgets.QGroupBox("Cells")
    format_box_for_parameter(_clist_box)
    _clv = QtWidgets.QVBoxLayout(_clist_box)
    lib_cell_list = QtWidgets.QListWidget()
    lib_cell_list.setMaximumHeight(130)
    _clv.addWidget(lib_cell_list)
    _crow = QtWidgets.QHBoxLayout()
    lib_cell_new_btn = QtWidgets.QPushButton("New cell")
    lib_cell_del_btn = QtWidgets.QPushButton("Delete")
    _crow.addWidget(lib_cell_new_btn)
    _crow.addWidget(lib_cell_del_btn)
    _clv.addLayout(_crow)
    _cv.addWidget(_clist_box)

    # cell facts
    _cfacts_box = QtWidgets.QGroupBox("Cell properties")
    format_box_for_parameter(_cfacts_box)
    _cf = QtWidgets.QFormLayout(_cfacts_box)
    lib_cell_id_label = QtWidgets.QLabel("-")
    lib_cell_name = QtWidgets.QLineEdit()
    lib_cell_chem = QtWidgets.QLineEdit()
    lib_cell_chem.setPlaceholderText("e.g. LFP, NMC")
    lib_cell_q = QtWidgets.QLineEdit()
    lib_cell_q.setPlaceholderText("Ah")
    lib_cell_vmin = QtWidgets.QLineEdit()
    lib_cell_vmin.setPlaceholderText("V")
    lib_cell_vmax = QtWidgets.QLineEdit()
    lib_cell_vmax.setPlaceholderText("V")
    lib_cell_mass = QtWidgets.QLineEdit()
    lib_cell_mass.setPlaceholderText("mg, optional")
    lib_cell_notes = QtWidgets.QLineEdit()
    lib_cell_log = QtWidgets.QCheckBox("Record facts from runs")
    lib_cell_log.setToolTip("When checked, values used in a run fill in any\n"
                            "EMPTY fields here. Existing values are never\n"
                            "overwritten; a disagreement is logged instead.")
    lib_cell_log.setChecked(True)
    _cf.addRow("Cell ID:", lib_cell_id_label)
    _cf.addRow("Name:", lib_cell_name)
    _cf.addRow("Chemistry:", lib_cell_chem)
    _cf.addRow("Capacity (Ah):", lib_cell_q)
    _cf.addRow("Vmin (V):", lib_cell_vmin)
    _cf.addRow("Vmax (V):", lib_cell_vmax)
    _cf.addRow("Mass (mg):", lib_cell_mass)
    _cf.addRow("Notes:", lib_cell_notes)
    _cf.addRow("", lib_cell_log)
    # safety limits - optional; only what is entered here is ever enforced
    _csafe_box = QtWidgets.QGroupBox("Safety limits (optional)")
    format_box_for_parameter(_csafe_box)
    _csf = QtWidgets.QFormLayout(_csafe_box)
    _csafe_note = QtWidgets.QLabel(
        "Any limit entered here stops a run the moment the cell goes past it "
        "(cell off, run marked 'safety stop'). Leave a field empty for no limit; "
        "nothing is filled in for you.")
    _csafe_note.setWordWrap(True)
    set_role(_csafe_note, "muted")
    _csf.addRow(_csafe_note)
    lib_cell_safety = {}
    for _k, _lbl, _u in SAFETY_FIELDS:
        _e = QtWidgets.QLineEdit()
        _e.setPlaceholderText("%s, empty = none" % _u)
        lib_cell_safety[_k] = _e
        _csf.addRow("%s (%s):" % (_lbl, _u), _e)

    lib_cell_save_btn = QtWidgets.QPushButton("Save properties")
    _cf.addRow("", lib_cell_save_btn)
    _cv.addWidget(_cfacts_box)
    _cv.addWidget(_csafe_box)

    # this cell's scripts
    _cscr_box = QtWidgets.QGroupBox("Scripts saved to this cell")
    format_box_for_parameter(_cscr_box)
    _csv = QtWidgets.QVBoxLayout(_cscr_box)
    lib_cell_scripts = QtWidgets.QListWidget()
    lib_cell_scripts.setMaximumHeight(100)
    _csv.addWidget(lib_cell_scripts)
    lib_cell_script_edit_btn = QtWidgets.QPushButton("Open in script editor")
    _csv.addWidget(lib_cell_script_edit_btn)
    _cv.addWidget(_cscr_box)

    # run history
    _crun_box = QtWidgets.QGroupBox("Run history")
    format_box_for_parameter(_crun_box)
    _crv = QtWidgets.QVBoxLayout(_crun_box)
    lib_cell_runs = QtWidgets.QListWidget()
    lib_cell_runs.setMaximumHeight(110)
    _crv.addWidget(lib_cell_runs)
    lib_run_script_btn = QtWidgets.QPushButton("Open this run's script in editor")
    _crv.addWidget(lib_run_script_btn)
    _cv.addWidget(_crun_box)

    library_widget.addTab(_cells_page, "Cells")

    # ================================================================= SCRIPTS ===
    _scripts_page = QtWidgets.QWidget()
    _sscroll = QtWidgets.QScrollArea()
    _sscroll.setWidgetResizable(True)
    _sscroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    _sinner = QtWidgets.QWidget()
    _sv = QtWidgets.QVBoxLayout(_sinner)
    _sv.setAlignment(QtCore.Qt.AlignTop)
    _sscroll.setWidget(_sinner)
    QtWidgets.QVBoxLayout(_scripts_page).addWidget(_sscroll)


    # -- Plain-English script (recipe) ---------------------------------------------
    # 1. Check: the language and the MYSTAT's limits (no cell needed).
    # 2. Preview on a cell: every value filled in from that cell, and its safety
    #    limits. Saves nothing.
    # 3. Save: as a general script (shared library, any cell) or to one cell.
    # Ready-made scripts are in recipes/STANDARD_SCRIPTS.md in the repository:
    # paste one in. The language is documented in RECIPE_GUIDE.md.
    _srec_box = QtWidgets.QGroupBox("Write a script in plain English")
    format_box_for_parameter(_srec_box)
    _srv = QtWidgets.QVBoxLayout(_srec_box)
    lib_recipe_toggle = QtWidgets.QPushButton("Open plain-English editor")
    lib_recipe_toggle.setCheckable(True)
    _srv.addWidget(lib_recipe_toggle)
    lib_recipe_body = QtWidgets.QWidget()
    _rbv = QtWidgets.QVBoxLayout(lib_recipe_body)
    _rbv.setContentsMargins(0, 0, 0, 0)
    lib_recipe_text = QtWidgets.QPlainTextEdit()
    lib_recipe_text.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
    lib_recipe_text.setMinimumHeight(220)
    lib_recipe_text.setLineWrapMode(QtWidgets.QPlainTextEdit.NoWrap)
    lib_recipe_text.setPlaceholderText(
        'script "my test"\n'
        'interval 5 s\n'
        'post summary\n'
        'cycle "Charge"\n'
        '  charge at C/5 until vmax\n'
        '  hold vmax until charge current falls below C/50\n'
        '  rest 30 min')
    _rbv.addWidget(lib_recipe_text)
    _rrow1 = QtWidgets.QHBoxLayout()
    lib_recipe_check_btn = QtWidgets.QPushButton("1. Check")
    lib_recipe_check_btn.setToolTip("Check the wording and the MYSTAT's limits. No cell is\n"
                                    "needed and nothing is saved.")
    _rrow1.addWidget(lib_recipe_check_btn)
    _rrow1.addStretch(1)
    _rbv.addLayout(_rrow1)
    _rrow2 = QtWidgets.QHBoxLayout()
    _rrow2.addWidget(QtWidgets.QLabel("2. Preview on cell:"))
    lib_recipe_cell = QtWidgets.QComboBox()
    lib_recipe_cell.setToolTip("The cell whose capacity, voltage limits and safety limits\n"
                               "fill in the script for the preview (and for Save to cell).")
    _rrow2.addWidget(lib_recipe_cell, 1)
    lib_recipe_preview_btn = QtWidgets.QPushButton("Preview")
    lib_recipe_preview_btn.setToolTip("Show every value filled in from this cell, and check\n"
                                      "the cell's safety limits. Nothing is saved.")
    _rrow2.addWidget(lib_recipe_preview_btn)
    _rbv.addLayout(_rrow2)
    _rrow3 = QtWidgets.QHBoxLayout()
    _rrow3.addWidget(QtWidgets.QLabel("3. Save:"))
    lib_recipe_save_shared_btn = QtWidgets.QPushButton("Save as general script")
    lib_recipe_save_shared_btn.setToolTip(
        "Save to the shared library, for any cell. A skeleton keeps C, Q, vmin and\n"
        "vmax as names; they are filled in from whichever cell runs it.")
    lib_recipe_save_cell_btn = QtWidgets.QPushButton("Save to cell")
    lib_recipe_save_cell_btn.setToolTip(
        "Save with the cell chosen in step 2 (listed under Library > Cells). The\n"
        "values are filled in from that cell's properties each time it runs.")
    _rrow3.addWidget(lib_recipe_save_shared_btn)
    _rrow3.addWidget(lib_recipe_save_cell_btn)
    _rbv.addLayout(_rrow3)
    lib_recipe_upload_btn = QtWidgets.QPushButton("Open in step editor (to edit step by step)")
    lib_recipe_upload_btn.setToolTip("Put the script in the Cycles and Steps editor below.\n"
                                     "Not needed to save it.")
    _rbv.addWidget(lib_recipe_upload_btn)
    lib_recipe_report = QtWidgets.QPlainTextEdit()
    lib_recipe_report.setReadOnly(True)
    lib_recipe_report.setMaximumHeight(150)
    lib_recipe_report.setPlaceholderText("Results of Check, Preview and Save appear here.")
    _rbv.addWidget(lib_recipe_report)
    lib_recipe_body.setVisible(False)
    _srv.addWidget(lib_recipe_body)
    _sv.addWidget(_srec_box)

    # script list
    _slist_box = QtWidgets.QGroupBox("Script library")
    format_box_for_parameter(_slist_box)
    _slv = QtWidgets.QVBoxLayout(_slist_box)
    lib_script_list = QtWidgets.QListWidget()
    lib_script_list.setMaximumHeight(120)
    lib_script_list.setToolTip("[shared] scripts are in the shared library;\n"
                               "[cell id] scripts belong to one cell.")
    _slv.addWidget(lib_script_list)
    _srow = QtWidgets.QHBoxLayout()
    lib_script_new_btn = QtWidgets.QPushButton("New")
    lib_script_dup_btn = QtWidgets.QPushButton("Duplicate")
    lib_script_del_btn = QtWidgets.QPushButton("Delete")
    for _b in (lib_script_new_btn, lib_script_dup_btn, lib_script_del_btn):
        _srow.addWidget(_b)
    _slv.addLayout(_srow)
    _sv.addWidget(_slist_box)

    # script header
    _shead_box = QtWidgets.QGroupBox("Script")
    format_box_for_parameter(_shead_box)
    _sh = QtWidgets.QFormLayout(_shead_box)
    lib_script_name = QtWidgets.QLineEdit()
    lib_script_desc = QtWidgets.QLineEdit()
    lib_script_kind = QtWidgets.QLabel("-")
    lib_script_kind.setWordWrap(True)
    lib_script_interval = QtWidgets.QLineEdit("%g" % LOG_INTERVAL_DEFAULT_S)
    lib_script_interval.setMaximumWidth(70)
    lib_script_interval.setToolTip("How often a data row is written (s), from %g to %g s. A\n"
                                   "row is also written at the first and last reading of every\n"
                                   "step. Use 1 s for pulse and dynamic (ESC) tests."
                                   % (LOG_INTERVAL_MIN_S, LOG_INTERVAL_MAX_S))
    _sh.addRow("Name:", lib_script_name)
    _sh.addRow("Description:", lib_script_desc)
    _sh.addRow("Data interval (s):", lib_script_interval)
    _sh.addRow("Kind:", lib_script_kind)
    _sv.addWidget(_shead_box)

    # cycles
    _scyc_box = QtWidgets.QGroupBox("Cycles")
    format_box_for_parameter(_scyc_box)
    _scv = QtWidgets.QVBoxLayout(_scyc_box)
    lib_cycle_list = QtWidgets.QListWidget()
    lib_cycle_list.setMaximumHeight(80)
    _scv.addWidget(lib_cycle_list)
    _scrow = QtWidgets.QHBoxLayout()
    lib_cycle_add_btn = QtWidgets.QPushButton("Add")
    lib_cycle_ren_btn = QtWidgets.QPushButton("Rename")
    lib_cycle_del_btn = QtWidgets.QPushButton("Remove")
    for _b in (lib_cycle_add_btn, lib_cycle_ren_btn, lib_cycle_del_btn):
        _scrow.addWidget(_b)
    _scv.addLayout(_scrow)
    _sv.addWidget(_scyc_box)

    # steps
    _sstep_box = QtWidgets.QGroupBox("Steps")
    format_box_for_parameter(_sstep_box)
    _ssv = QtWidgets.QVBoxLayout(_sstep_box)
    lib_step_list = QtWidgets.QListWidget()
    lib_step_list.setMaximumHeight(120)
    _ssv.addWidget(lib_step_list)
    _ssrow1 = QtWidgets.QHBoxLayout()
    lib_step_mode = QtWidgets.QComboBox()
    for _i, _n in enumerate(CUSTOM_MODE_NAMES):
        lib_step_mode.addItem("%d  %s" % (_i, _n))
    lib_step_add_btn = QtWidgets.QPushButton("Add step")
    _ssrow1.addWidget(lib_step_mode, 1)
    _ssrow1.addWidget(lib_step_add_btn)
    _ssv.addLayout(_ssrow1)
    _ssrow2 = QtWidgets.QHBoxLayout()
    lib_step_up_btn = QtWidgets.QPushButton("Up")
    lib_step_down_btn = QtWidgets.QPushButton("Down")
    lib_step_del_btn = QtWidgets.QPushButton("Remove")
    for _b in (lib_step_up_btn, lib_step_down_btn, lib_step_del_btn):
        _ssrow2.addWidget(_b)
    _ssv.addLayout(_ssrow2)
    _sv.addWidget(_sstep_box)

    # step fields
    _sfield_box = QtWidgets.QGroupBox("Step fields")
    format_box_for_parameter(_sfield_box)
    _sfv = QtWidgets.QVBoxLayout(_sfield_box)
    lib_field_table = QtWidgets.QTableWidget(0, 2)
    lib_field_table.setHorizontalHeaderLabels(["Field", "Value"])
    lib_field_table.horizontalHeader().setStretchLastSection(True)
    lib_field_table.verticalHeader().setVisible(False)
    lib_field_table.setMaximumHeight(190)
    _sfv.addWidget(lib_field_table)
    lib_profile_btn = QtWidgets.QPushButton("Load profile file...")
    lib_profile_btn.setVisible(False)
    _sfv.addWidget(lib_profile_btn)
    _vars_help = QtWidgets.QLabel(
        "Type a number, or an expression starting with '=' using the cell's "
        "values:  C (1C current, mA)   Q (Ah)   vmin   vmax   mass\n"
        "e.g.  =-C/30   =vmin   =vmax-0.05     (current: + charge, - discharge)")
    _vars_help.setWordWrap(True)
    lib_ends_editor = EndsEditor("End conditions for this step (optional)", allow_expr=True,
                                 on_change=lambda: _lib_ends_changed())
    _sfv.addWidget(lib_ends_editor.box)
    _vars_help.setStyleSheet("color: %s;" % THEME["muted"])
    _sfv.addWidget(_vars_help)
    _sv.addWidget(_sfield_box)

    # analysis after the run, part of the script
    _spp_box = QtWidgets.QGroupBox("Analysis after the run")
    format_box_for_parameter(_spp_box)
    _spv = QtWidgets.QVBoxLayout(_spp_box)
    _spp_help = QtWidgets.QLabel("Run automatically when a run of this script completes, "
                                 "with default settings (change them and re-run in the "
                                 "Analysis tab).")
    _spp_help.setWordWrap(True)
    set_role(_spp_help, "muted")
    _spv.addWidget(_spp_help)
    # (key in the script's record, analysis it runs)
    LIB_PP_KEYS = (("do_summary", "summary"), ("do_rate", "rate"), ("do_dqdv", "ica"),
                   ("find_ir", "pulse"), ("do_gitt", "gitt"), ("do_relax", "relax"),
                   ("do_accuracy", "accuracy"))
    lib_pp_checks = {}
    for _k, _ak in LIB_PP_KEYS:
        _cb = QtWidgets.QCheckBox(ANALYSIS_BY_KEY[_ak]["label"])
        _cb.setToolTip(ANALYSIS_BY_KEY[_ak]["help"])
        lib_pp_checks[_k] = _cb
        _spv.addWidget(_cb)
    lib_pp_esc = QtWidgets.QCheckBox("ESC model (OCV or dynamic, by the cycle names)")
    lib_pp_esc.setToolTip("Cycles named OCV S1..S4 give an OCV model, Dynamic S1..S3 a "
                          "dynamic model\n(using the cell's newest OCV model).")
    lib_pp_hyst = QtWidgets.QCheckBox("  fit hysteresis")
    _prow = QtWidgets.QHBoxLayout()
    _prow.addWidget(QtWidgets.QLabel("  RC pairs:"))
    lib_pp_poles = QtWidgets.QLineEdit("3")
    lib_pp_poles.setMaximumWidth(50)
    _prow.addWidget(lib_pp_poles)
    _prow.addStretch(1)
    for _w in (lib_pp_esc, lib_pp_hyst):
        _spv.addWidget(_w)
    _spv.addLayout(_prow)
    lib_pp_livesoc = QtWidgets.QCheckBox("Live SOC during the run (Kalman filter, needs a "
                                         "dynamic model of the cell)")
    lib_pp_livesoc.setToolTip("The same as a 'live soc' line in a plain-English script.")
    _spv.addWidget(lib_pp_livesoc)
    _sv.addWidget(_spp_box)

    # check, preview, save: the same three steps as the plain-English editor
    _ssave_box = QtWidgets.QGroupBox("Check, preview and save")
    format_box_for_parameter(_ssave_box)
    _ssv2 = QtWidgets.QVBoxLayout(_ssave_box)
    _ck = QtWidgets.QHBoxLayout()
    lib_check_btn = QtWidgets.QPushButton("1. Check")
    lib_check_btn.setToolTip("Check the steps against the MYSTAT's limits. No cell is\n"
                             "needed and nothing is saved.")
    _ck.addWidget(lib_check_btn)
    _ck.addStretch(1)
    _ssv2.addLayout(_ck)
    _prv = QtWidgets.QHBoxLayout()
    _prv.addWidget(QtWidgets.QLabel("2. Preview on cell:"))
    lib_preview_cell = QtWidgets.QComboBox()
    _prv.addWidget(lib_preview_cell, 1)
    lib_preview_btn = QtWidgets.QPushButton("Preview")
    lib_preview_btn.setToolTip("Show every value filled in from this cell, and check the\n"
                               "cell's safety limits. Nothing is saved.")
    _prv.addWidget(lib_preview_btn)
    _ssv2.addLayout(_prv)
    _svrow = QtWidgets.QHBoxLayout()
    _svrow.addWidget(QtWidgets.QLabel("3. Save:"))
    lib_save_shared_btn = QtWidgets.QPushButton("Save as general script")
    lib_save_shared_btn.setToolTip(
        "Save to the shared library, for any cell. A skeleton keeps C, Q, vmin and\n"
        "vmax as names; they are filled in from whichever cell runs it.")
    lib_save_cell_btn = QtWidgets.QPushButton("Save to cell")
    lib_save_cell_btn.setToolTip(
        "Save with the cell chosen in step 2 (listed under Library > Cells). The\n"
        "values are filled in from that cell's properties each time it runs.")
    _svrow.addWidget(lib_save_shared_btn)
    _svrow.addWidget(lib_save_cell_btn)
    _ssv2.addLayout(_svrow)
    _save_help = QtWidgets.QLabel(
        "General script: in the shared library, usable on any cell. Save to cell: kept "
        "with that one cell. Either way C, Q, vmin and vmax are filled in from the "
        "cell when the script runs.")
    _save_help.setWordWrap(True)
    set_role(_save_help, "muted")
    _ssv2.addWidget(_save_help)
    lib_preview_text = QtWidgets.QPlainTextEdit()
    lib_preview_text.setReadOnly(True)
    lib_preview_text.setMaximumHeight(120)
    _ssv2.addWidget(lib_preview_text)
    _sv.addWidget(_ssave_box)

    library_widget.addTab(_scripts_page, "Scripts")


    # ============================================================ behaviour =====

    def _lib_msg(title, text, kind="info"):
        parent = mainwidget if "mainwidget" in globals() else None
        fn = {"info": QtWidgets.QMessageBox.information,
              "warn": QtWidgets.QMessageBox.warning,
              "err": QtWidgets.QMessageBox.critical}[kind]
        fn(parent, title, text)


    def _lib_ask(title, text):
        parent = mainwidget if "mainwidget" in globals() else None
        return QtWidgets.QMessageBox.question(
            parent, title, text,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No) == QtWidgets.QMessageBox.Yes


    def _lib_num(text):
        t = str(text).strip()
        if not t:
            return None
        return float(t)


    # ---------------------------------------------------------------- cells ----

    def lib_refresh_cells(select=None):
        cur = select if select is not None else (
            lib_cell_list.currentItem().text() if lib_cell_list.currentItem() else None)
        lib_cell_list.blockSignals(True)
        lib_cell_list.clear()
        cells = list_cells()
        for c in cells:
            lib_cell_list.addItem(c)
        lib_cell_list.blockSignals(False)
        # keep every cell selector in step
        for combo, lead in ((lib_preview_cell, "<no cell>"),
                            (lib_recipe_cell, "<no cell>")):
            keep = str(combo.currentText())
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(lead)
            for c in cells:
                combo.addItem(c)
            i = combo.findText(keep)
            combo.setCurrentIndex(i if i >= 0 else 0)
            combo.blockSignals(False)
        try:
            exp_refresh_cells()
        except NameError:
            pass
        try:
            an_refresh_cells()
        except NameError:
            pass
        if cur:
            items = lib_cell_list.findItems(cur, QtCore.Qt.MatchExactly)
            if items:
                lib_cell_list.setCurrentItem(items[0])
        elif lib_cell_list.count():
            lib_cell_list.setCurrentRow(0)
        else:
            _lib_show_cell(None)


    def _lib_show_cell(cid):
        for w in (lib_cell_name, lib_cell_chem, lib_cell_q, lib_cell_vmin,
                  lib_cell_vmax, lib_cell_mass, lib_cell_notes):
            w.setText("")
        lib_cell_scripts.clear()
        lib_cell_runs.clear()
        enabled = bool(cid)
        for w in (lib_cell_name, lib_cell_chem, lib_cell_q, lib_cell_vmin, lib_cell_vmax,
                  lib_cell_mass, lib_cell_notes, lib_cell_log, lib_cell_save_btn):
            w.setEnabled(enabled)
        for w in lib_cell_safety.values():
            w.setText("")
            w.setEnabled(enabled)
        lib_cell_id_label.setText(cid or "-")
        if not cid:
            return
        f = load_cell_facts(cid)
        def _s(w, k):
            v = f.get(k)
            w.setText("" if v in (None, "") else str(v))
        _s(lib_cell_name, "name")
        _s(lib_cell_chem, "chemistry")
        _s(lib_cell_q, "nominal_capacity_Ah")
        _s(lib_cell_vmin, "vmin")
        _s(lib_cell_vmax, "vmax")
        _s(lib_cell_mass, "mass_mg")
        _s(lib_cell_notes, "notes")
        for _k, _w in lib_cell_safety.items():
            _s(_w, _k)
        lib_cell_log.setChecked(bool(f.get("log_facts", True)))
        for p in list_cell_scripts(cid):
            it = QtWidgets.QListWidgetItem(os.path.splitext(os.path.basename(p))[0])
            it.setData(QtCore.Qt.UserRole, p)
            lib_cell_scripts.addItem(it)
        for r in cell_runs(cid):
            label = os.path.basename(r)
            try:
                _m = run_meta_load(r)
                _st = _m.get("status", "")
                _n = sum(1 for e in _m.get("events", []) or [] if e.get("kind") == "resumed")
                if _st:
                    label += "  (%s%s)" % (_st, ", resumed %d x" % _n if _n else "")
            except Exception:
                pass
            it = QtWidgets.QListWidgetItem(label)
            it.setData(QtCore.Qt.UserRole, r)
            lib_cell_runs.addItem(it)


    def _lib_current_cell():
        it = lib_cell_list.currentItem()
        return it.text() if it else ""


    def _lib_new_cell():
        parent = mainwidget if "mainwidget" in globals() else None
        name, ok = QtWidgets.QInputDialog.getText(parent, "New cell",
                                                  "Cell ID (letters, digits, - _ .):")
        if not ok or not str(name).strip():
            return
        cid = _sanitize_name(name, "cell")
        if cid in list_cells():
            _lib_msg("New cell", "Cell '%s' already exists." % cid, "warn")
            return
        cell_dir(cid, create=True)
        save_cell_facts(cid, {"log_facts": True, "name": str(name).strip()})
        lib_refresh_cells(select=cid)
        log_message("Created cell %s" % cid)


    def _lib_delete_cell():
        cid = _lib_current_cell()
        if not cid:
            return
        # Only the record is removed. Run data and scripts stay on disk: losing a
        # cell's measurements to a mis-click is not recoverable.
        if not _lib_ask("Delete cell",
                        "Remove the properties record for '%s'?\n\n"
                        "Run data and saved scripts are NOT deleted." % cid):
            return
        try:
            p = os.path.join(cell_dir(cid), "cell.json")
            if os.path.isfile(p):
                os.remove(p)
            log_message("Removed properties record for cell %s" % cid)
        except Exception as exc:
            _lib_msg("Delete cell", str(exc), "err")
        lib_refresh_cells()


    def _lib_save_cell():
        cid = _lib_current_cell()
        if not cid:
            return
        try:
            facts = {
                "log_facts": bool(lib_cell_log.isChecked()),
                "name": str(lib_cell_name.text()).strip(),
                "chemistry": str(lib_cell_chem.text()).strip(),
                "nominal_capacity_Ah": _lib_num(lib_cell_q.text()),
                "vmin": _lib_num(lib_cell_vmin.text()),
                "vmax": _lib_num(lib_cell_vmax.text()),
                "mass_mg": _lib_num(lib_cell_mass.text()),
                "notes": str(lib_cell_notes.text()).strip(),
            }
        except ValueError:
            _lib_msg("Cell properties", "Capacity, Vmin, Vmax and mass must be numbers.",
                     "err")
            return
        # Keep anything else on record (e.g. harvested facts) and set the limits.
        _keep = load_cell_facts(cid)
        for _k, _v in _keep.items():
            facts.setdefault(_k, _v)
        for _k, _lbl, _u in SAFETY_FIELDS:
            _t = str(lib_cell_safety[_k].text()).strip()
            if not _t:
                facts[_k] = None
                continue
            try:
                facts[_k] = float(_t)
            except ValueError:
                _lib_msg("Safety limits", "%s must be a number (or empty)." % _lbl, "err")
                return
            if _k in ("safety_ichg_mA", "safety_idis_mA") and facts[_k] <= 0:
                _lib_msg("Safety limits", "%s must be greater than zero." % _lbl, "err")
                return
        if facts.get("safety_vmin") is not None and facts.get("safety_vmax") is not None \
                and facts["safety_vmin"] >= facts["safety_vmax"]:
            _lib_msg("Safety limits", "'Abort below' must be lower than 'Abort above'.", "err")
            return
        if facts["vmin"] is not None and facts["vmax"] is not None \
                and facts["vmin"] >= facts["vmax"]:
            _lib_msg("Cell properties", "Vmin must be below Vmax.", "err")
            return
        if facts["nominal_capacity_Ah"] is not None and facts["nominal_capacity_Ah"] <= 0:
            _lib_msg("Cell properties", "Capacity must be positive.", "err")
            return
        save_cell_facts(cid, facts)
        log_message("Saved properties for cell %s" % cid)
        try:
            exp_refresh_cell_summary()
        except NameError:
            pass


    def _lib_choose_root():
        global data_root
        parent = mainwidget if "mainwidget" in globals() else None
        d = QtWidgets.QFileDialog.getExistingDirectory(parent, "Choose data folder",
                                                       data_root or "")
        if d:
            data_root = d
            settings_set("data_root", d)          # remembered for the next start
            lib_root_entry.setText(d)
            lib_refresh_cells()
            lib_refresh_scripts()


    # -------------------------------------------------------------- scripts ----

    def lib_refresh_scripts(select_path=None):
        """List shared scripts, then every cell's scripts."""
        lib_script_list.blockSignals(True)
        lib_script_list.clear()
        for p in list_protocols():
            it = QtWidgets.QListWidgetItem("[shared] " + os.path.splitext(os.path.basename(p))[0])
            it.setData(QtCore.Qt.UserRole, p)
            lib_script_list.addItem(it)
        for c in list_cells():
            for p in list_cell_scripts(c):
                it = QtWidgets.QListWidgetItem("[%s] %s" % (c, os.path.splitext(os.path.basename(p))[0]))
                it.setData(QtCore.Qt.UserRole, p)
                lib_script_list.addItem(it)
        lib_script_list.blockSignals(False)
        if select_path:
            for i in range(lib_script_list.count()):
                if lib_script_list.item(i).data(QtCore.Qt.UserRole) == select_path:
                    lib_script_list.setCurrentRow(i)
                    break
        try:
            exp_refresh_scripts()
        except NameError:
            pass


    def _lib_update_kind():
        req = script_requirements(lib_script["cycles"])
        if req:
            lib_script_kind.setText("Skeleton - needs the cell's %s" % ", ".join(req))
            lib_script_kind.setStyleSheet("color: %s;" % THEME["trace"])
        else:
            lib_script_kind.setText("Concrete - fixed values, no cell needed")
            lib_script_kind.setStyleSheet("color: %s;" % THEME["muted"])


    def _lib_pp_to_widgets(pp):
        pp = pp or {}
        lib_pp_esc.setChecked(bool(pp.get("run_esc", False)))
        lib_pp_hyst.setChecked(bool(pp.get("esc_do_hyst", True)))
        lib_pp_poles.setText(str(pp.get("esc_numpoles", 3)))
        # older scripts: a step table is part of the summary, dV/dQ of dQ/dV
        legacy = {"do_summary": ("do_step_table",), "do_dqdv": ("do_dvdq",),
                  "find_ir": ("do_pulse",)}
        for k, cb in lib_pp_checks.items():
            cb.setChecked(any(bool(pp.get(x, False)) for x in (k,) + legacy.get(k, ())))


    def _lib_pp_from_widgets():
        try:
            poles = int(str(lib_pp_poles.text()).strip() or 3)
        except ValueError:
            poles = 3
        return {"run_esc": lib_pp_esc.isChecked(), "esc_do_hyst": lib_pp_hyst.isChecked(),
                "esc_numpoles": poles,
                **{k: cb.isChecked() for k, cb in lib_pp_checks.items()},
                "do_dvdq": lib_pp_checks["do_dqdv"].isChecked()}


    def _lib_load_script_into_editor(payload, path):
        global lib_script, lib_cycle_idx, lib_step_idx
        lib_script = {"name": payload.get("name", ""),
                      "description": payload.get("description", ""),
                      "cycles": copy.deepcopy(payload.get("cycles") or []),
                      "postprocess": dict(payload.get("postprocess") or {}),
                      "test_type": payload.get("test_type", "") or "",
                      "temperatures": dict(payload.get("temperatures") or {}),
                      "log_interval_s": script_log_interval(payload),
                      "live_soc": bool(payload.get("live_soc", False)),
                      "_path": path}
        if not lib_script["cycles"]:
            lib_script["cycles"] = [{"name": "Cycle 1", "steps": []}]
        lib_cycle_idx, lib_step_idx = 0, -1
        lib_script_name.setText(lib_script["name"])
        lib_script_desc.setText(lib_script["description"])
        lib_script_interval.setText("%g" % lib_script["log_interval_s"])
        lib_pp_livesoc.setChecked(lib_script["live_soc"])
        _lib_pp_to_widgets(lib_script["postprocess"])
        _lib_refresh_cycles()
        _lib_update_kind()
        lib_preview_text.setPlainText("")


    def _lib_open_selected_script():
        it = lib_script_list.currentItem()
        if not it:
            return
        path = it.data(QtCore.Qt.UserRole)
        try:
            payload, warns = read_script(path)
        except Exception as exc:
            _lib_msg("Open script", str(exc), "err")
            return
        _lib_load_script_into_editor(payload, path)
        if warns:
            lib_preview_text.setPlainText("Warnings:\n  " + "\n  ".join(warns))


    def _lib_new_script():
        _lib_load_script_into_editor(
            {"name": "", "description": "", "postprocess": {},
             "cycles": [{"name": "Cycle 1", "steps": []}]}, None)
        lib_script_list.clearSelection()
        lib_script_name.setFocus()


    def _lib_dup_script():
        if not lib_script["cycles"]:
            return
        lib_script["_path"] = None
        lib_script_name.setText((str(lib_script_name.text()).strip() or "script") + "_copy")
        lib_script_list.clearSelection()


    def _lib_delete_script():
        it = lib_script_list.currentItem()
        if not it:
            return
        path = it.data(QtCore.Qt.UserRole)
        if not _lib_ask("Delete script", "Delete '%s'?" % it.text()):
            return
        try:
            os.remove(path)
            log_message("Deleted script %s" % it.text())
        except Exception as exc:
            _lib_msg("Delete script", str(exc), "err")
        lib_refresh_scripts()
        _lib_new_script()


    # -------------------------------------------------------- cycle editing ----

    def _lib_refresh_cycles():
        global lib_cycle_idx
        lib_cycle_list.blockSignals(True)
        lib_cycle_list.clear()
        for c in lib_script["cycles"]:
            lib_cycle_list.addItem("%s  (%d steps)" % (c.get("name", "?"), len(c.get("steps", []))))
        lib_cycle_list.blockSignals(False)
        if lib_script["cycles"]:
            lib_cycle_idx = min(max(lib_cycle_idx, 0), len(lib_script["cycles"]) - 1)
            lib_cycle_list.setCurrentRow(lib_cycle_idx)
        _lib_refresh_steps()


    def _lib_cycle_selected():
        global lib_cycle_idx, lib_step_idx
        r = lib_cycle_list.currentRow()
        if r >= 0:
            lib_cycle_idx = r
            lib_step_idx = -1
            _lib_refresh_steps()


    def _lib_add_cycle():
        global lib_cycle_idx
        n = len(lib_script["cycles"]) + 1
        lib_script["cycles"].append({"name": "Cycle %d" % n, "steps": []})
        lib_cycle_idx = len(lib_script["cycles"]) - 1
        _lib_refresh_cycles()


    def _lib_rename_cycle():
        if not lib_script["cycles"]:
            return
        parent = mainwidget if "mainwidget" in globals() else None
        cur = lib_script["cycles"][lib_cycle_idx]["name"]
        name, ok = QtWidgets.QInputDialog.getText(parent, "Rename cycle", "Name:", text=cur)
        if ok and str(name).strip():
            lib_script["cycles"][lib_cycle_idx]["name"] = str(name).strip()
            _lib_refresh_cycles()


    def _lib_del_cycle():
        global lib_cycle_idx
        if len(lib_script["cycles"]) <= 1:
            _lib_msg("Remove cycle", "A script needs at least one cycle.", "warn")
            return
        del lib_script["cycles"][lib_cycle_idx]
        lib_cycle_idx = max(0, lib_cycle_idx - 1)
        _lib_refresh_cycles()
        _lib_update_kind()


    # --------------------------------------------------------- step editing ----

    def _lib_steps():
        if not lib_script["cycles"]:
            return []
        return lib_script["cycles"][lib_cycle_idx]["steps"]


    def _lib_refresh_steps():
        global lib_step_idx
        steps = _lib_steps()
        lib_step_list.blockSignals(True)
        lib_step_list.clear()
        for i, st in enumerate(steps):
            m = st.get("mode", 0)
            name = CUSTOM_MODE_NAMES[m] if 0 <= m < len(CUSTOM_MODE_NAMES) else str(m)
            lib_step_list.addItem("%d. %s   %s" % (i + 1, name, _step_summary_text(st)))
        lib_step_list.blockSignals(False)
        if steps:
            lib_step_idx = min(max(lib_step_idx, 0), len(steps) - 1)
            lib_step_list.setCurrentRow(lib_step_idx)
        else:
            lib_step_idx = -1
        _lib_refresh_fields()
        # refresh the cycle label's step count without losing the selection
        if lib_script["cycles"] and 0 <= lib_cycle_idx < lib_cycle_list.count():
            c = lib_script["cycles"][lib_cycle_idx]
            lib_cycle_list.item(lib_cycle_idx).setText(
                "%s  (%d steps)" % (c.get("name", "?"), len(c.get("steps", []))))


    def _lib_step_selected():
        global lib_step_idx
        lib_step_idx = lib_step_list.currentRow()
        _lib_refresh_fields()


    def _lib_add_step():
        global lib_step_idx
        if not lib_script["cycles"]:
            lib_script["cycles"].append({"name": "Cycle 1", "steps": []})
        m = lib_step_mode.currentIndex()
        st = {"mode": m}
        st.update(copy.deepcopy(SCRIPT_MODE_DEFAULTS.get(m, {})))
        if m == 5:
            st["profile_raw"] = []
            st["profile_data"] = []
            st["check_enable"] = False
        if m == 7:
            st["profile_raw"] = []
            st["profile_data"] = []
        steps = _lib_steps()
        pos = lib_step_idx + 1 if lib_step_idx >= 0 else len(steps)
        steps.insert(pos, st)
        lib_step_idx = pos
        _lib_refresh_steps()
        _lib_update_kind()


    def _lib_move_step(delta):
        global lib_step_idx
        steps = _lib_steps()
        i = lib_step_idx
        j = i + delta
        if i < 0 or j < 0 or j >= len(steps):
            return
        steps[i], steps[j] = steps[j], steps[i]
        lib_step_idx = j
        _lib_refresh_steps()


    def _lib_del_step():
        global lib_step_idx
        steps = _lib_steps()
        if 0 <= lib_step_idx < len(steps):
            del steps[lib_step_idx]
            lib_step_idx = min(lib_step_idx, len(steps) - 1)
            _lib_refresh_steps()
            _lib_update_kind()


    def _lib_ends_changed():
        """The ends editor edits the step's own list; tidy and refresh."""
        steps = _lib_steps()
        if 0 <= lib_step_idx < len(steps):
            st = steps[lib_step_idx]
            if lib_ends_editor.ends:
                st["ends"] = list(lib_ends_editor.ends)
            else:
                st.pop("ends", None)
        _lib_refresh_steps()
        _lib_update_kind()


    def _lib_refresh_fields():
        global _lib_filling
        _lib_filling = True
        lib_field_table.setRowCount(0)
        steps = _lib_steps()
        lib_profile_btn.setVisible(False)
        lib_ends_editor.box.setEnabled(0 <= lib_step_idx < len(steps))
        if 0 <= lib_step_idx < len(steps):
            st = steps[lib_step_idx]
            lib_ends_editor.set(list(st.get("ends") or []))
            m = st.get("mode", 0)
            for k, lbl in SCRIPT_MODE_FIELDS.get(m, []):
                r = lib_field_table.rowCount()
                lib_field_table.insertRow(r)
                key_item = QtWidgets.QTableWidgetItem(lbl)
                key_item.setFlags(key_item.flags() & ~QtCore.Qt.ItemIsEditable)
                key_item.setData(QtCore.Qt.UserRole, k)
                lib_field_table.setItem(r, 0, key_item)
                v = st.get(k, "")
                txt = v if isinstance(v, str) else ("%g" % v if v != "" else "")
                val_item = QtWidgets.QTableWidgetItem(txt)
                if is_expression(v):
                    val_item.setForeground(QtGui.QBrush(QtGui.QColor(THEME["trace"])))
                lib_field_table.setItem(r, 1, val_item)
            if m in (5, 7):
                n = len(st.get("profile_raw", []) or [])
                lib_profile_btn.setText("Load profile file...  (%s)"
                                        % ("%d points loaded" % n if n else "none loaded"))
                lib_profile_btn.setVisible(True)
        lib_field_table.resizeColumnToContents(0)
        _lib_filling = False


    def _lib_field_edited(item):
        if _lib_filling or item.column() != 1:
            return
        steps = _lib_steps()
        if not (0 <= lib_step_idx < len(steps)):
            return
        key = lib_field_table.item(item.row(), 0).data(QtCore.Qt.UserRole)
        txt = str(item.text()).strip()
        st = steps[lib_step_idx]
        if key in _TEXT_FIELDS:
            if key == "control" and txt.upper() not in ("V", "I"):
                _lib_msg("Step field", "Control must be V or I.", "warn")
            else:
                st[key] = txt.upper()
        elif txt.startswith("="):
            # Validate the syntax now, against dummy values, so a typo is caught
            # at authoring time rather than when the script is applied.
            try:
                eval_expression(txt, {k: 1.0 for k in SKELETON_VARIABLES})
                st[key] = txt
            except SkeletonError as exc:
                _lib_msg("Expression", str(exc), "warn")
        elif txt == "":
            st.pop(key, None)
        else:
            try:
                v = float(txt)
                st[key] = int(v) if key in ("max_loops", "curr_range") else v
                if key == "check_duration":
                    st["check_enable"] = v > 0
            except ValueError:
                _lib_msg("Step field",
                         "'%s' is not a number. Start with '=' for an expression." % txt,
                         "warn")
        _lib_refresh_steps()
        _lib_update_kind()


    def _lib_load_profile():
        steps = _lib_steps()
        if not (0 <= lib_step_idx < len(steps)):
            return
        parent = mainwidget if "mainwidget" in globals() else None
        fn, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent, "Load profile", "", "Text/CSV (*.txt *.csv);;All files (*)")
        if not fn:
            return
        try:
            raw = _parse_profile_file(fn)
        except Exception as exc:
            _lib_msg("Load profile", str(exc), "err")
            return
        st = steps[lib_step_idx]
        st["profile_raw"] = raw
        st["profile_data"] = list(raw)       # mode 5 is rescaled when resolved
        _lib_refresh_steps()


    # ---------------------------------------------------------------- save -----

    def _lib_collect_script():
        """Validate the editor contents; returns the script dict or None."""
        name = _sanitize_name(str(lib_script_name.text()).strip(), "")
        if not name:
            _lib_msg("Save script", "Give the script a name first.", "warn")
            return None
        if not any(c.get("steps") for c in lib_script["cycles"]):
            _lib_msg("Save script", "The script has no steps.", "warn")
            return None
        for ci, c in enumerate(lib_script["cycles"]):
            for si, st in enumerate(c.get("steps", [])):
                if st.get("mode") in (5, 7) and not st.get("profile_raw"):
                    _lib_msg("Save script",
                             "%s, step %d needs a profile file." % (c["name"], si + 1),
                             "warn")
                    return None
        try:
            iv = float(str(lib_script_interval.text()).strip())
        except ValueError:
            iv = -1.0
        if not (LOG_INTERVAL_MIN_S <= iv <= LOG_INTERVAL_MAX_S):
            _lib_msg("Save script", "The data interval must be a number of seconds from "
                     "%g to %g." % (LOG_INTERVAL_MIN_S, LOG_INTERVAL_MAX_S), "warn")
            return None
        lib_script["name"] = name
        lib_script["description"] = str(lib_script_desc.text()).strip()
        lib_script["postprocess"] = _lib_pp_from_widgets()
        lib_script["log_interval_s"] = iv
        lib_script["live_soc"] = bool(lib_pp_livesoc.isChecked())
        # The ESC test type follows the cycle names; if ESC cannot find its
        # cycles, say so now rather than after a long run.
        lib_script["test_type"] = infer_test_type(lib_script["cycles"])
        note = esc_naming_note(lib_script["cycles"], lib_script["postprocess"].get("run_esc"))
        if note and not _lib_ask("Save script", "Note: %s.\n\nSave anyway?" % note):
            return None
        return lib_script


    def _lib_write_script(target_dir, cell_id=""):
        s = _lib_collect_script()
        if s is None:
            return
        path = os.path.join(target_dir, s["name"] + ".json")
        if os.path.exists(path) and path != s.get("_path"):
            if not _lib_ask("Save script", "'%s' already exists there. Overwrite?" % s["name"]):
                return
        facts = load_cell_facts(cell_id) if cell_id else None
        try:
            save_protocol_file(path, script_payload(
                s["name"], s["cycles"], postprocess=s["postprocess"],
                description=s["description"], cell_id=cell_id, cell_facts=facts,
                test_type=s.get("test_type", ""),
                temperatures=s.get("temperatures") or {},
                log_interval_s=s.get("log_interval_s"), live_soc=s.get("live_soc", False)))
        except Exception as exc:
            _lib_msg("Save script", str(exc), "err")
            return
        s["_path"] = path
        lib_preview_text.setPlainText("Saved '%s' %s." % (
            s["name"], "to cell %s (Library > Cells)" % cell_id if cell_id
            else "as a general script in the shared library"))
        log_message("Saved script '%s' to %s" % (s["name"], cell_id or "shared library"))
        lib_refresh_scripts(select_path=path)
        if cell_id:
            _lib_show_cell(_lib_current_cell())


    def _lib_save_shared():
        _lib_write_script(protocols_dir(create=True))


    def _lib_preview_cell_id():
        cid = str(lib_preview_cell.currentText())
        return "" if (not cid or cid.startswith("<")) else cid


    def _lib_preview_cell_changed(*_):
        cid = _lib_preview_cell_id()
        lib_save_cell_btn.setText("Save to cell %s" % cid if cid else "Save to cell")
        lib_save_cell_btn.setEnabled(bool(cid))


    def _lib_save_to_cell():
        """3. Save to the cell chosen in step 2 (refused beyond its safety limits)."""
        cid = _lib_preview_cell_id()
        if not cid:
            _lib_msg("Save to cell", "Choose the cell in step 2 (Preview on cell) first.",
                     "warn")
            return
        cycles = lib_script["cycles"]
        facts = load_cell_facts(cid)
        concrete = cycles
        if script_has_expressions(cycles):
            concrete, _rep, errs = resolve_script(cycles, facts)
            if errs:
                lib_preview_text.setPlainText("NOT SAVED - cannot fill in for %s:\n  %s"
                                              % (cid, "\n  ".join(errs)))
                return
        sp = safety_problems(concrete, cell_safety(facts))
        if sp:
            lib_preview_text.setPlainText("NOT SAVED - beyond %s's safety limits:\n  %s"
                                          % (cid, "\n  ".join(sp)))
            return
        _lib_write_script(cell_scripts_dir(cid, create=True), cell_id=cid)


    def _lib_check_script():
        """1. Check: the steps against the MYSTAT's limits; no cell, nothing saved."""
        cycles = lib_script["cycles"]
        if not any(c.get("steps") for c in cycles):
            lib_preview_text.setPlainText("The script has no steps yet.")
            return
        errs, rep = check_recipe({"cycles": cycles,
                                  "postprocess": _lib_pp_from_widgets()}, None, "")
        missing = ["%s, step %d needs a profile file" % (c["name"], si + 1)
                   for c in cycles for si, st in enumerate(c.get("steps", []))
                   if st.get("mode") in (5, 7) and not st.get("profile_raw")]
        errs = list(errs) + missing
        if errs:
            lib_preview_text.setPlainText("NOT OK - %d problem(s):\n  %s"
                                          % (len(errs), "\n  ".join(errs)))
            return
        req = script_requirements(cycles)
        lib_preview_text.setPlainText("\n".join(
            ["OK - %d cycle(s), %d step(s), %s." % (
                len(cycles), sum(len(c.get("steps", [])) for c in cycles),
                "skeleton (uses the cell's %s)" % ", ".join(req) if req
                else "concrete (fixed values)")] + rep
            + ["Next: Preview on a cell (optional), then Save."]))


    def _lib_preview():
        cid = str(lib_preview_cell.currentText())
        cycles = lib_script["cycles"]
        req = script_requirements(cycles)
        if not script_has_expressions(cycles):
            lib_preview_text.setPlainText("Concrete script - no cell values are "
                                          "substituted; it runs exactly as written.")
            return
        if req and cid.startswith("<"):
            lib_preview_text.setPlainText("This skeleton needs %s. Pick a cell to "
                                          "preview it." % ", ".join(req))
            return
        facts = {} if cid.startswith("<") else load_cell_facts(cid)
        out, report, errors = resolve_script(cycles, facts)
        lines = []
        if errors:
            lines.append("CANNOT RESOLVE for %s:" % cid)
            lines += ["  " + e for e in errors]
        else:
            lines.append("Preview on cell %s (nothing saved):" % cid)
            if not cid.startswith("<"):
                sp = safety_problems(out, cell_safety(facts))
                lines += ["  SAFETY - beyond %s's limits: %s" % (cid, x) for x in sp]
        lines += ["  " + r for r in report]
        lib_preview_text.setPlainText("\n".join(lines))


    def _lib_open_cell_script():
        it = lib_cell_scripts.currentItem()
        if not it:
            return
        workspace_show("scripts")
        lib_refresh_scripts(select_path=it.data(QtCore.Qt.UserRole))
        _lib_open_selected_script()


    def _lib_open_run_script():
        it = lib_cell_runs.currentItem()
        if not it:
            return
        p = os.path.join(it.data(QtCore.Qt.UserRole), "protocol.json")
        if not os.path.isfile(p):
            _lib_msg("Run script", "This run has no saved script.", "info")
            return
        try:
            payload, warns = read_script(p)
        except Exception as exc:
            _lib_msg("Run script", str(exc), "err")
            return
        workspace_show("scripts")
        # opened as an unsaved copy: editing a run's record in place would change
        # the documented history of that run
        payload["name"] = (payload.get("name") or "run") + "_rerun"
        _lib_load_script_into_editor(payload, None)
        lib_script_list.clearSelection()
        if warns:
            lib_preview_text.setPlainText("Warnings:\n  " + "\n  ".join(warns))



    # ------------------------------------------------ plain-English scripts ---

    def _lib_recipe_toggled(on):
        lib_recipe_body.setVisible(bool(on))
        lib_recipe_toggle.setText("Hide plain-English editor" if on
                                  else "Open plain-English editor")


    def _lib_recipe_cell_id():
        cid = str(lib_recipe_cell.currentText())
        return "" if (not cid or cid.startswith("<")) else cid


    def _lib_recipe_cell_changed(*_):
        cid = _lib_recipe_cell_id()
        lib_recipe_save_cell_btn.setText("Save to cell %s" % cid if cid else "Save to cell")
        lib_recipe_save_cell_btn.setEnabled(bool(cid))


    def _lib_recipe_show(lines):
        """Results in the box under the editor, and in the message log."""
        out = []
        for ln in lines:
            out += str(ln).split("\n")
        lib_recipe_report.setPlainText("\n".join(out))
        for part in out:
            log_message("Recipe: " + part)


    def _lib_recipe_compile():
        """(payload, notes), or (None, None) after showing the problems."""
        text = str(lib_recipe_text.toPlainText())
        if not text.strip():
            _lib_recipe_show(["The editor is empty."])
            return None, None
        payload, errors, notes = parse_recipe(text)
        if errors:
            _lib_recipe_show(["NOT OK - %d problem(s):" % len(errors)] + errors
                             + ["note: " + n for n in notes])
            return None, None
        return payload, notes


    def _lib_recipe_head(payload):
        cyc = payload["cycles"]
        req = payload.get("requires") or []
        return "'%s': %d cycle(s), %d step(s), data every %g s, %s." % (
            payload.get("name") or "(unnamed)", len(cyc),
            sum(len(c["steps"]) for c in cyc), script_log_interval(payload),
            "skeleton (uses the cell's %s)" % ", ".join(req) if req else
            "concrete (fixed values)")


    def _lib_recipe_cell_problems(payload, cid):
        """(errors, report) of the script filled in for cell cid, safety included."""
        facts = load_cell_facts(cid)
        errs, rep = check_recipe(payload, facts, cid)
        if errs:
            return errs, rep
        concrete = payload["cycles"]
        if script_has_expressions(concrete):
            concrete, _r, _e = resolve_script(concrete, facts)
        sp = safety_problems(concrete, cell_safety(facts))
        if sp:
            errs = ["beyond %s's safety limits: %s" % (cid, x) for x in sp]
        return errs, rep


    def _lib_recipe_check():
        """1. Check: the wording and the MYSTAT's limits; no cell, nothing saved."""
        payload, notes = _lib_recipe_compile()
        if payload is None:
            return
        errs, rep = check_recipe(payload, None, "")
        if errs:
            _lib_recipe_show(["NOT OK - %d problem(s):" % len(errs)] + errs)
            return
        _lib_recipe_show(["OK - " + _lib_recipe_head(payload)] + ["note: " + n for n in notes]
                         + rep + ["Next: Preview on a cell (optional), then Save."])


    def _lib_recipe_preview():
        """2. Preview on a cell: every value filled in, and the cell's safety
        limits. Nothing is saved."""
        payload, notes = _lib_recipe_compile()
        if payload is None:
            return
        cid = _lib_recipe_cell_id()
        if not cid:
            _lib_recipe_show(["Choose a cell to preview the script on."])
            return
        errs, rep = _lib_recipe_cell_problems(payload, cid)
        if errs:
            _lib_recipe_show(["NOT OK on cell %s - %d problem(s):" % (cid, len(errs))] + errs)
            return
        _lib_recipe_show(["Preview on cell %s - %s" % (cid, _lib_recipe_head(payload))]
                         + rep + ["(nothing saved)"])


    def _lib_recipe_save(to_cell):
        """3. Save: as a general script, or to the cell chosen in step 2. The
        script is checked first (and, for a cell, against that cell)."""
        payload, notes = _lib_recipe_compile()
        if payload is None:
            return
        errs, _rep = check_recipe(payload, None, "")
        cid = _lib_recipe_cell_id() if to_cell else ""
        if to_cell and not cid:
            _lib_recipe_show(["Choose the cell in step 2 first."])
            return
        if not errs and cid:
            errs, _rep = _lib_recipe_cell_problems(payload, cid)
        if errs:
            _lib_recipe_show(["NOT SAVED - %d problem(s):" % len(errs)] + errs)
            return
        name = _sanitize_name(payload.get("name") or "", "")
        if not name:
            _lib_recipe_show(['NOT SAVED - give the script a name: add a line  '
                              'script "my test"  at the top.'])
            return
        target = cell_scripts_dir(cid, create=True) if cid else protocols_dir(create=True)
        path = os.path.join(target, name + ".json")
        if os.path.exists(path) and not _lib_ask(
                "Save script", "'%s' already exists %s. Replace it?"
                % (name, "for cell %s" % cid if cid else "in the shared library")):
            return
        try:
            save_protocol_file(path, script_payload(
                name, payload["cycles"], postprocess=payload.get("postprocess"),
                description=payload.get("description", ""), cell_id=cid,
                cell_facts=load_cell_facts(cid) if cid else None,
                temperatures=payload.get("temperatures") or {},
                log_interval_s=payload.get("log_interval_s"),
                live_soc=payload.get("live_soc", False)))
        except Exception as exc:
            _lib_recipe_show(["NOT SAVED - %s" % exc])
            return
        _lib_recipe_show(["Saved '%s' %s." % (name, "to cell %s (Library > Cells)" % cid
                                              if cid else "as a general script in the "
                                              "shared library"),
                          _lib_recipe_head(payload)])
        lib_refresh_scripts(select_path=path)
        try:
            exp_refresh_scripts()
        except NameError:
            pass
        if cid:
            _lib_show_cell(_lib_current_cell())


    def _lib_recipe_upload():
        """Open the script in the Cycles/Steps editor, to edit it step by step."""
        payload, _notes = _lib_recipe_compile()
        if payload is None:
            return
        if any(c.get("steps") for c in lib_script["cycles"]) and not _lib_ask(
                "Open in step editor",
                "Replace the cycles and steps in the editor with this script?\n"
                "(Saved scripts are not changed until you save.)"):
            return
        _lib_load_script_into_editor(payload, None)
        lib_script_list.clearSelection()
        _lib_recipe_show(["'%s' is in the step editor below; save it there or here."
                          % (payload.get("name") or "(unnamed)")])


    lib_recipe_toggle.toggled.connect(_lib_recipe_toggled)
    lib_recipe_cell.currentIndexChanged.connect(_lib_recipe_cell_changed)
    lib_recipe_check_btn.clicked.connect(lambda *_: _lib_recipe_check())
    lib_recipe_preview_btn.clicked.connect(lambda *_: _lib_recipe_preview())
    lib_recipe_save_shared_btn.clicked.connect(lambda *_: _lib_recipe_save(False))
    lib_recipe_save_cell_btn.clicked.connect(lambda *_: _lib_recipe_save(True))
    lib_recipe_upload_btn.clicked.connect(lambda *_: _lib_recipe_upload())
    _lib_recipe_cell_changed()

    # ------------------------------------------------------------ connections --
    lib_root_btn.clicked.connect(_lib_choose_root)
    lib_cell_list.currentItemChanged.connect(lambda *_: _lib_show_cell(_lib_current_cell()))
    lib_cell_new_btn.clicked.connect(_lib_new_cell)
    lib_cell_del_btn.clicked.connect(_lib_delete_cell)
    lib_cell_save_btn.clicked.connect(_lib_save_cell)
    lib_cell_script_edit_btn.clicked.connect(_lib_open_cell_script)
    lib_run_script_btn.clicked.connect(_lib_open_run_script)

    lib_script_list.itemDoubleClicked.connect(lambda *_: _lib_open_selected_script())
    lib_script_list.currentItemChanged.connect(lambda *_: _lib_open_selected_script())
    lib_script_new_btn.clicked.connect(_lib_new_script)
    lib_script_dup_btn.clicked.connect(_lib_dup_script)
    lib_script_del_btn.clicked.connect(_lib_delete_script)

    lib_cycle_list.currentRowChanged.connect(lambda *_: _lib_cycle_selected())
    lib_cycle_add_btn.clicked.connect(_lib_add_cycle)
    lib_cycle_ren_btn.clicked.connect(_lib_rename_cycle)
    lib_cycle_del_btn.clicked.connect(_lib_del_cycle)

    lib_step_list.currentRowChanged.connect(lambda *_: _lib_step_selected())
    lib_step_add_btn.clicked.connect(_lib_add_step)
    lib_step_up_btn.clicked.connect(lambda: _lib_move_step(-1))
    lib_step_down_btn.clicked.connect(lambda: _lib_move_step(1))
    lib_step_del_btn.clicked.connect(_lib_del_step)
    lib_field_table.itemChanged.connect(_lib_field_edited)
    lib_profile_btn.clicked.connect(_lib_load_profile)

    lib_preview_btn.clicked.connect(_lib_preview)
    lib_check_btn.clicked.connect(lambda *_: _lib_check_script())
    lib_preview_cell.currentIndexChanged.connect(_lib_preview_cell_changed)
    _lib_preview_cell_changed()
    lib_save_shared_btn.clicked.connect(_lib_save_shared)
    lib_save_cell_btn.clicked.connect(_lib_save_to_cell)

    _lib_new_script()


    # =============================================================================
    # EXPERIMENTATION TAB  -  choose a cell and a script, Start
    # -----------------------------------------------------------------------------
    # Start (run controls) loads the chosen script for the chosen cell into the
    # step editor - or "Load into step editor" does it first, to read or edit it.
    # A skeleton is resolved against the cell and every substituted value is
    # listed before anything can run.
    # =============================================================================

    exp_loaded_script = {}        # name, kind, cell, path of what is in the editor

    def _make_fold(text, body, key, default_open=True):
        """A small arrow button that shows or hides 'body'. With a settings key
        the choice is kept between sessions; with key None it starts as
        default_open every time. Only the user opens or closes it."""
        btn = QtWidgets.QToolButton()
        btn.setCheckable(True)
        btn.setAutoRaise(True)
        btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        btn.setText(text)
        opened = bool(settings_get(key, default_open)) if key else bool(default_open)
        btn.setChecked(opened)
        btn.setArrowType(QtCore.Qt.DownArrow if opened else QtCore.Qt.RightArrow)
        body.setVisible(opened)

        def _toggled(on):
            btn.setArrowType(QtCore.Qt.DownArrow if on else QtCore.Qt.RightArrow)
            body.setVisible(bool(on))
            if key:
                settings_set(key, bool(on))
        btn.toggled.connect(_toggled)
        return btn


    exp_box = QtWidgets.QGroupBox("Cell and script")
    format_box_for_parameter(exp_box)
    _eb = QtWidgets.QVBoxLayout(exp_box)

    _ecr = QtWidgets.QHBoxLayout()
    _ecl = QtWidgets.QLabel("Cell:")
    _ecl.setFixedWidth(45)
    exp_cell_combo = QtWidgets.QComboBox()
    _ecr.addWidget(_ecl)
    _ecr.addWidget(exp_cell_combo, 1)
    _eb.addLayout(_ecr)

    exp_cell_summary = QtWidgets.QLabel("No cell selected - runs are saved "
                                        "without a cell.")
    exp_cell_summary.setWordWrap(True)
    exp_cell_summary.setStyleSheet("color: %s;" % THEME["muted"])
    _eb.addWidget(exp_cell_summary)

    _esr = QtWidgets.QHBoxLayout()
    _esl = QtWidgets.QLabel("Script:")
    _esl.setFixedWidth(45)
    exp_script_combo = QtWidgets.QComboBox()
    exp_script_combo.setToolTip("Scripts saved to this cell are listed first,\n"
                                "then the shared library.")
    _esr.addWidget(_esl)
    _esr.addWidget(exp_script_combo, 1)
    _eb.addLayout(_esr)

    exp_temps_body = QtWidgets.QWidget()
    _etr = QtWidgets.QHBoxLayout(exp_temps_body)
    _etr.setContentsMargins(0, 0, 0, 0)
    _etr.addWidget(QtWidgets.QLabel("Temp (C)  test:"))
    exp_temp_test = QtWidgets.QLineEdit("25")
    exp_temp_test.setMaximumWidth(55)
    exp_temp_test.setToolTip("Temperature of the test scripts (OCV S1/S3,\n"
                             "Dynamic S1). Recorded with the run; the MYSTAT\n"
                             "does not control temperature.")
    _etr.addWidget(exp_temp_test)
    _etr.addWidget(QtWidgets.QLabel("ref:"))
    exp_temp_ref = QtWidgets.QLineEdit("25")
    exp_temp_ref.setMaximumWidth(55)
    exp_temp_ref.setToolTip("Reference temperature (OCV S2/S4, Dynamic S2/S3).\n"
                            "The ESC model requires 25 C.")
    _etr.addWidget(exp_temp_ref)
    _etr.addStretch(1)
    exp_temps_toggle = _make_fold("Temperatures", exp_temps_body, "exp_temps_open")
    exp_temps_toggle.setToolTip("Show or hide the test and reference temperatures recorded\n"
                                "with the run (a script's 'temps' line fills them in).")

    def _exp_temps_label(*_):
        exp_temps_toggle.setText("Temperatures: test %s C, ref %s C"
                                 % (str(exp_temp_test.text()).strip() or "-",
                                    str(exp_temp_ref.text()).strip() or "-"))
    exp_temp_test.textChanged.connect(_exp_temps_label)
    exp_temp_ref.textChanged.connect(_exp_temps_label)
    _exp_temps_label()
    _eb.addWidget(exp_temps_toggle)
    _eb.addWidget(exp_temps_body)

    exp_apply_btn = QtWidgets.QPushButton("Load into step editor (optional)")
    exp_apply_btn.setToolTip("Resolve the script with this cell's values and show its steps\n"
                             "in the step editor below, to read or edit before Start.\n"
                             "Not needed: Start does this itself for a chosen script.")
    _eb.addWidget(exp_apply_btn)

    exp_report = QtWidgets.QPlainTextEdit()
    exp_report.setReadOnly(True)
    exp_report.setMaximumHeight(110)
    exp_report.setPlaceholderText("The values filled in from the cell appear here when "
                                  "the script is loaded (by Start, or the button above).")
    _eb.addWidget(exp_report)

    exp_loaded_label = QtWidgets.QLabel("Program: (built by hand)")
    exp_loaded_label.setWordWrap(True)
    _eb.addWidget(exp_loaded_label)

    exp_save_btn = QtWidgets.QPushButton("Save current program as script...")
    exp_save_btn.setToolTip("Save the program in the step editor (as edited)\n"
                            "to the shared library or to the selected cell.")
    _eb.addWidget(exp_save_btn)


    def _exp_temperatures():
        """Test and reference temperatures entered for this run (None if blank)."""
        out = {}
        for k, w in (("test", "exp_temp_test"), ("ref", "exp_temp_ref")):
            try:
                t = str(globals()[w].text()).strip()
                out[k] = float(t) if t else None
            except (KeyError, ValueError):
                out[k] = None
        return out


    def exp_refresh_cells():
        keep = str(exp_cell_combo.currentText())
        exp_cell_combo.blockSignals(True)
        exp_cell_combo.clear()
        exp_cell_combo.addItem("<no cell>")
        for c in list_cells():
            exp_cell_combo.addItem(c)
        i = exp_cell_combo.findText(keep)
        exp_cell_combo.setCurrentIndex(i if i >= 0 else 0)
        exp_cell_combo.blockSignals(False)
        exp_refresh_cell_summary()
        exp_refresh_scripts()


    def exp_refresh_cell_summary():
        cid = _selected_cell_id()
        if not cid:
            exp_cell_summary.setText("No cell selected - runs are saved without a cell.")
            return
        f = load_cell_facts(cid)
        bits = []
        if f.get("chemistry"):
            bits.append(str(f["chemistry"]))
        if f.get("nominal_capacity_Ah") not in (None, ""):
            bits.append("Q %.4g Ah" % float(f["nominal_capacity_Ah"]))
        if f.get("vmin") not in (None, "") and f.get("vmax") not in (None, ""):
            bits.append("%.3g-%.3g V" % (float(f["vmin"]), float(f["vmax"])))
        missing = [lbl for k, lbl in (("nominal_capacity_Ah", "capacity"),
                                      ("vmin", "Vmin"), ("vmax", "Vmax"))
                   if f.get(k) in (None, "")]
        txt = "  |  ".join(bits) if bits else "No properties recorded."
        _lim = cell_safety(f)
        txt += "\nSafety limits: %s" % (safety_text(_lim) if _lim else
                                         "none set (step and MYSTAT limits only)")
        if missing:
            txt += "\nMissing: %s (edit in Library > Cells)" % ", ".join(missing)
        exp_cell_summary.setText(txt)


    def exp_refresh_scripts():
        cid = _selected_cell_id()
        keep = exp_script_combo.currentData()
        exp_script_combo.blockSignals(True)
        exp_script_combo.clear()
        exp_script_combo.addItem("<choose a script>", None)
        for p in list_cell_scripts(cid):
            exp_script_combo.addItem("[%s] %s" % (cid, os.path.splitext(os.path.basename(p))[0]), p)
        for p in recommend_protocols(cid):
            exp_script_combo.addItem(os.path.splitext(os.path.basename(p))[0], p)
        i = exp_script_combo.findData(keep) if keep else -1
        exp_script_combo.setCurrentIndex(i if i >= 0 else 0)
        exp_script_combo.blockSignals(False)


    def _exp_install_program(cycles):
        """Replace the step editor's program with concrete cycles."""
        global ccycles, selected_cycle_idx, csteps
        ccycles = copy.deepcopy(cycles)
        if not ccycles:
            ccycles = [{"name": "Cycle 1", "steps": []}]
        selected_cycle_idx = 0
        csteps = ccycles[0]["steps"]
        for fn in ("_refresh_cycles_table", "_refresh_cycle_header_label",
                   "_custom_refresh_table"):
            try:
                globals()[fn]()
            except Exception:
                pass


    def _exp_apply():
        global exp_loaded_script
        path = exp_script_combo.currentData()
        if not path:
            _lib_msg("Apply", "Choose a script first.", "info")
            return
        # Apply only replaces the in-memory program, so it is allowed whether or
        # not a MYSTAT is connected. It is blocked only while a measurement is
        # actually running (the custom runner reads ccycles step by step).
        if state in (States.Measuring_Custom, States.Paused_Custom):
            _lib_msg("Apply", "Stop the running program before applying a script.", "warn")
            return
        try:
            payload, warns = read_script(path)
        except Exception as exc:
            _lib_msg("Apply", str(exc), "err")
            return
        cid = _selected_cell_id()
        facts = load_cell_facts(cid) if cid else {}
        lines = []

        # Mode-table mismatch is refused outright: replaying mode numbers against a
        # different table is how a potentiostatic setpoint ends up on a
        # galvanostatic step.
        saved_modes = payload.get("mode_names")
        if saved_modes and not mode_table_compatible(saved_modes):
            _lib_msg("Apply", "This script was written for a different mode table "
                     "and cannot be applied safely. Rebuild it in the Library.", "err")
            return

        req = script_requirements(payload.get("cycles"))
        # A script can hold expressions that use no cell variable at all (for
        # example a duration written as "=(1-0.9)*3600"). Those still have to be
        # evaluated - left as text they would reach the instrument as strings.
        if script_has_expressions(payload.get("cycles")):
            if req and not cid:
                _lib_msg("Apply", "'%s' is a skeleton that needs a cell's %s.\n"
                         "Select a cell first." % (payload.get("name"), ", ".join(req)),
                         "warn")
                return
            concrete, report, errors = resolve_script(payload.get("cycles"), facts)
            if errors:
                exp_report.setPlainText("CANNOT APPLY to %s:\n  " % (cid or "this run")
                                        + "\n  ".join(errors))
                return
            lines.append("Resolved '%s'%s:" % (payload.get("name"),
                                              " for %s" % cid if req else ""))
            lines += ["  " + r for r in report]
        else:
            concrete = payload.get("cycles") or []
            lines.append("Loaded '%s' (concrete - values as written)." % payload.get("name"))
            # staleness only matters for a concrete script built against a cell
            rec = payload.get("resolved_from") or {}
            if rec.get("cell_id"):
                stale = protocol_staleness(payload, load_cell_facts(rec["cell_id"]))
                if stale:
                    lines.append("NOTE - cell %s has changed since this script "
                                 "was saved:" % rec["cell_id"])
                    lines += ["  " + s for s in stale]
                if cid and rec["cell_id"] != cid:
                    lines.append("NOTE - saved for cell %s, applying to %s."
                                 % (rec["cell_id"], cid))

        for w in warns:
            if "mode table" not in w:
                lines.append("NOTE - " + w)

        _exp_install_program(concrete)
        # always replaced, so a script without analyses does not inherit the last one's
        pp = payload.get("postprocess") or {}
        _run_options_from_script(payload)
        _pp_names = [ANALYSIS_BY_KEY[k]["label"]
                     for k in post_analyses(pp, [c.get("name", "") for c in concrete])]
        if _pp_names:
            lines.append("Analysis after the run (from the script): %s." % ", ".join(_pp_names))

        tt = infer_test_type(concrete)
        tp = payload.get("temperatures") or {}
        for key, w in (("test", exp_temp_test), ("ref", exp_temp_ref)):
            if tp.get(key) is not None:
                w.setText("%g" % float(tp[key]))
        if tp:
            lines.append("Temperatures set from the script: test %s C, ref %s C "
                         "(edit above if this run differs)."
                         % (exp_temp_test.text(), exp_temp_ref.text()))
        _esc_note = esc_naming_note(concrete, (payload.get("postprocess") or {}).get("run_esc"))
        if _esc_note:
            lines.append("NOTE - " + _esc_note + ".")

        _sp = safety_problems(concrete, cell_safety(facts)) if cid else []
        if _sp:
            lines.append("SAFETY - beyond %s's safety limits; Start will refuse until "
                         "fixed:" % cid)
            lines += ["  " + x for x in _sp]

        exp_loaded_script = {"name": payload.get("name", ""),
                             "kind": "skeleton" if req else "concrete",
                             "test_type": tt, "temperatures": dict(tp),
                             "cell": cid, "path": path}
        exp_loaded_label.setText("Program: %s  (%s%s%s)" % (
            exp_loaded_script["name"], exp_loaded_script["kind"],
            ", %s test" % tt if tt else "",
            ", resolved for %s" % cid if req else ""))
        exp_report.setPlainText("\n".join(lines))
        log_message("Applied script '%s'%s" % (payload.get("name"),
                                               " to cell %s" % cid if cid else ""))


    def _exp_prepare_start():
        """Before Start: load the chosen script for the chosen cell unless it is
        already the program in the step editor (then any edits are kept). Returns
        False when it could not be loaded or the user does not confirm."""
        path = exp_script_combo.currentData()
        if not path:
            return True                     # no script chosen: the step editor's program
        cid = _selected_cell_id() or ""
        if (exp_loaded_script.get("path") == path
                and (exp_loaded_script.get("cell") or "") == cid):
            return True
        _exp_apply()
        if not (exp_loaded_script.get("path") == path
                and (exp_loaded_script.get("cell") or "") == cid):
            return False                    # Apply showed why
        names = [ANALYSIS_BY_KEY[k]["label"]
                 for k in post_analyses(run_postprocess, [c.get("name", "") for c in ccycles])]
        return _lib_ask("Start", "Run '%s'%s?\n\nData every %g s. Analyses after the run: "
                        "%s. Live SOC: %s.\n\nThe values filled in from the cell are "
                        "listed under 'Cell and script'."
                        % (exp_loaded_script.get("name", ""), " on cell %s" % cid if cid else
                           " (no cell)", run_log_interval_s,
                           ", ".join(names) if names and postrun_check.isChecked() else "none",
                           "on" if _live_soc_wanted() else "off"))


    def _exp_save_program():
        global exp_loaded_script
        if not any(c.get("steps") for c in ccycles):
            _lib_msg("Save script", "The step editor has no steps.", "warn")
            return
        parent = mainwidget if "mainwidget" in globals() else None
        default = exp_loaded_script.get("name", "")
        name, ok = QtWidgets.QInputDialog.getText(parent, "Save program",
                                                  "Script name:", text=default)
        if not ok or not str(name).strip():
            return
        safe = _sanitize_name(name, "script")
        cid = _selected_cell_id()
        options = ["Shared library"] + (["Cell %s" % cid] if cid else [])
        where, ok = QtWidgets.QInputDialog.getItem(parent, "Save program",
                                                   "Save to:", options, 0, False)
        if not ok:
            return
        to_cell = where.startswith("Cell")
        target = cell_scripts_dir(cid, create=True) if to_cell else protocols_dir(create=True)
        path = os.path.join(target, safe + ".json")
        if os.path.exists(path) and not _lib_ask("Save program",
                                                 "'%s' exists. Overwrite?" % safe):
            return
        try:
            save_protocol_file(path, script_payload(
                safe, ccycles, postprocess=_postproc_collect_cfg(),
                cell_id=cid if to_cell else "",
                cell_facts=load_cell_facts(cid) if to_cell else None,
                test_type=exp_loaded_script.get("test_type", ""),
                temperatures={k: v for k, v in _exp_temperatures().items()
                              if v is not None},
                log_interval_s=run_log_interval_s, live_soc=_live_soc_wanted()))
        except Exception as exc:
            _lib_msg("Save program", str(exc), "err")
            return
        exp_loaded_script = {"name": safe, "kind": "concrete",
                             "test_type": exp_loaded_script.get("test_type", ""),
                             "temperatures": exp_loaded_script.get("temperatures", {}),
                             "cell": cid if to_cell else "", "path": path}
        exp_loaded_label.setText("Program: %s  (concrete)" % safe)
        log_message("Saved program as '%s'" % safe)
        lib_refresh_scripts()
        exp_refresh_scripts()


    def _exp_cell_changed():
        exp_refresh_cell_summary()
        exp_refresh_scripts()


    exp_cell_combo.currentIndexChanged.connect(lambda *_: _exp_cell_changed())
    exp_apply_btn.clicked.connect(_exp_apply)
    exp_save_btn.clicked.connect(_exp_save_program)


    # -- Distribute the built group boxes between Library and Experimentation -----
    _library_names = set(LIBRARY_BOXES)
    _seen = []
    while custom_vbox.count():
        _item = custom_vbox.takeAt(0)
        _w = _item.widget()
        if _w is None:
            # a nested layout (none expected at top level) - keep it with the
            # experimentation column so nothing is silently dropped
            experiment_vbox.addItem(_item)
            continue
        _name = None
        for _n in _library_names:
            if globals().get(_n) is _w:
                _name = _n
                break
        (library_vbox if _name else experiment_vbox).addWidget(_w)
        _seen.append(_name or _w.__class__.__name__)

    _lib_layout = QtWidgets.QVBoxLayout()
    _lib_layout.setContentsMargins(0, 0, 0, 0)
    _lib_layout.addWidget(library_widget)
    library_tab.setLayout(_lib_layout)

    # Cell and script selection sits at the top of Experimentation, directly above
    # the step editor it loads into.
    experiment_vbox.insertWidget(0, exp_box)

    # -- Sequence: several scripts on this cell, one after another ----------------
    # Hidden or shown by the user (the arrow); while hidden, its header still
    # shows what a sequence is doing. Start (run controls) starts the sequence
    # when it holds scripts.
    seq_box = QtWidgets.QGroupBox("")
    format_box_for_parameter(seq_box)
    _sqo = QtWidgets.QVBoxLayout(seq_box)
    seq_body = QtWidgets.QWidget()
    _sqb = QtWidgets.QVBoxLayout(seq_body)
    _sqb.setContentsMargins(0, 0, 0, 0)
    seq_fold = _make_fold("Sequence: several scripts on this cell, one after another",
                          seq_body, None)
    _sqo.addWidget(seq_fold)
    _sqo.addWidget(seq_body)
    seq_list = QtWidgets.QListWidget()
    seq_list.setMaximumHeight(130)
    _sqb.addWidget(seq_list)
    _sqr1 = QtWidgets.QHBoxLayout()
    seq_add_btn = QtWidgets.QPushButton("Add script")
    seq_add_btn.setToolTip("Add the script chosen under 'Cell and script' to the end.")
    seq_remove_btn = QtWidgets.QPushButton("Remove")
    seq_up_btn = QtWidgets.QPushButton("Up")
    seq_down_btn = QtWidgets.QPushButton("Down")
    seq_clear_btn = QtWidgets.QPushButton("Clear")
    for _b in (seq_add_btn, seq_remove_btn, seq_up_btn, seq_down_btn, seq_clear_btn):
        _sqr1.addWidget(_b)
    _sqb.addLayout(_sqr1)
    _sqr2 = QtWidgets.QHBoxLayout()
    seq_load_btn = QtWidgets.QPushButton("Load...")
    seq_save_btn = QtWidgets.QPushButton("Save...")
    seq_check_btn = QtWidgets.QPushButton("Check")
    seq_check_btn.setToolTip("Resolve every script for the cell and check it. With a\n"
                             "dynamic model of the cell, also run the whole sequence on\n"
                             "the model: time per script, and the state each one starts in.")
    for _b in (seq_load_btn, seq_save_btn, seq_check_btn):
        _sqr2.addWidget(_b)
    _sqb.addLayout(_sqr2)
    _sqr3 = QtWidgets.QHBoxLayout()
    seq_stopafter_btn = QtWidgets.QPushButton("Halt after this run")
    seq_continue_btn = QtWidgets.QPushButton("Continue")
    seq_abandon_btn = QtWidgets.QPushButton("Abandon")
    for _b in (seq_stopafter_btn, seq_continue_btn, seq_abandon_btn):
        _sqr3.addWidget(_b)
    _sqb.addLayout(_sqr3)
    seq_status_label = QtWidgets.QLabel("")
    seq_status_label.setWordWrap(True)
    _sqb.addWidget(seq_status_label)
    seq_report = QtWidgets.QPlainTextEdit()
    seq_report.setReadOnly(True)
    seq_report.setMaximumHeight(150)
    seq_report.setPlaceholderText("Check shows each script resolved for the cell here.")
    _sqb.addWidget(seq_report)
    experiment_vbox.insertWidget(1, seq_box)

    seq_plan_paths = []          # the plan being edited (script files, in order)
    seq_plan_name = ""


    def _seq_showing_run():
        return seq_state is not None and seq_state.get("status") in ("running", "waiting",
                                                                     "halted")


    def seq_refresh_box():
        try:
            _seq_refresh_box_inner()
        finally:
            seq_fold.setText(_seq_fold_text())
            _live_sequence_refresh()
            runctl_refresh()


    def _seq_fold_text():
        head = "Sequence"
        if _seq_showing_run():
            items = seq_state["items"]
            i = int(seq_state.get("index", 0))
            st_ = seq_state.get("status", "")
            return "%s '%s': %s, %d of %d (%s)" % (head, seq_state["name"], st_, i + 1,
                                                   len(items), items[i]["name"])
        if seq_plan_paths:
            return "%s: %d script%s - Start runs them in order" % (
                head, len(seq_plan_paths), "" if len(seq_plan_paths) == 1 else "s")
        return "%s: several scripts on this cell, one after another" % head


    def _seq_refresh_box_inner():
        showing = _seq_showing_run()
        keep = seq_list.currentRow()
        seq_list.clear()
        if showing:
            mark = {"completed": "done", "running": "RUNNING", "pending": "",
                    "skipped": "skipped"}
            for k, it in enumerate(seq_state["items"]):
                st_ = it.get("status", "pending")
                seq_list.addItem("%d. %s%s" % (k + 1, it["name"],
                                               "   [%s]" % mark.get(st_, st_.upper())
                                               if mark.get(st_, st_) else ""))
        else:
            for k, p_ in enumerate(seq_plan_paths):
                seq_list.addItem("%d. %s" % (k + 1, os.path.splitext(os.path.basename(p_))[0]))
        if 0 <= keep < seq_list.count():
            seq_list.setCurrentRow(keep)
        status = seq_state.get("status") if seq_state else ""
        for b in (seq_add_btn, seq_remove_btn, seq_up_btn, seq_down_btn, seq_clear_btn,
                  seq_load_btn, seq_check_btn):
            b.setEnabled(not showing)
        seq_save_btn.setEnabled(not showing and bool(seq_plan_paths))
        seq_stopafter_btn.setEnabled(status == "running")
        seq_stopafter_btn.setText("Halt after this run" + (" (set)" if seq_state and
                                  seq_state.get("stop_after_run") else ""))
        seq_continue_btn.setEnabled(status == "halted")
        seq_abandon_btn.setEnabled(status in ("halted", "waiting"))
        if not seq_state or not showing:
            txt = ("Choose a script above and Add it; repeat in the order the scripts "
                   "should run, then click Start. Each becomes its own run with its own "
                   "analyses; the next starts when the previous one has completed and "
                   "been analysed. Clear the list to run a single script again.")
            if seq_state and status == "completed":
                txt = "Sequence '%s' completed (%d runs). " % (seq_state["name"],
                                                              len(seq_state["items"])) + txt
            elif seq_state and status == "abandoned":
                txt = "Sequence '%s' was abandoned. " % seq_state["name"] + txt
            seq_status_label.setText(txt)
            set_role(seq_status_label, "muted")
            return
        items = seq_state["items"]
        i = int(seq_state.get("index", 0))
        nxt = items[i + 1]["name"] if i + 1 < len(items) else None
        if status == "running":
            txt = "Running %d of %d: %s, on %s.%s" % (
                i + 1, len(items), items[i]["name"], seq_state["cell_id"],
                " Then: %s." % nxt if nxt else " It is the last one.")
            if seq_state.get("stop_after_run"):
                txt += " The sequence halts after this run, as asked."
            set_role(seq_status_label, "muted")
        elif status == "waiting":
            txt = "Next: %d of %d, %s - starts %s." % (
                i + 1, len(items), items[i]["name"],
                "when the MYSTAT is connected" if dev is None else
                "when the analysis of the last run has finished" if _pp_busy else "now")
            set_role(seq_status_label, "muted")
        else:
            j = sequence_next_index(seq_state)
            txt = "Halted: %s. Continue %s; Abandon ends the sequence." % (
                seq_state.get("halt_reason", ""),
                "starts %s" % items[j]["name"] if j is not None else "finishes it")
            set_role(seq_status_label, "fault")
        seq_status_label.setText(txt)


    def _seq_add():
        p_ = exp_script_combo.currentData()
        if not p_:
            _lib_msg("Sequence", "Choose a script under 'Cell and script' first.", "info")
            return
        seq_plan_paths.append(p_)
        seq_list.setCurrentRow(len(seq_plan_paths) - 1)
        seq_refresh_box()
        seq_list.setCurrentRow(len(seq_plan_paths) - 1)


    def _seq_move(delta):
        r = seq_list.currentRow()
        j = r + delta
        if 0 <= r < len(seq_plan_paths) and 0 <= j < len(seq_plan_paths):
            seq_plan_paths[r], seq_plan_paths[j] = seq_plan_paths[j], seq_plan_paths[r]
            seq_refresh_box()
            seq_list.setCurrentRow(j)


    def _seq_remove():
        r = seq_list.currentRow()
        if 0 <= r < len(seq_plan_paths):
            seq_plan_paths.pop(r)
            seq_refresh_box()


    def _seq_clear():
        global seq_plan_name
        del seq_plan_paths[:]
        seq_plan_name = ""
        seq_report.setPlainText("")
        seq_refresh_box()


    def _seq_save():
        global seq_plan_name
        name, ok_ = QtWidgets.QInputDialog.getText(mainwidget, "Save sequence",
                                                   "Name of the sequence:",
                                                   text=seq_plan_name or "")
        if not ok_ or not str(name).strip():
            return
        name = str(name).strip()
        fname = _sanitize_name(name, "sequence")
        if os.path.exists(os.path.join(sequences_dir(), fname + ".json")) and not _lib_ask(
                "Save sequence", "'%s' exists. Overwrite it?" % name):
            return
        try:
            path = save_sequence_plan(sequence_plan(name, seq_plan_paths), fname)
        except Exception as exc:
            _lib_msg("Save sequence", str(exc), "err")
            return
        seq_plan_name = name
        log_message("Sequence saved: %s" % path)


    def _seq_load():
        global seq_plan_name
        plans = list_sequence_plans()
        if not plans:
            _lib_msg("Load sequence", "No saved sequences in this data folder.", "info")
            return
        names = [os.path.splitext(os.path.basename(p_))[0] for p_ in plans]
        name, ok_ = QtWidgets.QInputDialog.getItem(mainwidget, "Load sequence",
                                                   "Sequence:", names, 0, False)
        if not ok_ or name not in names:
            return
        try:
            plan, found, missing = load_sequence_plan(plans[names.index(name)])
        except Exception as exc:
            _lib_msg("Load sequence", str(exc), "err")
            return
        del seq_plan_paths[:]
        seq_plan_paths.extend(found)
        seq_plan_name = plan.get("name", name)
        seq_report.setPlainText("")
        seq_refresh_box()
        if missing:
            _lib_msg("Load sequence", "These scripts are no longer in the library and were "
                     "left out:\n  " + "\n  ".join(missing), "warn")


    def _seq_resolve_for_cell():
        """(items, errors, notes, cell id, facts) of the plan for the chosen cell."""
        cid = _selected_cell_id()
        facts = load_cell_facts(cid) if cid else {}
        items, errors, notes = resolve_sequence(seq_plan_paths, facts, cid)
        return items, errors, notes, cid, facts


    def _seq_dryrun(items, cid, facts):
        """Report lines from running the sequence on the cell's dynamic model."""
        models = [m for _p, m in list_cell_models(cell_dir(cid)) if m.get("dyn")] if cid else []
        if not models:
            return ["No dynamic model of %s yet: the time of each script and the state it "
                    "starts in are not predicted (fit the OCV and dynamic tests first)."
                    % (cid or "the cell")], None
        model = models[0]
        temp = float((model.get("dyn") or {}).get("temps", [25.0])[0])
        soc0, how = 0.5, "assumed 50 %"
        if dev is not None and state == States.Idle:
            try:
                soc0 = float(np.clip(np.atleast_1d(soc_of_ocv(model, potential, temp))[0],
                                     0.0, 1.0))
                how = "from the cell's voltage now, %.4f V" % potential
            except Exception:
                pass
        try:
            rows = simulate_sequence(items, model, soc0, temp, cell=facts)
        except Exception as exc:
            return ["The run on the model failed: %s" % exc], None
        lines = ["On the cell's model (%s; start SOC %.0f %%, %s):"
                 % (model.get("name", "model"), 100 * soc0, how)]
        total = 0.0
        for k, r in enumerate(rows, 1):
            total += r["duration_s"]
            lines.append("  %d. %-28s %6.1f h   SOC %3.0f -> %3.0f %%"
                         % (k, r["name"][:28], r["duration_s"] / 3600.0,
                            r["soc_start_pct"], r["soc_end_pct"]))
            for w in r["warnings"][:3]:
                if "ends at once" in w:
                    lines.append("     ! %s - this script may start in a state it does not "
                                 "expect" % w)
                else:
                    lines.append("     ! %s" % w)
        lines.append("  Total about %.1f h (%.1f days), plus the analyses between runs."
                     % (total / 3600.0, total / 86400.0))
        return lines, total


    def seq_check():
        if not seq_plan_paths:
            _lib_msg("Sequence", "Add scripts first.", "info")
            return None
        items, errors, notes, cid, facts = _seq_resolve_for_cell()
        lines = ["Sequence for %s: %d script(s)." % (cid or "no cell", len(seq_plan_paths))]
        for k, it in enumerate(items, 1):
            names = [ANALYSIS_BY_KEY[a]["label"] for a in it["analyses"]]
            lines.append("  %d. %s - %d cycle(s), %s; analyses: %s" % (
                k, it["name"], len(it["cycles"]), "resolved for %s" % cid
                if it["kind"] == "skeleton" else "values as written",
                ", ".join(names) or "none"))
        if errors:
            lines += ["", "PROBLEMS - the sequence cannot start:"] + ["  " + e for e in errors]
        lines += ["  NOTE - " + n for n in notes]
        if not errors:
            dl, _tot = _seq_dryrun(items, cid, facts)
            lines += [""] + dl
        seq_report.setPlainText("\n".join(lines))
        return items, errors, cid


    def seq_start():
        global seq_state, seq_path
        if state != States.Idle or dev is None:
            _lib_msg("Sequence", "Connect the MYSTAT (Hardware) and wait for it to be idle.",
                     "warn")
            return
        if not _selected_cell_id():
            _lib_msg("Sequence", "Choose the cell first: a sequence runs on one cell.", "warn")
            return
        if run_find_interrupted()[0]:
            _lib_msg("Sequence", "There is an interrupted run on this unit. Resume or close "
                     "it first.", "warn")
            return
        res = seq_check()
        if res is None:
            return
        items, errors, cid = res
        if errors:
            _lib_msg("Sequence", "The sequence cannot start: see the problems listed.", "err")
            return
        name = seq_plan_name or "sequence"
        if not _lib_ask("Start sequence", "Run %d scripts on cell %s%s, one after another?\n\n"
                        "%s\n\nEach script is its own run with its own analyses. The next "
                        "starts when the previous one has completed and been analysed. A "
                        "stop or safety stop halts the sequence."
                        % (len(items), cid, " (%s)" % unit_info["name"]
                           if unit_info.get("name") else "",
                           "\n".join("  %d. %s" % (k, it["name"])
                                     for k, it in enumerate(items, 1)))):
            return
        st = new_sequence_state(name, cid, unit_info.get("name", ""), items,
                                os.path.join(sequences_dir(), name + ".json")
                                if seq_plan_name else "")
        sequence_event(st, "started", scripts=[it["name"] for it in items])
        d_ = cell_sequences_dir(cid, create=True)
        path = os.path.join(d_, "%s_%s.json" % (time.strftime("%Y%m%d_%H%M%S"),
                                                _sanitize_name(name, "sequence")))
        seq_state, seq_path = st, path
        seq_save()
        settings_set(sequence_key(), path)
        seq_start_item(0)


    def seq_halt_after_run():
        if seq_state is None or seq_state.get("status") != "running":
            return
        seq_state["stop_after_run"] = not seq_state.get("stop_after_run")
        sequence_event(seq_state, "halt after this run", on=seq_state["stop_after_run"])
        seq_save()
        seq_refresh_box()


    def seq_continue():
        if seq_state is None or seq_state.get("status") != "halted":
            return
        if dev is None or state != States.Idle or run_record is not None:
            _lib_msg("Sequence", "Connect the MYSTAT and finish (or close) any run first.",
                     "warn")
            return
        if run_find_interrupted()[0]:
            _lib_msg("Sequence", "There is an interrupted run on this unit. Resume it (the "
                     "sequence goes on when it completes) or close it first.", "warn")
            return
        j = sequence_next_index(seq_state)
        if j is None:
            seq_state["status"] = "completed"
            seq_save()
            seq_refresh_box()
            return
        it = seq_state["items"][j]
        if it.get("status") not in ("pending", None):
            later = sequence_next_index(dict(seq_state, items=[
                dict(x, status="completed") if k <= j else x
                for k, x in enumerate(seq_state["items"])]))
            if not _lib_ask("Continue sequence", "%s did not complete (%s).\n\nYes: run it "
                            "again from its start.\nNo: skip it and go on with %s."
                            % (it["name"], it.get("status"), seq_state["items"][later]["name"]
                               if later is not None else "the end of the sequence")):
                it["status"] = "skipped"
                sequence_event(seq_state, "skipped", script=it["name"])
                j = later
                if j is None:
                    seq_state["status"] = "completed"
                    seq_save()
                    seq_refresh_box()
                    return
        sequence_event(seq_state, "continued", script=seq_state["items"][j]["name"])
        seq_start_item(j)


    def seq_abandon():
        global seq_state
        if seq_state is None or seq_state.get("status") not in ("halted", "waiting"):
            return
        if not _lib_ask("Abandon sequence", "End the sequence '%s'? Runs already made are "
                        "kept; the scripts not run yet are not started."
                        % seq_state["name"]):
            return
        seq_state["status"] = "abandoned"
        sequence_event(seq_state, "abandoned")
        seq_save()
        settings_set(sequence_key(), "")
        log_message("Sequence '%s' abandoned." % seq_state["name"])
        _seq_refresh()


    seq_add_btn.clicked.connect(lambda *_: _seq_add())
    seq_remove_btn.clicked.connect(lambda *_: _seq_remove())
    seq_up_btn.clicked.connect(lambda *_: _seq_move(-1))
    seq_down_btn.clicked.connect(lambda *_: _seq_move(1))
    seq_clear_btn.clicked.connect(lambda *_: _seq_clear())
    seq_save_btn.clicked.connect(lambda *_: _seq_save())
    seq_load_btn.clicked.connect(lambda *_: _seq_load())
    seq_check_btn.clicked.connect(lambda *_: seq_check())
    seq_stopafter_btn.clicked.connect(lambda *_: seq_halt_after_run())
    seq_continue_btn.clicked.connect(lambda *_: seq_continue())
    seq_abandon_btn.clicked.connect(lambda *_: seq_abandon())

    # -- Channels: every MYSTATLab window (one per MYSTAT) on this computer ---------
    units_box = QtWidgets.QGroupBox("Channels  -  MYSTATs in use on this computer")
    format_box_for_parameter(units_box)
    _ubl = QtWidgets.QVBoxLayout(units_box)
    units_table = QtWidgets.QTableWidget(0, 7)
    units_table.setHorizontalHeaderLabels(["Unit", "Cell", "Program", "Where", "V",
                                           "I (mA)", "Status"])
    units_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
    units_table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    units_table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
    units_table.verticalHeader().setVisible(False)
    units_table.setMaximumHeight(150)
    _ubl.addWidget(units_table)
    _ubr = QtWidgets.QHBoxLayout()
    units_pause_btn = QtWidgets.QPushButton("Pause / Resume")
    units_stop_btn = QtWidgets.QPushButton("Stop now")
    units_stop_step_btn = QtWidgets.QPushButton("After step")
    units_stop_step_btn.setToolTip("Stop after the current step")
    units_stop_cycle_btn = QtWidgets.QPushButton("After cycle")
    units_stop_cycle_btn.setToolTip("Stop after the current cycle")
    units_show_btn = QtWidgets.QPushButton("Show window")
    for _b in (units_pause_btn, units_stop_btn, units_stop_step_btn, units_stop_cycle_btn,
               units_show_btn):
        _ubr.addWidget(_b)
    _ubl.addLayout(_ubr)
    units_note = QtWidgets.QLabel(
        "One MYSTATLab window per MYSTAT (e.g. MYSTATLab.py --unit MYSTAT-B). Stop and "
        "Pause on another unit act in its window within a few seconds; a stop goes "
        "to the run's ending step, as in that window.")
    units_note.setWordWrap(True)
    set_role(units_note, "muted")
    _ubl.addWidget(units_note)
    experiment_vbox.addWidget(units_box)
    units_rows = []


    def _units_status_text(st):
        if not st.get("responding", True):
            return "NOT RESPONDING (no update for %.0f s)" % (
                _real_time() - float(st.get("t_epoch", 0)))
        s_ = st.get("state", "")
        last = st.get("last_run") or {}
        if s_ in ("idle", "not connected") and last.get("status"):
            s_ += " - last run %s" % last["status"].upper() if last["status"] == "safety stop" \
                else " - last run %s %s" % (last["status"], last.get("finished", ""))
        return s_


    def units_refresh_panel():
        global units_rows
        rows = read_unit_statuses()
        keep = None
        r0 = units_table.currentRow()
        if 0 <= r0 < len(units_rows):
            keep = units_rows[r0].get("token")
        units_table.setRowCount(len(rows))
        sel = -1
        for r, st in enumerate(rows):
            name = st.get("unit") or ("(unnamed, port %s)" % st["port"] if st.get("port")
                                      else "(%s)" % (st.get("unit_arg") or "no unit"))
            if st.get("demo"):
                name += " [demo]"
            if st.get("mine"):
                name += "  - this window"
            where = ""
            if st.get("cycle"):
                where = "cycle %d/%d '%s', step %d/%d" % (
                    st["cycle"], st.get("n_cycles", 0), st.get("cycle_name", ""),
                    st.get("step", 0), st.get("n_steps", 0))
            prog = st.get("script", "") or st.get("run", "")
            if st.get("sequence"):
                prog = (prog + "  " if prog else "") + "[sequence %s]" % st["sequence"]
            vals = [name, st.get("cell", ""), prog, where,
                    "%.4f" % st["V"] if st.get("V") is not None else "",
                    "%.3f" % st["I_mA"] if st.get("I_mA") is not None else "",
                    _units_status_text(st)]
            for c, v in enumerate(vals):
                units_table.setItem(r, c, QtWidgets.QTableWidgetItem(str(v)))
            if keep and st.get("token") == keep:
                sel = r
        units_rows = rows
        if sel >= 0:
            units_table.selectRow(sel)


    def _units_selected():
        r = units_table.currentRow()
        if 0 <= r < len(units_rows):
            return units_rows[r]
        _lib_msg("Channels", "Choose a unit in the list first.", "info")
        return None


    def _units_act(action):
        st = _units_selected()
        if st is None:
            return
        if action == "pause":
            action = "resume" if st.get("state") == "paused" else "pause"
        name = st.get("unit") or "this unit"
        if st.get("mine"):
            {"pause": custom_pause, "resume": custom_resume_paused,
             "stop": custom_stop_clicked,
             "stop_step": lambda: custom_request_stop("step"),
             "stop_cycle": lambda: custom_request_stop("cycle"),
             "show": lambda: None}[action]()
            return
        if st.get("state") not in ("running", "paused") and action != "show":
            _lib_msg("Channels", "%s is not running a program." % name, "info")
            return
        if action.startswith("stop") and not _lib_ask(
                "Stop", "Stop the run on %s (%s)%s?" % (
                    name, st.get("cell") or "no cell",
                    {"stop": " now", "stop_step": " after its current step",
                     "stop_cycle": " after its current cycle"}[action])):
            return
        try:
            send_unit_request(st["token"], action)
        except Exception as exc:
            _lib_msg("Channels", "Could not send the request: %s" % exc, "err")
            return
        log_message("Asked %s to %s." % (name, action.replace("_", " after ")))


    units_pause_btn.clicked.connect(lambda *_: _units_act("pause"))
    units_stop_btn.clicked.connect(lambda *_: _units_act("stop"))
    units_stop_step_btn.clicked.connect(lambda *_: _units_act("stop_step"))
    units_stop_cycle_btn.clicked.connect(lambda *_: _units_act("stop_cycle"))
    units_show_btn.clicked.connect(lambda *_: _units_act("show"))

    _exp_layout = QtWidgets.QVBoxLayout()
    _exp_layout.setContentsMargins(0, 0, 0, 0)
    _exp_layout.addWidget(experiment_scroll)
    experiment_tab.setLayout(_exp_layout)

    _custom_tab_layout = QtWidgets.QVBoxLayout()
    _custom_tab_layout.setContentsMargins(0, 0, 0, 0)
    tabs[4].setLayout(_custom_tab_layout)

    # Populate the cycles table and the cycle header label with the initial state
    # (one empty 'Cycle 1'). Calling these here, once the GUI is fully built, is
    # safe - earlier calls during widget creation are guarded with NameError catches.
    _refresh_cycles_table()
    _refresh_cycle_header_label()

    # The data folder chosen last time, if it is still there.
    _saved_root = settings_get("data_root", "")
    if _saved_root and os.path.isdir(_saved_root):
        data_root = _saved_root
        lib_root_entry.setText(_saved_root)

    # Populate the library and experimentation selectors now that every widget
    # exists.
    try:
        lib_refresh_cells()
        lib_refresh_scripts()
        exp_refresh_cells()
    except Exception as _init_exc:
        log_message("Library initialisation: %s" % _init_exc)
    seq_load_pointer()              # a sequence this unit was running, if any

    # =============================================================================
    # ANALYSIS TAB  -  analyse recorded data: runs of a cell, folders, other files
    # -----------------------------------------------------------------------------
    # Choose data (a cell's runs, or files from anywhere), choose an analysis, set
    # what it needs, Run. The work happens in a background thread through the
    # ANALYSIS ENGINE functions, so the window (and a running test) never waits.
    # Every result is saved at once to the data's analysis folder (CSV tables,
    # figures, settings) and shown here: headline numbers first, then tables and
    # plots. Models a fit produces are kept with the cell.
    # =============================================================================

    class _LogBridge(QtCore.QObject):
        """Carries log records from any thread to the message log (GUI thread)."""
        message = QtCore.pyqtSignal(str)


    class _GuiLogHandler(logging.Handler):
        def emit(self, record):
            try:
                _log_bridge.message.emit(self.format(record))
            except Exception:
                pass


    _log_bridge = _LogBridge()
    _log_bridge.message.connect(log_message)
    _gui_log_handler = _GuiLogHandler(level=logging.INFO)
    _gui_log_handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(_gui_log_handler)
    _logger.setLevel(logging.INFO)


    class _Job(QtCore.QThread):
        """Run fn() off the GUI thread; done carries (result, error text)."""
        done = QtCore.pyqtSignal(object, object)

        def __init__(self, fn, parent=None):
            super().__init__(parent)
            self._fn = fn

        def run(self):
            try:
                out, err = self._fn(), None
            except Exception as exc:
                out, err = None, "%s: %s" % (type(exc).__name__, exc)
                _logger.debug(traceback_text())
            self.done.emit(out, err)


    def traceback_text():
        import traceback
        return traceback.format_exc()


    _jobs = []                       # keeps running threads referenced


    def run_job(fn, on_done):
        job = _Job(fn)
        _jobs.append(job)
        job.done.connect(on_done)

        def _release():
            # drop the reference only once the thread has really ended
            job.wait()
            if job in _jobs:
                _jobs.remove(job)
        job.finished.connect(_release)
        job.start()
        return job


    class PandasModel(QtCore.QAbstractTableModel):
        """A DataFrame shown in a QTableView (read only; numbers to 6 digits)."""

        def __init__(self, df=None, parent=None):
            super().__init__(parent)
            self._df = df if df is not None else pandas.DataFrame()

        def rowCount(self, parent=None):
            return len(self._df)

        def columnCount(self, parent=None):
            return len(self._df.columns)

        def data(self, index, role=QtCore.Qt.DisplayRole):
            if not index.isValid() or role != QtCore.Qt.DisplayRole:
                return None
            v = self._df.iat[index.row(), index.column()]
            if isinstance(v, (float, np.floating)):
                return "" if not np.isfinite(v) else "%.6g" % v
            return str(v)

        def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
            if role != QtCore.Qt.DisplayRole:
                return None
            if orientation == QtCore.Qt.Horizontal:
                return str(self._df.columns[section])
            return str(section + 1)


    PLOT_COLORS = ("#1C5D7A", "#C47A12", "#2F7D4F", "#B3261E", "#6A4C93", "#2E67B1",
                   "#8C6D1F", "#3E8E9E", "#9C4F72", "#5E6A70")


    class ResultView(QtWidgets.QWidget):
        """Headline and notes, a table and a plot of one result."""

        def __init__(self, parent=None, compact=True):
            super().__init__(parent)
            self.res = None
            v = QtWidgets.QVBoxLayout(self)
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(4)
            self.text = QtWidgets.QPlainTextEdit()
            self.text.setReadOnly(True)
            self.text.setMaximumHeight(150 if compact else 220)
            v.addWidget(self.text)
            self.split = QtWidgets.QSplitter(QtCore.Qt.Vertical if compact else QtCore.Qt.Horizontal)
            tw = QtWidgets.QWidget()
            tl = QtWidgets.QVBoxLayout(tw)
            tl.setContentsMargins(0, 0, 0, 0)
            tr = QtWidgets.QHBoxLayout()
            tr.addWidget(QtWidgets.QLabel("Table:"))
            self.table_combo = QtWidgets.QComboBox()
            tr.addWidget(self.table_combo, 1)
            tl.addLayout(tr)
            self.table = QtWidgets.QTableView()
            self.table.setAlternatingRowColors(True)
            self.model = PandasModel()
            self.table.setModel(self.model)
            tl.addWidget(self.table)
            pw = QtWidgets.QWidget()
            pl = QtWidgets.QVBoxLayout(pw)
            pl.setContentsMargins(0, 0, 0, 0)
            prow = QtWidgets.QHBoxLayout()
            prow.addWidget(QtWidgets.QLabel("Plot:"))
            self.plot_combo = QtWidgets.QComboBox()
            prow.addWidget(self.plot_combo, 1)
            pl.addLayout(prow)
            self.plot = pyqtgraph.PlotWidget()
            self.plot.setMinimumHeight(180)
            pl.addWidget(self.plot)
            self.split.addWidget(tw)
            self.split.addWidget(pw)
            v.addWidget(self.split, 1)
            self.table_combo.currentIndexChanged.connect(lambda *_: self._show_table())
            self.plot_combo.currentIndexChanged.connect(lambda *_: self._show_plot())

        def show_result(self, res):
            self.res = res
            lines = list(res.get("headline", []))
            if res.get("notes"):
                lines += [""] + ["- " + n for n in res["notes"]]
            if res.get("_saved_to"):
                lines += ["", "Saved in " + res["_saved_to"]]
            self.text.setPlainText("\n".join(lines))
            for combo, items in ((self.table_combo, [n for n, _t in res.get("tables", [])]),
                                 (self.plot_combo, [p["title"] for p in res.get("plots", [])])):
                combo.blockSignals(True)
                combo.clear()
                combo.addItems(items)
                combo.blockSignals(False)
            self._show_table()
            self._show_plot()

        def current_table(self):
            if not self.res or not self.res.get("tables"):
                return None, None
            k = max(0, self.table_combo.currentIndex())
            return self.res["tables"][k] if k < len(self.res["tables"]) else (None, None)

        def current_plot(self):
            if not self.res or not self.res.get("plots"):
                return None
            k = max(0, self.plot_combo.currentIndex())
            return self.res["plots"][k] if k < len(self.res["plots"]) else None

        def _show_table(self):
            _name, df = self.current_table()
            self.model = PandasModel(df if df is not None else pandas.DataFrame())
            self.table.setModel(self.model)

        def _show_plot(self):
            spec = self.current_plot()
            pi = self.plot.getPlotItem()
            pi.clear()
            try:
                if pi.legend is not None:
                    pi.legend.clear()
            except Exception:
                pass
            if spec is None:
                return
            pi.setTitle(spec["title"])
            pi.setLabel("bottom", spec["xlabel"])
            pi.setLabel("left", spec["ylabel"])
            pi.setLogMode(x=spec.get("xlog", False), y=spec.get("ylog", False))
            pi.setDownsampling(auto=True, mode="peak")
            pi.setClipToView(True)
            if 1 < len(spec["series"]) <= 12:
                pi.addLegend(offset=(10, 10))
            for k, s_ in enumerate(spec["series"]):
                x, y = np.asarray(s_["x"], float), np.asarray(s_["y"], float)
                ok = np.isfinite(x) & np.isfinite(y)
                if spec.get("xlog"):
                    ok &= x > 0
                if spec.get("ylog"):
                    ok &= y > 0
                col = PLOT_COLORS[k % len(PLOT_COLORS)]
                if s_["style"] == "points":
                    pi.plot(x[ok], y[ok], pen=None, symbol="o", symbolSize=5,
                            symbolBrush=col, symbolPen=None, name=s_["name"])
                else:
                    pi.plot(x[ok], y[ok], pen=pyqtgraph.mkPen(col, width=1.5), name=s_["name"])
            pi.enableAutoRange()


    class ResultWindow(QtWidgets.QDialog):
        """A result in a window of its own (wide table and plot)."""

        def __init__(self, res, parent=None):
            super().__init__(parent)
            self.setWindowTitle(res.get("title", "Result"))
            self.resize(1100, 700)
            v = QtWidgets.QVBoxLayout(self)
            self.view = ResultView(self, compact=False)
            v.addWidget(self.view)
            self.view.show_result(res)


    # ---- state -----------------------------------------------------------------------
    an_extra_sources = []            # files/folders added with "Add files" / "Add folder"
    an_results = []                  # results shown this session (newest last)
    an_param_widgets = {}            # setting name -> widget
    an_dataset_cache = {}            # (source, reader, mtime) -> Dataset
    an_busy = False
    _an_windows = []

    analysis_tab = QtWidgets.QWidget()
    _anv = QtWidgets.QVBoxLayout(analysis_tab)
    _anv.setContentsMargins(0, 0, 0, 0)
    an_split = QtWidgets.QSplitter(QtCore.Qt.Vertical)
    an_split.setChildrenCollapsible(False)
    _anv.addWidget(an_split)

    _an_scroll = QtWidgets.QScrollArea()
    _an_scroll.setWidgetResizable(True)
    _an_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
    _an_inner = QtWidgets.QWidget()
    _an_cv = QtWidgets.QVBoxLayout(_an_inner)
    _an_cv.setAlignment(QtCore.Qt.AlignTop)
    _an_cv.setSpacing(5)
    _an_cv.setContentsMargins(3, 3, 3, 3)
    _an_scroll.setWidget(_an_inner)
    an_split.addWidget(_an_scroll)

    # -- data
    _an_data_box = QtWidgets.QGroupBox("1. Data")
    format_box_for_parameter(_an_data_box)
    _adv = QtWidgets.QVBoxLayout(_an_data_box)
    _arow = QtWidgets.QHBoxLayout()
    _arow.addWidget(QtWidgets.QLabel("Cell:"))
    an_cell_combo = QtWidgets.QComboBox()
    an_cell_combo.setToolTip("Runs of this cell are listed below; its capacity and\n"
                             "voltage limits are used by the analyses, and fitted\n"
                             "models are kept with it.")
    _arow.addWidget(an_cell_combo, 1)
    _adv.addLayout(_arow)
    an_data_list = QtWidgets.QListWidget()
    an_data_list.setMinimumHeight(110)
    an_data_list.setToolTip("Tick the data to analyse. Runs of the cell first,\n"
                            "then files and folders you added.")
    _adv.addWidget(an_data_list)
    _arow2 = QtWidgets.QHBoxLayout()
    an_add_files_btn = QtWidgets.QPushButton("Add files...")
    an_add_files_btn.setToolTip("CSV / TXT / Excel files with time, voltage and current\n"
                                "columns (any cycler), MYSTAT cycle CSVs, or - with\n"
                                "'Read with' set - a cycler's own files through cellpy.")
    an_add_folder_btn = QtWidgets.QPushButton("Add folder...")
    an_add_folder_btn.setToolTip("A MYSTATLab run folder or a folder of MYSTAT cycle CSVs.")
    an_remove_btn = QtWidgets.QPushButton("Remove")
    an_remove_btn.setToolTip("Remove the selected added file or folder from the list.")
    for _b in (an_add_files_btn, an_add_folder_btn, an_remove_btn):
        _arow2.addWidget(_b)
    _adv.addLayout(_arow2)
    _arow3 = QtWidgets.QHBoxLayout()
    _arow3.addWidget(QtWidgets.QLabel("Read with:"))
    an_reader_combo = QtWidgets.QComboBox()
    an_reader_combo.addItem("MYSTATLab (runs, MYSTAT CSV, any table)", "")
    for _k, _lbl in CELLPY_INSTRUMENTS:
        an_reader_combo.addItem("cellpy: %s" % _lbl, _k)
    an_reader_combo.setToolTip("How added files are read. The cellpy readers need cellpy\n"
                               "installed and apply to files added after choosing.")
    _arow3.addWidget(an_reader_combo, 1)
    _adv.addLayout(_arow3)
    an_data_info = QtWidgets.QLabel("")
    an_data_info.setWordWrap(True)
    set_role(an_data_info, "muted")
    _adv.addWidget(an_data_info)
    _an_cv.addWidget(_an_data_box)

    # -- analysis
    _an_box = QtWidgets.QGroupBox("2. Analysis")
    format_box_for_parameter(_an_box)
    _aav = QtWidgets.QVBoxLayout(_an_box)
    an_combo = QtWidgets.QComboBox()
    _last_group = None
    for _a in ANALYSES:
        if _a["group"] != _last_group:
            if _last_group is not None:
                an_combo.insertSeparator(an_combo.count())
            _last_group = _a["group"]
        an_combo.addItem("%s  (%s)" % (_a["label"], _a["group"]), _a["key"])
    _aav.addWidget(an_combo)
    an_help = QtWidgets.QLabel("")
    an_help.setWordWrap(True)
    set_role(an_help, "muted")
    _aav.addWidget(an_help)
    an_form_holder = QtWidgets.QWidget()
    an_form = QtWidgets.QFormLayout(an_form_holder)
    an_form.setContentsMargins(0, 0, 0, 0)
    _aav.addWidget(an_form_holder)
    _arow4 = QtWidgets.QHBoxLayout()
    an_run_btn = QtWidgets.QPushButton("Run analysis")
    set_role(an_run_btn, "primary")
    an_defaults_btn = QtWidgets.QPushButton("Defaults")
    an_defaults_btn.setToolTip("Clear the settings back to their defaults.")
    _arow4.addWidget(an_run_btn, 1)
    _arow4.addWidget(an_defaults_btn)
    _aav.addLayout(_arow4)
    an_status = QtWidgets.QLabel("")
    an_status.setWordWrap(True)
    _aav.addWidget(an_status)
    _an_cv.addWidget(_an_box)

    # -- result
    _an_res_box = QtWidgets.QWidget()
    _arv = QtWidgets.QVBoxLayout(_an_res_box)
    _arv.setContentsMargins(3, 0, 3, 3)
    _arow5 = QtWidgets.QHBoxLayout()
    _arow5.addWidget(QtWidgets.QLabel("3. Result:"))
    an_result_combo = QtWidgets.QComboBox()
    an_result_combo.setToolTip("Results of this session; 'Open saved result' reads one\n"
                               "from a data folder (also those made after a run).")
    _arow5.addWidget(an_result_combo, 1)
    an_open_result_btn = QtWidgets.QPushButton("Open saved...")
    _arow5.addWidget(an_open_result_btn)
    _arv.addLayout(_arow5)
    an_view = ResultView(compact=True)
    _arv.addWidget(an_view, 1)
    _arow6 = QtWidgets.QHBoxLayout()
    an_window_btn = QtWidgets.QPushButton("Open in window")
    an_copy_btn = QtWidgets.QPushButton("Copy table")
    an_copy_btn.setToolTip("Copy the table shown (tab-separated; pastes into a spreadsheet).")
    an_save_table_btn = QtWidgets.QPushButton("Save table...")
    an_save_fig_btn = QtWidgets.QPushButton("Save figure...")
    an_save_fig_btn.setToolTip("PNG, SVG or PDF, drawn with matplotlib for publication.")
    an_folder_btn = QtWidgets.QPushButton("Open folder")
    an_folder_btn.setToolTip("Open the folder this result was saved in.")
    for _b in (an_window_btn, an_copy_btn, an_save_table_btn, an_save_fig_btn, an_folder_btn):
        _arow6.addWidget(_b)
    _arv.addLayout(_arow6)
    an_split.addWidget(_an_res_box)
    an_split.setStretchFactor(0, 0)
    an_split.setStretchFactor(1, 1)


    # ---- behaviour -------------------------------------------------------------------

    def _an_key():
        return an_combo.currentData() or ANALYSES[0]["key"]


    def _an_cell():
        t = str(an_cell_combo.currentText())
        return "" if t.startswith("<") else t


    def an_refresh_cells():
        keep = str(an_cell_combo.currentText())
        an_cell_combo.blockSignals(True)
        an_cell_combo.clear()
        an_cell_combo.addItem("<no cell>")
        for c in list_cells():
            an_cell_combo.addItem(c)
        i = an_cell_combo.findText(keep)
        an_cell_combo.setCurrentIndex(i if i >= 0 else (1 if an_cell_combo.count() > 1 else 0))
        an_cell_combo.blockSignals(False)
        an_refresh_data()
        try:
            _an_build_form()            # the cell's models and scripts
        except NameError:
            pass


    def _run_label(run):
        meta = _read_json(os.path.join(run, "run_metadata.json")) or {}
        bits = [os.path.basename(run)]
        if meta.get("script"):
            bits.append(str(meta["script"]))
        st = meta.get("status")
        if st and st != "completed":
            bits.append(st)
        if meta.get("simulated"):
            bits.append("simulated")
        return "  -  ".join(bits)


    def an_refresh_data():
        """Runs of the chosen cell, then added sources (ticks are kept)."""
        ticked = {an_data_list.item(k).data(QtCore.Qt.UserRole)
                  for k in range(an_data_list.count())
                  if an_data_list.item(k).checkState() == QtCore.Qt.Checked}
        an_data_list.clear()
        cid = _an_cell()
        rows = [(r, "run: " + _run_label(r)) for r in cell_runs(cid)] if cid else []
        rows += [(src, "added: %s%s" % (src, "  [cellpy %s]" % rd if rd else ""))
                 for src, rd in an_extra_sources]
        for src, label in rows:
            it = QtWidgets.QListWidgetItem(label)
            it.setData(QtCore.Qt.UserRole, src)
            it.setFlags(it.flags() | QtCore.Qt.ItemIsUserCheckable)
            it.setCheckState(QtCore.Qt.Checked if src in ticked else QtCore.Qt.Unchecked)
            an_data_list.addItem(it)
        an_data_info.setText("" if rows else (
            "No runs for this cell yet. Add files or folders, or choose another cell."
            if cid else "Choose a cell, or add files or folders."))


    def _an_ticked():
        return [an_data_list.item(k).data(QtCore.Qt.UserRole)
                for k in range(an_data_list.count())
                if an_data_list.item(k).checkState() == QtCore.Qt.Checked]


    def _an_add_files():
        parent = mainwidget if "mainwidget" in globals() else None
        files, _f = QtWidgets.QFileDialog.getOpenFileNames(
            parent, "Add data files", data_root or "",
            "Data files (*.csv *.txt *.tsv *.xlsx *.xls *.res *.mpr *.nda *.ndax);;All files (*)")
        rd = an_reader_combo.currentData() or ""
        for f in files or []:
            if all(f != s_ for s_, _r in an_extra_sources):
                an_extra_sources.append((f, rd))
        an_refresh_data()
        _an_tick(files or [])


    def _an_add_folder():
        parent = mainwidget if "mainwidget" in globals() else None
        d = QtWidgets.QFileDialog.getExistingDirectory(parent, "Add a run folder or a folder "
                                                       "of MYSTAT CSV files", data_root or "")
        if d and all(d != s_ for s_, _r in an_extra_sources):
            an_extra_sources.append((d, ""))
            an_refresh_data()
            _an_tick([d])


    def _an_tick(sources):
        for k in range(an_data_list.count()):
            it = an_data_list.item(k)
            if it.data(QtCore.Qt.UserRole) in sources:
                it.setCheckState(QtCore.Qt.Checked)


    def _an_remove():
        it = an_data_list.currentItem()
        if it is None:
            return
        src = it.data(QtCore.Qt.UserRole)
        an_extra_sources[:] = [(s_, r_) for s_, r_ in an_extra_sources if s_ != src]
        an_refresh_data()


    def _an_build_form():
        """The settings of the chosen analysis (blank = the default in grey)."""
        while an_form.count():
            item = an_form.takeAt(0)
            w = item.widget() if item is not None else None
            if w is not None:
                w.setParent(None)
        an_param_widgets.clear()
        a = ANALYSIS_BY_KEY[_an_key()]
        an_help.setText(a["help"] + ("  Needs cellpy." if "cellpy" in a["needs"] else ""))
        if "script" in a["needs"]:
            sc = QtWidgets.QComboBox()
            for p_ in list_protocols():
                sc.addItem("[shared] " + os.path.splitext(os.path.basename(p_))[0], p_)
            cid = _an_cell()
            if cid:
                for p_ in list_cell_scripts(cid):
                    sc.addItem("[%s] %s" % (cid, os.path.splitext(os.path.basename(p_))[0]), p_)
            sc.setToolTip("The script to run on the cell's model.")
            an_form.addRow("Script", sc)
            an_param_widgets["__script__"] = sc
        for name, label, default, hlp in a["params"]:
            if name == "model":
                w = QtWidgets.QComboBox()
                w.setEditable(True)
                w.addItem("", "")
                folder = cell_dir(_an_cell()) if _an_cell() else None
                for path, m in list_cell_models(folder):
                    w.addItem("%s  (%s)" % (m.get("name"), os.path.basename(path)), path)
                w.addItem("Browse for a model file...", "__browse__")
                w.setToolTip(hlp)
                w.activated.connect(lambda _i, w_=w: _an_model_browse(w_))
            else:
                w = QtWidgets.QLineEdit()
                w.setPlaceholderText(str(default) if default != "" else (hlp or "blank"))
                w.setToolTip(hlp or label)
            an_form.addRow(label, w)
            an_param_widgets[name] = w


    def _an_model_browse(w):
        if w.currentData() != "__browse__":
            return
        parent = mainwidget if "mainwidget" in globals() else None
        f, _x = QtWidgets.QFileDialog.getOpenFileName(parent, "ESC model file", data_root or "",
                                                      "Model files (*.json)")
        if f:
            w.insertItem(w.count() - 1, os.path.basename(f), f)
            w.setCurrentIndex(w.count() - 2)
        else:
            w.setCurrentIndex(0)


    def _an_params():
        p = {}
        for name, w in an_param_widgets.items():
            if name == "__script__":
                continue
            if isinstance(w, QtWidgets.QComboBox):           # model: listed, or a typed path
                v = w.currentData()
                if v in (None, "", "__browse__"):
                    t = str(w.currentText()).strip()
                    v = t if os.path.isfile(t) else ""
                p[name] = v
            else:
                p[name] = str(w.text()).strip()
        return {k: v for k, v in p.items() if v != ""}


    def _an_defaults():
        for name, w in an_param_widgets.items():
            if isinstance(w, QtWidgets.QLineEdit):
                w.setText("")
            elif isinstance(w, QtWidgets.QComboBox) and name != "__script__":
                w.setCurrentIndex(0)


    def _an_load(source, reader, cell_id):
        """A Dataset (cached while the files are unchanged)."""
        try:
            mtime = max(os.path.getmtime(f) for f in ([source] + glob.glob(
                os.path.join(source, "**", "*.csv"), recursive=True)))
        except Exception:
            mtime = 0
        key = (source, reader, mtime, cell_id)
        ds = an_dataset_cache.get(key)
        if ds is None:
            facts = load_cell_facts(cell_id) if cell_id else {}
            if reader:
                ds = load_cellpy(source, reader, cell=facts)
            else:
                ds = load_dataset(source, cell=facts)
            if cell_id:
                for k, v in facts.items():
                    ds.cell.setdefault(k, v)
                if ds.cell_folder is None:
                    ds.cell_folder = cell_dir(cell_id)
            an_dataset_cache[key] = ds
        return ds


    def an_run():
        global an_busy
        if an_busy:
            return
        key = _an_key()
        a = ANALYSIS_BY_KEY[key]
        params = _an_params()
        cid = _an_cell()
        readers = dict(an_extra_sources)
        sources = _an_ticked()
        script = None
        if "script" in a["needs"]:
            sc = an_param_widgets.get("__script__")
            path = sc.currentData() if sc is not None else None
            if not path:
                _lib_msg("Analysis", "Choose a script.", "info")
                return
            try:
                script = read_script(path)[0]
            except Exception as exc:
                _lib_msg("Analysis", "Could not read the script: %s" % exc, "err")
                return
            if not cid:
                _lib_msg("Analysis", "Choose the cell whose model to use.", "info")
                return
        elif not sources:
            _lib_msg("Analysis", "Tick the data to analyse first.", "info")
            return
        if "cellpy" in a["needs"] and ica is None:
            _lib_msg("Analysis", "This analysis needs cellpy 2.1 or newer "
                     "(pip install cellpy).", "warn")
            return
        an_busy = True
        an_run_btn.setEnabled(False)
        an_status.setText("Running %s on %d data set(s)..." % (a["label"], len(sources)))
        set_role(an_status, "muted")

        def work():
            dsets = [_an_load(s_, readers.get(s_, ""), cid) for s_ in sources]
            if "script" in a["needs"] and not dsets:
                ds = Dataset(cid or "cell", pandas.DataFrame(), cell=load_cell_facts(cid))
                ds.cell_folder = cell_dir(cid)
                dsets = [ds]
            res = run_analysis(key, dsets, params, script=script)
            if script is not None:
                res["sources"] = [script.get("name", "script")]
            out = result_folder_for(dsets) if sources else os.path.join(
                cell_dir(cid), ANALYSIS_DIRNAME)
            save_result(res, out)
            res["_models_kept"] = keep_models(res, dsets)
            return res

        run_job(work, _an_done)


    def _an_done(res, err):
        global an_busy
        an_busy = False
        an_run_btn.setEnabled(True)
        if err:
            an_status.setText("Not done: %s" % err)
            set_role(an_status, "fault")
            log_message("Analysis: %s" % err)
            return
        an_status.setText("Done. Saved in %s" % res.get("_saved_to", "?"))
        set_role(an_status, "ok")
        log_message("Analysis '%s': %s" % (res["title"], res["headline"][0] if res["headline"] else ""))
        for p_ in res.get("_models_kept", []):
            log_message("Model kept with the cell: %s" % p_)
        _an_add_result(res)
        if res.get("_models_kept"):
            _an_build_form()            # new models appear in the model lists


    def _an_add_result(res):
        an_results.append(res)
        an_result_combo.blockSignals(True)
        an_result_combo.addItem("%s  %s" % (res.get("created", "")[-8:], res["title"]))
        an_result_combo.setCurrentIndex(an_result_combo.count() - 1)
        an_result_combo.blockSignals(False)
        an_view.show_result(res)


    def _an_pick_result():
        k = an_result_combo.currentIndex()
        if 0 <= k < len(an_results):
            an_view.show_result(an_results[k])


    def _an_open_saved():
        parent = mainwidget if "mainwidget" in globals() else None
        start = ""
        srcs = _an_ticked()
        if srcs and os.path.isdir(srcs[0]):
            start = os.path.join(srcs[0], ANALYSIS_DIRNAME)
        d = QtWidgets.QFileDialog.getExistingDirectory(parent, "Open a saved result folder",
                                                       start or data_root or "")
        if not d:
            return
        try:
            _an_add_result(load_result(d))
        except Exception as exc:
            _lib_msg("Open result", str(exc), "warn")


    def _an_copy_table():
        _n, df = an_view.current_table()
        if df is None:
            return
        QtWidgets.QApplication.clipboard().setText(df.to_csv(sep="\t", index=False))
        an_status.setText("Table copied (%d rows)." % len(df))


    def _an_save_table():
        name, df = an_view.current_table()
        if df is None:
            return
        parent = mainwidget if "mainwidget" in globals() else None
        f, flt = QtWidgets.QFileDialog.getSaveFileName(
            parent, "Save table", "%s.csv" % _sanitize_name(name),
            "CSV (*.csv);;Excel (*.xlsx)")
        if not f:
            return
        try:
            if f.lower().endswith(".xlsx"):
                df.to_excel(f, index=False)
            else:
                df.to_csv(f, index=False)
            an_status.setText("Saved %s" % f)
        except Exception as exc:
            _lib_msg("Save table", str(exc), "err")


    def _an_save_figure():
        spec = an_view.current_plot()
        if spec is None:
            return
        parent = mainwidget if "mainwidget" in globals() else None
        f, _flt = QtWidgets.QFileDialog.getSaveFileName(
            parent, "Save figure", "%s.png" % _sanitize_name(spec["title"]),
            "PNG (*.png);;SVG (*.svg);;PDF (*.pdf)")
        if not f:
            return
        try:
            figure_from_spec(spec).savefig(f, dpi=300)
            an_status.setText("Saved %s" % f)
        except Exception as exc:
            _lib_msg("Save figure", "Could not draw the figure (matplotlib): %s" % exc, "err")


    def _an_open_folder():
        res = an_view.res
        d = (res or {}).get("_saved_to")
        if d and os.path.isdir(d):
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(d))


    def _an_window():
        if an_view.res is None:
            return
        w = ResultWindow(an_view.res, mainwidget if "mainwidget" in globals() else None)
        _an_windows.append(w)
        w.show()


    an_cell_combo.currentIndexChanged.connect(lambda *_: (an_refresh_data(), _an_build_form()))
    an_combo.currentIndexChanged.connect(lambda *_: _an_build_form())
    an_add_files_btn.clicked.connect(lambda *_: _an_add_files())
    an_add_folder_btn.clicked.connect(lambda *_: _an_add_folder())
    an_remove_btn.clicked.connect(lambda *_: _an_remove())
    an_run_btn.clicked.connect(lambda *_: an_run())
    an_defaults_btn.clicked.connect(lambda *_: _an_defaults())
    an_result_combo.currentIndexChanged.connect(lambda *_: _an_pick_result())
    an_open_result_btn.clicked.connect(lambda *_: _an_open_saved())
    an_copy_btn.clicked.connect(lambda *_: _an_copy_table())
    an_save_table_btn.clicked.connect(lambda *_: _an_save_table())
    an_save_fig_btn.clicked.connect(lambda *_: _an_save_figure())
    an_folder_btn.clicked.connect(lambda *_: _an_open_folder())
    an_window_btn.clicked.connect(lambda *_: _an_window())
    an_refresh_cells()
    _an_build_form()


    # =============================================================================
    # WORKSPACE  -  Classic, Rail and Two-modes layouts, chosen by the user
    # -----------------------------------------------------------------------------
    # Every part of the window is built once (the readouts, the run controls, the
    # graph, the Device / Library / Experimentation pages, the live status box and
    # the message log). A layout only decides where those same widgets sit, so
    # switching layouts never rebuilds or resets anything - a running test is not
    # touched. Nothing here changes on its own: layouts, the graph, the log and
    # the monitor view change only from the Workspace menu or their buttons.
    #
    # Classic (default) is the original arrangement with the graph collapsed.
    # The choice is saved in the per-user settings file (settings_path()).
    # =============================================================================

    WORKSPACE_DEFAULT = {"layout": "classic", "graph": False, "log": True,
                         "text_pct": 100, "two_view": "setup", "sizes": {}}
    WORKSPACE_LAYOUTS = (("classic", "Classic"), ("rail", "Rail"),
                         ("two", "Two modes (setup / monitor)"))
    WORKSPACE_TEXT_SIZES = (90, 100, 115, 130)

    statustext = QtWidgets.QPlainTextEdit()
    statustext.setObjectName("log")
    statustext.setReadOnly(True)
    statustext.setMinimumHeight(40)

    ws = dict(WORKSPACE_DEFAULT)
    ws.update({k: v for k, v in (settings_get("workspace", {}) or {}).items()
               if k in WORKSPACE_DEFAULT})
    if ws.get("layout") not in [k for k, _n in WORKSPACE_LAYOUTS]:
        ws["layout"] = "classic"
    ws["sizes"] = dict(ws.get("sizes") or {})
    _ws_current = None                    # layout currently on screen

    # Where the run controls and the live box live in the Experimentation column,
    # so Classic and Rail can put them back exactly there.
    _EXP_HOME = [(w, experiment_vbox.indexOf(w)) for w in (custom_live_box, runctl_widget)]
    _EXP_HOME.sort(key=lambda p: p[1])

    # The Device (Hardware) page scrolls instead of being squeezed when the window
    # is short - squeezed group boxes draw over each other and over the tab bar.
    tab_frame.removeTab(tab_frame.indexOf(tabs[0]))
    device_page = QtWidgets.QScrollArea()
    device_page.setWidgetResizable(True)
    device_page.setFrameShape(QtWidgets.QFrame.NoFrame)
    device_page.setWidget(tabs[0])

    # Shown in the monitor view while the graph is hidden.
    monitor_hint = QtWidgets.QLabel("The graph is hidden. Workspace > Show graph (Ctrl+G) "
                                    "shows it here.")
    monitor_hint.setAlignment(QtCore.Qt.AlignCenter)
    monitor_hint.setWordWrap(True)
    set_role(monitor_hint, "muted")

    # ---- containers (persistent) --------------------------------------------------
    ws_root = QtWidgets.QStackedWidget()

    # Classic: readouts + graph on the left, the three tabs on the right, log below.
    classic_root = QtWidgets.QWidget()
    _cl = QtWidgets.QVBoxLayout(classic_root)
    _cl.setContentsMargins(0, 0, 0, 0)
    classic_vsplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
    classic_vsplit.setChildrenCollapsible(False)
    classic_hsplit = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
    classic_hsplit.setChildrenCollapsible(False)
    classic_left = QtWidgets.QWidget()
    classic_left_l = QtWidgets.QVBoxLayout(classic_left)
    classic_left_l.setContentsMargins(0, 0, 0, 0)
    classic_left_l.setSpacing(0)
    classic_filler = QtWidgets.QWidget()      # takes the graph's space when it is hidden
    classic_hsplit.addWidget(classic_left)
    classic_hsplit.addWidget(tab_frame)
    classic_hsplit.setStretchFactor(0, 1)
    classic_hsplit.setStretchFactor(1, 0)
    classic_vsplit.addWidget(classic_hsplit)
    _cl.addWidget(classic_vsplit)
    ws_root.addWidget(classic_root)

    # Status strip shared by Rail (bottom) and Two modes (top).
    strip_widget = QtWidgets.QWidget()
    strip_widget.setObjectName("strip")
    strip_widget.setAttribute(QtCore.Qt.WA_StyledBackground, True)   # let the QSS paint it
    strip_l = QtWidgets.QHBoxLayout(strip_widget)
    strip_l.setContentsMargins(6, 2, 6, 2)
    strip_l.setSpacing(8)
    two_view_button = QtWidgets.QPushButton("Monitor view")
    two_view_button.setToolTip("Switch between the setup and monitor views (Ctrl+M).")

    # Rail: a list of stages on the left, the chosen page beside it.
    rail_root = QtWidgets.QWidget()
    _rl = QtWidgets.QVBoxLayout(rail_root)
    _rl.setContentsMargins(0, 0, 0, 0)
    _rl.setSpacing(0)
    rail_vsplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
    rail_vsplit.setChildrenCollapsible(False)
    rail_main = QtWidgets.QWidget()
    _rm = QtWidgets.QVBoxLayout(rail_main)
    _rm.setContentsMargins(0, 0, 0, 0)
    _rm.setSpacing(0)
    _rbody = QtWidgets.QHBoxLayout()
    _rbody.setContentsMargins(0, 0, 0, 0)
    _rbody.setSpacing(0)
    rail_list = QtWidgets.QListWidget()
    rail_list.setObjectName("rail")
    rail_list.setFixedWidth(118)
    for _n in ("Cells", "Scripts", "Run", "Analysis", "Device"):
        rail_list.addItem(_n)
    rail_stack = QtWidgets.QStackedWidget()


    def _holder():
        w = QtWidgets.QWidget()
        l = QtWidgets.QVBoxLayout(w)
        l.setContentsMargins(0, 0, 0, 0)
        return w, l


    rail_cells_holder, rail_cells_l = _holder()
    rail_scripts_holder, rail_scripts_l = _holder()
    rail_run_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
    rail_run_split.setChildrenCollapsible(False)
    rail_graph_holder, rail_graph_l = _holder()
    rail_run_split.addWidget(rail_graph_holder)
    rail_device_holder, rail_device_l = _holder()
    rail_analysis_holder, rail_analysis_l = _holder()
    for _w in (rail_cells_holder, rail_scripts_holder, rail_run_split, rail_analysis_holder,
               rail_device_holder):
        rail_stack.addWidget(_w)
    _rbody.addWidget(rail_list)
    _rbody.addWidget(rail_stack, 1)
    _rm.addLayout(_rbody, 1)
    rail_strip_slot, rail_strip_l = _holder()
    _rm.addWidget(rail_strip_slot)
    rail_vsplit.addWidget(rail_main)
    _rl.addWidget(rail_vsplit)
    ws_root.addWidget(rail_root)
    rail_list.currentRowChanged.connect(lambda r: rail_stack.setCurrentIndex(max(0, r)))

    # Two modes: strip on top; a setup view and a monitor view below it.
    two_root = QtWidgets.QWidget()
    _tl = QtWidgets.QVBoxLayout(two_root)
    _tl.setContentsMargins(0, 0, 0, 0)
    _tl.setSpacing(0)
    two_strip_slot, two_strip_l = _holder()
    _tl.addWidget(two_strip_slot)
    two_vsplit = QtWidgets.QSplitter(QtCore.Qt.Vertical)
    two_vsplit.setChildrenCollapsible(False)
    two_stack = QtWidgets.QStackedWidget()
    two_setup_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
    two_setup_split.setChildrenCollapsible(False)
    two_setup_tabs = QtWidgets.QTabWidget()
    two_setup_split.addWidget(two_setup_tabs)
    two_monitor_split = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
    two_monitor_split.setChildrenCollapsible(False)
    monitor_graph_holder, monitor_graph_l = _holder()
    two_monitor_split.addWidget(monitor_graph_holder)
    two_stack.addWidget(two_setup_split)
    two_stack.addWidget(two_monitor_split)
    two_vsplit.addWidget(two_stack)
    _tl.addWidget(two_vsplit)
    ws_root.addWidget(two_root)

    mainwidget = QtWidgets.QWidget()
    _mw = QtWidgets.QVBoxLayout(mainwidget)
    _mw.setContentsMargins(0, 0, 0, 0)
    _mw.addWidget(ws_root)
    win.setCentralWidget(mainwidget)

    _SPLITTERS = {"classic_h": classic_hsplit, "classic_v": classic_vsplit,
                  "rail_v": rail_vsplit, "rail_run": rail_run_split,
                  "two_v": two_vsplit, "two_setup": two_setup_split,
                  "two_mon": two_monitor_split}
    _SPLIT_DEFAULT = {"classic_h": [900, 340], "classic_v": [600, 90],
                      "rail_v": [600, 90], "rail_run": [420, 600],
                      "two_v": [600, 90], "two_setup": [500, 520],
                      "two_mon": [800, 320]}


    # ---- helpers ------------------------------------------------------------------

    def _detach(w):
        """Take a widget out of whatever holds it (layout, splitter, tab, stack)."""
        w.setParent(None)


    def _tabs_clear(tw):
        while tw.count():
            tw.removeTab(0)


    def _readouts_arrange(compact):
        """Two rows (Classic) or one row (strip). Same five boxes either way."""
        for b in READOUT_BOXES:
            readouts_grid.removeWidget(b)
        pv, pi_, cs, cm, cr = READOUT_BOXES
        if compact:
            for col, b in enumerate(READOUT_BOXES):
                readouts_grid.addWidget(b, 0, col)
        else:
            readouts_grid.addWidget(pv, 0, 0, 1, 3)
            readouts_grid.addWidget(pi_, 0, 3, 1, 3)
            readouts_grid.addWidget(cs, 1, 0, 1, 2)
            readouts_grid.addWidget(cm, 1, 2, 1, 2)
            readouts_grid.addWidget(cr, 1, 4, 1, 2)
        _readouts_fonts(compact)


    def _readouts_fonts(compact):
        scale = ws.get("text_pct", 100) / 100.0
        big = int(round((18 if compact else 32) * scale))
        small = int(round((11 if compact else 14) * scale))
        potential_monitor.setFont(QtGui.QFont("monospace", big))
        current_monitor.setFont(QtGui.QFont("monospace", big))
        for lab in (cell_status_monitor, control_mode_monitor, current_range_monitor):
            lab.setFont(custom_size_font(small))


    def _ws_save_sizes():
        for key, sp in _SPLITTERS.items():
            try:
                sz = [int(x) for x in sp.sizes()]
                if len(sz) >= 2 and sum(sz) > 0:
                    ws["sizes"][key] = sz
            except Exception:
                pass


    def _ws_restore_sizes(keys):
        for key in keys:
            sp = _SPLITTERS[key]
            want = ws["sizes"].get(key) or _SPLIT_DEFAULT[key]
            if sp.count() == len(want):
                sp.setSizes(list(want))


    def workspace_save():
        _ws_save_sizes()
        settings_set("workspace", ws)


    def _classic_fit_graph(resize=True):
        """Hide/show the graph in the active layout; in Classic also size the left
    column to match (only when the user toggles the graph, or no sizes were
    saved yet). Widgets that are not part of the active layout are never
    shown - a shown widget without a parent becomes a stray window."""
        plot_stack.setVisible(graph_shown)
        classic_filler.setVisible(_ws_current == "classic" and not graph_shown)
        rail_graph_holder.setVisible(graph_shown)
        monitor_hint.setVisible(_ws_current == "two" and not graph_shown)
        if _ws_current != "classic" or not resize:
            return
        total = sum(classic_hsplit.sizes()) or 1240
        if graph_shown:
            classic_hsplit.setSizes([int(total * 0.72), total - int(total * 0.72)])
        else:
            left = max(readouts_widget.sizeHint().width(), 360)
            classic_hsplit.setSizes([left, max(total - left, 340)])


    def workspace_apply(name):
        """Arrange the shared widgets for layout `name`."""
        global _ws_current
        if _ws_current is not None:
            _ws_save_sizes()

        # 1. take every shared widget out of wherever it is
        _tabs_clear(tab_frame)
        _tabs_clear(two_setup_tabs)
        for w in (readouts_widget, runctl_widget, plot_stack, custom_live_box,
                  statustext, strip_widget, device_page, library_tab, experiment_tab,
                  analysis_tab, classic_filler, two_view_button, monitor_hint):
            _detach(w)
        # the Analysis page is narrow in a tab column, wide in the rail
        an_split.setOrientation(QtCore.Qt.Horizontal if name == "rail" else QtCore.Qt.Vertical)
        # Cells / Scripts pages normally sit inside library_widget
        if library_widget.indexOf(_cells_page) < 0:
            _detach(_cells_page)
            library_widget.insertTab(0, _cells_page, "Cells")
        if library_widget.indexOf(_scripts_page) < 0:
            _detach(_scripts_page)
            library_widget.insertTab(1, _scripts_page, "Scripts")

        def _home_exp(widgets):
            for w, idx in _EXP_HOME:              # ascending index keeps positions
                if w in widgets:
                    experiment_vbox.insertWidget(idx, w)
                    w.show()

        # 2. place them
        if name == "classic":
            _readouts_arrange(compact=False)
            classic_left_l.addWidget(readouts_widget)
            classic_left_l.addWidget(plot_stack, 1)
            classic_left_l.addWidget(classic_filler, 1)
            tab_frame.addTab(device_page, "Hardware")
            tab_frame.addTab(library_tab, "Library")
            tab_frame.addTab(experiment_tab, "Experimentation")
            tab_frame.addTab(analysis_tab, "Analysis")
            _home_exp((custom_live_box, runctl_widget))
            classic_vsplit.addWidget(statustext)
            placed = [readouts_widget, plot_stack, classic_filler, device_page,
                      library_tab, experiment_tab, analysis_tab, custom_live_box,
                      runctl_widget, _cells_page, _scripts_page, statustext]
            ws_root.setCurrentWidget(classic_root)
            _ws_current = name
            _ws_restore_sizes(["classic_h", "classic_v"])
        elif name == "rail":
            _readouts_arrange(compact=True)
            _detach(_cells_page)
            _detach(_scripts_page)
            rail_cells_l.addWidget(_cells_page)
            rail_scripts_l.addWidget(_scripts_page)
            rail_run_split.insertWidget(0, experiment_tab)
            rail_graph_l.addWidget(plot_stack)
            rail_device_l.addWidget(device_page)
            rail_analysis_l.addWidget(analysis_tab)
            _home_exp((custom_live_box,))
            strip_l.addWidget(readouts_widget, 1)
            strip_l.addWidget(runctl_widget)
            rail_strip_l.addWidget(strip_widget)
            rail_vsplit.addWidget(statustext)
            placed = [_cells_page, _scripts_page, experiment_tab, plot_stack, device_page,
                      analysis_tab, custom_live_box, readouts_widget, runctl_widget,
                      strip_widget, statustext]
            if rail_list.currentRow() < 0:
                rail_list.setCurrentRow(0)
            ws_root.setCurrentWidget(rail_root)
            _ws_current = name
            _ws_restore_sizes(["rail_v", "rail_run"])
        else:                                            # two modes
            _readouts_arrange(compact=True)
            two_setup_tabs.addTab(device_page, "Device")
            two_setup_tabs.addTab(library_tab, "Library")
            two_setup_tabs.addTab(analysis_tab, "Analysis")
            two_setup_split.addWidget(experiment_tab)
            monitor_graph_l.addWidget(plot_stack, 1)
            monitor_graph_l.addWidget(monitor_hint, 1)
            two_monitor_split.addWidget(custom_live_box)
            strip_l.addWidget(readouts_widget, 1)
            strip_l.addWidget(runctl_widget)
            strip_l.addWidget(two_view_button)
            two_strip_l.addWidget(strip_widget)
            two_vsplit.addWidget(statustext)
            placed = [device_page, library_tab, experiment_tab, analysis_tab, plot_stack,
                      monitor_hint, custom_live_box, readouts_widget, runctl_widget,
                      strip_widget, two_view_button, _cells_page, _scripts_page, statustext]
            two_stack.setCurrentIndex(1 if ws.get("two_view") == "monitor" else 0)
            ws_root.setCurrentWidget(two_root)
            _ws_current = name
            _ws_restore_sizes(["two_v", "two_setup", "two_mon"])

        # 3. visibility: setParent(None) hid everything; show only what this
        # layout placed (graph, filler and hint are decided by _classic_fit_graph)
        for w in placed:
            if w not in (plot_stack, classic_filler, monitor_hint, statustext):
                w.show()
        statustext.setVisible(bool(ws.get("log", True)))
        _classic_fit_graph(resize=not ws["sizes"].get("classic_h"))
        _custom_update_plot()
        ws["layout"] = name
        _ws_sync_menu()


    def workspace_set_layout(name):
        workspace_apply(name)
        workspace_save()
        log_message("Workspace: %s layout." % dict(WORKSPACE_LAYOUTS)[name])


    def workspace_set_graph(on):
        global graph_shown
        graph_shown = bool(on)
        ws["graph"] = graph_shown
        _classic_fit_graph()
        if graph_shown:
            _custom_update_plot()             # draw the history collected while hidden
        _ws_sync_menu()
        workspace_save()


    def workspace_set_log(on):
        ws["log"] = bool(on)
        statustext.setVisible(ws["log"])
        _ws_sync_menu()
        workspace_save()


    def workspace_set_text(pct):
        ws["text_pct"] = int(pct)
        try:
            f = QtGui.QFont(_ws_base_font)
            f.setPointSizeF(_ws_base_pt * pct / 100.0)
            app.setFont(f)
        except Exception:
            pass
        _readouts_fonts(compact=(_ws_current != "classic"))
        _ws_sync_menu()
        workspace_save()


    def workspace_toggle_view():
        """Two modes only: setup <-> monitor. Only ever done by the user."""
        if _ws_current != "two":
            return
        ws["two_view"] = "setup" if ws.get("two_view") == "monitor" else "monitor"
        two_stack.setCurrentIndex(1 if ws["two_view"] == "monitor" else 0)
        _ws_sync_menu()
        workspace_save()


    def workspace_reset():
        global graph_shown
        if not _lib_ask("Reset workspace", "Go back to the default workspace (Classic "
                        "layout, graph hidden, message log shown, normal text size)?"):
            return
        ws.clear()
        ws.update(dict(WORKSPACE_DEFAULT))
        ws["sizes"] = {}
        graph_shown = False
        workspace_set_text(100)
        workspace_apply("classic")
        workspace_save()
        log_message("Workspace reset to default.")


    def workspace_show(page):
        """Bring a page forward in whatever layout is active: 'cells', 'scripts',
    'run', 'analysis' or 'device'. Used by buttons that open a script, etc."""
        if _ws_current == "rail":
            rail_list.setCurrentRow({"cells": 0, "scripts": 1, "run": 2, "analysis": 3,
                                     "device": 4}[page])
            return
        if page in ("cells", "scripts"):
            library_widget.setCurrentIndex(0 if page == "cells" else 1)
            target = library_tab
        elif page == "device":
            target = device_page
        elif page == "analysis":
            target = analysis_tab
        else:
            target = experiment_tab
        if _ws_current == "two":
            if ws.get("two_view") == "monitor":
                workspace_toggle_view()
            if target is not experiment_tab:
                two_setup_tabs.setCurrentWidget(target)
        else:
            tab_frame.setCurrentWidget(target)


    # ---- header menu -------------------------------------------------------------
    _menubar = win.menuBar()
    menu_workspace = _menubar.addMenu("Workspace")
    _menu_layout = menu_workspace.addMenu("Layout")
    _layout_group = QtWidgets.QActionGroup(win)
    act_layout = {}
    for _key, _label in WORKSPACE_LAYOUTS:
        _a = _menu_layout.addAction(_label)
        _a.setCheckable(True)
        _layout_group.addAction(_a)
        _a.triggered.connect(lambda _c=False, k=_key: workspace_set_layout(k))
        act_layout[_key] = _a
    act_ws_graph = menu_workspace.addAction("Show graph")
    act_ws_graph.setCheckable(True)
    act_ws_graph.setShortcut("Ctrl+G")
    act_ws_graph.triggered.connect(lambda _c=False: workspace_set_graph(act_ws_graph.isChecked()))
    act_ws_log = menu_workspace.addAction("Show message log")
    act_ws_log.setCheckable(True)
    act_ws_log.triggered.connect(lambda _c=False: workspace_set_log(act_ws_log.isChecked()))
    act_ws_view = menu_workspace.addAction("Switch setup / monitor view")
    act_ws_view.setShortcut("Ctrl+M")
    act_ws_view.triggered.connect(lambda _c=False: workspace_toggle_view())
    _menu_text = menu_workspace.addMenu("Text size")
    _text_group = QtWidgets.QActionGroup(win)
    act_text = {}
    for _pct in WORKSPACE_TEXT_SIZES:
        _a = _menu_text.addAction("%d%%" % _pct)
        _a.setCheckable(True)
        _text_group.addAction(_a)
        _a.triggered.connect(lambda _c=False, p=_pct: workspace_set_text(p))
        act_text[_pct] = _a
    menu_workspace.addSeparator()
    act_ws_reset = menu_workspace.addAction("Reset workspace to default")
    act_ws_reset.triggered.connect(lambda _c=False: workspace_reset())

    two_view_button.clicked.connect(lambda *_: workspace_toggle_view())


    def _ws_sync_menu():
        """Menu check marks follow the workspace (never the other way round)."""
        try:
            for k, a in act_layout.items():
                a.setChecked(k == ws.get("layout"))
            act_ws_graph.setChecked(graph_shown)
            act_ws_log.setChecked(bool(ws.get("log", True)))
            act_ws_view.setEnabled(_ws_current == "two")
            for p, a in act_text.items():
                a.setChecked(p == ws.get("text_pct", 100))
            two_view_button.setText("Setup view" if ws.get("two_view") == "monitor"
                                    else "Monitor view")
        except NameError:
            pass


    # ---- first arrangement ----------------------------------------------------------
    try:
        _ws_base_font = app.font()
        _ws_base_pt = _ws_base_font.pointSizeF()
        if not _ws_base_pt or _ws_base_pt <= 0:
            _ws_base_pt = 9.0
    except Exception:
        _ws_base_font, _ws_base_pt = None, 9.0
    graph_shown = bool(ws.get("graph", False))
    if ws.get("text_pct", 100) != 100:
        workspace_set_text(ws["text_pct"])
    workspace_apply(ws["layout"])
    try:
        app.aboutToQuit.connect(workspace_save)
        app.aboutToQuit.connect(units_shutdown)
    except Exception:
        pass
    import atexit
    atexit.register(units_shutdown)        # also if the window is not closed normally

    # An interrupted run is reported, never resumed on its own.
    _int_dir, _int_meta = run_find_interrupted()
    if _int_dir:
        _ck = _int_meta.get("checkpoint") or {}
        _int_msg = ("Interrupted run found: %s (cycle %s, step %s, last checkpoint %s). "
                    "Connect, then use Run > Resume interrupted run, or close it from "
                    "the same menu." % (os.path.basename(_int_dir),
                                        (_ck.get("cycle", 0) or 0) + 1,
                                        (_ck.get("step", 0) or 0) + 1, _ck.get("t", "?")))
        custom_run_info_label.setText(_int_msg)
        log_message(_int_msg)
    runctl_refresh()

    def periodic_update(): # A state machine is used to determine which functions need to be called, depending on the current state of the program
        try:
            units_tick()                      # status for other windows, their requests
        except Exception as _ut_exc:
            _logger.debug("units_tick: %s", _ut_exc)
        seq_tick()                            # a sequence's next script, when it is time
        if state == States.Idle_Init:
            idle_init()
        elif state == States.Idle:
            read_potential_current()
            update_live_graph()
            emergency_shutdown()
        elif state == States.Measuring_Custom:
            custom_update()
            update_live_graph()
            emergency_shutdown()    
        elif state == States.Paused_Custom:
            read_potential_current()          # cell off; keep the readouts live
            if not safety_tick():
                emergency_shutdown()

    timer = QtCore.QTimer()
    timer.timeout.connect(periodic_update)
    timer.start(int(1e3*adcread_interval)) # Calls periodic_update() every adcread_interval (as defined in the beginning of this program)
    log_message("Program started. Press \"Connect\" on the Hardware (Device) page to connect to the MYSTAT.")

    win.show() # Show the main window
    sys.exit(app.exec_()) # Keep the program running by periodically calling the periodic_update() until the GUI window is closed
