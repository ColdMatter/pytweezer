"""Shared dark theme for the pytweezer GUIs.

Applied once, app-wide, via ``QApplication.setStyleSheet`` (see ``bin/gui.py``'s
``_run()``) or via :func:`apply_theme`, which additionally sets the pyqtgraph
defaults that plotting windows need. Individual widgets opt into specific rules
with ``setObjectName`` or the ``role``/``state`` dynamic properties referenced
below, rather than each carrying its own inline ``setStyleSheet`` call.

Applets run as their own processes with their own ``QApplication``, so they do
not inherit the main window's stylesheet — :func:`pytweezer.GUI.applet.run_applet`
calls :func:`apply_theme` to give every applet the same appearance.

Status indicators (:data:`STATE_STYLE`) are deliberately colour *and* text: a
dot for an at-a-glance read plus an always-visible label, so state is never
conveyed by colour alone.
"""

# Traffic-light colour + label for every status a process/server/device can be
# in. Two mechanisms feed this table with different keys but the *same* user
# vocabulary, so a process reads identically no matter how its state was
# learned: a *reachability probe* yields ``up``/``down`` and a *managed
# subprocess* yields ``running``/``stopped``/``crashed`` — but ``up`` and
# ``running`` both display "Running", and ``down`` and ``stopped`` both display
# "Stopped". ``crashed`` (a subprocess that died unexpectedly, which only
# self-polling can distinguish) stays red as a genuine alert.
#
# Two states are specific to composite devices, whose sub-devices are served
# individually from one process: ``failed`` is a sub-device its running rig could
# not open, and ``degraded`` is a rig that is running but whose coordinator stood
# down because of one — so both mean "the process is alive, this part of it is not".
STATE_STYLE = {
    "running": ("#2ecc71", "Running"),
    "up": ("#2ecc71", "Running"),
    "starting": ("#f5a623", "Starting"),
    "stopping": ("#f5a623", "Stopping"),
    "degraded": ("#f5a623", "Degraded"),
    "stopped": ("#6b6c76", "Stopped"),
    "down": ("#6b6c76", "Stopped"),
    "crashed": ("#e74c3c", "Crashed"),
    "failed": ("#e74c3c", "Failed"),
    "disabled": ("#6b6c76", "Disabled"),
    "unknown": ("#6b6c76", "Unknown"),
    # A pure subscriber binds no port, so a client has nothing to probe.
    "unprobeable": ("#6b6c76", "n/a"),
}


def resolve_state(status):
    """Normalize a bool/None/str status value to a :data:`STATE_STYLE` key."""
    if isinstance(status, str) and status in STATE_STYLE:
        return status
    if status is True:
        return "up"
    if status is False:
        return "down"
    return "unknown"


def state_style(status):
    """Return ``(color, label)`` for any status representation."""
    return STATE_STYLE[resolve_state(status)]


# Base UI font. Kept in sync with the ``QWidget`` rule in DARK_STYLESHEET;
# exposed as data so widgets that need accurate text measurements (e.g. row
# heights) can build a matching QFont — QSS font settings aren't reflected in
# a widget's QFontMetrics.
UI_FONT_FAMILY = "Segoe UI"
UI_FONT_POINT_SIZE = 10


# pyqtgraph draws through QGraphicsView, so QSS does not reach its canvas or
# axes — these are handed to pg.setConfigOptions instead. The background matches
# the QWidget rule above so a plot sits flush in its window; the foreground is
# the muted grey used for axes, ticks and labels, which keeps chrome behind the
# data without dropping below readable contrast.
PLOT_BACKGROUND = "#1b1c22"
PLOT_FOREGROUND = "#9a9aa5"
# Tick numbers and axis titles are read from across the lab, so they are
# brighter and larger than the axis lines they label.
PLOT_TEXT = "#d0d1da"
PLOT_TICK_POINT_SIZE = 13
PLOT_LABEL_POINT_SIZE = 14
PLOT_LINE_WIDTH = 2
PLOT_SYMBOL_SIZE = 10
# Solid line drawn between plots stacked in one window.
PLOT_SEPARATOR = "#6a6b78"

# Default curve colours, cycled by index so a plot with several streams gives
# each one a distinguishable colour without the user configuring anything.
# Deliberately distinct from the STATE_STYLE traffic lights: a red trace should
# not read as "crashed". Ordered so the first few stay separable for viewers
# with red-green colour blindness, and all are light enough to carry a 1px line
# against PLOT_BACKGROUND.
CURVE_COLORS = (
    "#5b8def",  # accent blue
    "#f0a35e",  # amber
    "#4fd1a5",  # teal
    "#d98ae0",  # orchid
    "#e8dc6d",  # sand
    "#6fd3ef",  # sky
    "#ef7a85",  # salmon
    "#a8b0c0",  # slate
)


def curve_color(index):
    """Return the ``index``-th default curve colour as a ``QRgb`` int.

    An int rather than a string because per-stream colour overrides are stored
    in Properties as ints (JSON has no colour type) and ``QColor`` accepts
    either. Cycles, so any number of streams is safe to index.
    """
    hexcode = CURVE_COLORS[index % len(CURVE_COLORS)]
    return 0xFF000000 | int(hexcode.lstrip("#"), 16)


def style_plot(plot, axes=("left", "bottom")):
    """Give a pyqtgraph ``PlotWidget`` or ``PlotItem`` readable axes.

    Call it before ``setLabel``: the label style set here persists through
    later ``setLabel`` calls that pass no style of their own.
    """
    from PyQt6.QtGui import QFont

    tick_font = QFont(UI_FONT_FAMILY, PLOT_TICK_POINT_SIZE)
    for name in axes:
        axis = plot.getAxis(name)
        axis.setPen(PLOT_FOREGROUND)
        axis.setTextPen(PLOT_TEXT)
        axis.setTickFont(tick_font)
        axis.labelStyle = {
            "color": PLOT_TEXT,
            "font-size": f"{PLOT_LABEL_POINT_SIZE}pt",
        }
        axis._updateLabel()


def plot_title_style():
    """Keyword arguments for ``setTitle`` matching :func:`style_plot`'s labels."""
    return {"color": PLOT_TEXT, "size": f"{PLOT_LABEL_POINT_SIZE}pt"}


def apply_theme(app):
    """Apply the dark stylesheet and pyqtgraph defaults to a ``QApplication``.

    Use this rather than a bare ``setStyleSheet`` in any process that plots:
    pyqtgraph keeps its own global background/foreground config, and left at its
    defaults a plot renders black-on-white inside an otherwise dark window.
    """
    app.setStyleSheet(DARK_STYLESHEET)
    try:
        import pyqtgraph as pg
    except ImportError:
        # Not every themed process plots; a missing pyqtgraph is not an error.
        return
    pg.setConfigOptions(
        background=PLOT_BACKGROUND,
        foreground=PLOT_FOREGROUND,
        antialias=True,
    )


DARK_STYLESHEET = """
QWidget {
    background-color: #1b1c22;
    color: #e6e6e6;
    font-family: "Segoe UI", sans-serif;
    font-size: 10pt;
}

QMainWindow, QScrollArea {
    background-color: #1b1c22;
    border: none;
}

QToolTip {
    background-color: #2f3038;
    color: #e6e6e6;
    border: 1px solid #3d3e47;
    padding: 4px;
}

QTabWidget::pane {
    background-color: #1b1c22;
    border-top: 1px solid #33343d;
}

QTabBar {
    qproperty-drawBase: 0;
    background: transparent;
}

QTabBar::tab {
    background-color: #24252c;
    color: #9a9aa5;
    padding: 8px 18px;
    margin-right: 2px;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
}

QTabBar::tab:selected {
    background-color: #2f3038;
    color: #e6e6e6;
    border-bottom: 2px solid #5b8def;
}

QTabBar::tab:hover {
    color: #e6e6e6;
}

/* Panels live in dock widgets so they can be dragged out into their own
   windows; style their title bars and the drag separators to match. Do NOT
   override titlebar-normal-icon here — that icon *is* the float/undock button,
   and hiding it removes the one-click way to pop a tab out into its own
   window. */
QDockWidget {
    color: #c8c8d0;
    font-weight: 600;
}

QDockWidget::title {
    background: #24252c;
    padding: 6px 26px 6px 10px;
    border-bottom: 1px solid #33343d;
}

QDockWidget::float-button {
    subcontrol-position: right center;
    subcontrol-origin: margin;
    right: 4px;
    icon-size: 14px;
}

QDockWidget::float-button:hover {
    background: #383944;
    border-radius: 3px;
}

QMainWindow::separator {
    background: #33343d;
    width: 4px;
    height: 4px;
}

QMainWindow::separator:hover {
    background: #5b8def;
}

QLabel {
    background: transparent;
}

QLabel[role="rowName"] {
    font-weight: 600;
}

QLabel[role="heading"] {
    color: #9a9aa5;
    font-weight: 600;
    font-size: 9pt;
}

/* Experiment argument editor: an argument differing from its default, or
   being scanned, is flagged on its label. */
QLabel[role="argument"][state="modified"] {
    color: #f5a623;
}
QLabel[role="argument"][state="scanned"] {
    color: #5b8def;
}

QLabel#StatusLabel[state="crashed"],
QLabel#StatusLabel[state="error"],
QLabel[role="regionHint"][state="error"] {
    color: #e74c3c;
}

QLabel#SimulationBanner {
    color: #1b1c22;
    background: #f5a623;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 4px;
}

/* Regions (pytweezer.GUI.components.Region). Depth encodes role: a well
   (recessed) is where you read and pick, the sheet (raised, accent edge) is
   where you edit. */
QFrame#Region {
    border: 1px solid #2c2d35;
    border-radius: 8px;
}
QFrame#Region[kind="well"] {
    background-color: #141519;
}
QFrame#Region[kind="sheet"] {
    background-color: #262730;
    border-left: 3px solid #5b8def;
}
QWidget#ArgumentEditor,
QWidget#EditorBody,
QScrollArea#EditorScroll,
QScrollArea#EditorScroll > QWidget,
QGroupBox#EditorGroup,
QFrame#Region QStackedWidget,
QScrollArea#AnalysisScroll,
QScrollArea#AnalysisScroll > QWidget,
QScrollArea#AnalysisScroll > QWidget > QWidget,
QScrollArea#AnalysisRowsScroll,
QWidget#AnalysisRows,
QScrollArea#AppletRowsScroll,
QWidget#AnalysisHeader,
QWidget#AppletRows,
QFrame#Region QCheckBox {
    background: transparent;
}
QLabel[role="regionTitle"] {
    color: #e6e6e6;
    font-size: 11pt;
    font-weight: 600;
}
QLabel[role="regionHint"] {
    color: #8d8e99;
}
QLabel[role="experimentTitle"] {
    color: #e6e6e6;
    font-size: 14pt;
    font-weight: 600;
}
QGroupBox#EditorGroup {
    border: 1px solid #383944;
    border-radius: 6px;
    margin-top: 12px;
    padding: 12px 10px 8px 10px;
}
QGroupBox#EditorGroup::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #8d8e99;
    font-weight: 600;
}
QFrame#Region[kind="sheet"] QLineEdit,
QFrame#Region[kind="sheet"] QComboBox,
QFrame#Region[kind="sheet"] QSpinBox,
QFrame#Region[kind="sheet"] QDoubleSpinBox,
QFrame#Region[kind="sheet"] QDateTimeEdit {
    background-color: #30313b;
    border: 1px solid #44454f;
    border-radius: 4px;
    padding: 3px 6px;
}
QFrame#Region[kind="sheet"] QLineEdit:focus,
QFrame#Region[kind="sheet"] QComboBox:focus,
QFrame#Region[kind="sheet"] QSpinBox:focus,
QFrame#Region[kind="sheet"] QDoubleSpinBox:focus,
QFrame#Region[kind="sheet"] QDateTimeEdit:focus {
    border-color: #5b8def;
}
QFrame#Region[kind="well"] QTreeWidget,
QFrame#Region[kind="well"] QTableWidget {
    background-color: #141519;
    alternate-background-color: #17181d;
    border: none;
}
QFrame#Region[kind="well"] QHeaderView::section {
    background-color: #141519;
}
QTableWidget#QueueTable::item,
QTableWidget#FeedTable::item {
    padding: 0 12px 0 4px;
}
QTableWidget#QueueTable QHeaderView::section,
QTableWidget#FeedTable QHeaderView::section {
    padding: 4px 12px 4px 4px;
}
QTreeWidget#MeasurementTree::item {
    padding: 3px 6px 3px 0;
}
QTreeWidget#SavedParameterTree::item,
QTreeWidget#SavedParameterHistory::item {
    padding: 3px 14px 3px 0;
}
QTreeWidget#SavedParameterTree QHeaderView::section,
QTreeWidget#SavedParameterHistory QHeaderView::section {
    padding: 4px 14px 4px 4px;
}
QTreeWidget#OptimiserTable::item {
    padding: 3px 18px 3px 0;
}
QTreeWidget#OptimiserTable QHeaderView::section {
    padding: 4px 18px 4px 4px;
}
QWidget#OptimiserPlots,
QWidget#OptimiserProposals,
QWidget#OptimiserSettings,
QScrollArea#OptimiserSettingsScroll,
QScrollArea#OptimiserSettingsScroll > QWidget {
    background: transparent;
}
QFrame#Region[kind="well"] QPlainTextEdit {
    background: transparent;
    border: none;
    font-family: "Cascadia Mono", "DejaVu Sans Mono", monospace;
}
QFrame#Region[kind="well"] QLineEdit {
    background-color: #1d1e24;
}
QSplitter#ExperimentsSplitter::handle,
QSplitter#PanelSplitter::handle {
    background: transparent;
}
QSplitter#ExperimentsSplitter::handle:horizontal,
QSplitter#PanelSplitter::handle:horizontal {
    width: 8px;
}
QSplitter#ExperimentsSplitter::handle:vertical,
QSplitter#PanelSplitter::handle:vertical {
    height: 8px;
}
QSplitter#ExperimentsSplitter::handle:hover,
QSplitter#PanelSplitter::handle:hover {
    background: #33343d;
}
QToolButton#ScanToggle {
    background: transparent;
    color: #8d8e99;
    border: 1px solid #44454f;
    border-radius: 4px;
    padding: 3px 10px;
}
QToolButton#ScanToggle:hover {
    color: #e6e6e6;
    border-color: #5b8def;
}
QToolButton#ScanToggle:checked {
    background-color: #5b8def;
    color: #ffffff;
    border-color: #5b8def;
}

QToolButton#PipelineChip {
    background: transparent;
    color: #8d8e99;
    border: 1px solid #44454f;
    border-radius: 11px;
    padding: 2px 12px;
}
QToolButton#PipelineChip:hover {
    color: #e6e6e6;
    border-color: #5b8def;
}
QToolButton#PipelineChip:checked {
    background-color: #5b8def;
    color: #ffffff;
    border-color: #5b8def;
}

QLabel#StatusLabel {
    font-weight: 600;
}

QFrame#ProcessTile {
    background-color: #24252c;
    border: 1px solid #33343d;
    border-radius: 8px;
}

/* Left-edge accent mirrors the status colour. up/running are the same state
   (see STATE_STYLE), so they share a rule; likewise down/stopped. */
QFrame#ProcessTile[state="running"],
QFrame#ProcessTile[state="up"] {
    border-left: 4px solid #2ecc71;
}

QFrame#ProcessTile[state="starting"],
QFrame#ProcessTile[state="stopping"],
QFrame#ProcessTile[state="degraded"] {
    border-left: 4px solid #f5a623;
}

QFrame#ProcessTile[state="crashed"],
QFrame#ProcessTile[state="failed"] {
    border-left: 4px solid #e74c3c;
}

/* A composite's sub-device row, indented under the rig that serves it: recessed
   so the rig reads as the thing you start and its parts as what it contains. */
QFrame#ProcessTile[tier="child"] {
    background-color: #1f2027;
}

QFrame#ProcessTile[state="stopped"],
QFrame#ProcessTile[state="down"],
QFrame#ProcessTile[state="disabled"],
QFrame#ProcessTile[state="unknown"],
QFrame#ProcessTile[state="unprobeable"] {
    border-left: 4px solid #6b6c76;
}

/* Quiet icon actions in a row (components.icon_button); delete turns red. */
QToolButton#IconButton,
QToolButton#DeleteButton {
    background: transparent;
    border: 1px solid transparent;
    border-radius: 6px;
    padding: 3px;
}

QToolButton#DeleteButton:hover {
    background-color: #3a1f1d;
    border-color: #e74c3c;
}

QToolButton#IconButton:hover {
    background-color: #383944;
    border-color: #5b8def;
}

QToolButton#IconButton:disabled,
QToolButton#DeleteButton:disabled {
    background: transparent;
    border-color: transparent;
}

/* An input stream that has gone quiet while its analysis runs. */
QLabel#InputStreams[state="stale"] {
    color: #f5a623;
}

/* What a list says when it has nothing to show. */
QLabel[role="emptyState"] {
    color: #8d8e99;
    font-size: 10pt;
    padding: 24px;
}

QPushButton {
    background-color: #2f3038;
    color: #e6e6e6;
    border: 1px solid #3d3e47;
    border-radius: 6px;
    padding: 6px 12px;
}

QPushButton:hover {
    background-color: #383944;
    border-color: #5b8def;
}

QPushButton:pressed {
    background-color: #23242b;
}

QPushButton:disabled {
    color: #5c5d66;
    background-color: #1f2026;
    border-color: #2a2b32;
}

/* The one action a panel exists for (e.g. Submit). */
QPushButton#PrimaryButton {
    background-color: #5b8def;
    border-color: #5b8def;
    color: #ffffff;
    font-weight: 600;
    padding: 6px 22px;
}
QPushButton#PrimaryButton:hover {
    background-color: #7aa4f3;
    border-color: #7aa4f3;
}
QPushButton#PrimaryButton:disabled {
    background-color: #2a3550;
    border-color: #2a3550;
    color: #7f8aa3;
}

/* Actions that lose work (abort, delete). */
QPushButton#DangerButton {
    color: #e74c3c;
    border-color: #5a2f2c;
}
QPushButton#DangerButton:hover {
    background-color: #e74c3c;
    color: #3a1512;
    border-color: #e74c3c;
}
QPushButton#DangerButton:disabled {
    color: #5c5d66;
    background-color: #1f2026;
    border-color: #2a2b32;
}

/* Single Start/Stop toggle: green when it will start a stopped process,
   red when it will stop a running one. */
QPushButton#ToggleButton[kind="start"] {
    color: #2ecc71;
    border-color: #2f5140;
}

QPushButton#ToggleButton[kind="start"]:hover {
    background-color: #2ecc71;
    color: #12351f;
    border-color: #2ecc71;
}

QPushButton#ToggleButton[kind="stop"] {
    color: #e74c3c;
    border-color: #5a2f2c;
}

QPushButton#ToggleButton[kind="stop"]:hover {
    background-color: #e74c3c;
    color: #3a1512;
    border-color: #e74c3c;
}

QPushButton#ToggleButton:disabled {
    color: #5c5d66;
    background-color: #1f2026;
    border-color: #2a2b32;
}

/* A group of process rows' heading, e.g. a Devices-tab machine line: a rule
   under it rather than a tile, so it reads as the title of the rows below. */
QFrame#GroupHeader {
    border-bottom: 1px solid #44454f;
}

QTableWidget, QTreeWidget, QListWidget, QTableView, QTreeView, QListView {
    background-color: #24252c;
    alternate-background-color: #26272f;
    color: #e6e6e6;
    border: 1px solid #33343d;
    border-radius: 6px;
    gridline-color: #33343d;
}

QTreeView::item, QListView::item, QTableView::item {
    color: #e6e6e6;
}

QTreeView::item:selected, QListView::item:selected, QTableView::item:selected {
    background-color: #5b8def;
    color: #ffffff;
}

QHeaderView::section {
    background-color: #24252c;
    color: #9a9aa5;
    border: none;
    border-bottom: 1px solid #33343d;
    padding: 4px;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #24252c;
    border: 1px solid #3d3e47;
    border-radius: 4px;
    padding: 3px 6px;
    selection-background-color: #5b8def;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #5b8def;
}

QCheckBox::indicator {
    width: 14px;
    height: 14px;
    border: 1px solid #44454f;
    border-radius: 3px;
    background-color: #24252c;
}
QCheckBox::indicator:hover {
    border-color: #5b8def;
}
QCheckBox::indicator:checked {
    background-color: #5b8def;
    border-color: #5b8def;
}

QScrollBar:vertical {
    background: #1b1c22;
    width: 10px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #3d3e47;
    border-radius: 5px;
    min-height: 20px;
}
QScrollBar::handle:vertical:hover {
    background: #5b8def;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

/* NI Cards tab (pytweezer.GUI.ni_cards). */
QScrollArea#NICardsScroll,
QScrollArea#NICardsScroll > QWidget,
QWidget#NICardsContent {
    background: transparent;
    border: none;
}
QFrame#ChannelCell {
    background-color: #30313b;
    border: 1px solid #44454f;
    border-radius: 5px;
}
QFrame#ChannelCell[state="high"] {
    background-color: #1f3a2b;
    border-color: #2ecc71;
}
QFrame#ChannelCell[state="watching"] {
    border-color: #5b8def;
}
QFrame#ChannelCell[state="held"] {
    background: transparent;
    border-color: #2c2d35;
}
QFrame#ChannelCell QLabel {
    background: transparent;
}
QFrame#ChannelCell QLabel[role="cellName"] {
    color: #e6e6e6;
    font-weight: 600;
}
QFrame#ChannelCell QLabel[role="cellAddress"],
QFrame#ChannelCell[state="held"] QLabel {
    color: #8d8e99;
    font-size: 8pt;
}
QFrame#ChannelCell QLabel[role="cellValue"] {
    color: #e6e6e6;
    font-weight: 600;
}
QFrame#ChannelCell:disabled {
    background: transparent;
    border-color: #2c2d35;
}
QFrame#ChannelCell QLabel[role="cellName"]:disabled,
QFrame#ChannelCell QLabel[role="cellValue"]:disabled {
    color: #8d8e99;
}
QLabel[role="cellSection"] {
    color: #8d8e99;
    font-weight: 600;
}
QLabel#CardBanner {
    color: #f5a623;
    background-color: #3a2f1c;
    border: 1px solid #f5a623;
    border-radius: 4px;
    padding: 3px 8px;
}
QToolButton#SectionToggle {
    color: #8d8e99;
    background: transparent;
    border: none;
    font-weight: 600;
}
QToolButton#SectionToggle:hover {
    color: #e6e6e6;
}

/* Camera applet settings sidebar (pytweezer.GUI.viewers.camera_sidebar). */
QFrame#CameraSidebar {
    background-color: #24252c;
    border-right: 1px solid #33343d;
}
QFrame#CameraSidebar QLabel,
QFrame#CameraSidebar QCheckBox,
QFrame#CameraSidebar QToolButton,
QWidget#CameraSidebarContent,
QScrollArea#CameraSidebarScroll,
QScrollArea#CameraSidebarScroll > QWidget {
    background: transparent;
    border: none;
}
QFrame#CameraSidebar QLineEdit,
QFrame#CameraSidebar QComboBox {
    background-color: #30313b;
    border: 1px solid #44454f;
    border-radius: 4px;
    padding: 3px 6px;
}
QFrame#CameraSidebar QLineEdit[role="cameraNumber"] {
    font-family: "Cascadia Mono", "DejaVu Sans Mono", monospace;
}
QFrame#CameraSidebar QLineEdit:focus,
QFrame#CameraSidebar QComboBox:focus {
    border-color: #5b8def;
}
QFrame#CameraSidebar QLineEdit[state="busy"],
QFrame#CameraSidebar QComboBox[state="busy"] {
    border-color: #5b8def;
}
QFrame#CameraSidebar QLineEdit[state="error"],
QFrame#CameraSidebar QComboBox[state="error"] {
    border-color: #e74c3c;
}
QFrame#CameraSidebar QLineEdit:disabled,
QFrame#CameraSidebar QComboBox:disabled {
    background-color: #1f2026;
    border-color: #2a2b32;
    color: #8d8e99;
}
QFrame#CameraSidebar QLabel:disabled,
QFrame#CameraSidebar QCheckBox:disabled {
    color: #8d8e99;
}
QFrame#CameraSidebar QPushButton {
    padding: 5px 8px;
}
QFrame#CameraSidebar QPushButton#ToggleButton:disabled {
    color: #5c5d66;
    border-color: #2a2b32;
}
QFrame#CameraSidebar QCheckBox::indicator:disabled {
    background-color: #1f2026;
    border-color: #2a2b32;
}
QFrame#CameraSidebar QCheckBox::indicator:checked:disabled {
    background-color: #44454f;
}
QFrame#CameraSection {
    border-top: 1px solid #33343d;
}
QFrame#CameraPill {
    background-color: #1f2026;
    border: 1px solid #33343d;
    border-radius: 8px;
}
QFrame#CameraPill[state="live"] {
    background-color: #1f3a2b;
    border-color: #2f5140;
}
QFrame#CameraPill[state="held"],
QFrame#CameraPill[state="unknown_hold"] {
    background-color: #3a2f1c;
    border-color: #f5a623;
}
QFrame#CameraPill[state="unavailable"] {
    background-color: #3a1512;
    border-color: #5a2f2c;
}
QLabel#CameraPillTitle {
    font-weight: 600;
}
QFrame#CameraPill[state="live"] QLabel#CameraPillTitle {
    color: #2ecc71;
}
QFrame#CameraPill[state="held"] QLabel#CameraPillTitle,
QFrame#CameraPill[state="unknown_hold"] QLabel#CameraPillTitle {
    color: #f5a623;
}
QFrame#CameraPill[state="unavailable"] QLabel#CameraPillTitle {
    color: #e74c3c;
}
QLabel#CameraPillDetail {
    color: #9a9aa5;
}
QLabel#CameraTemperature {
    color: #9a9aa5;
}
QLabel#CameraTemperature[state="alarm"] {
    color: #e74c3c;
    font-weight: 600;
}
QFrame#CameraStatusBar {
    background-color: #141519;
    border-top: 1px solid #2c2d35;
}
QLabel#CameraReadout {
    font-family: "Cascadia Mono", "DejaVu Sans Mono", monospace;
}

QScrollBar:horizontal {
    background: #1b1c22;
    height: 10px;
    margin: 0;
}
QScrollBar::handle:horizontal {
    background: #3d3e47;
    border-radius: 5px;
    min-width: 20px;
}
QScrollBar::handle:horizontal:hover {
    background: #5b8def;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0px;
}
"""


def apply_dot_style(label, status):
    """Style a status-dot ``QLabel`` (``●``) for the given status."""
    color, _ = state_style(status)
    label.setStyleSheet(f"color: {color}; font-size: 14px;")


def apply_label_style(label, status, text=None):
    """Style a status-text ``QLabel`` for the given status."""
    color, default_text = state_style(status)
    label.setText(text if text is not None else default_text)
    label.setStyleSheet(f"color: {color}; font-weight: 600;")
