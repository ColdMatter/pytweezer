"""Small shared building blocks for pytweezer panels.

Their look lives in :mod:`pytweezer.GUI.theme`; these classes only set the
object names and dynamic properties the stylesheet keys on. See the
``pytweezer-gui-design`` skill for when to use which.
"""

import math

from PyQt6 import QtCore, QtGui
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QToolButton,
    QVBoxLayout,
)

from pytweezer.configuration.paths import icon_path
from pytweezer.GUI.theme import state_style


class Region(QFrame):
    """A titled area of a panel. Depth encodes role.

    ``kind="well"`` (recessed) is somewhere you read and pick from — a list, a
    table, a log. ``kind="sheet"`` (raised, accent edge) is where you edit; a
    panel normally has at most one. Add content to :attr:`body`.
    """

    def __init__(self, kind, title="", hint="", parent=None):
        super().__init__(parent)
        self.setObjectName("Region")
        self.setProperty("kind", kind)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)
        self.header = QHBoxLayout()
        self.header.setSpacing(10)
        self.title = QLabel(title)
        self.title.setProperty("role", "regionTitle")
        self.hint = QLabel(hint)
        self.hint.setProperty("role", "regionHint")
        self.header.addWidget(self.title)
        self.header.addWidget(self.hint)
        self.header.addStretch(1)
        if title:
            layout.addLayout(self.header)
        self.body = layout

    def set_hint(self, text):
        self.hint.setText(text)


def set_state(widget, state):
    """Set the ``state`` property the stylesheet keys on, and restyle the widget.

    Qt doesn't re-evaluate a stylesheet when a dynamic property changes, hence
    the unpolish/polish.
    """
    widget.setProperty("state", state)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


_ICONS = {}


def status_icon(state):
    """A coloured dot for a :data:`~pytweezer.GUI.theme.STATE_STYLE` state.

    For item views: the theme's ``::item { color }`` rule overrides per-item
    text colours, but not icons.
    """
    if state not in _ICONS:
        pixmap = QtGui.QPixmap(12, 12)
        pixmap.fill(QtCore.Qt.GlobalColor.transparent)
        painter = QtGui.QPainter(pixmap)
        painter.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        painter.setBrush(QtGui.QColor(state_style(state)[0]))
        painter.setPen(QtCore.Qt.PenStyle.NoPen)
        painter.drawEllipse(1, 1, 10, 10)
        painter.end()
        _ICONS[state] = QtGui.QIcon(pixmap)
    return _ICONS[state]


class CompactDoubleSpinBox(QDoubleSpinBox):
    """Shows 1.5 rather than 1.500000; precision stays at ``decimals()``."""

    def textFromValue(self, value):
        decimals = self.decimals()
        if value:
            # Digits beyond a double's 15 significant figures are rounding noise.
            significant = 15 - 1 - math.floor(math.log10(abs(value)))
            decimals = max(0, min(decimals, significant))
        text = f"{value:.{decimals}f}"
        return text.rstrip("0").rstrip(".") if "." in text else text


class RefreshingComboBox(QComboBox):
    """Emits ``opening`` just before its list drops down, so it can be refilled
    from disk and offer files added since the GUI started."""

    opening = QtCore.pyqtSignal()

    def showPopup(self):
        self.opening.emit()
        super().showPopup()


def icon_button(icon, tooltip, object_name="IconButton"):
    """A small borderless button showing ``icon`` (a file in the icons folder)."""
    button = QToolButton()
    button.setObjectName(object_name)
    button.setIcon(QtGui.QIcon(icon_path + icon))
    button.setIconSize(QtCore.QSize(16, 16))
    button.setToolTip(tooltip)
    button.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
    return button


def delete_button(tooltip):
    """A row's delete action: a trash-can icon that turns red on hover."""
    return icon_button("delete.svg", tooltip, "DeleteButton")
