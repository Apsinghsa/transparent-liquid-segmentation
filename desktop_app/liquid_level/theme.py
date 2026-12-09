"""Light dashboard theme and icons for the desktop client."""

from pathlib import Path

from PySide6.QtCore import QDir, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontDatabase, QIcon, QPainter, QPainterPath, QPalette, QPen, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout


ASSETS = Path(__file__).with_name("assets")
WINDOW_ICON = str(ASSETS / "pick-and-pour.ico")


CANVAS = "#eeedeb"
INK = "#242321"
MUTED = "#65615c"
ACCENT = "#f55b3b"
GLASS = QColor("#a6f2ce")
WATER = QColor("#ff8967")


def apply_theme(app):
    app.setStyle("Fusion")
    app.setWindowIcon(QIcon(WINDOW_ICON))
    QDir.setSearchPaths("theme", [str(ASSETS)])
    font_id = QFontDatabase.addApplicationFont(str(ASSETS / "DMSans.ttf"))
    families = QFontDatabase.applicationFontFamilies(font_id) if font_id >= 0 else []
    font = QFont(families[0]) if families else app.font()
    font.setPixelSize(14)
    app.setFont(font)

    palette = app.palette()
    palette.setColor(QPalette.ColorRole.Window, QColor(CANVAS))
    palette.setColor(QPalette.ColorRole.Base, QColor("#fcfbfa"))
    palette.setColor(QPalette.ColorRole.Text, QColor(INK))
    palette.setColor(QPalette.ColorRole.WindowText, QColor(INK))
    palette.setColor(QPalette.ColorRole.Highlight, QColor("#ba472d"))
    palette.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor(MUTED))
    app.setPalette(palette)
    app.setStyleSheet(STYLESHEET)


def card():
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(16, 16, 16, 16)
    layout.setSpacing(12)
    return frame, layout


def label(text, role):
    widget = QLabel(text)
    widget.setObjectName(role)
    return widget


def draw_glyph(painter, name, rect, color):
    painter.save()
    painter.translate(rect.topLeft())
    painter.scale(rect.width() / 24, rect.height() / 24)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), 1.7)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    path = QPainterPath()
    if name == "drop":
        path.moveTo(12, 2.3)
        path.cubicTo(10, 6.4, 5.3, 9.5, 5.3, 14.6)
        path.cubicTo(5.3, 18.5, 8.2, 21.4, 12, 21.4)
        path.cubicTo(15.8, 21.4, 18.7, 18.5, 18.7, 14.6)
        path.cubicTo(18.7, 9.5, 14, 6.4, 12, 2.3)
        painter.drawPath(path)
        path = QPainterPath(QPointF(6.5, 14.6))
        path.cubicTo(10.5, 11.7, 13.8, 17.6, 17.5, 14.6)
    elif name == "camera":
        painter.drawRoundedRect(QRectF(2.5, 6, 13, 12), 2, 2)
        path.moveTo(15.5, 10)
        path.lineTo(21.5, 7)
        path.lineTo(21.5, 17)
        path.lineTo(15.5, 14)
    else:
        painter.drawRoundedRect(QRectF(4, 4, 16, 16), 4, 4)
        path.moveTo(7.5, 13)
        path.cubicTo(10, 10.5, 14, 15.5, 16.5, 13)
    painter.drawPath(path)
    painter.restore()


def icon(name, size, background, foreground):
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(background))
        painter.drawRoundedRect(QRectF(0, 0, size, size), size * 0.29, size * 0.29)
        margin = size * 0.23
        draw_glyph(painter, name, QRectF(margin, margin, size - margin * 2, size - margin * 2), foreground)
    widget = QLabel()
    widget.setPixmap(pixmap)
    widget.setFixedSize(size, size)
    return widget


STYLESHEET = f"""
QWidget#dashboard {{ background: {CANVAS}; }}
QDialog, QMenu {{ background: #faf9f7; }}
QFrame#card {{ background: #fcfbfa; border: 1px solid #f3f1ee; border-radius: 22px; }}
QFrame#tile {{ background: #f3f1ee; border-radius: 13px; }}
QLabel#brand {{ color: {INK}; font-size: 28px; font-weight: 700; }}
QLabel#heading {{ color: {INK}; font-size: 17px; font-weight: 700; }}
QLabel#label {{ color: {INK}; font-size: 13px; font-weight: 600; }}
QLabel#muted {{ color: {MUTED}; font-size: 13px; }}
QLabel#metric {{ color: {INK}; font-size: 14px; font-weight: 600; }}
QLabel#height {{ color: {INK}; font-size: 20px; font-weight: 700; }}
QLabel#fill {{ color: {INK}; font-size: 60px; font-weight: 700; }}
QLabel#status {{ color: {INK}; font-size: 13px; font-weight: 600; }}
QProgressBar#level {{
    border: none;
    background: #f3e7e1;
    border-radius: 5px;
}}
QProgressBar#level::chunk {{ background: {ACCENT}; border-radius: 5px; }}
QLineEdit, QComboBox, QSpinBox {{
    background: #f2f0ed;
    color: {INK};
    border: 1px solid transparent;
    border-radius: 11px;
    padding: 7px 11px;
    min-height: 19px;
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover {{ border-color: #dbd4ce; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus {{ border-color: #b8543c; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled {{ color: #79726a; }}
QSpinBox {{ padding-right: 25px; }}
QSpinBox::up-button, QSpinBox::down-button {{
    width: 20px;
    subcontrol-origin: border;
    border: none;
    background: transparent;
}}
QSpinBox::up-button {{ subcontrol-position: top right; }}
QSpinBox::down-button {{ subcontrol-position: bottom right; }}
QSpinBox::up-arrow {{ image: url(theme:chevron-up.png); width: 10px; height: 9px; }}
QSpinBox::down-arrow {{ image: url(theme:chevron-down.png); width: 10px; height: 9px; }}
QComboBox {{ padding-right: 24px; }}
QComboBox::drop-down {{
    width: 22px;
    subcontrol-origin: padding;
    subcontrol-position: top right;
    border: none;
}}
QComboBox::down-arrow {{ image: url(theme:chevron-down.png); width: 14px; height: 12px; }}
QComboBox QAbstractItemView {{
    background: #fcfbfa;
    color: {INK};
    selection-background-color: #f9dfd5;
    selection-color: {INK};
    border: 1px solid #e7e3df;
    padding: 4px;
}}
QPushButton {{
    background: #f1efec;
    color: {INK};
    border: 1px solid transparent;
    border-radius: 11px;
    padding: 7px 13px;
    min-height: 19px;
    font-weight: 600;
}}
QPushButton:hover {{ background: #e8e4e0; }}
QPushButton:pressed {{ background: #ded9d3; }}
QPushButton:focus {{ border-color: #b8543c; }}
QPushButton:disabled {{ color: #888078; background: #f5f3f0; }}
QPushButton#primary:enabled {{ background: {ACCENT}; color: #27140e; padding-left: 19px; padding-right: 19px; }}
QPushButton#primary:hover:enabled {{ background: #fb704e; }}
QPushButton#primary:pressed:enabled {{ background: #e65030; }}
QPushButton#primary:focus:enabled {{ border-color: #562015; }}
QPushButton#primary:disabled {{ padding-left: 19px; padding-right: 19px; }}
QCheckBox {{ spacing: 7px; color: {INK}; }}
QCheckBox:disabled {{ color: #888078; }}
"""
