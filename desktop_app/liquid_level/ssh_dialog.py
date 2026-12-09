"""Connection settings and host-key confirmation for the desktop SSH option."""

from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFileDialog, QFormLayout, QHBoxLayout, QLineEdit,
    QMessageBox, QPushButton, QSpinBox, QVBoxLayout,
)

from .ssh import SshSettings
from .theme import card, label


class SshDialog(QDialog):
    def __init__(self, settings, parent):
        super().__init__(parent)
        self.setWindowTitle("Connect to GPU over SSH")
        self.host = QLineEdit(settings.host)
        self.user = QLineEdit(settings.user)
        self.app_dir = QLineEdit(settings.app_dir)
        self.app_dir.setCursorPosition(0)
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.setPlaceholderText("Optional with an SSH key or agent")
        self.key = QLineEdit(settings.key)
        self.key.setPlaceholderText("Optional")
        self.port = QSpinBox()
        self.port.setRange(1, 65535)
        self.port.setValue(settings.port)
        self.gpu = QSpinBox()
        self.gpu.setRange(0, 63)
        self.gpu.setValue(settings.gpu)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 18, 20, 20)
        root.setSpacing(14)
        root.addWidget(label("Connect to GPU", "brand"))
        panel, panel_layout = card()
        fields = QFormLayout()
        fields.setHorizontalSpacing(16)
        fields.setVerticalSpacing(9)
        fields.addRow("GPU host", self.host)
        fields.addRow("SSH username", self.user)
        fields.addRow("SSH port", self.port)
        fields.addRow("App folder on GPU host", self.app_dir)
        fields.addRow("CUDA device index", self.gpu)
        fields.addRow("Password or key passphrase", self.password)
        key_row = QHBoxLayout()
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._choose_key)
        key_row.addWidget(self.key)
        key_row.addWidget(browse)
        fields.addRow("Private key file", key_row)
        panel_layout.addLayout(fields)
        panel_layout.addWidget(label("The app starts the GPU service after signing in.", "muted"))
        root.addWidget(panel)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        connect = buttons.button(QDialogButtonBox.StandardButton.Ok)
        connect.setText("Connect")
        connect.setObjectName("primary")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)
        self.resize(756, self.sizeHint().height())

    def _choose_key(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select SSH private key")
        if path:
            self.key.setText(path)

    def accept(self):
        host = self.host.text().strip()
        user = self.user.text().strip()
        app_dir = self.app_dir.text().strip()
        if not host or not user or not app_dir.startswith("/"):
            QMessageBox.warning(self, "SSH settings", "Enter a host, username, and absolute path to the desktop app folder.")
            return
        super().accept()

    def settings(self):
        return SshSettings(
            host=self.host.text().strip(), user=self.user.text().strip(), app_dir=self.app_dir.text().strip(),
            port=self.port.value(), gpu=self.gpu.value(), key=self.key.text().strip(),
        )
