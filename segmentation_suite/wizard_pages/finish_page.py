#!/usr/bin/env python3
"""
Export / finish page for the training wizard.
"""

import os
import subprocess
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QPushButton,
    QGroupBox, QFormLayout, QCheckBox, QFileDialog, QMessageBox
)
from PyQt6.QtGui import QFont

from ..mask_results import MaskResult


class MaskExportWorker(QThread):
    completed = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, result, destination, include_saved):
        super().__init__()
        self.result = result
        self.destination = destination
        self.include_saved = include_saved

    def run(self):
        try:
            self.result.export(self.destination, self.include_saved)
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.completed.emit(str(self.destination))


class FinishPage(QWidget):
    """Finish page showing project summary and output folder access."""

    edit_result_requested = pyqtSignal()
    busy_changed = pyqtSignal(bool)

    def __init__(self):
        super().__init__()
        self.config = {}
        self.working_dir = None
        self.worker = None
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(20)

        # Title
        title = QLabel("Export")
        title.setFont(QFont("", 18, QFont.Weight.Bold))
        layout.addWidget(title)

        # Summary
        summary_group = QGroupBox("Project Summary")
        summary_layout = QFormLayout(summary_group)

        self.project_label = QLabel("--")
        summary_layout.addRow("Project:", self.project_label)

        self.project_dir_label = QLabel("--")
        self.project_dir_label.setWordWrap(True)
        summary_layout.addRow("Location:", self.project_dir_label)

        self.checkpoint_label = QLabel("--")
        summary_layout.addRow("Model Checkpoint:", self.checkpoint_label)

        layout.addWidget(summary_group)

        # Actions
        button_group = QGroupBox("Actions")
        button_layout = QVBoxLayout(button_group)

        self.result_label = QLabel('Run Segmentation to create a result.')
        self.result_label.setWordWrap(True)
        button_layout.addWidget(self.result_label)

        self.edit_btn = QPushButton('Edit Result')
        self.edit_btn.clicked.connect(lambda: self.edit_result_requested.emit())
        button_layout.addWidget(self.edit_btn)

        self.include_saved = QCheckBox('Use saved annotation masks as whole-slice replacements')
        self.include_saved.setToolTip('For existing edits saved with the annotation workflow. Each saved mask replaces its entire plane.')
        button_layout.addWidget(self.include_saved)

        self.export_btn = QPushButton('Save TIFF + Precomputed…')
        self.export_btn.clicked.connect(self._export_mask)
        button_layout.addWidget(self.export_btn)

        self.copy_checkpoint_btn = QPushButton('Save Checkpoint Copy…')
        self.copy_checkpoint_btn.clicked.connect(self._copy_checkpoint)
        button_layout.addWidget(self.copy_checkpoint_btn)

        folder_btn = QPushButton("Open Project Folder")
        folder_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-size: 14px;
                padding: 15px 30px;
                border-radius: 5px;
            }
            QPushButton:hover {
                background-color: #45a049;
            }
        """)
        folder_btn.clicked.connect(self._open_output_folder)
        button_layout.addWidget(folder_btn)

        layout.addWidget(button_group)

        layout.addStretch()

    def set_config(self, config: dict):
        """Set configuration from previous steps."""
        self.config = config

        self.project_label.setText(config.get('project_name', 'Unknown'))

        project_dir = config.get('project_dir', '')
        if project_dir:
            self.project_dir_label.setText(project_dir)
            self.project_dir_label.setToolTip(project_dir)

        checkpoint = config.get('checkpoint_path', '')
        if checkpoint and not os.path.isabs(checkpoint) and project_dir:
            checkpoint = os.path.join(project_dir, checkpoint)
        if checkpoint and os.path.isfile(checkpoint):
            self.checkpoint_label.setText(os.path.basename(checkpoint))
            self.checkpoint_label.setToolTip(checkpoint)
        else:
            self.checkpoint_label.setText("Not found")
            self.checkpoint_label.setToolTip("")
        self.copy_checkpoint_btn.setEnabled(bool(self.checkpoint_label.toolTip()))
        self.set_working_dir(project_dir)

    def set_working_dir(self, directory):
        self.working_dir = directory
        try:
            self.result = MaskResult(self.config.get('project_dir') or '.', directory)
        except (OSError, ValueError) as exc:
            self.result = None
            self.result_label.setText(str(exc))
        else:
            self.result_label.setText('Save the existing segmentation with any corrections.')
        self._set_busy(self.worker is not None and self.worker.isRunning(), emit=False)

    def _set_busy(self, busy, emit=True):
        available = self.result is not None and not busy
        self.edit_btn.setEnabled(available)
        self.export_btn.setEnabled(available)
        self.include_saved.setEnabled(available)
        if emit:
            self.busy_changed.emit(busy)

    def _export_mask(self):
        parent = QFileDialog.getExistingDirectory(self, 'Choose a folder for the mask export', str(self.working_dir or ''))
        if not parent:
            return
        if self.include_saved.isChecked():
            answer = QMessageBox.question(
                self, 'Replace entire saved planes',
                'Apply the full saved masks, including their background pixels, to the exported volume?',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        dest = Path(parent) / 'mask_export'
        index = 2
        while dest.exists():
            dest = Path(parent) / f'mask_export_{index}'
            index += 1
        self.worker = MaskExportWorker(self.result, dest, self.include_saved.isChecked())
        self.worker.completed.connect(lambda path: self.result_label.setText(f'Saved TIFF and Precomputed in {path}'))
        self.worker.failed.connect(lambda error: self.result_label.setText(f'Mask export failed: {error}'))
        self.worker.finished.connect(self._export_finished)
        self._set_busy(True)
        self.result_label.setText('Saving both mask formats…')
        self.worker.start()

    def _export_finished(self):
        worker = self.worker
        self.worker = None
        worker.deleteLater()
        self._set_busy(False)

    def cleanup(self):
        if self.worker is not None:
            self.worker.wait()

    def _copy_checkpoint(self):
        source = self.checkpoint_label.toolTip()
        if not source:
            return
        dest, _ = QFileDialog.getSaveFileName(self, 'Save a copy of the model', source, 'Model checkpoint (*.pth)')
        if dest and Path(source).resolve() != Path(dest).resolve():
            try:
                with TemporaryDirectory(dir=Path(dest).parent, prefix='.checkpoint-copy-') as temp:
                    staging = Path(temp) / 'checkpoint.pth'
                    shutil.copyfile(source, staging)
                    staging.replace(dest)
            except OSError as exc:
                QMessageBox.warning(self, 'Checkpoint copy failed', str(exc))
            else:
                self.result_label.setText(f'Saved checkpoint copy to {dest}')

    def _open_output_folder(self):
        """Open the project folder in the system file manager."""
        project_dir = self.config.get('project_dir', '')
        if project_dir and os.path.isdir(project_dir):
            import platform
            if platform.system() == 'Linux':
                subprocess.Popen(['xdg-open', project_dir])
            elif platform.system() == 'Darwin':
                subprocess.Popen(['open', project_dir])
            elif platform.system() == 'Windows':
                subprocess.Popen(['explorer', project_dir])
