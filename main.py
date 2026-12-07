"""Distributed Processing Lab - entry point.

    python main.py            real engine (sequential / multi-core / Dask)
    python main.py --mock     fake data, to work on the GUI without running anything heavy

The imports are inside main() on purpose: on Windows every multiprocessing / Dask worker process
re-imports this file, and it must not open a second window or load Qt in the workers.
"""
import multiprocessing
import sys

STYLE = """
QWidget {
    background-color: #f4f6fb;
    color: #1f2937;
    font-family: "Segoe UI", Arial;
    font-size: 13px;
}
QTabWidget::pane { border: 1px solid #d5d9e4; background: #ffffff; border-radius: 6px; }
QTabBar::tab {
    background: #e3e8f4; padding: 8px 20px; margin-right: 2px;
    border-top-left-radius: 6px; border-top-right-radius: 6px;
}
QTabBar::tab:selected { background: #3b6fe0; color: white; font-weight: bold; }
QGroupBox {
    background: #ffffff; border: 1px solid #d5d9e4; border-radius: 8px;
    margin-top: 12px; padding: 8px 10px 6px 10px; font-weight: bold;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; color: #3b6fe0; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTextEdit {
    background: #ffffff; border: 1px solid #c3c9d9; border-radius: 5px; padding: 3px 6px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus { border: 1px solid #3b6fe0; }
QPushButton {
    background-color: #3b6fe0; color: white; border: none;
    border-radius: 6px; padding: 7px 18px; font-weight: bold;
}
QPushButton:hover { background-color: #2f5bc4; }
QPushButton:disabled { background-color: #b8c0d4; color: #eef0f6; }
QProgressBar {
    border: 1px solid #c3c9d9; border-radius: 6px; text-align: center; background: #e9edf6;
}
QProgressBar::chunk { background-color: #3b6fe0; border-radius: 5px; }
QHeaderView::section { background: #e3e8f4; padding: 6px; border: none; font-weight: bold; }
QTableWidget { background: #ffffff; gridline-color: #e3e8f4; }
QLabel, QCheckBox, QRadioButton { background: transparent; }
QCheckBox::indicator, QRadioButton::indicator { width: 15px; height: 15px; border: 1px solid #8f98b0; background: #ffffff; }
QCheckBox::indicator { border-radius: 3px; }
QRadioButton::indicator { border-radius: 8px; }
QCheckBox::indicator:checked { background: #3b6fe0; border: 1px solid #2f5bc4; }
QRadioButton::indicator:checked { background: qradialgradient(cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
                                  stop:0 #3b6fe0, stop:0.55 #3b6fe0, stop:0.65 #ffffff, stop:1 #ffffff); border: 1px solid #2f5bc4; }
QCheckBox::indicator:disabled, QRadioButton::indicator:disabled { background: #e9edf6; border-color: #c3c9d9; }
QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }
"""


def main():
    import warnings
    warnings.filterwarnings("ignore", message=".*(constrained_layout|Tight layout).*")   # hidden tabs have size 0
    from PyQt6.QtWidgets import QApplication
    from gui.main_window import MainWindow

    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    if "--mock" in sys.argv:
        from gui.mock_controller import MockController
        ctrl = MockController()
    else:
        from controller import Controller
        ctrl = Controller()
    win = MainWindow(ctrl)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
