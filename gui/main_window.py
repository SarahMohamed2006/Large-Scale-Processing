from PyQt6.QtWidgets import QMainWindow, QMessageBox, QTabWidget

from gui.screen_config import ConfigScreen
from gui.screen_monitor import MonitorScreen
from gui.screen_results import ResultsScreen


class MainWindow(QMainWindow):
    def __init__(self, controller):
        """controller: controller.Controller (real engine) or gui.mock_controller.MockController (demo)."""
        super().__init__()
        self.setWindowTitle("Distributed Processing Lab")
        self.resize(1150, 850)

        self.ctrl = controller
        self.config_screen = ConfigScreen()
        self.monitor_screen = MonitorScreen(self.ctrl)
        self.results_screen = ResultsScreen()

        self.tabs = QTabWidget()
        self.tabs.addTab(self.config_screen, "1. Configure && Run")
        self.tabs.addTab(self.monitor_screen, "2. Live Monitor")
        self.tabs.addTab(self.results_screen, "3. Results")
        self.setCentralWidget(self.tabs)

        self.config_screen.start_requested.connect(self.on_start)
        self.config_screen.stop_requested.connect(self.ctrl.stop)
        self.ctrl.run_completed.connect(self.results_screen.add_result)   # history fills while the experiment runs
        self.ctrl.finished.connect(self.on_finished)
        self.ctrl.stopped.connect(self.on_stopped)
        self.ctrl.failed.connect(self.on_failed)

    def on_start(self, cfg):
        self.config_screen.set_running(True)
        self.monitor_screen.begin(cfg)
        self.tabs.setCurrentWidget(self.monitor_screen)
        self.ctrl.start(cfg)

    def on_finished(self, records):
        self.config_screen.set_running(False)
        self.monitor_screen.end()
        self.tabs.setCurrentWidget(self.results_screen)

    def on_stopped(self):
        self.config_screen.set_running(False)
        self.monitor_screen.end()

    def on_failed(self, message):
        self.config_screen.set_running(False)
        self.monitor_screen.end()
        QMessageBox.critical(self, "Experiment failed", message)

    def closeEvent(self, event):
        self.ctrl.shutdown()          # never leave worker processes running
        super().closeEvent(event)
