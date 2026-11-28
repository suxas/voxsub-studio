from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QHBoxLayout, QStackedWidget, QWidget
from qfluentwidgets import (
    FluentIcon,
    NavigationBar,
    NavigationItemPosition,
    Theme,
    qconfig,
    setTheme,
)

from app.config.config_manager import AppConfig, ConfigManager
from app.core.workers import EnvProbeWorker
from app.ui.logs_interface import LogsInterface
from app.ui.settings_interface import SettingsInterface
from app.ui.widgets import show_toast
from app.ui.workbench_interface import WorkbenchInterface


class MainWindow(QWidget):
    """
    Native OS-framed Fluent Window:
    Uses Windows native DWM titlebar/window border instead of QFramelessWindow's
    WM_NCCALCSIZE/Mica hook, guaranteeing full 120Hz/144Hz+ native drag/resize FPS
    and zero outer scrollbars.
    """

    def __init__(self, config_manager: ConfigManager) -> None:
        super().__init__()
        self.config_manager = config_manager
        self._probe_worker: EnvProbeWorker | None = None
        self._last_probed_ffmpeg_path: str | None = None

        self._apply_theme(self.config_manager.config.theme_mode)

        self.setWindowTitle("VoxSub Studio")
        self.resize(1320, 800)
        self.setMinimumSize(1024, 680)

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.navigationInterface = NavigationBar(self)
        self.stackedWidget = QStackedWidget(self)
        root.addWidget(self.navigationInterface)
        root.addWidget(self.stackedWidget, 1)

        self.workbench_interface = WorkbenchInterface(self.config_manager, self)
        self.settings_interface = SettingsInterface(self.config_manager, self)
        self.logs_interface = LogsInterface(self)

        self.workbench_interface.log_emitted.connect(self.logs_interface.append_log)
        self.settings_interface.config_saved.connect(self._on_config_saved)

        self._init_navigation()
        self._sync_window_bg()
        qconfig.themeChanged.connect(self._sync_window_bg)
        self._center_window()

        QTimer.singleShot(80, self._start_env_probe)

    def _sync_window_bg(self) -> None:
        is_dark = self.config_manager.config.theme_mode != "Light"
        bg = "#202020" if is_dark else "#F3F3F3"
        self.setStyleSheet(f"MainWindow {{ background-color: {bg}; }}")

    def _init_navigation(self) -> None:
        self._add_sub_interface(self.workbench_interface, FluentIcon.VIDEO, "工作台")
        self._add_sub_interface(self.settings_interface, FluentIcon.SETTING, "设置")
        self._add_sub_interface(self.logs_interface, FluentIcon.COMMAND_PROMPT, "日志")

        self.navigationInterface.setCurrentItem(self.workbench_interface.objectName())
        self.stackedWidget.setCurrentWidget(self.workbench_interface)

        self.navigationInterface.addItem(
            routeKey="toggle_theme",
            icon=FluentIcon.CONSTRACT,
            text="主题",
            onClick=self._toggle_theme,
            selectable=False,
            position=NavigationItemPosition.BOTTOM,
        )

    def _add_sub_interface(self, widget: QWidget, icon, text: str) -> None:
        self.stackedWidget.addWidget(widget)
        self.navigationInterface.addItem(
            routeKey=widget.objectName(),
            icon=icon,
            text=text,
            onClick=lambda: self._switch_to(widget),
            position=NavigationItemPosition.TOP,
        )

    def _switch_to(self, target: QWidget) -> None:
        prev = self.stackedWidget.currentWidget()
        if prev is target:
            return
        # Persist active page edits before switching so both pages stay strictly in sync
        if prev is self.workbench_interface:
            cfg = self.workbench_interface.persist_workbench_settings()
            if target is self.settings_interface:
                self.settings_interface.load_from_config(cfg)
        elif prev is self.settings_interface:
            cfg = self.settings_interface.collect_into_config(self.config_manager.config)
            self.config_manager.save(cfg)
            if target is self.workbench_interface:
                self.workbench_interface.sync_from_config(cfg)
                self._maybe_reprobe_ffmpeg(cfg.ffmpeg_path)
        elif target is self.settings_interface:
            self.settings_interface.load_from_config(self.config_manager.config)
        elif target is self.workbench_interface:
            self.workbench_interface.sync_from_config(self.config_manager.config)

        self.stackedWidget.setCurrentWidget(target)

    def _apply_theme(self, mode: str) -> None:
        setTheme(Theme.LIGHT if mode == "Light" else Theme.DARK)

    def _toggle_theme(self) -> None:
        cfg = self.config_manager.config
        cfg.theme_mode = "Light" if cfg.theme_mode == "Dark" else "Dark"
        self._apply_theme(cfg.theme_mode)
        self._sync_window_bg()
        self.config_manager.save(cfg)

    def _on_config_saved(self, cfg: AppConfig) -> None:
        self.workbench_interface.sync_from_config(cfg)
        self._maybe_reprobe_ffmpeg(cfg.ffmpeg_path)

    def _center_window(self) -> None:
        screen = QApplication.primaryScreen()
        if screen:
            geo = screen.availableGeometry()
            x = geo.x() + (geo.width() - self.width()) // 2
            y = geo.y() + (geo.height() - self.height()) // 2
            self.move(max(0, x), max(0, y))

    def _maybe_reprobe_ffmpeg(self, ffmpeg_path: str) -> None:
        if self._last_probed_ffmpeg_path != ffmpeg_path:
            self._start_env_probe(notify_missing=False)

    def _start_env_probe(self, notify_missing: bool = True) -> None:
        if self._probe_worker and self._probe_worker.isRunning():
            return
        ffmpeg_path = self.config_manager.config.ffmpeg_path
        self._last_probed_ffmpeg_path = ffmpeg_path
        worker = EnvProbeWorker(ffmpeg_path, self)
        worker.probed.connect(
            lambda exe, encs: self._on_env_probed(exe, encs, notify_missing=notify_missing)
        )
        worker.finished.connect(self._on_probe_finished)
        self._probe_worker = worker
        worker.start()

    def _on_probe_finished(self) -> None:
        sender = self.sender()
        if sender is self._probe_worker:
            self._probe_worker = None
        if sender is not None:
            sender.deleteLater()

    def _on_env_probed(
        self, ffmpeg_exe: str, encoders: list[tuple[str, str]], notify_missing: bool
    ) -> None:
        self.workbench_interface.set_available_encoders(encoders)
        if ffmpeg_exe:
            enc_names = ", ".join(c for c, _ in encoders)
            self.logs_interface.append_log(f"FFmpeg 检测正常: {ffmpeg_exe} (编码器: {enc_names})")
        else:
            self.logs_interface.append_log("[警告] 未检测到 FFmpeg，视频压制与时长探测将受限。")
            if notify_missing:
                show_toast(
                    self,
                    "warning",
                    "未检测到 FFmpeg",
                    "请将 ffmpeg.exe 置于程序同级目录，或在“模型与识别设置”中手动指定路径。",
                    duration=8000,
                )

    def closeEvent(self, event) -> None:  # noqa: N802
        # Save edits from the currently active view without clobbering synced config fields
        current = self.stackedWidget.currentWidget()
        if current is self.settings_interface:
            cfg = self.settings_interface.collect_into_config(self.config_manager.config)
            self.config_manager.save(cfg)
        else:
            self.workbench_interface.persist_workbench_settings()

        self.workbench_interface.shutdown_worker()
        if self._probe_worker and self._probe_worker.isRunning():
            self._probe_worker.wait(1000)
        super().closeEvent(event)
