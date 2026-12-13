import sys, time, os, datetime, configparser, importlib, argparse, html, json
from functools import partial
import numpy as np
from PyQt6.uic import loadUi
from PyQt6.QtWidgets import (
    QApplication,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QMessageBox,
    QMainWindow,
    QTabWidget,
    QDialog,
    QWidget,
    QFrame,
)
from PyQt6.QtCore import QThread, QTimer, Qt, QSize, QRectF, pyqtSignal
from PyQt6.QtGui import QIcon, QPixmap, QPainter, QPainterPath
import action

APP_TITLE = '大肥咪'


def _load_app_version():
    try:
        vp = os.path.join(action.get_base_path(), 'version.json')
        with open(vp, 'r', encoding='utf-8') as f:
            ver = json.load(f).get('version')
            if ver:
                return f'v{ver}'
    except Exception:
        pass
    return 'v1.0'

# 全局样式表：暗金曜石 + 阴阳师朱红高端深色主题
GLOBAL_QSS = """
QMainWindow, QWidget {
    background-color: #0e0f14;
    color: #e9ecf5;
    font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    font-size: 13px;
}
QLabel {
    background: transparent;
}

/* ---- 顶部品牌栏 ---- */
QFrame#header_bar {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #171824, stop:0.55 #141520, stop:1 #191520);
    border-bottom: 1px solid #252838;
}
QLabel#brand_title {
    color: #f6f7fb;
    font-size: 19px;
    font-weight: 800;
    letter-spacing: 0.6px;
}
QLabel#brand_badge {
    color: #f4ca78;
    background-color: rgba(230, 185, 106, 0.14);
    border: 1px solid rgba(230, 185, 106, 0.48);
    border-radius: 10px;
    padding: 0px 8px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1px;
}
QFrame#brand_sep {
    background-color: #2c3044;
    max-width: 1px;
    min-width: 1px;
}
QLabel#brand_subtitle {
    color: #8b90a6;
    font-size: 12px;
}
QLabel#label_global_status {
    color: #9ba1b7;
    background-color: #1c1f2c;
    border: 1px solid #2b2f42;
    border-radius: 13px;
    padding: 0px 13px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#label_global_status[active="true"] {
    color: #4ade80;
    background-color: rgba(74, 222, 128, 0.12);
    border: 1px solid rgba(74, 222, 128, 0.38);
}

/* ---- 多设备标签栏 ---- */
QTabWidget::pane {
    border: none;
    border-top: 1px solid #222534;
    background-color: #0e0f14;
}
QTabBar {
    background-color: #12131b;
    qproperty-drawBase: 0;
}
QTabBar::tab {
    background-color: transparent;
    color: #858aa0;
    padding: 9px 15px;
    margin-right: 2px;
    border-bottom: 2px solid transparent;
    font-size: 12px;
    font-weight: 500;
}
QTabBar::tab:hover:!selected {
    background-color: #181a24;
    color: #cfd4e6;
}
QTabBar::tab:selected {
    background-color: #161822;
    color: #ffffff;
    font-weight: 700;
    border-bottom: 2px solid #e64c45;
}
QTabBar QToolButton {
    background-color: #171924;
    border: 1px solid #26293a;
    border-radius: 4px;
    margin: 4px 2px;
}
QTabBar QToolButton:hover {
    background-color: #232638;
}

/* ---- 卡片容器 ---- */
QFrame#card_left, QFrame#card_right {
    background-color: #161822;
    border: 1px solid #242737;
    border-radius: 12px;
}
QFrame#accent_left {
    background-color: #e64c45;
    border-radius: 1px;
}
QFrame#accent_right {
    background-color: #e6b96a;
    border-radius: 1px;
}
QLabel#label_2, QLabel#label_3 {
    color: #eef0f7;
    font-size: 14px;
    font-weight: 700;
}
QLabel#label_mode_count {
    color: #878da6;
    background-color: #1e2130;
    border: 1px solid #2a2e42;
    border-radius: 10px;
    padding: 2px 9px;
    font-size: 11px;
    font-weight: 600;
}

/* ---- 功能列表 ---- */
QListWidget {
    background-color: #11121a;
    border: 1px solid #222536;
    border-radius: 9px;
    padding: 6px;
    outline: none;
}
QListWidget::item {
    color: #cfd4e6;
    padding: 0px 10px;
    border-radius: 7px;
    margin: 1px 0;
    border: 1px solid transparent;
    border-left: 3px solid transparent;
}
QListWidget::item:hover:!selected {
    background-color: #1d202e;
    color: #f3f5fc;
}
QListWidget::item:selected {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #cf3b37, stop:1 #e85d56);
    color: #ffffff;
    font-weight: 700;
    border: 1px solid #f07b74;
    border-left: 3px solid #f5cf86;
}

/* ---- 次数配置面板 ---- */
QFrame#panel_count {
    background-color: #11121a;
    border: 1px solid #222536;
    border-radius: 9px;
}
QLabel#label, QLabel#label_retreat, QLabel#label_k28_grtp {
    color: #b4b9ce;
    font-size: 12px;
    font-weight: 600;
}
QWidget#panel_retreat, QWidget#panel_k28_grtp {
    background: transparent;
}
QPushButton#btn_k28_auto_grtp {
    background-color: #1b1e2b;
    color: #8f95ac;
    border: 1px solid #2a2e42;
    border-radius: 6px;
    padding: 4px 10px;
    min-height: 22px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#btn_k28_auto_grtp:hover {
    background-color: #262a3d;
    color: #e4e7f2;
    border-color: #3f4562;
}
QPushButton#btn_k28_auto_grtp:checked {
    background-color: rgba(74, 222, 128, 0.14);
    color: #4ade80;
    border: 1px solid rgba(74, 222, 128, 0.48);
}
QPushButton#btn_k28_auto_grtp:checked:hover {
    background-color: rgba(74, 222, 128, 0.22);
    color: #86efac;
    border: 1px solid rgba(74, 222, 128, 0.68);
}
QLabel#label_preset_hint {
    color: #6d7288;
    font-size: 11px;
}
QLineEdit {
    background-color: #191b27;
    color: #f3f5fc;
    border: 1px solid #2c3044;
    border-radius: 7px;
    padding: 5px 10px;
    font-size: 13px;
    font-weight: 600;
    selection-background-color: #d64541;
}
QLineEdit:focus {
    border: 1px solid #e64c45;
    background-color: #1e2030;
}
QPushButton#btn_preset_10, QPushButton#btn_preset_50,
QPushButton#btn_preset_100, QPushButton#btn_preset_inf,
QPushButton#btn_retreat_0, QPushButton#btn_retreat_4 {
    background-color: #1b1e2b;
    color: #a9afc6;
    border: 1px solid #2a2e42;
    border-radius: 6px;
    padding: 3px 8px;
    min-height: 18px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton#btn_preset_10:hover, QPushButton#btn_preset_50:hover,
QPushButton#btn_preset_100:hover, QPushButton#btn_preset_inf:hover,
QPushButton#btn_retreat_0:hover, QPushButton#btn_retreat_4:hover {
    background-color: #262a3d;
    color: #f5f7fd;
    border-color: #e6b96a;
}
QPushButton#btn_preset_10:pressed, QPushButton#btn_preset_50:pressed,
QPushButton#btn_preset_100:pressed, QPushButton#btn_preset_inf:pressed,
QPushButton#btn_retreat_0:pressed, QPushButton#btn_retreat_4:pressed {
    background-color: #151722;
}

/* ---- 运行日志面板 ---- */
QLabel#label_tab_status {
    color: #8f95ac;
    background-color: #1d202e;
    border: 1px solid #2a2e42;
    border-radius: 10px;
    padding: 2px 10px;
    font-size: 11px;
    font-weight: 600;
}
QLabel#label_tab_status[running="true"] {
    color: #4ade80;
    background-color: rgba(74, 222, 128, 0.12);
    border: 1px solid rgba(74, 222, 128, 0.38);
}
QTextBrowser {
    background-color: #0c0d12;
    color: #cfd4e4;
    border: 1px solid #222536;
    border-radius: 9px;
    padding: 10px;
    font-family: "Cascadia Mono", Consolas, "Microsoft YaHei UI", monospace;
    font-size: 12px;
    selection-background-color: #c83737;
}

/* ---- 底部操作栏 ---- */
QFrame#bottom_bar {
    background-color: #161822;
    border: 1px solid #242737;
    border-radius: 12px;
}
QLabel#label_device_badge {
    color: #9ba1b7;
    background-color: #1d202e;
    border: 1px solid #2c3044;
    border-radius: 11px;
    padding: 4px 11px;
    font-size: 12px;
    font-weight: 600;
}
QLabel#label_device_badge[connected="true"] {
    color: #3dd68c;
    background-color: rgba(61, 214, 140, 0.12);
    border: 1px solid rgba(61, 214, 140, 0.36);
}
QLabel#label_tip {
    color: #6b7087;
    font-size: 11px;
}

/* ---- 按钮 ---- */
QPushButton {
    background-color: #222535;
    color: #e4e7f2;
    border: 1px solid #32364c;
    border-radius: 8px;
    padding: 7px 18px;
    min-height: 18px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #2b2f43;
    border-color: #454b68;
}
QPushButton:pressed {
    background-color: #1a1c28;
}
QPushButton:disabled {
    color: #64687d;
    background-color: #191b25;
    border-color: #242736;
}
QPushButton#pushButton_clear {
    background-color: transparent;
    color: #8f95ac;
    border: 1px solid #2a2e42;
    border-radius: 7px;
    padding: 3px 11px;
    min-height: 16px;
    font-size: 11px;
}
QPushButton#pushButton_clear:hover {
    color: #f3f5fc;
    background-color: #24283a;
    border-color: #3f4562;
}
QPushButton#pushButton_restart[connected="true"] {
    color: #f2c063;
    background-color: rgba(242, 192, 99, 0.10);
    border: 1px solid rgba(242, 192, 99, 0.36);
}
QPushButton#pushButton_restart[connected="true"]:hover {
    background-color: rgba(242, 192, 99, 0.18);
    border-color: rgba(242, 192, 99, 0.58);
}
QPushButton#pushButton_start {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #cf3733, stop:1 #ea5c54);
    color: #ffffff;
    border: 1px solid #ef746d;
    border-radius: 8px;
    font-weight: 700;
    font-size: 13px;
    padding: 8px 28px;
    min-width: 112px;
}
QPushButton#pushButton_start:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #de433e, stop:1 #f26c65);
    border-color: #f7928c;
}
QPushButton#pushButton_start:pressed {
    background: #a82825;
}
QPushButton#pushButton_start[running="true"] {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #c26a1f, stop:1 #d94c4c);
    border: 1px solid #f09d5e;
}
QPushButton#pushButton_start[running="true"]:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #d4792a, stop:1 #e55b5b);
}
QPushButton#pushButton_start:disabled {
    background: #33292d;
    border-color: #42353b;
    color: #7d767e;
}

/* ---- 滚动条 ---- */
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 2px;
}
QScrollBar::handle:vertical {
    background: #32364b;
    border-radius: 4px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #494f6e;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    height: 0px;
    background: transparent;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
    margin: 2px;
}
QScrollBar::handle:horizontal {
    background: #32364b;
    border-radius: 4px;
    min-width: 28px;
}
QScrollBar::handle:horizontal:hover {
    background: #494f6e;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    width: 0px;
    background: transparent;
}

/* ---- 弹窗 & 提示 ---- */
QToolTip {
    background-color: #1e2130;
    color: #eef0f7;
    border: 1px solid #3c425e;
    border-radius: 6px;
    padding: 5px 9px;
}
QMessageBox, QDialog {
    background-color: #141620;
}
QMessageBox QPushButton {
    min-width: 78px;
}
"""


def _set_prop(widget, name, value):
    widget.setProperty(name, value)
    style = widget.style()
    style.unpolish(widget)
    style.polish(widget)


def _apply_windows_dark_titlebar(window):
    """在 Windows 10/11 下启用深色原生标题栏，避免深色界面配白顶栏。"""
    if sys.platform != 'win32':
        return
    try:
        import ctypes
        hwnd = int(window.winId())
        val = ctypes.c_int(1)
        dwm = ctypes.windll.dwmapi
        # 20 = DWMWA_USE_IMMERSIVE_DARK_MODE (Win10 2004+ / Win11), 19 = 旧版回退
        for attr in (20, 19):
            res = dwm.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(attr),
                ctypes.byref(val),
                ctypes.sizeof(val),
            )
            if res == 0:
                break
    except Exception:
        pass


def _format_log_html(text):
    """将日志文本格式化为带时间戳与语义高亮的 HTML 行。"""
    ts = datetime.datetime.now().strftime('%H:%M:%S')
    raw = str(text)
    if any(k in raw for k in ('错误', '异常', '失败', '体力不足', '无效选项', '请输入数字', '超出范围')):
        color = '#ff7582'
    elif any(k in raw for k in ('未监测', '未检测', '未连接', '未选择', '已取消', '卡住', '诊断', '排队', '断开', '回退', '冷却中')):
        color = '#f2c063'
    elif any(k in raw for k in ('胜利', '次数', '已达上限', '已保存', '运行时间', '已结束', '连接成功', '监测到', '检测到')):
        color = '#4ade80'
    elif any(k in raw for k in ('点击', '移动至')):
        color = '#7eb6ff'
    else:
        color = '#cfd4e4'
    escaped = html.escape(raw).replace('\n', '<br>')
    return (
        f'<span style="color:#555a70;">[{ts}]</span> '
        f'<span style="color:{color};">{escaped}</span>'
    )


####################################################
# ADB检测线程：注册表/netstat/端口探测可能耗时数秒，放后台避免卡死界面
class AdbDetectThread(QThread):
    log = pyqtSignal(str)
    done = pyqtSignal(list)  # 有效设备序列号列表

    def run(self):
        try:
            path = action.find_adb(self.log.emit)
            if not path:
                self.done.emit([])
                return
            action.connect_ports(self.log.emit)
            self.done.emit(action.list_devices(self.log.emit))
        except Exception as e:
            self.log.emit(f'ADB检测异常：{e}')
            self.done.emit([])


# ADB绑定线程：修改分辨率+验证截图
class AdbAttachThread(QThread):
    log = pyqtSignal(str)
    done = pyqtSignal(bool)

    def __init__(self, serial, thread_id, parent=None):
        super().__init__(parent)
        self.serial = serial
        self.thread_id = thread_id

    def run(self):
        try:
            ok = action.attach_device(self.thread_id, self.serial, self.log.emit)
        except Exception as e:
            self.log.emit(f'连接设备异常：{e}')
            ok = False
        self.done.emit(ok)


####################################################
# 主窗口
class MainWindow(QMainWindow):
    def __init__(self, nthread):
        super().__init__()
        base_dir = action.get_base_path()
        display_name = {'yys': '阴阳师', 'nsh': '逆水寒'}.get(game_name, game_name)
        self.setWindowTitle(APP_TITLE)
        self.resize(920, 630)
        self.setMinimumSize(780, 560)

        icon_path = os.path.join(base_dir, 'icon.png')
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))

        # 初始化线程变量（先于标签页构建，确保 devices_tab 可读取）
        self.nthread = nthread
        action.init_thread_variable(nthread)

        self.tab = [None] * self.nthread
        self.threads = [None] * self.nthread
        self.attach_threads = [None] * self.nthread
        self.workers = [game.Worker() for _ in range(self.nthread)]
        self.t_start = [None] * self.nthread
        self.isRunning = [False] * self.nthread
        self._detecting = False
        self._pending_detect = []

        # 外壳容器：顶部品牌栏 + 多设备标签页
        root = QWidget(self)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # ---- 顶部品牌栏 ----
        header = QFrame(root)
        header.setObjectName('header_bar')
        header.setFixedHeight(56)
        hdr_layout = QHBoxLayout(header)
        hdr_layout.setContentsMargins(18, 0, 18, 0)
        hdr_layout.setSpacing(10)

        if os.path.exists(icon_path):
            logo_label = QLabel(header)
            src_pix = QPixmap(icon_path).scaled(
                30, 30,
                Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                Qt.TransformationMode.SmoothTransformation,
            )
            rounded = QPixmap(30, 30)
            rounded.fill(Qt.GlobalColor.transparent)
            painter = QPainter(rounded)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            path = QPainterPath()
            path.addRoundedRect(QRectF(0, 0, 30, 30), 7, 7)
            painter.setClipPath(path)
            painter.drawPixmap(0, 0, src_pix)
            painter.end()
            logo_label.setPixmap(rounded)
            hdr_layout.addWidget(logo_label, 0, Qt.AlignmentFlag.AlignVCenter)

        title_label = QLabel(APP_TITLE, header)
        title_label.setObjectName('brand_title')
        hdr_layout.addWidget(title_label, 0, Qt.AlignmentFlag.AlignVCenter)

        badge_label = QLabel(_load_app_version(), header)
        badge_label.setObjectName('brand_badge')
        badge_label.setFixedHeight(20)
        badge_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr_layout.addWidget(badge_label, 0, Qt.AlignmentFlag.AlignVCenter)

        sep = QFrame(header)
        sep.setObjectName('brand_sep')
        sep.setFixedHeight(16)
        hdr_layout.addWidget(sep, 0, Qt.AlignmentFlag.AlignVCenter)

        sub_label = QLabel(f'{display_name} · 智能自动化工作台', header)
        sub_label.setObjectName('brand_subtitle')
        hdr_layout.addWidget(sub_label, 0, Qt.AlignmentFlag.AlignVCenter)

        hdr_layout.addStretch()

        self.label_global_status = QLabel('● 待机中', header)
        self.label_global_status.setObjectName('label_global_status')
        self.label_global_status.setFixedHeight(26)
        self.label_global_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        _set_prop(self.label_global_status, 'active', False)
        hdr_layout.addWidget(self.label_global_status, 0, Qt.AlignmentFlag.AlignVCenter)

        root_layout.addWidget(header)

        # ---- 标签页容器 ----
        self.tabWidget = QTabWidget(root)
        self.tabWidget.setDocumentMode(True)
        self.tabWidget.setUsesScrollButtons(True)
        self.tabWidget.setElideMode(Qt.TextElideMode.ElideNone)
        root_layout.addWidget(self.tabWidget, 1)

        ui_path = os.path.join(base_dir, 'main.ui')
        for i in range(self.nthread):
            page = loadUi(ui_path)
            self.tab[i] = page
            self.tabWidget.addTab(page, f'设备{i+1} · 未连接')

            page.pushButton_start.clicked.connect(partial(self.start_stop, thread_id=i))
            page.pushButton_clear.clicked.connect(partial(self.click_clear, thread_id=i))
            page.pushButton_restart.clicked.connect(partial(self.click_restart, thread_id=i))
            page.listWidget.currentItemChanged.connect(partial(self.click_list, thread_id=i))
            page.textBrowser.document().setMaximumBlockCount(1000)
            page.textBrowser.textChanged.connect(partial(self.text_changed, thread_id=i))

            # 快捷次数按钮
            for btn_name, val in (
                ('btn_preset_10', '10'),
                ('btn_preset_50', '50'),
                ('btn_preset_100', '100'),
                ('btn_preset_inf', 'inf'),
            ):
                btn = getattr(page, btn_name, None)
                if btn is not None:
                    btn.clicked.connect(partial(self._set_count_preset, i, val))

            # 困28满票自动清结界突破开关（默认隐藏，选中探索困28时显示）
            if hasattr(page, 'panel_k28_grtp'):
                page.panel_k28_grtp.setVisible(False)
            if hasattr(page, 'btn_k28_auto_grtp'):
                page.btn_k28_auto_grtp.toggled.connect(
                    partial(self._on_k28_auto_grtp_toggled, i)
                )

            # 个人突破末个退次设置（默认隐藏，选中支持该项的模式时显示）
            if hasattr(page, 'panel_retreat'):
                page.panel_retreat.setVisible(False)
            for btn_name, val in (('btn_retreat_0', '0'), ('btn_retreat_4', '4')):
                btn = getattr(page, btn_name, None)
                if btn is not None:
                    btn.clicked.connect(partial(self._set_retreat_preset, i, val))

            # 加载脚本默认功能
            for item in self.workers[i].func:
                page.listWidget.addItem(item['description'])
                page.listWidget.item(page.listWidget.count() - 1).setSizeHint(QSize(0, 36))
            if hasattr(page, 'label_mode_count'):
                page.label_mode_count.setText(f'{len(self.workers[i].func)} 项模式')

            self._set_tab_running_ui(i, False)
            self._set_tab_device_ui(i, connected=False)

        self.setCentralWidget(root)

        # 运行耗时实时刷新计时器（每秒刷新一次正在运行的标签页状态胶囊）
        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(1000)
        self._elapsed_timer.timeout.connect(self._refresh_elapsed_timers)
        self._elapsed_timer.start()

        _apply_windows_dark_titlebar(self)

        # 启动时自动检测并按序连接已运行的模拟器设备
        QTimer.singleShot(0, self._startup_auto_connect)

    #------------------------------------------------------------
    # UI 状态辅助
    #------------------------------------------------------------
    def _set_count_preset(self, thread_id, value):
        self.tab[thread_id].lineEdit.setText(value)

    def _set_retreat_preset(self, thread_id, value):
        page = self.tab[thread_id]
        if hasattr(page, 'lineEdit_retreat'):
            page.lineEdit_retreat.setText(value)

    def _on_k28_auto_grtp_toggled(self, thread_id, checked):
        page = self.tab[thread_id]
        btn = getattr(page, 'btn_k28_auto_grtp', None)
        if btn is not None:
            btn.setText('● 开启 · 自动清突破' if checked else '○ 关闭 · 仅刷困28')
        index = page.listWidget.currentRow()
        if 0 <= index < len(self.workers[thread_id].func):
            task_cfg = self.workers[thread_id].func[index]
            if 'auto_grtp_default' in task_cfg and 'retreat_default' in task_cfg:
                if hasattr(page, 'panel_retreat'):
                    page.panel_retreat.setVisible(bool(checked))
                if checked and hasattr(page, 'lineEdit_retreat') and not page.lineEdit_retreat.text().strip():
                    page.lineEdit_retreat.setText(str(task_cfg['retreat_default']))
        if self.isRunning[thread_id] and hasattr(self.workers[thread_id], 'k28_auto_grtp'):
            run_idx = self.workers[thread_id].index
            run_cfg = (self.workers[thread_id].func[run_idx]
                       if run_idx is not None and 0 <= run_idx < len(self.workers[thread_id].func) else {})
            if 'auto_grtp_default' in run_cfg:
                self.workers[thread_id].k28_auto_grtp = bool(checked)
                if checked and hasattr(page, 'lineEdit_retreat'):
                    try:
                        rv = int(page.lineEdit_retreat.text().strip())
                        if 0 <= rv <= 99:
                            self.workers[thread_id].grtp_retreat_count = rv
                    except ValueError:
                        pass
                state_txt = '开启（满 30/30 自动清个人突破）' if checked else '关闭（仅刷困28）'
                self.append_log(thread_id, f'满票清突破开关已切换：{state_txt}')

    def _refresh_tab_title(self, thread_id):
        dev = action.devices_tab[thread_id] if thread_id < len(action.devices_tab) else None
        prefix = '● ' if self.isRunning[thread_id] else ''
        if dev is not None:
            self.tabWidget.setTabText(thread_id, f'{prefix}{action.device_short_name(dev)}')
        else:
            self.tabWidget.setTabText(thread_id, f'{prefix}设备{thread_id+1} · 未连接')

    def _refresh_global_status(self):
        running_cnt = sum(1 for r in self.isRunning if r)
        if running_cnt > 0:
            self.label_global_status.setText(f'● {running_cnt} 个设备运行中')
            _set_prop(self.label_global_status, 'active', True)
        else:
            self.label_global_status.setText('● 待机中')
            _set_prop(self.label_global_status, 'active', False)

    def _set_tab_running_ui(self, thread_id, running):
        page = self.tab[thread_id]
        btn = page.pushButton_start
        btn.setText('■ 停止运行' if running else '▶ 开始运行')
        _set_prop(btn, 'running', running)
        if hasattr(page, 'label_tab_status'):
            page.label_tab_status.setText('● 运行中 00:00:00' if running else '● 就绪')
            _set_prop(page.label_tab_status, 'running', running)
        self._refresh_tab_title(thread_id)
        self._refresh_global_status()

    def _set_tab_device_ui(self, thread_id, connected, short_name=None):
        page = self.tab[thread_id]
        btn = page.pushButton_restart
        btn.setText('断开 ADB' if connected else '连接 ADB')
        _set_prop(btn, 'connected', connected)
        if hasattr(page, 'label_device_badge'):
            page.label_device_badge.setText(
                f'● {short_name}' if connected else '● 未连接'
            )
            _set_prop(page.label_device_badge, 'connected', connected)
        if hasattr(page, 'label_tip'):
            page.label_tip.setText(
                '模拟器 ADB 已就绪，支持后台窗口自动运行' if connected else '请启动模拟器并开启 ADB 调试后点击「连接 ADB」'
            )
        self._refresh_tab_title(thread_id)

    def _refresh_elapsed_timers(self):
        now = time.time()
        for i in range(self.nthread):
            if self.isRunning[i] and self.t_start[i] is not None:
                elapsed = max(0, int(now - self.t_start[i]))
                h, rem = divmod(elapsed, 3600)
                m, s = divmod(rem, 60)
                page = self.tab[i]
                if hasattr(page, 'label_tab_status'):
                    page.label_tab_status.setText(f'● 运行中 {h:02d}:{m:02d}:{s:02d}')

    #------------------------------------------------------------
    # 日志输出（同步追加写入 logs/run_YYYYMMDD.log 便于事后排查）
    #------------------------------------------------------------
    def append_log(self, thread_id, text):
        tb = self.tab[thread_id].textBrowser
        tb.append(_format_log_html(text))
        try:
            logs_dir = os.path.join(action.get_data_path(), 'logs')
            os.makedirs(logs_dir, exist_ok=True)
            now = datetime.datetime.now()
            log_file = os.path.join(logs_dir, f'run_{now.strftime("%Y%m%d")}.log')
            with open(log_file, 'a', encoding='utf-8') as f:
                f.write(f'[{now.strftime("%H:%M:%S")}][设备{thread_id + 1}] {text}\n')
        except OSError:
            pass

    # 清空日志按键
    def click_clear(self, thread_id):
        self.tab[thread_id].textBrowser.clear()

    # 更新日志槽函数
    def update_text_browser(self, text, thread_id):
        self.append_log(thread_id, text)

    #------------------------------------------------------------
    # ADB 连接/断开（检测在后台线程执行，不阻塞界面）
    #------------------------------------------------------------
    def click_restart(self, thread_id):
        if self.attach_threads[thread_id] is not None:
            return
        if action.devices_tab[thread_id] is None:
            self._start_detection(thread_id)
        else:
            msgs = action.reset_resolution(thread_id)
            for m in msgs:
                self.append_log(thread_id, m)
            self._set_tab_device_ui(thread_id, connected=False)

    def _startup_auto_connect(self):
        """启动时自动检测并按序连接已运行的模拟器设备"""
        if self.nthread <= 0 or self._detecting:
            return
        self._detecting = True
        if hasattr(self.tab[0], 'label_device_badge'):
            self.tab[0].label_device_badge.setText('● 检测中…')
        self.append_log(0, '正在自动检测模拟器 ADB 设备…')
        self.detect_thread = AdbDetectThread(self)
        self.detect_thread.log.connect(partial(self.append_log, 0))
        self.detect_thread.done.connect(self._on_startup_devices_detected)
        self.detect_thread.finished.connect(partial(self._on_detect_finished, self.detect_thread))
        self.detect_thread.start()

    def _on_startup_devices_detected(self, devices):
        self._detecting = False
        if not devices:
            self._set_tab_device_ui(0, connected=False)
            self.append_log(0, '未检测到模拟器 ADB 设备，请启动模拟器并开启 ADB 调试后点击「连接 ADB」')
            self._run_next_pending()
            return
        # 按在线列表顺序绑定到空闲标签页，跳过已被手动占用或正在连接中的标签页
        free_tabs = [
            i for i in range(self.nthread)
            if action.devices_tab[i] is None and self.attach_threads[i] is None
        ]
        already_used = {d for d in action.devices_tab if d is not None}
        to_bind = [d for d in devices if d not in already_used][:len(free_tabs)]
        if not to_bind:
            self._set_tab_device_ui(0, connected=(action.devices_tab[0] is not None),
                                    short_name=action.device_short_name(action.devices_tab[0]) if action.devices_tab[0] else None)
            self._run_next_pending()
            return
        names = '、'.join(action.device_short_name(d) for d in to_bind)
        self.append_log(0, f'检测到 {len(devices)} 个在线模拟器，正在自动连接：{names}')
        assigned_tabs = set()
        for tid, serial in zip(free_tabs, to_bind):
            assigned_tabs.add(tid)
            self._attach_device(tid, serial)
        self._pending_detect = [tid for tid in self._pending_detect if tid not in assigned_tabs]
        self._run_next_pending()

    def _start_detection(self, thread_id):
        if self._detecting:
            # 多标签页并发检测排队：当前检测完成后自动开始
            if thread_id not in self._pending_detect:
                self._pending_detect.append(thread_id)
            self.append_log(thread_id, '正在检测模拟器 ADB，本标签页已排队，检测完成后自动开始…')
            return
        self._detecting = True
        if hasattr(self.tab[thread_id], 'label_device_badge'):
            self.tab[thread_id].label_device_badge.setText('● 检测中…')
        self.append_log(thread_id, '正在检测模拟器 ADB 设备…')
        self.detect_thread = AdbDetectThread(self)
        self.detect_thread.log.connect(partial(self.append_log, thread_id))
        self.detect_thread.done.connect(partial(self._on_devices_detected, thread_id))
        self.detect_thread.finished.connect(partial(self._on_detect_finished, self.detect_thread))
        self.detect_thread.start()

    def _on_detect_finished(self, thread):
        # 仅当仍是当前检测线程时清空引用（避免旧线程的finished晚于新检测启动）
        if getattr(self, 'detect_thread', None) is thread:
            self.detect_thread = None

    def _on_attach_finished(self, thread_id, thread):
        if self.attach_threads[thread_id] is thread:
            self.attach_threads[thread_id] = None

    def _run_next_pending(self):
        while self._pending_detect:
            tid = self._pending_detect.pop(0)
            if action.devices_tab[tid] is None and self.attach_threads[tid] is None:
                self._start_detection(tid)
                return

    def _attach_device(self, thread_id, serial):
        if self.attach_threads[thread_id] is not None:
            return
        # 绑定期间禁用重连按钮，避免"连接中再点一下"走断开分支与绑定线程互相覆盖状态
        page = self.tab[thread_id]
        page.pushButton_restart.setEnabled(False)
        if hasattr(page, 'label_device_badge'):
            page.label_device_badge.setText('● 连接中…')
        th = AdbAttachThread(serial, thread_id, self)
        self.attach_threads[thread_id] = th
        th.log.connect(partial(self.append_log, thread_id))
        th.done.connect(partial(self._on_attach_done, thread_id))
        th.finished.connect(partial(self._on_attach_finished, thread_id, th))
        th.start()

    def _on_devices_detected(self, thread_id, devices):
        self._detecting = False
        if not devices:
            self._set_tab_device_ui(thread_id, connected=False)
            self.append_log(thread_id, '未检测到模拟器 ADB 设备，请确认模拟器已启动并开启 ADB 调试')
            self._run_next_pending()
            return
        serial = self._choose_device(devices, thread_id)
        if not serial:
            self._set_tab_device_ui(thread_id, connected=False)
            self.append_log(thread_id, '已取消选择模拟器设备')
            self._run_next_pending()
            return
        self.append_log(thread_id, f'正在连接模拟器：{action.device_short_name(serial)}')
        self._attach_device(thread_id, serial)
        self._run_next_pending()

    def _choose_device(self, devices, thread_id=0):
        # 自定义深色网格选择弹窗（必须在主线程），带右上角关闭与底部「关闭」按钮
        dlg = QDialog(self)
        dlg.setWindowTitle(f'选择模拟器（设备{thread_id + 1}）')
        dlg.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, True)
        dlg.setMinimumWidth(340)
        layout = QVBoxLayout(dlg)
        layout.setContentsMargins(16, 16, 16, 14)
        layout.setSpacing(12)

        hint = QLabel(f'检测到 {len(devices)} 个在线模拟器，请选择要连接的设备：', dlg)
        hint.setStyleSheet('color: #cfd4e4; font-size: 13px; font-weight: 600;')
        layout.addWidget(hint)

        used = {dev: idx + 1 for idx, dev in enumerate(action.devices_tab) if dev is not None}
        chosen = {'serial': None}

        grid = QGridLayout()
        grid.setSpacing(8)
        cols = 2 if len(devices) > 4 else 1
        for idx, dev in enumerate(devices):
            name = action.device_short_name(dev)
            label = f'{name}  (设备{used[dev]}已用)' if dev in used else name
            btn = QPushButton(label, dlg)
            btn.setMinimumHeight(34)
            btn.setToolTip(f'设备标识：{dev}')
            btn.setStyleSheet(
                'QPushButton { text-align: center; padding: 6px 14px; font-weight: 600; }'
                + ('QPushButton { color: #8b90a6; border-color: #25283a; }' if dev in used else '')
            )
            btn.clicked.connect(lambda _=False, s=dev: (chosen.__setitem__('serial', s), dlg.accept()))
            grid.addWidget(btn, idx // cols, idx % cols)
        layout.addLayout(grid)

        footer = QHBoxLayout()
        footer.addStretch()
        btn_close = QPushButton('关闭', dlg)
        btn_close.clicked.connect(dlg.reject)
        footer.addWidget(btn_close)
        layout.addLayout(footer)

        _apply_windows_dark_titlebar(dlg)
        dlg.exec()
        return chosen['serial']

    def _on_attach_done(self, thread_id, ok):
        self.tab[thread_id].pushButton_restart.setEnabled(True)
        if ok:
            short = action.device_short_name(action.devices_tab[thread_id])
            self._set_tab_device_ui(thread_id, connected=True, short_name=short)
            self.append_log(thread_id, f'模拟器连接成功：{short}')
        else:
            self._set_tab_device_ui(thread_id, connected=False)
            self.append_log(thread_id, '模拟器 ADB 连接失败，请检查模拟器状态后重试')

    #------------------------------------------------------------
    # 任务列表/日志
    #------------------------------------------------------------
    # 选择脚本同时设置默认次数
    def click_list(self, thread_id):
        page = self.tab[thread_id]
        lineEdit = page.lineEdit
        listWidget = page.listWidget
        index = listWidget.currentRow()
        if 0 <= index < len(self.workers[thread_id].func):
            task_cfg = self.workers[thread_id].func[index]
            lineEdit.setText(str(task_cfg['count_default']))
            has_auto_grtp = 'auto_grtp_default' in task_cfg
            has_retreat = 'retreat_default' in task_cfg
            auto_grtp_on = True
            if hasattr(page, 'panel_k28_grtp'):
                page.panel_k28_grtp.setVisible(has_auto_grtp)
            if has_auto_grtp and hasattr(page, 'btn_k28_auto_grtp'):
                auto_grtp_on = page.btn_k28_auto_grtp.isChecked()
                page.btn_k28_auto_grtp.setText(
                    '● 开启 · 自动清突破' if auto_grtp_on else '○ 关闭 · 仅刷困28'
                )
            show_retreat = has_retreat and (not has_auto_grtp or auto_grtp_on)
            if hasattr(page, 'panel_retreat'):
                page.panel_retreat.setVisible(show_retreat)
            if show_retreat and hasattr(page, 'lineEdit_retreat') and not page.lineEdit_retreat.text().strip():
                page.lineEdit_retreat.setText(str(task_cfg['retreat_default']))

    # 自动显示最新日志
    def text_changed(self, thread_id):
        textBrowser = self.tab[thread_id].textBrowser
        scrollbar = textBrowser.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    # 开始/停止按键
    def start_stop(self, thread_id):
        listWidget = self.tab[thread_id].listWidget
        lineEdit = self.tab[thread_id].lineEdit
        pushButton_start = self.tab[thread_id].pushButton_start
        pushButton_restart = self.tab[thread_id].pushButton_restart
        if self.threads[thread_id] and self.isRunning[thread_id]:
            # stop running job
            pushButton_start.setText('正在停止…')
            pushButton_start.setEnabled(False)
            self.workers[thread_id].isRunning = False
            self.isRunning[thread_id] = False
        elif listWidget.selectedItems() and not self.isRunning[thread_id]:
            # 未绑定模拟器或绑定尚未完成时阻止启动
            if self.attach_threads[thread_id] is not None:
                self.append_log(thread_id, '正在连接模拟器，请稍候连接完成后再开始运行')
                return
            if action.devices_tab[thread_id] is None:
                if self._detecting:
                    self.append_log(thread_id, '正在自动检测模拟器，请稍候连接完成后再开始运行')
                else:
                    self.append_log(thread_id, '未连接模拟器设备，请先点击「连接 ADB」连接模拟器')
                return
            # 已选择脚本，开始运行
            self.append_log(thread_id, f'开始执行：{listWidget.currentItem().text()}')
            index = listWidget.currentRow()
            # 设置次数
            raw_cnt = lineEdit.text().strip()
            if raw_cnt != 'inf':
                try:
                    cishu_max = int(raw_cnt)
                except ValueError:
                    self.append_log(thread_id, '请输入数字（1-9999）或 inf')
                    return
                if cishu_max < 1 or cishu_max > 9999:
                    self.append_log(thread_id, '数字超出范围（1-9999）')
                    return
            else:
                cishu_max = float('inf')

            # 困28满票清突破开关 & 个人突破末个结界退战次数校验
            task_cfg = self.workers[thread_id].func[index] if 0 <= index < len(self.workers[thread_id].func) else {}
            page = self.tab[thread_id]
            has_auto_grtp = 'auto_grtp_default' in task_cfg
            auto_grtp = None
            if has_auto_grtp:
                auto_grtp = (page.btn_k28_auto_grtp.isChecked()
                             if hasattr(page, 'btn_k28_auto_grtp') else bool(task_cfg['auto_grtp_default']))
            retreat_cnt = None
            if 'retreat_default' in task_cfg and (not has_auto_grtp or auto_grtp):
                raw_ret = (page.lineEdit_retreat.text().strip()
                           if hasattr(page, 'lineEdit_retreat') else str(task_cfg['retreat_default']))
                try:
                    retreat_cnt = int(raw_ret)
                except ValueError:
                    self.append_log(thread_id, '退战次数请输入数字（0-99）')
                    return
                if retreat_cnt < 0 or retreat_cnt > 99:
                    self.append_log(thread_id, '退战次数超出范围（0-99）')
                    return

            if index == 0:
                # debug has to be on main thread
                self.screen_show(thread_id)
            else:
                # 新建线程
                self.t_start[thread_id] = time.time()
                self.threads[thread_id] = QThread()
                # 加载脚本和指定功能
                self.workers[thread_id] = game.Worker(thread_id)
                self.workers[thread_id].index = index
                self.workers[thread_id].cishu_max = cishu_max
                if auto_grtp is not None:
                    self.workers[thread_id].k28_auto_grtp = auto_grtp
                if retreat_cnt is not None:
                    self.workers[thread_id].grtp_retreat_count = retreat_cnt
                # 初始化线程任务
                self.workers[thread_id].moveToThread(self.threads[thread_id])
                self.threads[thread_id].started.connect(self.workers[thread_id].run)
                self.workers[thread_id].finished.connect(self.threads[thread_id].quit)
                self.workers[thread_id].finished.connect(self.workers[thread_id].deleteLater)
                self.threads[thread_id].finished.connect(partial(self.thread_finished, thread_id))
                self.workers[thread_id].progress.connect(self.update_text_browser)
                # 开始运行线程
                self.workers[thread_id].isRunning = True
                self.isRunning[thread_id] = True
                self.threads[thread_id].start()
                self._set_tab_running_ui(thread_id, True)
                pushButton_restart.setEnabled(False)
        elif not listWidget.selectedItems():
            # 没有选择任何脚本
            self.append_log(thread_id, '无效选项，请先在左侧选择功能')

    def thread_finished(self, thread_id):
        pushButton_start = self.tab[thread_id].pushButton_start
        pushButton_restart = self.tab[thread_id].pushButton_restart
        self.threads[thread_id].wait()  # Wait for thread to fully exit
        self.threads[thread_id].deleteLater()  # Schedule for deletion
        self.threads[thread_id] = None
        self.workers[thread_id].isRunning = False
        self.isRunning[thread_id] = False

        # 计时
        t_end = time.time()
        hours, rem = divmod(t_end - self.t_start[thread_id], 3600)
        minutes, seconds = divmod(rem, 60)
        self.append_log(thread_id, '运行时间：{:0>2}:{:0>2}:{:0>2}'.format(int(hours), int(minutes), int(seconds)))
        self.append_log(thread_id, '脚本已结束！')
        action.alarm(1)

        self._set_tab_running_ui(thread_id, False)
        pushButton_start.setEnabled(True)
        pushButton_restart.setEnabled(True)

    # 单次截图并按时间戳保存，返回 (QImage, w, h, filename, saved) 或 None
    def _capture_and_save(self, thread_id):
        from PyQt6.QtGui import QImage
        screen = action.screenshot(thread_id)
        if not isinstance(screen, np.ndarray):
            self.append_log(thread_id, '截图失败，请检查设备连接')
            return None
        h, w, ch = screen.shape
        self.append_log(thread_id, f'截图分辨率: {w}x{h}')
        image = QImage(screen.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
        data_dir = action.get_data_path()
        ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'screenshot_{ts}.png'
        save_path = os.path.join(data_dir, filename)
        if os.path.exists(save_path):
            ts_ms = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]
            filename = f'screenshot_{ts_ms}.png'
            save_path = os.path.join(data_dir, filename)
            seq = 1
            while os.path.exists(save_path):
                filename = f'screenshot_{ts_ms}_{seq}.png'
                save_path = os.path.join(data_dir, filename)
                seq += 1
        saved = image.save(save_path)
        if saved:
            self.append_log(thread_id, f'已保存截图到 {filename}')
        else:
            self.append_log(thread_id, '保存截图失败')
        return image, w, h, filename, saved

    # 屏幕截图和保存（支持弹窗内连续手动截图）
    def screen_show(self, thread_id):
        from PyQt6.QtGui import QKeySequence, QShortcut
        first = self._capture_and_save(thread_id)
        if first is None:
            return

        popup = QDialog(self)
        popup_layout = QVBoxLayout(popup)
        popup_layout.setContentsMargins(14, 14, 14, 14)
        popup_layout.setSpacing(10)

        popup_label = QLabel(popup)
        popup_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        popup_layout.addWidget(popup_label)

        footer = QHBoxLayout()
        footer.setSpacing(10)

        info_label = QLabel(popup)
        info_label.setStyleSheet('color: #8b90a6; font-size: 12px;')
        footer.addWidget(info_label, 1)

        btn_capture = QPushButton('再截一张 (Space)', popup)
        btn_capture.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_capture.setAutoDefault(False)
        btn_capture.setStyleSheet(
            'QPushButton {'
            '  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #cf3733, stop:1 #ea5c54);'
            '  color: #ffffff; border: 1px solid #ef746d; border-radius: 8px;'
            '  font-weight: 700; padding: 6px 16px;'
            '}'
            'QPushButton:hover {'
            '  background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #de433e, stop:1 #f26c65);'
            '  border-color: #f7928c;'
            '}'
            'QPushButton:pressed { background: #a82825; }'
            'QPushButton:disabled { background: #33292d; border-color: #42353b; color: #7d767e; }'
        )
        footer.addWidget(btn_capture)

        btn_close = QPushButton('关闭', popup)
        btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_close.setAutoDefault(False)
        btn_close.clicked.connect(popup.accept)
        footer.addWidget(btn_close)

        popup_layout.addLayout(footer)

        state = {'count': 0, 'size': None, 'busy': False}

        def apply_shot(res):
            image, w, h, filename, saved = res
            state['count'] += 1
            pix = QPixmap.fromImage(image)
            if w > 960:
                pix = pix.scaledToWidth(960, Qt.TransformationMode.SmoothTransformation)
            popup_label.setPixmap(pix)
            popup.setWindowTitle(f'{APP_TITLE} - 屏幕截图 ({w}x{h}) · 已截 {state["count"]} 张')
            save_hint = f'已保存至 {filename}' if saved else '保存截图失败'
            info_label.setStyleSheet(
                'color: #8b90a6; font-size: 12px;' if saved else 'color: #ff7582; font-size: 12px;'
            )
            info_label.setText(f'第 {state["count"]} 张   |   分辨率：{w} × {h}   |   {save_hint}')
            if state['size'] != (w, h):
                state['size'] = (w, h)
                popup.adjustSize()

        def capture_next():
            if state['busy']:
                return
            state['busy'] = True
            btn_capture.setEnabled(False)
            btn_capture.repaint()
            try:
                res = self._capture_and_save(thread_id)
                if res is not None:
                    apply_shot(res)
                else:
                    info_label.setStyleSheet('color: #ff7582; font-size: 12px;')
                    info_label.setText(f'已截 {state["count"]} 张   |   本次截图失败，请检查设备连接')
            finally:
                btn_capture.setEnabled(True)
                state['busy'] = False

        btn_capture.clicked.connect(capture_next)
        shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), popup)
        shortcut.activated.connect(capture_next)

        apply_shot(first)
        _apply_windows_dark_titlebar(popup)
        popup.exec()

    # 退出时停止所有任务线程，避免QThread销毁时崩溃
    def closeEvent(self, event):
        if hasattr(self, '_elapsed_timer'):
            self._elapsed_timer.stop()
        for i in range(self.nthread):
            if self.workers[i] is not None:
                self.workers[i].isRunning = False
        for t in [self.threads[i] for i in range(self.nthread)] + \
                 [self.attach_threads[i] for i in range(self.nthread)] + \
                 [getattr(self, 'detect_thread', None)]:
            if t is not None:
                try:
                    if t.isRunning():
                        t.wait(3000)
                except RuntimeError:
                    pass  # C++对象已销毁的悬空包装，忽略
        event.accept()


####################################################
if __name__ == '__main__':
    # 初始化设置
    base_path = action.get_base_path()
    config_path = os.path.join(base_path, 'config.ini')
    if os.path.exists(config_path):
        print("config.ini")
    else:
        print("未找到config.ini")
        print(os.getcwd())
        print("base_path:", base_path)
        sys.exit(1)
    config = configparser.ConfigParser(inline_comment_prefixes=';')
    config.sections()
    config.read(config_path)
    # inputs from terminal
    parser = argparse.ArgumentParser(description='Input parameters')
    parser.add_argument('-game', '--game', help='游戏名称')
    parser.add_argument('-debug', '--debug', type=int, help='Debug模式')
    args = parser.parse_args()
    # debug模式
    if config['general']['debug'].lower() in ['true', '1', 'yes'] or args.debug == 1:
        import faulthandler
        try:
            faulthandler.enable()
        except (ValueError, AttributeError, RuntimeError):
            pass  # stderr may be None in GUI mode
    # 游戏名
    game_name = config['general']['game']
    if args.game:
        game_name = args.game
    print('加载游戏脚本文件: ' + game_name)
    # add directory into module search list
    sys.path.insert(0, game_name)
    game = importlib.import_module(game_name)
    # 总设备数量
    nthread = int(config['general']['Nthread'])
    print('线程总数量：', nthread)
    # GUI
    app = QApplication(sys.argv)
    app.setStyleSheet(GLOBAL_QSS)  # 应用全局深色主题
    app.setWindowIcon(QIcon(os.path.join(base_path, 'icon.png')))  # 任务栏及弹窗图标
    window = MainWindow(nthread)
    window.show()
    # 检测系统
    print('操作系统: ' + sys.platform)

    sys.exit(app.exec())
