class QSSLoader:
    def __init__(self):
        pass
#极简 QSS 读取工具。`QSSLoader.read_qss_file()` 接收样式文件路径，按 UTF-8 读取并返回字符串。
#主窗口中调用它读取 `style.css`，再通过 `self.setStyleSheet()` 应用到 PyQt 界面。
    @staticmethod
    def read_qss_file(qss_file_name):
        with open(qss_file_name, 'r',  encoding='UTF-8') as file:
            return file.read()