import sys, cv2, os, time
import numpy as np
from PyQt5 import QtWidgets, uic
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from datetime import timedelta

class VideoWorker(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    
    def __init__(self):
        super().__init__()
        self.cap = None
        self.is_running = False
        self.filters = {"optical": False, "gray": False, "edges": False, "face": False, "blur": False, "text": False}
        self.custom_text = "Ramco"
        self.text_pos = [100, 100]
        self.text_speed = 5
        self.text_dir = [1, 1]
        self.video_speed = 1.0 
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        self.prev_gray = None
        self.hsv_mask = None
        self.fps = 30

    def apply_filters(self, frame):
        if self.filters["optical"]:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
                if self.hsv_mask is None or self.hsv_mask.shape[:2] != gray.shape:
                    self.hsv_mask = np.zeros_like(frame); self.hsv_mask[..., 1] = 255
                flow = cv2.calcOpticalFlowFarneback(self.prev_gray, gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
                mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])
                self.hsv_mask[..., 0] = ang * 180 / np.pi / 2
                self.hsv_mask[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX)
                frame = cv2.addWeighted(frame, 0.6, cv2.cvtColor(self.hsv_mask, cv2.COLOR_HSV2BGR), 0.4, 0)
            self.prev_gray = gray

        if self.filters["gray"]: frame = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        if self.filters["edges"]: frame = cv2.cvtColor(cv2.Canny(frame, 100, 200), cv2.COLOR_GRAY2BGR)
        
        if self.filters["face"] or self.filters["blur"]:
            faces = self.face_cascade.detectMultiScale(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 1.2, 5)
            for (x, y, w, h) in faces:
                if self.filters["blur"]: frame[y:y+h, x:x+w] = cv2.GaussianBlur(frame[y:y+h, x:x+w], (99, 99), 30)
                if self.filters["face"]: cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)

        if self.filters["text"]:
            font = cv2.FONT_HERSHEY_DUPLEX; font_scale = 1.2; thickness = 2
            (text_w, text_h), baseline = cv2.getTextSize(self.custom_text, font, font_scale, thickness)
            pos = tuple(self.text_pos)
            cv2.putText(frame, self.custom_text, pos, font, font_scale, (0, 0, 0), thickness+3)
            cv2.putText(frame, self.custom_text, pos, font, font_scale, (255, 255, 0), thickness)
            self.text_pos[0] += self.text_dir[0] * self.text_speed
            self.text_pos[1] += self.text_dir[1] * self.text_speed
            h, w = frame.shape[:2]
            if self.text_pos[0] <= 10 or self.text_pos[0] + text_w >= w - 10: self.text_dir[0] *= -1
            if self.text_pos[1] <= text_h + 10 or self.text_pos[1] >= h - 10: self.text_dir[1] *= -1
        return frame

    def run(self):
        while self.is_running and self.cap:
            ret, frame = self.cap.read()
            if not ret: break
            frame = self.apply_filters(frame)
            self.frame_ready.emit(frame)
            wait_time = max(0.001, (1.0 / self.fps) / self.video_speed)
            time.sleep(wait_time)

class SavingDialog(QtWidgets.QDialog):
    def __init__(self):
        super().__init__()
        uic.loadUi('ui/saving.ui', self)

class SuccessDialog(QtWidgets.QDialog):
    def __init__(self):
        super().__init__()
        uic.loadUi('ui/success.ui', self)
        self.btnOk.clicked.connect(self.accept)

class ExportDialog(QtWidgets.QDialog):
    def __init__(self):
        super().__init__()
        uic.loadUi('ui/export.ui', self)
        self.btnBrowse.clicked.connect(self.select_path)
        self.btnOk.clicked.connect(self.accept)
    def select_path(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Kaydet", "", "Video (*.mp4)")
        if p: self.editPath.setText(p)

class MainApp(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        uic.loadUi('ui/editor.ui', self)
        self.worker = VideoWorker()
        self.worker.frame_ready.connect(self.update_screen)
        self.setWindowTitle("EduVision - Open Source Video Editor")
        self.actionVideoYukle.triggered.connect(self.load_video)
        self.btnPlay.clicked.connect(self.toggle_play)
        self.btnCut.clicked.connect(self.handle_time_cut)
        self.btnAreaCut.clicked.connect(self.handle_area_cut)
        self.btnExport.clicked.connect(self.handle_export)
        self.btnSS.clicked.connect(self.take_ss)
        self.btnReverse.clicked.connect(self.save_reverse)
        
        self.editCustomText.textChanged.connect(lambda t: setattr(self.worker, 'custom_text', t))
        self.textSpeedSlider.valueChanged.connect(lambda v: setattr(self.worker, 'text_speed', v))
        self.videoSpeedSlider.valueChanged.connect(self.update_video_speed)
        
        self.checkOptical.stateChanged.connect(lambda v: self.set_f("optical", v))
        self.checkGray.stateChanged.connect(lambda v: self.set_f("gray", v))
        self.checkEdges.stateChanged.connect(lambda v: self.set_f("edges", v))
        self.checkFace.stateChanged.connect(lambda v: self.set_f("face", v))
        self.checkBlur.stateChanged.connect(lambda v: self.set_f("blur", v))
        self.checkText.stateChanged.connect(lambda v: self.set_f("text", v))
        
        self.video_path = None
        os.makedirs("exports", exist_ok=True)

    def set_f(self, k, v): self.worker.filters[k] = (v == Qt.Checked)
    
    def update_video_speed(self, value):
        self.worker.video_speed = value / 100.0
        self.l_v_speed.setText(f"VIDEO SPEED: {self.worker.video_speed:.2f}x")

    def load_video(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose", "", "Video (*.mp4 *.avi *.mov)")
        if p:
            self.video_path = p
            self.worker.cap = cv2.VideoCapture(p)
            self.fps = self.worker.cap.get(cv2.CAP_PROP_FPS)
            self.worker.fps = self.fps if self.fps > 0 else 30
            self.total_f = int(self.worker.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self.videoSlider.setMaximum(self.total_f)
            self.worker.is_running = True
            self.worker.start()
            self.btnPlay.setText("PAUSE")

    def show_success(self):
        dlg = SuccessDialog()
        dlg.exec_()

    def toggle_play(self):
        if not self.worker.cap: return
        self.worker.is_running = not self.worker.is_running
        self.btnPlay.setText("PAUSE" if self.worker.is_running else "PLAY")
        if self.worker.is_running: self.worker.start()

    def update_screen(self, frame):
        try:
            x1, y1 = int(self.editX1.text() or 0), int(self.editY1.text() or 0)
            x2, y2 = int(self.editX2.text() or frame.shape[1]), int(self.editY2.text() or frame.shape[0])
            if x2 > x1 and y2 > y1: frame = frame[y1:y2, x1:x2]
        except: pass
        h, w, ch = frame.shape
        qimg = QImage(frame.data, w, h, ch*w, QImage.Format_BGR888)
        self.videoDisplay.setPixmap(QPixmap.fromImage(qimg).scaled(self.videoDisplay.size(), Qt.KeepAspectRatio))
        curr = self.worker.cap.get(cv2.CAP_PROP_POS_FRAMES)
        self.videoSlider.setValue(int(curr))
        self.lblTime.setText(f"{str(timedelta(seconds=int(curr/self.fps)))} / {str(timedelta(seconds=int(self.total_f/self.fps)))}")

    def time_to_sec(self, s):
        try:
            h, m, sec = map(int, s.split(':'))
            return h*3600 + m*60 + sec
        except: return 0

    def handle_time_cut(self):
        if not self.video_path: return
        self.worker.is_running = False
        start, end = self.time_to_sec(self.editStart.text()), self.time_to_sec(self.editEnd.text())
        total_frames = int((end - start) * self.fps)
        
        saving_dlg = SavingDialog()
        saving_dlg.show()
        QtWidgets.QApplication.processEvents()
        
        cap = cv2.VideoCapture(self.video_path)
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        out = cv2.VideoWriter(f"exports/cut_{int(time.time())}.mp4", cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (int(cap.get(3)), int(cap.get(4))))
        
        i = 0
        while cap.isOpened() and cap.get(cv2.CAP_PROP_POS_MSEC) <= end * 1000:
            ret, frame = cap.read()
            if not ret: break
            out.write(frame)
            i += 1
            saving_dlg.progressBar.setValue(int((i / total_frames) * 100))
            QtWidgets.QApplication.processEvents()
            
        cap.release(); out.release()
        saving_dlg.close()
        self.show_success()

    def handle_area_cut(self):
        if not self.video_path: return
        self.worker.is_running = False
        try:
            x1, y1, x2, y2 = int(self.editX1.text()), int(self.editY1.text()), int(self.editX2.text()), int(self.editY2.text())
            saving_dlg = SavingDialog()
            saving_dlg.show()
            QtWidgets.QApplication.processEvents()
            
            cap = cv2.VideoCapture(self.video_path)
            out = cv2.VideoWriter(f"exports/area_{int(time.time())}.mp4", cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (x2-x1, y2-y1))
            
            i = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                out.write(frame[y1:y2, x1:x2])
                i += 1
                saving_dlg.progressBar.setValue(int((i / self.total_f) * 100))
                QtWidgets.QApplication.processEvents()
                
            cap.release(); out.release()
            saving_dlg.close()
            self.show_success()
        except: pass

    def handle_export(self):
        if not self.video_path: return
        self.worker.is_running = False
        dlg = ExportDialog()
        if dlg.exec_():
            out_p = dlg.editPath.text()
            saving_dlg = SavingDialog()
            saving_dlg.show()
            QtWidgets.QApplication.processEvents()
            
            cap = cv2.VideoCapture(self.video_path)
            out = cv2.VideoWriter(out_p, cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (int(cap.get(3)), int(cap.get(4))))
            
            i = 0
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                out.write(self.worker.apply_filters(frame))
                i += 1
                saving_dlg.progressBar.setValue(int((i / self.total_f) * 100))
                QtWidgets.QApplication.processEvents()
                
            cap.release(); out.release()
            saving_dlg.close()
            self.show_success()

    def take_ss(self):
        if self.worker.cap:
            _, frame = self.worker.cap.read()
            cv2.imwrite(f"exports/snap_{int(time.time())}.jpg", self.worker.apply_filters(frame))
            self.show_success()

    def save_reverse(self):
        if not self.video_path: return
        self.worker.is_running = False
        saving_dlg = SavingDialog()
        saving_dlg.show()
        QtWidgets.QApplication.processEvents()
        
        frames = []
        cap = cv2.VideoCapture(self.video_path)
        while True:
            ret, f = cap.read()
            if not ret: break
            frames.append(f)
        cap.release()
        
        if frames:
            out = cv2.VideoWriter(f"exports/rev_{int(time.time())}.mp4", cv2.VideoWriter_fourcc(*'mp4v'), self.fps, (int(frames[0].shape[1]), int(frames[0].shape[0])))
            for j, f in enumerate(reversed(frames)):
                out.write(f)
                saving_dlg.progressBar.setValue(int((j / len(frames)) * 100))
                QtWidgets.QApplication.processEvents()
            out.release()
            saving_dlg.close()
            self.show_success()

if __name__ == "__main__":
    app = QtWidgets.QApplication(sys.argv)
    window = MainApp()
    window.show()
    sys.exit(app.exec_())