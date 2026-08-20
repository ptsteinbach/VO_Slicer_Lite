import sys
import os
import time
import librosa
import numpy as np
import pandas as pd
import sounddevice as sd
import whisper
import soundfile as sf
import pyloudnorm as pyln
from concurrent.futures import ThreadPoolExecutor
from fuzzywuzzy import fuzz
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QProgressBar, QMessageBox,
    QTabWidget, QScrollArea, QCheckBox, QFileDialog, QComboBox
)
from PyQt6.QtCore import Qt, pyqtSignal, QThread, QRect, QPoint
from PyQt6.QtGui import QPainter, QPen, QColor, QFont


# --- Global Crash Guard ---
def exception_hook(exctype, value, tb):
    import traceback
    error_msg = "".join(traceback.format_exception(exctype, value, tb))
    print(f"\nCRITICAL ERROR:\n{error_msg}")
    try:
        with open("vo_slicer_error.log", "w", encoding="utf-8") as f:
            f.write(error_msg)
    except Exception:
        pass
    sys.exit(1)


sys.excepthook = exception_hook


class LargeDropZone(QFrame):
    filesDropped = pyqtSignal(list)

    def __init__(self, title, extension):
        super().__init__()
        self.setAcceptDrops(True)
        self.extension = extension
        self.setMinimumHeight(120)
        self.setStyleSheet("QFrame { border: 2px dashed #555; border-radius: 12px; background: #1a1a1a; }")
        layout = QVBoxLayout(self)
        self.label = QLabel(title)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.label.setStyleSheet("font-weight: bold; color: #888;")
        layout.addWidget(self.label)

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.accept()
            self.setStyleSheet("QFrame { border: 2px solid #00ffcc; background: #1e2a26; }")

    def dropEvent(self, e):
        urls = e.mimeData().urls()
        files = [u.toLocalFile() for u in urls]
        valid = [f for f in files if f.lower().endswith(self.extension)]
        if valid:
            self.setStyleSheet("QFrame { border: 2px solid #00ffcc; background: #002211; }")
            self.label.setText(f"✓ {len(valid)} {self.extension.upper()} LOADED")
            self.filesDropped.emit(valid)


class PowerScanner(QThread):
    prog = pyqtSignal(int, str)
    fin = pyqtSignal(dict)

    def __init__(self, files, csv):
        super().__init__()
        self.files, self.csv = files, csv

    def get_expected_duration(self, text):
        t = str(text).strip()
        if not t:
            return 0.0

        letters_only = "".join(ch for ch in t if ch.isalpha())
        word_count = len(t.split())
        if len(letters_only) <= 3 and word_count <= 1:
            return 0.35  # "No" / "Yes" etc.

        base = len(t) / 14.5
        pause = (
            (t.count(",") * 0.20) +
            (t.count(".") * 0.55) +
            (t.count("!") * 0.45) +
            (t.count("?") * 0.45) +
            (t.count(";") * 0.35) +
            (t.count(":") * 0.35)
        )
        return float(max(0.45, base + pause))

    def calculate_temporal_score(self, actual, expected):
        if expected <= 0:
            return 0.5
        ratio = actual / expected
        if 0.75 <= ratio <= 1.35:
            return 1.0
        return max(0.05, 1.0 - abs(1.0 - ratio) * 0.75)

    # --- Split into candidate intervals (parametrized for multi-pass) ---
    def process_file(self, f, top_db_main):
        y, sr = librosa.load(f, sr=16000)
        intervals = librosa.effects.split(y, top_db=top_db_main, frame_length=32768, hop_length=8192)

        chunks = []
        pad = int(0.08 * sr)  # keep your tightened pad

        for s, e in intervals:
            sp, ep = max(0, s - pad), min(len(y), e + pad)
            chunks.append({
                "path": os.path.abspath(f),
                "s": sp,
                "e": ep,
                "sr": sr,
                "core_s": s,
                "core_e": e,
                "audio": y[sp:ep]
            })
        return chunks

    # --- Period-line refinement: choose best TWO-cluster pair (parametrized top_db + weights) ---
    def _refine_period_line_by_clusters(self, model, chunk_audio_16k, script_line, cluster_top_db, w_acoustic, w_temporal):
        y = chunk_audio_16k
        if y is None or len(y) < 1600:
            return None

        clusters = librosa.effects.split(
            y,
            top_db=cluster_top_db,
            frame_length=4096,
            hop_length=1024
        )

        if clusters is None or len(clusters) <= 2:
            return None

        dur = len(y) / 16000.0
        expected = self.get_expected_duration(script_line)
        best = None

        for i in range(len(clusters) - 1):
            s1, e1 = clusters[i]
            s2, e2 = clusters[i + 1]

            pad = int(0.04 * 16000)  # keep your reduced refine pad
            sp = max(0, s1 - pad)
            ep = min(len(y), e2 + pad)

            seg = y[sp:ep]
            if len(seg) < 1600:
                continue

            r = model.transcribe(seg, fp16=False)
            txt = (r.get("text") or "").strip()
            if not txt:
                continue

            seg_dur = (ep - sp) / 16000.0

            acoustic = fuzz.ratio(txt.lower(), str(script_line).lower()) / 100.0
            if acoustic < 0.70:
                continue

            temporal = self.calculate_temporal_score(seg_dur, expected)
            composite = (acoustic * w_acoustic) + (temporal * w_temporal)

            if expected > 0:
                if seg_dur < expected * 0.70:
                    composite *= 0.90
                elif seg_dur > expected * 1.60:
                    composite *= 0.85

            if best is None or composite > best[3]:
                s_pct = (sp / 16000.0) / max(0.001, dur)
                e_pct = (ep / 16000.0) / max(0.001, dur)
                best = (float(s_pct), float(e_pct), txt, float(composite))

        return best

    def _missing_line_indices(self, mapped):
        missing = []
        for i in range(len(self.csv)):
            if not mapped.get(i):
                missing.append(i)
        return missing

    def _run_pass(self, model, mapped, pass_name, top_db_main, cluster_top_db, w_acoustic, w_temporal, only_lines):
        # Build chunks for this pass
        all_chunks = []
        with ThreadPoolExecutor() as ex:
            # keep threading identical style, just with param
            results = list(ex.map(lambda fp: self.process_file(fp, top_db_main), self.files))
            for r in results:
                all_chunks.extend(r)

        if not all_chunks:
            return

        # determinism for adjacency / selection
        all_chunks.sort(key=lambda c: (c["path"], c["s"]))

        n = len(all_chunks)
        for idx, c in enumerate(all_chunks):
            self.prog.emit(int(((idx + 1) / max(1, n)) * 100), f"{pass_name}...")

            res = model.transcribe(c["audio"], fp16=False)
            text = (res.get("text") or "").strip()
            if not text:
                continue

            actual_dur = (c["e"] - c["s"]) / 16000.0

            best_composite, best_i = 0.0, -1

            # search only among requested line indices
            for l_i in only_lines:
                script = str(self.csv[l_i][0])

                acoustic = fuzz.ratio(text.lower(), script.lower()) / 100.0
                if acoustic < 0.70:
                    continue

                expected = self.get_expected_duration(script)
                temporal = self.calculate_temporal_score(actual_dur, expected)
                composite = (acoustic * w_acoustic) + (temporal * w_temporal)

                # tiny-line guard (same as before)
                if expected <= 0.6 and actual_dur > 1.4:
                    continue

                if composite > best_composite:
                    best_composite = composite
                    best_i = l_i

            if best_i == -1 or best_composite <= 0.65:
                continue

            script_line = str(self.csv[best_i][0])

            refined = None
            if "." in script_line:
                refined = self._refine_period_line_by_clusters(
                    model, c["audio"], script_line, cluster_top_db, w_acoustic, w_temporal
                )

            if refined is not None:
                s_pct, e_pct, refined_text, _ = refined
                c2 = dict(c)
                c2.update({
                    "transcript": refined_text,
                    "keeper": False,
                    "s_pct": float(max(0.0, min(1.0, s_pct))),
                    "e_pct": float(max(0.0, min(1.0, e_pct))),
                })
                mapped[best_i].append(c2)
                continue

            dur = (c["e"] - c["s"]) / 16000.0
            c2 = dict(c)
            c2.update({
                "transcript": text,
                "keeper": False,
                "s_pct": ((c["core_s"] - c["s"]) / 16000.0) / max(0.001, dur),
                "e_pct": ((c["core_e"] - c["s"]) / 16000.0) / max(0.001, dur)
            })
            mapped[best_i].append(c2)

    def run(self):
        model = whisper.load_model("base")
        mapped = {i: [] for i in range(len(self.csv))}

        # PASS 1: your current tuned settings (good boundaries + decent recall)
        all_lines = list(range(len(self.csv)))
        self._run_pass(
            model=model,
            mapped=mapped,
            pass_name="Pass 1/3 (Primary)",
            top_db_main=28,
            cluster_top_db=34,
            w_acoustic=0.65,
            w_temporal=0.35,
            only_lines=all_lines
        )

        missing = self._missing_line_indices(mapped)
        if missing:
            # PASS 2: only missing lines, a bit more aggressive splitting
            self._run_pass(
                model=model,
                mapped=mapped,
                pass_name="Pass 2/3 (Missing Lines)",
                top_db_main=24,
                cluster_top_db=32,
                w_acoustic=0.65,
                w_temporal=0.35,
                only_lines=missing
            )

        missing = self._missing_line_indices(mapped)
        if missing:
            # PASS 3: only missing lines, MOST aggressive split + requested 75/25 weighting
            self._run_pass(
                model=model,
                mapped=mapped,
                pass_name="Pass 3/3 (Recovery 75/25)",
                top_db_main=20,
                cluster_top_db=30,
                w_acoustic=0.75,
                w_temporal=0.25,
                only_lines=missing
            )

        self.fin.emit(mapped)


class WaveformWidget(QWidget):
    selectionChanged = pyqtSignal(float, float)

    def __init__(self, y, g_max, s, e, filename=""):
        super().__init__()
        self.y, self.g_max, self.sp, self.ep, self.fn = y, max(0.01, g_max), s, e, filename
        self.is_drag = False
        self.setMinimumHeight(130)

    def paintEvent(self, ev):
        p = QPainter(self)
        w, h, mid = self.width(), self.height(), self.height() / 2
        p.fillRect(self.rect(), QColor(20, 20, 21))
        p.fillRect(QRect(int(self.sp * w), 0, int((self.ep - self.sp) * w), h), QColor(0, 255, 204, 30))
        p.setPen(QPen(QColor(0, 255, 204), 1))

        if self.y is not None and len(self.y) > 0:
            step = max(1, len(self.y) // max(1, w))
            scale = (mid / self.g_max) * 2.8
            for x in range(w):
                idx = x * step
                if idx < len(self.y):
                    val = max(-mid, min(mid, self.y[idx] * scale))
                    p.drawLine(x, int(mid - val), x, int(mid + val))

        if self.fn:
            p.setPen(QColor(255, 255, 255, 120))
            p.setFont(QFont("Segoe UI", 8))
            p.drawText(self.rect().adjusted(0, 5, -10, 0),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop, self.fn)

    def mousePressEvent(self, e):
        self.is_drag = True
        self.sp = self.ep = e.position().x() / max(1, self.width())
        self.update()

    def mouseMoveEvent(self, e):
        if self.is_drag:
            self.ep = max(0.0, min(1.0, e.position().x() / max(1, self.width())))
            self.update()

    def mouseReleaseEvent(self, e):
        self.is_drag = False
        self.selectionChanged.emit(min(self.sp, self.ep), max(self.sp, self.ep))


class TakeTrack(QFrame):
    hovered = pyqtSignal(object)
    compRequested = pyqtSignal(object)
    deleteRequested = pyqtSignal(object)

    def __init__(self, data, g_max, take_idx, parent_app, is_comp=False):
        super().__init__()
        self.data, self.parent_app, self.is_comp = data, parent_app, is_comp
        self.setFixedHeight(180)
        self.setMouseTracking(True)

        main_layout = QVBoxLayout(self)
        upper_row = QHBoxLayout()
        info_col = QVBoxLayout()

        title = QLabel("COMP LANE" if is_comp else f"Take {chr(65 + take_idx)}")
        title.setStyleSheet("color: white; font-weight: bold;")

        self.chk = QCheckBox("Use Sel")
        self.chk.setChecked(data.get("keeper", False))
        self.chk.stateChanged.connect(lambda s: [self.data.update({"keeper": bool(s)}), self.parent_app.refresh_sanity()])

        info_col.addWidget(title)
        info_col.addWidget(self.chk)

        if is_comp:
            btn_play_comp = QPushButton("PLAY")
            btn_play_comp.setFixedWidth(50)
            btn_play_comp.setStyleSheet("font-size: 10px; background: #333;")
            btn_play_comp.clicked.connect(lambda: self.parent_app.play_segment(self.data, is_comp=True))
            info_col.addWidget(btn_play_comp)

        info_col.addStretch()
        upper_row.addLayout(info_col)

        try:
            fn = os.path.basename(data["path"]) if "path" in data else ""
            if is_comp:
                y_f = data.get("comp_y", np.zeros(100))
            else:
                dur = (data["e"] - data["s"]) / data["sr"]
                y_f, _ = librosa.load(data["path"], sr=8000, offset=data["s"] / data["sr"], duration=dur)
            self.wave = WaveformWidget(
                y_f,
                (1.0 if is_comp else g_max),
                (0 if is_comp else data.get("s_pct", 0.0)),
                (1 if is_comp else data.get("e_pct", 1.0)),
                filename=fn
            )
        except Exception:
            self.wave = WaveformWidget(np.zeros(100), 1.0, 0, 1)

        self.wave.selectionChanged.connect(lambda s, e: [self.data.update({"s_pct": s, "e_pct": e}), self.parent_app.refresh_sanity()])
        upper_row.addWidget(self.wave, stretch=1)
        main_layout.addLayout(upper_row)

        self.ctrl_row = QHBoxLayout()
        if not is_comp:
            for txt, shift in [("< 1s", -1.0), ("> 1s", 1.0)]:
                b = QPushButton(txt)
                b.setFixedWidth(42)
                b.setStyleSheet("font-size: 8px;")
                b.clicked.connect(lambda _, s=shift: self.nudge_audio("s", s))
                self.ctrl_row.addWidget(b)

            self.ctrl_row.addStretch()
            btn_p = QPushButton("PUSH TO COMP")
            btn_p.setFixedWidth(120)
            btn_p.clicked.connect(lambda: self.compRequested.emit(self.data))
            self.ctrl_row.addWidget(btn_p)

            btn_del = QPushButton("DEL")
            btn_del.setFixedWidth(42)
            btn_del.setStyleSheet("background: #552222;")
            btn_del.clicked.connect(lambda: self.deleteRequested.emit(self.data))
            self.ctrl_row.addWidget(btn_del)
            self.ctrl_row.addStretch()

            for txt, shift in [("< 1s", -1.0), ("> 1s", 1.0)]:
                b = QPushButton(txt)
                b.setFixedWidth(42)
                b.setStyleSheet("font-size: 8px;")
                b.clicked.connect(lambda _, s=shift: self.nudge_audio("e", s))
                self.ctrl_row.addWidget(b)
        else:
            btn_c = QPushButton("CLEAR COMP")
            btn_c.clicked.connect(self.parent_app.clear_comp)
            self.ctrl_row.addStretch()
            self.ctrl_row.addWidget(btn_c)
            self.ctrl_row.addStretch()

        main_layout.addLayout(self.ctrl_row)

    def nudge_audio(self, edge, seconds):
        shift = int(seconds * self.data["sr"])
        if edge == "s":
            self.data["s"] = max(0, self.data["s"] + shift)
        else:
            self.data["e"] = self.data["e"] + shift
        self.parent_app.render_tracks()

    def enterEvent(self, e):
        self.setStyleSheet("QFrame { background: #2d2d30; border: 1px solid #00ffcc; margin: 2px; }")
        self.hovered.emit(self)

    def leaveEvent(self, e):
        self.setStyleSheet("QFrame { background: #252526; border: 1px solid #444; margin: 2px; }")
        self.hovered.emit(None)


class VOSlicerLite(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VO Slicer Pro - v9.2.1 Temporal TRM (3-Pass)")
        self.resize(1200, 950)

        self.csv, self.audio, self.mapped, self.idx, self.h_t, self.comp_data = [], [], {}, 0, None, {}
        self.init_ui()
        self.setStyleSheet(
            "QMainWindow, QWidget { background: #121212; color: white; font-family: 'Segoe UI'; } "
            "QPushButton { background: #333; padding: 5px; border-radius: 4px; }"
        )

    def init_ui(self):
        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        # --- Tab 1: Import ---
        t1 = QWidget()
        l1 = QVBoxLayout(t1)

        self.dz_csv = LargeDropZone("DROP CSV", ".csv")
        self.dz_wav = LargeDropZone("DROP WAVS", ".wav")

        self.dz_csv.filesDropped.connect(lambda f: setattr(self, "csv", pd.read_csv(f[0], encoding="cp1252").iloc[:, [4, 6]].values.tolist()))
        self.dz_wav.filesDropped.connect(lambda f: self.audio.extend(f))

        self.pbar = QProgressBar()
        self.lbl_st = QLabel("Awaiting...")

        btn_s = QPushButton("RUN HYBRID SCAN")
        btn_s.clicked.connect(self.do_scan)

        l1.addWidget(self.dz_csv)
        l1.addWidget(self.dz_wav)
        l1.addWidget(self.lbl_st)
        l1.addWidget(self.pbar)
        l1.addWidget(btn_s)
        self.tabs.addTab(t1, "1. Import")

        # --- Tab 2: Selects ---
        t2 = QWidget()
        l2 = QVBoxLayout(t2)

        nav = QHBoxLayout()
        b_p, b_n = QPushButton("<"), QPushButton(">")

        self.l_i = QLabel("0/0")
        nav.addWidget(b_p)
        nav.addStretch()
        nav.addWidget(self.l_i)
        nav.addStretch()
        nav.addWidget(b_n)

        self.lbl_s = QLabel("...")
        self.lbl_s.setWordWrap(True)
        self.lbl_s.setStyleSheet("color: #00ffcc; font-size: 19px; padding: 15px; background: #000; border-radius: 8px;")

        self.chk_comp = QCheckBox("Show Comp Lane")
        self.chk_comp.setChecked(True)

        self.scroll = QScrollArea()
        self.cont = QWidget()
        self.tl = QVBoxLayout(self.cont)
        self.scroll.setWidgetResizable(True)
        self.scroll.setWidget(self.cont)

        self.comp_frame = QFrame()
        self.comp_frame.setStyleSheet("background: #000; border-top: 2px solid #00ffcc;")
        self.comp_layout = QVBoxLayout(self.comp_frame)

        self.chk_comp.stateChanged.connect(lambda s: self.comp_frame.setVisible(bool(s)))
        b_p.clicked.connect(lambda: self.move(-1))
        b_n.clicked.connect(lambda: self.move(1))

        l2.addLayout(nav)
        l2.addWidget(self.lbl_s)
        l2.addWidget(self.chk_comp)
        l2.addWidget(self.scroll)
        l2.addWidget(self.comp_frame)
        self.tabs.addTab(t2, "2. Selects")

        # --- Tab 3: Export ---
        t3 = QWidget()
        l3 = QVBoxLayout(t3)

        self.chk_norm = QCheckBox("Enable Normalization")
        self.chk_norm.setChecked(True)

        self.exp_st = QLabel("Ready")
        self.exp_pbar = QProgressBar()
        self.exp_pbar.setVisible(False)

        self.sl = QVBoxLayout()
        sc = QScrollArea()
        sw = QWidget()
        sw.setLayout(self.sl)
        sc.setWidgetResizable(True)
        sc.setWidget(sw)

        btn_exp = QPushButton("START EXPORT")
        btn_exp.clicked.connect(self.do_export_pro)

        l3.addWidget(sc)
        l3.addWidget(self.exp_st)
        l3.addWidget(self.exp_pbar)
        l3.addWidget(btn_exp)
        self.tabs.addTab(t3, "3. Export")

    def do_scan(self):
        if not self.audio or not self.csv:
            return
        self.sc = PowerScanner(self.audio, self.csv)
        self.sc.prog.connect(lambda v, t: [self.pbar.setValue(v), self.lbl_st.setText(t)])
        self.sc.fin.connect(self.on_fin)
        self.sc.start()

    def on_fin(self, res):
        self.mapped = res
        self.render_tracks()
        self.refresh_sanity()
        self.tabs.setCurrentIndex(1)

    def move(self, d):
        self.idx = max(0, min(len(self.csv) - 1, self.idx + d))
        self.render_tracks()

    def delete_take(self, d):
        if self.idx in self.mapped:
            self.mapped[self.idx] = [t for t in self.mapped[self.idx] if t != d]
        self.render_tracks()
        self.refresh_sanity()

    def render_tracks(self):
        for layout in [self.tl, self.comp_layout]:
            while layout.count():
                w = layout.takeAt(0).widget()
                if w:
                    w.deleteLater()

        if not self.mapped:
            return

        takes = self.mapped.get(self.idx, [])
        l_max = 0.01
        if takes:
            l_max = max([np.max(np.abs(t["audio"])) for t in takes if len(t["audio"]) > 0] + [0.01])

        self.l_i.setText(f"Line {self.idx + 1}/{len(self.csv)}")
        self.lbl_s.setText(self.csv[self.idx][0])

        for i, t in enumerate(takes):
            tw = TakeTrack(t, l_max, i, self)
            tw.compRequested.connect(self.add_to_comp)
            tw.deleteRequested.connect(self.delete_take)
            tw.hovered.connect(lambda tr: setattr(self, "h_t", tr))
            self.tl.addWidget(tw)

        comp_take = self.comp_data.get(self.idx, {"comp_y": np.zeros(100), "sr": 48000, "keeper": False})
        self.comp_layout.addWidget(TakeTrack(comp_take, 1.0, 0, self, is_comp=True))

    def add_to_comp(self, d):
        osr = librosa.get_samplerate(d["path"])
        dur = (d["e"] - d["s"]) / d["sr"]
        y, _ = librosa.load(
            d["path"],
            sr=osr,
            offset=(d["s"] / d["sr"]) + (d["s_pct"] * dur),
            duration=max(0.1, (d["e_pct"] - d["s_pct"]) * dur),
        )

        curr = self.comp_data.get(self.idx, {"comp_y": np.array([]), "sr": osr, "keeper": True})
        if len(curr["comp_y"]) > 0:
            fl = int(0.025 * osr)
            fo, fi = np.linspace(1.0, 0.0, fl), np.linspace(0.0, 1.0, fl)
            curr["comp_y"][-fl:] *= fo
            y[:fl] *= fi
            curr["comp_y"] = np.concatenate([curr["comp_y"][:-fl], curr["comp_y"][-fl:] + y[:fl], y[fl:]])
        else:
            curr["comp_y"] = y

        self.comp_data[self.idx] = curr
        self.render_tracks()
        self.refresh_sanity()

    def clear_comp(self):
        self.comp_data[self.idx] = {"comp_y": np.array([]), "sr": 48000, "keeper": False}
        self.render_tracks()
        self.refresh_sanity()

    def refresh_sanity(self):
        while self.sl.count():
            w = self.sl.takeAt(0).widget()
            if w:
                w.deleteLater()

        for i, line in enumerate(self.csv):
            if any(t.get("keeper", False) for t in self.mapped.get(i, [])) or self.comp_data.get(i, {}).get("keeper"):
                f = QFrame()
                f.setStyleSheet("background: #113311; margin: 4px;")
                fl = QVBoxLayout(f)
                fl.addWidget(QLabel(line[0]))
                self.sl.addWidget(f)

    def play_segment(self, d, is_comp=False):
        if is_comp:
            sd.stop()
            sd.play(d.get("comp_y", np.zeros(1)), int(d.get("sr", 48000)))
        else:
            osr = librosa.get_samplerate(d["path"])
            dur = (d["e"] - d["s"]) / d["sr"]
            y, _ = librosa.load(
                d["path"],
                sr=osr,
                offset=(d["s"] / d["sr"]) + (d["s_pct"] * dur),
                duration=max(0.1, (d["e_pct"] - d["s_pct"]) * dur),
            )
            sd.stop()
            sd.play(y, osr)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key.Key_Space and self.h_t:
            self.play_segment(self.h_t.data, self.h_t.is_comp)

    def do_export_pro(self):
        out = QFileDialog.getExistingDirectory(self, "Export Folder")
        if not out:
            return

        self.exp_pbar.setVisible(True)
        meter = pyln.Meter(48000)

        gl = -100.0
        el = []

        for i, takes in self.mapped.items():
            comp = self.comp_data.get(i, {"keeper": False})
            if comp.get("keeper") and len(comp.get("comp_y", np.array([]))) > 0:
                l = meter.integrated_loudness(comp["comp_y"])
                gl = max(gl, l)
                el.append(("comp", i, comp))
            else:
                for t in [tk for tk in takes if tk.get("keeper")]:
                    osr = librosa.get_samplerate(t["path"])
                    dur = (t["e"] - t["s"]) / t["sr"]
                    y, _ = librosa.load(
                        t["path"],
                        sr=48000,
                        offset=(t["s"] / t["sr"]) + (t["s_pct"] * dur),
                        duration=max(0.1, (t["e_pct"] - t["s_pct"]) * dur),
                    )
                    l = meter.integrated_loudness(y)
                    gl = max(gl, l)
                    el.append(("take", i, t, y))

        gain = -17.0 - gl if self.chk_norm.isChecked() and gl > -100 else 0.0

        for item in el:
            fn = os.path.splitext(str(self.csv[item[1]][1]).strip())[0] + ".wav"
            audio = item[2]["comp_y"] if item[0] == "comp" else item[3]
            sr = item[2]["sr"] if item[0] == "comp" else 48000
            if self.chk_norm.isChecked():
                audio = audio * (10 ** (gain / 20))
            sf.write(os.path.join(out, fn), audio, int(sr), subtype="PCM_24")

        QMessageBox.information(self, "Success", f"Anchor: {gl:.2f} LUFS\nGain: {gain:+.2f} dB")
        self.exp_pbar.setVisible(False)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    ex = VOSlicerLite()
    ex.show()
    sys.exit(app.exec())
