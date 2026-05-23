import tkinter as tk
from tkinter import filedialog, ttk, messagebox, scrolledtext
import threading
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from deface.centerface import CenterFace
import onnxruntime as ort


def apply_mosaic(frame, x1, y1, x2, y2, mosaic_size):
    fh, fw = frame.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(fw, x2), min(fh, y2)

    roi = frame[y1:y2, x1:x2]
    h, w = roi.shape[:2]
    if h > 0 and w > 0:
        w_small = max(1, w // mosaic_size)
        h_small = max(1, h // mosaic_size)
        small = cv2.resize(roi, (w_small, h_small), interpolation=cv2.INTER_LINEAR)
        frame[y1:y2, x1:x2] = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
    return frame


class DefaceGUI:

    def __init__(self, root):
        self.root = root
        self.root.title("CEFIRE FP - Pixela cares de vídeos")
        self.root.geometry("650x660")
        self.root.resizable(True, True)
        self.processing = False
        self.stop_flag = False
        self._centerface = None
        self._build_ui()

    def _build_ui(self):
        # Input
        ttk.Label(self.root, text="Input Video:", font=("Arial", 10, "bold")).pack(anchor="w", padx=20, pady=(15, 0))
        frm_in = ttk.Frame(self.root)
        frm_in.pack(fill="x", padx=20, pady=4)
        self.input_var = tk.StringVar()
        ttk.Entry(frm_in, textvariable=self.input_var, font=("Arial", 9)).pack(side="left", fill="x", expand=True)
        ttk.Button(frm_in, text="Busca…", command=self._browse_input).pack(side="left", padx=(6, 0))

        # Output
        ttk.Label(self.root, text="Output Video:", font=("Arial", 10, "bold")).pack(anchor="w", padx=20, pady=(10, 0))
        frm_out = ttk.Frame(self.root)
        frm_out.pack(fill="x", padx=20, pady=4)
        self.output_var = tk.StringVar(value="output_anonymized.mp4")
        ttk.Entry(frm_out, textvariable=self.output_var, font=("Arial", 9)).pack(side="left", fill="x", expand=True)
        ttk.Button(frm_out, text="Auto", command=self._auto_output).pack(side="left", padx=(6, 0))

        ttk.Label(self.root, text="⚠️  Sino saps el que fas, no toques cap paràmetre dels que hi ha predefinits! Deixa'ls així i només selecciona el vídeo d'entrada i on vols el de sortida. Pots produir resultats inesperats si canvies els paràmetres sense saber el que fas.", 
                  foreground="gray", font=("Arial", 8), wraplength=600).pack(anchor="w", padx=20, pady=(6, 12))

        # Sliders
        frm_cfg = ttk.LabelFrame(self.root, text="Configuració", padding=12)
        frm_cfg.pack(fill="x", padx=20, pady=12)


        # Threshold
        ttk.Label(frm_cfg, text="Threshold:").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.threshold_var = tk.DoubleVar(value=0.2)
        ttk.Scale(frm_cfg, from_=0.1, to=0.9, variable=self.threshold_var, orient="horizontal", length=320,
                  command=lambda v: self.lbl_th.config(text=f"{float(v):.2f}")
                  ).grid(row=0, column=1, padx=10)
        self.lbl_th = ttk.Label(frm_cfg, text="0.20", width=5)
        self.lbl_th.grid(row=0, column=2)

        # Mosaic size
        ttk.Label(frm_cfg, text="Mosaic size:").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.mosaic_var = tk.IntVar(value=6)
        ttk.Scale(frm_cfg, from_=5, to=50, variable=self.mosaic_var, orient="horizontal", length=320,
                  command=lambda v: self.lbl_mo.config(text=str(int(float(v))))
                  ).grid(row=1, column=1, padx=10)
        self.lbl_mo = ttk.Label(frm_cfg, text="6", width=5)
        self.lbl_mo.grid(row=1, column=2)

        # ✅ NUEVO: Infer width (escala inferencia)
        ttk.Label(frm_cfg, text="Infer width px:").grid(row=2, column=0, sticky="w", padx=4, pady=4)
        self.infer_var = tk.IntVar(value=640)
        ttk.Scale(frm_cfg, from_=160, to=1280, variable=self.infer_var, orient="horizontal", length=320,
                  command=lambda v: self.lbl_inf.config(text=str(int(float(v))))
                  ).grid(row=2, column=1, padx=10)
        self.lbl_inf = ttk.Label(frm_cfg, text="640", width=5)
        self.lbl_inf.grid(row=2, column=2)
        ttk.Label(frm_cfg, text="⬅ ràpid / precís ➡", foreground="gray", font=("Arial", 8)
                  ).grid(row=3, column=1, sticky="w", padx=10)

        # ✅ NUEVO: Skip frames
        ttk.Label(frm_cfg, text="Detecta cada N frames:").grid(row=4, column=0, sticky="w", padx=4, pady=4)
        self.skip_var = tk.IntVar(value=1)
        ttk.Scale(frm_cfg, from_=1, to=10, variable=self.skip_var, orient="horizontal", length=320,
                  command=lambda v: self.lbl_sk.config(text=str(int(float(v))))
                  ).grid(row=4, column=1, padx=10)
        self.lbl_sk = ttk.Label(frm_cfg, text="1", width=5)
        self.lbl_sk.grid(row=4, column=2)
        ttk.Label(frm_cfg, text="1=màx qualitat / 10=màx velocitat", foreground="gray", font=("Arial", 8)
                  ).grid(row=5, column=1, sticky="w", padx=10)

        # Progreso
        frm_prog = ttk.LabelFrame(self.root, text="Progrés", padding=12)
        frm_prog.pack(fill="both", expand=True, padx=20, pady=4)

        self.progressbar = ttk.Progressbar(frm_prog, mode="determinate", length=580)
        self.progressbar.pack(fill="x", pady=(0, 8))

        self.lbl_status = ttk.Label(frm_prog, text="Listo", font=("Arial", 9, "italic"), foreground="gray")
        self.lbl_status.pack(anchor="w")

        self.log_box = scrolledtext.ScrolledText(frm_prog, height=7, state="disabled", font=("Consolas", 9))
        self.log_box.pack(fill="both", expand=True, pady=(6, 0))

        # Botones
        frm_btn = ttk.Frame(self.root)
        frm_btn.pack(pady=16)
        self.btn_run = ttk.Button(frm_btn, text="▶  PROCESSAR VIDEO", command=self._start)
        self.btn_run.pack(side="left", padx=8, ipadx=16, ipady=6)
        ttk.Button(frm_btn, text="Neteja log", command=self._clear_log).pack(side="left", padx=8)
        self.btn_stop = ttk.Button(frm_btn, text="■  CANCELAR", command=self._stop, state="disabled")
        self.btn_stop.pack(side="left", padx=8)



        # Menu
        menubar = tk.Menu(self.root)
        self.root.config(menu=menubar)
        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="Ajuda", menu=help_menu)
        help_menu.add_command(label="Sobre…", command=self._show_about)

    def _show_about(self):
        # cSpell:disable
        messagebox.showinfo("Sobre l'aplicació", "Pixela cares CEFIRE, és una ferramenta de codi obert per a pixelar cares en vídeos utilitzant el model CenterFace.\n\n Desenvolupat per Alfredo Vicente · Pixela cares de vídeos\n\nGitHub: https://github.com/arvicenteboix")
        # cSpell:enable

    # helpers
    def _browse_input(self):
        path = filedialog.askopenfilename(
            title="Seleccionar video",
            filetypes=[("Vídeos", "*.mp4 *.avi *.mov *.mkv *.wmv"), ("Todos", "*.*")]
        )
        if path:
            self.input_var.set(path)
            self._log(f"Seleccionado: {Path(path).name}")

    def _auto_output(self):
        src = self.input_var.get()
        if src:
            p = Path(src)
            self.output_var.set(str(p.parent / f"{p.stem}_anonymized{p.suffix}"))

    def _log(self, msg):
        self.root.after(0, self.__write_log, msg)

    def __write_log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_box.config(state="normal")
        self.log_box.insert(tk.END, f"[{ts}] {msg}\n")
        self.log_box.see(tk.END)
        self.log_box.config(state="disabled")

    def _clear_log(self):
        self.log_box.config(state="normal")
        self.log_box.delete(1.0, tk.END)
        self.log_box.config(state="disabled")

    def _set_status(self, msg):
        self.root.after(0, self.lbl_status.config, {"text": msg})

    def _set_progress(self, value):
        self.root.after(0, self.progressbar.config, {"value": value})

    # process
    def _start(self):
        if not self.input_var.get():
            messagebox.showerror("Error", "Selecciona un video de entrada.")
            return
        if self.processing:
            return

        self.processing = True
        self.stop_flag = False
        self.btn_run.config(state="disabled", text="⏳ Procesando…")
        self.btn_stop.config(state="normal")
        self.progressbar.config(value=0, mode="determinate")
        self._clear_log()
        self._set_status("Procesando…")

        threading.Thread(target=self._worker, daemon=True).start()


    def _worker(self):
        cap = None
        out = None
        tmp_path = None
        try:
            import tempfile
            import subprocess
            import imageio_ffmpeg  # Inclòs amb deface, no cal instal·lar res extra

            input_path  = str(Path(self.input_var.get()).resolve())
            output_raw  = self.output_var.get().strip() or "output_anonymized.mp4"
            output_path = str(Path(input_path).parent / Path(output_raw).name)

            # Fitxer temporal per al vídeo sense àudio
            tmp_path = str(Path(input_path).parent / "_tmp_no_audio.mp4")

            self._log(f"Obrint: {Path(input_path).name}")

            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                raise RuntimeError(f"No es pot obrir el vídeo: {input_path}")

            fps    = cap.get(cv2.CAP_PROP_FPS) or 25
            width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            self._log(f"Resolució: {width}x{height} | FPS: {fps:.1f} | Frames: {total}")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(tmp_path, fourcc, fps, (width, height))
            if not out.isOpened():
                raise RuntimeError(f"No es pot crear el vídeo de eixida: {tmp_path}")

            # Carregar model
            if self._centerface is None:
                providers = ort.get_available_providers()
                if "CUDAExecutionProvider" in providers:
                    self._log("🚀 GPU detectada → utilitzant CUDA")
                else:
                    self._log("⚠️  GPU no disponible → utilitzant CPU")
                self._centerface = CenterFace(in_shape=None, backend="auto")
                self._log("Model carregat ✅")

            threshold   = self.threshold_var.get()
            mosaic_size = max(1, self.mosaic_var.get())
            infer_width = max(160, self.infer_var.get())
            skip_n      = max(1, self.skip_var.get())
            frame_idx   = 0
            last_dets   = []
            prev_gray   = None

            scale   = infer_width / width
            infer_h = int(height * scale)

            self._log(f"Infer size: {infer_width}x{infer_h} | Skip: cada {skip_n} frames")

            while True:
                if self.stop_flag:
                    self._log("⏹ Cancel·lat per l'usuari")
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

                if frame_idx % skip_n == 0:
                    small   = cv2.resize(frame, (infer_width, infer_h))
                    dets, _ = self._centerface(small, threshold=threshold)
                    last_dets = []
                    for det in dets:
                        last_dets.append([
                            max(0,      int(det[0] / scale)),
                            max(0,      int(det[1] / scale)),
                            min(width,  int(det[2] / scale)),
                            min(height, int(det[3] / scale)),
                        ])
                elif last_dets and prev_gray is not None:
                    # Optical flow tracking
                    centers = []
                    for det in last_dets:
                        cx = (det[0] + det[2]) / 2.0
                        cy = (det[1] + det[3]) / 2.0
                        centers.append([[cx, cy]])

                    if centers:
                        p0 = np.array(centers, dtype=np.float32)
                        p1, st, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, p0, None, winSize=(15, 15), maxLevel=2, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

                        new_dets = []
                        for i, (det, is_found) in enumerate(zip(last_dets, st)):
                            if is_found[0]:
                                dx = p1[i][0][0] - p0[i][0][0]
                                dy = p1[i][0][1] - p0[i][0][1]
                                new_dets.append([
                                    int(det[0] + dx),
                                    int(det[1] + dy),
                                    int(det[2] + dx),
                                    int(det[3] + dy)
                                ])
                            else:
                                new_dets.append(det)
                        last_dets = new_dets

                prev_gray = curr_gray

                for x1, y1, x2, y2 in last_dets:
                    frame = apply_mosaic(frame, x1, y1, x2, y2, mosaic_size)

                out.write(frame)
                frame_idx += 1

                if total > 0 and frame_idx % 15 == 0:
                    pct = int(frame_idx / total * 100)
                    self._set_progress(pct)
                    self._set_status(f"Frame {frame_idx}/{total}  ({pct}%)")

            # Allibera recursos abans de ffmpeg
            cap.release()
            cap = None
            out.release()
            out = None

            if not self.stop_flag:
                # ✅ Fusiona àudio original + vídeo processat amb ffmpeg
                self._log("🔊 Afegint àudio original…")
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

                cmd = [
                    ffmpeg_exe,
                    "-y",                    # Sobreescriu sense preguntar
                    "-i", tmp_path,          # Vídeo processat (sense àudio)
                    "-i", input_path,        # Original (per agafar l'àudio)
                    "-c:v", "copy",          # Copia vídeo sense recodificar
                    "-c:a", "aac",           # Codifica àudio en AAC
                    "-map", "0:v:0",         # Pren vídeo del primer input
                    "-map", "1:a?",          # Pren àudio del segon input (? = opcional si no té àudio)
                    "-shortest",             # Talla al més curt
                    output_path
                ]

                result = subprocess.run(cmd, capture_output=True, text=True)

                if result.returncode != 0:
                    self._log(f"⚠️  ffmpeg error: {result.stderr[-300:]}")
                    # Fallback: usa el vídeo sense àudio
                    Path(tmp_path).rename(output_path)
                    self._log("⚠️  Guardat sense àudio (ffmpeg ha fallat)")
                else:
                    self._log("🔊 Àudio afegit correctament ✅")

                # Esborra temporal
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except Exception:
                    pass

                self._set_progress(100)
                self._log(f"✅ COMPLETAT → {output_path}")
                self._set_status("✅ Completat")
                self.root.after(0, messagebox.showinfo, "Èxit", f"Vídeo guardat!\n{output_path}")

        except Exception as exc:
            import traceback
            self._log(f"❌ ERROR: {exc}")
            self._log(traceback.format_exc())
            self._set_status("❌ Error")
        finally:
            if cap: cap.release()
            if out: out.release()
            # Neteja temporal si ha fallat
            if tmp_path:
                try:
                    Path(tmp_path).unlink(missing_ok=True)
                except Exception:
                    pass
            self.root.after(0, self._finish)



    def _stop(self):
        self.stop_flag = True
        self._log("Enviando señal de parada…")

    def _finish(self):
        self.processing = False
        self.stop_flag  = False
        self.btn_run.config(state="normal", text="▶  PROCESAR VIDEO")
        self.btn_stop.config(state="disabled")


if __name__ == "__main__":
    root = tk.Tk()
    DefaceGUI(root)
    root.mainloop()



'''
    def _worker(self):
        cap = None
        out = None
        try:
            input_path  = str(Path(self.input_var.get()).resolve())
            output_raw  = self.output_var.get().strip() or "output_anonymized.mp4"
            output_path = str(Path(input_path).parent / Path(output_raw).name)

            self._log(f"Obrint: {Path(input_path).name}")

            cap = cv2.VideoCapture(input_path)
            if not cap.isOpened():
                raise RuntimeError(f"No se puede abrir el vídeo: {input_path}")

            fps    = cap.get(cv2.CAP_PROP_FPS) or 25
            width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            self._log(f"Resolució: {width}x{height} | FPS: {fps:.1f} | Frames: {total}")

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            if not out.isOpened():
                raise RuntimeError(f"No se puede crear el vídeo de salida: {output_path}")

            # ✅ Cargar modelo (fix: backend siempre definido)
            if self._centerface is None:
                providers = ort.get_available_providers()
                if "CUDAExecutionProvider" in providers:
                    self._log("🚀 GPU detectada → utiltizant CUDA")
                else:
                    self._log("⚠️  GPU no disponible → utilitzant CPU")
                self._centerface = CenterFace(in_shape=None, backend="auto")
                self._log("Model carregat ✅")

            threshold   = self.threshold_var.get()
            mosaic_size = max(1, self.mosaic_var.get())
            infer_width = max(160, self.infer_var.get())   # ✅ ancho inferencia
            skip_n      = max(1, self.skip_var.get())       # ✅ cada N frames
            frame_idx   = 0
            last_dets   = []                                # ✅ reutiliza detecciones

            # Escala para inferencia
            scale       = infer_width / width
            infer_h     = int(height * scale)

            self._log(f"Infer size: {infer_width}x{infer_h} | Skip: cada {skip_n} frames")

            while True:
                if self.stop_flag:
                    self._log("⏹ Cancelado por el usuario")
                    break

                ret, frame = cap.read()
                if not ret:
                    break

                # ✅ Solo detecta cada skip_n frames
                if frame_idx % skip_n == 0:
                    small     = cv2.resize(frame, (infer_width, infer_h))
                    dets, _   = self._centerface(small, threshold=threshold)
                    # Escala coords de vuelta al tamaño original
                    last_dets = []
                    for det in dets:
                        last_dets.append((
                            max(0,      int(det[0] / scale)),
                            max(0,      int(det[1] / scale)),
                            min(width,  int(det[2] / scale)),
                            min(height, int(det[3] / scale)),
                        ))

                # Aplica mosaico con last_dets (detectadas o reutilizadas)
                for x1, y1, x2, y2 in last_dets:
                    frame = apply_mosaic(frame, x1, y1, x2, y2, mosaic_size)

                out.write(frame)
                frame_idx += 1

                if total > 0 and frame_idx % 15 == 0:
                    pct = int(frame_idx / total * 100)
                    self._set_progress(pct)
                    self._set_status(f"Frame {frame_idx}/{total}  ({pct}%)")

            if not self.stop_flag:
                self._set_progress(100)
                self._log(f"✅ COMPLETADO → {output_path}")
                self._set_status("✅ Completado")
                self.root.after(0, messagebox.showinfo, "Éxito", f"¡Vídeo guardado!\n{output_path}")

        except Exception as exc:
            import traceback
            self._log(f"❌ ERROR: {exc}")
            self._log(traceback.format_exc())
            self._set_status("❌ Error")
        finally:
            if cap: cap.release()
            if out: out.release()
            self.root.after(0, self._finish)
'''