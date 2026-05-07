"""
Visor en tiempo real - Rigol MSO5204
-------------------------------------
Lee continuamente la forma de onda del CH1 y la dibuja en pantalla.
Aplica un filtrado paso-alto + notch para eliminar el 50 Hz y armónicos,
de modo que la señal del PVDF se vea limpia.

Uso:
    python visor_realtime.py

Para parar: cierra la ventana o pulsa Ctrl+C en la terminal.
"""

import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import pyvisa
import time
from datetime import datetime
from scipy import signal


# ------------------------- CONFIGURACIÓN -------------------------
VISA_ADDR   = "USB0::0x1AB1::0x0515::MS5A260300180::INSTR"
CANAL       = "CHAN1"        # canal a visualizar
N_PUNTOS    = 1000           # nº de puntos por captura (modo NORM = pantalla)
TIMEOUT_MS  = 5000
INTERVALO_S = 0.05           # pausa entre refrescos (≈ 20 FPS máx)
YLIM        = (-1.0, 1.0)    # límites fijos del eje Y en voltios (ajusta según tu señal)
DURACION_GRABACION_S = 5.0   # segundos que dura cada grabación

# --- Filtrado ---
APLICAR_FILTRO    = True     # poner False para ver señal cruda
F_CORTE_PASO_ALTO = 200      # Hz - elimina 50 Hz y deriva piroeléctrica
ORDEN_PASO_ALTO   = 4
NOTCH_FRECS_HZ    = (50, 100, 150, 200)  # red eléctrica y armónicos
NOTCH_Q           = 30       # factor de calidad (mayor = notch más estrecho)
MOSTRAR_CRUDA     = True     # superpone señal original (gris) bajo la filtrada
GANANCIA_DISPLAY  = 20.0     # factor de escala visual para la señal filtrada (solo display)
# -----------------------------------------------------------------


# Caché de filtros: se recalculan solo si fs cambia
_filtros_cache = {"fs": None, "sos_hp": None, "iir_notches": []}


def diseñar_filtros(fs):
    """
    Diseña los filtros para una fs dada y los cachea.
    Solo se recalculan si fs cambia (cuando cambias la base de tiempo del oscilo).
    """
    if _filtros_cache["fs"] == fs:
        return  # ya están calculados

    nyquist = fs / 2

    # 1. Paso-alto Butterworth
    if F_CORTE_PASO_ALTO < nyquist * 0.95:
        sos_hp = signal.butter(
            ORDEN_PASO_ALTO, F_CORTE_PASO_ALTO,
            btype="highpass", fs=fs, output="sos"
        )
    else:
        sos_hp = None  # fs demasiado bajo, saltamos paso-alto

    # 2. Notch en 50 Hz y armónicos (solo los que caben en la banda)
    iir_notches = []
    for f0 in NOTCH_FRECS_HZ:
        if f0 < nyquist * 0.95:
            b, a = signal.iirnotch(f0, Q=NOTCH_Q, fs=fs)
            iir_notches.append((b, a))

    _filtros_cache["fs"] = fs
    _filtros_cache["sos_hp"] = sos_hp
    _filtros_cache["iir_notches"] = iir_notches

    print(f"  [filtros recalculados] fs = {fs/1e3:.1f} kSa/s, "
          f"paso-alto: {'sí' if sos_hp is not None else 'no (fs muy baja)'}, "
          f"notches activos: {len(iir_notches)}")


def aplicar_filtro(voltaje, fs):
    """
    Aplica paso-alto + notches en cascada con filtfilt (zero-phase).
    Si la señal es muy corta para el orden del filtro, devuelve la original.
    """
    diseñar_filtros(fs)

    # filtfilt necesita que la señal tenga al menos ~3*orden muestras
    if len(voltaje) < 3 * ORDEN_PASO_ALTO * 2:
        return voltaje

    v = voltaje.astype(np.float64)

    if _filtros_cache["sos_hp"] is not None:
        v = signal.sosfiltfilt(_filtros_cache["sos_hp"], v)

    for b, a in _filtros_cache["iir_notches"]:
        v = signal.filtfilt(b, a, v)

    return v.astype(np.float32)


def conectar():
    """Abre la conexión con el osciloscopio y deja CH1 listo."""
    rm = pyvisa.ResourceManager()
    scope = rm.open_resource(VISA_ADDR)
    scope.timeout = TIMEOUT_MS
    scope.chunk_size = 1024 * 1024  # buffer grande para transferencias rápidas

    idn = scope.query("*IDN?").strip()
    print(f"Conectado a: {idn}")

    # Configuración del modo de waveform: pantalla (NORM) y formato BYTE (rápido)
    scope.write(f":WAV:SOUR {CANAL}")
    scope.write(":WAV:MODE NORM")
    scope.write(":WAV:FORM BYTE")
    return scope


def leer_preambulo(scope):
    """Devuelve los parámetros de escala (xinc, xorig, yinc, yorig, yref)."""
    pre = scope.query(":WAV:PRE?").strip().split(",")
    xinc  = float(pre[4])
    xorig = float(pre[5])
    yinc  = float(pre[7])
    yorig = float(pre[8])
    yref  = float(pre[9])
    return xinc, xorig, yinc, yorig, yref


def leer_waveform(scope):
    """Captura una waveform y la devuelve como (tiempo, voltaje, fs)."""
    xinc, xorig, yinc, yorig, yref = leer_preambulo(scope)

    raw = scope.query_binary_values(
        ":WAV:DATA?", datatype="B", container=np.array
    )
    voltaje = (raw.astype(np.float32) - yref - yorig) * yinc
    tiempo = np.arange(len(voltaje), dtype=np.float32) * xinc + xorig
    fs = 1.0 / xinc
    return tiempo, voltaje, fs


def procesar_waveform(tiempo, voltaje, fs):
    """
    Aplica el filtrado paso-alto + notches.
    Devuelve (tiempo, voltaje_cruda, voltaje_filtrada).
    """
    if APLICAR_FILTRO:
        v_filtrada = aplicar_filtro(voltaje, fs)
    else:
        v_filtrada = voltaje
    return tiempo, voltaje, v_filtrada


def main():
    scope = conectar()

    # --- Preparar la figura ---
    plt.ion()  # modo interactivo
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.canvas.manager.set_window_title("Rigol MSO5204 - Visor en tiempo real")
    fig.subplots_adjust(bottom=0.15)  # espacio para los botones

    # Primera captura para inicializar las líneas
    t, v_raw, fs = leer_waveform(scope)
    _, v_raw, v_filt = procesar_waveform(t, v_raw, fs)

    # Línea de la cruda (en gris, debajo) y la filtrada (oro, encima)
    if MOSTRAR_CRUDA and APLICAR_FILTRO:
        linea_cruda, = ax.plot(t * 1e3, v_raw, lw=0.7, color="#666",
                               alpha=0.5, label="Cruda")
    else:
        linea_cruda = None

    label_filt = f"Filtrada ×{GANANCIA_DISPLAY:.0f}" if APLICAR_FILTRO else "Señal"
    linea, = ax.plot(t * 1e3, v_filt * GANANCIA_DISPLAY, lw=1.0, color="#FFD700", label=label_filt)

    ax.set_xlabel("Tiempo (ms)")
    ax.set_ylabel("Voltaje (V)")
    titulo = f"{CANAL} - actualizando..."
    if APLICAR_FILTRO:
        titulo += f" | filtro HPF {F_CORTE_PASO_ALTO} Hz + notch 50/100/150/200 Hz"
    ax.set_title(titulo)
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("#101010")
    fig.patch.set_facecolor("#1a1a1a")
    for spine in ax.spines.values():
        spine.set_color("#888")
    ax.tick_params(colors="#ccc")
    ax.xaxis.label.set_color("#ccc")
    ax.yaxis.label.set_color("#ccc")
    ax.title.set_color("#fff")
    if linea_cruda is not None:
        leg = ax.legend(loc="upper right", facecolor="#222",
                        edgecolor="#666", labelcolor="#ccc")

    # Texto con métricas en pantalla
    texto = ax.text(
        0.02, 0.95, "", transform=ax.transAxes,
        fontfamily="monospace", fontsize=9,
        color="#0f0", verticalalignment="top",
    )

    # --- Botones de grabación ---
    ax_btn = fig.add_axes([0.30, 0.02, 0.18, 0.07])
    btn_grabar = Button(ax_btn, "● Grabar 5 s", color="#1a1a1a", hovercolor="#2a2a2a")
    btn_grabar.label.set_color("#00ff00")
    btn_grabar.label.set_fontfamily("monospace")

    ax_status = fig.add_axes([0.50, 0.02, 0.48, 0.07])
    ax_status.axis("off")
    ax_status.set_facecolor("#1a1a1a")
    txt_estado = ax_status.text(0.01, 0.5, "Listo para grabar.", color="#888",
                                fontfamily="monospace", fontsize=9, va="center")

    estado_grab = {"activo": False, "t_inicio": None, "buffer": []}

    def on_grabar(_event):
        if estado_grab["activo"]:
            return  # ya grabando, ignorar doble clic
        estado_grab["activo"] = True
        estado_grab["t_inicio"] = time.time()
        estado_grab["buffer"] = []
        btn_grabar.label.set_text("Grabando...")
        btn_grabar.label.set_color("#ff8800")
        txt_estado.set_text(f"Grabando  0.0 / {DURACION_GRABACION_S:.0f} s...")
        txt_estado.set_color("#ff8800")

    btn_grabar.on_clicked(on_grabar)

    # --- Bucle principal ---
    print("\nVisualizando en tiempo real. Cierra la ventana para salir.\n")
    n_frames = 0
    t0 = time.time()

    try:
        while plt.fignum_exists(fig.number):
            t, v_raw, fs = leer_waveform(scope)
            _, v_raw, v_filt = procesar_waveform(t, v_raw, fs)

            # Actualizar datos
            t_ms = t * 1e3
            linea.set_xdata(t_ms)
            linea.set_ydata(v_filt * GANANCIA_DISPLAY)
            if linea_cruda is not None:
                linea_cruda.set_xdata(t_ms)
                linea_cruda.set_ydata(v_raw)

            ax.set_ylim(YLIM)

            # --- Grabación ---
            if estado_grab["activo"]:
                elapsed = time.time() - estado_grab["t_inicio"]
                if elapsed < DURACION_GRABACION_S:
                    for i in range(len(t)):
                        estado_grab["buffer"].append(
                            (round(elapsed, 6), round(float(t_ms[i]), 6),
                             round(float(v_raw[i]), 8), round(float(v_filt[i]), 8))
                        )
                    txt_estado.set_text(
                        f"Grabando  {elapsed:.1f} / {DURACION_GRABACION_S:.0f} s..."
                    )
                else:
                    nombre = f"grabacion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    with open(nombre, "w", newline="", encoding="utf-8") as f:
                        writer = csv.writer(f)
                        writer.writerow(["tiempo_captura_s", "tiempo_muestra_ms",
                                         "v_cruda_V", "v_filtrada_V"])
                        writer.writerows(estado_grab["buffer"])
                    estado_grab["activo"] = False
                    estado_grab["buffer"] = []
                    btn_grabar.label.set_text("● Grabar 5 s")
                    btn_grabar.label.set_color("#00ff00")
                    txt_estado.set_text(f"Guardado: {nombre}")
                    txt_estado.set_color("#00ff00")
                    print(f"[grabación] {nombre}  ({len(estado_grab['buffer'])} muestras)")

            # Métricas: usamos la señal filtrada (lo que realmente importa)
            v_metricas = v_filt if APLICAR_FILTRO else v_raw
            vpp  = float(v_metricas.max() - v_metricas.min())
            vrms = float(np.sqrt(np.mean(v_metricas ** 2)))
            vmean = float(v_metricas.mean())
            n_frames += 1
            fps = n_frames / (time.time() - t0)
            texto.set_text(
                f"Vpp  = {vpp:8.4f} V\n"
                f"Vrms = {vrms:8.4f} V\n"
                f"Vavg = {vmean:8.4f} V\n"
                f"fs   = {fs/1e3:7.1f} kSa/s\n"
                f"FPS  = {fps:8.2f}"
            )

            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            time.sleep(INTERVALO_S)

    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")
    finally:
        scope.close()
        plt.ioff()
        print("Conexión cerrada. Hasta la próxima.")


if __name__ == "__main__":
    main()