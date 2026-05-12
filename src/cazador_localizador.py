"""
Cazador + Localizador de impactos - Rigol MSO5204
---------------------------------------------------
Combina la detección de impactos (modo SOFTWARE) con la localización
por TDOA (diferencia de tiempos de llegada) en una placa de 30 cm.

Muestra 3 subplots:
  1) Señal CH1 (sensor 1, x=0)
  2) Señal CH2 (sensor 2, x=30 cm)
  3) Esquema visual de la placa con la posición estimada del impacto

Física:
    Sensor 1 (CH1) en x=0, Sensor 2 (CH2) en x=L
    d1 = (L - v·Δt) / 2   donde Δt = t_CH2 - t_CH1

Uso:
    python cazador_localizador.py

Para parar: cierra la ventana o pulsa Ctrl+C en la terminal.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import pyvisa
import time
import csv
from datetime import datetime
from pathlib import Path
from scipy import signal


# ========================= CONFIGURACIÓN =========================
VISA_ADDR = "USB0::0x1AB1::0x0515::MS5A260300180::INSTR"
TIMEOUT_MS = 10000

# --- Geometría de la placa ---
LONGITUD_PLACA_M = 0.30          # 30 cm entre sensores
SENSOR1_CANAL = "CHAN1"           # sensor en x = 0
SENSOR2_CANAL = "CHAN2"           # sensor en x = L

# --- Velocidad de ondas de Lamb (m/s) ---
# Valores típicos modo A0 en aluminio fino: 1000-3000 m/s.
# Ajusta con el modo calibración del localizador_impactos.py
VELOCIDAD_LAMB_MS = 1500.0

# --- Detección software ---
N_BASELINE = 10                  # tramas para calibrar línea base
UMBRAL_SIGMA = 4.0               # sigmas sobre el ruido base para detectar evento
COOLDOWN_S = 0.5                 # tiempo mínimo entre eventos
ADAPTACION_BASELINE = 0.02       # tasa de adaptación de la línea base
METRICA_DETECCION = "PICO"       # "RMS" | "PICO"

# --- Sustracción de interferencia de red ---
SUSTRAER_INTERFERENCIA = True
FREQS_INTERFERENCIA = (50, 100, 150, 200)

# --- TDOA: método de medida del desfase ---
# "CROSS_CORR"   → correlación cruzada (robusto, recomendado)
# "THRESHOLD"    → primer cruce de umbral en cada canal
METODO_TDOA = "CROSS_CORR"
UMBRAL_LLEGADA_SIGMA = 5.0      # para método THRESHOLD

# --- Filtrado ---
APLICAR_FILTRO = True
F_CORTE_PASO_ALTO = 200
ORDEN_PASO_ALTO = 4
NOTCH_FRECS_HZ = (50, 100, 150, 200)
NOTCH_Q = 30

# --- Guardado ---
GUARDAR_EVENTOS = True
DIR_SALIDA = "eventos_localizados"

# --- Métricas de rendimiento ---
MOSTRAR_TIEMPO_CICLO = True
# =================================================================


_filtros_cache = {"fs": None, "sos_hp": None, "iir_notches": []}


# ===================== PROCESADO DE SEÑAL =====================

def sustraer_interferencia(voltaje, tiempo):
    """Ajusta y resta sinusoides de red por mínimos cuadrados."""
    residual = voltaje.astype(np.float64)
    t = tiempo.astype(np.float64)
    for freq in FREQS_INTERFERENCIA:
        w = 2.0 * np.pi * freq * t
        A = np.column_stack([np.sin(w), np.cos(w)])
        coef, _, _, _ = np.linalg.lstsq(A, residual, rcond=None)
        residual = residual - A @ coef
    return residual.astype(np.float32)


def diseñar_filtros(fs):
    if _filtros_cache["fs"] == fs:
        return
    nyquist = fs / 2
    if F_CORTE_PASO_ALTO < nyquist * 0.95:
        sos_hp = signal.butter(ORDEN_PASO_ALTO, F_CORTE_PASO_ALTO,
                               btype="highpass", fs=fs, output="sos")
    else:
        sos_hp = None
    iir_notches = []
    for f0 in NOTCH_FRECS_HZ:
        if f0 < nyquist * 0.95:
            b, a = signal.iirnotch(f0, Q=NOTCH_Q, fs=fs)
            iir_notches.append((b, a))
    _filtros_cache.update({"fs": fs, "sos_hp": sos_hp, "iir_notches": iir_notches})
    print(f"  [filtros] fs={fs/1e3:.1f} kSa/s, "
          f"HPF={'sí' if sos_hp is not None else 'no'}, "
          f"notches={len(iir_notches)}")


def aplicar_filtro(voltaje, fs):
    diseñar_filtros(fs)
    if len(voltaje) < 3 * ORDEN_PASO_ALTO * 2:
        return voltaje
    v = voltaje.astype(np.float64)
    if _filtros_cache["sos_hp"] is not None:
        v = signal.sosfiltfilt(_filtros_cache["sos_hp"], v)
    for b, a in _filtros_cache["iir_notches"]:
        v = signal.filtfilt(b, a, v)
    return v.astype(np.float32)


def procesar_canal(v_cruda, tiempo, fs):
    """Aplica sustracción de interferencia + filtrado a un canal."""
    v = sustraer_interferencia(v_cruda, tiempo) if SUSTRAER_INTERFERENCIA else v_cruda
    v = aplicar_filtro(v, fs) if APLICAR_FILTRO else v
    return v


# ===================== TDOA =====================

def calcular_tdoa_cross_corr(v1_filt, v2_filt, fs):
    """
    Calcula Δt = t_llegada_CH2 - t_llegada_CH1 por correlación cruzada.
    Interpolación parabólica para resolución sub-muestra.
    """
    corr = signal.correlate(v2_filt, v1_filt, mode="full")
    lags = signal.correlation_lags(len(v2_filt), len(v1_filt), mode="full")

    idx_pico = np.argmax(np.abs(corr))
    if 1 <= idx_pico <= len(corr) - 2:
        y_m1 = abs(corr[idx_pico - 1])
        y_0 = abs(corr[idx_pico])
        y_p1 = abs(corr[idx_pico + 1])
        denom = 2 * (2 * y_0 - y_m1 - y_p1)
        if abs(denom) > 1e-12:
            delta_sub = (y_m1 - y_p1) / denom
        else:
            delta_sub = 0.0
        lag_fino = lags[idx_pico] + delta_sub
    else:
        lag_fino = float(lags[idx_pico])

    dt = lag_fino / fs
    return dt


def calcular_tdoa_threshold(v1_filt, v2_filt, fs):
    """Calcula Δt detectando el primer cruce de umbral en cada canal."""
    umbral1 = UMBRAL_LLEGADA_SIGMA * np.std(v1_filt)
    umbral2 = UMBRAL_LLEGADA_SIGMA * np.std(v2_filt)

    env1 = np.abs(v1_filt)
    env2 = np.abs(v2_filt)

    idx1 = np.argmax(env1 > umbral1)
    idx2 = np.argmax(env2 > umbral2)

    if env1[idx1] <= umbral1 or env2[idx2] <= umbral2:
        return 0.0

    dt = (idx2 - idx1) / fs
    return dt


def calcular_tdoa(v1_filt, v2_filt, fs):
    if METODO_TDOA == "CROSS_CORR":
        return calcular_tdoa_cross_corr(v1_filt, v2_filt, fs)
    else:
        return calcular_tdoa_threshold(v1_filt, v2_filt, fs)


def tdoa_a_posicion(dt, v_lamb, L):
    """
    Convierte TDOA en posición sobre la placa.
    d1 = (L - v·Δt) / 2, saturada a [0, L].
    """
    d1 = (L - v_lamb * dt) / 2.0
    d1 = max(0.0, min(L, d1))
    return d1


# ===================== OSCILOSCOPIO =====================

def conectar(visa_addr):
    rm = pyvisa.ResourceManager()
    scope = rm.open_resource(visa_addr)
    scope.timeout = TIMEOUT_MS
    scope.chunk_size = 1024 * 1024

    idn = scope.query("*IDN?").strip()
    print(f"Conectado a: {idn}")
    return scope


def configurar_oscilo(scope):
    """Configura el osciloscopio para adquisición continua en 2 canales."""
    scope.write(":TRIG:SWE AUTO")
    scope.write(":WAV:MODE NORM")
    scope.write(":WAV:FORM BYTE")
    scope.write(":RUN")
    print(f"Osciloscopio configurado: {SENSOR1_CANAL} + {SENSOR2_CANAL}, "
          f"adquisición continua.")


def leer_preambulo(scope):
    pre = scope.query(":WAV:PRE?").strip().split(",")
    xinc = float(pre[4])
    xorig = float(pre[5])
    yinc = float(pre[7])
    yorig = float(pre[8])
    yref = float(pre[9])
    return xinc, xorig, yinc, yorig, yref


def leer_canal(scope, canal):
    """Lee la waveform de un canal concreto."""
    scope.write(f":WAV:SOUR {canal}")
    xinc, xorig, yinc, yorig, yref = leer_preambulo(scope)
    raw = scope.query_binary_values(":WAV:DATA?", datatype="B", container=np.array)
    voltaje = (raw.astype(np.float32) - yref - yorig) * yinc
    tiempo = np.arange(len(voltaje), dtype=np.float32) * xinc + xorig
    fs = 1.0 / xinc
    return tiempo, voltaje, fs


def leer_dos_canales(scope):
    """Lee CH1 y CH2 (misma pantalla, lectura rápida)."""
    t1, v1, fs1 = leer_canal(scope, SENSOR1_CANAL)
    t2, v2, fs2 = leer_canal(scope, SENSOR2_CANAL)
    n = min(len(v1), len(v2))
    return t1[:n], v1[:n], v2[:n], fs1


# ===================== GUARDADO =====================

def guardar_evento(t, v1, v2, v1f, v2f, n_evento, pos_m, dt_us, dir_salida):
    Path(dir_salida).mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    nombre = f"{dir_salida}/impacto_{n_evento:04d}_{timestamp}.csv"
    with open(nombre, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([f"# posicion_m={pos_m:.4f}", f"dt_us={dt_us:.3f}",
                     f"v_lamb={VELOCIDAD_LAMB_MS:.1f}"])
        w.writerow(["tiempo_ms", "ch1_cruda_V", "ch2_cruda_V",
                     "ch1_filt_V", "ch2_filt_V"])
        for i in range(len(t)):
            w.writerow([f"{t[i]*1000:.4f}",
                        f"{v1[i]:.6f}", f"{v2[i]:.6f}",
                        f"{v1f[i]:.6f}", f"{v2f[i]:.6f}"])
    return nombre


# ===================== VISUALIZACIÓN =====================

def crear_figura():
    """Crea la figura con 3 subplots: CH1, CH2 y esquema de la placa."""
    plt.ion()
    fig = plt.figure(figsize=(13, 9))
    fig.canvas.manager.set_window_title("Cazador + Localizador de impactos")
    fig.patch.set_facecolor("#1a1a1a")

    gs = fig.add_gridspec(3, 1, height_ratios=[1, 1, 1.4], hspace=0.35)

    # --- Subplot CH1 ---
    ax1 = fig.add_subplot(gs[0])
    ax1.set_title("Sensor 1 (CH1) — x = 0 cm", color="#fff", fontsize=10)
    linea1, = ax1.plot([], [], lw=0.8, color="#00BFFF", label="CH1 filtrada")
    _estilo_eje(ax1)
    ax1.set_ylabel("Voltaje (mV)", color="#ccc")

    # --- Subplot CH2 ---
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.set_title(f"Sensor 2 (CH2) — x = {LONGITUD_PLACA_M*100:.0f} cm",
                  color="#fff", fontsize=10)
    linea2, = ax2.plot([], [], lw=0.8, color="#FF6347", label="CH2 filtrada")
    _estilo_eje(ax2)
    ax2.set_ylabel("Voltaje (mV)", color="#ccc")
    ax2.set_xlabel("Tiempo (ms)", color="#ccc")

    # --- Subplot placa ---
    ax3 = fig.add_subplot(gs[2])
    L = LONGITUD_PLACA_M
    ax3.set_xlim(-0.03, L + 0.03)
    ax3.set_ylim(-0.06, 0.10)
    ax3.set_aspect("equal")
    ax3.set_facecolor("#101010")
    ax3.set_title("Posición del impacto en la placa (30 cm)", color="#fff",
                  fontsize=11)
    for sp in ax3.spines.values():
        sp.set_visible(False)
    ax3.tick_params(left=False, labelleft=False, bottom=True, colors="#ccc")
    ax3.set_xlabel("Posición (cm)", color="#ccc")

    # Dibujar placa
    placa = mpatches.FancyBboxPatch((0, -0.015), L, 0.03,
                                     boxstyle="round,pad=0.004",
                                     facecolor="#666", edgecolor="#aaa", lw=2)
    ax3.add_patch(placa)

    # Sensores
    ax3.plot(0, 0, "s", color="#00BFFF", markersize=14, zorder=5)
    ax3.text(0, -0.035, "S1\n(CH1)", ha="center", va="top", color="#00BFFF",
             fontsize=9, fontweight="bold")
    ax3.plot(L, 0, "s", color="#FF6347", markersize=14, zorder=5)
    ax3.text(L, -0.035, "S2\n(CH2)", ha="center", va="top", color="#FF6347",
             fontsize=9, fontweight="bold")

    # Marcas de cm
    for cm in range(0, int(L * 100) + 1, 5):
        x = cm / 100.0
        ax3.plot(x, 0.02, "|", color="#ccc", markersize=8)
        ax3.text(x, 0.027, f"{cm}", ha="center", va="bottom", color="#999",
                 fontsize=8)

    # Formato del eje X en cm
    ticks_m = np.arange(0, L + 0.01, 0.05)
    ax3.set_xticks(ticks_m)
    ax3.set_xticklabels([f"{x*100:.0f}" for x in ticks_m])

    # Marcador de impacto (inicialmente oculto)
    impacto_marker, = ax3.plot([], [], "v", color="#FFD700", markersize=18,
                               zorder=10)
    impacto_texto = ax3.text(L / 2, 0.07, "", ha="center", va="bottom",
                             color="#FFD700", fontsize=12, fontweight="bold")

    # Historial de impactos (puntos pequeños sobre la placa)
    historial_scatter = ax3.scatter([], [], c=[], cmap="autumn", s=40,
                                    zorder=8, alpha=0.7, vmin=0, vmax=L)

    # Cuadro de info (Δt, posición, v)
    info_texto = ax3.text(L + 0.025, 0.0, "", va="center", color="#0f0",
                          fontsize=9, fontfamily="monospace")

    return (fig, ax1, ax2, ax3, linea1, linea2,
            impacto_marker, impacto_texto, historial_scatter, info_texto)


def _estilo_eje(ax):
    ax.set_facecolor("#101010")
    ax.grid(True, alpha=0.3)
    for sp in ax.spines.values():
        sp.set_color("#888")
    ax.tick_params(colors="#ccc")
    ax.legend(loc="upper right", facecolor="#222", edgecolor="#666",
              labelcolor="#ccc", fontsize=8)


def actualizar_señales(ax1, ax2, linea1, linea2, t, v1f, v2f):
    """Pinta las señales filtradas de ambos canales en mV."""
    t_ms = t * 1e3
    linea1.set_data(t_ms, v1f * 1e3)
    linea2.set_data(t_ms, v2f * 1e3)
    ax1.relim(); ax1.autoscale_view()
    ax2.relim(); ax2.autoscale_view()


def actualizar_posicion(ax3, impacto_marker, impacto_texto, info_texto,
                        pos_m, dt_us, n_evento, v_lamb, historial_pos,
                        historial_scatter):
    """Actualiza el esquema de la placa con la nueva posición del impacto."""
    L = LONGITUD_PLACA_M

    # Marcador principal (flecha dorada)
    impacto_marker.set_data([pos_m], [0.045])
    impacto_texto.set_position((pos_m, 0.07))
    impacto_texto.set_text(f"▼ {pos_m*100:.1f} cm")

    # Historial (puntos acumulados sobre la placa)
    if len(historial_pos) > 0:
        historial_scatter.set_offsets(
            np.column_stack([historial_pos, np.zeros(len(historial_pos))]))
        historial_scatter.set_array(np.array(historial_pos))

    # Cuadro de info
    info_texto.set_text(
        f"Evento #{n_evento}\n"
        f"Δt = {dt_us:+.2f} µs\n"
        f"Pos = {pos_m*100:.1f} cm\n"
        f"v = {v_lamb:.0f} m/s")


# ===================== CALIBRACIÓN DE LÍNEA BASE =====================

def calibrar_baseline(scope):
    """Lee N tramas para determinar el nivel de ruido base."""
    valores = []
    for i in range(N_BASELINE):
        try:
            t, v1, v2, fs = leer_dos_canales(scope)
            v1f = procesar_canal(v1, t, fs)
            v2f = procesar_canal(v2, t, fs)
            if METRICA_DETECCION == "PICO":
                metrica = max(float(np.max(np.abs(v1f))), float(np.max(np.abs(v2f))))
            else:
                metrica = max(float(np.sqrt(np.mean(v1f**2))),
                              float(np.sqrt(np.mean(v2f**2))))
            valores.append(metrica)
            print(f"  calibración {i+1}/{N_BASELINE}...")
        except Exception:
            time.sleep(0.1)
            continue

    baseline_val = np.mean(valores)
    baseline_std = np.std(valores) if len(valores) > 1 else baseline_val * 0.1
    if baseline_std < 1e-6:
        baseline_std = baseline_val * 0.05 if baseline_val > 1e-6 else 1e-5
    return baseline_val, baseline_std


# ===================== BUCLE PRINCIPAL =====================

def main():
    scope = conectar(VISA_ADDR)
    configurar_oscilo(scope)

    L = LONGITUD_PLACA_M
    v_lamb = VELOCIDAD_LAMB_MS

    (fig, ax1, ax2, ax3, linea1, linea2,
     impacto_marker, impacto_texto, historial_scatter, info_texto) = crear_figura()

    # --- Calibración de línea base ---
    print(f"\n{'='*60}")
    print(f"Calibrando línea base ({N_BASELINE} tramas)...")
    print(f"NO toques la placa durante la calibración.")
    print(f"{'='*60}\n")

    baseline_val, baseline_std = calibrar_baseline(scope)
    umbral = baseline_val + UMBRAL_SIGMA * baseline_std
    etq = "Pico" if METRICA_DETECCION == "PICO" else "RMS"

    print(f"\n  Línea base: {etq}={baseline_val*1000:.3f} mV, "
          f"σ={baseline_std*1000:.4f} mV")
    print(f"  Umbral de detección: {umbral*1000:.3f} mV "
          f"({UMBRAL_SIGMA}σ sobre base)")

    print(f"\n{'='*60}")
    print(f"CAZADOR + LOCALIZADOR ARMADO")
    print(f"  Placa: {L*100:.0f} cm | v_Lamb: {v_lamb:.0f} m/s")
    print(f"  Δt máximo resolvible: ±{L/v_lamb*1e6:.1f} µs")
    print(f"  ¡Dale a la placa y verás dónde cayó el golpe!")
    print(f"{'='*60}\n")

    ax3.set_title("Esperando impacto...", color="#fff", fontsize=11)

    n_eventos = 0
    t_inicio = time.time()
    ultimo_evento_t = 0
    historial_pos = []
    tiempos_ciclo = []
    armado = True
    n_frames_sin_evento = 0

    try:
        while plt.fignum_exists(fig.number):
            try:
                t, v1, v2, fs = leer_dos_canales(scope)
            except Exception:
                fig.canvas.flush_events()
                time.sleep(0.05)
                continue

            v1f = procesar_canal(v1, t, fs)
            v2f = procesar_canal(v2, t, fs)

            # Métrica de detección
            if METRICA_DETECCION == "PICO":
                metrica = max(float(np.max(np.abs(v1f))), float(np.max(np.abs(v2f))))
            else:
                metrica = max(float(np.sqrt(np.mean(v1f**2))),
                              float(np.sqrt(np.mean(v2f**2))))

            ahora = time.time()

            # Re-armar cuando la señal baja del umbral
            if not armado and metrica < umbral:
                armado = True

            if armado and metrica > umbral and (ahora - ultimo_evento_t) > COOLDOWN_S:
                t_evt_inicio = time.perf_counter()
                armado = False
                ultimo_evento_t = ahora
                n_eventos += 1

                # --- TDOA y posición ---
                dt = calcular_tdoa(v1f, v2f, fs)
                pos_m = tdoa_a_posicion(dt, v_lamb, L)
                dt_us = dt * 1e6

                historial_pos.append(pos_m)

                t_evento = ahora - t_inicio
                vpp1 = float(v1f.max() - v1f.min())
                vpp2 = float(v2f.max() - v2f.min())

                # --- Actualizar gráficos ---
                actualizar_señales(ax1, ax2, linea1, linea2, t, v1f, v2f)
                ax1.set_title(f"Evento #{n_eventos} | CH1 — Vpp = {vpp1*1000:.1f} mV",
                              color="#fff", fontsize=10)
                ax2.set_title(f"Evento #{n_eventos} | CH2 — Vpp = {vpp2*1000:.1f} mV",
                              color="#fff", fontsize=10)

                actualizar_posicion(ax3, impacto_marker, impacto_texto, info_texto,
                                    pos_m, dt_us, n_eventos, v_lamb,
                                    historial_pos, historial_scatter)
                ax3.set_title(f"Impacto #{n_eventos} → {pos_m*100:.1f} cm  "
                              f"(Δt = {dt_us:+.1f} µs)",
                              color="#FFD700", fontsize=11)

                fig.canvas.draw_idle()
                fig.canvas.flush_events()

                # --- Guardar ---
                if GUARDAR_EVENTOS:
                    nombre = guardar_evento(t, v1, v2, v1f, v2f,
                                            n_eventos, pos_m, dt_us, DIR_SALIDA)
                else:
                    nombre = "(no guardado)"

                t_evt_total = (time.perf_counter() - t_evt_inicio) * 1000
                tiempos_ciclo.append(t_evt_total)

                sufijo = f" | proc={t_evt_total:.0f}ms" if MOSTRAR_TIEMPO_CICLO else ""
                print(f"  #{n_eventos} → pos={pos_m*100:.1f} cm | "
                      f"Δt={dt_us:+.2f} µs | "
                      f"Vpp1={vpp1*1000:.1f} mV | Vpp2={vpp2*1000:.1f} mV"
                      f"{sufijo} | {nombre}")
                n_frames_sin_evento = 0
            else:
                # Sin evento → adaptar línea base lentamente
                baseline_val = ((1 - ADAPTACION_BASELINE) * baseline_val
                                + ADAPTACION_BASELINE * metrica)
                umbral = baseline_val + UMBRAL_SIGMA * baseline_std
                n_frames_sin_evento += 1
                if n_frames_sin_evento % 20 == 0:
                    print(f"  [{etq}={metrica*1000:.3f} mV | "
                          f"umbral={umbral*1000:.3f} mV | "
                          f"base={baseline_val*1000:.3f} mV]", end="\r")

            fig.canvas.flush_events()

    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.")

    # --- Limpieza ---
    try:
        scope.write(":TRIG:SWE AUTO")
        scope.write(":RUN")
    except Exception:
        pass
    scope.close()
    plt.ioff()

    # --- Resumen ---
    print(f"\n{'='*60}")
    print(f"Total eventos capturados: {n_eventos}")
    if tiempos_ciclo and MOSTRAR_TIEMPO_CICLO:
        arr = np.array(tiempos_ciclo)
        print(f"Tiempo de ciclo (ms): "
              f"media={arr.mean():.0f}, mediana={np.median(arr):.0f}, "
              f"min={arr.min():.0f}, max={arr.max():.0f}")
    if historial_pos:
        print(f"\nHistorial de impactos:")
        for i, p in enumerate(historial_pos, 1):
            print(f"  #{i:3d}  →  {p*100:6.1f} cm")
    print(f"{'='*60}")
    print("Conexión cerrada.")


if __name__ == "__main__":
    main()
