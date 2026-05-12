"""
Cazador de impactos - Rigol MSO5204
------------------------------------
Dos modos de detección:

  MODO "HARDWARE" (original):
    Usa el trigger del osciloscopio → fiable para golpes fuertes/metálicos.

  MODO "SOFTWARE" (nuevo):
    El oscilo corre en continuo y el programa compara cada trama con una
    línea base. Detecta cambios MUY sutiles (plástico, dedo, etc.) que
    el trigger hardware no ve.

Optimizaciones de tiempo de ciclo:
  - Preámbulo cacheado (no se relee en cada captura)
  - :SINGLE sin sleep extra (es síncrono)
  - Rearmado ANTES de pintar/guardar (modo HARDWARE)
  - Polling sin delay artificial (la latencia VISA ya espacia naturalmente)

Uso:
    python cazador_impactos.py

Para parar: cierra la ventana o pulsa Ctrl+C en la terminal.
"""

import numpy as np
import matplotlib.pyplot as plt
import pyvisa
import time
import csv
from datetime import datetime
from pathlib import Path
from scipy import signal


# ------------------------- CONFIGURACIÓN -------------------------
VISA_ADDR   = "USB0::0x1AB1::0x0515::MS5A260300180::INSTR"
CANAL       = "CHAN1"
TIMEOUT_MS  = 10000

# --- Modo de detección ---
# "HARDWARE" → trigger del oscilo (rápido, solo golpes fuertes/metálicos)
# "SOFTWARE" → lectura continua + comparación con línea base (detecta todo)
MODO_DETECCION = "SOFTWARE"

# --- Trigger hardware del osciloscopio (solo modo HARDWARE) ---
TRIG_LEVEL_V    = 0.10       # umbral de disparo en V (ajustar a tu ruido)
TRIG_SLOPE      = "POS"      # POS, NEG, RFAL (ambos)
TRIG_COUPLING   = "LFR"      # DC, AC, LFR, HFR  → LFR rechaza < 50-75 kHz/baja frec
                             # ojo: en Rigol MSO5000 a veces es LFRej / HFRej

# --- Detección software (solo modo SOFTWARE) ---
N_BASELINE          = 10     # nº de tramas iniciales para calcular línea base
UMBRAL_SIGMA        = 6.0   # un cambio > N sigmas sobre el ruido base = evento
COOLDOWN_S          = 0.5    # tiempo mínimo entre eventos (evita re-detecciones)
ADAPTACION_BASELINE = 0.02   # tasa de adaptación lenta de la línea base (0=fija, 1=instantánea)

# --- Sustracción de interferencia de red (modo SOFTWARE) ---
# Ajusta y resta sinusoides en las frecuencias indicadas (mínimos cuadrados por trama).
# Esto elimina el 50 Hz aunque la red no esté en exactamente 50 Hz, y es más robusto
# que un notch IIR cuando la amplitud de la interferencia supera con creces a la señal útil.
SUSTRAER_INTERFERENCIA  = True           # recomendado cuando el 50 Hz domina la traza
FREQS_INTERFERENCIA     = (50, 100, 150, 200)  # Hz a sustraer (fundamental + armónicos)
METRICA_DETECCION       = "PICO"         # "RMS" | "PICO"  –  pico es mucho más sensible
                                         # a transitorios breves de Lamb sobre fondo continuo

# --- Filtrado software (para visualización limpia) ---
APLICAR_FILTRO    = True
F_CORTE_PASO_ALTO = 200
F_CORTE_PASO_BAJO = 1500    # Hz — elimina ruido de alta frecuencia por encima de la señal útil
ORDEN_PASO_ALTO   = 4
ORDEN_PASO_BAJO   = 4
NOTCH_FRECS_HZ    = (50, 100, 150, 200)
NOTCH_Q           = 30

# --- Guardado ---
GUARDAR_EVENTOS = True
DIR_SALIDA = "eventos_capturados"

# --- Polling del trigger (modo HARDWARE) ---
INTERVALO_POLLING_S = 0.01   # cada cuánto preguntar "¿has disparado?"
                             # bajado de 0.05 a 0.01 — la query VISA ya espacia naturalmente

# --- Métricas de rendimiento ---
MOSTRAR_TIEMPO_CICLO = True  # imprime ms de cada ciclo en consola
# -----------------------------------------------------------------


# Caché de filtros
_filtros_cache = {"fs": None, "sos_hp": None, "sos_lp": None, "iir_notches": []}

# Caché del preámbulo del waveform.
# Solo se relee si cambia el número de puntos (= base de tiempo o memoria modificada).
_pre_cache = {"xinc": None, "xorig": None, "yinc": None, "yorig": None,
              "yref": None, "n_pts": None}


def sustraer_interferencia(voltaje, tiempo):
    """
    Ajusta (mínimos cuadrados) sinusoides en FREQS_INTERFERENCIA y las resta.

    Por qué es mejor que un notch IIR:
    - Se adapta a la frecuencia y fase reales de cada trama (49.9 Hz, 50.1 Hz…)
    - Elimina la componente aunque su amplitud sea mucho mayor que la señal de Lamb
    - No introduce ringing en los bordes de la trama
    """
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
    if F_CORTE_PASO_BAJO < nyquist * 0.95:
        sos_lp = signal.butter(ORDEN_PASO_BAJO, F_CORTE_PASO_BAJO,
                               btype="lowpass", fs=fs, output="sos")
    else:
        sos_lp = None
    iir_notches = []
    for f0 in NOTCH_FRECS_HZ:
        if f0 < nyquist * 0.95:
            b, a = signal.iirnotch(f0, Q=NOTCH_Q, fs=fs)
            iir_notches.append((b, a))
    _filtros_cache.update({"fs": fs, "sos_hp": sos_hp, "sos_lp": sos_lp, "iir_notches": iir_notches})
    print(f"  [filtros] fs={fs/1e3:.1f} kSa/s, "
          f"HPF={'sí' if sos_hp is not None else 'no'}, "
          f"LPF={'sí' if sos_lp is not None else 'no'}, "
          f"notches={len(iir_notches)}")


def aplicar_filtro(voltaje, fs):
    diseñar_filtros(fs)
    if len(voltaje) < 3 * max(ORDEN_PASO_ALTO, ORDEN_PASO_BAJO) * 2:
        return voltaje
    v = voltaje.astype(np.float64)
    if _filtros_cache["sos_hp"] is not None:
        v = signal.sosfiltfilt(_filtros_cache["sos_hp"], v)
    if _filtros_cache["sos_lp"] is not None:
        v = signal.sosfiltfilt(_filtros_cache["sos_lp"], v)
    for b, a in _filtros_cache["iir_notches"]:
        v = signal.filtfilt(b, a, v)
    return v.astype(np.float32)


def conectar_y_armar():
    """Conecta al oscilo y configura según el modo de detección."""
    rm = pyvisa.ResourceManager()
    scope = rm.open_resource(VISA_ADDR)
    scope.timeout = TIMEOUT_MS
    scope.chunk_size = 1024 * 1024

    idn = scope.query("*IDN?").strip()
    print(f"Conectado a: {idn}")

    # Waveform: NORM (lo que ve la pantalla) + BYTE (rápido)
    scope.write(f":WAV:SOUR {CANAL}")
    scope.write(":WAV:MODE NORM")
    scope.write(":WAV:FORM BYTE")

    if MODO_DETECCION == "HARDWARE":
        # Configurar trigger hardware
        scope.write(":TRIG:MODE EDGE")
        scope.write(f":TRIG:EDGE:SOUR {CANAL}")
        scope.write(f":TRIG:EDGE:SLOP {TRIG_SLOPE}")
        scope.write(f":TRIG:EDGE:LEV {TRIG_LEVEL_V}")
        try:
            scope.write(f":TRIG:COUP {TRIG_COUPLING}")
        except Exception as e:
            print(f"  ⚠ No se pudo fijar TRIG:COUP={TRIG_COUPLING}: {e}")
        scope.write(":TRIG:SWE NORM")
        print(f"Modo HARDWARE: trigger {TRIG_SLOPE} edge @ {TRIG_LEVEL_V} V, "
              f"coupling {TRIG_COUPLING}")
    else:
        # Modo SOFTWARE: trigger AUTO para que corra siempre
        scope.write(":TRIG:SWE AUTO")
        scope.write(":RUN")
        print(f"Modo SOFTWARE: adquisición continua, "
              f"umbral={UMBRAL_SIGMA}σ, cooldown={COOLDOWN_S}s")

    return scope


def cachear_preambulo(scope):
    """
    Lee el preámbulo y lo guarda en caché.
    Se llama una vez al inicio y, automáticamente, si detectamos cambio
    en el número de puntos (= cambio de base de tiempo / memoria).
    """
    pre = scope.query(":WAV:PRE?").strip().split(",")
    _pre_cache["n_pts"] = int(pre[2])
    _pre_cache["xinc"]  = float(pre[4])
    _pre_cache["xorig"] = float(pre[5])
    _pre_cache["yinc"]  = float(pre[7])
    _pre_cache["yorig"] = float(pre[8])
    _pre_cache["yref"]  = float(pre[9])


def armar_single(scope):
    """
    Pone el oscilo en modo SINGLE: capturará el próximo evento y se quedará.
    NOTA: ya no hacemos sleep extra; :SINGLE es síncrono en VISA.
    """
    scope.write(":SINGLE")


def estado_trigger(scope):
    """Devuelve TD, WAIT, RUN, AUTO, FIN, STOP según el estado del oscilo."""
    return scope.query(":TRIG:STAT?").strip()


def leer_waveform(scope):
    """
    Versión optimizada: usa el preámbulo cacheado.
    Si detectamos que ha cambiado el número de puntos (porque tocaste la
    base de tiempo del oscilo), recacheamos automáticamente.
    """
    raw = scope.query_binary_values(":WAV:DATA?", datatype="B", container=np.array)

    # Detección automática de cambio de configuración del oscilo
    if _pre_cache["n_pts"] is None or len(raw) != _pre_cache["n_pts"]:
        cachear_preambulo(scope)

    voltaje = (raw.astype(np.float32) - _pre_cache["yref"] - _pre_cache["yorig"]) \
              * _pre_cache["yinc"]
    tiempo = np.arange(len(voltaje), dtype=np.float32) * _pre_cache["xinc"] \
             + _pre_cache["xorig"]
    fs = 1.0 / _pre_cache["xinc"]
    return tiempo, voltaje, fs


def guardar_evento(t, v_cruda, v_filt, n_evento, dir_salida):
    """Guarda el evento como CSV en el directorio."""
    Path(dir_salida).mkdir(exist_ok=True)
    # Timestamp con milisegundos para no colisionar si caen 2 eventos en el mismo segundo
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    nombre = f"{dir_salida}/evento_{n_evento:04d}_{timestamp}.csv"
    with open(nombre, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tiempo_ms", "v_cruda_V", "v_filtrada_V"])
        for ti, vc, vf in zip(t, v_cruda, v_filt):
            w.writerow([f"{ti*1000:.4f}", f"{vc:.6f}", f"{vf:.6f}"])
    return nombre


def main():
    scope = conectar_y_armar()
    cachear_preambulo(scope)
    print(f"Ventana del oscilo: {_pre_cache['n_pts']} pts × "
          f"{_pre_cache['xinc']*1e6:.2f} µs = "
          f"{_pre_cache['xinc']*_pre_cache['n_pts']*1000:.1f} ms")

    # --- Figura ---
    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.canvas.manager.set_window_title("Cazador de impactos - Rigol MSO5204")

    etq_cruda = "Sin interf." if SUSTRAER_INTERFERENCIA else "Cruda"
    linea_cruda, = ax.plot([], [], lw=0.7, color="#666", alpha=0.5, label=etq_cruda)
    linea_filt,  = ax.plot([], [], lw=1.0, color="#FFD700", label="Filtrada")
    ax.set_xlabel("Tiempo (ms)")
    ax.set_ylabel("Voltaje (mV)")
    ax.set_title("Esperando primer impacto...")
    ax.grid(True, alpha=0.3)
    ax.set_facecolor("#101010")
    fig.patch.set_facecolor("#1a1a1a")
    for sp in ax.spines.values(): sp.set_color("#888")
    ax.tick_params(colors="#ccc")
    ax.xaxis.label.set_color("#ccc")
    ax.yaxis.label.set_color("#ccc")
    ax.title.set_color("#fff")
    ax.legend(loc="upper right", facecolor="#222", edgecolor="#666",
              labelcolor="#ccc")

    texto = ax.text(0.02, 0.95, "", transform=ax.transAxes,
                    fontfamily="monospace", fontsize=10,
                    color="#0f0", verticalalignment="top")

    n_eventos = 0
    t_inicio = time.time()
    tiempos_ciclo = []  # estadísticas de tiempo de ciclo

    if MODO_DETECCION == "HARDWARE":
        # ---------- MODO HARDWARE (con optimizaciones) ----------
        armar_single(scope)
        print(f"\n{'='*55}")
        print(f"Cazador armado (HARDWARE). Umbral: ±{TRIG_LEVEL_V*1000:.0f} mV")
        print(f"Dale a la pletina y verás aparecer el evento.")
        print(f"{'='*55}\n")

        try:
            while plt.fignum_exists(fig.number):
                estado = estado_trigger(scope)

                if estado in ("STOP", "TD"):
                    t_evt_inicio = time.perf_counter()

                    # 1. Leer traza (rápido, sin releer preámbulo)
                    t, v_cruda, fs = leer_waveform(scope)

                    # 2. REARMAR INMEDIATAMENTE — el oscilo vuelve a vigilar
                    #    mientras nosotros procesamos, pintamos y guardamos.
                    armar_single(scope)

                    # 3. Procesar
                    v_filt = aplicar_filtro(v_cruda, fs) if APLICAR_FILTRO else v_cruda

                    n_eventos += 1
                    t_evento = time.time() - t_inicio
                    vpp_filt = float(v_filt.max() - v_filt.min())
                    pico = float(np.abs(v_filt).max())

                    # 4. Pintar
                    _actualizar_grafico(fig, ax, linea_cruda, linea_filt, texto,
                                        t, v_cruda, v_filt, n_eventos, t_evento,
                                        vpp_filt, pico, fs)

                    # 5. Guardar
                    if GUARDAR_EVENTOS:
                        nombre = guardar_evento(t, v_cruda, v_filt, n_eventos, DIR_SALIDA)
                    else:
                        nombre = "(no guardado)"

                    t_evt_total = (time.perf_counter() - t_evt_inicio) * 1000
                    tiempos_ciclo.append(t_evt_total)

                    sufijo_ciclo = f" | ciclo={t_evt_total:.0f}ms" if MOSTRAR_TIEMPO_CICLO else ""
                    print(f"  evento #{n_eventos} | "
                          f"Vpp={vpp_filt*1000:6.1f} mV | "
                          f"pico={pico*1000:6.1f} mV"
                          f"{sufijo_ciclo} | {nombre}")
                else:
                    # WAIT/RUN/AUTO → todavía no hay evento
                    fig.canvas.flush_events()
                    if INTERVALO_POLLING_S > 0:
                        time.sleep(INTERVALO_POLLING_S)

        except KeyboardInterrupt:
            print("\nInterrumpido por el usuario.")

    else:
        # ---------- MODO SOFTWARE ----------
        print(f"\n{'='*55}")
        print(f"Calibrando línea base ({N_BASELINE} tramas)...")
        print(f"NO toques la pletina durante la calibración.")
        print(f"{'='*55}\n")

        # Calibración: leer N tramas en reposo
        tramas_base = []
        for i in range(N_BASELINE):
            try:
                t_b, v, fs = leer_waveform(scope)
                v_l = sustraer_interferencia(v, t_b) if SUSTRAER_INTERFERENCIA else v
                v_f = aplicar_filtro(v_l, fs) if APLICAR_FILTRO else v_l
                tramas_base.append(v_f)
                print(f"  calibración {i+1}/{N_BASELINE}...")
            except Exception:
                time.sleep(0.1)
                continue

        # Línea base: métrica seleccionada sobre el residuo limpio
        etq = "Pico" if METRICA_DETECCION == "PICO" else "RMS"
        if METRICA_DETECCION == "PICO":
            valores_base = [float(np.max(np.abs(tr))) for tr in tramas_base]
        else:
            valores_base = [float(np.sqrt(np.mean(tr**2))) for tr in tramas_base]

        baseline_val = np.mean(valores_base)
        baseline_std = np.std(valores_base) if len(valores_base) > 1 else baseline_val * 0.1
        if baseline_std < 1e-6:
            baseline_std = baseline_val * 0.05 if baseline_val > 1e-6 else 1e-5

        umbral = baseline_val + UMBRAL_SIGMA * baseline_std
        print(f"\n  Línea base: {etq}={baseline_val*1000:.3f} mV, "
              f"σ={baseline_std*1000:.4f} mV")
        print(f"  Umbral de detección: {umbral*1000:.3f} mV "
              f"({UMBRAL_SIGMA}σ sobre base)")

        print(f"\n{'='*55}")
        print(f"Cazador armado (SOFTWARE). ¡Dale a la pletina!")
        print(f"{'='*55}\n")

        ultimo_evento_t = 0
        n_frames_sin_evento = 0

        try:
            while plt.fignum_exists(fig.number):
                try:
                    t, v_cruda, fs = leer_waveform(scope)
                except Exception:
                    fig.canvas.flush_events()
                    time.sleep(0.05)
                    continue

                # 1) Restar interferencia de red (clave para ver Lamb sobre 50 Hz)
                v_limpio = sustraer_interferencia(v_cruda, t) if SUSTRAER_INTERFERENCIA else v_cruda
                # 2) Filtro paso alto (refuerza la separación y quita deriva)
                v_filt = aplicar_filtro(v_limpio, fs) if APLICAR_FILTRO else v_limpio

                # 3) Métrica sobre el residuo limpio
                if METRICA_DETECCION == "PICO":
                    metrica_actual = float(np.max(np.abs(v_filt)))
                else:
                    metrica_actual = float(np.sqrt(np.mean(v_filt**2)))

                ahora = time.time()

                if metrica_actual > umbral and (ahora - ultimo_evento_t) > COOLDOWN_S:
                    t_evt_inicio = time.perf_counter()

                    # ¡Evento detectado!
                    ultimo_evento_t = ahora
                    n_eventos += 1
                    t_evento = ahora - t_inicio
                    vpp_filt = float(v_filt.max() - v_filt.min())
                    pico = float(np.abs(v_filt).max())

                    # Graficar: cruda=señal sin interferencia, filt=residuo filtrado
                    _actualizar_grafico(fig, ax, linea_cruda, linea_filt, texto,
                                        t, v_limpio, v_filt, n_eventos, t_evento,
                                        vpp_filt, pico, fs,
                                        extra=f"{etq:12s}: {metrica_actual*1000:7.3f} mV\n"
                                              f"Umbral      : {umbral*1000:7.3f} mV")

                    if GUARDAR_EVENTOS:
                        nombre = guardar_evento(t, v_cruda, v_filt, n_eventos, DIR_SALIDA)
                    else:
                        nombre = "(no guardado)"

                    t_evt_total = (time.perf_counter() - t_evt_inicio) * 1000
                    tiempos_ciclo.append(t_evt_total)

                    sufijo_ciclo = f" | proc={t_evt_total:.0f}ms" if MOSTRAR_TIEMPO_CICLO else ""
                    print(f"  evento #{n_eventos} | "
                          f"Vpp={vpp_filt*1000:6.1f} mV | "
                          f"{etq}={metrica_actual*1000:.3f} mV"
                          f"{sufijo_ciclo} | {nombre}")
                    n_frames_sin_evento = 0
                else:
                    # Sin evento → adaptar línea base lentamente
                    baseline_val = ((1 - ADAPTACION_BASELINE) * baseline_val
                                    + ADAPTACION_BASELINE * metrica_actual)
                    umbral = baseline_val + UMBRAL_SIGMA * baseline_std
                    n_frames_sin_evento += 1
                    # Imprimir métrica en tiempo real cada 20 tramas (ayuda a ajustar umbral)
                    if n_frames_sin_evento % 20 == 0:
                        print(f"  [{etq}={metrica_actual*1000:.3f} mV | "
                              f"umbral={umbral*1000:.3f} mV | base={baseline_val*1000:.3f} mV]",
                              end="\r")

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

    print(f"\n{'='*55}")
    print(f"Total eventos capturados: {n_eventos}")
    if tiempos_ciclo and MOSTRAR_TIEMPO_CICLO:
        arr = np.array(tiempos_ciclo)
        print(f"Tiempo de ciclo (ms): "
              f"media={arr.mean():.0f}, mediana={np.median(arr):.0f}, "
              f"min={arr.min():.0f}, max={arr.max():.0f}")
    print(f"{'='*55}")
    print("Conexión cerrada.")


def _actualizar_grafico(fig, ax, linea_cruda, linea_filt, texto,
                        t, v_cruda, v_filt, n_eventos, t_evento,
                        vpp_filt, pico, fs, extra=""):
    """Actualiza la gráfica con el último evento."""
    t_ms = t * 1e3
    linea_cruda.set_data(t_ms, v_cruda * 1e3)
    linea_filt.set_data(t_ms, v_filt * 1e3)
    ax.relim()
    ax.autoscale_view()
    ax.set_title(f"Evento #{n_eventos} @ t={t_evento:.2f}s | "
                 f"Vpp filt = {vpp_filt*1000:.1f} mV")

    info = (f"Eventos     : {n_eventos}\n"
            f"Último Vpp  : {vpp_filt*1000:7.1f} mV\n"
            f"Último pico : {pico*1000:7.1f} mV\n"
            f"fs          : {fs/1e3:7.1f} kSa/s\n"
            f"Tiempo total: {t_evento:7.1f} s")
    if extra:
        info += "\n" + extra
    texto.set_text(info)

    fig.canvas.draw_idle()
    fig.canvas.flush_events()


if __name__ == "__main__":
    main()