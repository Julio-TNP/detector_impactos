"""
Análisis de impactos con sensor PVDF + pletina de aluminio
Autor: Julio (con ayuda de Claude)

Carga señales del osciloscopio Rigol MSO5204, las filtra para eliminar
ruido de 50 Hz y detecta eventos de impacto automáticamente.

Uso:
    1. Edita las rutas en la sección CONFIG
    2. Ejecuta: python analisis_impactos.py
    3. O ejecuta por bloques en Jupyter / VS Code
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import signal
from scipy.fft import rfft, rfftfreq
from pathlib import Path

# =============================================================================
# CONFIG - Edita aquí tus rutas
# =============================================================================

ARCHIVO_RUIDO = "ruido_sin_golpe.csv"
ARCHIVO_IMPACTO = "impacto_fuerte.csv"

# Parámetros del filtro
F_CORTE_BAJA = 200      # Hz - elimina 50 Hz y armónicos cercanos
F_CORTE_ALTA = 100_000  # Hz - elimina ruido de alta frecuencia (ajusta según fs)
ORDEN_FILTRO = 4        # orden del Butterworth

# Detección de eventos
UMBRAL_DETECCION = 5    # múltiplo de la desviación estándar del ruido
VENTANA_ENVELOPE_MS = 1 # ventana del envolvente para detección


# =============================================================================
# 1. CARGA DE DATOS
# =============================================================================

def cargar_csv_rigol(ruta):
    """
    Carga un CSV del Rigol MSO5204.
    
    Formato típico Rigol:
        - Primeras líneas: cabecera con metadatos (Sample Rate, etc.)
        - Después: dos columnas (Time, CH1) o solo (CH1)
    
    Devuelve: tiempo (s), señal (V), fs (Hz)
    """
    # Intentamos detectar el formato leyendo las primeras líneas
    with open(ruta, 'r') as f:
        primeras_lineas = [f.readline() for _ in range(20)]
    
    # Buscar Sample Rate en la cabecera
    fs = None
    for linea in primeras_lineas:
        if 'Sample' in linea and 'Rate' in linea:
            # Ejemplo: "Sample Rate:,1.000000e+06,Sa/s"
            partes = linea.replace(',', ' ').split()
            for p in partes:
                try:
                    fs = float(p)
                    if fs > 1000:  # razonable para osciloscopio
                        break
                except ValueError:
                    continue
    
    # Saltar cabecera (típicamente 2-12 líneas en Rigol según versión)
    # Detectar línea donde empiezan los datos numéricos
    skip = 0
    for i, linea in enumerate(primeras_lineas):
        try:
            float(linea.split(',')[0])
            skip = i
            break
        except (ValueError, IndexError):
            continue
    
    datos = pd.read_csv(ruta, skiprows=skip, header=None)
    
    # Si tiene 2 columnas, asumimos (tiempo, señal)
    if datos.shape[1] >= 2:
        t = datos.iloc[:, 0].values
        v = datos.iloc[:, 1].values
        if fs is None:
            fs = 1.0 / np.mean(np.diff(t))
    else:
        v = datos.iloc[:, 0].values
        if fs is None:
            print("⚠ No se detectó sample rate; asumiendo 1 MSa/s")
            fs = 1e6
        t = np.arange(len(v)) / fs
    
    print(f"✓ Cargado {ruta}: {len(v)} muestras, fs = {fs:.1f} Hz, "
          f"duración = {len(v)/fs*1000:.1f} ms")
    return t, v, fs


# =============================================================================
# 2. FILTRADO
# =============================================================================

def filtrar_paso_banda(senal, fs, f_baja, f_alta, orden=4):
    """
    Filtro Butterworth paso-banda. Elimina componentes lentas (50 Hz, deriva)
    y de alta frecuencia (ruido).
    
    Aplicación zero-phase (filtfilt) para no introducir desfase.
    """
    nyquist = fs / 2
    
    # Asegurar que las frecuencias están en rango válido
    f_alta_real = min(f_alta, nyquist * 0.95)
    
    if f_baja >= f_alta_real:
        # Solo paso-alto si el rango no permite paso-banda
        sos = signal.butter(orden, f_baja, btype='highpass', fs=fs, output='sos')
    else:
        sos = signal.butter(orden, [f_baja, f_alta_real], 
                           btype='bandpass', fs=fs, output='sos')
    
    return signal.sosfiltfilt(sos, senal)


def filtro_notch_50hz(senal, fs, frecuencias_armonicos=(50, 100, 150, 200)):
    """
    Aplica filtros notch (elimina-banda muy estrecho) en 50 Hz y armónicos.
    Útil si el paso-alto no es suficiente.
    """
    senal_filtrada = senal.copy()
    for f0 in frecuencias_armonicos:
        if f0 < fs / 2:
            b, a = signal.iirnotch(f0, Q=30, fs=fs)
            senal_filtrada = signal.filtfilt(b, a, senal_filtrada)
    return senal_filtrada


# =============================================================================
# 3. ANÁLISIS ESPECTRAL
# =============================================================================

def calcular_fft(senal, fs):
    """FFT de magnitud, devuelve frecuencias y amplitudes."""
    N = len(senal)
    yf = np.abs(rfft(senal)) * 2 / N
    xf = rfftfreq(N, 1/fs)
    return xf, yf


def espectrograma(senal, fs, ventana_ms=2):
    """Espectrograma para ver evolución frecuencial en el tiempo."""
    nperseg = int(ventana_ms * 1e-3 * fs)
    f, t, Sxx = signal.spectrogram(senal, fs, nperseg=nperseg, 
                                    noverlap=nperseg//2, scaling='spectrum')
    return f, t, Sxx


# =============================================================================
# 4. DETECCIÓN DE EVENTOS
# =============================================================================

def detectar_eventos(senal_filtrada, fs, umbral_sigmas=5, ventana_ms=1):
    """
    Detecta eventos de impacto usando envolvente (Hilbert) + umbral adaptativo.
    
    Devuelve índices de inicio y fin de cada evento detectado.
    """
    # Envolvente de la señal (módulo de la transformada de Hilbert)
    envelope = np.abs(signal.hilbert(senal_filtrada))
    
    # Suavizado del envelope con ventana móvil
    n_ventana = int(ventana_ms * 1e-3 * fs)
    if n_ventana > 1:
        envelope_suave = np.convolve(envelope, 
                                     np.ones(n_ventana)/n_ventana, 
                                     mode='same')
    else:
        envelope_suave = envelope
    
    # Umbral adaptativo: media + N*std del envelope (zona sin impactos)
    umbral = np.median(envelope_suave) + umbral_sigmas * np.std(envelope_suave)
    
    # Detectar cruces ascendentes
    sobre_umbral = envelope_suave > umbral
    inicios = np.where(np.diff(sobre_umbral.astype(int)) == 1)[0]
    finales = np.where(np.diff(sobre_umbral.astype(int)) == -1)[0]
    
    # Empareja inicios con finales
    eventos = []
    for ini in inicios:
        fin_candidatos = finales[finales > ini]
        if len(fin_candidatos) > 0:
            eventos.append((ini, fin_candidatos[0]))
    
    return eventos, envelope_suave, umbral


# =============================================================================
# 5. VISUALIZACIÓN
# =============================================================================

def grafico_completo(t, v_original, v_filtrada, fs, titulo="Análisis de impacto"):
    """Genera figura con: señal original, filtrada, FFT y espectrograma."""
    fig, axes = plt.subplots(4, 1, figsize=(12, 10))
    fig.suptitle(titulo, fontsize=14, fontweight='bold')
    
    # 1. Señal original
    axes[0].plot(t * 1000, v_original * 1000, 'gray', linewidth=0.5)
    axes[0].set_ylabel('Original (mV)')
    axes[0].set_title('Señal cruda (con 50 Hz)')
    axes[0].grid(True, alpha=0.3)
    
    # 2. Señal filtrada
    axes[1].plot(t * 1000, v_filtrada * 1000, 'C0', linewidth=0.7)
    axes[1].set_ylabel('Filtrada (mV)')
    axes[1].set_title(f'Señal filtrada ({F_CORTE_BAJA}–{F_CORTE_ALTA} Hz)')
    axes[1].grid(True, alpha=0.3)
    
    # 3. FFT comparativa
    f_orig, mag_orig = calcular_fft(v_original, fs)
    f_filt, mag_filt = calcular_fft(v_filtrada, fs)
    axes[2].semilogy(f_orig, mag_orig * 1000, 'gray', label='Original', alpha=0.7)
    axes[2].semilogy(f_filt, mag_filt * 1000, 'C0', label='Filtrada', linewidth=1)
    axes[2].set_xlabel('Frecuencia (Hz)')
    axes[2].set_ylabel('|FFT| (mV)')
    axes[2].set_title('Espectro de frecuencia')
    axes[2].set_xlim(0, min(fs/2, 200_000))
    axes[2].legend()
    axes[2].grid(True, alpha=0.3, which='both')
    
    # 4. Espectrograma de la señal filtrada
    f_sp, t_sp, Sxx = espectrograma(v_filtrada, fs, ventana_ms=2)
    axes[3].pcolormesh(t_sp * 1000, f_sp, 10*np.log10(Sxx + 1e-20), 
                       shading='gouraud', cmap='viridis')
    axes[3].set_ylabel('Frecuencia (Hz)')
    axes[3].set_xlabel('Tiempo (ms)')
    axes[3].set_title('Espectrograma (energía vs tiempo y frecuencia)')
    axes[3].set_ylim(0, min(fs/2, 100_000))
    
    plt.tight_layout()
    return fig


def grafico_deteccion(t, v_filtrada, envelope, umbral, eventos, fs):
    """Visualiza la detección de eventos sobre la señal filtrada."""
    fig, ax = plt.subplots(figsize=(12, 4))
    
    ax.plot(t * 1000, v_filtrada * 1000, 'C0', linewidth=0.5, 
            alpha=0.7, label='Señal filtrada')
    ax.plot(t * 1000, envelope * 1000, 'C1', linewidth=1, label='Envolvente')
    ax.axhline(umbral * 1000, color='red', linestyle='--', 
               label=f'Umbral ({umbral*1000:.1f} mV)')
    ax.axhline(-umbral * 1000, color='red', linestyle='--')
    
    for i, (ini, fin) in enumerate(eventos):
        ax.axvspan(t[ini]*1000, t[fin]*1000, alpha=0.2, color='red',
                   label='Evento detectado' if i == 0 else None)
    
    ax.set_xlabel('Tiempo (ms)')
    ax.set_ylabel('Amplitud (mV)')
    ax.set_title(f'Eventos detectados: {len(eventos)}')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig


# =============================================================================
# MAIN — EJECUCIÓN
# =============================================================================

if __name__ == "__main__":
    
    # Comprobar que los archivos existen
    if not Path(ARCHIVO_IMPACTO).exists():
        print(f"❌ No encuentro {ARCHIVO_IMPACTO}")
        print("   Edita las rutas en la sección CONFIG del script")
        exit(1)
    
    # ---- Cargar señal de impacto ----
    t, v, fs = cargar_csv_rigol(ARCHIVO_IMPACTO)
    
    # ---- Filtrar ----
    print(f"\nAplicando filtro paso-banda {F_CORTE_BAJA}–{F_CORTE_ALTA} Hz...")
    v_filtrada = filtrar_paso_banda(v, fs, F_CORTE_BAJA, F_CORTE_ALTA, ORDEN_FILTRO)
    
    # Notch adicional para eliminar restos del 50 Hz y armónicos
    v_filtrada = filtro_notch_50hz(v_filtrada, fs)
    
    # ---- Estadísticas comparativas ----
    print(f"\nEstadísticas:")
    print(f"  Original:  σ = {np.std(v)*1000:.2f} mV, "
          f"Vpp = {(v.max()-v.min())*1000:.1f} mV")
    print(f"  Filtrada:  σ = {np.std(v_filtrada)*1000:.2f} mV, "
          f"Vpp = {(v_filtrada.max()-v_filtrada.min())*1000:.1f} mV")
    print(f"  Reducción ruido: "
          f"{(1 - np.std(v_filtrada)/np.std(v))*100:.1f}%")
    
    # ---- Visualizar ----
    fig1 = grafico_completo(t, v, v_filtrada, fs, 
                            titulo=f"Análisis: {ARCHIVO_IMPACTO}")
    
    # ---- Detectar eventos ----
    print(f"\nDetectando eventos (umbral = {UMBRAL_DETECCION}σ)...")
    eventos, envelope, umbral = detectar_eventos(
        v_filtrada, fs, UMBRAL_DETECCION, VENTANA_ENVELOPE_MS)
    
    print(f"  Detectados: {len(eventos)} evento(s)")
    for i, (ini, fin) in enumerate(eventos):
        duracion_ms = (fin - ini) / fs * 1000
        amplitud_max = np.max(np.abs(v_filtrada[ini:fin])) * 1000
        print(f"  Evento {i+1}: t = {t[ini]*1000:.2f} ms, "
              f"duración = {duracion_ms:.2f} ms, "
              f"amplitud pico = {amplitud_max:.1f} mV")
    
    fig2 = grafico_deteccion(t, v_filtrada, envelope, umbral, eventos, fs)
    
    plt.show()