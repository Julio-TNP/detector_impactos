import numpy as np
import pyvisa
import time
import csv
from datetime import datetime
from pathlib import Path

# ------------------------- CONFIGURACIÓN -------------------------
VISA_ADDR  = "USB0::0x1AB1::0x0515::MS5A260300180::INSTR"
CANAL      = "CHAN1"

# --- Ajustes de Detección ---
UMBRAL_V   = 0.30     # Voltios. Súbelo si hay disparos falsos.
TIME_SCAL  = 0.0002   # 200us/div (Ideal para ver el detalle de la onda de Lamb)
HOLD_OFF   = 0.2      # Segundos. Evita capturar rebotes del mismo golpe.

# --- Guardado ---
DIR_SALIDA = "capturas_lamb"
# -----------------------------------------------------------------

def configurar_osciloscopio(scope):
    print("Configurando Rigol MSO5204...")
    scope.write(":STOP")
    
    # Limpieza del canal y eliminación de los 50Hz
    scope.write(f":{CANAL}:COUP AC")      # Acoplamiento AC elimina la red eléctrica
    scope.write(f":{CANAL}:BWL 20M")     # Filtro hardware 20MHz para quitar ruido base
    
    # Configuración del Trigger Hardware (El cerebro de la detección)
    scope.write(":TRIG:MODE EDGE")
    scope.write(f":TRIG:EDGE:SOUR {CANAL}")
    scope.write(f":TRIG:EDGE:LEV {UMBRAL_V}")
    scope.write(":TRIG:SWE NORM")        # Solo dispara cuando detecta el impacto
    scope.write(":TRIG:NREJ ON")         # Rechazo de ruido en el trigger
    
    # Escala de tiempo para ver la onda rápida
    scope.write(f":TIM:SCAL {TIME_SCAL}")
    
    # Configuración de la transferencia de datos
    scope.write(f":WAV:SOUR {CANAL}")
    scope.write(":WAV:MODE NORM")
    scope.write(":WAV:FORM BYTE")
    
    print(f"Osciloscopio Armado. Esperando impacto > {UMBRAL_V}V...")

def descargar_datos(scope):
    """Extrae los voltajes y el tiempo del evento capturado."""
    # Leer preámbulo (factores de conversión)
    pre = scope.query(":WAV:PRE?").strip().split(",")
    xinc  = float(pre[4])
    xorig = float(pre[5])
    yinc  = float(pre[7])
    yorig = float(pre[8])
    yref  = float(pre[9])
    
    # Leer datos binarios
    raw = scope.query_binary_values(":WAV:DATA?", datatype="B", container=np.array)
    
    # Convertir a unidades físicas (Voltios y Segundos)
    voltaje = (raw.astype(np.float32) - yref - yorig) * yinc
    tiempo = np.arange(len(voltaje)) * xinc + xorig
    
    return tiempo, voltaje

def guardar_csv(t, v, n):
    Path(DIR_SALIDA).mkdir(exist_ok=True)
    ts = datetime.now().strftime("%H%M%S")
    nombre = f"{DIR_SALIDA}/lamb_evento_{n}_{ts}.csv"
    
    data = np.column_stack((t * 1e6, v)) # Guardamos tiempo en microsegundos
    header = "tiempo_us,voltaje_V"
    np.savetxt(nombre, data, delimiter=",", header=header, comments='')
    return nombre

def main():
    rm = pyvisa.ResourceManager()
    try:
        scope = rm.open_resource(VISA_ADDR)
        scope.timeout = 10000
    except Exception as e:
        print(f"Error de conexión: {e}")
        return

    configurar_osciloscopio(scope)
    
    n_eventos = 0
    try:
        while True:
            # Armamos el osciloscopio para un solo disparo
            scope.write(":SINGLE")
            
            # Bucle de espera hasta que el trigger detecte el golpe
            while True:
                estado = scope.query(":TRIG:STAT?").strip()
                if estado in ("STOP", "TD"): # 'TD' significa Triggered (Disparado)
                    break
                time.sleep(0.05)
            
            # Si llegamos aquí, ¡hay un impacto!
            n_eventos += 1
            t, v = descargar_datos(scope)
            vpp = np.max(v) - np.min(v)
            
            archivo = guardar_csv(t, v, n_eventos)
            print(f"[{n_eventos}] ¡Onda capturada! Vpp: {vpp:.3f}V | Archivo: {archivo}")
            
            # Cooldown para evitar disparos por vibraciones residuales
            time.sleep(HOLD_OFF)
            
    except KeyboardInterrupt:
        print("\nCacería finalizada por el usuario.")
    finally:
        scope.write(":RUN") # Dejar el osciloscopio en modo normal
        scope.close()

if __name__ == "__main__":
    main()