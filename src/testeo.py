"""
Test de conexión con osciloscopio Rigol MSO5204
------------------------------------------------
Ejecuta este script tras conectar el osciloscopio por USB (o LAN)
y haber instalado pyvisa + un backend VISA (NI-VISA o pyvisa-py).

Uso:
    python test_rigol.py
"""

import sys
import pyvisa


def main():
    print("=" * 60)
    print(" TEST DE CONEXIÓN - RIGOL MSO5204")
    print("=" * 60)

    # ---------- 1. Backend VISA ----------
    print("\n[1] Inicializando ResourceManager...")
    try:
        rm = pyvisa.ResourceManager()
    except Exception as e:
        print(f"    ✗ ERROR: no se pudo inicializar VISA: {e}")
        print("    → Instala NI-VISA o asegúrate de tener pyvisa-py + pyusb.")
        sys.exit(1)

    backend = str(rm)
    print(f"    ✓ Backend activo: {backend}")
    if "<py>" in backend:
        print("    ⚠  Estás usando pyvisa-py (Python puro).")
        print("       En Windows con USB suele dar problemas; considera NI-VISA.")

    # ---------- 2. Listar recursos ----------
    print("\n[2] Buscando instrumentos conectados...")
    resources = rm.list_resources()

    if not resources:
        print("    ✗ No se ha detectado ningún instrumento.")
        print("      Comprueba:")
        print("        - El cable USB está bien conectado")
        print("        - El osciloscopio está encendido")
        print("        - Los drivers VISA están instalados")
        sys.exit(1)

    print(f"    ✓ Recursos detectados ({len(resources)}):")
    for i, r in enumerate(resources):
        print(f"        [{i}] {r}")

    # ---------- 3. Localizar el Rigol ----------
    # VendorID de Rigol = 0x1AB1
    rigol_resources = [r for r in resources if "1AB1" in r.upper() or "0x1AB1" in r]

    if not rigol_resources:
        print("\n    ⚠  No se ha encontrado un Rigol entre los recursos.")
        print("       Probaré con el primero de la lista...")
        target = resources[0]
    else:
        target = rigol_resources[0]
        print(f"\n    ✓ Rigol detectado: {target}")

    # ---------- 4. Abrir conexión ----------
    print(f"\n[3] Conectando con {target} ...")
    try:
        scope = rm.open_resource(target)
        scope.timeout = 5000  # ms
    except Exception as e:
        print(f"    ✗ ERROR al abrir el recurso: {e}")
        sys.exit(1)
    print("    ✓ Conexión abierta.")

    # ---------- 5. Identificación ----------
    print("\n[4] Consultando identificación (*IDN?)...")
    try:
        idn = scope.query("*IDN?").strip()
        print(f"    ✓ Respuesta: {idn}")
        # Formato típico: RIGOL TECHNOLOGIES,MSO5204,MS5A...,00.01.03
        partes = idn.split(",")
        if len(partes) >= 4:
            print(f"        Fabricante : {partes[0]}")
            print(f"        Modelo     : {partes[1]}")
            print(f"        Nº serie   : {partes[2]}")
            print(f"        Firmware   : {partes[3]}")
    except Exception as e:
        print(f"    ✗ ERROR al consultar IDN: {e}")
        scope.close()
        sys.exit(1)

    # ---------- 6. Lecturas básicas ----------
    print("\n[5] Lecturas de configuración actual...")
    consultas = [
        (":TIM:SCAL?",      "Base de tiempo (s/div)"),
        (":CHAN1:SCAL?",    "Escala vertical CH1 (V/div)"),
        (":CHAN1:DISP?",    "CH1 visible (1=ON, 0=OFF)"),
        (":TRIG:STAT?",     "Estado del trigger"),
        (":ACQ:SRAT?",      "Frecuencia de muestreo (Sa/s)"),
    ]
    for cmd, desc in consultas:
        try:
            resp = scope.query(cmd).strip()
            print(f"    {desc:40s}: {resp}")
        except Exception as e:
            print(f"    ✗ Falló «{cmd}»: {e}")

    # ---------- 7. Comprobar errores en cola ----------
    print("\n[6] Comprobando cola de errores del instrumento...")
    try:
        err = scope.query(":SYST:ERR?").strip()
        print(f"    Respuesta: {err}")
        if err.startswith("0") or "No error" in err:
            print("    ✓ Sin errores pendientes.")
        else:
            print("    ⚠  Hay errores en cola — revísalos.")
    except Exception:
        # No todos los firmwares implementan SYST:ERR
        print("    (el comando SYST:ERR? no está soportado, lo ignoramos)")

    # ---------- 8. Cierre ----------
    scope.close()
    print("\n" + "=" * 60)
    print(" ✓ TEST COMPLETADO CORRECTAMENTE")
    print("=" * 60)
    print("\nLa conexión funciona. Ya puedes pasar a scripts de captura.\n")


if __name__ == "__main__":
    main()