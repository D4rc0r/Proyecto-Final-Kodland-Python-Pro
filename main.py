import cv2
import numpy as np
from ultralytics import YOLO


# =========================================================
# CONFIGURACIÓN
# =========================================================

VIDEO = "large.mp4"

ANIMAL_OBJETIVO = "bear"

CONFIDENCE = 0.50


# =========================================================
# CÁMARA
# =========================================================

# Zoom máximo
ZOOM_MAX = 2.5

# Zoom normal
ZOOM_MIN = 1.0

# Velocidad del zoom
ZOOM_SPEED_IN = 0.04
ZOOM_SPEED_OUT = 0.025

# Suavizado del movimiento de cámara
CAMERA_SMOOTH = 0.08

# Cuántos frames puede perder el detector
# antes de considerar que realmente desapareció
DEBOUNCE_FRAMES = 12


# =========================================================
# MODELO
# =========================================================

modelo = YOLO("yolo26n-seg.pt")


# =========================================================
# VIDEO
# =========================================================

cap = cv2.VideoCapture(VIDEO)

if not cap.isOpened():

    print("No se pudo abrir el video")

    exit()


# =========================================================
# VARIABLES DE LA CÁMARA
# =========================================================

camera_x = 0
camera_y = 0

zoom_actual = 1.0

frames_sin_detectar = 0

ultimo_centro = None

ultimo_grupo = None


# =========================================================
# FUNCIONES
# =========================================================

def limitar(valor, minimo, maximo):

    return max(
        minimo,
        min(valor, maximo)
    )


def suavizar(actual, objetivo, velocidad):

    return actual + (
        objetivo - actual
    ) * velocidad


def obtener_grupo(animales):

    if len(animales) == 0:

        return None

    x1 = min(
        a[0] for a in animales
    )

    y1 = min(
        a[1] for a in animales
    )

    x2 = max(
        a[2] for a in animales
    )

    y2 = max(
        a[3] for a in animales
    )

    centro_x = (
        x1 + x2
    ) / 2

    centro_y = (
        y1 + y2
    ) / 2

    ancho = x2 - x1
    alto = y2 - y1

    return (
        centro_x,
        centro_y,
        ancho,
        alto
    )


# =========================================================
# LOOP
# =========================================================

while True:

    ret, frame = cap.read()

    if not ret:
        break


    alto, ancho = frame.shape[:2]


    # =====================================================
    # DETECCIÓN
    # =====================================================

    resultados = modelo(
        frame,
        conf=CONFIDENCE,
        verbose=False
    )


    animales = []


    for resultado in resultados:

        if resultado.boxes is None:
            continue


        for box in resultado.boxes:

            clase_id = int(
                box.cls[0]
            )

            nombre = resultado.names[
                clase_id
            ]

            confianza = float(
                box.conf[0]
            )


            if nombre != ANIMAL_OBJETIVO:
                continue


            if confianza < CONFIDENCE:
                continue


            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0]
            )


            animales.append(
                (
                    x1,
                    y1,
                    x2,
                    y2
                )
            )


    # =====================================================
    # DEBOUNCE
    # =====================================================

    if len(animales) > 0:

        frames_sin_detectar = 0

        grupo = obtener_grupo(
            animales
        )

        ultimo_grupo = grupo

    else:

        frames_sin_detectar += 1

        grupo = ultimo_grupo


    # =====================================================
    # CÁMARA
    # =====================================================

    if grupo is not None:

        centro_x, centro_y, grupo_ancho, grupo_alto = grupo


        # -----------------------------------------------
        # CENTRO DEL GRUPO
        # -----------------------------------------------

        objetivo_x = centro_x
        objetivo_y = centro_y


        # -----------------------------------------------
        # SUAVIZAR MOVIMIENTO
        # -----------------------------------------------

        camera_x = suavizar(
            camera_x,
            objetivo_x,
            CAMERA_SMOOTH
        )

        camera_y = suavizar(
            camera_y,
            objetivo_y,
            CAMERA_SMOOTH
        )


        # -----------------------------------------------
        # CALCULAR ZOOM
        # -----------------------------------------------

        # Queremos que el grupo ocupe una parte
        # razonable de la pantalla.

        porcentaje_pantalla = 0.65

        zoom_x = ancho * porcentaje_pantalla / max(
            grupo_ancho,
            1
        )

        zoom_y = alto * porcentaje_pantalla / max(
            grupo_alto,
            1
        )

        zoom_objetivo = min(
            zoom_x,
            zoom_y
        )


        zoom_objetivo = limitar(
            zoom_objetivo,
            ZOOM_MIN,
            ZOOM_MAX
        )


        # -----------------------------------------------
        # ZOOM IN
        # -----------------------------------------------

        zoom_actual = suavizar(
            zoom_actual,
            zoom_objetivo,
            ZOOM_SPEED_IN
        )


    else:

        # =================================================
        # NO HAY DETECCIÓN
        # =================================================

        if frames_sin_detectar > DEBOUNCE_FRAMES:

            zoom_actual = suavizar(
                zoom_actual,
                ZOOM_MIN,
                ZOOM_SPEED_OUT
            )


            # Regresar lentamente al centro

            camera_x = suavizar(
                camera_x,
                ancho / 2,
                CAMERA_SMOOTH
            )

            camera_y = suavizar(
                camera_y,
                alto / 2,
                CAMERA_SMOOTH
            )


    # =====================================================
    # CALCULAR ÁREA DE LA CÁMARA
    # =====================================================

    crop_width = int(
        ancho / zoom_actual
    )

    crop_height = int(
        alto / zoom_actual
    )


    # =====================================================
    # LIMITAR CÁMARA
    # =====================================================

    x1 = int(
        camera_x - crop_width / 2
    )

    y1 = int(
        camera_y - crop_height / 2
    )

    x2 = x1 + crop_width
    y2 = y1 + crop_height


    if x1 < 0:

        x1 = 0
        x2 = crop_width


    if y1 < 0:

        y1 = 0
        y2 = crop_height


    if x2 > ancho:

        x2 = ancho
        x1 = ancho - crop_width


    if y2 > alto:

        y2 = alto
        y1 = alto - crop_height


    x1 = max(0, x1)
    y1 = max(0, y1)

    x2 = min(ancho, x2)
    y2 = min(alto, y2)


    # =====================================================
    # CROP
    # =====================================================

    crop = frame[
        y1:y2,
        x1:x2
    ]


    if crop.size > 0:

        crop = cv2.resize(
            crop,
            (
                ancho,
                alto
            ),
            interpolation=cv2.INTER_LINEAR
        )


    # =====================================================
    # INFORMACIÓN
    # =====================================================

    cv2.putText(
        crop,
        f"{ANIMAL_OBJETIVO}: {len(animales)}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 255, 0),
        2
    )


    cv2.putText(
        crop,
        f"Zoom: {zoom_actual:.2f}x",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


    # =====================================================
    # MOSTRAR
    # =====================================================

    cv2.imshow(
        "Camara inteligente",
        crop
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =========================================================
# FINALIZAR
# =========================================================

cap.release()

cv2.destroyAllWindows()