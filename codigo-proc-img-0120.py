import cv2
import numpy as np
from pathlib import Path
from PIL import Image

# --------------------------------------------------
# 1. RUTAS DEL PROYECTO
# Nicole Robles NC = 0120
# --------------------------------------------------

CARPETA_PROYECTO = Path(__file__).resolve().parent
CARPETA_IMAGENES = CARPETA_PROYECTO / "imagenes-originales"
CARPETA_RESULTADOS = CARPETA_PROYECTO / "resultados-img-0120"

RUTA_ORIGINAL = CARPETA_IMAGENES / "imagen-original-0120.avif"
RUTA_SECUNDARIA = CARPETA_IMAGENES / "imagen-secundaria-0120.webp"

CARPETA_RESULTADOS.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LEER LAS IMÁGENES ORIGINALES
# --------------------------------------------------

if not RUTA_ORIGINAL.exists():
    raise FileNotFoundError(
        f"No se encontró el archivo en la carpeta: {RUTA_ORIGINAL}"
    )

if not RUTA_SECUNDARIA.exists():
    raise FileNotFoundError(
        f"No se encontró el archivo en la carpeta: {RUTA_SECUNDARIA}"
    )

try:
    # Leer .avif con Pillow y convertirlo a formato BGR de OpenCV
    imagen_pil = Image.open(RUTA_ORIGINAL).convert("RGB")
    imagen = cv2.cvtColor(np.array(imagen_pil), cv2.COLOR_RGB2BGR)
except Exception as e:
    raise RuntimeError(
        f"No se pudo decodificar la imagen AVIF ({RUTA_ORIGINAL}). "
        f"Verifica tener Pillow actualizado ('pip install --upgrade pillow'). Detalle: {e}"
    )

imagen_b = cv2.imread(str(RUTA_SECUNDARIA))

if imagen_b is None:
    # Respaldo con Pillow en caso de que OpenCV falle con el .webp
    imagen_b_pil = Image.open(RUTA_SECUNDARIA).convert("RGB")
    imagen_b = cv2.cvtColor(np.array(imagen_b_pil), cv2.COLOR_RGB2BGR)

# --------------------------------------------------
# 3. IGUALAR DIMENSIONES Y CANALES
# --------------------------------------------------

if len(imagen.shape) == 2:
    imagen = cv2.cvtColor(imagen, cv2.COLOR_GRAY2BGR)

if len(imagen_b.shape) == 2:
    imagen_b = cv2.cvtColor(imagen_b, cv2.COLOR_GRAY2BGR)

alto, ancho = imagen.shape[:2]

if imagen.shape != imagen_b.shape:
    imagen_b = cv2.resize(
        imagen_b,
        (ancho, alto),
        interpolation=cv2.INTER_AREA
    )

if imagen.shape != imagen_b.shape:
    raise ValueError(
        "Las imágenes todavía tienen dimensiones diferentes. "
        f"Principal: {imagen.shape}; secundaria: {imagen_b.shape}"
    )

print("Ambas imágenes están listas.")
print("Dimensiones principales:", imagen.shape)
print("Dimensiones secundarias:", imagen_b.shape)
print("Ancho:", ancho, "píxeles")
print("Alto:", alto, "píxeles")

# --------------------------------------------------
# 4. FUNCIÓN PARA GUARDAR Y MOSTRAR RESULTADOS
# --------------------------------------------------

def guardar_mostrar(nombre, resultado):

    ruta = CARPETA_RESULTADOS / nombre

    guardado = cv2.imwrite(str(ruta), resultado)

    if not guardado:
        raise OSError(f"No se pudo guardar el archivo: {ruta}")

    print("Imagen guardada:", ruta.name)

    # Título de ventana con nombre y número de control
    cv2.imshow(f"Nicole Robles NC 0120 - {nombre}", resultado)

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# --------------------------------------------------
# 5. MOSTRAR IMAGEN ORIGINAL
# --------------------------------------------------

guardar_mostrar("00-imagen-original-0120.jpg", imagen)

# --------------------------------------------------
# 6. TRASLACIÓN
# --------------------------------------------------

matriz_traslacion = np.float32([
    [1, 0, 100],
    [0, 1, 50]
])

imagen_trasladada = cv2.warpAffine(
    imagen,
    matriz_traslacion,
    (ancho, alto)
)

guardar_mostrar("01-traslacion-0120.jpg", imagen_trasladada)

# --------------------------------------------------
# 7. ROTACIÓN: 30, 45 Y 75 GRADOS
# --------------------------------------------------

centro = (ancho // 2, alto // 2)

for angulo in [30, 45, 75]:

    matriz_rotacion = cv2.getRotationMatrix2D(
        centro,
        angulo,
        1.0
    )

    imagen_rotada = cv2.warpAffine(
        imagen,
        matriz_rotacion,
        (ancho, alto)
    )

    guardar_mostrar(
        f"02-rotacion-{angulo}-grados-0120.jpg",
        imagen_rotada
    )

# --------------------------------------------------
# 8. VOLTEAR: HORIZONTAL Y VERTICAL
# --------------------------------------------------

imagen_horizontal = cv2.flip(imagen, 1)

guardar_mostrar(
    "03-volteo-horizontal-0120.jpg",
    imagen_horizontal
)

imagen_vertical = cv2.flip(imagen, 0)

guardar_mostrar(
    "04-volteo-vertical-0120.jpg",
    imagen_vertical
)

# --------------------------------------------------
# 9. CIZALLAMIENTO: HORIZONTAL Y VERTICAL
# --------------------------------------------------

factor_horizontal = 0.3

matriz_cizallamiento_h = np.float32([
    [1, factor_horizontal, 0],
    [0, 1, 0]
])

imagen_cizallada_h = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_h,
    (ancho, alto)
)

guardar_mostrar(
    "05-cizallamiento-horizontal-0120.jpg",
    imagen_cizallada_h
)

factor_vertical = 0.3

matriz_cizallamiento_v = np.float32([
    [1, 0, 0],
    [factor_vertical, 1, 0]
])

imagen_cizallada_v = cv2.warpAffine(
    imagen,
    matriz_cizallamiento_v,
    (ancho, alto)
)

guardar_mostrar(
    "06-cizallamiento-vertical-0120.jpg",
    imagen_cizallada_v
)

# --------------------------------------------------
# 10. ESCALADO: ACERCAR Y ALEJAR
# --------------------------------------------------

imagen_acercada = cv2.resize(
    imagen,
    None,
    fx=1.5,
    fy=1.5,
    interpolation=cv2.INTER_LINEAR
)

guardar_mostrar(
    "07-escalado-acercar-0120.jpg",
    imagen_acercada
)

imagen_alejada = cv2.resize(
    imagen,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA
)

guardar_mostrar(
    "08-escalado-alejar-0120.jpg",
    imagen_alejada
)

# --------------------------------------------------
# 11. ARITMÉTICA DE IMÁGENES: PÍXEL A PÍXEL
# --------------------------------------------------

# SUMAR
suma = cv2.add(imagen, imagen_b)

guardar_mostrar("09-suma-0120.jpg", suma)

# RESTAR
resta = cv2.subtract(imagen, imagen_b)

guardar_mostrar("10-resta-0120.jpg", resta)

# MULTIPLICAR
multiplicacion = cv2.multiply(
    imagen,
    imagen_b,
    scale=1.0 / 255.0
)

guardar_mostrar("11-multiplicacion-0120.jpg", multiplicacion)

# DIVIDIR
divisor = np.where(
    imagen_b == 0,
    1,
    imagen_b
).astype(np.uint8)

division = cv2.divide(
    imagen,
    divisor,
    scale=255.0
)

guardar_mostrar("12-division-0120.jpg", division)

# --------------------------------------------------
# 12. ENMASCARAMIENTO
# --------------------------------------------------

mascara = np.zeros((alto, ancho), dtype=np.uint8)

centro_mascara = (ancho // 2, alto // 2)
radio = min(ancho, alto) // 4

cv2.circle(
    mascara,
    centro_mascara,
    radio,
    255,
    -1
)

imagen_enmascarada = cv2.bitwise_and(
    imagen,
    imagen,
    mask=mascara
)

guardar_mostrar(
    "13-enmascaramiento-0120.jpg",
    imagen_enmascarada
)

# --------------------------------------------------
# 13. FUSIÓN DE IMÁGENES
# --------------------------------------------------

imagen_fusionada = cv2.addWeighted(
    imagen,
    0.6,
    imagen_b,
    0.4,
    0
)

guardar_mostrar("14-fusion-0120.jpg", imagen_fusionada)

# --------------------------------------------------
# 14. FINALIZAR
# --------------------------------------------------

print("\n¡Práctica terminada!")
print("Todos los resultados están en:")
print(CARPETA_RESULTADOS)
print("Nicole Robles NC = 0120")