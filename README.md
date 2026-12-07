<div align="center">

<img src="frontend/assets/logo-uts.png" alt="Universitaria Tecnológica de Santander" height="72">

# Monitor de módulos de tutoría

**Ocupación en tiempo real de los módulos de tutoría de la UTS con visión artificial e Internet de las cosas**

[![Página web](https://img.shields.io/badge/P%C3%A1gina-ocupacion--modulos--uts.vercel.app-1d6a3b?style=flat-square&logo=vercel&logoColor=white)](https://ocupacion-modulos-uts.vercel.app)
[![Video](https://img.shields.io/badge/Video-demostraci%C3%B3n-c4302b?style=flat-square&logo=youtube&logoColor=white)](https://youtu.be/IyTA6fiVl-Y)
[![Manual DOI](https://img.shields.io/badge/Manual-10.13140%2FRG.2.2.14066.54721-00ccbb?style=flat-square&logo=researchgate&logoColor=white)](https://doi.org/10.13140/RG.2.2.14066.54721)

![ESP32-CAM](https://img.shields.io/badge/ESP32--CAM-Arduino-00979D?style=flat-square&logo=arduino&logoColor=white)
![Python](https://img.shields.io/badge/Python-FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![YOLO11n](https://img.shields.io/badge/YOLO11n-ONNX%20Runtime-005CED?style=flat-square&logo=onnx&logoColor=white)
![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL-3FCF8E?style=flat-square&logo=supabase&logoColor=white)
![Render](https://img.shields.io/badge/Render-API-46E3B7?style=flat-square&logo=render&logoColor=black)
![Vercel](https://img.shields.io/badge/Vercel-Frontend-000000?style=flat-square&logo=vercel&logoColor=white)

<img src="docs/img/pagina_publica.png" alt="Página pública con el resumen del edificio y los módulos recomendados" width="100%">

</div>

---

## Contenido

- [Descripción](#descripción)
- [Funcionalidades](#funcionalidades)
- [Arquitectura](#arquitectura)
- [Tecnologías](#tecnologías)
- [Capturas](#capturas)
- [Nodo de captura](#nodo-de-captura)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Componentes](#componentes)
- [Instalación y despliegue](#instalación-y-despliegue)
- [Privacidad y seguridad](#privacidad-y-seguridad)
- [Estado del proyecto](#estado-del-proyecto)
- [Documentación](#documentación)
- [Autores](#autores)

---

## Descripción

En los módulos de tutoría del sótano de la Universitaria Tecnológica de Santander, encontrar una silla libre suele implicar bajar y recorrerlos uno por uno. Este sistema publica en una página web cuántas sillas quedan libres en cada módulo, sin que nadie tenga que desplazarse para comprobarlo.

Una cámara ESP32-CAM ubicada en el módulo toma una fotografía por minuto y la envía a un servidor que cuenta a las personas con el modelo **YOLO11n**. El servidor guarda **únicamente el número** de personas y de sillas; la imagen se descarta en cuanto termina el análisis. La página se actualiza sola cada vez que llega una lectura nueva.

El proyecto corresponde al trabajo de grado *«Sistema Inteligente de Monitoreo en Tiempo Real para la Gestión de Ocupación en Módulos de Tutoría de las UTS mediante Visión Artificial e Internet de las Cosas (IoT)»*, del programa de Tecnología en Desarrollo de Sistemas Informáticos.

## Funcionalidades

**Página pública (sin cuenta)**
- Resumen del edificio: sillas libres, módulos con espacio y personas detectadas.
- Sugerencia de los módulos con más espacio en ese momento.
- Mapa de los 27 módulos con filtros por estado y buscador.
- Detalle de cada módulo con la sala en 3D, la vista en planta y la tendencia de las últimas 24 lecturas.
- Aviso de tutorías próximas o en curso, y de días festivos.

**Panel del tutor**
- Ingreso con código de verificación enviado al correo institucional.
- Reserva de módulos por bloques de 45 minutos, con validación de cruces de horario.
- Próximas tutorías y horario semanal.

**Panel del administrador**
- Gestión de personas, roles, módulos, cámaras y materias.
- Consulta del horario de todos los tutores.
- Estadísticas de ocupación por día y hora en un mapa de calor.
- Avisos por correo cuando una cámara deja de enviar lecturas.

## Arquitectura

```mermaid
flowchart LR
    A["<b>ESP32-CAM</b><br/>1 foto por minuto<br/>en horario de la sede"] -- "HTTPS + clave<br/>del dispositivo" --> B["<b>Servidor en Render</b><br/>FastAPI + YOLO11n<br/>la foto se descarta"]
    B -- "solo números" --> C[("<b>Supabase</b><br/>PostgreSQL")]
    C -- "tiempo real" --> D["<b>Página web</b><br/>Vercel"]
    C -. "pg_cron cada 5 min" .-> E["<b>aviso-camaras</b><br/>correo a administradores"]
```

1. **Captura.** La placa toma una fotografía XGA durante el horario de la sede y la envía por HTTPS junto con la clave del dispositivo. Fuera de ese horario, los domingos y los festivos de Colombia, permanece en suspensión profunda.
2. **Análisis.** El servidor valida la clave y el módulo, detecta a las personas con YOLO11n y calcula las sillas ocupadas y libres según la capacidad registrada. La imagen se procesa en memoria y nunca se almacena.
3. **Registro.** Supabase guarda cada lectura con el módulo, la hora, las personas y las sillas.
4. **Publicación.** La página está suscrita a los cambios de la base de datos y muestra la lectura nueva sin recargar.

## Tecnologías

| Capa | Tecnología |
|---|---|
| Nodo de captura | ESP32-CAM AI Thinker con sensor OV3660, firmware en C++ (Arduino IDE) |
| Servidor de análisis | Python, FastAPI, Uvicorn, desplegado en Render |
| Visión artificial | YOLO11n exportado a ONNX, ONNX Runtime, OpenCV, Pillow, NumPy |
| Base de datos | Supabase (PostgreSQL 17) con seguridad por filas, tiempo real y `pg_cron` |
| Página web | HTML, CSS y JavaScript sin compilar, Three.js, supabase-js, desplegada en Vercel |
| Avisos | Supabase Edge Function (Deno) con envío por SMTP |

## Capturas

<table>
  <tr>
    <td width="50%"><img src="docs/img/mapa_modulos.png" alt="Mapa de módulos"><br><sub>Mapa de los módulos con filtros y buscador</sub></td>
    <td width="50%"><img src="docs/img/detalle_modulo.png" alt="Detalle de un módulo"><br><sub>Detalle del módulo con la sala en 3D</sub></td>
  </tr>
  <tr>
    <td><img src="docs/img/panel_tutor.png" alt="Panel del tutor"><br><sub>Panel del tutor: próximas tutorías y reserva de módulo</sub></td>
    <td><img src="docs/img/estadisticas.png" alt="Estadísticas"><br><sub>Estadísticas de ocupación del administrador</sub></td>
  </tr>
</table>

<p align="center"><img src="docs/img/celular.png" alt="Vista en celular" width="420"><br><sub>Página pública y panel del tutor en el celular</sub></p>

## Nodo de captura

Cada nodo está formado por dos placas que encajan una sobre otra:

- **ESP32-CAM (AI Thinker)** con el sensor OV3660, que toma la fotografía y la envía por Wi-Fi.
- **Base programadora** con USB-C y botones RST e IO0, que permite cargar el programa y alimenta la placa.

<p align="center">
  <img src="docs/img/placas.png" alt="ESP32-CAM y base programadora por separado" width="520"><br>
  <img src="docs/img/placas_unidas.png" alt="ESP32-CAM montada sobre la base programadora" width="280">
</p>

| Elemento | Función |
|---|---|
| Cable USB | Lleva la energía del cargador a la base |
| Cargador de 5 V | Alimenta la placa desde el tomacorriente |
| Extensión eléctrica | Acerca la energía hasta la esquina donde va la cámara |
| Cinta adhesiva | Sujeta la placa y fija el cable a la pared |
| Punto de acceso Wi-Fi de 2,4 GHz | Da conexión a internet en el sótano |

<p align="center"><img src="docs/img/conexion.png" alt="Diagrama de conexión de energía y datos del nodo" width="100%"></p>

La placa se ubica en una esquina superior del módulo, cerca del techo, orientada en diagonal hacia la mesa para cubrir las cuatro sillas en una sola toma.

<p align="center"><img src="docs/img/instalacion.jpg" alt="Nodo instalado en la esquina de un módulo durante las pruebas" width="380"></p>

## Estructura del repositorio

```
proyecto-tutoria/
├── backend/                        Servidor de análisis (Python)
│   ├── main.py                     API: recibe la foto, cuenta personas y registra el resultado
│   ├── requirements.txt            Dependencias para Render
│   └── yolo11n.onnx                Modelo de detección en formato ONNX
├── firmware/                       Programa de la cámara (Arduino IDE)
│   ├── LEEME.md                    Configuración y carga del programa
│   ├── esp32cam_envio_yolo/        Versión de operación: una foto por minuto, solo en horario
│   └── esp32cam_prueba_deteccion/  Versión de prueba: una foto cada 30 s, sin restricción de horario
├── frontend/                       Página web estática
│   ├── index.html                  Página pública
│   ├── panel.html                  Panel de tutores y administradores
│   ├── assets/festivos.js          Cálculo de los festivos de Colombia
│   └── vercel.json                 Rutas limpias en Vercel
├── supabase/
│   └── functions/aviso-camaras/    Aviso por correo cuando una cámara deja de enviar lecturas
└── docs/img/                       Imágenes de este README
```

## Componentes

### Servidor de análisis (`backend/`)

| Ruta | Método | Descripción |
|---|---|---|
| `/` | GET | Mensaje de bienvenida y versión |
| `/health` | GET | Estado del servicio, de la base de datos y de la protección de `/predict` |
| `/predict` | POST | Recibe la foto (`file`) y el módulo (`origen`) con el encabezado `X-API-Key`; devuelve personas, sillas ocupadas y libres |
| `/ocupacion/actual` | GET | Última lectura de cada módulo |
| `/ocupacion/historial` | GET | Lecturas recientes (`?limite=` de 1 a 500) |

La documentación interactiva de la API está disponible en `/docs`.

**Procesamiento de cada imagen**

| Paso | Detalle |
|---|---|
| Preparación | Redimensión a 320 × 320 píxeles conservando la proporción (*letterbox*) |
| Detección | YOLO11n con ONNX Runtime, solo la clase *persona* (COCO 0) |
| Filtro de confianza | Umbral de 0,30 |
| Supresión de no máximos | Umbral de IoU de 0,45 |
| Ocupación | Las sillas ocupadas se limitan a la capacidad registrada del módulo |

**Variables de entorno**

| Variable | Uso |
|---|---|
| `DATABASE_URL` | Cadena de conexión a PostgreSQL en Supabase |
| `PREDICT_API_KEY` | Clave que la cámara debe enviar en `X-API-Key` |
| `CORS_ORIGINS` | Opcional. Dominios autorizados, separados por comas |

### Firmware (`firmware/`)

Programa en C++ para la **AI Thinker ESP32-CAM** con sensor OV3660. Solo requiere el paquete de placas ESP32 de Espressif.

- Captura en XGA (1024 × 768) y envío en bloques por HTTPS.
- Hora de Colombia sincronizada por NTP.
- Cálculo de festivos según la Ley 51 de 1983.
- Horario de la sede: lunes a viernes de 6:00 a. m. a 8:00 p. m. y sábados de 7:00 a. m. a 12:00 m.
- Petición previa al servidor tres minutos antes de la apertura, para que esté activo en la primera lectura.
- Reinicio automático tras cinco fallos consecutivos.

La configuración de Arduino IDE y los pasos de carga están en [`firmware/LEEME.md`](firmware/LEEME.md).

### Página web (`frontend/`)

Archivos estáticos publicados en Vercel, sin proceso de compilación. Usan **supabase-js** para leer los datos y suscribirse a los cambios, y **Three.js** para la sala en 3D. El diseño se adapta a computador y celular.

### Base de datos y avisos (`supabase/`)

| Tabla | Contenido |
|---|---|
| `modulos` | Los 27 módulos, su capacidad y si tienen cámara |
| `registros_ocupacion` | Cada lectura: módulo, hora, personas, sillas ocupadas y libres |
| `perfiles` | Personas autorizadas en el panel y su rol |
| `tutorias` | Horario semanal de tutorías por módulo |
| `materias` | Catálogo de materias |
| `alertas_camara` | Caídas y recuperaciones de cada cámara |
| `config_avisos` | Configuración de los avisos por correo |
| `pruebas_precision` | Conteos manuales para medir la precisión |

La función `aviso-camaras` se ejecuta cada 5 minutos con `pg_cron`. Si una cámara pasa 15 minutos sin enviar lecturas dentro del horario, notifica por correo a los administradores, y vuelve a hacerlo cuando se recupera. Requiere el secreto `SMTP_PASS`.

## Instalación y despliegue

### Servidor en local

```bash
cd backend
pip install -r requirements.txt
export DATABASE_URL="postgresql://..."
export PREDICT_API_KEY="una-clave-larga"
uvicorn main:app --reload
```

La API queda disponible en http://127.0.0.1:8000/docs.

### Servidor en Render

| Parámetro | Valor |
|---|---|
| Tipo | Web Service (Python) |
| Carpeta raíz | `backend` |
| Instalación | `pip install -r requirements.txt` |
| Inicio | `uvicorn main:app --host 0.0.0.0 --port $PORT` |
| Variables | Las de la tabla de variables de entorno |

### Página web en Vercel

Importar el repositorio con `frontend` como carpeta raíz. No requiere comando de compilación.

### Cámara

1. Copiar `secretos_ejemplo.h` como `secretos.h` y completar los datos de la red Wi-Fi y la clave del dispositivo.
2. Asignar a `ORIGEN` el módulo donde quedará la cámara (`"modulo-1"` a `"modulo-27"`).
3. Cargar el programa con la configuración de [`firmware/LEEME.md`](firmware/LEEME.md).
4. Activar «Con cámara» para ese módulo en el panel del administrador.

## Privacidad y seguridad

- **Sin imágenes almacenadas.** Las fotografías se analizan en memoria y se descartan; en la base de datos solo quedan números.
- **Credenciales fuera del código.** `secretos.h` está en `.gitignore`, y las claves del servidor y del correo se manejan como variables de entorno en Render y Supabase.
- **Acceso controlado.** `/predict` rechaza las peticiones sin la clave del dispositivo, el panel solo admite correos institucionales registrados y la base de datos aplica seguridad por filas según el rol.

## Estado del proyecto

La página web, los paneles, el servidor de análisis y la base de datos están publicados y en funcionamiento. El nodo de captura se validó en sesiones de prueba en los módulos 1 y 2; en cada sesión se instaló y se retiró al finalizar, ya que el Wi-Fi institucional no llega al sótano y la conexión se hizo mediante un punto de acceso móvil. La instalación permanente de las cámaras depende de contar con conectividad en los módulos.

## Documentación

- **Manual de usuario:** uso de la página, del panel del tutor y del administrador, e instalación de una cámara.
  Granados Quintero, N. Y., García González, J. C., & Jaimes Rincón, J. B. (2026). *Manual de usuario del Monitor de módulos de tutoría*. ResearchGate. https://doi.org/10.13140/RG.2.2.14066.54721
- **Video de demostración:** https://youtu.be/IyTA6fiVl-Y
- **Configuración del firmware:** [`firmware/LEEME.md`](firmware/LEEME.md)

## Autores

| | |
|---|---|
| **Neiver Yesid Granados Quintero** | Autor |
| **Juan Carlos García González** | Autor |
| **Julián Barney Jaimes Rincón** | Director |

Tecnología en Desarrollo de Sistemas Informáticos · Facultad de Ciencias Naturales e Ingenierías
Universitaria Tecnológica de Santander · Bucaramanga, 2026
