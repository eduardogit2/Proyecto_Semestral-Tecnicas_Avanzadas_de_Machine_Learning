# Clasificación de razas de gatos con redes neuronales

**TLY1102 – Técnicas Avanzadas de Machine Learning**  
**Grupo 7:** Agustín Fernández · Sebastián Salgado · Eduardo Uribe

## Descripción

Este proyecto busca identificar la raza de un gato a partir de una imagen. Para ello, trabajamos con 12 razas del **Oxford-IIIT Pet Dataset** y desarrollamos distintos modelos de redes neuronales.

Se trata de un problema de clasificación de grano fino, ya que algunas razas presentan características visuales similares, como el color del pelaje, la forma del rostro y la textura.

## Desarrollo del proyecto

A lo largo de las evaluaciones del curso, exploramos y comparamos dos arquitecturas:

- **Perceptrón Multicapa (MLP):** procesa las imágenes como vectores de píxeles.
- **Red Neuronal Convolucional (CNN):** aprovecha la estructura espacial de las imágenes para aprender características visuales.

El trabajo incluye preparación y exploración de datos, entrenamiento, evaluación, regularización y optimización de los modelos. También analizamos sus errores y utilizamos herramientas de interpretabilidad, como mapas de características, Grad-CAM y mapas de saliencia.

En la etapa final integramos el trabajo anterior siguiendo la metodología CRISP-DM y evaluamos los modelos con 48 fotografías de gatos que recopilamos de Wikimedia Commons, independientes del conjunto de entrenamiento.

Los experimentos, resultados, gráficos y conclusiones se encuentran documentados en los notebooks y en los informes del repositorio.

## Datos

- **Origen:** Oxford-IIIT Pet Dataset, utilizando 2.371 imágenes de 12 razas de gatos.
- **Formato de entrada:** imágenes RGB de 64 × 64 píxeles.
- **Preprocesamiento:** normalización de los valores de píxeles al rango [0, 1].
- **Evaluación:** 1.517 imágenes de entrenamiento, 379 de validación y 475 de prueba, con semilla 29.
- **Conjunto externo:** 48 fotografías de Wikimedia Commons, cuatro por cada raza, utilizadas exclusivamente para evaluar los modelos.

Ambos conjuntos de datos se descargan automáticamente al ejecutar los notebooks que los requieren, siempre que exista conexión a internet. El conjunto externo cuenta con un registro de las fuentes, autores y licencias de las fotografías.

## Estructura del repositorio

```text
.
├── README.md
├── Informe_Tecnico_Grupo_7.md  # Informe técnico final
├── requirements.txt          # Dependencias
├── data/                    # Dataset y archivos de datos
├── docs/                    # Informes y presentaciones
├── images/                  # Gráficos y visualizaciones
├── models/                  # Modelos entrenados
├── notebooks/               # Desarrollo de las evaluaciones
├── reportes/                # Tablas y resultados exportados
└── scripts/                 # Recopilación y revisión de fotografías
```

Algunas carpetas se crean automáticamente durante la ejecución, si aún no existen.

## Requisitos

El proyecto utiliza **Python**, **TensorFlow/Keras** y librerías para el análisis y la visualización de datos.

```bash
pip install -r requirements.txt
```

También se pueden instalar las dependencias directamente:

```bash
pip install tensorflow numpy pandas matplotlib seaborn scikit-learn ipython jupyter
```

## Ejecución

1. Clona o descarga el repositorio.
2. Abre el proyecto en VS Code o Jupyter Notebook.
3. Instala las dependencias y abre el notebook `TLY1102_Grupo_7.ipynb` dentro de `notebooks/` para revisar el trabajo final.
4. Ejecuta sus celdas en orden. Los datos se descargan si no están disponibles localmente, y los modelos y resultados se guardan en las carpetas correspondientes.

El notebook final está configurado para utilizar las carpetas principales del proyecto al ejecutarse desde la raíz del repositorio o desde `notebooks/`.

El entrenamiento puede tardar según el equipo utilizado. Las semillas ayudan a reproducir los experimentos, aunque los resultados pueden variar entre ejecuciones. El notebook conserva las salidas de la ejecución documentada en el informe técnico.

## Matriz de responsabilidades

| Integrante | Tareas realizadas |
|---|---|
| **Agustín Fernández** | Preparación de datos, extracción del dataset, validación de normalización y análisis exploratorio. |
| **Sebastián Salgado** | Diseño e implementación de la CNN y visualización de mapas de características. |
| **Eduardo Uribe** | Entrenamiento, evaluación comparativa de MLP y CNN, análisis Grad-CAM y documentación final. |
