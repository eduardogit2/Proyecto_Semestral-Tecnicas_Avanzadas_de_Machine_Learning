# Informe técnico: clasificación de razas de gatos con MLP y CNN

Técnicas Avanzadas de Machine Learning (TLY1102) · Duoc UC · Grupo 7  
Agustín Fernández, Sebastián Salgado y Eduardo Uribe · Docente: Jazna Meza Hidalgo · 2026.

## 1. Comprensión del negocio

Queremos apoyar la clasificación inicial de fotografías de gatos en sistemas de registro de mascotas. Distinguir algunas razas por el rostro, pelaje o color es difícil, especialmente cuando varían el fondo, la iluminación y la postura. Nuestro prototipo predice una de 12 razas conocidas y muestra dos sugerencias adicionales como ayuda visual. No certifica la raza y no está diseñado para reconocer animales fuera de las clases entrenadas.

**Objetivo general:** comparar MLP y CNN, mejorar sus configuraciones y evaluar si reconocen imágenes desconocidas.

**Objetivos específicos:** preparar y explorar los datos, comparar modelos base y mejorados, justificar las técnicas de regularización, analizar errores y comprobar el funcionamiento con imágenes de prueba y fotografías nuevas.

| KPI | Qué mide | CNN base | CNN seleccionada |
| :---- | :---- | ----: | ----: |
| Accuracy de prueba | Proporción de predicciones principales correctas | 38,32 % | 38,32 % |
| F1 macro de prueba | Promedio del F1 de las 12 razas | 0,3815 | 0,3840 |
| CE de validación | Calidad de las probabilidades de la clase real | 5,2231 | 1,8195 |
| Accuracy externo | Desempeño exploratorio en fotos nuevas | 31,25 % | 35,42 % |

Los valores corresponden a la ejecución guardada. La selección se realiza por menor CE de validación, con F1 como desempate; no se usa el test para elegir hiperparámetros. No fijamos un umbral de uso autónomo porque el prototipo aún no es suficientemente fiable.

## 2. Comprensión de los datos

Utilizamos Oxford-IIIT Pet. Escogimos este dataset frente a Intel, Los Simpson y PlantVillage por la similitud visual entre razas. La variante del grupo utiliza solo las 12 razas de gatos, resolución RGB de 64 × 64 y semilla 29. El conjunto original utilizado contiene 2.371 fotografías.

Reunimos 48 fotografías de Wikimedia Commons, cuatro por raza. Revisamos manualmente las etiquetas y descartamos candidatos dudosos. La comprobación de hashes descarta duplicados exactos respecto de los archivos originales, no similitud visual ni identidades de animales. El ZIP fijo de Dropbox permite repetir la evaluación sin repetir búsquedas que pueden cambiar.

![Distribución por clase](images/evidencia/distribucion.png)

![Ejemplos de razas](images/evidencia/ejemplos_razas.png)

## 3. Preparación y EDA

| Partición | Imágenes | Proporción aproximada |
| :---- | ----: | ----: |
| Entrenamiento | 1.517 | 64 % |
| Validación | 379 | 16 % |
| Prueba | 475 | 20 % |

Separamos por raza el bloque de desarrollo y prueba; del primero reservamos el 20 % para validación con Keras y semilla 29, sin estratificar ese segundo corte. Las clases están aproximadamente equilibradas en total, aunque validación tiene cantidades distintas por raza. Redimensionamos a 64 × 64 RGB y normalizamos los píxeles dividiendo por 255. Las etiquetas se codifican con enteros según el orden de Keras. El manifiesto de particiones permite revisar los archivos utilizados. Data Augmentation solo se aplica durante el entrenamiento.

## 4. Metodología CRISP-DM

| Fase | Aplicación |
| :---- | :---- |
| Comprensión del negocio | Problema, alcance, variante, objetivos y KPIs |
| Comprensión de datos | Fuentes, clases, distribución y ejemplos |
| Preparación | Particiones, semilla, transformación y manifiesto |
| Modelado | MLP y CNN, regularización y ajustes |
| Evaluación | Validación, prueba, errores, explicabilidad y fotografías externas |
| Despliegue | Modelo guardado y función de predicción en el notebook |

## 5. Modelado y optimización

La MLP aplana 12.288 valores, utiliza capas densas de 128 y 64 neuronas y termina en Softmax de 12 salidas. La CNN utiliza tres bloques convolucionales 3 × 3, ReLU, MaxPooling 2 × 2, Flatten, Dense 128 y Softmax. Los modelos mejorados incorporan Batch Normalization antes de ReLU en capas ocultas y Data Augmentation con volteo horizontal, rotación, zoom y traslación.

Usamos Adam, sparse categorical cross-entropy, lotes de 32, hasta 30 épocas, LR inicial 0,001 y EarlyStopping con paciencia 5 y restauración de mejores pesos. En las bases no se aplica EarlyStopping. Las seis configuraciones contrastan el modelo base, la combinación de técnicas y un ajuste adicional por arquitectura.

### 5.1. Pruebas realizadas durante el semestre

Durante el semestre probamos las técnicas por separado y en combinación. En la siguiente tabla, una CE menor indica mejores probabilidades de validación. Estos resultados corresponden a la evaluación 3, no al entrenamiento de la sección 5.2.

| Configuración CNN | CE de validación | F1 macro |
| :---- | ----: | ----: |
| Base | 4,6811 | 0,3672 |
| EarlyStopping | 2,0099 | 0,3409 |
| Data Augmentation | 2,2548 | 0,2916 |
| Batch Normalization | 2,4470 | 0,3490 |
| Dropout | 2,5233 | 0,3624 |
| L2 | 4,4069 | 0,3763 |
| L1 | 4,5261 | 0,3660 |
| Inicialización He | 4,6426 | 0,3856 |
| Combinación de tres técnicas | **1,8189** | 0,3709 |

EarlyStopping obtuvo la menor CE entre las técnicas individuales; la combinación de EarlyStopping, Data Augmentation y Batch Normalization obtuvo una CE menor todavía. La inicialización He no es una regularización. También probamos OFAT y Random Search:

| Arquitectura | CE inicial | Mejor CE OFAT | Mejor CE Random Search |
| :---- | ----: | ----: | ----: |
| MLP | 2,1976 | 2,1519 | 2,1883 |
| CNN | 1,8189 | 1,7659 | 1,7736 |

Elegimos OFAT por la CE, aunque Random Search obtuvo mayor F1 de validación en CNN (0,4193 frente a 0,3920). Estas pruebas motivaron los seis ensayos actuales.

### 5.2. Seis ensayos actuales

| Configuración | LR | Filtros CNN | Épocas / conservada | CE val. | Accuracy val. | F1 val. | Brecha (pp) |
| :---- | ----: | :---- | ----: | ----: | ----: | ----: | ----: |
| MLP base | 0,001 | — | 30/30 | 2,8928 | 21,11 % | 0,2046 | 31,69 |
| MLP regularizada | 0,001 | — | 21/16 | 2,1550 | 26,91 % | 0,2658 | 12,05 |
| MLP ajuste LR | 0,0005 | — | 16/11 | 2,2022 | 24,54 % | 0,2392 | 12,31 |
| CNN base | 0,001 | 16/32/64 | 30/30 | 5,2231 | 32,45 % | 0,3322 | 67,48 |
| CNN regularizada | 0,001 | 16/32/64 | 14/9 | 1,8619 | 36,41 % | 0,3662 | 20,61 |
| CNN ajuste filtros | 0,001 | 32/64/128 | 14/9 | 1,8195 | 39,58 % | 0,4013 | 12,63 |

**Qué aprendimos:** la combinación redujo la CE de validación en ambas arquitecturas. En MLP, reducir el LR a 0,0005 empeoró la CE y el F1 respecto de la versión regularizada; mantuvimos 0,001. En CNN, aumentar filtros mejoró la CE y el F1 en este ensayo, aunque aumentó los parámetros de 320.892 a 685.804. La comparación de semillas posterior indica que estos efectos no son constantes.

![Curvas MLP](images/evidencia/curvas_mlp.png)

![Curvas CNN](images/evidencia/curvas_cnn.png)

La CNN base obtuvo 99,93 % de accuracy de entrenamiento y 32,45 % de validación, señal de sobreajuste. La CNN ajustada obtuvo 52,21 % y 39,58 %, respectivamente. En esta ejecución la pérdida y brecha disminuyeron al aplicar las técnicas; una brecha pequeña por sí sola no demuestra generalización.

## 6. Evaluación de resultados

### 6.1. Prueba original (475 imágenes)

Elegimos las versiones mejoradas por menor CE de validación, con F1 macro como desempate, y las comparamos con las dos bases. La CNN de 32/64/128 obtuvo la menor CE de validación (1,8195); se eligió antes de evaluar el test.

| Modelo | Accuracy | Precision macro | Recall macro | F1 macro | ROC-AUC | CE |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: |
| MLP base | 23,58 % | 0,2872 | 0,2370 | 0,2330 | 0,7054 | 2,6918 |
| MLP regularizada | 29,26 % | 0,2935 | 0,2960 | 0,2793 | 0,7670 | 2,0749 |
| CNN base | 38,32 % | 0,3923 | 0,3858 | 0,3815 | 0,7957 | 4,8173 |
| CNN ajuste filtros | 38,32 % | 0,4537 | 0,3843 | 0,3840 | 0,8586 | 1,7435 |

| Modelo | Parámetros | Tiempo de entrenamiento (s) |
| :---- | ----: | ----: |
| MLP base | 1.582.028 | 11,14 |
| MLP regularizada | 1.582.604 | 13,50 |
| CNN base | 320.172 | 17,04 |
| CNN ajuste filtros | 685.804 | 15,23 |

La CNN seleccionada acertó 182 de 475 fotografías, igual que la CNN base y 43 más que la MLP regularizada. Su ventaja frente a la base es la menor pérdida de prueba y una ligera diferencia de F1, no más aciertos. ROC-AUC resume la discriminación entre clases y no equivale al accuracy. El tiempo corresponde a esta ejecución y puede variar por equipo.

![Comparación de métricas](images/evidencia/comparacion_prueba.png)

### 6.2. Análisis de errores y explicabilidad

![Matriz de confusión CNN seleccionada](images/evidencia/matriz_cnn_final.png)

Bombay obtuvo el mayor F1 (0,656), y Abyssinian el menor (0,111). Las confusiones más frecuentes fueron British Shorthair como Russian Blue (13), Bombay como Russian Blue (11), Ragdoll como Persian (11), Birman como Ragdoll (10) y Abyssinian como Ragdoll (9). La similitud visual es una explicación posible, no una causa comprobada.

![Aciertos y errores](images/evidencia/ejemplos_prediccion.png)

| Brillo relativo | Imágenes | Accuracy |
| :---- | ----: | ----: |
| Oscuras | 158 | 39,87 % |
| Medias | 158 | 36,08 % |
| Claras | 159 | 38,99 % |

La diferencia máxima es de unos 3,80 puntos; no hay una tendencia creciente con el brillo. No se demuestra causalidad ni un sesgo sistemático.

Grad-CAM destaca regiones asociadas a la predicción de la CNN; la saliencia representa sensibilidad de la salida de la MLP a los píxeles. En el primer Abyssinian, la CNN acierta y destaca rostro, orejas y parte del fondo, mientras la MLP predice Ragdoll. En el segundo, la CNN predice Bengal y la MLP Maine Coon, aunque ambas destacan la cabeza. Los mapas ayudan a interpretar los errores, pero no prueban sus causas.

![Caso correcto de CNN](images/evidencia/xai_acierto.png)

![Caso incorrecto](images/evidencia/xai_error.png)

### 6.3. Fotografías externas (48 imágenes)

Recopilamos imágenes mediante la API de Wikimedia Commons y realizamos una revisión visual. El manifiesto permite conservar las fuentes y verificar los hashes; las 48 fotos no se usaron para entrenar ni seleccionar modelos. El notebook verificó la cantidad, cuatro por raza y la ausencia de coincidencias exactas de SHA-256 con las 2.371 imágenes originales. Aplicamos el mismo redimensionamiento y normalización.

![Muestras externas](images/evidencia/ejemplos_externos.png)

| Modelo | Aciertos | Accuracy externo | Precision macro | Recall macro | F1 macro | CE | ROC-AUC |
| :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| MLP base | 9/48 | 18,75 % | 0,2923 | 0,1875 | 0,1920 | 2,8244 | 0,6979 |
| MLP regularizada | 10/48 | 20,83 % | 0,2148 | 0,2083 | 0,1847 | 2,2557 | 0,7154 |
| CNN base | 15/48 | 31,25 % | 0,3425 | 0,3125 | 0,3162 | 6,1222 | 0,7505 |
| CNN ajuste filtros | 17/48 | 35,42 % | 0,4245 | 0,3542 | 0,3667 | 2,0185 | 0,7959 |

![Comparación externa](images/evidencia/comparacion_externa.png)

La CNN seleccionada perdió 2,90 puntos de accuracy frente al test original. Las dos CNN difieren solo en dos fotografías externas; el conjunto es pequeño y las fuentes son distintas. No se puede afirmar superioridad general ni atribuir la caída a una única causa.

| Raza | Aciertos de 4 |
| :---- | ----: |
| Abyssinian | 2 |
| Bengal | 3 |
| Birman | 1 |
| Bombay | 4 |
| British Shorthair | 0 |
| Egyptian Mau | 2 |
| Maine Coon | 0 |
| Persian | 0 |
| Ragdoll | 1 |
| Russian Blue | 2 |
| Siamese | 1 |
| Sphynx | 1 |
| **Total** | **17/48** |

Cada fotografía cambia el accuracy global en 2,08 puntos porcentuales y el de su raza en 25 puntos. Las etiquetas se basan en las fuentes y la revisión visual, no en una certificación de raza.

![Matriz de confusión externa](images/evidencia/matriz_externa.png)

![Predicciones externas](images/evidencia/predicciones_externas.png)

### 6.4. Estabilidad del entrenamiento

Repetimos ambas CNN regularizadas con las semillas 29, 55, 66, 77 y 99, conservando las particiones y los hiperparámetros. La prueba se usa de forma descriptiva, no para cambiar la selección original.

| Semilla | Accuracy prueba CNN 16/32/64 | Accuracy prueba CNN 32/64/128 |
| :---- | ----: | ----: |
| 29 | 8,84 % | 11,79 % |
| 55 | 36,63 % | 8,21 % |
| 66 | 38,95 % | 8,42 % |
| 77 | 10,53 % | 38,11 % |
| 99 | 37,68 % | 41,47 % |

| Configuración | CE media val. | Accuracy medio prueba | Desv. estándar del accuracy |
| :---- | ----: | ----: | ----: |
| CNN 16/32/64 | 2,1872 | 26,53 % | 15,41 pp |
| CNN 32/64/128 | 2,2956 | 21,60 % | 16,71 pp |

En la CNN pequeña dos semillas se detuvieron en la época 6 (29 y 77); en la grande tres (29, 55 y 66). El accuracy de validación de esos ensayos quedó entre 7,65 % y 12,14 %, cercano al 8,33 % de una elección uniforme entre 12 clases. El resultado principal de 38,32 % describe una ejecución concreta, no la media de las repeticiones. La semilla 29 tampoco dio cifras idénticas al repetirla: la CE pasó de 1,8619 a 2,6470 y de 1,8195 a 2,6812, respectivamente. No identificamos la causa exacta.

### 6.5. Comparación individual de técnicas

| Técnica retirada (semilla 29) | Épocas | CE val. | F1 val. |
| :---- | ----: | ----: | ----: |
| Ninguna (repetición de referencia) | 6 | 2,6470 | 0,0205 |
| EarlyStopping | 30 | 2,9638 | 0,2514 |
| Data Augmentation | 6 | 2,8713 | 0,0163 |
| Batch Normalization | 9 | 2,2609 | 0,2607 |

Retirar Batch Normalization redujo la CE y aumentó el F1 frente a la referencia de esta repetición. Sin embargo, la referencia apenas aprendió, y una única semilla no permite aislar un efecto estable. En los ensayos anteriores del semestre, EarlyStopping obtuvo la menor CE individual. Esta evidencia respalda la decisión inicial, sin establecer una técnica universalmente superior.

## 7. Despliegue y demostración

El notebook carga el modelo seleccionado y ofrece la función `predecir_imagen(ruta, modelo, clases)`. La función redimensiona la fotografía a 64 × 64 RGB, normaliza los valores y muestra la predicción principal y dos sugerencias adicionales. Solo la predicción principal se considera para las métricas.

![Abyssinian confundido con Bengal](images/evidencia/demo_abyssinian.png)

![Sphynx correctamente clasificado](images/evidencia/demo_sphynx.png)

En el primer caso se predijo Bengal (78,44 %) cuando la raza real era Abyssinian; en el segundo se acertó Sphynx (50,81 %). Las probabilidades altas no garantizan acierto. El despliegue es un prototipo en el notebook y no un servicio en producción.

## 8. Conclusiones, limitaciones y recomendaciones

La CNN de 32/64/128 fue seleccionada por validación (CE 1,8195). En la prueba original logró 38,32 % de accuracy y F1 0,3840; en las fotografías externas, 35,42 % y F1 0,3667. La CNN base igualó su accuracy original, pero obtuvo mayor pérdida y dos aciertos menos en la prueba externa.

Las cinco repeticiones evidenciaron variabilidad considerable y detenciones prematuras, por lo que no podemos sostener que la regularización o el aumento de filtros mejoren consistentemente el desempeño. La resolución, las razas visualmente similares y el tamaño y origen del conjunto externo limitan las conclusiones.

Recomendamos utilizar el sistema como apoyo con revisión humana, no como certificación de raza. En una iteración futura estudiaríamos las curvas de validación y modificaríamos la paciencia o la tasa de aprendizaje de a una variable por vez; también ampliaríamos las fotografías externas. El modelo aún no está listo para producción.

## 9. Anexo: trazabilidad

| Decisión | Evidencia |
| :---- | :---- |
| Variante de 12 razas y semilla 29 | Particiones y manifiesto del notebook |
| Elección de tres técnicas | CSV de regularización de la evaluación 3 |
| OFAT como referencia | CSV de optimización CNN y MLP |
| Mantener LR 0,001 en MLP | Seis ensayos actuales |
| Selección CNN 32/64/128 | Menor CE de validación de los seis ensayos |
| Recopilar 48 fotografías | Scripts, registros de revisión, manifiesto |
| Examinar estabilidad | Diez repeticiones y tres ensayos retirando técnicas |
| Uso con revisión humana | Errores, métricas y demostración del prototipo |

Los resultados y gráficos de este informe corresponden al notebook guardado. Los CSV en `reportes/evidencia/` se recuperaron de sus tablas visibles y conservan su redondeo. Los archivos generados al ejecutar se guardan en `models/eft/`, `images/eft/` y `reportes/eft/`.

Las instrucciones de instalación y estructura se encuentran en [README.md](README.md). Los datasets y pesos no están físicamente incluidos en el paquete; se descargan o generan al ejecutar.

### Matriz de Responsabilidades

| Integrante | Tareas Realizadas |
|---|---|
| **Agustín Fernández** | Preparación y preprocesamiento del dataset, análisis exploratorio (EDA), validación de particiones, recopilación y organización de imágenes para el conjunto de prueba externo. |
| **Sebastián Salgado** | Implementación y ajuste de la CNN, aplicación de técnicas de regularización, optimización de hiperparámetros y análisis de las curvas de aprendizaje y estabilidad del entrenamiento. |
| **Eduardo Uribe** | Integración del Pipeline, entrenamiento y evaluación comparativa de MLP y CNN, validación con imágenes externas, análisis de métricas y errores, Grad-CAM, implementación del prototipo y documentación final del proyecto. |
