# Predicción de la Deserción Estudiantil en Educación Superior mediante Machine Learning: El Impacto de los Factores Socioeconómicos

## 1. Profundización de la Entrega 1

### Problema Refinado
La deserción estudiantil en la educación superior es un fenómeno multidimensional que genera profundas implicaciones académicas, sociales y económicas. Históricamente, los sistemas institucionales han intentado mitigar este problema centrándose en métricas de rendimiento académico, como las calificaciones y la inasistencia. Sin embargo, el abandono universitario no ocurre en un vacío; está intrínsecamente atravesado por las complejas realidades socioeconómicas y demográficas del estudiante. Si bien los actuales sistemas de predicción han comenzado a utilizar el *Machine Learning* para identificar tempranamente casos de riesgo, a menudo omiten o subrepresentan el peso de los factores estructurales (como las deudas del estudiante, la pérdida de becas o el nivel educativo familiar), lo que limita la comprensión integral del fenómeno y reduce la eficacia de las estrategias de retención temprana e intervención (Tinto, 1993; Alharthi et al., 2019).

### Pregunta de Investigación Refinada
¿Qué tan efectivos son los modelos de Machine Learning para predecir la deserción estudiantil en educación superior, y en qué medida las variables socioeconómicas disponibles contribuyen al desempeño predictivo e interpretativo del modelo?

### Revisión de la Literatura Fortalecida y Vacío de Investigación
El uso de *Machine Learning* (ML) en minería de datos educativos ha demostrado ser una herramienta formidable para pronosticar el abandono escolar (Romero & Ventura, 2020). Algoritmos de clasificación supervisada como *Random Forest*, Regresión Logística y *Support Vector Machines* han dominado la literatura reciente debido a su capacidad para detectar patrones complejos en repositorios de datos institucionales. Autores como Cho et al. (2023) y Contreras et al. (2023) han reportado precisiones predictivas superiores al 84% y 93% en diversas aplicaciones universitarias.

Sin embargo, tras una síntesis crítica de la literatura, emerge un patrón dominante y limitante: la priorización técnica de variables de expediente académico como principales predictores de la deserción. Este sesgo asume de forma subyacente que el rendimiento es el determinante definitivo. Existen, por tanto, vacíos metodológicos en una modelación predominantemente predictiva orientada únicamente a maximizar métricas como el *Accuracy*. Diversos estudios ignoran empíricamente que la renuncia universitaria está altamente mediada por la solvencia económica, las presiones externas y las dinámicas de capital cultural familiar. 

Esta falta de integración socioeconómica genera modelos altamente precisos estadísticamente, pero de escasa inteligibilidad institucional que restringen su capacidad para explicar *por qué* un estudiante podría abandonar sus estudios, independientemente de sus notas actuales. El vacío empírico recae entonces en la escasez de modelos que integren marcos analíticos basados en la importancia predictiva (*Feature Importance*) y la *Explicabilidad*, para ponderar adecuadamente la influencia sistemática de los factores socioeconómicos frente a los factores estrictamente académicos.

---

## 2. Sección de Metodología

### Enfoque del Estudio
La presente investigación adopta un diseño cuantitativo de tipo predictivo, sustentado en un conjunto de datos observacionales y de corte transversal. El diseño transita desde una arquitectura de clasificación pura hacia una óptica explicativa, alineándose con las tendencias actuales en *Educational Data Mining* de no solo predecir, sino interpretar los resultados.

### Datos
El análisis se fundamenta en el conjunto de acceso público *"Predict Students' Dropout and Academic Success"* proveído por el *UCI Machine Learning Repository*. Este *dataset* validado consiste en individuos de educación superior anonimizados y consolida información en tres grandes espectros:
*   **Académicos:** Unidades curriculares inscritas, notas del primer y segundo semestre.
*   **Demográficos:** Edad de matriculación y género.
*   **Socioeconómicos:** Posesión de becas (*Scholarship holder*), estado de morosidad administrativa (*Debtor*), estado de solvencia arancelaria (*Tuition fees up to date*) y el capital educativo de los tutores formativos.

La variable dependiente original (*Enrolled, Graduate, Dropout*) será tratada estadísticamente hacia una estructura binaria focal para clasificar eventos de deserción (*Dropout* = 1) versus la no deserción (*Graduate / Enrolled* = 0).

### Estrategia Metodológica
La ejecución aborda múltiples metodologías de preprocesamiento, que incluyen el tratamiento de desbalances en la variable de riesgo utilizando reponderación de matrices. Posteriormente, los datos se someterán a validación cruzada y particionamiento (*train-test split*) para prevenir los riesgos de sobreajuste de los clasificadores computacionales.

### Elección y Justificación del Modelo
Se implementarán colaborativamente dos algoritmos complementarios:
1.  **Regresión Logística:** Se defiende su utilización debido a su transparencia natural y alta capacidad interpretativa en la estadística clásica. Este método probabilístico permite aislar el impacto particular (coeficientes y *log-odds*) que variables determinantes—como el déficit en los pagos—tienen sobre el pronóstico del individuo.
2.  **Random Forest:** Seleccionado por su sólido manejo multivariado y robustez en frente de clases desequilibradas (Breiman, 2001). Fundamentalmente, este modelo de ensamble otorga las jerarquías de medición *Feature Importance*, un proceso de optimización para desglosar métricamente cuánto decae la certidumbre del modelo (medida de la impureza de Gini) si se omitieran variables sociales y económicas específicas.

### Limitaciones
El diseño reconoce tres limitantes estructuradas: (1) Se restringe al carácter observacional, lo que implica que las correlaciones establecidas evalúan asociaciones predictivas, impidiendo la declaratoria formal de interacciones causales directas; (2) la generalización global externa está sujeta a los márgenes institucionales o geográficos originales en los cuales se tabularon dichas muestras; (3) algunas dimensiones socioeconómicas presentes (como las características parentales) constituyen proyecciones o variables indirectas (*proxies*) acerca del verdadero contexto integral de la vulnerabilidad estudiantil.

---

## 3. Análisis Exploratorio de Datos (EDA)

### a. Pregunta de Investigación (Contexto)
Manejando como núcleo conductor la pregunta *"¿en qué medida las variables socioeconómicas y la carga académica contribuyen al desempeño predictivo?"*, el EDA inicia una criba analítica fundamental identificando la distribución estadística y los patrones crudos que nutrirán la fase de modelaje posterior.

### b. Subpreguntas Analíticas
*   ¿Existen diferencias porcentuales y desbalances subyacentes entre el margen general de estudiantes que continúan versus quienes desertan de su carga universitaria?
*   ¿Cómo se manifiesta en las tasas de deserción el poseer una solvencia institucional constante (mensualidades pagas, sin deudas, con becas) en comparación con estudiantes vulnerables económicamente?
*   ¿De qué manera afecta el rendimiento terminal del primer y segundo semestre a aquellos con riesgo crítico de abandono?

### c. Análisis Realizado
*   **Análisis univariado:** Se modeló probabilísticamente la distribución de la variable *Target Binario* posterior al preprocesamiento, confirmando el nivel base de ocurrencia del estado "deserción".
*   **Análisis bivariado:** Las gráficas analíticas estructuraron cruces explícitos de la condición categórica cruzando el *Target* contra los factores socioeconómicos centrales (*Scholarship holder, Debtor, Tuition fees estado*) por medio de mapas de *barplot*.
*   **Exploraciones adicionales:** Se construyó una matriz de correlación r-Pearson exclusiva para las columnas cuantitativas, permitiendo visualizar qué factores colisionan positivamente con abandonar, superando y descartando la redundancia general de atributos no concluyentes.

### d. Resultados e Interpretación
El análisis empírico generó pautas ineludibles que soportan la hipótesis central de la investigación sobre el peso social y académico:
*   La matriz estadística delinea un desbalance poblacional, reportando aproximadamente 2 casos de no deserción (permanencia / titulación) por cada 1 deserciones formales (~33% de fuga).
*   **Relevancia Socioeconómica:** Se hallaron barreras financieras inmensas en las tasas empíricas de abandono. Estudiantes clasificados como deudores institucionales (*Debtor=1*) o retrasados en pagos exponen una probabilidad abrumadora de deserción en los gráficos precompilados. Por contraste absoluto, la presencia de becas (*Scholarship*) interviene como un factor inmunológico excepcional que disminuye la ratio de *dropout* sustancialmente.
*   **Aspectos Académicos:** El rendimiento formal se preserva como determinante analítico sólido; el mapa de *boxplots* refleja dispersiones notorias alertando que aquellos que fallaron en puntajes de los dos primeros semestres poseen incidencias fatales sobre su continuidad institucional posterior.

### e. Implicaciones para el Modelo Predictivo
Basado en las conclusiones recabadas por la etapa de entendimiento de datos (EDA), emergen disposiciones matemáticas cruciales antes de alimentar el sistema de Machine Learning:
1.  **Regulación de Desbalance (Class Imbalance Management):** Dado la asimetría de 2:1 entre los espectros, el modelo deberá integrarse con directrices como *SMOTE* o la inducción de `class_weight='balanced'` nativo del algoritmo para castigar numéricamente y evitar que la Inteligencia Artificial ignore a la minoría vulnerable.
2.  **Optimización Estricta de la Métrica *Recall*:** Las configuraciones se orientarán a optimizar las curvas de rendimiento falso negativo, donde un margen alto de sensiblidad institucional de advertir deserciones prevalezca.
3.  **Preparación del Preprocesamiento de Codificación (*Feature Pipeline*):** El registro numérico empírico expuestos de las certificaciones parentales deberá ser ajustado de antemano vía estratificación (*One-Hot Encoding*), eliminando ruido estadístico previo y consolidando a las dimensiones *socioeconómicas* como el enfoque primordial analítico de las Regresiones Logísticas propuestas y visualizaciones del Random Forest subsiguiente.

---

## 4. Resultados del Modelado

Se implementaron y evaluaron dos modelos competitivos (Regresión Logística y Random Forest) utilizando un particionamiento de datos 70/30 y técnicas de control de sobreajuste.

### a. Desempeño General y Control de Overfitting
Los modelos mostraron una alta capacidad de generalización, con una diferencia mínima entre el desempeño en entrenamiento y prueba:
*   **Regresión Logística:** Accuracy Test = 84.79% (Train = 84.21%)
*   **Random Forest:** Accuracy Test = 84.94% (Train = 87.21%)
*   *Interpretación:* La estabilidad de las métricas confirma que el modelo no se ha "memorizado" los datos y es capaz de predecir casos nuevos con alta fiabilidad.

### b. Métricas de Clasificación (Foco en el Riesgo)
Dada la naturaleza del problema, se priorizó el **Recall** para asegurar la identificación del mayor número posible de estudiantes en riesgo de deserción:
*   **Recall (Dropout):** 81% (LogReg) y 80% (Random Forest).
*   **ROC-AUC:** Ambos modelos superaron el **0.90**, lo que indica una excelente capacidad de discriminación entre las clases.

### c. Importancia de las Variables (Feature Importance)
El análisis del modelo Random Forest permitió jerarquizar los factores que más influyen en la deserción:
1.  **Rendimiento Académico (Unidades Aprobadas en 2do Semestre):** Es el predictor individual más fuerte.
2.  **Solvencia Arancelaria (Tuition fees up to date):** Se posiciona como el cuarto factor más importante, confirmando la importancia de los factores socioeconómicos.
3.  **Edad al ingreso y Deuda:** También muestran una contribución significativa al riesgo.

---

## 5. Discusión y Conclusiones

La investigación demuestra que los modelos de *Machine Learning* son herramientas altamente efectivas para la detección temprana de la deserción universitaria. 

1.  **Validación de la Hipótesis Socioeconómica:** Los resultados confirman que las variables de solvencia financiera (`Tuition fees up to date`, `Debtor`) y apoyo institucional (`Scholarship holder`) son determinantes críticos que, al integrarse con el rendimiento académico, permiten una visión más holística del riesgo.
2.  **Explicabilidad vs Precisión:** Mientras que el Random Forest ofrece un ligero margen superior en AUC, la Regresión Logística proporciona una transparencia valiosa para la toma de decisiones institucionales basada en coeficientes directos.
3.  **Hacia una Intervención Temprana:** La capacidad de los modelos para identificar el 80-81% de los casos de deserción (Recall) sugiere que las universidades podrían reducir drásticamente el abandono escolar mediante sistemas de alerta temprana que monitoricen no solo las notas, sino también los indicadores de vulnerabilidad económica detectados en este estudio.

---

## Referencias

*   Alharthi, A. A. A., Spruit, M. R., & Janzen, A. W. (2019). Early prediction of student dropout using machine learning: A systematic review. *Computers & Education*, 137, 34-45.
*   Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
*   Cho, Y. S., et al. (2023). A study on dropout prediction for university students using machine learning. *International Journal of Educational Technology*.
*   Contreras, J. J., et al. (2023). Drop-out prediction in higher education using empirical imbalanced dataset. *Educational Data Mining Review*.
*   Provost, F., & Fawcett, T. (2013). *Data science for business: What you need to know about data mining and data-analytic thinking*. O'Reilly Media.
*   Romero, C., & Ventura, S. (2020). Educational data mining and learning analytics: An updated survey. *WIREs Data Mining and Knowledge Discovery*, 10(3).
*   Tinto, V. (1993). *Leaving college: Rethinking the causes and cures of student attrition*. University of Chicago Press.
