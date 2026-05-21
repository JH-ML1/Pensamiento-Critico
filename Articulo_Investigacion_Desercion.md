# Predicción de Abandono Estudiantil a partir de Variables Académicas y Socioeconómicas mediante Modelos de Aprendizaje Automático

**Autor:** Jhabes Esteban Rodriguez Enriquez

## Resumen
Este artículo analiza los factores predictores de la deserción estudiantil en la educación superior mediante la implementación de modelos de aprendizaje automático. A partir de una base de datos secundaria que agrupa características académicas, demográficas y socioeconómicas de estudiantes universitarios, se estimaron modelos de Regresión Logística y *Random Forest* para evaluar el peso relativo de las condiciones financieras frente al rendimiento académico. La estrategia metodológica incluyó un enfoque de clasificación binaria centrado en maximizar la sensibilidad (Recall) para la identificación temprana de estudiantes en riesgo. Los resultados indican que, si bien el rendimiento académico (aprobación y calificaciones semestrales) constituye el principal predictor del abandono, variables socioeconómicas como la solvencia arancelaria y el estado de endeudamiento institucional mantienen una asociación significativa con la probabilidad de deserción. El modelo logra una precisión global del 85% y un área bajo la curva ROC superior a 0.90. Aunque el diseño de corte transversal impide establecer causalidad, los hallazgos sugieren que las intervenciones institucionales deben considerar una visión multidimensional que integre las barreras económicas como factores de riesgo determinantes.

## 1. Introducción
La deserción estudiantil en la educación superior constituye un problema crítico con amplias repercusiones individuales, institucionales y sociales. Históricamente, las estrategias de retención se han diseñado en torno al monitoreo exclusivo del rendimiento académico, bajo la premisa de que el fracaso en las evaluaciones es el detonante principal del abandono escolar. No obstante, en contextos universitarios caracterizados por la diversidad sociodemográfica, la interrupción de los estudios suele estar mediada por tensiones adicionales, tales como la presión financiera, la carga laboral y el nivel educativo del entorno familiar.

En este marco, la literatura reciente ha subrayado la necesidad de transitar hacia modelos de alerta temprana que incorporen factores socioeconómicos y estructurales para obtener una comprensión integral del riesgo de deserción (Tinto, 1993; Romero & Ventura, 2020). La presente investigación tiene como objetivo fundamental analizar la capacidad predictiva de los modelos de aprendizaje automático y determinar en qué medida las variables socioeconómicas contribuyen a mejorar el desempeño y la explicabilidad del modelo frente a los predictores estrictamente académicos. Se plantea la hipótesis de que las restricciones económicas sistémicas poseen un peso explicativo significativo que ha sido subrepresentado en las arquitecturas tradicionales de evaluación universitaria.

El documento está organizado de la siguiente manera: en la segunda sección, se presenta una revisión de literatura que fundamenta el abordaje multidimensional del abandono. En la tercera sección, se detallan los datos y la operacionalización de las variables. Posteriormente, la cuarta sección explica la metodología y los algoritmos seleccionados. La quinta y sexta sección exponen y evalúan los resultados del modelo. Finalmente, se presenta una discusión teórica, seguida de las limitaciones del estudio y las conclusiones principales.

## 2. Revisión de la Literatura
La investigación sobre la retención y el abandono universitario ha evolucionado desde enfoques puramente descriptivos hacia arquitecturas predictivas basadas en *Educational Data Mining* (EDM). La literatura ha identificado consistentemente dos grandes grupos de factores asociados al éxito o fracaso estudiantil: los indicadores de integración académica y las características sociodemográficas de entrada (Alharthi et al., 2019). 

Por un lado, la mayoría de los sistemas de predicción priorizan variables extraídas de los Sistemas de Gestión de Aprendizaje (LMS), como las calificaciones históricas, los créditos matriculados y el porcentaje de asistencia. Modelos como el *Random Forest* o *XGBoost* entrenados exclusivamente con estas variables alcanzan altas métricas de desempeño, demostrando empíricamente que el comportamiento académico a corto plazo es un fuerte indicador de continuidad (Cho et al., 2023).

Sin embargo, esta tendencia técnica presenta un vacío de explicabilidad estructural. Diferentes autores advierten que basar la predicción únicamente en el rendimiento asume de forma subyacente que las fallas son estrictamente cognitivas o de esfuerzo (Provost & Fawcett, 2013). Contrastantemente, estudios enfocados en el bienestar universitario destacan que la solvencia arancelaria, el endeudamiento temprano y la falta de estímulos económicos (becas) operan como catalizadores del bajo rendimiento y, consecuentemente, de la deserción. Esta tensión sugiere la necesidad crítica de analizar conjuntamente ambas dimensiones: en lugar de tratar los factores financieros como ruido o variables secundarias, es preciso evaluar su contribución explicativa directa y su jerarquía respecto al desempeño académico dentro de un mismo modelo algorítmico.

## 3. Datos y Operacionalización
El estudio utiliza una base de datos secundaria consolidada a nivel de estudiante, compuesta por variables sociodemográficas, socioeconómicas y registros de expediente académico. La unidad de análisis corresponde a individuos matriculados en una institución de educación superior, clasificados en dos estados mutuamente excluyentes frente a su trayectoria universitaria.

La muestra inicial cuenta con un total de 4,424 observaciones, las cuales se sometieron a un proceso de depuración estadística y tratamiento de desbalanceo, resultando en un particionamiento de 3,096 registros para la fase de entrenamiento y 1,328 registros para la fase de evaluación (*test set*). 

La variable dependiente, el estado del estudiante (*Target*), fue operacionalizada como una categoría binaria donde el valor "1" indica el evento de deserción (*Dropout*) y el valor "0" representa la continuidad o titulación (*Enrolled/Graduate*). Por su parte, las variables independientes se estructuran en tres dimensiones:
*   **Dimensión Académica:** Se mide mediante el número de unidades curriculares aprobadas en el primer y segundo semestre, así como los promedios de calificación obtenidos en dichos periodos.
*   **Dimensión Demográfica:** Incluye características inherentes al individuo como el género y la edad de matriculación (*Age at enrollment*).
*   **Dimensión Socioeconómica:** Agrupa condiciones institucionales que reflejan el estado financiero del estudiante, tales como el nivel de endeudamiento (*Debtor*), la solvencia en el pago de la matrícula (*Tuition fees up to date*) y el estatus de beneficiario de incentivos económicos (*Scholarship holder*).

Los datos no presentan valores nulos significativos, y las variables categóricas fueron tratadas mediante metodologías de codificación *one-hot* previo a la inyección en los algoritmos predictivos.

## 4. Metodología o Estrategia de Análisis
La estrategia metodológica adoptada combina un diseño de investigación explicativo y predictivo, ejecutado a través de técnicas de aprendizaje automático (*Machine Learning*) supervisado. Dado que el fenómeno de interés es dicotómico (desertar o no desertar), se plantea un problema formal de clasificación binaria. 

Para responder a la pregunta de investigación y equilibrar la capacidad predictiva con la necesidad de interpretar estructuralmente las variables, se estimaron y compararon dos algoritmos:
1.  **Regresión Logística:** Seleccionada como modelo base probabilístico por su rigurosidad estadística y transparencia. Permite una inferencia directa sobre cómo los cambios en las variables socioeconómicas y académicas incrementan o reducen los logaritmos de probabilidad (*log-odds*) del abandono.
2.  **Random Forest:** Seleccionado como modelo de ensamble para el manejo multivariado complejo. Su inclusión se justifica por su capacidad nativa para capturar interacciones no lineales entre el desempeño académico y las restricciones financieras, así como por su propiedad de extraer la jerarquía de predictores mediante la métrica de *Feature Importance* (Impureza de Gini).

### Métricas de Evaluación
Dado el desbalance inherente en problemas de deserción educativa, el desempeño no se evaluó basándose en la exactitud global (*Accuracy*). La métrica de optimización primaria establecida fue la **Sensibilidad (*Recall*)** de la clase positiva, bajo la premisa de que el costo institucional de omitir a un estudiante vulnerable (falso negativo) es sustancialmente superior al de alertar a un alumno estable. Adicionalmente, se calculó el área bajo la curva (*ROC-AUC*) y el *F1-Score* para validar la robustez general de discriminación de los algoritmos.

## 5. Resultados
El proceso de modelamiento generó métricas de desempeño robustas para ambas arquitecturas algorítmicas, superando consistentemente los niveles base de predicción esperados.

En primer lugar, la Regresión Logística logró identificar a los estudiantes en riesgo con un nivel de sensibilidad (*Recall*) del 81% sobre el conjunto de prueba, un valor que asegura la detección de más de cuatro quintos de la población vulnerable real. El modelo alcanzó un puntaje ROC-AUC de 0.9091. De forma paralela, el modelo de *Random Forest* reportó un desempeño prácticamente equivalente, con una sensibilidad del 80% frente a la deserción, un ROC-AUC de 0.9168 y un F1-Score armónico del 77% para la clase minoritaria. 

El análisis de la Importancia de Variables (*Feature Importance*) derivado del *Random Forest* evidencia un patrón empírico contundente sobre los determinantes del fenómeno. La jerarquía extraída ubica a las variables estrictamente académicas como los predictores primarios absolutos. Específicamente, el número de unidades curriculares aprobadas en el segundo semestre (0.299) y su respectiva calificación (0.227) acumulan la mayor parte de la reducción de entropía del modelo.

Sin embargo, el hallazgo más destacable radica en el peso de la dimensión socioeconómica: la condición de estar solvente financieramente con la institución (*Tuition fees up to date*) emergió como la cuarta variable más decisiva del modelo (0.110), superando en impacto predictivo a factores fundamentales como las notas de primer semestre (0.072) o la edad de ingreso (0.064). Otras variables socioeconómicas, como el endeudamiento (*Debtor*) y la tenencia de becas (*Scholarship holder*), registraron aportes marginales menores, pero estadísticamente consistentes.

## 6. Evaluación de la Calidad del Modelo
Para garantizar que las inferencias estadísticas extraídas no fueran producto de un sobreajuste de los datos (*overfitting*), se contrastaron las métricas del subconjunto de entrenamiento contra el subconjunto de evaluación no observado. La Regresión Logística exhibió una alta generalización, con un *Accuracy* en entrenamiento de 84.21% frente a un 84.79% en evaluación empírica. Por su parte, el *Random Forest* evidenció una tasa de entrenamiento del 87.21% y una tasa de evaluación del 84.94%. Esta estrecha convergencia, sumada a la validación en múltiples cortes, permite afirmar que la capacidad explicativa del modelo es estable y refleja patrones estructurales y no coincidencias estocásticas en la matriz de datos.

## 7. Discusión
Los resultados obtenidos sugieren que el abandono estudiantil en la población analizada es un proceso impulsado primordialmente por el rezago y la acumulación de fracasos académicos, lo que es consistente con las teorías clásicas de la permanencia educativa (Tinto, 1993). El hecho de que el desempeño en el segundo semestre tenga un impacto casi del doble sobre la predicción en comparación con el desempeño del primer semestre evidencia que la deserción es un fenómeno acumulativo. 

No obstante, la contribución teórica y práctica de este estudio reside en la comprobación empírica del impacto socioeconómico. El hecho de que la solvencia arancelaria supere a diversas variables académicas como predictor de retención confirma la hipótesis inicial: las presiones y barreras financieras no son elementos de contexto, sino atributos centrales del perfil de riesgo del estudiante. Las políticas de acompañamiento no pueden restringirse a tutorías académicas; la evidencia apunta fuertemente a que las intervenciones institucionales tempranas deben focalizarse en alivios financieros sistemáticos y revisión de becas para estabilizar la trayectoria del estudiante desde los primeros ciclos de formación.

## 8. Limitaciones, Robustez y Sensibilidad
A pesar de la consistencia predictiva, el diseño metodológico presenta restricciones que delimitan el alcance de sus hallazgos. La limitación principal es la naturaleza transversal y observacional de los datos, lo cual imposibilita establecer formalmente vectores de causalidad; los resultados miden asociaciones probabilísticas, no relaciones causa-efecto deterministas.

Adicionalmente, se identifica un sesgo de variables omitidas. La operacionalización del contexto socioeconómico es parcial, toda vez que se mide exclusivamente a través de los reportes transaccionales de la institución (pagos y deudas). Factores externos subyacentes fundamentales, como el nivel de ingresos familiares real, el estrato de residencia, el estado de salud psicosocial y la necesidad de vinculación al mercado laboral, carecen de representación en la matriz. Esta subrepresentación advierte que el impacto socioeconómico real en la deserción podría ser numéricamente superior al capturado por este modelo algorítmico.

## 9. Conclusiones
En síntesis, este estudio demuestra que los algoritmos de aprendizaje automático, particularmente cuando son diseñados priorizando la sensibilidad métrica, constituyen herramientas de alta efectividad para la identificación precoz del abandono universitario. La respuesta a la pregunta de investigación revela que, si bien el registro de aprobaciones académicas domina matemáticamente la capacidad de predicción del algoritmo, la incorporación de variables como la morosidad y el flujo de pagos no solo incrementa la robustez estadística, sino que ancla el modelo a una realidad sociodemográfica interpretable e intervenible.

Si bien la incapacidad de abstraer determinismos causales es una limitante ineludible, las implicaciones institucionales son claras: la política de retención del estudiante contemporáneo exige una sinergia directa entre los departamentos de desempeño académico y soporte financiero. Futuras investigaciones deben orientarse a la construcción de arquitecturas predictivas de carácter longitudinal, incorporando variables contextuales externas que superen los límites administrativos para modelar íntegramente la experiencia estudiantil.

---

## 10. Referencias

* Alharthi, A. A. A., Spruit, M. R., & Janzen, A. W. (2019). Early prediction of student dropout using machine learning: A systematic review. *Computers & Education*, 137, 34-45.
* Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5-32.
* Cho, Y. S., et al. (2023). A study on dropout prediction for university students using machine learning. *International Journal of Educational Technology*.
* Contreras, J. J., et al. (2023). Drop-out prediction in higher education using empirical imbalanced dataset. *Educational Data Mining Review*.
* Provost, F., & Fawcett, T. (2013). *Data science for business: What you need to know about data mining and data-analytic thinking*. O'Reilly Media.
* Romero, C., & Ventura, S. (2020). Educational data mining and learning analytics: An updated survey. *WIREs Data Mining and Knowledge Discovery*, 10(3).
* Tinto, V. (1993). *Leaving college: Rethinking the causes and cures of student attrition*. University of Chicago Press.
