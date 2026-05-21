# -*- coding: utf-8 -*-
"""
Genera PDF articulo cientifico: dos columnas, tablas corregidas, graficas EDA.
"""
from fpdf import FPDF
import unicodedata, textwrap

def sanitize(text):
    text = text.replace('\u2014','-').replace('\u2013','-')
    text = text.replace('\u201c','"').replace('\u201d','"')
    text = text.replace('\u2018',"'").replace('\u2019',"'")
    text = unicodedata.normalize('NFKD', text)
    return text.encode('latin-1','ignore').decode('latin-1')

# ── content ───────────────────────────────────────────────────────────────────

TITLE  = ("Prediccion de Abandono Estudiantil a partir de Variables "
          "Academicas y Socioeconomicas mediante Modelos de Aprendizaje Automatico")
AUTHOR = "Jhabes Esteban Rodriguez Enriquez"
JOURNAL= "Articulo Cientifico - Pensamiento Critico | 2026"

ABSTRACT = (
    "Este articulo analiza los factores predictores de la desercion estudiantil en la "
    "educacion superior mediante modelos de aprendizaje automatico. A partir de una "
    "base de datos secundaria con caracteristicas academicas, demograficas y "
    "socioeconomicas de estudiantes universitarios, se estimaron modelos de Regresion "
    "Logistica y Random Forest para evaluar el peso relativo de las condiciones "
    "financieras frente al rendimiento academico. La estrategia se baso en un enfoque "
    "de clasificacion binaria optimizando la Sensibilidad (Recall). Los resultados "
    "indican que el rendimiento academico es el principal predictor del abandono, pero "
    "variables socioeconomicas como la solvencia arancelaria mantienen una asociacion "
    "significativa. El modelo alcanza una precision global del 85% y ROC-AUC > 0.90. "
    "Los hallazgos sugieren que las intervenciones institucionales deben integrar "
    "barreras economicas como factores de riesgo determinantes."
)
KEYWORDS = ("Palabras clave: desercion estudiantil, aprendizaje automatico, "
            "factores socioeconomicos, Random Forest, Regresion Logistica.")

# Each element: ("SECTION TITLE", [list of content blocks])
# Content blocks are dicts: {"type": "text"|"table"|"image", "content": ...}
SECTIONS = [
  ("1. INTRODUCCION", [
    {"type":"text","content":(
      "La desercion estudiantil en la educacion superior constituye un problema critico "
      "con amplias repercusiones individuales, institucionales y sociales. "
      "Historicamente, las estrategias de retencion se han disenado en torno al "
      "monitoreo del rendimiento academico, ignorando que la interrupcion de los "
      "estudios suele estar mediada por presiones financieras, carga laboral y el "
      "nivel educativo del entorno familiar (Tinto, 1993).\n\n"
      "La presente investigacion busca analizar la capacidad predictiva de los modelos "
      "de aprendizaje automatico y determinar en que medida las variables "
      "socioeconomicas contribuyen a mejorar el desempeno y la explicabilidad del "
      "modelo frente a los predictores estrictamente academicos.\n\n"
      "Pregunta de investigacion: En que medida las variables socioeconomicas y "
      "financieras mejoran tanto el desempeno predictivo como la interpretabilidad del "
      "modelo frente a los predictores puramente academicos en la prediccion de "
      "desercion universitaria?\n\n"
      "El documento se organiza asi: seccion 2, revision de literatura; seccion 3, "
      "datos y operacionalizacion; seccion 4, metodologia; secciones 5 y 6, "
      "resultados y evaluacion; finalmente, discusion, limitaciones y conclusiones."
    )},
  ]),

  ("2. REVISION DE LA LITERATURA", [
    {"type":"text","content":(
      "La investigacion en Educational Data Mining (EDM) ha identificado dos grandes "
      "grupos de predictores del abandono: los indicadores de integracion academica "
      "y las caracteristicas sociodemograficas (Alharthi et al., 2019). La mayoria "
      "de sistemas predictivos priorizan calificaciones y creditos matriculados, "
      "logrando altas metricas con modelos como Random Forest o XGBoost (Cho et al., "
      "2023). Sin embargo, esta tendencia presenta un vacio de explicabilidad "
      "estructural: asumir que las fallas son puramente cognitivas ignora que la "
      "solvencia arancelaria y el endeudamiento temprano operan como catalizadores "
      "del bajo rendimiento (Provost & Fawcett, 2013).\n\n"
      "Esta tension exige analizar conjuntamente ambas dimensiones, evaluando la "
      "contribucion explicativa directa de los factores financieros dentro de un "
      "mismo modelo algoritmico que combine interpretabilidad con capacidad no "
      "lineal (Romero & Ventura, 2020)."
    )},
  ]),

  ("3. DATOS Y OPERACIONALIZACION", [
    {"type":"text","content":(
      "El estudio usa una base de datos secundaria del repositorio UCI Machine "
      "Learning Repository ('Predict Students Dropout and Academic Success'), "
      "con 4,424 observaciones a nivel de estudiante. Tras depuracion y tratamiento "
      "del desbalanceo de clases (proporcion 2:1), se particionaron 3,096 registros "
      "para entrenamiento y 1,328 para evaluacion.\n\n"
      "Variable dependiente: estado binario del estudiante (1 = Desercion, "
      "0 = Continuidad/Titulacion). Variables independientes en tres dimensiones:\n\n"
      "- Academica: unidades curriculares aprobadas 1er y 2do semestre; promedios.\n"
      "- Demografica: genero y edad de matriculacion.\n"
      "- Socioeconomica: endeudamiento (Debtor), solvencia arancelaria "
      "(Tuition fees up to date), beneficiario de beca (Scholarship holder).\n\n"
      "La Figura 1 ilustra la distribucion general de la desercion y el impacto "
      "diferencial de los factores socioeconomicos sobre la probabilidad de abandono."
    )},
    {"type":"image","content":"eda_socio.png",
     "caption":"Figura 1. Distribucion de desercion y factores socioeconomicos (EDA)."},
  ]),

  ("4. METODOLOGIA", [
    {"type":"text","content":(
      "La estrategia metodologica combina un diseno explicativo y predictivo mediante "
      "aprendizaje automatico supervisado. Se plantea un problema de clasificacion "
      "binaria con dos algoritmos complementarios:\n\n"
      "Regresion Logistica: modelo base probabilistico, transparente. Permite "
      "inferencia directa sobre como las variables socioeconomicas y academicas "
      "afectan los log-odds del abandono.\n\n"
      "Random Forest: modelo de ensamble que captura interacciones no lineales y "
      "extrae la jerarquia de predictores mediante Feature Importance "
      "(Impureza de Gini) (Breiman, 2001). Esta propiedad es clave para cuantificar "
      "el peso de los factores socioeconomicos vs. academicos.\n\n"
      "Dado el desbalanceo de clases, la metrica principal de optimizacion es la "
      "Sensibilidad (Recall): el costo de omitir un estudiante vulnerable supera al "
      "de generar una alerta falsa. Se complementa con ROC-AUC y F1-Score. "
      "El desbalanceo se maneja con class_weight='balanced'."
    )},
  ]),

  ("5. RESULTADOS", [
    {"type":"text","content":(
      "Ambos modelos superaron los niveles base de prediccion esperados. La Tabla 1 "
      "resume las metricas de desempeno obtenidas en el conjunto de prueba (n=1,328)."
    )},
    {"type":"table","content":(
      "Tabla 1. Metricas en conjunto de prueba\n"
      "Modelo         |Recall|Prec.|F1  |AUC\n"
      "Reg.Logistica  | 0.81 | 0.74|0.77|0.909\n"
      "Random Forest  | 0.80 | 0.75|0.77|0.917"
    )},
    {"type":"text","content":(
      "La Regresion Logistica identifico el 81% de los estudiantes en riesgo real. "
      "El Random Forest obtuvo el mayor ROC-AUC (0.917), indicando superior capacidad "
      "de discriminacion global.\n\n"
      "El hallazgo central emerge del analisis de Feature Importance (Figura 2): "
      "la variable 'Pagos al Dia' (Tuition fees up to date) es el cuarto predictor "
      "mas importante del modelo, superando a las calificaciones del primer semestre "
      "y a la edad de ingreso. Esto confirma empiricamente que las barreras "
      "financieras son atributos centrales del perfil de riesgo, no mero contexto."
    )},
    {"type":"image","content":"model_results.png",
     "caption":"Figura 2. Matriz de confusion y Feature Importance del Random Forest."},
    {"type":"text","content":(
      "La Figura 3 muestra la distribucion de calificaciones segun estado de "
      "desercion. Los estudiantes que abandonaron concentran sus notas en rangos "
      "bajos, mientras quienes permanecen presentan distribuciones mas altas, "
      "patron consistente con el peso predominante de las variables academicas."
    )},
    {"type":"image","content":"eda_acad.png",
     "caption":"Figura 3. Distribucion de calificaciones y correlaciones (EDA academico)."},
  ]),

  ("6. EVALUACION DEL MODELO", [
    {"type":"text","content":(
      "Para verificar ausencia de sobreajuste, se contrastaron metricas de "
      "entrenamiento vs. evaluacion:"
    )},
    {"type":"table","content":(
      "Tabla 2. Control de overfitting\n"
      "Modelo        |Train Acc.|Test Acc.|Delta\n"
      "Reg.Logistica |  84.21%  |  84.79% |+0.58%\n"
      "Random Forest |  87.21%  |  84.94% |-2.27%"
    )},
    {"type":"text","content":(
      "La convergencia entre conjuntos confirma que los patrones capturados son "
      "estructurales. La diferencia de 2.27% en Random Forest es aceptable y "
      "caracteristica de modelos de ensamble con baja varianza."
    )},
  ]),

  ("7. DISCUSION", [
    {"type":"text","content":(
      "Los resultados son consistentes con la teoria clasica de permanencia "
      "educativa (Tinto, 1993): el abandono es un fenomeno acumulativo impulsado "
      "por el rezago academico. El mayor peso del segundo semestre frente al primero "
      "lo confirma.\n\n"
      "La contribucion central del estudio es la comprobacion empirica del impacto "
      "socioeconomico: 'Pagos al Dia' supera a las calificaciones del primer "
      "semestre como predictor. Las barreras financieras no son contexto; son "
      "predictores estructurales. Las politicas de retencion deben incluir alivios "
      "financieros y revision de becas desde los primeros ciclos.\n\n"
      "Los valores ROC-AUC obtenidos (0.91-0.92) son competitivos con la literatura "
      "en EDM, que reporta rangos entre 0.80 y 0.95 segun contexto institucional "
      "(Alharthi et al., 2019; Cho et al., 2023)."
    )},
  ]),

  ("8. LIMITACIONES", [
    {"type":"text","content":(
      "El caracter transversal y observacional de los datos impide establecer "
      "relaciones causales; los resultados expresan asociaciones probabilisticas.\n\n"
      "La operacionalizacion socioeconomica es parcial: se mide solo a traves de "
      "transacciones institucionales, omitiendo ingresos familiares reales, estrato "
      "de residencia, carga laboral y salud psicosocial. El impacto real de lo "
      "socioeconomico podria ser mayor al capturado.\n\n"
      "La generalizacion a otros sistemas universitarios debe hacerse con cautela."
    )},
  ]),

  ("9. CONCLUSIONES", [
    {"type":"text","content":(
      "Los modelos de aprendizaje automatico, disenados priorizando la Sensibilidad, "
      "son herramientas efectivas para la identificacion precoz del abandono "
      "universitario. La pregunta de investigacion se responde afirmativamente: "
      "la inclusion de variables socioeconomicas como la solvencia arancelaria "
      "mejora la robustez estadistica y produce un modelo mas intervenible.\n\n"
      "La politica de retencion estudiantil exige sinergia entre apoyo academico y "
      "financiero. Futuras investigaciones deben incorporar disenos longitudinales "
      "y variables contextuales externas que modelen integralmente la experiencia "
      "del estudiante y permitan aproximaciones causales mas rigurosas."
    )},
  ]),
]

REFERENCES = [
    "Alharthi, A. A. A., Spruit, M. R., & Janzen, A. W. (2019). Early prediction of",
    "  student dropout using ML: A systematic review. Computers & Education, 137.",
    "Breiman, L. (2001). Random forests. Machine Learning, 45(1), 5-32.",
    "Cho, Y. S., et al. (2023). Dropout prediction for university students using ML.",
    "  International Journal of Educational Technology.",
    "Provost, F., & Fawcett, T. (2013). Data science for business. O'Reilly Media.",
    "Romero, C., & Ventura, S. (2020). Educational data mining and learning analytics:",
    "  An updated survey. WIREs Data Mining and Knowledge Discovery, 10(3).",
    "Tinto, V. (1993). Leaving college: Rethinking the causes and cures of student",
    "  attrition. University of Chicago Press.",
]

# ── PDF class ─────────────────────────────────────────────────────────────────

class JournalPDF(FPDF):
    COL_W   = 84        # column content width
    COL_GAP = 7
    L_X     = 15        # left margin
    R_X     = 15 + 84 + 7  # = 106

    def __init__(self):
        super().__init__('P','mm','A4')
        self.set_margins(15, 20, 15)
        self.set_auto_page_break(True, margin=20)
        self._col = 0
        self._col_top = 30

    # ── header / footer ───────────────────────────────────────────────────────
    def header(self):
        self.set_draw_color(180,0,0)
        self.set_line_width(0.8)
        self.line(15,15,195,15)
        self.set_font('Helvetica','I',7.5)
        self.set_text_color(120,120,120)
        self.set_y(16.5)
        self.cell(0,4,sanitize(JOURNAL),align='R')
        self.ln(2)

    def footer(self):
        self.set_y(-14)
        self.set_draw_color(180,0,0)
        self.set_line_width(0.4)
        self.line(15,self.get_y(),195,self.get_y())
        self.set_font('Helvetica','I',7.5)
        self.set_text_color(120,120,120)
        self.cell(0,6,f'Pagina {self.page_no()}',align='C')

    # ── column helpers ────────────────────────────────────────────────────────
    def col_x(self):
        return self.L_X if self._col == 0 else self.R_X

    def space_left(self):
        return self.h - self.b_margin - self.get_y()

    def check_break(self, needed):
        if self.get_y() + needed > self.h - self.b_margin:
            if self._col == 0:
                self._col = 1
                self.set_y(self._col_top)
                self.set_x(self.R_X)
            else:
                self.add_page()
                self._col = 0
                self._col_top = self.get_y()
                self.set_x(self.L_X)

    def start_two_col(self):
        self._col = 0
        self._col_top = self.get_y() + 3
        self.set_x(self.L_X)

    # ── rendering helpers ─────────────────────────────────────────────────────
    def render_section_title(self, text):
        text = sanitize(text)
        self.check_break(12)
        self.ln(3)
        self.set_x(self.col_x())
        self.set_font('Helvetica','B',9.5)
        self.set_text_color(180,0,0)
        self.multi_cell(self.COL_W, 5, text, align='L')
        y = self.get_y()
        self.set_draw_color(200,0,0)
        self.set_line_width(0.25)
        self.line(self.col_x(), y, self.col_x()+self.COL_W, y)
        self.ln(2)
        self.set_x(self.col_x())
        self.set_text_color(25,25,25)

    def render_text(self, text):
        text = sanitize(text)
        self.set_font('Helvetica','',8.5)
        self.set_text_color(25,25,25)
        for para in text.split('\n\n'):
            lines = para.split('\n')
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                # estimate lines needed
                chars_per_line = int(self.COL_W / 2.05)
                est_lines = max(1, -(-len(line)//chars_per_line))  # ceiling div
                self.check_break(est_lines * 4.6 + 1)
                self.set_x(self.col_x())
                self.multi_cell(self.COL_W, 4.6, line, align='J')
                self.set_x(self.col_x())
            self.ln(1.5)
            self.set_x(self.col_x())

    def render_table(self, text):
        """Fixed-width table inside a bordered box, strictly within column."""
        text = sanitize(text)
        lines = [l for l in text.strip().split('\n')]
        if not lines:
            return

        # measure box
        font_size = 7.2
        row_h = 4.2
        pad_x = 2.5
        pad_y = 2
        # max chars we can fit
        self.set_font('Courier','',font_size)
        max_w = self.COL_W - 2*pad_x

        # wrap each line to max_w using char-width estimate
        # Courier at 7.2pt: approx 1.98mm per char
        char_w = 1.98
        max_chars = int(max_w / char_w)

        wrapped = []
        for line in lines:
            if len(line) <= max_chars:
                wrapped.append(line)
            else:
                # wrap manually
                while len(line) > max_chars:
                    wrapped.append(line[:max_chars])
                    line = '  ' + line[max_chars:]
                wrapped.append(line)

        box_h = len(wrapped)*row_h + 2*pad_y
        self.check_break(box_h + 5)

        x0 = self.col_x()
        y0 = self.get_y()

        # draw box
        self.set_fill_color(245,245,245)
        self.set_draw_color(180,0,0)
        self.set_line_width(0.25)
        self.rect(x0, y0, self.COL_W, box_h, 'DF')

        # title line in bold (first line)
        self.set_y(y0 + pad_y)
        for i, line in enumerate(wrapped):
            self.set_x(x0 + pad_x)
            if i == 0:
                self.set_font('Courier','B',font_size)
            else:
                self.set_font('Courier','',font_size)
            self.set_text_color(20,20,20)
            self.cell(max_w, row_h, line[:max_chars], ln=1)

        self.ln(3)
        self.set_x(self.col_x())
        self.set_text_color(25,25,25)

    def render_image(self, filename, caption):
        caption = sanitize(caption)
        # images are full column width; estimate height keeping aspect ratio
        img_w = self.COL_W
        img_h = img_w * 0.55   # rough 16:9-ish ratio

        self.check_break(img_h + 10)
        x0 = self.col_x()
        y0 = self.get_y()

        try:
            self.image(filename, x=x0, y=y0, w=img_w, h=img_h)
        except Exception as e:
            # fallback placeholder
            self.set_fill_color(235,235,235)
            self.rect(x0, y0, img_w, img_h, 'F')
            self.set_xy(x0, y0+img_h/2-3)
            self.set_font('Helvetica','I',7)
            self.cell(img_w, 5, f'[Imagen: {filename}]', align='C')

        # caption below
        self.set_y(y0 + img_h + 1)
        self.set_x(x0)
        self.set_font('Helvetica','I',7.5)
        self.set_text_color(80,80,80)
        self.multi_cell(img_w, 4, caption, align='C')
        self.ln(2)
        self.set_x(self.col_x())
        self.set_text_color(25,25,25)

# ── build PDF ─────────────────────────────────────────────────────────────────

pdf = JournalPDF()
pdf.add_page()

# ── Title block (full width) ──────────────────────────────────────────────────
pdf.set_font('Helvetica','B',14)
pdf.set_text_color(20,20,20)
pdf.ln(4)
pdf.multi_cell(180,7,sanitize(TITLE),align='C')
pdf.ln(2)
pdf.set_font('Helvetica','I',9)
pdf.set_text_color(80,80,80)
pdf.multi_cell(180,5,sanitize(AUTHOR),align='C')
pdf.ln(2)
pdf.set_draw_color(180,0,0)
pdf.set_line_width(0.7)
pdf.line(15,pdf.get_y(),195,pdf.get_y())
pdf.ln(3)

# ── Abstract block (full width, grey bg) ─────────────────────────────────────
abs_x, abs_w = 15, 180
pdf.set_x(abs_x)
pdf.set_font('Helvetica','B',8)
pdf.set_text_color(180,0,0)
pdf.cell(abs_w,5,'RESUMEN',align='L')
pdf.ln(5)

# measure abstract height
pdf.set_font('Helvetica','',8)
abs_text = sanitize(ABSTRACT)
# estimate: ~100 chars per line at 180mm width, 4.5 line height
lines_est = max(6, len(abs_text)//100 + 2)
abs_h = lines_est*4.5 + 6

pdf.set_fill_color(247,247,247)
pdf.set_draw_color(200,200,200)
pdf.set_line_width(0.2)
pdf.rect(abs_x, pdf.get_y()-1, abs_w, abs_h, 'DF')
pdf.set_x(abs_x+3)
pdf.set_text_color(30,30,30)
pdf.multi_cell(abs_w-6, 4.5, abs_text, align='J')

pdf.set_x(abs_x)
pdf.set_font('Helvetica','I',7.5)
pdf.set_text_color(80,80,80)
pdf.multi_cell(abs_w,4,sanitize(KEYWORDS),align='L')
pdf.ln(4)

pdf.set_draw_color(180,0,0)
pdf.set_line_width(0.8)
pdf.line(15,pdf.get_y(),195,pdf.get_y())
pdf.ln(4)

# ── Two-column body ───────────────────────────────────────────────────────────
pdf.start_two_col()

for sec_title, blocks in SECTIONS:
    pdf.render_section_title(sec_title)
    for block in blocks:
        if block["type"] == "text":
            pdf.render_text(block["content"])
        elif block["type"] == "table":
            pdf.render_table(block["content"])
        elif block["type"] == "image":
            pdf.render_image(block["content"], block["caption"])

# ── References ────────────────────────────────────────────────────────────────
pdf.render_section_title("REFERENCIAS")
pdf.set_font('Helvetica','',7.8)
pdf.set_text_color(25,25,25)
for ref in REFERENCES:
    ref = sanitize(ref)
    pdf.check_break(6)
    pdf.set_x(pdf.col_x())
    pdf.multi_cell(pdf.COL_W, 4, ref, align='L')
    pdf.set_x(pdf.col_x())

# ── output ────────────────────────────────────────────────────────────────────
OUT = "Template_and_Guidelines_for_Writing_a_Scientific_P.pdf"
pdf.output(OUT)
print(f"PDF generado: {OUT}")
