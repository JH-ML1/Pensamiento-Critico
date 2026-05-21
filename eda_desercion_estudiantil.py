"""
Análisis Exploratorio de Datos (EDA) - Predicción de Deserción Estudiantil
Este script carga el dataset, limpia los datos, y explora las variables 
socioeconómicas, académicas y demográficas.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    # Configuración de estilo visual 
    sns.set_theme(style="whitegrid")
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.titlesize'] = 16
    plt.rcParams['axes.labelsize'] = 14

    # 1. CARGA DE DATOS
    print("--- 1. Carga de Datos ---")
    # Ajusta esta ruta si tu CSV tiene otro nombre o está en otra carpeta
    csv_path = "data.csv"
    
    try:
        df = pd.read_csv(csv_path, sep=';')
        print("¡Archivo cargado correctamente!")
    except FileNotFoundError:
        print(f"Error: No se encontró el archivo '{csv_path}'.")
        print("Asegúrate de colocar el CSV descargado en la misma carpeta que este script y nombrarlo 'data.csv'.")
        return
    except Exception as e:
        print(f"Ocurrió un error al cargar el archivo: {e}")
        return

    print("\nPrimeras 5 filas:")
    print(df.head())

    print("\nEstructura del dataset:")
    df.info()

    # 2. LIMPIEZA INICIAL
    print("\n--- 2. Limpieza Inicial ---")
    nulos = df.isnull().sum()
    print("Valores nulos por columna:")
    encontrados = nulos[nulos > 0]
    if len(encontrados) > 0:
        print(encontrados)
    else:
        print("No se encontraron problemas de valores nulos.")

    # Buscar y eliminar columnas con varianza cero (constantes)
    constant_cols = [col for col in df.columns if df[col].nunique() <= 1]
    if constant_cols:
        print(f"Eliminando columnas constantes: {constant_cols}")
        df.drop(columns=constant_cols, inplace=True)
    else:
        print("No se encontraron columnas totalmente constantes.")

    # 3. ANÁLISIS DE LA VARIABLE OBJETIVO
    print("\n--- 3. Variable Objetivo ---")
    if 'Target' in df.columns:
        # Transformando a formato binario para el análisis
        df['Target_Bin'] = df['Target'].apply(lambda x: 1 if x == 'Dropout' else 0)
        target_dist = df['Target_Bin'].value_counts(normalize=True) * 100
        print("Distribución de Clases (Porcentaje):")
        print(f"No Desertor (Clase 0): {target_dist.get(0, 0):.2f}%")
        print(f"Desertor (Clase 1):    {target_dist.get(1, 0):.2f}%")
        
        # Mapear Target_Bin a etiquetas para gráficas
        df['Deserción'] = df['Target_Bin'].map({1: 'Sí', 0: 'No'})
        
        # Mapear Género a etiquetas (1=Male, 0=Female en UCI dataset)
        if 'Gender' in df.columns:
            df['Género'] = df['Gender'].map({1: 'Hombre', 0: 'Mujer'})
        
        print("-> Nota: Posible desbalance de clases de aproximadamente 2:1 a considerar en el modelo.")
    else:
        print("Advertencia: No se encontró la columna 'Target'.")
        return

    # 4. VISUALIZACIONES
    print("\n--- Generando Visualizaciones ---")
    grade_col = 'Curricular units 2nd sem (grade)'
    
    # FIGURA 1: Factores Socioeconómicos y Target
    fig1, axes1 = plt.subplots(2, 2, figsize=(16, 12))
    fig1.suptitle('EDA Parte 1: Factores Socioeconómicos', fontsize=20, fontweight='bold')

    # 4.1. Distribución general
    sns.countplot(data=df, x='Deserción', ax=axes1[0, 0], palette='Set2')
    axes1[0, 0].set_title('1. Distribución General de la Deserción')
    axes1[0, 0].set_xlabel('¿Desertó del programa?')
    axes1[0, 0].set_ylabel('Número de Estudiantes')

    # 4.2 Beca vs Target
    if 'Scholarship holder' in df.columns:
        sns.barplot(data=df, x='Scholarship holder', y='Target_Bin', ax=axes1[0, 1], palette='Blues_d')
        axes1[0, 1].set_title('2. Tasa de Deserción vs Beca')
        axes1[0, 1].set_xlabel('Posee Beca (1=Sí, 0=No)')
        axes1[0, 1].set_ylabel('Probabilidad de Deserción')

    # 4.3 Deudor vs Target
    if 'Debtor' in df.columns:
        sns.barplot(data=df, x='Debtor', y='Target_Bin', ax=axes1[1, 0], palette='Reds_d')
        axes1[1, 0].set_title('3. Tasa de Deserción vs Deudor')
        axes1[1, 0].set_xlabel('Es Deudor (1=Sí, 0=No)')
        axes1[1, 0].set_ylabel('Probabilidad de Deserción')

    # 4.4 Pagos al día vs Target
    if 'Tuition fees up to date' in df.columns:
        sns.barplot(data=df, x='Tuition fees up to date', y='Target_Bin', ax=axes1[1, 1], palette='Greens_d')
        axes1[1, 1].set_title('4. Tasa de Deserción vs Pagos al Día')
        axes1[1, 1].set_xlabel('Pagos al Día (1=Sí, 0=No)')
        axes1[1, 1].set_ylabel('Probabilidad de Deserción')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('eda_socio.png', dpi=300)

    # FIGURA 2: Factores Demográficos y Familiares
    fig2, axes2 = plt.subplots(2, 2, figsize=(16, 12))
    fig2.suptitle('EDA Parte 2: Factores Demográficos y Familiares', fontsize=20, fontweight='bold')

    # 4.5 Género vs Target (Azul=Hombre, Rosa=Mujer)
    if 'Género' in df.columns:
        paleta_genero = {'Hombre': '#3498db', 'Mujer': '#ff69b4'}
        sns.barplot(data=df, x='Género', y='Target_Bin', ax=axes2[0, 0], palette=paleta_genero)
        axes2[0, 0].set_title('5. Tasa de Deserción por Género')
        axes2[0, 0].set_ylabel('Probabilidad de Deserción')
        axes2[0, 0].set_xlabel('Género del Estudiante')

    # 4.6 Edad al ingreso vs Target
    if 'Age at enrollment' in df.columns:
        sns.boxplot(data=df, x='Deserción', y='Age at enrollment', ax=axes2[0, 1], palette='Purples')
        axes2[0, 1].set_title('6. Edad al Ingreso vs Deserción')
        axes2[0, 1].set_ylabel('Edad de Matriculación')
        axes2[0, 1].set_xlabel('¿Desertó?')

    # 4.7 Educación de la Madre (Mapeo de códigos a nombres)
    if "Mother's qualification" in df.columns:
        map_educ = {
            1: 'Secundaria', 2: 'Superior', 3: 'Superior', 4: 'Posgrado', 
            5: 'Posgrado', 6: 'Superior', 19: 'Básica', 26: 'Superior', 
            27: 'Superior', 30: 'Posgrado', 31: 'Posgrado', 35: 'Superior', 
            36: 'Básica', 37: 'Técnico', 38: 'Superior', 42: 'Superior', 
            43: 'Posgrado', 44: 'Posgrado'
        }
        df['Educ_Madre'] = df["Mother's qualification"].map(map_educ).fillna('Otro/Desconocido')
        
        top_mom = df['Educ_Madre'].value_counts().index
        sns.barplot(data=df, x='Educ_Madre', y='Target_Bin', ax=axes2[1, 0], palette='magma', order=top_mom)
        axes2[1, 0].set_title('7. Tasa de Deserción vs Educ. Madre')
        axes2[1, 0].set_ylabel('Probabilidad de Deserción')
        axes2[1, 0].set_xlabel('Nivel Educativo')
        axes2[1, 0].tick_params(axis='x', rotation=15)

    # 4.8 Educación del Padre
    if "Father's qualification" in df.columns:
        df['Educ_Padre'] = df["Father's qualification"].map(map_educ).fillna('Otro/Desconocido')
        
        top_dad = df['Educ_Padre'].value_counts().index
        sns.barplot(data=df, x='Educ_Padre', y='Target_Bin', ax=axes2[1, 1], palette='viridis', order=top_dad)
        axes2[1, 1].set_title('8. Tasa de Deserción vs Educ. Padre')
        axes2[1, 1].set_ylabel('Probabilidad de Deserción')
        axes2[1, 1].set_xlabel('Nivel Educativo')
        axes2[1, 1].tick_params(axis='x', rotation=15)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('eda_demo.png', dpi=300)

    # FIGURA 3: Rendimiento Académico y Correlación
    fig3, axes3 = plt.subplots(2, 2, figsize=(16, 12))
    fig3.suptitle('EDA Parte 3: Rendimiento y Correlaciones', fontsize=20, fontweight='bold')

    # 4.9 Notas 1er Semestre
    if 'Curricular units 1st sem (grade)' in df.columns:
        sns.violinplot(data=df, x='Deserción', y='Curricular units 1st sem (grade)', ax=axes3[0, 0], palette='Set3')
        axes3[0, 0].set_title('9. Distribución de Notas (1er Sem)')
        axes3[0, 0].set_ylabel('Calificación')
        axes3[0, 0].set_xlabel('¿Desertó?')

    # 4.10 Notas 2do Semestre
    if grade_col in df.columns:
        sns.violinplot(data=df, x='Deserción', y=grade_col, ax=axes3[0, 1], palette='Set3')
        axes3[0, 1].set_title('10. Distribución de Notas (2do Sem)')
        axes3[0, 1].set_ylabel('Calificación')
        axes3[0, 1].set_xlabel('¿Desertó?')

    # 4.11 Matriz de Correlación
    cols_corr = ['Age at enrollment', 'Scholarship holder', 'Debtor', 
                 'Tuition fees up to date', 'Curricular units 1st sem (grade)', 
                 grade_col, 'Target_Bin', 'Gender']
    cols_corr = [c for c in cols_corr if c in df.columns]
    
    if len(cols_corr) > 1:
        corr_matrix = df[cols_corr].corr()
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', ax=axes3[1, 0])
        axes3[1, 0].set_title('11. Matriz de Correlación (Calor)')

    # 4.12 Unidades Aprobadas vs Target
    if 'Curricular units 2nd sem (approved)' in df.columns:
        sns.boxplot(data=df, x='Deserción', y='Curricular units 2nd sem (approved)', ax=axes3[1, 1], palette='YlGnBu')
        axes3[1, 1].set_title('12. Unidades Aprobadas (2do Sem)')
        axes3[1, 1].set_ylabel('Materias Aprobadas')
        axes3[1, 1].set_xlabel('¿Desertó?')

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig('eda_acad.png', dpi=300)

    # 5. DETECCIÓN DE OUTLIERS (Básico)
    print("\n--- 5. Detección de Outliers (Z-Score > 3) ---")
    numeric_cols = ['Age at enrollment', 'Curricular units 1st sem (grade)', grade_col]
    numeric_cols = [c for c in numeric_cols if c in df.columns]
    
    for col in numeric_cols:
        mean = df[col].mean()
        std = df[col].std()
        outliers = df[(df[col] - mean).abs() > 3 * std]
        print(f"Columna '{col}': {len(outliers)} valores atípicos detectados.")

    # plt.show() # Desactivado para ejecución automática

if __name__ == "__main__":
    main()
