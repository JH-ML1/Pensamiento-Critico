"""
Modelado Predictivo - Predicción de Deserción Estudiantil
Este script entrena y evalúa modelos de Regresión Logística y Random Forest,
enfocándose en la importancia de las variables socioeconómicas y el control de overfitting.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve

def main():
    # 1. CARGA DE DATOS
    print("--- 1. Preparación de Datos ---")
    try:
        df = pd.read_csv("data.csv", sep=';')
        print("¡Dataset cargado!")
    except Exception as e:
        print(f"Error al cargar datos: {e}")
        return

    # Transformar Target a Binario (Dropout=1, Resto=0)
    df['Target_Bin'] = df['Target'].apply(lambda x: 1 if x == 'Dropout' else 0)

    # 2. SELECCIÓN DE CARACTERÍSTICAS (Features)
    # Seleccionamos un balance entre socioeconómicas, académicas y demográficas
    socio_cols = ['Scholarship holder', 'Debtor', 'Tuition fees up to date']
    acad_cols = ['Curricular units 1st sem (grade)', 'Curricular units 2nd sem (grade)', 
                 'Curricular units 1st sem (approved)', 'Curricular units 2nd sem (approved)']
    demo_cols = ['Gender', 'Age at enrollment']
    
    X = df[socio_cols + acad_cols + demo_cols]
    y = df['Target_Bin']

    # 3. SPLIT TRAIN-TEST (70/30 para control de overfitting)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    print(f"Tamaño Entrenamiento: {X_train.shape[0]} muestras")
    print(f"Tamaño Prueba: {X_test.shape[0]} muestras")

    # 4. PIPELINE DE PREPROCESAMIENTO
    # Escalar numéricas y dejar binarias como están
    numeric_features = ['Age at enrollment', 'Curricular units 1st sem (grade)', 
                        'Curricular units 2nd sem (grade)', 'Curricular units 1st sem (approved)', 
                        'Curricular units 2nd sem (approved)']
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numeric_features)
        ], remainder='passthrough') # Las binarias (0/1) no necesitan escala

    # 5. MODELADO
    print("\n--- 2. Entrenamiento de Modelos ---")

    # A. Regresión Logística (Explicabilidad)
    lr_model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(class_weight='balanced', random_state=42))
    ])

    # B. Random Forest (Robustez y Feature Importance)
    rf_model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(n_estimators=100, max_depth=8, 
                                            min_samples_leaf=5, class_weight='balanced', 
                                            random_state=42))
    ])

    # Entrenar
    lr_model.fit(X_train, y_train)
    rf_model.fit(X_train, y_train)

    # 6. EVALUACIÓN DE OVERFITTING
    print("\n--- 3. Evaluación de Overfitting (Accuracy) ---")
    models = [('LogReg', lr_model), ('RandForest', rf_model)]
    for name, model in models:
        train_acc = model.score(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        print(f"{name}: Train Accuracy = {train_acc:.4f} | Test Accuracy = {test_acc:.4f}")
        if (train_acc - test_acc) > 0.05:
            print(f"   ALERTA: Posible sobreajuste en {name}")
        else:
            print(f"   OK: {name} parece generalizar bien.")

    # 7. MÉTRICAS DETALLADAS (En conjunto de Test)
    print("\n--- 4. Métricas de Desempeño (Conjunto de Prueba) ---")
    for name, model in models:
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        print(f"\nResultados para {name}:")
        print(classification_report(y_test, y_pred))
        print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

    # 8. IMPORTANCIA DE VARIABLES (Random Forest)
    print("\n--- 5. Importancia de las Variables (Random Forest) ---")
    importances = rf_model.named_steps['classifier'].feature_importances_
    # Obtener nombres de columnas tras preprocesamiento (mismo orden)
    feature_names = numeric_features + socio_cols + ['Gender']
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
    print(feat_imp)

    # 9. VISUALIZACIÓN DE RESULTADOS
    plt.rcParams['font.size'] = 12
    plt.figure(figsize=(15, 6))

    # Matriz de Confusión (Random Forest)
    plt.subplot(1, 2, 1)
    cm = confusion_matrix(y_test, rf_model.predict(X_test))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', annot_kws={"size": 16})
    plt.title('Matriz de Confusión: Random Forest', fontsize=16, fontweight='bold')
    plt.xlabel('Predicción (0=No, 1=Sí)', fontsize=14)
    plt.ylabel('Realidad (0=No, 1=Sí)', fontsize=14)

    # Importancia de Variables
    plt.subplot(1, 2, 2)
    # Mapear nombres a español para el gráfico
    nombres_es = {
        'Curricular units 2nd sem (approved)': 'Materias Aprobadas (2do Sem)',
        'Curricular units 2nd sem (grade)': 'Promedio Notas (2do Sem)',
        'Curricular units 1st sem (approved)': 'Materias Aprobadas (1er Sem)',
        'Tuition fees up to date': 'Pagos al Día',
        'Curricular units 1st sem (grade)': 'Promedio Notas (1er Sem)',
        'Age at enrollment': 'Edad al Ingreso',
        'Debtor': 'Es Deudor',
        'Scholarship holder': 'Posee Beca',
        'Gender': 'Género'
    }
    feat_imp_es = feat_imp.rename(index=nombres_es)
    feat_imp_es.plot(kind='barh', color='#3498db')
    plt.title('Factores Más Influyentes en la Deserción', fontsize=16, fontweight='bold')
    plt.xlabel('Grado de Importancia', fontsize=14)
    plt.ylabel('Variable Analizada', fontsize=14)

    plt.tight_layout()
    plt.savefig('model_results.png', dpi=300)
    # plt.show()

if __name__ == "__main__":
    main()
