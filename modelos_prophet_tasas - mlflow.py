import os
import matplotlib.pyplot as plt
import io
import pandas as pd
import numpy as np
from prophet import Prophet
import optuna
import xlsxwriter
import logging
import warnings
import mlflow
import pickle
from sklearn.metrics import mean_squared_error, mean_absolute_error
import mlflow.pyfunc
import matplotlib.pyplot as plt

class ProphetWrapper(mlflow.pyfunc.PythonModel):

    def __init__(self, model):
        self.model = model

    def predict(self, context, model_input):
        return self.model.predict(model_input)
    
#  MLflow
mlflow.set_tracking_uri(r"file:///C:/Users/HebertoRosillo/Documents/ML/Ocupabilidad_Laurate/mlruns")
mlflow.set_experiment("Forecast_UPC_Prophet_Tasas_Optuna")
#-----------------------------------------------------------
ruta = "C:/Users/HebertoRosillo/Documents/ML/Ocupabilidad_Laurate/tasa_att.xlsx"
df_upc = pd.read_excel(ruta)
#-----------------------------------------------------------

# organizar la data para el modelo
df_upc['fecha'] = pd.to_datetime(
    df_upc['anio'].astype(str) + '-' +
    df_upc['periodo'].map({1: '01', 2: '07'}) + '-01'
)
df_prophet = df_upc[['campus', 'carrera', 'nivel', 'fecha', 'tasa']].copy()
df_prophet.rename(columns={'fecha': 'ds', 'tasa': 'y'}, inplace=True)
df_prophet['y'] = df_prophet['y'].clip(0.001, 0.999)
#-----------------------------------------------------------

df_agregado = df_prophet.groupby(['campus', 'carrera','nivel', 'ds'])['y'].mean().reset_index()

########################################### para obtener una muestra ######################
# 1. Definir los filtros específicos
campus_test = ['CAMPUS MONTERRICO', 'CAMPUS VILLA']
carreras_test = ['CONTABILIDAD', 'ADMINISTRACION']
niveles_test = [1, 2, 3]

# 2. Aplicar los filtros usando .isin()
df_agregado = df_agregado[
    (df_agregado['campus'].isin(campus_test)) &
    (df_agregado['carrera'].isin(carreras_test)) &
    (df_agregado['nivel'].isin(niveles_test))
].copy()
###########################################################################################


##logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").disabled = True
optuna.logging.set_verbosity(optuna.logging.WARNING)
warnings.filterwarnings('ignore') # Apagamos advertencias de over-fitting

resultados = []
df_agregado['ds'] = pd.to_datetime(df_agregado['ds'])

#============================================================
# RUN PADRE
#============================================================
with mlflow.start_run(run_name="Forecast_UPC_Prophet_Optuna"):
 
 for (campus, carrera, nivel), grupo in df_agregado.groupby(['campus', 'carrera', 'nivel']):

    grupo = grupo.sort_values('ds').copy()
    n_datos = len(grupo)

    if n_datos < 8:
        continue

    grupo['cap'] = 1.0
    grupo['floor'] = 0.0
    grupo['es_pandemia'] = grupo['ds'].dt.year.isin([2020, 2021]).astype(int)

    train = grupo.iloc[:-2].copy()
    val = grupo.iloc[-2:].copy()

    # Ajuste CLAVE: No podemos pedir más changepoints que los datos que tenemos.
    # Usamos aproximadamente un tercio de los datos de entrenamiento como posibles quiebres.
    n_quiebres_posibles = max(1, int(len(train) / 3))


    #============================================================
    # RUN HIJO 
    #============================================================
    
    with mlflow.start_run(
            run_name=f"{campus}_{carrera}_{nivel}",
            nested=True
    ):

        print(f"Procesando {campus} | {carrera} | Nivel {nivel}")
        def objective(trial):
            # RANGOS EXTREMOS: Permitimos que changepoint_prior_scale llegue hasta 5.0 (muy flexible)
            cps = trial.suggest_float('changepoint_prior_scale', 0.1, 5.0, log=True)
            # Forzamos a que la estacionalidad sea muy agresiva si es necesario
            sps = trial.suggest_float('seasonality_prior_scale', 0.1, 15.0, log=True)

            modelo = Prophet(
                growth='logistic',
                changepoint_range=1, # Leer el 100% de la historia
                n_changepoints=n_quiebres_posibles, # <--- PARÁMETRO CLAVE AÑADIDO
                yearly_seasonality=False,
                weekly_seasonality=False,
                daily_seasonality=False,
                changepoint_prior_scale=cps
            )

            modelo.add_seasonality(name='semestral', period=365.25, 
                                    fourier_order=1, prior_scale=sps)
            modelo.add_regressor('es_pandemia')

            modelo.fit(train[['ds', 'y', 'cap', 'floor', 'es_pandemia']])

            future_val = val[['ds', 'cap', 'floor', 'es_pandemia']]
            forecast_val = modelo.predict(future_val)

            rmse = np.sqrt(mean_squared_error(val['y'], forecast_val['yhat']))

            
            #---------------------------------------------------
            # Nested run por trial
            #---------------------------------------------------

            mlflow.log_metric(
                f"trial_{trial.number}_rmse",
                float(rmse)
            )

            return rmse

        study = optuna.create_study(direction='minimize')
        study.optimize(objective, n_trials=20) # Subimos a 20 intentos para explorar mejor los extremos

        best_params = study.best_params

        mlflow.log_param(
        "changepoint_prior_scale",
        best_params["changepoint_prior_scale"]
        )

        mlflow.log_param(
            "seasonality_prior_scale",
            best_params["seasonality_prior_scale"]
        )

        mlflow.log_metric(
            "best_rmse_optuna",
            float(study.best_value)
        )
    
    
        #---------------------------------------------------
        # MODELO FINAL
        #--------------------------------------------------

        modelo_final = Prophet(
            growth='logistic',
            changepoint_range=1.0,
            n_changepoints=max(1, int(n_datos / 3)), # Ajustado a todo el dataset
            yearly_seasonality=False,
            weekly_seasonality=False,
            daily_seasonality=False,
            changepoint_prior_scale=best_params['changepoint_prior_scale']
        )

        modelo_final.add_seasonality(name='semestral', period=365.25, fourier_order=1, prior_scale=best_params['seasonality_prior_scale'])
        modelo_final.add_regressor('es_pandemia')

        modelo_final.fit(grupo[['ds', 'y', 'cap', 'floor', 'es_pandemia']])


        wrapped_model = ProphetWrapper(modelo_final)

        mlflow.pyfunc.log_model(
            artifact_path="model_registry",
            python_model=wrapped_model,
            registered_model_name="Prophet_UPC"
        ) 

        future = modelo_final.make_future_dataframe(periods=10, freq='6MS')
        future['cap'] = 1.0
        future['floor'] = 0.0
        future['es_pandemia'] = future['ds'].dt.year.isin([2020, 2021]).astype(int)

        forecast = modelo_final.predict(future)
        forecast['campus'] = campus
        forecast['carrera'] = carrera
        forecast['nivel'] = nivel
        
        resultados.append(forecast)
        #---------------------------------------------------
        # MÉTRICAS FINALES
        #---------------------------------------------------

        
        forecast_val = modelo_final.predict(val[['ds', 'cap', 'floor', 'es_pandemia']])

        rmse = np.sqrt(mean_squared_error(val['y'], forecast_val['yhat']))
        mae = mean_absolute_error(val['y'], forecast_val['yhat'])
        bias = (val['y'] - forecast_val['yhat']).mean()

        mlflow.log_metric("rmse", float(rmse))
        mlflow.log_metric("mae", float(mae))
        mlflow.log_metric("bias", float(bias))

        #---------------------------------------------------
        # Guardar modelo
        #---------------------------------------------------
        modelo_path = f"modelo_{campus}_{carrera}_{nivel}.pkl"
        with open(modelo_path, "wb") as f:
             pickle.dump(modelo_final, f)

        mlflow.log_artifact(
        modelo_path,
        artifact_path="model"
        )

        #---------------------------------------------------
        # Guardar Optuna trials
        #---------------------------------------------------
        trials_df = study.trials_dataframe()

        trials_path = f"optuna_trials_{campus}_{nivel}.csv"

        trials_df.to_csv(
            trials_path,
            index=False
        )

        mlflow.log_artifact(
            trials_path,
            artifact_path="optuna"
        )
       
        #============================================================
        print("Proceso completo con MLflow ejecutado")


df_resultados_final = pd.concat(resultados, ignore_index=True)

# 1. Unir los resultados de Prophet con los valores reales (y) de df_muestra
# Usamos un 'left join' para mantener todas las fechas futuras generadas por Prophet,
# donde el valor real 'y' simplemente aparecerá como NaN (vacío) porque aún no ocurre.
df_analisis = pd.merge(
    df_resultados_final,
    df_agregado[['campus', 'carrera', 'nivel', 'ds', 'y']],
    on=['campus', 'carrera', 'nivel', 'ds'],
    how='left'
)

# 2. Calcular el Sesgo (Bias)
# Fórmula: Valor Real - Pronóstico
# Si es positivo: El modelo pronosticó de menos (Under-forecasting)
# Si es negativo: El modelo pronosticó de más (Over-forecasting)
df_analisis['sesgo'] = df_analisis['y'] - df_analisis['yhat']

# 3. Seleccionar estrictamente lo importante
columnas_clave = [
    'campus', 'carrera', 'nivel', 'ds',
    'y', 'yhat', 'yhat_lower', 'yhat_upper', 'sesgo'
]
df_limpio = df_analisis[columnas_clave].copy()

# 4. Renombrar las columnas para que sean presentables a negocio (Opcional)
df_limpio.rename(columns={
    'ds': 'fecha',
    'y': 'tasa_real',
    'yhat': 'pronostico',
    'yhat_lower': 'limite_inferior',
    'yhat_upper': 'limite_superior'
}, inplace=True)

# HRC no tiene sentido llevarlo mlflow los reportes a usuario xlsx
#df_limpio.to_csv(
#    "pronosticos_finales.csv",
#   index=False
#)

#mlflow.log_artifact(
#    "pronosticos_finales.csv",
#    artifact_path="resultados"
#)

# 1. Definir la carpeta raíz principal
carpeta_raiz = "Resultados_Pronosticos"
if not os.path.exists(carpeta_raiz):
    os.makedirs(carpeta_raiz)

# 2. Iterar sobre el DataFrame limpio
# Agrupamos nuevamente por las tres variables clave
for (campus, carrera, nivel), grupo in df_limpio.groupby(['campus', 'carrera', 'nivel']):

    # 3. Crear carpetas seguras (limpiando caracteres problemáticos)
    campus_safe = str(campus).replace('/', '_').replace('\\', '_')
    carrera_safe = str(carrera).replace('/', '_').replace('\\', '_')
    nivel_safe = str(nivel)

    carpeta_campus = os.path.join(carpeta_raiz, campus_safe)
    if not os.path.exists(carpeta_campus):
        os.makedirs(carpeta_campus)

    # Nombre de nuestro archivo final
    nombre_archivo = f"Pronostico_{carrera_safe}_Nivel_{nivel_safe}.xlsx"
    ruta_completa = os.path.join(carpeta_campus, nombre_archivo)

    # 4. --- CREACIÓN DEL GRÁFICO ---
    # Ordenar chronológicamente por si acaso
    grupo = grupo.sort_values('fecha').reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10, 5))

    # Eje X numérico para replicar el estilo de tus imágenes (1, 2, 3...)
    eje_x = range(1, len(grupo) + 1)

    # Trazar Líneas
    ax.plot(eje_x, grupo['tasa_real'], label='Tasa Real', color='#4472C4', linewidth=3)
    ax.plot(eje_x, grupo['pronostico'], label='Pronóstico', color='#C00000', linewidth=3)

    # Añadir línea vertical punteada verde donde termina la historia y empieza el futuro
    # Buscamos el último índice donde 'tasa_real' no es nulo
    if grupo['tasa_real'].notna().any():
        ultimo_idx_historia = grupo[grupo['tasa_real'].notna()].index[-1] + 1
        ax.axvline(x=ultimo_idx_historia, color='#70AD47', linestyle='--', linewidth=1.5)

    # Formato visual del gráfico
    ax.set_title(f"{campus} | {carrera} - Nivel {nivel}", fontsize=12, fontweight='bold')
    ax.set_xlabel("Periodos")
    ax.set_ylabel("Tasa de Att")
    # Quitar bordes superior y derecho para mayor limpieza visual
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)

    plt.tight_layout()

    # Guardar gráfico en la memoria RAM (buffer) temporalmente
    img_buffer = io.BytesIO()
    fig.savefig(img_buffer, format='png', dpi=120)
    img_buffer.seek(0)

    # =====================================
    # GUARDAR GRAFICO EN DISCO
    # =====================================
    grafico_path = (
        f"grafico_{campus_safe}_{carrera_safe}_{nivel_safe}.png"
    )

    fig.savefig(
        grafico_path,
        dpi=120,
        bbox_inches="tight"
    )

    # =====================================
    # ENVIAR A MLFLOW
    # =====================================
    #mlflow.log_artifact(
    #    grafico_path,
    #    artifact_path="graficos"
    #)

    plt.close(fig) # Cerramos la figura para no saturar la memoria

    # 5. --- EXPORTACIÓN A EXCEL CON GRÁFICO INCRUSTADO ---
    # Usamos xlsxwriter que permite escribir imágenes nativamente en el Excel
    with pd.ExcelWriter(ruta_completa, engine='xlsxwriter') as writer:

        # Guardar la tabla en la hoja 'Reporte'
        grupo.to_excel(writer, sheet_name='Reporte', index=False)

        # Obtener los objetos del libro y la hoja de cálculo
        workbook = writer.book
        worksheet = writer.sheets['Reporte']

        # Dar un poco de ancho a las columnas para que el texto no se corte
        worksheet.set_column('A:I', 15)

        # Incrustar la imagen al lado derecho de los datos (Columna K, Fila 2)
        worksheet.insert_image('K2', 'grafico.png', {'image_data': img_buffer})

# =====================================
# SUBIR TODOS LOS EXCELS A MLFLOW
# =====================================

#mlflow.log_artifacts(
#    carpeta_raiz,
#    artifact_path="excel_reportes"
#)

print(f"¡Exportación completada! Todos los archivos fueron guardados en la carpeta: '{carpeta_raiz}'")
