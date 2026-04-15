# ============================================
# PROCESAMIENTO BATCH CON PYSPARK
# ============================================

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, avg, max, min
import matplotlib.pyplot as plt

# ============================================
# 1. CREAR SESIÓN DE SPARK
# ============================================

spark = SparkSession.builder \
    .appName("BatchProcessingEDA") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# ============================================
# 2. CARGAR DATOS (CSV EJEMPLO)
# ============================================

# Cambia la ruta por tu archivo real
df = spark.read.csv("sensor_data.csv", header=True, inferSchema=True)

print("=== Datos originales ===")
df.show(5)

# ============================================
# 3. LIMPIEZA DE DATOS
# ============================================

# Eliminar valores nulos
df_clean = df.dropna()

# Eliminar duplicados
df_clean = df_clean.dropDuplicates()

print("=== Datos limpios ===")
df_clean.show(5)

# ============================================
# 4. TRANSFORMACIÓN DE DATOS
# ============================================

# Convertir columnas si es necesario
df_transformed = df_clean \
    .withColumn("temperature", col("temperature").cast("float")) \
    .withColumn("humidity", col("humidity").cast("float"))

print("=== Datos transformados ===")
df_transformed.show(5)

# ============================================
# 5. ANÁLISIS EXPLORATORIO (EDA)
# ============================================

# Estadísticas básicas
print("=== Estadísticas ===")
df_transformed.describe().show()

# Promedio por sensor
avg_df = df_transformed.groupBy("sensor_id") \
    .agg(
        avg("temperature").alias("avg_temp"),
        avg("humidity").alias("avg_humidity"),
        max("temperature").alias("max_temp"),
        min("temperature").alias("min_temp")
    )

print("=== Promedios por sensor ===")
avg_df.show()

# ============================================
# 6. VISUALIZACIÓN
# ============================================

# Convertir a Pandas (solo para datasets pequeños)
pandas_df = avg_df.toPandas()

# Gráfico de temperatura promedio por sensor
plt.figure()
plt.bar(pandas_df["sensor_id"], pandas_df["avg_temp"])
plt.xlabel("Sensor ID")
plt.ylabel("Temperatura Promedio")
plt.title("Temperatura Promedio por Sensor")
plt.show()

# ============================================
# 7. FINALIZAR
# ============================================

spark.stop()
