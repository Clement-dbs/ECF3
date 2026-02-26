from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import StringIndexer, VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

spark = SparkSession.builder.appName("demo_regression").master("local").getOrCreate()

spark.sparkContext.setLogLevel("WARN")

df = spark.read.csv("./data/03_DONNEES.csv", header=True, inferSchema=True)

df.show(5)