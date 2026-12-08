import os
import sys

from dotenv import load_dotenv
from pyspark.sql import SparkSession


def create_spark():
    load_dotenv()
    os.environ["PYSPARK_PYTHON"] = sys.executable

    hadoop_bin = os.environ["HADOOP_HOME"] + "/" + "bin"
    os.environ["PATH"] = str(hadoop_bin) + os.pathsep + os.environ["PATH"]

    spark = (
        SparkSession.builder.appName("spark_songs_rec")
        .config("spark.pyspark.python", sys.executable)
        .config("spark.ui.port", "4999")
        .getOrCreate()
    )
    return spark


def close_spark(spark):
    spark.stop()
