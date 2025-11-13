import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.ml.feature.{StringIndexer, VectorAssembler, StandardScaler, PCA}
import org.apache.spark.ml.classification.MultilayerPerceptronClassifier
import org.apache.spark.ml.evaluation.{BinaryClassificationEvaluator, MulticlassClassificationEvaluator}
import org.apache.spark.mllib.evaluation.MulticlassMetrics
import org.apache.spark.sql.types.DoubleType

object DeepLearningFraudDetection {
  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("DeepLearningFraudDetection")
      .master("local[*]")
      .config("spark.driver.memory", "4g")
      .config("spark.executor.memory", "4g")
      .getOrCreate()

    import spark.implicits._
    spark.sparkContext.setLogLevel("ERROR")

    println("📂 Loading cleaned data exported by ML pipeline (cleaned_fraud_data/)...")

    val raw = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv("cleaned_fraud_data/")
      .cache()

    if (raw.isEmpty) {
      println("❗ cleaned_fraud_data folder appears empty or missing. Run your ML file to export it first.")
      spark.stop()
      return
    }

    println("✅ Loaded cleaned data — showing schema and few rows:")
    raw.printSchema()
    raw.show(5, truncate = false)

    // -----------------------------------------------------------------
    // Prepare feature columns and label column
    // -----------------------------------------------------------------
    val data = raw.withColumn("Is_Fraud", col("Is_Fraud").cast(DoubleType)).na.drop()

    val inputFeatureCols = data.columns.filter(_ != "Is_Fraud").filter(_ != "label")

    val casted = inputFeatureCols.foldLeft(data) { (df, c) =>
      df.withColumn(c, col(c).cast(DoubleType))
    }.na.drop()

    val finalFeatureCols = casted.columns.filter(_ != "Is_Fraud")

    println(s"Using ${finalFeatureCols.length} feature columns for DL models.")
    println(finalFeatureCols.mkString(", "))

    val assembler = new VectorAssembler()
      .setInputCols(finalFeatureCols)
      .setOutputCol("rawFeatures")
      .setHandleInvalid("skip")

    val scaler = new StandardScaler()
      .setInputCol("rawFeatures")
      .setOutputCol("features")
      .setWithMean(true)
      .setWithStd(true)

    val labelIndexer = new StringIndexer()
      .setInputCol("Is_Fraud")
      .setOutputCol("label")
      .setHandleInvalid("skip")

    val assembled = assembler.transform(casted)
    val scaledDF = scaler.fit(assembled).transform(assembled)
    val labeled = labelIndexer.fit(scaledDF).transform(scaledDF).cache()

    val Array(train, test) = labeled.randomSplit(Array(0.8, 0.2), seed = 1234L)
    println(s"Train size = ${train.count()}, Test size = ${test.count()}")

    // =================================================================
    // 🧠 Model 1: DNN (Multilayer Perceptron Classifier)
    // =================================================================
    println("\n==============================")
    println("🧠 Model 1: DNN (Multilayer Perceptron Classifier)")
    println("==============================")

    val inputSize = finalFeatureCols.length
    val layers = Array[Int](inputSize, 64, 32, 2)

    val mlp = new MultilayerPerceptronClassifier()
      .setFeaturesCol("features")
      .setLabelCol("label")
      .setLayers(layers)
      .setStepSize(0.03)
      .setMaxIter(100)
      .setSeed(1234L)

    val pipelineMLP = new Pipeline().setStages(Array(mlp))
    val mlpModel = pipelineMLP.fit(train)
    val predsMLP = mlpModel.transform(test)

    val evaluatorAcc = new MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setMetricName("accuracy")
    val evaluatorF1 = new MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setMetricName("f1")
    val evaluatorPrecision = new MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setMetricName("weightedPrecision")
    val evaluatorRecall = new MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setMetricName("weightedRecall")

    val accMLP = evaluatorAcc.evaluate(predsMLP)
    val f1MLP = evaluatorF1.evaluate(predsMLP)
    val precMLP = evaluatorPrecision.evaluate(predsMLP)
    val recMLP = evaluatorRecall.evaluate(predsMLP)

    println("\n--- DNN (MLP) Evaluation ---")
    println(f"Accuracy        = $accMLP%1.4f")
    println(f"WeightedPrecision = $precMLP%1.4f")
    println(f"WeightedRecall  = $recMLP%1.4f")
    println(f"F1 (weighted)   = $f1MLP%1.4f")

    val plRdd = predsMLP.select("prediction", "label").as[(Double, Double)].rdd
    val mcm = new MulticlassMetrics(plRdd)
    println("\nConfusion Matrix (MLP):")
    println(mcm.confusionMatrix)

    val positiveIndex = 1.0
    if (mcm.labels.contains(positiveIndex)) {
      println(f"Fraud (label=1) Precision = ${mcm.precision(positiveIndex)}%1.4f")
      println(f"Fraud (label=1) Recall    = ${mcm.recall(positiveIndex)}%1.4f")
      println(f"Fraud (label=1) F1-score  = ${mcm.fMeasure(positiveIndex)}%1.4f")
    } else {
      println("Label 1 not present in predictions — check label indexing.")
    }

    // =================================================================
    // 🤖 Model 2: Autoencoder-style anomaly detection using PCA
    // =================================================================
    println("\n==============================")
    println("🤖 Model 2: Autoencoder-style anomaly detection using PCA reconstruction error")
    println("==============================")

    val k = Math.max(1, Math.min(10, inputSize / 2))
    println(s"Using PCA k = $k components for reconstruction")

    val pca = new PCA()
      .setInputCol("features")
      .setOutputCol("pcaFeatures")
      .setK(k)

    val pcaModel = pca.fit(train)
    val trainWithPca = pcaModel.transform(train)
    val testWithPca = pcaModel.transform(test)

    import org.apache.spark.ml.linalg.{Vector, Vectors}

    val pc = pcaModel.pc
    val pcBroadcast = spark.sparkContext.broadcast(pc.toArray)
    val kVal = k
    val inputSizeVal = inputSize

    val reconstructUDF = udf { (pcaVec: Vector) =>
      val pcArr = pcBroadcast.value
      val reconstructed = Array.ofDim[Double](inputSizeVal)
      val pcaArr = pcaVec.toArray
      var j = 0
      while (j < kVal) {
        val coeff = pcaArr(j)
        var i = 0
        while (i < inputSizeVal) {
          reconstructed(i) += coeff * pcArr(j * inputSizeVal + i)
          i += 1
        }
        j += 1
      }
      Vectors.dense(reconstructed)
    }

    // ✅ FIXED SECTION: Use UDF instead of expr to avoid datatype mismatch
    val reconErrorUDF = udf { (orig: Vector, recon: Vector) =>
      val a1 = orig.toArray
      val a2 = recon.toArray
      val n = a1.length
      val mse = a1.zip(a2).map { case (x, y) => math.pow(x - y, 2) }.sum / n
      mse
    }

    val addRecon = testWithPca
      .withColumn("reconstruction", reconstructUDF(col("pcaFeatures")))
      .withColumn("reconError", reconErrorUDF(col("features"), col("reconstruction")))

    val trainRecon = trainWithPca
      .withColumn("reconstruction", reconstructUDF(col("pcaFeatures")))
      .withColumn("reconError", reconErrorUDF(col("features"), col("reconstruction")))

    val stats = trainRecon.select(mean("reconError").as("mu"), stddev("reconError").as("sigma")).first()
    val mu = stats.getAs[Double]("mu")
    val sigma = stats.getAs[Double]("sigma")
    val threshold = mu + 3.0 * sigma
    println(f"PCA reconstruction error threshold = $threshold%1.6f (mu=$mu%1.6f, sigma=$sigma%1.6f)")

    val anomalies = addRecon.withColumn("predictedFraud",
      when(col("reconError") > threshold, 1.0).otherwise(0.0))

    val anRdd = anomalies.select(col("predictedFraud").cast(DoubleType), col("label").cast(DoubleType)).as[(Double, Double)].rdd
    val anMetrics = new MulticlassMetrics(anRdd)

    println("\n--- PCA-based Anomaly Detection Metrics ---")
    val accAn = (anomalies.filter($"predictedFraud" === $"label").count().toDouble) / anomalies.count().toDouble
    println(f"Accuracy (anomaly detector) = $accAn%1.4f")

    val precAn = if (anMetrics.labels.contains(1.0)) anMetrics.precision(1.0) else 0.0
    val recAn = if (anMetrics.labels.contains(1.0)) anMetrics.recall(1.0) else 0.0
    val f1An = if (anMetrics.labels.contains(1.0)) anMetrics.fMeasure(1.0) else 0.0

    println(f"Anomaly Detector — Fraud Precision = $precAn%1.4f")
    println(f"Anomaly Detector — Fraud Recall    = $recAn%1.4f")
    println(f"Anomaly Detector — Fraud F1-score  = $f1An%1.4f")
    println("\nConfusion matrix (anomaly detector):")
    println(anMetrics.confusionMatrix)

    println("\n✅ Completed DNN (MLP) + PCA-based anomaly detection.")
    spark.stop()
  }
}
